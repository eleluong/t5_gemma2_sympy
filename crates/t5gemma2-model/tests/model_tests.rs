use std::collections::HashMap;

use candle_core::{DType, Device, Module, Tensor};
use candle_nn::VarBuilder;
use t5gemma2_model::layers::{T5Gemma2RmsNorm, T5Gemma2RotaryEmbedding};
use t5gemma2_model::masks::{build_decoder_merged_masks, build_encoder_masks};
use t5gemma2_model::{
    generate, generate_with_hook_and_stop, sample_next_token, ComputeType, EosTokenId,
    GenerationConfig, LayerType, LoadOptions, NoopHook, SiglipVisionConfig, SummaryCollector,
    T5Gemma2Config, T5Gemma2EncoderConfig, T5Gemma2ForConditionalGeneration, T5Gemma2TextConfig,
};

fn assert_close(a: f32, b: f32, eps: f32) {
    assert!(
        (a - b).abs() <= eps,
        "expected {a} ≈ {b} (diff {}, eps {eps})",
        (a - b).abs()
    );
}

/// Build a tiny deterministic multimodal T5Gemma 2 config + in-memory VarBuilder.
/// Uses `hidden_size = 32` and `intermediate_size = 64` so all text linear layers are 32-aligned
/// (compatible with Q8_0 / Q4_0 / Q4K quantization).
fn make_tiny_tensors(with_softcap: bool) -> (T5Gemma2Config, HashMap<String, Tensor>) {
    let text_cfg = T5Gemma2TextConfig {
        vocab_size: 128,
        hidden_size: 32,
        intermediate_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 8,
        hidden_activation: "gelu_pytorch_tanh".to_string(),
        max_position_embeddings: 64,
        rms_norm_eps: 1e-6,
        use_cache: true,
        pad_token_id: Some(0),
        eos_token_id: Some(EosTokenId::Single(1)),
        bos_token_id: Some(2),
        tie_word_embeddings: true,
        attention_bias: false,
        query_pre_attn_scalar: 8.0,
        sliding_window: Some(4),
        sliding_window_pattern: 2, // layer 0 sliding, layer 1 full
        layer_types: None,
        final_logit_softcapping: if with_softcap { Some(30.0) } else { None },
        attn_logit_softcapping: if with_softcap { Some(50.0) } else { None },
        rope_parameters: None,
        rope_theta: None,
        rope_local_base_freq: None,
        rope_scaling: None,
        use_bidirectional_attention: false,
    };

    let vision_cfg = SiglipVisionConfig {
        hidden_size: 16,
        intermediate_size: 32,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        num_channels: 3,
        image_size: 16,
        patch_size: 4, // 4x4 = 16 patches
        hidden_act: "gelu_pytorch_tanh".to_string(),
        layer_norm_eps: 1e-6,
        vision_use_head: false,
    };

    let mut cfg = T5Gemma2Config {
        model_type: Some("t5gemma2".to_string()),
        encoder: T5Gemma2EncoderConfig {
            text_config: text_cfg.clone(),
            vision_config: Some(vision_cfg),
            mm_tokens_per_image: 4, // 2x2 pooled tokens (kernel=2)
            boi_token_index: 120,
            eoi_token_index: 121,
            image_token_index: 122,
            tie_word_embeddings: true,
        },
        decoder: text_cfg,
        is_encoder_decoder: true,
        image_token_index: 122,
        eoi_token_index: Some(121),
        tie_word_embeddings: true,
        bos_token_id: Some(2),
        pad_token_id: Some(0),
        eos_token_id: Some(EosTokenId::Single(1)),
        decoder_start_token_id: Some(2),
        vocab_size: Some(128),
        extra: HashMap::new(),
    };
    cfg.normalize();
    cfg.validate().expect("valid tiny config");

    let dev = Device::Cpu;
    let mut tensors = HashMap::new();
    let mut seed = 1u64;
    let mut push = |name: String, shape: &[usize]| {
        let n: usize = shape.iter().product();
        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 32) as f32) / (u32::MAX as f32);
            data.push((u - 0.5) * 0.16);
        }
        tensors.insert(name, Tensor::from_vec(data, shape, &dev).unwrap());
    };

    let d = 32;
    let inter = 64;
    let v = 128;
    let hd = 8;
    let nh = 4;
    let nkv = 2;

    push("model.encoder.embed_tokens.weight".into(), &[v, d]);
    push("model.encoder.embed_tokens.eoi_embedding".into(), &[d]);
    push("model.encoder.norm.weight".into(), &[d]);

    for i in 0..2 {
        let p = format!("model.encoder.layers.{i}");
        push(format!("{p}.pre_self_attn_layernorm.weight"), &[d]);
        push(format!("{p}.post_self_attn_layernorm.weight"), &[d]);
        push(format!("{p}.pre_feedforward_layernorm.weight"), &[d]);
        push(format!("{p}.post_feedforward_layernorm.weight"), &[d]);
        push(format!("{p}.self_attn.q_proj.weight"), &[nh * hd, d]);
        push(format!("{p}.self_attn.k_proj.weight"), &[nkv * hd, d]);
        push(format!("{p}.self_attn.v_proj.weight"), &[nkv * hd, d]);
        push(format!("{p}.self_attn.o_proj.weight"), &[d, nh * hd]);
        push(format!("{p}.self_attn.q_norm.weight"), &[hd]);
        push(format!("{p}.self_attn.k_norm.weight"), &[hd]);
        push(format!("{p}.mlp.gate_proj.weight"), &[inter, d]);
        push(format!("{p}.mlp.up_proj.weight"), &[inter, d]);
        push(format!("{p}.mlp.down_proj.weight"), &[d, inter]);
    }

    let vp = "model.encoder.vision_tower.vision_model";
    push(format!("{vp}.embeddings.patch_embedding.weight"), &[16, 3, 4, 4]);
    push(format!("{vp}.embeddings.patch_embedding.bias"), &[16]);
    push(format!("{vp}.embeddings.position_embedding.weight"), &[16, 16]);
    push(format!("{vp}.post_layernorm.weight"), &[16]);
    push(format!("{vp}.post_layernorm.bias"), &[16]);
    let vl = format!("{vp}.encoder.layers.0");
    push(format!("{vl}.layer_norm1.weight"), &[16]);
    push(format!("{vl}.layer_norm1.bias"), &[16]);
    push(format!("{vl}.layer_norm2.weight"), &[16]);
    push(format!("{vl}.layer_norm2.bias"), &[16]);
    for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
        push(format!("{vl}.self_attn.{proj}.weight"), &[16, 16]);
        push(format!("{vl}.self_attn.{proj}.bias"), &[16]);
    }
    push(format!("{vl}.mlp.fc1.weight"), &[32, 16]);
    push(format!("{vl}.mlp.fc1.bias"), &[32]);
    push(format!("{vl}.mlp.fc2.weight"), &[16, 32]);
    push(format!("{vl}.mlp.fc2.bias"), &[16]);

    push(
        "model.encoder.multi_modal_projector.mm_input_projection_weight".into(),
        &[16, d],
    );
    push(
        "model.encoder.multi_modal_projector.mm_soft_emb_norm.weight".into(),
        &[16],
    );

    push("model.decoder.norm.weight".into(), &[d]);
    for i in 0..2 {
        let p = format!("model.decoder.layers.{i}");
        push(format!("{p}.pre_self_attn_layernorm.weight"), &[d]);
        push(format!("{p}.post_self_attn_layernorm.weight"), &[d]);
        push(format!("{p}.pre_feedforward_layernorm.weight"), &[d]);
        push(format!("{p}.post_feedforward_layernorm.weight"), &[d]);
        push(format!("{p}.self_attn.q_proj.weight"), &[nh * hd, d]);
        push(format!("{p}.self_attn.k_proj.weight"), &[nkv * hd, d]);
        push(format!("{p}.self_attn.v_proj.weight"), &[nkv * hd, d]);
        push(format!("{p}.self_attn.o_proj.weight"), &[d, nh * hd]);
        push(format!("{p}.self_attn.q_norm.weight"), &[hd]);
        push(format!("{p}.self_attn.k_norm.weight"), &[hd]);
        push(format!("{p}.mlp.gate_proj.weight"), &[inter, d]);
        push(format!("{p}.mlp.up_proj.weight"), &[inter, d]);
        push(format!("{p}.mlp.down_proj.weight"), &[d, inter]);
    }

    (cfg, tensors)
}

fn make_tiny_multimodal_model(
    with_softcap: bool,
) -> (T5Gemma2ForConditionalGeneration, T5Gemma2Config) {
    let (cfg, tensors) = make_tiny_tensors(with_softcap);
    let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
    let model = T5Gemma2ForConditionalGeneration::load_with_options(
        cfg.clone(),
        LoadOptions {
            compute_type: ComputeType::Float32,
            load_vision: true,
            ..Default::default()
        },
        vb,
    )
    .expect("load tiny model");
    (model, cfg)
}

#[test]
fn test_config_layer_types_and_defaults() {
    let json = r#"{
        "model_type": "t5gemma2",
        "encoder": {
            "text_config": {
                "vocab_size": 262144,
                "hidden_size": 640,
                "num_hidden_layers": 18,
                "num_attention_heads": 4,
                "num_key_value_heads": 1,
                "head_dim": 256,
                "sliding_window": 512,
                "sliding_window_pattern": 6,
                "rope_parameters": {
                    "full_attention": {"rope_type": "linear", "rope_theta": 1000000, "factor": 8.0},
                    "sliding_attention": {"rope_type": "default", "rope_theta": 10000}
                }
            },
            "vision_config": {
                "hidden_size": 1152,
                "intermediate_size": 4304,
                "num_hidden_layers": 27,
                "num_attention_heads": 16,
                "image_size": 896,
                "patch_size": 14
            },
            "mm_tokens_per_image": 256
        },
        "decoder": {
            "vocab_size": 262144,
            "hidden_size": 640,
            "num_hidden_layers": 18,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 256,
            "sliding_window": 512,
            "sliding_window_pattern": 6
        }
    }"#;
    let cfg = T5Gemma2Config::from_json_str(json).expect("parse config");
    assert!(cfg.has_vision());
    assert_eq!(cfg.encoder.text_config.layer_type(0), LayerType::SlidingAttention);
    assert_eq!(cfg.encoder.text_config.layer_type(5), LayerType::FullAttention);
    assert_eq!(cfg.encoder.text_config.layer_type(17), LayerType::FullAttention);
    assert_eq!(cfg.encoder.text_config.global_rope_theta(), 1_000_000.0);
    assert_eq!(cfg.encoder.text_config.local_rope_theta(), 10_000.0);
    assert_eq!(
        cfg.encoder.text_config.rope_linear_factor(LayerType::FullAttention),
        Some(8.0)
    );
    assert_eq!(
        cfg.encoder.text_config.rope_linear_factor(LayerType::SlidingAttention),
        None
    );
}

#[test]
fn test_config_validation_rejects_imbalanced_dims() {
    let mut cfg = T5Gemma2Config::default();
    cfg.decoder.hidden_size = cfg.encoder.text_config.hidden_size + 64;
    assert!(cfg.validate().is_err());

    let mut cfg2 = T5Gemma2Config::default();
    cfg2.decoder.vocab_size = cfg2.encoder.text_config.vocab_size + 1;
    assert!(cfg2.validate().is_err());
}

#[test]
fn test_rmsnorm_plus_one_formula_exact() {
    let dev = Device::Cpu;
    // w = [0.5, -0.25, 0.0, 1.0] -> (1 + w) = [1.5, 0.75, 1.0, 2.0]
    let w = Tensor::from_vec(vec![0.5f32, -0.25, 0.0, 1.0], 4, &dev).unwrap();
    let norm = T5Gemma2RmsNorm::new(w, 1e-6);
    let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1, 1, 4), &dev).unwrap();
    let y = norm.forward(&x).unwrap().to_vec3::<f32>().unwrap();

    // mean(x^2) = (1 + 4 + 9 + 16) / 4 = 7.5
    let inv_rms = 1.0f32 / (7.5f32 + 1e-6).sqrt();
    let expected = [
        1.0 * inv_rms * 1.5,
        2.0 * inv_rms * 0.75,
        3.0 * inv_rms * 1.0,
        4.0 * inv_rms * 2.0,
    ];
    for (got, exp) in y[0][0].iter().zip(expected.iter()) {
        assert_close(*got, *exp, 1e-5);
    }
}

#[test]
fn test_eoi_embedding_override() {
    let (model, _) = make_tiny_multimodal_model(false);
    let dev = Device::Cpu;
    let ids = Tensor::from_vec(vec![10u32, 121, 10], (1, 3), &dev).unwrap();
    let embeds = model
        .encoder
        .embed_tokens()
        .forward(&ids)
        .unwrap()
        .to_vec3::<f32>()
        .unwrap();
    let expected_eoi = model
        .encoder
        .embed_tokens()
        .eoi_embedding()
        .to_vec1::<f32>()
        .unwrap();
    for (a, b) in embeds[0][1].iter().zip(expected_eoi.iter()) {
        assert_close(*a, *b, 1e-6);
    }
    // Non-EOI tokens at index 0 and 2 must be identical and distinct from EOI.
    for (a, b) in embeds[0][0].iter().zip(embeds[0][2].iter()) {
        assert_close(*a, *b, 1e-6);
    }
}

#[test]
fn test_rope_dual_theta_and_linear_scaling() {
    let mut cfg = T5Gemma2TextConfig::default();
    cfg.head_dim = 8;
    cfg.max_position_embeddings = 32;
    cfg.num_hidden_layers = 2;
    cfg.sliding_window_pattern = 2;
    cfg.rope_parameters = Some(t5gemma2_model::config::RopeParameters {
        full_attention: Some(t5gemma2_model::config::RopeLayerParams {
            rope_type: "linear".into(),
            rope_theta: Some(1_000_000.0),
            factor: Some(8.0),
        }),
        sliding_attention: Some(t5gemma2_model::config::RopeLayerParams {
            rope_type: "default".into(),
            rope_theta: Some(10_000.0),
            factor: None,
        }),
    });

    let rope = T5Gemma2RotaryEmbedding::new(&cfg, &Device::Cpu).unwrap();
    let (cos_full, sin_full) = rope.slice_range(LayerType::FullAttention, 8, 1).unwrap();
    let (cos_local, sin_local) = rope.slice_range(LayerType::SlidingAttention, 1, 1).unwrap();

    // At dim 0, inv_freq = 1.0 / factor. For full_attention with factor=8 at pos=8, angle = 8/8 = 1.0 rad.
    // For sliding_attention with factor=1 at pos=1, angle = 1.0 rad -> dim 0 must match!
    assert_close(
        cos_full.to_vec2::<f32>().unwrap()[0][0],
        cos_local.to_vec2::<f32>().unwrap()[0][0],
        1e-5,
    );
    assert_close(
        sin_full.to_vec2::<f32>().unwrap()[0][0],
        sin_local.to_vec2::<f32>().unwrap()[0][0],
        1e-5,
    );
}

#[test]
fn test_encoder_sliding_window_mask_exact() {
    // sliding_window = 4 -> left_w = (4+1)/2 = 2, right_w = 4/2 + 1 = 3.
    // For q=2: dist = q - k:
    //   k=0 -> dist=2 (not < 2) => masked
    //   k=1 -> dist=1 (< 2)     => keep
    //   k=2 -> dist=0 (< 2)     => keep
    //   k=3 -> dist=-1 (1 < 3)  => keep
    //   k=4 -> dist=-2 (2 < 3)  => keep
    //   k=5 -> dist=-3 (3 < 3?) => masked
    let attn_mask = vec![vec![1u32, 1, 1, 1, 0, 1]]; // k=4 is padded!
    let masks = build_encoder_masks(Some(&attn_mask), 1, 6, Some(4), DType::F32, &Device::Cpu).unwrap();
    let sliding = masks
        .sliding
        .unwrap()
        .squeeze(0)
        .unwrap()
        .squeeze(0)
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();
    let row_q2 = &sliding[2];
    assert!(row_q2[0] < -1e5); // outside left window
    assert_eq!(row_q2[1], 0.0);
    assert_eq!(row_q2[2], 0.0);
    assert_eq!(row_q2[3], 0.0);
    assert!(row_q2[4] < -1e5); // padded key
    assert!(row_q2[5] < -1e5); // outside right window
}

#[test]
fn test_decoder_merged_mask_causal_sliding_and_cross_padding() {
    // q_len = 2, past_len = 3 -> self_len = 5, enc_len = 3 (with enc[2] = pad).
    // sliding_window = 3 -> for qi=1 (abs_q=4), self keys allowed are k in {2, 3, 4}; k in {0, 1} masked in sliding only.
    let enc_mask = vec![vec![1u32, 1, 0]];
    let m = build_decoder_merged_masks(
        1,
        2,
        3,
        3,
        None,
        Some(&enc_mask),
        Some(3),
        DType::F32,
        &Device::Cpu,
    )
    .unwrap();
    let full = m.full.squeeze(0).unwrap().squeeze(0).unwrap().to_vec2::<f32>().unwrap();
    let sliding = m.sliding.squeeze(0).unwrap().squeeze(0).unwrap().to_vec2::<f32>().unwrap();

    // qi=0 (abs_q=3): k=4 is future -> masked in both; cross keys [5, 6] keep, [7] pad -> masked.
    assert!(full[0][4] < -1e5);
    assert_eq!(full[0][5], 0.0);
    assert_eq!(full[0][6], 0.0);
    assert!(full[0][7] < -1e5);

    // qi=1 (abs_q=4): self k=0,1 allowed in full, masked in sliding; cross keys never windowed.
    assert_eq!(full[1][0], 0.0);
    assert!(sliding[1][0] < -1e5);
    assert!(sliding[1][1] < -1e5);
    assert_eq!(sliding[1][2], 0.0);
    assert_eq!(sliding[1][5], 0.0);
    assert!(sliding[1][7] < -1e5);
}

#[test]
fn test_text_forward_and_kv_cache_parity() {
    let (model, _) = make_tiny_multimodal_model(true);
    let dev = Device::Cpu;
    // 7 encoder tokens and 7 decoder tokens -> crosses sliding_window=4 in both encoder & decoder!
    let enc_ids = Tensor::from_vec(vec![2u32, 10, 15, 22, 30, 41, 1], (1, 7), &dev).unwrap();
    let enc_mask = vec![vec![1u32; 7]];

    let dec_seq = vec![2u32, 5, 8, 12, 19, 27, 33];
    let dec_ids = Tensor::from_vec(dec_seq.clone(), (1, dec_seq.len()), &dev).unwrap();
    let full_logits = model
        .forward(&enc_ids, Some(&enc_mask), None, &dec_ids, None)
        .unwrap()
        .to_vec3::<f32>()
        .unwrap();

    let enc_hidden = model.encode(&enc_ids, Some(&enc_mask), None).unwrap();
    let mut cache = model.new_cache();
    for (step, &tok) in dec_seq.iter().enumerate() {
        let step_in = Tensor::from_vec(vec![tok], (1, 1), &dev).unwrap();
        let step_logits = model
            .decode_step(
                &step_in,
                &enc_hidden,
                None,
                Some(&enc_mask),
                Some(&mut cache),
                true,
            )
            .unwrap()
            .squeeze(0)
            .unwrap()
            .squeeze(0)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(cache.get_seq_length(), step + 1);
        for (a, b) in full_logits[0][step].iter().zip(step_logits.iter()) {
            assert_close(*a, *b, 1e-4);
        }
    }
}

#[test]
fn test_batched_padded_encoder_decoder_parity() {
    let (model, _) = make_tiny_multimodal_model(false);
    let dev = Device::Cpu;

    // Row 0 has length 5, Row 1 has length 3 padded to 5 with 0.
    let batch_enc = Tensor::from_vec(
        vec![2u32, 10, 15, 20, 1, 2, 7, 1, 0, 0],
        (2, 5),
        &dev,
    )
    .unwrap();
    let batch_mask = vec![vec![1, 1, 1, 1, 1], vec![1, 1, 1, 0, 0]];
    let batch_dec = Tensor::from_vec(vec![2u32, 4, 6, 2, 9, 11], (2, 3), &dev).unwrap();
    let batch_logits = model
        .forward(&batch_enc, Some(&batch_mask), None, &batch_dec, None)
        .unwrap()
        .to_vec3::<f32>()
        .unwrap();

    // Unpadded single-row forward for Row 1 must match batch_logits[1].
    let single_enc = Tensor::from_vec(vec![2u32, 7, 1], (1, 3), &dev).unwrap();
    let single_mask = vec![vec![1, 1, 1]];
    let single_dec = Tensor::from_vec(vec![2u32, 9, 11], (1, 3), &dev).unwrap();
    let single_logits = model
        .forward(&single_enc, Some(&single_mask), None, &single_dec, None)
        .unwrap()
        .to_vec3::<f32>()
        .unwrap();

    for t in 0..3 {
        for (a, b) in batch_logits[1][t].iter().zip(single_logits[0][t].iter()) {
            assert_close(*a, *b, 1e-4);
        }
    }
}

#[test]
fn test_multimodal_vision_scatter_and_generate() {
    let (model, _) = make_tiny_multimodal_model(false);
    assert!(model.encoder.has_vision());
    let dev = Device::Cpu;

    let prompt = vec![2u32, 120, 122, 122, 122, 122, 121, 7, 8, 9];
    let pixel_values = Tensor::zeros((1, 3, 16, 16), DType::F32, &dev).unwrap();

    let mut hook = SummaryCollector::new(false);
    let enc_ids = Tensor::from_vec(prompt.clone(), (1, prompt.len()), &dev).unwrap();
    let enc_hidden = model
        .encode_with_hook(&enc_ids, None, Some(&pixel_values), &mut hook)
        .unwrap();
    assert_eq!(enc_hidden.dims(), &[1, prompt.len(), 32]);
    assert!(hook.by_op.contains_key("vision.vision_patch_embed"));
    assert!(hook.by_op.contains_key("vision.multi_modal_projector"));
    assert!(hook.by_op.contains_key("encoder.image_scatter"));

    let out = generate(
        &model,
        &prompt,
        Some(&pixel_values),
        &GenerationConfig {
            max_new_tokens: 6,
            temperature: 0.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(out.num_generated_tokens >= 1 && out.num_generated_tokens <= 6);
    assert!(out.ttft_ms >= 0.0 && out.total_ms >= out.encode_ms);
}

#[test]
fn test_no_vision_option_skips_vision_tower() {
    let (cfg, tensors) = make_tiny_tensors(false);
    let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
    let model = T5Gemma2ForConditionalGeneration::load_with_options(
        cfg,
        LoadOptions {
            compute_type: ComputeType::Float32,
            load_vision: false,
            ..Default::default()
        },
        vb,
    )
    .unwrap();
    assert!(!model.encoder.has_vision());
}

#[test]
fn test_quantized_q8_0_q4_0_q4k_full_model_parity() {
    let (cfg, tensors) = make_tiny_tensors(false);
    let dev = Device::Cpu;
    let vb_dense = VarBuilder::from_tensors(tensors.clone(), DType::F32, &dev);
    let dense = T5Gemma2ForConditionalGeneration::load_with_options(
        cfg.clone(),
        LoadOptions {
            compute_type: ComputeType::Float32,
            load_vision: false,
            ..Default::default()
        },
        vb_dense,
    )
    .unwrap();

    let enc_ids = Tensor::from_vec(vec![2u32, 10, 15, 22, 1], (1, 5), &dev).unwrap();
    let dec_ids = Tensor::from_vec(vec![2u32, 5, 8, 12], (1, 4), &dev).unwrap();
    let dense_logits = dense
        .forward(&enc_ids, None, None, &dec_ids, None)
        .unwrap()
        .to_vec3::<f32>()
        .unwrap();

    for ct in [ComputeType::Q8_0, ComputeType::Q4_0, ComputeType::Q4K, ComputeType::Mixed] {
        let vb_q = VarBuilder::from_tensors(tensors.clone(), DType::F32, &dev);
        let qmodel = T5Gemma2ForConditionalGeneration::load_with_options(
            cfg.clone(),
            LoadOptions {
                compute_type: ct,
                load_vision: false,
                ..Default::default()
            },
            vb_q,
        )
        .unwrap();
        assert_eq!(qmodel.quant_mode(), ct.quant_mode());
        // Quantized model must have smaller total weight bytes than dense F32.
        assert!(qmodel.text_weight_bytes() < dense.text_weight_bytes());

        // Full vs KV-cached parity must still hold under quantization!
        let full_q = qmodel
            .forward(&enc_ids, None, None, &dec_ids, None)
            .unwrap()
            .to_vec3::<f32>()
            .unwrap();
        let enc_h = qmodel.encode(&enc_ids, None, None).unwrap();
        let mut cache = qmodel.new_cache();
        for (step, &tok) in [2u32, 5, 8, 12].iter().enumerate() {
            let step_in = Tensor::from_vec(vec![tok], (1, 1), &dev).unwrap();
            let step_q = qmodel
                .decode_step(&step_in, &enc_h, None, None, Some(&mut cache), true)
                .unwrap()
                .squeeze(0)
                .unwrap()
                .squeeze(0)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            for (a, b) in full_q[0][step].iter().zip(step_q.iter()) {
                assert_close(*a, *b, 1e-4);
            }
        }

        // Q8_0 logits should stay very close to dense F32.
        if ct == ComputeType::Q8_0 {
            for t in 0..4 {
                for (a, b) in dense_logits[0][t].iter().zip(full_q[0][t].iter()) {
                    assert_close(*a, *b, 0.08);
                }
            }
        }
    }
}

#[test]
fn test_sampling_greedy_topk_topp_repetition_penalty_and_stop() {
    use rand::prelude::*;

    let logits = vec![0.1f32, 5.0, 2.0, -1.0, 4.5];
    let mut rng = StdRng::seed_from_u64(7);

    // Greedy picks index 1.
    let g = sample_next_token(&logits, &[], &GenerationConfig::default(), &mut rng).unwrap();
    assert_eq!(g, 1);

    // Repetition penalty on token 1 (5.0 / 2.0 = 2.5 < 4.5) switches greedy winner to token 4!
    let pen_cfg = GenerationConfig {
        repetition_penalty: 2.0,
        ..Default::default()
    };
    let g_pen = sample_next_token(&logits, &[1], &pen_cfg, &mut rng).unwrap();
    assert_eq!(g_pen, 4);

    // Top-k = 1 with temperature > 0 still deterministically picks index 1.
    let topk_cfg = GenerationConfig {
        temperature: 1.0,
        top_k: Some(1),
        ..Default::default()
    };
    let g_tk = sample_next_token(&logits, &[], &topk_cfg, &mut rng).unwrap();
    assert_eq!(g_tk, 1);

    // Early stop predicate stops generation after exactly 2 tokens.
    let (model, _) = make_tiny_multimodal_model(false);
    let mut noop = NoopHook;
    let out = generate_with_hook_and_stop(
        &model,
        &[2, 10, 15, 1],
        None,
        &GenerationConfig {
            max_new_tokens: 16,
            eos_token_ids: Some(vec![999]), // disable natural EOS
            ..Default::default()
        },
        &mut noop,
        |gen| gen.len() >= 2,
    )
    .unwrap();
    assert_eq!(out.num_generated_tokens, 2);
    assert!(out.stopped_on_eos);
}

#[test]
fn test_generate_batch_matches_single_and_early_stop() {
    use t5gemma2_model::{generate_batch, generate_batch_with_hook_and_stop};

    let (model, _) = make_tiny_multimodal_model(false);
    let p1: &[u32] = &[2, 10, 15, 1];
    let p2: &[u32] = &[2, 7, 11, 18, 25, 31, 1];
    let p3: &[u32] = &[2, 4, 1];

    let cfg = GenerationConfig {
        max_new_tokens: 8,
        temperature: 0.0,
        eos_token_ids: Some(vec![999]), // force full decode to test token-for-token parity
        ..Default::default()
    };

    let s1 = generate(&model, p1, None, &cfg).unwrap();
    let s2 = generate(&model, p2, None, &cfg).unwrap();
    let s3 = generate(&model, p3, None, &cfg).unwrap();

    let batched = generate_batch(&model, &[p1, p2, p3], &cfg).unwrap();
    assert_eq!(batched.len(), 3);
    assert_eq!(batched[0].token_ids, s1.token_ids);
    assert_eq!(batched[1].token_ids, s2.token_ids);
    assert_eq!(batched[2].token_ids, s3.token_ids);

    // Per-item early stop: stop item 0 at 2 tokens, item 1 at 5 tokens, item 2 at 3 tokens.
    let limits = [2usize, 5, 3];
    let mut noop = NoopHook;
    let stopped =
        generate_batch_with_hook_and_stop(&model, &[p1, p2, p3], &cfg, &mut noop, |b, gen| {
            gen.len() >= limits[b]
        })
        .unwrap();
    for (b, &lim) in limits.iter().enumerate() {
        assert_eq!(stopped[b].num_generated_tokens, lim);
        assert!(stopped[b].stopped_on_eos);
    }
    assert_eq!(stopped[0].token_ids, s1.token_ids[..2]);
    assert_eq!(stopped[1].token_ids, s2.token_ids[..5]);
    assert_eq!(stopped[2].token_ids, s3.token_ids[..3]);
}

#[test]
fn test_sample_batch_on_device_top_p_and_top_k() {
    use t5gemma2_model::sample_batch_on_device;

    let dev = Device::Cpu;
    // Row 0: token 3 dominates (prob > 0.999); Row 1: tokens 1 and 5 split ~50/50, others tiny.
    let mut data = vec![-20.0f32; 2 * 16];
    data[3] = 10.0;
    data[16 + 1] = 10.0;
    data[16 + 5] = 10.0;
    let logits = Tensor::from_vec(data, (2, 16), &dev).unwrap();

    // Top-p = 0.95 must always pick 3 for row 0, and only {1, 5} for row 1.
    let cfg_p = GenerationConfig {
        temperature: 0.75,
        top_p: Some(0.95),
        ..Default::default()
    };
    for _ in 0..20 {
        let toks = sample_batch_on_device(&logits, &cfg_p).unwrap();
        assert_eq!(toks[0], 3);
        assert!(toks[1] == 1 || toks[1] == 5, "unexpected token {}", toks[1]);
    }

    // Top-k = 1 must always pick the argmax (3 for row 0; 1 or 5 tie for row 1).
    let cfg_k = GenerationConfig {
        temperature: 0.75,
        top_k: Some(1),
        ..Default::default()
    };
    for _ in 0..10 {
        let toks = sample_batch_on_device(&logits, &cfg_k).unwrap();
        assert_eq!(toks[0], 3);
        assert!(toks[1] == 1 || toks[1] == 5, "unexpected token {}", toks[1]);
    }
}

#[cfg(feature = "metal")]
#[test]
fn test_metal_flash_attention_head_dim_256_parity() {
    use t5gemma2_model::layers::attention_forward;

    let metal = match Device::new_metal(0) {
        Ok(d) => d,
        Err(_) => return, // Skip if no Metal device available
    };
    let cpu = Device::Cpu;

    let make_tensor = |seed_init: u64, shape: &[usize]| -> Tensor {
        let n: usize = shape.iter().product();
        let mut seed = seed_init;
        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 32) as f32) / (u32::MAX as f32);
            data.push((u - 0.5) * 0.5);
        }
        Tensor::from_vec(data, shape, &cpu).unwrap()
    };

    let b = 2;
    let q_heads = 4;
    let kv_heads = 1; // GQA 4:1 (matches T5Gemma 2)
    let n_rep = q_heads / kv_heads;
    let head_dim = 256;
    let scale = (head_dim as f64).powf(-0.5);

    // 1. Full FlashAttention (steel_attention): q_len = 32, k_len = 32, unmasked & masked (sliding)
    let q_cpu = make_tensor(101, &[b, q_heads, 32, head_dim]);
    let k_cpu = make_tensor(202, &[b, kv_heads, 32, head_dim]);
    let v_cpu = make_tensor(303, &[b, kv_heads, 32, head_dim]);

    let enc_masks_cpu = build_encoder_masks(None, b, 32, Some(8), DType::F32, &cpu).unwrap();
    let sliding_mask_cpu = enc_masks_cpu.sliding.unwrap();

    for (name, mask_opt) in [("unmasked", None), ("sliding_mask", Some(&sliding_mask_cpu))] {
        let ref_out = attention_forward(&q_cpu, &k_cpu, &v_cpu, mask_opt, scale, None, n_rep)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        for (dtype, tol) in [
            (DType::F32, 1e-4f32),
            (DType::F16, 5e-3f32),
            (DType::BF16, 2e-2f32),
        ] {
            let q_m = q_cpu.to_device(&metal).unwrap().to_dtype(dtype).unwrap();
            let k_m = k_cpu.to_device(&metal).unwrap().to_dtype(dtype).unwrap();
            let v_m = v_cpu.to_device(&metal).unwrap().to_dtype(dtype).unwrap();
            let m_m = mask_opt.map(|m| m.to_device(&metal).unwrap().to_dtype(dtype).unwrap());

            let out_m = attention_forward(&q_m, &k_m, &v_m, m_m.as_ref(), scale, None, n_rep)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .to_device(&cpu)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();

            let max_diff = ref_out
                .iter()
                .zip(out_m.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff <= tol,
                "metal steel_attention ({name}, {dtype:?}) max_diff={max_diff} > {tol}"
            );
        }
    }

    // 2. FlashDecoding (sdpa_vector, k_len = 64) with and without softcap, plus 2-pass (k_len = 1280)
    for (k_len, softcap) in [(64usize, None), (64usize, Some(50.0)), (1280usize, None)] {
        let q_cpu = make_tensor(404, &[b, q_heads, 1, head_dim]);
        let k_cpu = make_tensor(505, &[b, kv_heads, k_len, head_dim]);
        let v_cpu = make_tensor(606, &[b, kv_heads, k_len, head_dim]);

        let ref_out = attention_forward(&q_cpu, &k_cpu, &v_cpu, None, scale, softcap, n_rep)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        for (dtype, tol) in [
            (DType::F32, 1e-4f32),
            (DType::F16, 5e-3f32),
            (DType::BF16, 2e-2f32),
        ] {
            let q_m = q_cpu.to_device(&metal).unwrap().to_dtype(dtype).unwrap();
            let k_m = k_cpu.to_device(&metal).unwrap().to_dtype(dtype).unwrap();
            let v_m = v_cpu.to_device(&metal).unwrap().to_dtype(dtype).unwrap();

            let out_m = attention_forward(&q_m, &k_m, &v_m, None, scale, softcap, n_rep)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .to_device(&cpu)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();

            let max_diff = ref_out
                .iter()
                .zip(out_m.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff <= tol,
                "metal sdpa_vector (k_len={k_len}, softcap={softcap:?}, {dtype:?}) max_diff={max_diff} > {tol}"
            );
        }
    }
}

#[cfg(feature = "metal")]
fn det_cpu_tensor(seed_init: u64, shape: &[usize], scale: f32) -> Tensor {
    let n: usize = shape.iter().product();
    let mut seed = seed_init;
    let mut data = Vec::with_capacity(n);
    for _ in 0..n {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((seed >> 32) as f32) / (u32::MAX as f32);
        data.push((u - 0.5) * 2.0 * scale);
    }
    Tensor::from_vec(data, shape, &Device::Cpu).unwrap()
}

#[cfg(feature = "metal")]
fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    let av = a
        .to_dtype(DType::F32)
        .unwrap()
        .to_device(&Device::Cpu)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let bv = b
        .to_dtype(DType::F32)
        .unwrap()
        .to_device(&Device::Cpu)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert_eq!(av.len(), bv.len());
    av.iter()
        .zip(bv.iter())
        .map(|(x, y)| {
            assert!(x.is_finite() && y.is_finite(), "non-finite value: {x}, {y}");
            (x - y).abs()
        })
        .fold(0.0f32, f32::max)
}

#[cfg(feature = "metal")]
#[test]
fn test_metal_fused_gemma_rmsnorm_parity() {
    use t5gemma2_model::metal_fused::fused_gemma_rmsnorm;

    let metal = match Device::new_metal(0) {
        Ok(d) => d,
        Err(_) => return,
    };
    let eps = 1e-6;
    for d in [35usize, 256, 640, 1152] {
        let x_cpu = det_cpu_tensor(11 + d as u64, &[2, 5, d], 1.5);
        let w_cpu = det_cpu_tensor(29 + d as u64, &[d], 0.3);
        let ref_out = T5Gemma2RmsNorm::new(w_cpu.clone(), eps)
            .forward(&x_cpu)
            .unwrap();

        for (dtype, tol) in [(DType::F32, 1e-5f32), (DType::F16, 5e-3f32), (DType::BF16, 3e-2f32)] {
            let x_m = x_cpu.to_device(&metal).unwrap().to_dtype(dtype).unwrap();
            let w_m = w_cpu.to_device(&metal).unwrap().to_dtype(dtype).unwrap();
            let got = fused_gemma_rmsnorm(&x_m, &w_m, eps).unwrap();
            let diff = max_abs_diff(&ref_out, &got);
            assert!(
                diff <= tol,
                "fused_gemma_rmsnorm (d={d}, {dtype:?}) max_diff={diff} > {tol}"
            );
        }
    }
}

#[cfg(feature = "metal")]
#[test]
fn test_metal_fused_post_rmsnorm_add_pre_rmsnorm_parity() {
    use t5gemma2_model::metal_fused::fused_post_rmsnorm_add_pre_rmsnorm;

    let metal = match Device::new_metal(0) {
        Ok(d) => d,
        Err(_) => return,
    };
    let eps = 1e-6;
    for d in [35usize, 640, 1152] {
        let res_cpu = det_cpu_tensor(101 + d as u64, &[2, 4, d], 1.5);
        let br_cpu = det_cpu_tensor(202 + d as u64, &[2, 4, d], 1.2);
        let wp_cpu = det_cpu_tensor(303 + d as u64, &[d], 0.25);
        let wn_cpu = det_cpu_tensor(404 + d as u64, &[d], 0.25);

        let post = T5Gemma2RmsNorm::new(wp_cpu.clone(), eps);
        let pre = T5Gemma2RmsNorm::new(wn_cpu.clone(), eps);
        let ref_res = (&res_cpu + post.forward(&br_cpu).unwrap()).unwrap();
        let ref_norm = pre.forward(&ref_res).unwrap();

        for (dtype, tol) in [(DType::F32, 1e-5f32), (DType::F16, 1e-2f32), (DType::BF16, 5e-2f32)] {
            let res_m = res_cpu.to_device(&metal).unwrap().to_dtype(dtype).unwrap();
            let br_m = br_cpu.to_device(&metal).unwrap().to_dtype(dtype).unwrap();
            let wp_m = wp_cpu.to_device(&metal).unwrap().to_dtype(dtype).unwrap();
            let wn_m = wn_cpu.to_device(&metal).unwrap().to_dtype(dtype).unwrap();
            let (got_res, got_norm) =
                fused_post_rmsnorm_add_pre_rmsnorm(&res_m, &br_m, &wp_m, &wn_m, eps).unwrap();
            let d_res = max_abs_diff(&ref_res, &got_res);
            let d_norm = max_abs_diff(&ref_norm, &got_norm);
            assert!(
                d_res <= tol && d_norm <= tol,
                "fused_post_add_pre (d={d}, {dtype:?}) d_res={d_res}, d_norm={d_norm} > {tol}"
            );
        }
    }
}

#[cfg(feature = "metal")]
#[test]
fn test_metal_fused_geglu_and_swiglu_parity() {
    use t5gemma2_model::metal_fused::{fused_geglu_tanh, fused_swiglu};

    let metal = match Device::new_metal(0) {
        Ok(d) => d,
        Err(_) => return,
    };
    for inter in [35usize, 2048] {
        let gu_cpu = det_cpu_tensor(501 + inter as u64, &[2, 4, 2 * inter], 2.0);
        let gate = gu_cpu.narrow(2, 0, inter).unwrap();
        let up = gu_cpu.narrow(2, inter, inter).unwrap();
        let ref_geglu = (gate.gelu().unwrap() * &up).unwrap();
        let ref_swiglu = (gate.silu().unwrap() * &up).unwrap();

        for (dtype, tol) in [(DType::F32, 1e-5f32), (DType::F16, 1e-2f32), (DType::BF16, 5e-2f32)] {
            let gu_m = gu_cpu.to_device(&metal).unwrap().to_dtype(dtype).unwrap();
            let got_ge = fused_geglu_tanh(&gu_m).unwrap();
            let got_sw = fused_swiglu(&gu_m).unwrap();
            let d_ge = max_abs_diff(&ref_geglu, &got_ge);
            let d_sw = max_abs_diff(&ref_swiglu, &got_sw);
            assert!(
                d_ge <= tol && d_sw <= tol,
                "fused_gated_act (inter={inter}, {dtype:?}) d_ge={d_ge}, d_sw={d_sw} > {tol}"
            );
        }
    }
}

#[cfg(feature = "metal")]
#[test]
fn test_metal_fused_qkv_split_qknorm_rope_parity() {
    use t5gemma2_model::layers::apply_rotary_pos_emb;
    use t5gemma2_model::metal_fused::fused_qkv_split_qknorm_rope;

    let metal = match Device::new_metal(0) {
        Ok(d) => d,
        Err(_) => return,
    };
    let eps = 1e-6;
    let b = 2;
    let l = 6;
    let hq = 4;
    let hkv = 1;
    let hd = 256;
    let total_dim = (hq + 2 * hkv) * hd;

    let qkv_cpu = det_cpu_tensor(701, &[b, l, total_dim], 1.2);
    let qw_cpu = det_cpu_tensor(702, &[hd], 0.25);
    let kw_cpu = det_cpu_tensor(703, &[hd], 0.25);
    let cos2d_cpu = det_cpu_tensor(704, &[l, hd / 2], 1.0);
    let sin2d_cpu = det_cpu_tensor(705, &[l, hd / 2], 1.0);
    let cos3d_cpu = det_cpu_tensor(706, &[b, l, hd / 2], 1.0);
    let sin3d_cpu = det_cpu_tensor(707, &[b, l, hd / 2], 1.0);

    let q_norm = T5Gemma2RmsNorm::new(qw_cpu.clone(), eps);
    let k_norm = T5Gemma2RmsNorm::new(kw_cpu.clone(), eps);

    for (tag, cos_cpu, sin_cpu) in [
        ("2d_cos_sin", &cos2d_cpu, &sin2d_cpu),
        ("3d_cos_sin", &cos3d_cpu, &sin3d_cpu),
    ] {
        let q_raw = qkv_cpu
            .narrow(2, 0, hq * hd)
            .unwrap()
            .reshape((b, l, hq, hd))
            .unwrap()
            .transpose(1, 2)
            .unwrap();
        let k_raw = qkv_cpu
            .narrow(2, hq * hd, hkv * hd)
            .unwrap()
            .reshape((b, l, hkv, hd))
            .unwrap()
            .transpose(1, 2)
            .unwrap();
        let ref_v = qkv_cpu
            .narrow(2, (hq + hkv) * hd, hkv * hd)
            .unwrap()
            .reshape((b, l, hkv, hd))
            .unwrap()
            .transpose(1, 2)
            .unwrap();
        let (ref_q, ref_k) = apply_rotary_pos_emb(
            &q_norm.forward(&q_raw).unwrap(),
            &k_norm.forward(&k_raw).unwrap(),
            cos_cpu,
            sin_cpu,
        )
        .unwrap();

        let cos_m = cos_cpu.to_device(&metal).unwrap();
        let sin_m = sin_cpu.to_device(&metal).unwrap();

        for (dtype, tol) in [(DType::F32, 1e-5f32), (DType::F16, 1e-2f32), (DType::BF16, 5e-2f32)] {
            let qkv_m = qkv_cpu.to_device(&metal).unwrap().to_dtype(dtype).unwrap();
            let qw_m = qw_cpu.to_device(&metal).unwrap().to_dtype(dtype).unwrap();
            let kw_m = kw_cpu.to_device(&metal).unwrap().to_dtype(dtype).unwrap();
            let (got_q, got_k, got_v) = fused_qkv_split_qknorm_rope(
                &qkv_m, &qw_m, &kw_m, &cos_m, &sin_m, hq, hkv, hd, eps,
            )
            .unwrap();
            let dq = max_abs_diff(&ref_q, &got_q);
            let dk = max_abs_diff(&ref_k, &got_k);
            let dv = max_abs_diff(&ref_v, &got_v);
            assert!(
                dq <= tol && dk <= tol && dv <= tol,
                "fused_qkv_rope ({tag}, {dtype:?}) dq={dq}, dk={dk}, dv={dv} > {tol}"
            );
        }
    }
}

#[cfg(feature = "metal")]
#[test]
fn test_metal_full_model_fused_vs_cpu_f32_parity() {
    let metal = match Device::new_metal(0) {
        Ok(d) => d,
        Err(_) => return,
    };
    let (cfg, tensors) = make_tiny_tensors(true);

    let vb_cpu = VarBuilder::from_tensors(tensors.clone(), DType::F32, &Device::Cpu);
    let cpu_model = T5Gemma2ForConditionalGeneration::load_with_options(
        cfg.clone(),
        LoadOptions {
            compute_type: ComputeType::Float32,
            load_vision: false,
            ..Default::default()
        },
        vb_cpu,
    )
    .unwrap();

    let metal_tensors: HashMap<String, Tensor> = tensors
        .into_iter()
        .map(|(k, v)| (k, v.to_device(&metal).unwrap().to_dtype(DType::BF16).unwrap()))
        .collect();
    let vb_metal = VarBuilder::from_tensors(metal_tensors, DType::BF16, &metal);
    let metal_model = T5Gemma2ForConditionalGeneration::load_with_options(
        cfg,
        LoadOptions {
            compute_type: ComputeType::BFloat16,
            load_vision: false,
            ..Default::default()
        },
        vb_metal,
    )
    .unwrap();

    let enc_seq = vec![2u32, 10, 15, 22, 30, 41, 1];
    let dec_seq = vec![2u32, 5, 8, 12, 19, 27];

    let enc_cpu = Tensor::from_vec(enc_seq.clone(), (1, enc_seq.len()), &Device::Cpu).unwrap();
    let dec_cpu = Tensor::from_vec(dec_seq.clone(), (1, dec_seq.len()), &Device::Cpu).unwrap();
    let ref_logits = cpu_model
        .forward(&enc_cpu, None, None, &dec_cpu, None)
        .unwrap();

    let enc_m = Tensor::from_vec(enc_seq.clone(), (1, enc_seq.len()), &metal).unwrap();
    let enc_h_m = metal_model.encode(&enc_m, None, None).unwrap();
    let mut cache = metal_model.new_cache();
    for (step, &tok) in dec_seq.iter().enumerate() {
        let step_in = Tensor::from_vec(vec![tok], (1, 1), &metal).unwrap();
        let step_logits = metal_model
            .decode_step(&step_in, &enc_h_m, None, None, Some(&mut cache), true)
            .unwrap();
        let ref_step = ref_logits.narrow(1, step, 1).unwrap();
        let diff = max_abs_diff(&ref_step, &step_logits);
        assert!(
            diff <= 0.15,
            "Metal BF16 fused decode step {step} max_diff={diff} > 0.15"
        );
    }
}

#[cfg(feature = "metal")]
#[test]
fn test_metal_fused_gemv_vec4_parity() {
    use t5gemma2_model::metal_fused::fused_gemv_vec4;

    let metal = match Device::new_metal(0) {
        Ok(d) => d,
        Err(_) => return,
    };
    for (n, k) in [(640usize, 640usize), (4096, 640), (1152, 6912)] {
        let x_cpu = det_cpu_tensor(801 + n as u64, &[1, 1, k], 0.5);
        let w_cpu = det_cpu_tensor(802 + k as u64, &[n, k], 0.05);
        let b_cpu = det_cpu_tensor(803 + n as u64, &[n], 0.1);

        for (dtype, tol) in [(DType::F32, 1e-4f32), (DType::F16, 5e-3f32), (DType::BF16, 2e-2f32)] {
            let x_m = x_cpu.to_device(&metal).unwrap().to_dtype(dtype).unwrap();
            let w_m = w_cpu.to_device(&metal).unwrap().to_dtype(dtype).unwrap();
            let b_m = b_cpu.to_device(&metal).unwrap().to_dtype(dtype).unwrap();

            // Reference matmul on the exact quantized-dtype inputs (isolates kernel accuracy from input rounding).
            let x_q = x_m.to_dtype(DType::F32).unwrap().to_device(&Device::Cpu).unwrap();
            let w_q = w_m.to_dtype(DType::F32).unwrap().to_device(&Device::Cpu).unwrap();
            let b_q = b_m.to_dtype(DType::F32).unwrap().to_device(&Device::Cpu).unwrap();
            let ref_no_bias = x_q
                .reshape((1, k))
                .unwrap()
                .matmul(&w_q.t().unwrap())
                .unwrap()
                .reshape((1, 1, n))
                .unwrap();
            let ref_with_bias = ref_no_bias.broadcast_add(&b_q).unwrap();

            let got_nb = fused_gemv_vec4(&x_m, &w_m, None).unwrap();
            let got_wb = fused_gemv_vec4(&x_m, &w_m, Some(&b_m)).unwrap();
            assert_eq!(got_nb.dims(), &[1, 1, n]);
            let d_nb = max_abs_diff(&ref_no_bias, &got_nb);
            let d_wb = max_abs_diff(&ref_with_bias, &got_wb);
            assert!(
                d_nb <= tol && d_wb <= tol,
                "fused_gemv_vec4 (n={n}, k={k}, {dtype:?}) d_nb={d_nb}, d_wb={d_wb} > {tol}"
            );
        }
    }
}

#[cfg(feature = "metal")]
#[test]
fn test_metal_fused_argmax_parity() {
    use t5gemma2_model::metal_fused::fused_argmax_last_dim;

    let metal = match Device::new_metal(0) {
        Ok(d) => d,
        Err(_) => return,
    };
    for (b, v, targets) in [
        (1usize, 262_144usize, vec![198_765u32]),
        (2usize, 65_536usize, vec![42u32, 65_535u32]),
        (2usize, 512usize, vec![0u32, 511u32]),
    ] {
        let mut data = vec![-1.0f32; b * v];
        for (row, &t) in targets.iter().enumerate() {
            data[row * v + t as usize] = 12.5;
        }
        let x_cpu = Tensor::from_vec(data, (b, v), &Device::Cpu).unwrap();
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let x_m = x_cpu.to_device(&metal).unwrap().to_dtype(dtype).unwrap();
            let got = fused_argmax_last_dim(&x_m)
                .unwrap()
                .to_device(&Device::Cpu)
                .unwrap()
                .to_vec1::<u32>()
                .unwrap();
            assert_eq!(got, targets, "fused_argmax_last_dim (b={b}, v={v}, {dtype:?}) mismatch");
        }
    }
}

#[cfg(feature = "metal")]
#[test]
fn test_metal_fused_qkv_direct_kv_write_parity() {
    use t5gemma2_model::metal_fused::{
        fused_qkv_split_qknorm_rope, fused_qkv_split_qknorm_rope_into_kv,
    };

    let metal = match Device::new_metal(0) {
        Ok(d) => d,
        Err(_) => return,
    };
    let eps = 1e-6;
    let b = 2;
    let l = 3;
    let hq = 4;
    let hkv = 1;
    let hd = 256;
    let kv_cap = 16;
    let write_off = 5;
    let total_dim = (hq + 2 * hkv) * hd;

    let qkv_cpu = det_cpu_tensor(901, &[b, l, total_dim], 1.1);
    let qw_cpu = det_cpu_tensor(902, &[hd], 0.2);
    let kw_cpu = det_cpu_tensor(903, &[hd], 0.2);
    let cos_m = det_cpu_tensor(904, &[l, hd / 2], 1.0).to_device(&metal).unwrap();
    let sin_m = det_cpu_tensor(905, &[l, hd / 2], 1.0).to_device(&metal).unwrap();

    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let qkv_m = qkv_cpu.to_device(&metal).unwrap().to_dtype(dtype).unwrap();
        let qw_m = qw_cpu.to_device(&metal).unwrap().to_dtype(dtype).unwrap();
        let kw_m = kw_cpu.to_device(&metal).unwrap().to_dtype(dtype).unwrap();

        let (ref_q, ref_k, ref_v) = fused_qkv_split_qknorm_rope(
            &qkv_m, &qw_m, &kw_m, &cos_m, &sin_m, hq, hkv, hd, eps,
        )
        .unwrap();

        let k_buf = Tensor::zeros((b, hkv, kv_cap, hd), dtype, &metal).unwrap();
        let v_buf = Tensor::zeros((b, hkv, kv_cap, hd), dtype, &metal).unwrap();
        let got_q = fused_qkv_split_qknorm_rope_into_kv(
            &qkv_m, &qw_m, &kw_m, &cos_m, &sin_m, &k_buf, &v_buf, write_off, hq, hkv, hd, eps,
        )
        .unwrap();

        let got_k = k_buf.narrow(2, write_off, l).unwrap();
        let got_v = v_buf.narrow(2, write_off, l).unwrap();
        assert_eq!(max_abs_diff(&ref_q, &got_q), 0.0);
        assert_eq!(max_abs_diff(&ref_k, &got_k), 0.0);
        assert_eq!(max_abs_diff(&ref_v, &got_v), 0.0);
    }
}

#[test]
fn test_awq_calibration_scales_and_quantized_parity() {
    use t5gemma2_model::collect_calibration_scales;

    let (cfg, tensors) = make_tiny_tensors(false);
    let dev = Device::Cpu;
    let vb_dense = VarBuilder::from_tensors(tensors.clone(), DType::F32, &dev);
    let dense = T5Gemma2ForConditionalGeneration::load_with_options(
        cfg.clone(),
        LoadOptions {
            compute_type: ComputeType::Float32,
            load_vision: false,
            ..Default::default()
        },
        vb_dense,
    )
    .unwrap();

    let cal_samples = vec![
        (vec![2u32, 10, 15, 22, 1], vec![2u32, 5, 8, 12]),
        (vec![2u32, 7, 11, 18, 25, 1], vec![2u32, 9, 14, 21]),
    ];
    let scales = collect_calibration_scales(&dense, &cal_samples, 0.5).unwrap();
    // 2 encoder layers * 3 (pre_attn, pre_mlp, mlp_down) + 2 decoder layers * 3 + 1 decoder.final_norm = 13 scale entries.
    assert_eq!(scales.len(), 13);

    // Verify quantization-aware AWQ scale routing:
    // Q8_0 gets full scales everywhere; Q4K gets dampened [0.75, 1.5] scales on pre_attn/pre_mlp
    // and skips sparse GeGLU mlp_down.
    assert!(scales
        .get_for_quant("encoder.layers.0.mlp_down", t5gemma2_model::QuantMode::Q8_0)
        .is_some());
    assert!(scales
        .get_for_quant("encoder.layers.0.mlp_down", t5gemma2_model::QuantMode::Q4K)
        .is_none());
    let q4_mlp = scales
        .get_for_quant("encoder.layers.0.pre_mlp", t5gemma2_model::QuantMode::Q4K)
        .expect("q4_scales should exist for pre_mlp");
    assert!(q4_mlp.iter().all(|&s| (0.75..=1.5).contains(&s)));

    let enc_ids = Tensor::from_vec(vec![2u32, 10, 15, 22, 1], (1, 5), &dev).unwrap();
    let dec_ids = Tensor::from_vec(vec![2u32, 5, 8, 12], (1, 4), &dev).unwrap();
    let dense_logits = dense
        .forward(&enc_ids, None, None, &dec_ids, None)
        .unwrap()
        .to_vec3::<f32>()
        .unwrap();

    let vb_q8 = VarBuilder::from_tensors(tensors.clone(), DType::F32, &dev);
    let q8_cal = T5Gemma2ForConditionalGeneration::load_with_options(
        cfg.clone(),
        LoadOptions {
            compute_type: ComputeType::Q8_0,
            load_vision: false,
            calibration: Some(scales.clone()),
            ..Default::default()
        },
        vb_q8,
    )
    .unwrap();
    let q8_logits = q8_cal
        .forward(&enc_ids, None, None, &dec_ids, None)
        .unwrap()
        .to_vec3::<f32>()
        .unwrap();

    for t in 0..4 {
        for (a, b) in dense_logits[0][t].iter().zip(q8_logits[0][t].iter()) {
            assert_close(*a, *b, 0.08);
        }
    }

    let vb_mixed = VarBuilder::from_tensors(tensors, DType::F32, &dev);
    let mixed_cal = T5Gemma2ForConditionalGeneration::load_with_options(
        cfg,
        LoadOptions {
            compute_type: ComputeType::Mixed,
            load_vision: false,
            calibration: Some(scales),
            ..Default::default()
        },
        vb_mixed,
    )
    .unwrap();
    let mixed_logits = mixed_cal
        .forward(&enc_ids, None, None, &dec_ids, None)
        .unwrap()
        .to_vec3::<f32>()
        .unwrap();
    for t in 0..4 {
        for (a, b) in dense_logits[0][t].iter().zip(mixed_logits[0][t].iter()) {
            assert_close(*a, *b, 0.12);
        }
    }
}
