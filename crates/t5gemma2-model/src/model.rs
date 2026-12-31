use std::path::Path;

use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::VarBuilder;

use crate::calibrate::scale_linear_weight_cols;
use crate::config::{ComputeType, LoadOptions, T5Gemma2Config};
use crate::decoder::T5Gemma2Decoder;
use crate::encoder::T5Gemma2Encoder;
use crate::hooks::{trace_tensor_op, ModelHook, NoopHook, OpKind};
use crate::kv_cache::EncoderDecoderCache;
use crate::quant::{LinearLayer, QuantMode};

/// Live GPU VRAM currently allocated/used by the backend:
/// - Metal: `current_allocated_size()` (process-local Metal buffer allocations).
/// - CUDA: `total - free` from `cuMemGetInfo` (device-wide live VRAM usage).
/// Returns `None` on CPU or backends without a live allocation query.
pub fn gpu_allocated_bytes(device: &Device) -> Option<usize> {
    #[cfg(feature = "metal")]
    if let Device::Metal(m) = device {
        return Some(m.metal_device().current_allocated_size());
    }
    #[cfg(feature = "cuda")]
    if let Device::Cuda(c) = device {
        let _ = c.cuda_stream().context().bind_to_thread();
        if let Ok((free, total)) =
            candle_core::cuda_backend::cudarc::driver::result::mem_get_info()
        {
            return Some(total.saturating_sub(free));
        }
    }
    let _ = device;
    None
}

/// Full T5Gemma 2 sequence-to-sequence conditional generation model
/// (multimodal encoder + merged-attention decoder + optionally tied/quantized LM head).
#[derive(Debug, Clone)]
pub struct T5Gemma2ForConditionalGeneration {
    pub config: T5Gemma2Config,
    pub encoder: T5Gemma2Encoder,
    pub decoder: T5Gemma2Decoder,
    lm_head: LinearLayer,
    final_logit_softcapping: Option<f64>,
    quant_mode: QuantMode,
    lm_head_q8: bool,
    device: Device,
    dtype: DType,
}

impl T5Gemma2ForConditionalGeneration {
    pub fn load(config: T5Gemma2Config, vb: VarBuilder) -> anyhow::Result<Self> {
        Self::load_with_options(config, LoadOptions::default(), vb)
    }

    pub fn load_with_options(
        config: T5Gemma2Config,
        options: LoadOptions,
        vb: VarBuilder,
    ) -> anyhow::Result<Self> {
        let device = vb.device().clone();
        Self::load_with_options_onto(config, options, vb, &device)
    }

    pub fn load_with_options_onto(
        config: T5Gemma2Config,
        options: LoadOptions,
        vb: VarBuilder,
        target_device: &Device,
    ) -> anyhow::Result<Self> {
        let device = target_device.clone();
        let dtype = vb.dtype();
        let quant_mode = options.compute_type.quant_mode();
        // For Q4K / Mixed (GGUF Q4_K_M convention) and explicit `--lm-head-q8`, keep the 262k-vocab
        // `lm_head` in `Q8_0` rather than `Q4_0` to preserve logit/argmax alignment with BF16.
        let lm_head_quant = if (options.lm_head_q8 && !quant_mode.is_quantized())
            || matches!(quant_mode, QuantMode::Q4K | QuantMode::Mixed)
        {
            QuantMode::Q8_0
        } else {
            quant_mode
        };
        let offload_embed_to_cpu = quant_mode.is_quantized() || options.lm_head_q8;
        let calibration = options.calibration.as_ref();
        let eoi = config.resolved_eoi_token_index();

        let model_vb = if vb.contains_tensor("model.encoder.embed_tokens.weight")
            || vb.contains_tensor("model.encoder.text_model.embed_tokens.weight")
        {
            vb.pp("model")
        } else {
            vb.clone()
        };

        let (encoder, raw_embed_weight) = T5Gemma2Encoder::load(
            &config.encoder,
            eoi,
            quant_mode,
            offload_embed_to_cpu,
            options.load_vision,
            calibration,
            &device,
            model_vb.pp("encoder"),
        )?;
        let decoder = T5Gemma2Decoder::load(
            &config.decoder,
            eoi,
            Some(encoder.embed_tokens()),
            quant_mode,
            offload_embed_to_cpu,
            lm_head_quant.is_quantized(),
            calibration,
            &device,
            model_vb.pp("decoder"),
        )?;

        let mut lm_head_weight = if config.tie_word_embeddings
            || !vb.contains_tensor("lm_head.out_proj.weight")
        {
            raw_embed_weight
                .or_else(|| encoder.embed_tokens().dense_weight().cloned())
                .ok_or_else(|| anyhow::anyhow!("missing tied embed_tokens weight for lm_head"))?
        } else {
            vb.get(
                (config.decoder.vocab_size, config.decoder.hidden_size),
                "lm_head.out_proj.weight",
            )?
        };
        if lm_head_quant.is_quantized() {
            if let Some(s) = calibration.and_then(|c| c.get("decoder.final_norm")) {
                lm_head_weight = scale_linear_weight_cols(&lm_head_weight, s)?;
            }
        }
        let lm_head = LinearLayer::from_dense_weight(lm_head_weight, None, lm_head_quant, &device)?;

        Ok(Self {
            final_logit_softcapping: config.decoder.final_logit_softcapping,
            config,
            encoder,
            decoder,
            lm_head,
            quant_mode,
            lm_head_q8: options.lm_head_q8 && !quant_mode.is_quantized(),
            device,
            dtype,
        })
    }

    /// Load a Hugging Face T5Gemma 2 checkpoint directory containing `config.json` and
    /// `model.safetensors` (or sharded `model-*-of-*.safetensors`).
    pub fn from_dir(
        model_dir: impl AsRef<Path>,
        device: &Device,
        compute_type: ComputeType,
    ) -> anyhow::Result<Self> {
        Self::from_dir_with_options(
            model_dir,
            device,
            LoadOptions {
                compute_type,
                load_vision: false,
                lm_head_q8: false,
                calibration: None,
            },
        )
    }

    pub fn from_dir_with_options(
        model_dir: impl AsRef<Path>,
        device: &Device,
        options: LoadOptions,
    ) -> anyhow::Result<Self> {
        let dir = model_dir.as_ref();
        let config = T5Gemma2Config::from_file(dir.join("config.json"))?;
        let dtype = options.compute_type.resolve_dtype(device);
        let weight_files = discover_safetensors(dir)?;
        if weight_files.is_empty() {
            anyhow::bail!("No .safetensors files found in {}", dir.display());
        }
        let file_refs: Vec<&Path> = weight_files.iter().map(|p| p.as_path()).collect();
        // Stage mmap'd weights on CPU when vision is disabled so raw weights, QKV/gate_up concats,
        // AWQ scaling, and quantization inputs never allocate temporary GPU VRAM buffers.
        let stage_device = if options.load_vision {
            device
        } else {
            &Device::Cpu
        };
        // SAFETY: weights files remain immutable for the lifetime of the loaded model.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&file_refs, dtype, stage_device)? };
        Self::load_with_options_onto(config, options, vb, device)
    }

    pub fn quant_mode(&self) -> QuantMode {
        self.quant_mode
    }

    /// Approximate resident text-backbone + LM head weight footprint in bytes (CPU + GPU).
    pub fn text_weight_bytes(&self) -> usize {
        let mut total = self.encoder.text_model.weight_bytes() + self.decoder.weight_bytes();
        // When quantized (or lm_head_q8), lm_head holds its own quantized copy; when dense & tied, it shares embed_tokens.
        if self.quant_mode.is_quantized() || self.lm_head_q8 || !self.config.tie_word_embeddings {
            total += self.lm_head.weight_bytes();
        }
        total
    }

    /// Approximate GPU-resident text-backbone + LM head weight footprint in bytes (excludes CPU embeddings).
    pub fn gpu_text_weight_bytes(&self) -> usize {
        let mut total = self.encoder.text_model.gpu_weight_bytes() + self.decoder.weight_bytes();
        if self.quant_mode.is_quantized() || self.lm_head_q8 || !self.config.tie_word_embeddings {
            total += self.lm_head.weight_bytes();
        }
        total
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn new_cache(&self) -> EncoderDecoderCache {
        self.decoder.new_cache()
    }

    pub fn encode(
        &self,
        input_ids: &Tensor,
        attention_mask: Option<&[Vec<u32>]>,
        pixel_values: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.encoder.forward(input_ids, attention_mask, pixel_values)
    }

    pub fn encode_with_hook<H: ModelHook>(
        &self,
        input_ids: &Tensor,
        attention_mask: Option<&[Vec<u32>]>,
        pixel_values: Option<&Tensor>,
        hook: &mut H,
    ) -> Result<Tensor> {
        self.encoder
            .forward_with_hook(input_ids, attention_mask, pixel_values, None, hook)
    }

    /// Run one decoder step and project logits.
    ///
    /// When `last_token_only` is `true`, only the last sequence position is passed through
    /// the 262k-vocab `lm_head`, returning shape `[B, 1, vocab_size]`.
    pub fn decode_step(
        &self,
        decoder_input_ids: &Tensor,
        encoder_hidden_states: &Tensor,
        decoder_attention_mask: Option<&[Vec<u32>]>,
        encoder_attention_mask: Option<&[Vec<u32>]>,
        cache: Option<&mut EncoderDecoderCache>,
        last_token_only: bool,
    ) -> Result<Tensor> {
        let mut hook = NoopHook;
        self.decode_step_with_hook(
            decoder_input_ids,
            encoder_hidden_states,
            decoder_attention_mask,
            encoder_attention_mask,
            cache,
            last_token_only,
            &mut hook,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode_step_with_hook<H: ModelHook>(
        &self,
        decoder_input_ids: &Tensor,
        encoder_hidden_states: &Tensor,
        decoder_attention_mask: Option<&[Vec<u32>]>,
        encoder_attention_mask: Option<&[Vec<u32>]>,
        cache: Option<&mut EncoderDecoderCache>,
        last_token_only: bool,
        hook: &mut H,
    ) -> Result<Tensor> {
        let mut hidden = self.decoder.forward_with_hook(
            decoder_input_ids,
            encoder_hidden_states,
            decoder_attention_mask,
            encoder_attention_mask,
            cache,
            None,
            hook,
        )?;
        if last_token_only {
            let l = hidden.dim(1)?;
            hidden = hidden.narrow(1, l - 1, 1)?;
        }
        trace_tensor_op(hook, "decoder", None, None, OpKind::LmHead, || {
            let mut logits = self.lm_head.forward(&hidden)?;
            if let Some(cap) = self.final_logit_softcapping {
                logits = ((logits / cap)?.tanh()? * cap)?;
            }
            Ok(logits)
        })
    }

    /// Full encoder + decoder forward pass (without caching).
    pub fn forward(
        &self,
        input_ids: &Tensor,
        attention_mask: Option<&[Vec<u32>]>,
        pixel_values: Option<&Tensor>,
        decoder_input_ids: &Tensor,
        decoder_attention_mask: Option<&[Vec<u32>]>,
    ) -> Result<Tensor> {
        let enc_hidden = self.encode(input_ids, attention_mask, pixel_values)?;
        self.decode_step(
            decoder_input_ids,
            &enc_hidden,
            decoder_attention_mask,
            attention_mask,
            None,
            false,
        )
    }
}

fn discover_safetensors(dir: &Path) -> anyhow::Result<Vec<std::path::PathBuf>> {
    let single = dir.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}
