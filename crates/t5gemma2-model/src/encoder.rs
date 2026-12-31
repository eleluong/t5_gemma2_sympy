use std::collections::HashMap;

use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::VarBuilder;

use crate::calibrate::{scale_linear_weight_cols, CalibrationScales};
use crate::config::{LayerType, T5Gemma2EncoderConfig, T5Gemma2TextConfig};
use crate::hooks::{trace_tensor_op, ModelHook, NoopHook, OpKind};
use crate::layers::{
    attention_forward_with_window, fused_post_rmsnorm_add_pre_rmsnorm,
    fused_qkv_split_qknorm_rope, SlidingWindow, T5Gemma2Mlp, T5Gemma2RmsNorm,
    T5Gemma2RotaryEmbedding, T5Gemma2ScaledWordEmbedding,
};
use crate::masks::build_encoder_masks;
use crate::quant::{LinearLayer, QuantMode};
use crate::vision::{SiglipVisionModel, T5Gemma2MultiModalProjector};

#[derive(Debug, Clone)]
struct T5Gemma2SelfAttention {
    qkv_proj: LinearLayer,
    o_proj: LinearLayer,
    q_norm: T5Gemma2RmsNorm,
    k_norm: T5Gemma2RmsNorm,
    layer_idx: usize,
    layer_type: LayerType,
    num_heads: usize,
    num_kv_heads: usize,
    num_kv_groups: usize,
    head_dim: usize,
    scaling: f64,
    softcap: Option<f64>,
}

impl T5Gemma2SelfAttention {
    fn load(
        config: &T5Gemma2TextConfig,
        layer_idx: usize,
        quant_mode: QuantMode,
        input_scales: Option<&[f32]>,
        target_device: &Device,
        vb: VarBuilder,
    ) -> Result<Self> {
        let head_dim = config.head_dim;
        let num_heads = config.num_attention_heads;
        let num_kv_heads = config.num_key_value_heads;
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let q_w = vb.pp("q_proj").get((q_dim, config.hidden_size), "weight")?;
        let k_w = vb.pp("k_proj").get((kv_dim, config.hidden_size), "weight")?;
        let v_w = vb.pp("v_proj").get((kv_dim, config.hidden_size), "weight")?;
        let mut qkv_w = Tensor::cat(&[&q_w, &k_w, &v_w], 0)?;
        if let Some(s) = input_scales {
            qkv_w = scale_linear_weight_cols(&qkv_w, s)?;
        }
        let qkv_b = if config.attention_bias {
            let q_b = vb.pp("q_proj").get(q_dim, "bias")?;
            let k_b = vb.pp("k_proj").get(kv_dim, "bias")?;
            let v_b = vb.pp("v_proj").get(kv_dim, "bias")?;
            Some(Tensor::cat(&[&q_b, &k_b, &v_b], 0)?)
        } else {
            None
        };
        let qkv_proj = LinearLayer::from_dense_weight(qkv_w, qkv_b, quant_mode, target_device)?;
        let o_proj = LinearLayer::load(
            q_dim,
            config.hidden_size,
            config.attention_bias,
            quant_mode,
            target_device,
            vb.pp("o_proj"),
        )?;
        let q_norm =
            T5Gemma2RmsNorm::load(head_dim, config.rms_norm_eps, target_device, vb.pp("q_norm"))?;
        let k_norm =
            T5Gemma2RmsNorm::load(head_dim, config.rms_norm_eps, target_device, vb.pp("k_norm"))?;
        Ok(Self {
            qkv_proj,
            o_proj,
            q_norm,
            k_norm,
            layer_idx,
            layer_type: config.layer_type(layer_idx),
            num_heads,
            num_kv_heads,
            num_kv_groups: config.num_key_value_groups(),
            head_dim,
            scaling: config.attn_scaling(),
            softcap: config.attn_logit_softcapping,
        })
    }

    fn forward_with_hook<H: ModelHook>(
        &self,
        xs: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
        window: Option<SlidingWindow>,
        hook: &mut H,
    ) -> Result<Tensor> {
        let (b, l, _) = xs.dims3()?;
        let is_sliding = Some(self.layer_type.is_sliding());
        let qkv = trace_tensor_op(hook, "encoder", Some(self.layer_idx), is_sliding, OpKind::QkvProj, || {
            self.qkv_proj.forward(xs)
        })?;
        let (q, k, v) = trace_tensor_op(hook, "encoder", Some(self.layer_idx), is_sliding, OpKind::QkNorm, || {
            fused_qkv_split_qknorm_rope(
                &qkv,
                &self.q_norm,
                &self.k_norm,
                cos,
                sin,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
            )
        })?;
        let attn = trace_tensor_op(hook, "encoder", Some(self.layer_idx), is_sliding, OpKind::AttnCore, || {
            attention_forward_with_window(
                &q,
                &k,
                &v,
                mask,
                window,
                self.scaling,
                self.softcap,
                self.num_kv_groups,
            )
        })?;
        let out = attn
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, l, self.num_heads * self.head_dim))?;
        trace_tensor_op(hook, "encoder", Some(self.layer_idx), is_sliding, OpKind::AttnProj, || {
            self.o_proj.forward(&out)
        })
    }
}

#[derive(Debug, Clone)]
struct T5Gemma2EncoderLayer {
    self_attn: T5Gemma2SelfAttention,
    pre_self_attn_layernorm: T5Gemma2RmsNorm,
    post_self_attn_layernorm: T5Gemma2RmsNorm,
    mlp: T5Gemma2Mlp,
    pre_feedforward_layernorm: T5Gemma2RmsNorm,
    post_feedforward_layernorm: T5Gemma2RmsNorm,
    layer_idx: usize,
    layer_type: LayerType,
}

impl T5Gemma2EncoderLayer {
    fn load(
        config: &T5Gemma2TextConfig,
        layer_idx: usize,
        quant_mode: QuantMode,
        calibration: Option<&CalibrationScales>,
        target_device: &Device,
        vb: VarBuilder,
    ) -> Result<Self> {
        let attn_scales = if quant_mode.is_quantized() {
            calibration.and_then(|c| c.get(&format!("encoder.layers.{layer_idx}.pre_attn")))
        } else {
            None
        };
        let mlp_scales = if quant_mode.is_quantized() {
            calibration.and_then(|c| c.get(&format!("encoder.layers.{layer_idx}.pre_mlp")))
        } else {
            None
        };
        let down_key = format!("encoder.layers.{layer_idx}.mlp_down");
        let down_scales = if quant_mode.is_quantized() {
            calibration.and_then(|c| c.get(&down_key))
        } else {
            None
        };
        let layer_type = config.layer_type(layer_idx);
        let (attn_quant, gate_up_quant, down_quant) = if matches!(quant_mode, QuantMode::Mixed) {
            let is_sensitive = layer_idx == 0
                || layer_idx + 1 == config.num_hidden_layers
                || layer_type == LayerType::FullAttention;
            let down_promoted = calibration.map(|c| c.is_promoted_to_q8(&down_key)).unwrap_or(false);
            let gu_q = if is_sensitive { QuantMode::Q8_0 } else { QuantMode::Q4K };
            let dn_q = if is_sensitive || down_promoted { QuantMode::Q8_0 } else { QuantMode::Q4K };
            (QuantMode::Q8_0, gu_q, dn_q)
        } else {
            (quant_mode, quant_mode, quant_mode)
        };
        let self_attn = T5Gemma2SelfAttention::load(
            config,
            layer_idx,
            attn_quant,
            attn_scales,
            target_device,
            vb.pp("self_attn"),
        )?;
        let pre_self_attn_layernorm = T5Gemma2RmsNorm::load_scaled(
            config.hidden_size,
            config.rms_norm_eps,
            attn_scales,
            target_device,
            vb.pp("pre_self_attn_layernorm"),
        )?;
        let post_self_attn_layernorm = T5Gemma2RmsNorm::load(
            config.hidden_size,
            config.rms_norm_eps,
            target_device,
            vb.pp("post_self_attn_layernorm"),
        )?;
        let mlp = T5Gemma2Mlp::load_scaled(
            config,
            gate_up_quant,
            down_quant,
            mlp_scales,
            down_scales,
            target_device,
            vb.pp("mlp"),
        )?;
        let pre_feedforward_layernorm = T5Gemma2RmsNorm::load_scaled(
            config.hidden_size,
            config.rms_norm_eps,
            mlp_scales,
            target_device,
            vb.pp("pre_feedforward_layernorm"),
        )?;
        let post_feedforward_layernorm = T5Gemma2RmsNorm::load(
            config.hidden_size,
            config.rms_norm_eps,
            target_device,
            vb.pp("post_feedforward_layernorm"),
        )?;
        Ok(Self {
            self_attn,
            pre_self_attn_layernorm,
            post_self_attn_layernorm,
            mlp,
            pre_feedforward_layernorm,
            post_feedforward_layernorm,
            layer_idx,
            layer_type: config.layer_type(layer_idx),
        })
    }

    /// Run one encoder layer given `(residual, pre_attn_normed)` and the next norm
    /// (`next_layer.pre_self_attn_layernorm` or final `encoder.norm`), returning
    /// `(new_residual, next_normed)`.
    #[allow(clippy::too_many_arguments)]
    fn forward_fused_with_hook<H: ModelHook>(
        &self,
        res: &Tensor,
        normed_in: &Tensor,
        next_norm: &T5Gemma2RmsNorm,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
        window: Option<SlidingWindow>,
        hook: &mut H,
    ) -> Result<(Tensor, Tensor)> {
        let is_sliding = Some(self.layer_type.is_sliding());
        let attn_out = self
            .self_attn
            .forward_with_hook(normed_in, cos, sin, mask, window, hook)?;
        let (res_mid, mlp_in) = trace_tensor_op(
            hook,
            "encoder",
            Some(self.layer_idx),
            is_sliding,
            OpKind::PostAttnNorm,
            || {
                fused_post_rmsnorm_add_pre_rmsnorm(
                    res,
                    &attn_out,
                    &self.post_self_attn_layernorm,
                    &self.pre_feedforward_layernorm,
                )
            },
        )?;
        if hook.wants_tensor_tap("encoder", Some(self.layer_idx), OpKind::PreMlpNorm) {
            hook.on_tensor_tap("encoder", Some(self.layer_idx), OpKind::PreMlpNorm, &mlp_in);
        }
        let mlp_out = if hook.wants_tensor_tap("encoder", Some(self.layer_idx), OpKind::MlpDownInput) {
            let (out, down_in) = self.mlp.forward_with_down_in(&mlp_in)?;
            hook.on_tensor_tap("encoder", Some(self.layer_idx), OpKind::MlpDownInput, &down_in);
            out
        } else {
            trace_tensor_op(hook, "encoder", Some(self.layer_idx), is_sliding, OpKind::Mlp, || {
                self.mlp.forward(&mlp_in)
            })?
        };
        trace_tensor_op(
            hook,
            "encoder",
            Some(self.layer_idx),
            is_sliding,
            OpKind::PostMlpNorm,
            || {
                fused_post_rmsnorm_add_pre_rmsnorm(
                    &res_mid,
                    &mlp_out,
                    &self.post_feedforward_layernorm,
                    next_norm,
                )
            },
        )
    }
}

/// Bidirectional Gemma-3 style text encoder (`T5Gemma2TextEncoder`).
#[derive(Debug, Clone)]
pub struct T5Gemma2TextEncoder {
    config: T5Gemma2TextConfig,
    embed_tokens: T5Gemma2ScaledWordEmbedding,
    layers: Vec<T5Gemma2EncoderLayer>,
    norm: T5Gemma2RmsNorm,
    rotary_emb: T5Gemma2RotaryEmbedding,
}

impl T5Gemma2TextEncoder {
    pub fn load(
        config: &T5Gemma2TextConfig,
        eoi_token_index: u32,
        quant_mode: QuantMode,
        offload_embed_to_cpu: bool,
        calibration: Option<&CalibrationScales>,
        target_device: &Device,
        vb: VarBuilder,
    ) -> Result<(Self, Option<Tensor>)> {
        let embed_scale = (config.hidden_size as f64).sqrt();
        let (embed_tokens, raw_embed_weight) = T5Gemma2ScaledWordEmbedding::load(
            config.vocab_size,
            config.hidden_size,
            embed_scale,
            eoi_token_index,
            offload_embed_to_cpu,
            target_device,
            vb.pp("embed_tokens"),
        )?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(T5Gemma2EncoderLayer::load(
                config,
                i,
                quant_mode,
                calibration,
                target_device,
                vb.pp(format!("layers.{i}")),
            )?);
        }
        let norm = T5Gemma2RmsNorm::load(
            config.hidden_size,
            config.rms_norm_eps,
            target_device,
            vb.pp("norm"),
        )?;
        let rotary_emb = T5Gemma2RotaryEmbedding::new(config, target_device)?;
        Ok((
            Self {
                config: config.clone(),
                embed_tokens,
                layers,
                norm,
                rotary_emb,
            },
            raw_embed_weight,
        ))
    }

    pub fn embed_tokens(&self) -> &T5Gemma2ScaledWordEmbedding {
        &self.embed_tokens
    }

    pub fn weight_bytes(&self) -> usize {
        let emb_bytes = self.embed_tokens.weight_bytes();
        let layers_bytes: usize = self
            .layers
            .iter()
            .map(|l| {
                l.self_attn.qkv_proj.weight_bytes()
                    + l.self_attn.o_proj.weight_bytes()
                    + l.mlp.weight_bytes()
            })
            .sum();
        emb_bytes + layers_bytes
    }

    pub fn gpu_weight_bytes(&self) -> usize {
        let emb_bytes = self.embed_tokens.gpu_weight_bytes();
        let layers_bytes: usize = self
            .layers
            .iter()
            .map(|l| {
                l.self_attn.qkv_proj.weight_bytes()
                    + l.self_attn.o_proj.weight_bytes()
                    + l.mlp.weight_bytes()
            })
            .sum();
        emb_bytes + layers_bytes
    }

    pub fn forward_embeds_with_hook<H: ModelHook>(
        &self,
        inputs_embeds: &Tensor,
        attention_mask: Option<&[Vec<u32>]>,
        position_ids: Option<&Tensor>,
        hook: &mut H,
    ) -> Result<Tensor> {
        let (b, l, _) = inputs_embeds.dims3()?;
        let has_padding = attention_mask
            .map(|rows| rows.iter().any(|r| r.iter().any(|&m| m == 0)))
            .unwrap_or(false);
        let sliding_window_bounds = if !has_padding {
            self.config.sliding_window.map(|w| {
                let left_w = (w + 1) / 2;
                let right_w = w / 2 + 1;
                SlidingWindow {
                    left: Some(left_w.saturating_sub(1)),
                    right: Some(right_w.saturating_sub(1)),
                }
            })
        } else {
            None
        };
        let cuda_flash_handles_masks = cfg!(feature = "flash-attn")
            && !has_padding
            && inputs_embeds.device().is_cuda()
            && matches!(inputs_embeds.dtype(), DType::F16 | DType::BF16)
            && self.config.head_dim <= 256
            && self.config.head_dim % 8 == 0;
        let masks = if cuda_flash_handles_masks {
            crate::masks::EncoderAttentionMasks {
                full: None,
                sliding: None,
            }
        } else {
            build_encoder_masks(
                attention_mask,
                b,
                l,
                self.config.sliding_window,
                inputs_embeds.dtype(),
                inputs_embeds.device(),
            )?
        };

        let mut rope_cache: HashMap<LayerType, (Tensor, Tensor)> = HashMap::new();
        for lt in self.config.resolved_layer_types() {
            if rope_cache.contains_key(&lt) {
                continue;
            }
            let cs = match position_ids {
                Some(pids) => self.rotary_emb.index_positions(lt, pids)?,
                None => self.rotary_emb.slice_range(lt, 0, l)?,
            };
            rope_cache.insert(lt, cs);
        }

        if self.layers.is_empty() {
            return trace_tensor_op(hook, "encoder", None, None, OpKind::FinalNorm, || {
                self.norm.forward(inputs_embeds)
            });
        }
        let mut res = inputs_embeds.clone();
        let mut normed = trace_tensor_op(
            hook,
            "encoder",
            Some(0),
            Some(self.layers[0].layer_type.is_sliding()),
            OpKind::PreAttnNorm,
            || self.layers[0].pre_self_attn_layernorm.forward(&res),
        )?;
        for (i, layer) in self.layers.iter().enumerate() {
            let (cos, sin) = &rope_cache[&layer.layer_type];
            let (mask, window) = match layer.layer_type {
                LayerType::FullAttention => (masks.full.as_ref(), None),
                LayerType::SlidingAttention => (masks.sliding.as_ref(), sliding_window_bounds),
            };
            let next_norm = if i + 1 < self.layers.len() {
                &self.layers[i + 1].pre_self_attn_layernorm
            } else {
                &self.norm
            };
            (res, normed) = layer.forward_fused_with_hook(
                &res,
                &normed,
                next_norm,
                cos,
                sin,
                mask,
                window,
                hook,
            )?;
            if i + 1 < self.layers.len()
                && hook.wants_tensor_tap("encoder", Some(i + 1), OpKind::PreAttnNorm)
            {
                hook.on_tensor_tap("encoder", Some(i + 1), OpKind::PreAttnNorm, &normed);
            }
        }
        if hook.wants_tensor_tap("encoder", None, OpKind::FinalNorm) {
            hook.on_tensor_tap("encoder", None, OpKind::FinalNorm, &normed);
        }
        Ok(normed)
    }
}

/// Full multimodal encoder combining `T5Gemma2TextEncoder`, optional `SiglipVisionModel`,
/// and `T5Gemma2MultiModalProjector`.
#[derive(Debug, Clone)]
pub struct T5Gemma2Encoder {
    config: T5Gemma2EncoderConfig,
    pub text_model: T5Gemma2TextEncoder,
    pub vision_tower: Option<SiglipVisionModel>,
    pub multi_modal_projector: Option<T5Gemma2MultiModalProjector>,
}

impl T5Gemma2Encoder {
    pub fn load(
        config: &T5Gemma2EncoderConfig,
        eoi_token_index: u32,
        quant_mode: QuantMode,
        offload_embed_to_cpu: bool,
        load_vision: bool,
        calibration: Option<&CalibrationScales>,
        target_device: &Device,
        vb: VarBuilder,
    ) -> Result<(Self, Option<Tensor>)> {
        let text_vb = if vb.contains_tensor("text_model.embed_tokens.weight") {
            vb.pp("text_model")
        } else {
            vb.clone()
        };
        let (text_model, raw_embed_weight) = T5Gemma2TextEncoder::load(
            &config.text_config,
            eoi_token_index,
            quant_mode,
            offload_embed_to_cpu,
            calibration,
            target_device,
            text_vb,
        )?;
        let (vision_tower, multi_modal_projector) = if load_vision {
            if let Some(ref vc) = config.vision_config {
                if vb.contains_tensor("vision_tower.vision_model.embeddings.position_embedding.weight")
                    || vb.contains_tensor("vision_tower.embeddings.position_embedding.weight")
                {
                    let vt = SiglipVisionModel::load(vc, vb.pp("vision_tower"))?;
                    let proj =
                        T5Gemma2MultiModalProjector::load(config, vb.pp("multi_modal_projector"))?;
                    (Some(vt), Some(proj))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };
        Ok((
            Self {
                config: config.clone(),
                text_model,
                vision_tower,
                multi_modal_projector,
            },
            raw_embed_weight,
        ))
    }

    pub fn embed_tokens(&self) -> &T5Gemma2ScaledWordEmbedding {
        self.text_model.embed_tokens()
    }

    pub fn has_vision(&self) -> bool {
        self.vision_tower.is_some() && self.multi_modal_projector.is_some()
    }

    /// Extract and project image features: `[N_img, C, H, W] -> [N_img, mm_tokens_per_image, text_hidden]`.
    pub fn get_image_features_with_hook<H: ModelHook>(
        &self,
        pixel_values: &Tensor,
        hook: &mut H,
    ) -> Result<Tensor> {
        let vt = self
            .vision_tower
            .as_ref()
            .ok_or_else(|| candle_core::Error::Msg("vision_tower is not loaded".into()))?;
        let proj = self
            .multi_modal_projector
            .as_ref()
            .ok_or_else(|| candle_core::Error::Msg("multi_modal_projector is not loaded".into()))?;
        let vision_out = vt.forward_with_hook(pixel_values, hook)?;
        trace_tensor_op(
            hook,
            "vision",
            None,
            None,
            OpKind::MultiModalProjector,
            || proj.forward(&vision_out),
        )
    }

    pub fn get_image_features(&self, pixel_values: &Tensor) -> Result<Tensor> {
        let mut hook = NoopHook;
        self.get_image_features_with_hook(pixel_values, &mut hook)
    }

    pub fn forward_with_hook<H: ModelHook>(
        &self,
        input_ids: &Tensor,
        attention_mask: Option<&[Vec<u32>]>,
        pixel_values: Option<&Tensor>,
        position_ids: Option<&Tensor>,
        hook: &mut H,
    ) -> Result<Tensor> {
        let mut embeds = trace_tensor_op(hook, "encoder", None, None, OpKind::Embed, || {
            if pixel_values.is_none() && !self.has_vision() {
                self.text_model.embed_tokens().forward_no_eoi(input_ids)
            } else {
                self.text_model.embed_tokens().forward(input_ids)
            }
        })?;

        if let Some(pixels) = pixel_values {
            let image_features = self.get_image_features_with_hook(pixels, hook)?;
            let image_features = if image_features.dtype() != embeds.dtype() {
                image_features.to_dtype(embeds.dtype())?
            } else {
                image_features
            };
            embeds = trace_tensor_op(hook, "encoder", None, None, OpKind::ImageScatter, || {
                scatter_image_features(
                    input_ids,
                    &embeds,
                    &image_features,
                    self.config.image_token_index,
                )
            })?;
        }

        self.text_model
            .forward_embeds_with_hook(&embeds, attention_mask, position_ids, hook)
    }

    pub fn forward(
        &self,
        input_ids: &Tensor,
        attention_mask: Option<&[Vec<u32>]>,
        pixel_values: Option<&Tensor>,
    ) -> Result<Tensor> {
        let mut hook = NoopHook;
        self.forward_with_hook(input_ids, attention_mask, pixel_values, None, &mut hook)
    }
}

/// Replaces rows in `embeds` where `input_ids == image_token_index` with flattened `image_features`.
fn scatter_image_features(
    input_ids: &Tensor,
    embeds: &Tensor,
    image_features: &Tensor,
    image_token_index: u32,
) -> Result<Tensor> {
    let (b, l, d) = embeds.dims3()?;
    let (n_img, n_tok, feat_d) = image_features.dims3()?;
    if feat_d != d {
        candle_core::bail!(
            "image feature dim ({feat_d}) does not match text hidden_size ({d})"
        );
    }
    let total_feats = n_img * n_tok;
    let ids = input_ids
        .to_device(&Device::Cpu)?
        .to_dtype(DType::U32)?
        .to_vec2::<u32>()?;
    let mut positions = Vec::with_capacity(total_feats);
    for (bi, row) in ids.iter().enumerate() {
        for (li, &id) in row.iter().enumerate() {
            if id == image_token_index {
                positions.push((bi * l + li) as u32);
            }
        }
    }
    if positions.len() != total_feats {
        candle_core::bail!(
            "Image features and image tokens do not match: tokens={}, features={}",
            positions.len(),
            total_feats
        );
    }
    let dev = embeds.device();
    let dtype = embeds.dtype();
    let flat_embeds = embeds.reshape((b * l, d))?;
    let flat_feats = image_features.reshape((total_feats, d))?;
    let mut keep_mask = vec![1.0f32; b * l];
    for &pos in &positions {
        keep_mask[pos as usize] = 0.0;
    }
    let keep = Tensor::from_vec(keep_mask, (b * l, 1), dev)?.to_dtype(dtype)?;
    let cleared = flat_embeds.broadcast_mul(&keep)?;
    let indices = Tensor::from_vec(positions, total_feats, dev)?;
    let scattered = cleared.index_add(&indices, &flat_feats, 0)?;
    scattered.reshape((b, l, d))
}
