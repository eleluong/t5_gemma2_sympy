use std::collections::HashMap;

use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::VarBuilder;

use crate::config::{LayerType, T5Gemma2EncoderConfig, T5Gemma2TextConfig};
use crate::hooks::{trace_tensor_op, ModelHook, NoopHook, OpKind};
use crate::layers::{
    apply_rotary_pos_emb, attention_forward_with_window, SlidingWindow, T5Gemma2Mlp,
    T5Gemma2RmsNorm, T5Gemma2RotaryEmbedding, T5Gemma2ScaledWordEmbedding,
};
use crate::masks::build_encoder_masks;
use crate::quant::{LinearLayer, QuantMode};
use crate::vision::{SiglipVisionModel, T5Gemma2MultiModalProjector};

#[derive(Debug, Clone)]
struct T5Gemma2SelfAttention {
    q_proj: LinearLayer,
    k_proj: LinearLayer,
    v_proj: LinearLayer,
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
        vb: VarBuilder,
    ) -> Result<Self> {
        let head_dim = config.head_dim;
        let num_heads = config.num_attention_heads;
        let num_kv_heads = config.num_key_value_heads;
        let q_proj = LinearLayer::load(
            config.hidden_size,
            num_heads * head_dim,
            config.attention_bias,
            quant_mode,
            vb.pp("q_proj"),
        )?;
        let k_proj = LinearLayer::load(
            config.hidden_size,
            num_kv_heads * head_dim,
            config.attention_bias,
            quant_mode,
            vb.pp("k_proj"),
        )?;
        let v_proj = LinearLayer::load(
            config.hidden_size,
            num_kv_heads * head_dim,
            config.attention_bias,
            quant_mode,
            vb.pp("v_proj"),
        )?;
        let o_proj = LinearLayer::load(
            num_heads * head_dim,
            config.hidden_size,
            config.attention_bias,
            quant_mode,
            vb.pp("o_proj"),
        )?;
        let q_norm = T5Gemma2RmsNorm::load(head_dim, config.rms_norm_eps, vb.pp("q_norm"))?;
        let k_norm = T5Gemma2RmsNorm::load(head_dim, config.rms_norm_eps, vb.pp("k_norm"))?;
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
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
        let q = trace_tensor_op(hook, "encoder", Some(self.layer_idx), is_sliding, OpKind::QkvProj, || {
            self.q_proj
                .forward(xs)?
                .reshape((b, l, self.num_heads, self.head_dim))?
                .transpose(1, 2)
        })?;
        let k = self
            .k_proj
            .forward(xs)?
            .reshape((b, l, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = self
            .v_proj
            .forward(xs)?
            .reshape((b, l, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;

        let q = trace_tensor_op(hook, "encoder", Some(self.layer_idx), is_sliding, OpKind::QkNorm, || {
            self.q_norm.forward(&q)
        })?;
        let k = self.k_norm.forward(&k)?;

        let (q, k) = apply_rotary_pos_emb(&q, &k, cos, sin)?;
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
        vb: VarBuilder,
    ) -> Result<Self> {
        let self_attn =
            T5Gemma2SelfAttention::load(config, layer_idx, quant_mode, vb.pp("self_attn"))?;
        let pre_self_attn_layernorm = T5Gemma2RmsNorm::load(
            config.hidden_size,
            config.rms_norm_eps,
            vb.pp("pre_self_attn_layernorm"),
        )?;
        let post_self_attn_layernorm = T5Gemma2RmsNorm::load(
            config.hidden_size,
            config.rms_norm_eps,
            vb.pp("post_self_attn_layernorm"),
        )?;
        let mlp = T5Gemma2Mlp::load(config, quant_mode, vb.pp("mlp"))?;
        let pre_feedforward_layernorm = T5Gemma2RmsNorm::load(
            config.hidden_size,
            config.rms_norm_eps,
            vb.pp("pre_feedforward_layernorm"),
        )?;
        let post_feedforward_layernorm = T5Gemma2RmsNorm::load(
            config.hidden_size,
            config.rms_norm_eps,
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

    fn forward_with_hook<H: ModelHook>(
        &self,
        xs: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
        window: Option<SlidingWindow>,
        hook: &mut H,
    ) -> Result<Tensor> {
        let is_sliding = Some(self.layer_type.is_sliding());
        let h = trace_tensor_op(hook, "encoder", Some(self.layer_idx), is_sliding, OpKind::PreAttnNorm, || {
            self.pre_self_attn_layernorm.forward(xs)
        })?;
        let h = self.self_attn.forward_with_hook(&h, cos, sin, mask, window, hook)?;
        let h = trace_tensor_op(hook, "encoder", Some(self.layer_idx), is_sliding, OpKind::PostAttnNorm, || {
            self.post_self_attn_layernorm.forward(&h)
        })?;
        let xs = (xs + h)?;

        let h = trace_tensor_op(hook, "encoder", Some(self.layer_idx), is_sliding, OpKind::PreMlpNorm, || {
            self.pre_feedforward_layernorm.forward(&xs)
        })?;
        let h = trace_tensor_op(hook, "encoder", Some(self.layer_idx), is_sliding, OpKind::Mlp, || {
            self.mlp.forward(&h)
        })?;
        let h = trace_tensor_op(hook, "encoder", Some(self.layer_idx), is_sliding, OpKind::PostMlpNorm, || {
            self.post_feedforward_layernorm.forward(&h)
        })?;
        xs + h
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
        vb: VarBuilder,
    ) -> Result<(Self, Option<Tensor>)> {
        let embed_scale = (config.hidden_size as f64).sqrt();
        let (embed_tokens, raw_embed_weight) = T5Gemma2ScaledWordEmbedding::load(
            config.vocab_size,
            config.hidden_size,
            embed_scale,
            eoi_token_index,
            quant_mode,
            vb.pp("embed_tokens"),
        )?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(T5Gemma2EncoderLayer::load(
                config,
                i,
                quant_mode,
                vb.pp(format!("layers.{i}")),
            )?);
        }
        let norm = T5Gemma2RmsNorm::load(config.hidden_size, config.rms_norm_eps, vb.pp("norm"))?;
        let rotary_emb = T5Gemma2RotaryEmbedding::new(config, vb.device())?;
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
                l.self_attn.q_proj.weight_bytes()
                    + l.self_attn.k_proj.weight_bytes()
                    + l.self_attn.v_proj.weight_bytes()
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
                l.self_attn.q_proj.weight_bytes()
                    + l.self_attn.k_proj.weight_bytes()
                    + l.self_attn.v_proj.weight_bytes()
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

        let mut h = inputs_embeds.clone();
        for layer in &self.layers {
            let (cos, sin) = &rope_cache[&layer.layer_type];
            let (mask, window) = match layer.layer_type {
                LayerType::FullAttention => (masks.full.as_ref(), None),
                LayerType::SlidingAttention => (masks.sliding.as_ref(), sliding_window_bounds),
            };
            h = layer.forward_with_hook(&h, cos, sin, mask, window, hook)?;
        }
        trace_tensor_op(hook, "encoder", None, None, OpKind::FinalNorm, || {
            self.norm.forward(&h)
        })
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
        load_vision: bool,
        vb: VarBuilder,
    ) -> Result<(Self, Option<Tensor>)> {
        let text_vb = if vb.contains_tensor("text_model.embed_tokens.weight") {
            vb.pp("text_model")
        } else {
            vb.clone()
        };
        let (text_model, raw_embed_weight) =
            T5Gemma2TextEncoder::load(&config.text_config, eoi_token_index, quant_mode, text_vb)?;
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
            self.text_model.embed_tokens().forward(input_ids)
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
