use std::collections::HashMap;

use candle_core::{Device, Module, Result, Tensor};
use candle_nn::VarBuilder;

use crate::calibrate::{scale_linear_weight_cols, CalibrationScales};
use crate::config::{LayerType, T5Gemma2TextConfig};
use crate::hooks::{trace_tensor_op, ModelHook, NoopHook, OpKind};
use crate::kv_cache::EncoderDecoderCache;
use crate::layers::{
    attention_forward, can_use_fused_qkv_direct_kv_write, fused_post_rmsnorm_add_pre_rmsnorm,
    fused_qkv_split_qknorm_rope, fused_qkv_split_qknorm_rope_into_kv, T5Gemma2Mlp,
    T5Gemma2RmsNorm, T5Gemma2RotaryEmbedding, T5Gemma2ScaledWordEmbedding,
};
use crate::masks::build_decoder_merged_masks;
use crate::quant::{LinearLayer, QuantMode};

/// Merged self-attention and cross-attention for T5Gemma 2 decoder layers.
///
/// Matches `T5Gemma2MergedAttention` in HF `modeling_t5gemma2.py`:
/// - `q, k, v` projections are shared between decoder self-attention and encoder cross-attention.
/// - RoPE is applied to decoder `q` and `k` only (cross `k` gets `k_norm` without RoPE).
/// - Cross `k, v` are computed once from `encoder_hidden_states` and cached in `EncoderDecoderCache`.
/// - Self and cross `k, v` are concatenated along dim 2 before a single attention pass.
#[derive(Debug, Clone)]
struct T5Gemma2MergedAttention {
    qkv_proj: LinearLayer,
    kv_proj: LinearLayer,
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
    sliding_window: Option<usize>,
    kv_proj_shared_with_qkv: bool,
}

impl T5Gemma2MergedAttention {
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
        let kv_w_cpu = if quant_mode.is_quantized() || input_scales.is_some() {
            // Cross-attention `kv_proj` reads unscaled `encoder_hidden_states`, so keep it unscaled.
            Some(Tensor::cat(&[&k_w, &v_w], 0)?)
        } else {
            None
        };
        if let Some(s) = input_scales {
            qkv_w = scale_linear_weight_cols(&qkv_w, s)?;
        }
        let (qkv_b, kv_b) = if config.attention_bias {
            let q_b = vb.pp("q_proj").get(q_dim, "bias")?;
            let k_b = vb.pp("k_proj").get(kv_dim, "bias")?;
            let v_b = vb.pp("v_proj").get(kv_dim, "bias")?;
            let qkv_b = Tensor::cat(&[&q_b, &k_b, &v_b], 0)?;
            let kv_b = qkv_b.narrow(0, q_dim, 2 * kv_dim)?;
            (Some(qkv_b), Some(kv_b))
        } else {
            (None, None)
        };
        let qkv_proj = LinearLayer::from_dense_weight(qkv_w, qkv_b, quant_mode, target_device)?;
        let kv_proj = if let Some(kv_w) = kv_w_cpu {
            LinearLayer::from_dense_weight(kv_w, kv_b, quant_mode, target_device)?
        } else if let LinearLayer::Dense(ref l) = qkv_proj {
            // Zero-copy GPU view into the tail of `qkv_proj`'s dense weight.
            let kv_w = l.weight().narrow(0, q_dim, 2 * kv_dim)?;
            let kv_b_dev = match kv_b {
                Some(b) => Some(b.to_device(target_device)?),
                None => None,
            };
            LinearLayer::Dense(candle_nn::Linear::new(kv_w, kv_b_dev))
        } else {
            unreachable!()
        };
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
            kv_proj,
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
            sliding_window: config.sliding_window,
            kv_proj_shared_with_qkv: !quant_mode.is_quantized() && input_scales.is_none(),
        })
    }

    fn compute_cross_kv<H: ModelHook>(
        &self,
        encoder_hidden_states: &Tensor,
        is_sliding: Option<bool>,
        hook: &mut H,
    ) -> Result<(Tensor, Tensor)> {
        let (cb, cl, _) = encoder_hidden_states.dims3()?;
        let kv_dim = self.num_kv_heads * self.head_dim;
        trace_tensor_op(
            hook,
            "decoder",
            Some(self.layer_idx),
            is_sliding,
            OpKind::CrossKvProj,
            || {
                let kv = self.kv_proj.forward(encoder_hidden_states)?;
                let raw_k = kv
                    .narrow(2, 0, kv_dim)?
                    .reshape((cb, cl, self.num_kv_heads, self.head_dim))?
                    .transpose(1, 2)?;
                let ck = self.k_norm.forward(&raw_k)?;
                let cv = kv
                    .narrow(2, kv_dim, kv_dim)?
                    .reshape((cb, cl, self.num_kv_heads, self.head_dim))?
                    .transpose(1, 2)?;
                Ok((ck, cv))
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_hook<H: ModelHook>(
        &self,
        xs: &Tensor,
        encoder_hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        merged_mask: Option<&Tensor>,
        mut cache: Option<&mut EncoderDecoderCache>,
        hook: &mut H,
    ) -> Result<Tensor> {
        let (b, l, _) = xs.dims3()?;
        let is_sliding = Some(self.layer_type.is_sliding());

        let qkv = trace_tensor_op(hook, "decoder", Some(self.layer_idx), is_sliding, OpKind::QkvProj, || {
            self.qkv_proj.forward(xs)
        })?;
        let sliding_w = if self.layer_type.is_sliding() {
            self.sliding_window
        } else {
            None
        };

        // Direct-KV-write fused path: writes K/V straight into pre-allocated cache buffers
        // with zero temporary K/V allocations and zero `slice_set` kernels.
        let (q, k_merged, v_merged) = if let Some(c) = cache.as_deref_mut() {
            if !c.has_cross(self.layer_idx) {
                let (ck, cv) = self.compute_cross_kv(encoder_hidden_states, is_sliding, hook)?;
                c.set_cross(self.layer_idx, &ck, &cv)?;
            }
            if can_use_fused_qkv_direct_kv_write(&qkv, &self.q_norm, &self.k_norm) {
                let q = trace_tensor_op(
                    hook,
                    "decoder",
                    Some(self.layer_idx),
                    is_sliding,
                    OpKind::QkNorm,
                    || {
                        let (k_buf, v_buf, write_off) = c.prepare_direct_write(self.layer_idx, l)?;
                        fused_qkv_split_qknorm_rope_into_kv(
                            &qkv,
                            &self.q_norm,
                            &self.k_norm,
                            cos,
                            sin,
                            k_buf,
                            v_buf,
                            write_off,
                            self.num_heads,
                            self.num_kv_heads,
                            self.head_dim,
                        )
                    },
                )?;
                let (km, vm) =
                    c.finish_direct_write(self.layer_idx, l, merged_mask.is_none(), sliding_w)?;
                (q, km, vm)
            } else {
                let (q, k_self, v_self) = trace_tensor_op(
                    hook,
                    "decoder",
                    Some(self.layer_idx),
                    is_sliding,
                    OpKind::QkNorm,
                    || {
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
                    },
                )?;
                let (km, vm) = c.update_self_and_get_merged(
                    self.layer_idx,
                    &k_self,
                    &v_self,
                    merged_mask.is_none(),
                    sliding_w,
                )?;
                (q, km, vm)
            }
        } else {
            let (q, k_self, v_self) = trace_tensor_op(
                hook,
                "decoder",
                Some(self.layer_idx),
                is_sliding,
                OpKind::QkNorm,
                || {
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
                },
            )?;
            let (k_cross, v_cross) =
                self.compute_cross_kv(encoder_hidden_states, is_sliding, hook)?;
            let (k_self_eff, v_self_eff) = if merged_mask.is_none() {
                if let Some(w) = sliding_w {
                    let self_len = k_self.dim(2)?;
                    if self_len > w {
                        let start = self_len - w;
                        (k_self.narrow(2, start, w)?, v_self.narrow(2, start, w)?)
                    } else {
                        (k_self, v_self)
                    }
                } else {
                    (k_self, v_self)
                }
            } else {
                (k_self, v_self)
            };
            (
                q,
                Tensor::cat(&[&k_self_eff, &k_cross], 2)?,
                Tensor::cat(&[&v_self_eff, &v_cross], 2)?,
            )
        };

        let attn = trace_tensor_op(hook, "decoder", Some(self.layer_idx), is_sliding, OpKind::AttnCore, || {
            attention_forward(
                &q,
                &k_merged,
                &v_merged,
                merged_mask,
                self.scaling,
                self.softcap,
                self.num_kv_groups,
            )
        })?;
        let out = attn
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, l, self.num_heads * self.head_dim))?;
        trace_tensor_op(hook, "decoder", Some(self.layer_idx), is_sliding, OpKind::AttnProj, || {
            self.o_proj.forward(&out)
        })
    }

    fn weight_bytes(&self) -> usize {
        let kv_extra = if self.kv_proj_shared_with_qkv {
            0
        } else {
            self.kv_proj.weight_bytes()
        };
        self.qkv_proj.weight_bytes() + kv_extra + self.o_proj.weight_bytes()
    }
}

#[derive(Debug, Clone)]
struct T5Gemma2DecoderLayer {
    self_attn: T5Gemma2MergedAttention,
    pre_self_attn_layernorm: T5Gemma2RmsNorm,
    post_self_attn_layernorm: T5Gemma2RmsNorm,
    mlp: T5Gemma2Mlp,
    pre_feedforward_layernorm: T5Gemma2RmsNorm,
    post_feedforward_layernorm: T5Gemma2RmsNorm,
    layer_idx: usize,
    layer_type: LayerType,
}

impl T5Gemma2DecoderLayer {
    fn load(
        config: &T5Gemma2TextConfig,
        layer_idx: usize,
        quant_mode: QuantMode,
        calibration: Option<&CalibrationScales>,
        target_device: &Device,
        vb: VarBuilder,
    ) -> Result<Self> {
        let attn_scales = if quant_mode.is_quantized() {
            calibration.and_then(|c| c.get(&format!("decoder.layers.{layer_idx}.pre_attn")))
        } else {
            None
        };
        let mlp_scales = if quant_mode.is_quantized() {
            calibration.and_then(|c| c.get(&format!("decoder.layers.{layer_idx}.pre_mlp")))
        } else {
            None
        };
        let down_key = format!("decoder.layers.{layer_idx}.mlp_down");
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
        let self_attn = T5Gemma2MergedAttention::load(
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

    #[allow(clippy::too_many_arguments)]
    fn forward_fused_with_hook<H: ModelHook>(
        &self,
        res: &Tensor,
        normed_in: &Tensor,
        next_norm: &T5Gemma2RmsNorm,
        encoder_hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        merged_mask: Option<&Tensor>,
        cache: Option<&mut EncoderDecoderCache>,
        hook: &mut H,
    ) -> Result<(Tensor, Tensor)> {
        let is_sliding = Some(self.layer_type.is_sliding());
        let attn_out = self.self_attn.forward_with_hook(
            normed_in,
            encoder_hidden_states,
            cos,
            sin,
            merged_mask,
            cache,
            hook,
        )?;
        let (res_mid, mlp_in) = trace_tensor_op(
            hook,
            "decoder",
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
        if hook.wants_tensor_tap("decoder", Some(self.layer_idx), OpKind::PreMlpNorm) {
            hook.on_tensor_tap("decoder", Some(self.layer_idx), OpKind::PreMlpNorm, &mlp_in);
        }
        let mlp_out = if hook.wants_tensor_tap("decoder", Some(self.layer_idx), OpKind::MlpDownInput) {
            let (out, down_in) = self.mlp.forward_with_down_in(&mlp_in)?;
            hook.on_tensor_tap("decoder", Some(self.layer_idx), OpKind::MlpDownInput, &down_in);
            out
        } else {
            trace_tensor_op(hook, "decoder", Some(self.layer_idx), is_sliding, OpKind::Mlp, || {
                self.mlp.forward(&mlp_in)
            })?
        };
        trace_tensor_op(
            hook,
            "decoder",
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

/// T5Gemma 2 decoder with merged self/cross attention and encoder-decoder KV caching.
#[derive(Debug, Clone)]
pub struct T5Gemma2Decoder {
    config: T5Gemma2TextConfig,
    embed_tokens: T5Gemma2ScaledWordEmbedding,
    layers: Vec<T5Gemma2DecoderLayer>,
    norm: T5Gemma2RmsNorm,
    rotary_emb: T5Gemma2RotaryEmbedding,
}

impl T5Gemma2Decoder {
    pub fn load(
        config: &T5Gemma2TextConfig,
        eoi_token_index: u32,
        tied_embedding: Option<&T5Gemma2ScaledWordEmbedding>,
        quant_mode: QuantMode,
        offload_embed_to_cpu: bool,
        lm_head_quantized: bool,
        calibration: Option<&CalibrationScales>,
        target_device: &Device,
        vb: VarBuilder,
    ) -> Result<Self> {
        let embed_scale = (config.hidden_size as f64).sqrt();
        let embed_tokens = match tied_embedding {
            Some(shared) if config.tie_word_embeddings || !vb.contains_tensor("embed_tokens.weight") => {
                T5Gemma2ScaledWordEmbedding::from_shared(
                    shared.embedding_layer().clone(),
                    shared.eoi_embedding().clone(),
                    embed_scale,
                    eoi_token_index,
                )
            }
            _ => T5Gemma2ScaledWordEmbedding::load(
                config.vocab_size,
                config.hidden_size,
                embed_scale,
                eoi_token_index,
                offload_embed_to_cpu,
                target_device,
                vb.pp("embed_tokens"),
            )?.0,
        };
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(T5Gemma2DecoderLayer::load(
                config,
                i,
                quant_mode,
                calibration,
                target_device,
                vb.pp(format!("layers.{i}")),
            )?);
        }
        let final_norm_scales = if lm_head_quantized {
            calibration.and_then(|c| c.get("decoder.final_norm"))
        } else {
            None
        };
        let norm = T5Gemma2RmsNorm::load_scaled(
            config.hidden_size,
            config.rms_norm_eps,
            final_norm_scales,
            target_device,
            vb.pp("norm"),
        )?;
        let rotary_emb = T5Gemma2RotaryEmbedding::new(config, target_device)?;
        Ok(Self {
            config: config.clone(),
            embed_tokens,
            layers,
            norm,
            rotary_emb,
        })
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn new_cache(&self) -> EncoderDecoderCache {
        EncoderDecoderCache::new(self.layers.len())
    }

    pub fn weight_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| l.self_attn.weight_bytes() + l.mlp.weight_bytes())
            .sum()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_hook<H: ModelHook>(
        &self,
        decoder_input_ids: &Tensor,
        encoder_hidden_states: &Tensor,
        decoder_attention_mask: Option<&[Vec<u32>]>,
        encoder_attention_mask: Option<&[Vec<u32>]>,
        mut cache: Option<&mut EncoderDecoderCache>,
        position_ids: Option<&Tensor>,
        hook: &mut H,
    ) -> Result<Tensor> {
        let (b, q_len) = decoder_input_ids.dims2()?;
        let enc_len = encoder_hidden_states.dim(1)?;
        let past_len = cache.as_deref().map(EncoderDecoderCache::get_seq_length).unwrap_or(0);

        let embeds = trace_tensor_op(hook, "decoder", None, None, OpKind::Embed, || {
            self.embed_tokens.forward_no_eoi(decoder_input_ids)
        })?;

        let has_dec_padding = decoder_attention_mask
            .map(|rows| rows.iter().any(|r| r.iter().any(|&m| m == 0)))
            .unwrap_or(false);
        let has_enc_padding = encoder_attention_mask
            .map(|rows| rows.iter().any(|r| r.iter().any(|&m| m == 0)))
            .unwrap_or(false);
        let unmasked_decode = q_len == 1 && !has_dec_padding && !has_enc_padding;

        let masks = if unmasked_decode {
            None
        } else {
            Some(build_decoder_merged_masks(
                b,
                q_len,
                past_len,
                enc_len,
                decoder_attention_mask,
                encoder_attention_mask,
                self.config.sliding_window,
                embeds.dtype(),
                embeds.device(),
            )?)
        };

        let mut rope_cache: HashMap<LayerType, (Tensor, Tensor)> = HashMap::new();
        for lt in self.config.resolved_layer_types() {
            if rope_cache.contains_key(&lt) {
                continue;
            }
            let cs = match position_ids {
                Some(pids) => self.rotary_emb.index_positions(lt, pids)?,
                None => self.rotary_emb.slice_range(lt, past_len, q_len)?,
            };
            rope_cache.insert(lt, cs);
        }

        if self.layers.is_empty() {
            return trace_tensor_op(hook, "decoder", None, None, OpKind::FinalNorm, || {
                self.norm.forward(&embeds)
            });
        }
        let mut res = embeds;
        let mut normed = trace_tensor_op(
            hook,
            "decoder",
            Some(0),
            Some(self.layers[0].layer_type.is_sliding()),
            OpKind::PreAttnNorm,
            || self.layers[0].pre_self_attn_layernorm.forward(&res),
        )?;
        for (i, layer) in self.layers.iter().enumerate() {
            let (cos, sin) = &rope_cache[&layer.layer_type];
            let mask = masks.as_ref().map(|m| match layer.layer_type {
                LayerType::FullAttention => &m.full,
                LayerType::SlidingAttention => &m.sliding,
            });
            let next_norm = if i + 1 < self.layers.len() {
                &self.layers[i + 1].pre_self_attn_layernorm
            } else {
                &self.norm
            };
            (res, normed) = layer.forward_fused_with_hook(
                &res,
                &normed,
                next_norm,
                encoder_hidden_states,
                cos,
                sin,
                mask,
                cache.as_deref_mut(),
                hook,
            )?;
            if i + 1 < self.layers.len()
                && hook.wants_tensor_tap("decoder", Some(i + 1), OpKind::PreAttnNorm)
            {
                hook.on_tensor_tap("decoder", Some(i + 1), OpKind::PreAttnNorm, &normed);
            }
        }
        if hook.wants_tensor_tap("decoder", None, OpKind::FinalNorm) {
            hook.on_tensor_tap("decoder", None, OpKind::FinalNorm, &normed);
        }
        Ok(normed)
    }

    pub fn forward(
        &self,
        decoder_input_ids: &Tensor,
        encoder_hidden_states: &Tensor,
        decoder_attention_mask: Option<&[Vec<u32>]>,
        encoder_attention_mask: Option<&[Vec<u32>]>,
        cache: Option<&mut EncoderDecoderCache>,
    ) -> Result<Tensor> {
        let mut hook = NoopHook;
        self.forward_with_hook(
            decoder_input_ids,
            encoder_hidden_states,
            decoder_attention_mask,
            encoder_attention_mask,
            cache,
            None,
            &mut hook,
        )
    }
}
