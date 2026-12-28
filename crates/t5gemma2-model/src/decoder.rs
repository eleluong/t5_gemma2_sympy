use std::collections::HashMap;

use candle_core::{Module, Result, Tensor};
use candle_nn::VarBuilder;

use crate::config::{LayerType, T5Gemma2TextConfig};
use crate::hooks::{trace_tensor_op, ModelHook, NoopHook, OpKind};
use crate::kv_cache::EncoderDecoderCache;
use crate::layers::{
    apply_rotary_pos_emb, attention_forward, T5Gemma2Mlp, T5Gemma2RmsNorm,
    T5Gemma2RotaryEmbedding, T5Gemma2ScaledWordEmbedding,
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
    sliding_window: Option<usize>,
}

impl T5Gemma2MergedAttention {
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
            sliding_window: config.sliding_window,
        })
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

        let q = trace_tensor_op(hook, "decoder", Some(self.layer_idx), is_sliding, OpKind::QkvProj, || {
            self.q_proj
                .forward(xs)?
                .reshape((b, l, self.num_heads, self.head_dim))?
                .transpose(1, 2)
        })?;
        let k_self = self
            .k_proj
            .forward(xs)?
            .reshape((b, l, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v_self = self
            .v_proj
            .forward(xs)?
            .reshape((b, l, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;

        let q = trace_tensor_op(hook, "decoder", Some(self.layer_idx), is_sliding, OpKind::QkNorm, || {
            self.q_norm.forward(&q)
        })?;
        let k_self = self.k_norm.forward(&k_self)?;
        let (q, k_self) = apply_rotary_pos_emb(&q, &k_self, cos, sin)?;

        let (k_self, v_self) = match cache.as_deref_mut() {
            Some(c) => c.update_self(self.layer_idx, k_self, v_self)?,
            None => (k_self, v_self),
        };

        let (k_cross, v_cross) = if let Some(cached) = cache
            .as_deref()
            .and_then(|c| c.get_cross(self.layer_idx))
        {
            (cached.0.clone(), cached.1.clone())
        } else {
            let (cb, cl, _) = encoder_hidden_states.dims3()?;
            let ck = trace_tensor_op(
                hook,
                "decoder",
                Some(self.layer_idx),
                is_sliding,
                OpKind::CrossKvProj,
                || {
                    let raw = self
                        .k_proj
                        .forward(encoder_hidden_states)?
                        .reshape((cb, cl, self.num_kv_heads, self.head_dim))?
                        .transpose(1, 2)?;
                    self.k_norm.forward(&raw)
                },
            )?;
            let cv = self
                .v_proj
                .forward(encoder_hidden_states)?
                .reshape((cb, cl, self.num_kv_heads, self.head_dim))?
                .transpose(1, 2)?;
            if let Some(c) = cache.as_deref_mut() {
                c.set_cross(self.layer_idx, ck.clone(), cv.clone());
            }
            (ck, cv)
        };

        // For unmasked single-token decode on sliding-window layers, slice self-KV to the
        // active window `[len - W .. len)` so every merged KV entry is valid (mask = None),
        // enabling FlashAttention (CUDA) and FlashDecoding `sdpa_vector` (Metal).
        let (k_self_eff, v_self_eff) = if merged_mask.is_none() && self.layer_type.is_sliding() {
            if let Some(w) = self.sliding_window {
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

        let k_merged = Tensor::cat(&[&k_self_eff, &k_cross], 2)?;
        let v_merged = Tensor::cat(&[&v_self_eff, &v_cross], 2)?;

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
        vb: VarBuilder,
    ) -> Result<Self> {
        let self_attn =
            T5Gemma2MergedAttention::load(config, layer_idx, quant_mode, vb.pp("self_attn"))?;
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

    #[allow(clippy::too_many_arguments)]
    fn forward_with_hook<H: ModelHook>(
        &self,
        xs: &Tensor,
        encoder_hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        merged_mask: Option<&Tensor>,
        cache: Option<&mut EncoderDecoderCache>,
        hook: &mut H,
    ) -> Result<Tensor> {
        let is_sliding = Some(self.layer_type.is_sliding());
        let h = trace_tensor_op(hook, "decoder", Some(self.layer_idx), is_sliding, OpKind::PreAttnNorm, || {
            self.pre_self_attn_layernorm.forward(xs)
        })?;
        let h = self.self_attn.forward_with_hook(
            &h,
            encoder_hidden_states,
            cos,
            sin,
            merged_mask,
            cache,
            hook,
        )?;
        let h = trace_tensor_op(hook, "decoder", Some(self.layer_idx), is_sliding, OpKind::PostAttnNorm, || {
            self.post_self_attn_layernorm.forward(&h)
        })?;
        let xs = (xs + h)?;

        let h = trace_tensor_op(hook, "decoder", Some(self.layer_idx), is_sliding, OpKind::PreMlpNorm, || {
            self.pre_feedforward_layernorm.forward(&xs)
        })?;
        let h = trace_tensor_op(hook, "decoder", Some(self.layer_idx), is_sliding, OpKind::Mlp, || {
            self.mlp.forward(&h)
        })?;
        let h = trace_tensor_op(hook, "decoder", Some(self.layer_idx), is_sliding, OpKind::PostMlpNorm, || {
            self.post_feedforward_layernorm.forward(&h)
        })?;
        xs + h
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
                quant_mode,
                vb.pp("embed_tokens"),
            )?.0,
        };
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(T5Gemma2DecoderLayer::load(
                config,
                i,
                quant_mode,
                vb.pp(format!("layers.{i}")),
            )?);
        }
        let norm = T5Gemma2RmsNorm::load(config.hidden_size, config.rms_norm_eps, vb.pp("norm"))?;
        let rotary_emb = T5Gemma2RotaryEmbedding::new(config, vb.device())?;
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
            .map(|l| {
                l.self_attn.q_proj.weight_bytes()
                    + l.self_attn.k_proj.weight_bytes()
                    + l.self_attn.v_proj.weight_bytes()
                    + l.self_attn.o_proj.weight_bytes()
                    + l.mlp.weight_bytes()
            })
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
            self.embed_tokens.forward(decoder_input_ids)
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

        let mut h = embeds;
        for layer in &self.layers {
            let (cos, sin) = &rope_cache[&layer.layer_type];
            let mask = masks.as_ref().map(|m| match layer.layer_type {
                LayerType::FullAttention => &m.full,
                LayerType::SlidingAttention => &m.sliding,
            });
            h = layer.forward_with_hook(
                &h,
                encoder_hidden_states,
                cos,
                sin,
                mask,
                cache.as_deref_mut(),
                hook,
            )?;
        }
        trace_tensor_op(hook, "decoder", None, None, OpKind::FinalNorm, || {
            self.norm.forward(&h)
        })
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
