use std::collections::HashMap;

use candle_core::{DType, Device, Module, Result, Tensor, D};
use candle_nn::{embedding, ops::sdpa, Embedding, VarBuilder};

use crate::config::{LayerType, T5Gemma2TextConfig};
use crate::quant::{EmbeddingLayer, Int8Embedding, LinearLayer, QuantMode};

/// Gemma-style RMSNorm: computes in F32 and scales by `(1.0 + weight)`,
/// matching `T5Gemma2RMSNorm` in Hugging Face `modeling_t5gemma2.py`.
#[derive(Debug, Clone)]
pub struct T5Gemma2RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl T5Gemma2RmsNorm {
    pub fn new(weight: Tensor, eps: f64) -> Self {
        Self { weight, eps }
    }

    pub fn load(size: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let weight = vb.get(size, "weight")?;
        Ok(Self { weight, eps })
    }

    pub fn weight(&self) -> &Tensor {
        &self.weight
    }
}

impl Module for T5Gemma2RmsNorm {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let input_dtype = xs.dtype();
        let x_f32 = xs.to_dtype(DType::F32)?;
        let variance = x_f32.sqr()?.mean_keepdim(D::Minus1)?;
        let normed = x_f32.broadcast_div(&(variance + self.eps)?.sqrt()?)?;
        let scale = (self.weight.to_dtype(DType::F32)? + 1.0)?;
        let out = normed.broadcast_mul(&scale)?;
        if out.dtype() != input_dtype {
            out.to_dtype(input_dtype)
        } else {
            Ok(out)
        }
    }
}

/// Supported gated MLP activations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HiddenAct {
    GeluPytorchTanh,
    Gelu,
    Silu,
    Relu,
}

impl HiddenAct {
    pub fn parse(name: &str) -> Self {
        match name.to_ascii_lowercase().as_str() {
            "gelu_pytorch_tanh" | "gelu_new" | "gelu_fast" => Self::GeluPytorchTanh,
            "gelu" => Self::Gelu,
            "silu" | "swish" => Self::Silu,
            "relu" => Self::Relu,
            _ => Self::GeluPytorchTanh,
        }
    }

    pub fn apply(self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::GeluPytorchTanh => x.gelu(),
            Self::Gelu => x.gelu_erf(),
            Self::Silu => x.silu(),
            Self::Relu => x.relu(),
        }
    }
}

/// Gated MLP block: `down_proj(act(gate_proj(x)) * up_proj(x))`.
#[derive(Debug, Clone)]
pub struct T5Gemma2Mlp {
    gate_proj: LinearLayer,
    up_proj: LinearLayer,
    down_proj: LinearLayer,
    act: HiddenAct,
}

impl T5Gemma2Mlp {
    pub fn load(config: &T5Gemma2TextConfig, quant_mode: QuantMode, vb: VarBuilder) -> Result<Self> {
        let gate_proj = LinearLayer::load(
            config.hidden_size,
            config.intermediate_size,
            false,
            quant_mode,
            vb.pp("gate_proj"),
        )?;
        let up_proj = LinearLayer::load(
            config.hidden_size,
            config.intermediate_size,
            false,
            quant_mode,
            vb.pp("up_proj"),
        )?;
        let down_proj = LinearLayer::load(
            config.intermediate_size,
            config.hidden_size,
            false,
            quant_mode,
            vb.pp("down_proj"),
        )?;
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
            act: HiddenAct::parse(&config.hidden_activation),
        })
    }

    pub fn weight_bytes(&self) -> usize {
        self.gate_proj.weight_bytes() + self.up_proj.weight_bytes() + self.down_proj.weight_bytes()
    }
}

impl Module for T5Gemma2Mlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let gate = self.act.apply(&self.gate_proj.forward(xs)?)?;
        let up = self.up_proj.forward(xs)?;
        self.down_proj.forward(&(gate * up)?)
    }
}

/// Scaled word embedding that replaces `eoi_token_index` positions with a dedicated
/// learned `eoi_embedding` vector, matching `T5Gemma2TextScaledWordEmbedding`.
#[derive(Debug, Clone)]
pub struct T5Gemma2ScaledWordEmbedding {
    embedding: EmbeddingLayer,
    embed_scale: f64,
    eoi_token_index: u32,
    eoi_embedding: Tensor,
}

impl T5Gemma2ScaledWordEmbedding {
    pub fn from_shared(
        embedding: EmbeddingLayer,
        eoi_embedding: Tensor,
        embed_scale: f64,
        eoi_token_index: u32,
    ) -> Self {
        Self {
            embedding,
            embed_scale,
            eoi_token_index,
            eoi_embedding,
        }
    }

    pub fn new(
        weight: Tensor,
        eoi_embedding: Tensor,
        embed_scale: f64,
        eoi_token_index: u32,
    ) -> Result<Self> {
        let hidden = weight.dim(1)?;
        let embedding = EmbeddingLayer::Dense(Embedding::new(weight, hidden));
        Ok(Self {
            embedding,
            embed_scale,
            eoi_token_index,
            eoi_embedding,
        })
    }

    pub fn load(
        vocab_size: usize,
        hidden_size: usize,
        embed_scale: f64,
        eoi_token_index: u32,
        quant_mode: QuantMode,
        vb: VarBuilder,
    ) -> Result<(Self, Option<Tensor>)> {
        let emb = embedding(vocab_size, hidden_size, vb.clone())?;
        let raw_weight = emb.embeddings().clone();
        let eoi_embedding = vb
            .get(hidden_size, "eoi_embedding")
            .or_else(|_| Tensor::zeros(hidden_size, raw_weight.dtype(), raw_weight.device()))?;
        if quant_mode.is_quantized() {
            let int8_emb =
                Int8Embedding::from_dense(&raw_weight, raw_weight.dtype(), raw_weight.device())?;
            Ok((
                Self {
                    embedding: EmbeddingLayer::Int8(int8_emb),
                    embed_scale,
                    eoi_token_index,
                    eoi_embedding,
                },
                Some(raw_weight),
            ))
        } else {
            Ok((
                Self {
                    embedding: EmbeddingLayer::Dense(emb),
                    embed_scale,
                    eoi_token_index,
                    eoi_embedding,
                },
                None,
            ))
        }
    }

    pub fn embedding_layer(&self) -> &EmbeddingLayer {
        &self.embedding
    }

    pub fn dense_weight(&self) -> Option<&Tensor> {
        self.embedding.dense_weight()
    }

    pub fn eoi_embedding(&self) -> &Tensor {
        &self.eoi_embedding
    }

    pub fn embed_scale(&self) -> f64 {
        self.embed_scale
    }

    pub fn weight_bytes(&self) -> usize {
        self.embedding.weight_bytes()
    }

    pub fn gpu_weight_bytes(&self) -> usize {
        self.embedding.gpu_weight_bytes()
    }

    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let mut embeds = (self.embedding.forward(input_ids)? * self.embed_scale)?;
        // Replace positions matching `eoi_token_index` with `eoi_embedding`.
        let eoi_id = Tensor::new(self.eoi_token_index, input_ids.device())?
            .to_dtype(input_ids.dtype())?
            .broadcast_as(input_ids.shape())?;
        let is_eoi = input_ids.eq(&eoi_id)?; // [B, L] u8
        let any_eoi = is_eoi.to_dtype(DType::U32)?.sum_all()?.to_scalar::<u32>()? > 0;
        if any_eoi {
            let mask = is_eoi.unsqueeze(D::Minus1)?.broadcast_as(embeds.shape())?;
            let eoi_vec = self
                .eoi_embedding
                .to_dtype(embeds.dtype())?
                .broadcast_as(embeds.shape())?;
            embeds = mask.where_cond(&eoi_vec, &embeds)?;
        }
        Ok(embeds)
    }
}

/// Precomputed per-layer-type RoPE tables (`full_attention` and `sliding_attention`).
#[derive(Debug, Clone)]
pub struct RopeTable {
    cos: Tensor, // [max_pos, head_dim / 2] F32
    sin: Tensor, // [max_pos, head_dim / 2] F32
}

impl RopeTable {
    pub fn new(
        head_dim: usize,
        max_position_embeddings: usize,
        rope_theta: f64,
        linear_factor: Option<f64>,
        device: &Device,
    ) -> Result<Self> {
        let half = head_dim / 2;
        let inv_freq: Vec<f32> = (0..head_dim)
            .step_by(2)
            .map(|i| {
                let base = 1.0_f64 / rope_theta.powf(i as f64 / head_dim as f64);
                let scaled = match linear_factor {
                    Some(f) if f > 0.0 => base / f,
                    _ => base,
                };
                scaled as f32
            })
            .collect();
        let inv_freq = Tensor::from_vec(inv_freq, (1, half), device)?;
        let pos = Tensor::arange(0u32, max_position_embeddings as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((max_position_embeddings, 1))?;
        let freqs = pos.matmul(&inv_freq)?;
        Ok(Self {
            cos: freqs.cos()?,
            sin: freqs.sin()?,
        })
    }

    /// Slice contiguous `[start, start + len)` returning `(cos, sin)` of shape `[len, head_dim / 2]`.
    pub fn slice_range(&self, start: usize, len: usize) -> Result<(Tensor, Tensor)> {
        let cos = self.cos.narrow(0, start, len)?.contiguous()?;
        let sin = self.sin.narrow(0, start, len)?.contiguous()?;
        Ok((cos, sin))
    }

    /// Gather arbitrary `position_ids` of shape `[B, L]` returning `(cos, sin)` of shape `[B, L, head_dim / 2]`.
    pub fn index_positions(&self, position_ids: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, l) = position_ids.dims2()?;
        let flat = position_ids.reshape(b * l)?.to_dtype(DType::U32)?;
        let half = self.cos.dim(1)?;
        let cos = self.cos.index_select(&flat, 0)?.reshape((b, l, half))?;
        let sin = self.sin.index_select(&flat, 0)?.reshape((b, l, half))?;
        Ok((cos, sin))
    }
}

/// Manages RoPE tables keyed by `LayerType` (`FullAttention`, `SlidingAttention`).
#[derive(Debug, Clone)]
pub struct T5Gemma2RotaryEmbedding {
    tables: HashMap<LayerType, RopeTable>,
    max_position_embeddings: usize,
}

impl T5Gemma2RotaryEmbedding {
    pub fn new(config: &T5Gemma2TextConfig, device: &Device) -> Result<Self> {
        let mut tables = HashMap::new();
        for lt in config.resolved_layer_types() {
            if tables.contains_key(&lt) {
                continue;
            }
            let theta = match lt {
                LayerType::FullAttention => config.global_rope_theta(),
                LayerType::SlidingAttention => config.local_rope_theta(),
            };
            let factor = config.rope_linear_factor(lt);
            tables.insert(
                lt,
                RopeTable::new(
                    config.head_dim,
                    config.max_position_embeddings,
                    theta,
                    factor,
                    device,
                )?,
            );
        }
        Ok(Self {
            tables,
            max_position_embeddings: config.max_position_embeddings,
        })
    }

    pub fn slice_range(
        &self,
        layer_type: LayerType,
        start: usize,
        len: usize,
    ) -> Result<(Tensor, Tensor)> {
        let table = self
            .tables
            .get(&layer_type)
            .ok_or_else(|| candle_core::Error::Msg(format!("missing RoPE table for {layer_type:?}")))?;
        if start + len > self.max_position_embeddings {
            candle_core::bail!(
                "RoPE position overflow: start={start} + len={len} > max_position_embeddings={}",
                self.max_position_embeddings
            );
        }
        table.slice_range(start, len)
    }

    pub fn index_positions(
        &self,
        layer_type: LayerType,
        position_ids: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let table = self
            .tables
            .get(&layer_type)
            .ok_or_else(|| candle_core::Error::Msg(format!("missing RoPE table for {layer_type:?}")))?;
        table.index_positions(position_ids)
    }
}

/// Apply NeoX/half-split RoPE to `(q, k)` of shape `[B, H, L, D]` in F32.
///
/// Supports `cos`/`sin` of shape `[L, D/2]` (fast `candle_nn::rotary_emb::rope` path)
/// or `[B, L, D/2]` (general batched position_ids path).
pub fn apply_rotary_pos_emb(
    q: &Tensor,
    k: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let orig_dtype = q.dtype();
    let q_f32 = q.to_dtype(DType::F32)?.contiguous()?;
    let k_f32 = k.to_dtype(DType::F32)?.contiguous()?;
    let (q_out, k_out) = if cos.rank() == 2 {
        (
            candle_nn::rotary_emb::rope(&q_f32, cos, sin)?,
            candle_nn::rotary_emb::rope(&k_f32, cos, sin)?,
        )
    } else {
        let cos_full = Tensor::cat(&[cos, cos], D::Minus1)?.unsqueeze(1)?; // [B, 1, L, D]
        let sin_full = Tensor::cat(&[sin, sin], D::Minus1)?.unsqueeze(1)?; // [B, 1, L, D]
        let q_rot = rotate_half(&q_f32)?;
        let k_rot = rotate_half(&k_f32)?;
        (
            (q_f32.broadcast_mul(&cos_full)? + q_rot.broadcast_mul(&sin_full)?)?,
            (k_f32.broadcast_mul(&cos_full)? + k_rot.broadcast_mul(&sin_full)?)?,
        )
    };
    if orig_dtype != DType::F32 {
        Ok((q_out.to_dtype(orig_dtype)?, k_out.to_dtype(orig_dtype)?))
    } else {
        Ok((q_out, k_out))
    }
}

fn rotate_half(x: &Tensor) -> Result<Tensor> {
    let last_dim = x.dim(D::Minus1)?;
    let half = last_dim / 2;
    let x1 = x.narrow(D::Minus1, 0, half)?;
    let x2 = x.narrow(D::Minus1, half, half)?;
    Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)
}

/// Expand key/value heads for Grouped-Query Attention:
/// `[B, n_kv, L, D] -> [B, n_kv * n_rep, L, D]`.
pub fn repeat_kv(x: &Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        return Ok(x.clone());
    }
    let (b, n_kv, l, d) = x.dims4()?;
    x.unsqueeze(2)?
        .expand((b, n_kv, n_rep, l, d))?
        .reshape((b, n_kv * n_rep, l, d))
}

/// Optional sliding-window bounds `(window_size_left, window_size_right)` for FlashAttention.
///
/// Matches FlashAttention-2 semantics: query `q` attends to key `k` iff
/// `q - k <= left` (when `left` is `Some`) and `k - q <= right` (when `right` is `Some`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlidingWindow {
    pub left: Option<usize>,
    pub right: Option<usize>,
}

/// Scaled dot-product attention with optional `attn_logit_softcapping`,
/// additive attention mask (`[B, 1, Q, K]`), and F32 softmax stability.
///
/// Dispatches to:
/// - **CUDA (`--features flash-attn`)**: `candle-flash-attn` (FlashAttention-2, native GQA,
///   `head_dim <= 256`, `F16`/`BF16`, softcap, and sliding window).
/// - **Apple Silicon Metal (`--features metal`)**: `candle_nn::ops::sdpa` (MLX `steel_attention`
///   FlashAttention for `q_len > 8` with arbitrary 4D masks, and `sdpa_vector` / `sdpa_vector_2pass`
///   FlashDecoding for unmasked `q_len == 1`, both with native GQA and `head_dim` up to 256).
/// - **Fallback (CPU / unsupported shapes/masks)**: native matmul with F32 softmax stability.
pub fn attention_forward(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    attn_mask: Option<&Tensor>,
    scaling: f64,
    softcap: Option<f64>,
    n_rep: usize,
) -> Result<Tensor> {
    attention_forward_with_window(q, k, v, attn_mask, None, scaling, softcap, n_rep)
}

/// Scaled dot-product attention with optional FlashAttention sliding-window metadata.
///
/// When `window` is `Some`, it indicates that `attn_mask` (if provided) encodes *only* that
/// sliding-window pattern (no arbitrary padding), allowing CUDA FlashAttention-2 to execute
/// directly with `window_size_left`/`window_size_right` without materializing a dense mask.
#[allow(clippy::too_many_arguments)]
pub fn attention_forward_with_window(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    attn_mask: Option<&Tensor>,
    window: Option<SlidingWindow>,
    scaling: f64,
    softcap: Option<f64>,
    n_rep: usize,
) -> Result<Tensor> {
    let (b, q_heads, q_len, head_dim) = q.dims4()?;
    let k_len = k.dim(2)?;

    // 1. CUDA FlashAttention-2 fast path (`candle-flash-attn`).
    // Supports F16/BF16, head_dim <= 256 (multiple of 8), native GQA, softcap, and sliding window.
    #[cfg(feature = "flash-attn")]
    {
        let can_use_cuda_flash = q.device().is_cuda()
            && matches!(q.dtype(), DType::F16 | DType::BF16)
            && head_dim <= 256
            && head_dim % 8 == 0
            && (attn_mask.is_none() || window.is_some());
        if can_use_cuda_flash {
            let (window_size_left, window_size_right) = match window {
                Some(w) => (w.left, w.right),
                None => (None, None),
            };
            // `candle-flash-attn` expects `[B, L, H, D]` with contiguous last dimension.
            let q_fa = q.transpose(1, 2)?.contiguous()?;
            let k_fa = k.transpose(1, 2)?.contiguous()?;
            let v_fa = v.transpose(1, 2)?.contiguous()?;
            let op = candle_flash_attn::FlashAttn {
                softmax_scale: scaling as f32,
                alibi_slopes: None,
                window_size_left,
                window_size_right,
                softcap: softcap.map(|c| c as f32),
            };
            let out = q_fa.apply_op3(&k_fa, &v_fa, op)?;
            return out.transpose(1, 2);
        }
    }
    #[cfg(not(feature = "flash-attn"))]
    let _ = window;

    // 2. Apple Silicon Metal FlashAttention / FlashDecoding fast path (`candle_nn::ops::sdpa`).
    // Uses MLX `steel_attention` (full FlashAttention, q_len > 8, supports masks & head_dim up to 256)
    // and `sdpa_vector` / `sdpa_vector_2pass` (FlashDecoding, unmasked q_len == 1, supports softcap).
    // Both paths handle GQA natively without `repeat_kv`.
    if q.device().is_metal()
        && matches!(q.dtype(), DType::F16 | DType::BF16 | DType::F32)
        && q_len <= k_len
    {
        let can_use_metal_vector = q_len == 1
            && attn_mask.is_none()
            && matches!(head_dim, 32 | 64 | 96 | 128 | 256);
        // `steel_attention` with `head_dim == 256` in F32 needs 53,760 B of threadgroup memory,
        // exceeding Apple Silicon's 32,768 B limit; F16/BF16 uses half (~26 KB) and fits cleanly.
        let full_dtype_fits_smem =
            head_dim <= 128 || matches!(q.dtype(), DType::F16 | DType::BF16);
        let can_use_metal_full = q_len > 8
            && softcap.is_none()
            && full_dtype_fits_smem
            && matches!(head_dim, 32 | 64 | 72 | 80 | 96 | 128 | 256);

        if can_use_metal_vector {
            let softcapping = softcap.unwrap_or(1.0) as f32;
            return sdpa(
                &q.contiguous()?,
                &k.contiguous()?,
                &v.contiguous()?,
                None,
                false,
                scaling as f32,
                softcapping,
            );
        }

        if can_use_metal_full {
            let mask_expanded = match attn_mask {
                Some(m) => {
                    let m = if m.dtype() != q.dtype() {
                        m.to_dtype(q.dtype())?
                    } else {
                        m.clone()
                    };
                    // Broadcast `[B, 1, Q, K]` -> `[B, H, Q, K]` with stride 0 on head dim (zero-copy).
                    Some(m.broadcast_as((b, q_heads, q_len, k_len))?)
                }
                None => None,
            };
            return sdpa(
                &q.contiguous()?,
                &k.contiguous()?,
                &v.contiguous()?,
                mask_expanded.as_ref(),
                false,
                scaling as f32,
                1.0,
            );
        }
    }

    // 3. Fallback native matmul path (CPU, small q_len with mask, or unsupported head_dim/dtype).
    let k = repeat_kv(k, n_rep)?;
    let v = repeat_kv(v, n_rep)?;
    let orig_dtype = q.dtype();
    let mut scores = (q
        .contiguous()?
        .matmul(&k.transpose(2, 3)?.contiguous()?)?
        .to_dtype(DType::F32)?
        * scaling)?;
    if let Some(cap) = softcap {
        scores = ((scores / cap)?.tanh()? * cap)?;
    }
    if let Some(mask) = attn_mask {
        let mask = if mask.dtype() != DType::F32 {
            mask.to_dtype(DType::F32)?
        } else {
            mask.clone()
        };
        scores = scores.broadcast_add(&mask)?;
    }
    let probs = candle_nn::ops::softmax_last_dim(&scores)?.to_dtype(orig_dtype)?;
    probs.matmul(&v.contiguous()?)
}
