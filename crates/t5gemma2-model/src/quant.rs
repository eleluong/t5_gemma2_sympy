use std::sync::Arc;

use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::{Embedding, Linear, VarBuilder};
use serde::{Deserialize, Serialize};

/// Weight quantization mode for linear projections and LM head.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum QuantMode {
    #[default]
    None,
    /// 8-bit GGML block quantization (block size 32, ~2x smaller than FP16/BF16, near-lossless).
    Q8_0,
    /// 4-bit GGML block quantization (block size 32, ~3.5x smaller than FP16/BF16).
    Q4_0,
    /// 4-bit K-quant (block size 256; automatically falls back to Q4_0 when in_dim % 256 != 0).
    Q4K,
    /// Adaptive mixed precision (Q8_0 for lm_head, boundary/full-attention layers, attention
    /// projections, and outlier-heavy MLP down_proj; Q4K for interior sliding-attention MLPs).
    Mixed,
}

impl QuantMode {
    pub fn is_quantized(self) -> bool {
        !matches!(self, Self::None)
    }

    pub fn select_ggml_dtype(self, in_features: usize) -> Option<GgmlDType> {
        match self {
            Self::None => None,
            Self::Q8_0 | Self::Mixed if in_features % 32 == 0 => Some(GgmlDType::Q8_0),
            Self::Q4_0 if in_features % 32 == 0 => Some(GgmlDType::Q4_0),
            Self::Q4K if in_features % 256 == 0 => Some(GgmlDType::Q4K),
            Self::Q4K if in_features % 32 == 0 => Some(GgmlDType::Q4_0),
            _ => None,
        }
    }
}

/// Linear layer supporting both dense (F32/F16/BF16) and Candle native quantized (`QMatMul`) weights.
#[derive(Debug, Clone)]
pub enum LinearLayer {
    Dense(Linear),
    Quantized {
        qmatmul: QMatMul,
        bias: Option<Tensor>,
        ggml_dtype: GgmlDType,
        storage_bytes: usize,
    },
}

impl LinearLayer {
    pub fn load(
        in_features: usize,
        out_features: usize,
        with_bias: bool,
        quant_mode: QuantMode,
        target_device: &Device,
        vb: VarBuilder,
    ) -> Result<Self> {
        let weight = vb.get((out_features, in_features), "weight")?;
        let bias = if with_bias {
            Some(vb.get(out_features, "bias")?)
        } else {
            None
        };
        Self::from_dense_weight(weight, bias, quant_mode, target_device)
    }

    /// Quantize an existing dense `[out_features, in_features]` weight tensor (e.g. tied `lm_head`).
    pub fn from_weight_tensor(
        weight: &Tensor,
        bias: Option<Tensor>,
        ggml_dtype: GgmlDType,
        device: &Device,
    ) -> Result<Self> {
        let (out_features, in_features) = weight.dims2()?;
        // Quantize on CPU in F32 then upload compact quantized blocks directly to target device.
        let w_cpu = weight.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
        let qtensor = QTensor::quantize_onto(&w_cpu, ggml_dtype, device)?;
        let storage_bytes = qtensor.storage_size_in_bytes();
        let qmatmul = QMatMul::from_qtensor(qtensor)?;
        let bias = match bias {
            Some(b) => Some(b.to_device(device)?),
            None => None,
        };
        let _ = (out_features, in_features);
        Ok(Self::Quantized {
            qmatmul,
            bias,
            ggml_dtype,
            storage_bytes,
        })
    }

    pub fn from_dense_weight(
        weight: Tensor,
        bias: Option<Tensor>,
        quant_mode: QuantMode,
        device: &Device,
    ) -> Result<Self> {
        let (_, in_features) = weight.dims2()?;
        if let Some(ggml_dt) = quant_mode.select_ggml_dtype(in_features) {
            Self::from_weight_tensor(&weight, bias, ggml_dt, device)
        } else {
            let weight = weight.to_device(device)?;
            let bias = match bias {
                Some(b) => Some(b.to_device(device)?),
                None => None,
            };
            Ok(Self::Dense(Linear::new(weight, bias)))
        }
    }

    pub fn weight_bytes(&self) -> usize {
        match self {
            Self::Dense(l) => l.weight().elem_count() * l.weight().dtype().size_in_bytes(),
            Self::Quantized { storage_bytes, .. } => *storage_bytes,
        }
    }
}

impl Module for LinearLayer {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(l) => {
                #[cfg(feature = "metal")]
                if xs.device().is_metal()
                    && crate::metal_fused::metal_fused_enabled()
                    && matches!(xs.dtype(), DType::BF16 | DType::F16)
                {
                    let w = l.weight();
                    let k = w.dim(1)?;
                    if xs.elem_count() == k && k % 4 == 0 && w.dtype() == xs.dtype() {
                        return crate::metal_fused::fused_gemv_vec4(xs, w, l.bias());
                    }
                }
                l.forward(xs)
            }
            Self::Quantized { qmatmul, bias, .. } => {
                let orig_dtype = xs.dtype();
                let x_f32 = if orig_dtype != DType::F32 {
                    xs.to_dtype(DType::F32)?.contiguous()?
                } else if xs.is_contiguous() {
                    xs.clone()
                } else {
                    xs.contiguous()?
                };
                let mut out = qmatmul.forward(&x_f32)?;
                if orig_dtype != DType::F32 {
                    out = out.to_dtype(orig_dtype)?;
                }
                if let Some(b) = bias {
                    out = out.broadcast_add(b)?;
                }
                Ok(out)
            }
        }
    }
}

/// Per-row symmetric INT8 embedding table kept on CPU (zero GPU VRAM), dequantizing only the
/// requested token rows on lookup (modeled on `spancall-model::Int8Embedding`).
#[derive(Debug, Clone)]
pub struct Int8Embedding {
    data: Arc<Vec<i8>>,
    scales: Arc<Vec<f32>>,
    vocab_size: usize,
    hidden_size: usize,
    out_dtype: DType,
    device: Device,
}

impl Int8Embedding {
    pub fn from_dense(weight: &Tensor, out_dtype: DType, device: &Device) -> Result<Self> {
        let (vocab_size, hidden_size) = weight.dims2()?;
        let flat = weight
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut data = vec![0i8; vocab_size * hidden_size];
        let mut scales = vec![1.0f32; vocab_size];
        for v in 0..vocab_size {
            let row = &flat[v * hidden_size..(v + 1) * hidden_size];
            let max_abs = row.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let scale = if max_abs > 1e-8 { 127.0 / max_abs } else { 1.0 };
            scales[v] = scale;
            let dst = &mut data[v * hidden_size..(v + 1) * hidden_size];
            for k in 0..hidden_size {
                dst[k] = (row[k] * scale).round().clamp(-127.0, 127.0) as i8;
            }
        }
        Ok(Self {
            data: Arc::new(data),
            scales: Arc::new(scales),
            vocab_size,
            hidden_size,
            out_dtype,
            device: device.clone(),
        })
    }

    pub fn forward(&self, indexes: &Tensor) -> Result<Tensor> {
        let mut out_dims = indexes.dims().to_vec();
        let flat_ids = indexes
            .to_device(&Device::Cpu)?
            .to_dtype(DType::U32)?
            .flatten_all()?
            .to_vec1::<u32>()?;
        let d = self.hidden_size;
        let mut out = vec![0.0f32; flat_ids.len() * d];
        for (row_idx, &tok) in flat_ids.iter().enumerate() {
            let tid = (tok as usize).min(self.vocab_size.saturating_sub(1));
            let inv_scale = 1.0 / self.scales[tid].max(1e-12);
            let src = &self.data[tid * d..(tid + 1) * d];
            let dst = &mut out[row_idx * d..(row_idx + 1) * d];
            for k in 0..d {
                dst[k] = (src[k] as f32) * inv_scale;
            }
        }
        out_dims.push(d);
        let t = Tensor::from_vec(out, out_dims, &self.device)?;
        if self.out_dtype != DType::F32 {
            t.to_dtype(self.out_dtype)
        } else {
            Ok(t)
        }
    }

    pub fn weight_bytes(&self) -> usize {
        self.data.len() + self.scales.len() * std::mem::size_of::<f32>()
    }
}

/// Exact BF16 embedding table kept on CPU (zero GPU VRAM, zero quantization error),
/// uploading only the requested token rows on lookup.
#[derive(Debug, Clone)]
pub struct CpuBf16Embedding {
    data: Arc<Vec<half::bf16>>,
    vocab_size: usize,
    hidden_size: usize,
    out_dtype: DType,
    device: Device,
}

impl CpuBf16Embedding {
    pub fn from_dense(weight: &Tensor, out_dtype: DType, device: &Device) -> Result<Self> {
        let (vocab_size, hidden_size) = weight.dims2()?;
        let flat = weight
            .to_device(&Device::Cpu)?
            .to_dtype(DType::BF16)?
            .flatten_all()?
            .to_vec1::<half::bf16>()?;
        Ok(Self {
            data: Arc::new(flat),
            vocab_size,
            hidden_size,
            out_dtype,
            device: device.clone(),
        })
    }

    pub fn forward(&self, indexes: &Tensor) -> Result<Tensor> {
        let mut out_dims = indexes.dims().to_vec();
        let flat_ids = indexes
            .to_device(&Device::Cpu)?
            .to_dtype(DType::U32)?
            .flatten_all()?
            .to_vec1::<u32>()?;
        let d = self.hidden_size;
        out_dims.push(d);
        if self.out_dtype == DType::BF16 {
            let mut out = vec![half::bf16::ZERO; flat_ids.len() * d];
            for (row_idx, &tok) in flat_ids.iter().enumerate() {
                let tid = (tok as usize).min(self.vocab_size.saturating_sub(1));
                let src = &self.data[tid * d..(tid + 1) * d];
                out[row_idx * d..(row_idx + 1) * d].copy_from_slice(src);
            }
            Tensor::from_vec(out, out_dims, &self.device)
        } else {
            let mut out = vec![0.0f32; flat_ids.len() * d];
            for (row_idx, &tok) in flat_ids.iter().enumerate() {
                let tid = (tok as usize).min(self.vocab_size.saturating_sub(1));
                let src = &self.data[tid * d..(tid + 1) * d];
                let dst = &mut out[row_idx * d..(row_idx + 1) * d];
                for k in 0..d {
                    dst[k] = src[k].to_f32();
                }
            }
            let t = Tensor::from_vec(out, out_dims, &self.device)?;
            if self.out_dtype != DType::F32 {
                t.to_dtype(self.out_dtype)
            } else {
                Ok(t)
            }
        }
    }

    pub fn weight_bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<half::bf16>()
    }
}

/// Embedding table backed by dense GPU/CPU tensor, exact CPU BF16, or compact CPU `Int8Embedding`.
#[derive(Debug, Clone)]
pub enum EmbeddingLayer {
    Dense(Embedding),
    CpuBf16(CpuBf16Embedding),
    Int8(Int8Embedding),
}

impl EmbeddingLayer {
    pub fn forward(&self, indexes: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(e) => e.forward(indexes),
            Self::CpuBf16(e) => e.forward(indexes),
            Self::Int8(e) => e.forward(indexes),
        }
    }

    pub fn dense_weight(&self) -> Option<&Tensor> {
        match self {
            Self::Dense(e) => Some(e.embeddings()),
            Self::CpuBf16(_) | Self::Int8(_) => None,
        }
    }

    pub fn weight_bytes(&self) -> usize {
        match self {
            Self::Dense(e) => e.embeddings().elem_count() * e.embeddings().dtype().size_in_bytes(),
            Self::CpuBf16(e) => e.weight_bytes(),
            Self::Int8(e) => e.weight_bytes(),
        }
    }

    pub fn gpu_weight_bytes(&self) -> usize {
        match self {
            Self::Dense(e) => {
                if e.embeddings().device().is_cpu() {
                    0
                } else {
                    e.embeddings().elem_count() * e.embeddings().dtype().size_in_bytes()
                }
            }
            Self::CpuBf16(_) | Self::Int8(_) => 0,
        }
    }
}
