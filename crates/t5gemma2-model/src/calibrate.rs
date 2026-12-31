//! Activation-aware (AWQ / SmoothQuant) per-channel calibration for T5Gemma 2 quantization.
//!
//! Collects per-channel input activation RMS statistics for every `(RMSNorm -> Linear)` pair:
//! - `encoder.layers.{i}.pre_attn`  (`pre_self_attn_layernorm` -> `qkv_proj`)
//! - `encoder.layers.{i}.pre_mlp`   (`pre_feedforward_layernorm` -> `gate_up_proj`)
//! - `decoder.layers.{i}.pre_attn`  (`pre_self_attn_layernorm` -> `qkv_proj`)
//! - `decoder.layers.{i}.pre_mlp`   (`pre_feedforward_layernorm` -> `gate_up_proj`)
//! - `decoder.final_norm`           (`decoder.norm` -> `lm_head`)
//!
//! At quantized load time, diagonal scales `s_j = clamp((rms_j / mean_rms)^alpha, 0.25, 4.0)`
//! are folded into `(1 + w_norm) / s` and `W * s` *before* GGML `Q8_0`/`Q4_0`/`Q4K` block
//! quantization. This is mathematically lossless in FP32, adds **zero** runtime overhead or VRAM,
//! and allocates higher quantization precision to outlier-bearing channels.

use std::collections::HashMap;
use std::sync::Arc;

use candle_core::{DType, Device, Result, Tensor};

use crate::hooks::{ModelHook, OpKind};
use crate::model::T5Gemma2ForConditionalGeneration;

/// Per-channel AWQ diagonal scale vectors (`s[0..hidden_size]` in F32) and per-tensor outlier
/// scores (`max_abs / mean_rms`) keyed by layer name, used both for AWQ weight scaling and for
/// sensitivity-guided mixed-precision layer promotion (`ComputeType::Mixed`).
#[derive(Debug, Clone, Default)]
pub struct CalibrationScales {
    pub scales: Arc<HashMap<String, Vec<f32>>>,
    /// Per-layer activation outlier ratio (`max_channel_abs / global_rms`); higher = more sensitive.
    pub outlier_scores: Arc<HashMap<String, f32>>,
    /// Keys promoted to `Q8_0` in `QuantMode::Mixed` (top outlier-heavy `mlp_down` projections).
    pub promoted_to_q8: Arc<std::collections::HashSet<String>>,
}

impl CalibrationScales {
    pub fn get(&self, key: &str) -> Option<&[f32]> {
        self.scales.get(key).map(Vec::as_slice)
    }

    pub fn is_promoted_to_q8(&self, key: &str) -> bool {
        self.promoted_to_q8.contains(key)
    }

    pub fn is_empty(&self) -> bool {
        self.scales.is_empty()
    }

    pub fn len(&self) -> usize {
        self.scales.len()
    }
}

/// Apply AWQ diagonal scale `s` to a Gemma RMSNorm weight `w` (`(1 + w) / s - 1`).
pub fn scale_gemma_rmsnorm_weight(weight: &Tensor, scales: &[f32]) -> Result<Tensor> {
    let orig_dtype = weight.dtype();
    let s = Tensor::from_vec(scales.to_vec(), scales.len(), weight.device())?;
    let w_f32 = weight.to_dtype(DType::F32)?;
    let scaled = (((w_f32 + 1.0)? / s)? - 1.0)?;
    if orig_dtype != DType::F32 {
        scaled.to_dtype(orig_dtype)
    } else {
        Ok(scaled)
    }
}

/// Apply AWQ diagonal scale `s` to a `[out_features, in_features]` linear weight (`W * s`).
pub fn scale_linear_weight_cols(weight: &Tensor, scales: &[f32]) -> Result<Tensor> {
    let orig_dtype = weight.dtype();
    let s = Tensor::from_vec(scales.to_vec(), (1, scales.len()), weight.device())?;
    let w_f32 = weight.to_dtype(DType::F32)?;
    let scaled = w_f32.broadcast_mul(&s)?;
    if orig_dtype != DType::F32 {
        scaled.to_dtype(orig_dtype)
    } else {
        Ok(scaled)
    }
}

/// Apply inverse AWQ diagonal scale `1 / s` to rows of a `[out_features, in_features]` weight (`W / s`).
pub fn inv_scale_linear_weight_rows(weight: &Tensor, scales: &[f32]) -> Result<Tensor> {
    let orig_dtype = weight.dtype();
    let inv_s: Vec<f32> = scales.iter().map(|&v| 1.0 / v).collect();
    let s = Tensor::from_vec(inv_s, (scales.len(), 1), weight.device())?;
    let w_f32 = weight.to_dtype(DType::F32)?;
    let scaled = w_f32.broadcast_mul(&s)?;
    if orig_dtype != DType::F32 {
        scaled.to_dtype(orig_dtype)
    } else {
        Ok(scaled)
    }
}

/// Hook that accumulates per-channel sum-of-squares for post-norm activations during calibration.
#[derive(Debug, Default)]
pub struct CalibrationCollector {
    sum_sq: HashMap<String, Vec<f64>>,
    max_abs: HashMap<String, f64>,
    counts: HashMap<String, usize>,
}

impl CalibrationCollector {
    pub fn new() -> Self {
        Self::default()
    }

    fn key_for(pass: &'static str, layer_idx: Option<usize>, op: OpKind) -> Option<String> {
        match (pass, layer_idx, op) {
            ("encoder", Some(i), OpKind::PreAttnNorm) => Some(format!("encoder.layers.{i}.pre_attn")),
            ("encoder", Some(i), OpKind::PreMlpNorm) => Some(format!("encoder.layers.{i}.pre_mlp")),
            ("encoder", Some(i), OpKind::MlpDownInput) => Some(format!("encoder.layers.{i}.mlp_down")),
            ("decoder", Some(i), OpKind::PreAttnNorm) => Some(format!("decoder.layers.{i}.pre_attn")),
            ("decoder", Some(i), OpKind::PreMlpNorm) => Some(format!("decoder.layers.{i}.pre_mlp")),
            ("decoder", Some(i), OpKind::MlpDownInput) => Some(format!("decoder.layers.{i}.mlp_down")),
            ("decoder", None, OpKind::FinalNorm) => Some("decoder.final_norm".to_string()),
            _ => None,
        }
    }

    fn observe(&mut self, key: String, tensor: &Tensor) {
        let Ok(t_cpu) = tensor.to_dtype(DType::F32).and_then(|t| t.to_device(&Device::Cpu)) else {
            return;
        };
        let dims = t_cpu.dims();
        let Some(&d) = dims.last() else {
            return;
        };
        let Ok(flat) = t_cpu.flatten_all().and_then(|t| t.to_vec1::<f32>()) else {
            return;
        };
        let rows = flat.len() / d.max(1);
        let acc = self.sum_sq.entry(key.clone()).or_insert_with(|| vec![0.0f64; d]);
        let peak = self.max_abs.entry(key.clone()).or_insert(0.0f64);
        for r in 0..rows {
            let row = &flat[r * d..(r + 1) * d];
            for j in 0..d {
                let v = row[j] as f64;
                acc[j] += v * v;
                let av = v.abs();
                if av > *peak {
                    *peak = av;
                }
            }
        }
        *self.counts.entry(key).or_insert(0) += rows;
    }

    /// Convert accumulated channel RMS statistics into AWQ diagonal scales `s_j = (rms_j / mean_rms)^alpha`
    /// and rank `mlp_down` outlier ratios to promote the top-35% most sensitive `down_proj` layers to `Q8_0`.
    pub fn finish(&self, alpha: f64) -> CalibrationScales {
        let mut out = HashMap::with_capacity(self.sum_sq.len());
        let mut outlier_scores = HashMap::with_capacity(self.sum_sq.len());
        let mut down_scores: Vec<(String, f32)> = Vec::new();
        for (key, sq) in &self.sum_sq {
            let n = (*self.counts.get(key).unwrap_or(&0)).max(1) as f64;
            let rms: Vec<f64> = sq.iter().map(|&s| (s / n).sqrt().max(1e-6)).collect();
            let mean_rms = (rms.iter().sum::<f64>() / (rms.len().max(1) as f64)).max(1e-6);
            let peak = *self.max_abs.get(key).unwrap_or(&mean_rms);
            let score = (peak / mean_rms) as f32;
            outlier_scores.insert(key.clone(), score);
            if key.ends_with(".mlp_down") {
                down_scores.push((key.clone(), score));
            }
            let scales: Vec<f32> = rms
                .iter()
                .map(|&r| ((r / mean_rms).powf(alpha)).clamp(0.25, 4.0) as f32)
                .collect();
            out.insert(key.clone(), scales);
        }
        down_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let promote_n = (down_scores.len() * 35 + 99) / 100;
        let promoted_to_q8: std::collections::HashSet<String> = down_scores
            .into_iter()
            .take(promote_n)
            .map(|(k, _)| k)
            .collect();
        CalibrationScales {
            scales: Arc::new(out),
            outlier_scores: Arc::new(outlier_scores),
            promoted_to_q8: Arc::new(promoted_to_q8),
        }
    }
}

impl ModelHook for CalibrationCollector {
    fn is_enabled(&self) -> bool {
        true
    }

    fn wants_tensor_tap(&self, pass: &'static str, layer_idx: Option<usize>, op: OpKind) -> bool {
        Self::key_for(pass, layer_idx, op).is_some()
    }

    fn on_tensor_tap(
        &mut self,
        pass: &'static str,
        layer_idx: Option<usize>,
        op: OpKind,
        tensor: &Tensor,
    ) {
        if let Some(key) = Self::key_for(pass, layer_idx, op) {
            self.observe(key, tensor);
        }
    }
}

/// Collect AWQ calibration scales from a dense model on a list of `(encoder_ids, decoder_ids)` samples.
pub fn collect_calibration_scales(
    dense_model: &T5Gemma2ForConditionalGeneration,
    samples: &[(Vec<u32>, Vec<u32>)],
    alpha: f64,
) -> anyhow::Result<CalibrationScales> {
    let device = dense_model.device();
    let mut collector = CalibrationCollector::new();
    for (enc_ids_vec, dec_ids_vec) in samples {
        if enc_ids_vec.is_empty() || dec_ids_vec.is_empty() {
            continue;
        }
        let enc_ids = Tensor::from_vec(enc_ids_vec.clone(), (1, enc_ids_vec.len()), device)?;
        let dec_ids = Tensor::from_vec(dec_ids_vec.clone(), (1, dec_ids_vec.len()), device)?;
        let enc_hidden = dense_model.encode_with_hook(&enc_ids, None, None, &mut collector)?;
        let _ = dense_model.decode_step_with_hook(
            &dec_ids,
            &enc_hidden,
            None,
            None,
            None,
            false,
            &mut collector,
        )?;
    }
    Ok(collector.finish(alpha))
}
