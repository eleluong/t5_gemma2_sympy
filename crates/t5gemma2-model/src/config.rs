use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device};
use serde::{Deserialize, Serialize};

use crate::quant::QuantMode;

/// Layer attention pattern type used by T5Gemma 2 encoder and decoder layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerType {
    SlidingAttention,
    FullAttention,
}

impl LayerType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SlidingAttention => "sliding_attention",
            Self::FullAttention => "full_attention",
        }
    }

    pub fn is_sliding(self) -> bool {
        matches!(self, Self::SlidingAttention)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RopeLayerParams {
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default)]
    pub factor: Option<f64>,
}

fn default_rope_type() -> String {
    "default".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RopeParameters {
    #[serde(default)]
    pub full_attention: Option<RopeLayerParams>,
    #[serde(default)]
    pub sliding_attention: Option<RopeLayerParams>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RopeScaling {
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
    #[serde(default)]
    pub factor: Option<f64>,
}

/// Text backbone configuration shared by `T5Gemma2TextEncoder` and `T5Gemma2Decoder`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct T5Gemma2TextConfig {
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_num_key_value_heads")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_hidden_activation")]
    pub hidden_activation: String,
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_true")]
    pub use_cache: bool,
    #[serde(default = "default_pad_token_id")]
    pub pad_token_id: Option<u32>,
    #[serde(default = "default_eos_token_id")]
    pub eos_token_id: Option<EosTokenId>,
    #[serde(default = "default_bos_token_id")]
    pub bos_token_id: Option<u32>,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default = "default_query_pre_attn_scalar")]
    pub query_pre_attn_scalar: f64,
    #[serde(default = "default_sliding_window")]
    pub sliding_window: Option<usize>,
    #[serde(default = "default_sliding_window_pattern")]
    pub sliding_window_pattern: usize,
    #[serde(default)]
    pub layer_types: Option<Vec<LayerType>>,
    #[serde(default)]
    pub final_logit_softcapping: Option<f64>,
    #[serde(default)]
    pub attn_logit_softcapping: Option<f64>,
    #[serde(default)]
    pub rope_parameters: Option<RopeParameters>,
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default)]
    pub rope_local_base_freq: Option<f64>,
    #[serde(default)]
    pub rope_scaling: Option<RopeScaling>,
    #[serde(default)]
    pub use_bidirectional_attention: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EosTokenId {
    Single(u32),
    Multiple(Vec<u32>),
}

impl EosTokenId {
    pub fn as_vec(&self) -> Vec<u32> {
        match self {
            Self::Single(id) => vec![*id],
            Self::Multiple(ids) => ids.clone(),
        }
    }
}

impl Default for T5Gemma2TextConfig {
    fn default() -> Self {
        Self {
            vocab_size: default_vocab_size(),
            hidden_size: default_hidden_size(),
            intermediate_size: default_intermediate_size(),
            num_hidden_layers: default_num_hidden_layers(),
            num_attention_heads: default_num_attention_heads(),
            num_key_value_heads: default_num_key_value_heads(),
            head_dim: default_head_dim(),
            hidden_activation: default_hidden_activation(),
            max_position_embeddings: default_max_position_embeddings(),
            rms_norm_eps: default_rms_norm_eps(),
            use_cache: true,
            pad_token_id: default_pad_token_id(),
            eos_token_id: default_eos_token_id(),
            bos_token_id: default_bos_token_id(),
            tie_word_embeddings: true,
            attention_bias: false,
            query_pre_attn_scalar: default_query_pre_attn_scalar(),
            sliding_window: default_sliding_window(),
            sliding_window_pattern: default_sliding_window_pattern(),
            layer_types: None,
            final_logit_softcapping: None,
            attn_logit_softcapping: None,
            rope_parameters: None,
            rope_theta: None,
            rope_local_base_freq: None,
            rope_scaling: None,
            use_bidirectional_attention: false,
        }
    }
}

impl T5Gemma2TextConfig {
    /// Returns the resolved `LayerType` for every layer `0..num_hidden_layers`.
    pub fn resolved_layer_types(&self) -> Vec<LayerType> {
        if let Some(ref types) = self.layer_types {
            if types.len() >= self.num_hidden_layers {
                return types[..self.num_hidden_layers].to_vec();
            }
        }
        let pattern = self.sliding_window_pattern.max(1);
        (0..self.num_hidden_layers)
            .map(|i| {
                if (i + 1) % pattern != 0 {
                    LayerType::SlidingAttention
                } else {
                    LayerType::FullAttention
                }
            })
            .collect()
    }

    pub fn layer_type(&self, layer_idx: usize) -> LayerType {
        if let Some(ref types) = self.layer_types {
            if let Some(&lt) = types.get(layer_idx) {
                return lt;
            }
        }
        let pattern = self.sliding_window_pattern.max(1);
        if (layer_idx + 1) % pattern != 0 {
            LayerType::SlidingAttention
        } else {
            LayerType::FullAttention
        }
    }

    /// Global (`full_attention`) RoPE base theta. Defaults to 1,000,000.0 per HF T5Gemma2TextConfig.
    pub fn global_rope_theta(&self) -> f64 {
        self.rope_parameters
            .as_ref()
            .and_then(|rp| rp.full_attention.as_ref())
            .and_then(|p| p.rope_theta)
            .or(self.rope_theta)
            .unwrap_or(1_000_000.0)
    }

    /// Local (`sliding_attention`) RoPE base theta. Defaults to 10,000.0 per HF T5Gemma2TextConfig.
    pub fn local_rope_theta(&self) -> f64 {
        self.rope_parameters
            .as_ref()
            .and_then(|rp| rp.sliding_attention.as_ref())
            .and_then(|p| p.rope_theta)
            .or(self.rope_local_base_freq)
            .unwrap_or(10_000.0)
    }

    /// Optional linear RoPE scaling factor for `layer_type`.
    pub fn rope_linear_factor(&self, layer_type: LayerType) -> Option<f64> {
        let params = self.rope_parameters.as_ref().and_then(|rp| match layer_type {
            LayerType::FullAttention => rp.full_attention.as_ref(),
            LayerType::SlidingAttention => rp.sliding_attention.as_ref(),
        });
        if let Some(p) = params {
            if p.rope_type == "linear" {
                return p.factor;
            }
        }
        if layer_type == LayerType::FullAttention {
            if let Some(ref rs) = self.rope_scaling {
                if rs.rope_type == "linear" {
                    return rs.factor;
                }
            }
        }
        None
    }

    pub fn num_key_value_groups(&self) -> usize {
        self.num_attention_heads / self.num_key_value_heads.max(1)
    }

    pub fn attn_scaling(&self) -> f64 {
        self.query_pre_attn_scalar.powf(-0.5)
    }
}

/// SigLIP vision tower configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SiglipVisionConfig {
    #[serde(default = "default_vision_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_vision_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_vision_num_hidden_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_vision_num_attention_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_num_channels")]
    pub num_channels: usize,
    #[serde(default = "default_image_size")]
    pub image_size: usize,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_hidden_activation")]
    pub hidden_act: String,
    #[serde(default = "default_rms_norm_eps")]
    pub layer_norm_eps: f64,
    #[serde(default)]
    pub vision_use_head: bool,
}

impl Default for SiglipVisionConfig {
    fn default() -> Self {
        Self {
            hidden_size: default_vision_hidden_size(),
            intermediate_size: default_vision_intermediate_size(),
            num_hidden_layers: default_vision_num_hidden_layers(),
            num_attention_heads: default_vision_num_attention_heads(),
            num_channels: default_num_channels(),
            image_size: default_image_size(),
            patch_size: default_patch_size(),
            hidden_act: default_hidden_activation(),
            layer_norm_eps: default_rms_norm_eps(),
            vision_use_head: false,
        }
    }
}

impl SiglipVisionConfig {
    pub fn patches_per_side(&self) -> usize {
        self.image_size / self.patch_size
    }

    pub fn num_patches(&self) -> usize {
        let side = self.patches_per_side();
        side * side
    }
}

/// Encoder configuration wrapping `text_config` and optional `vision_config`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct T5Gemma2EncoderConfig {
    #[serde(default)]
    pub text_config: T5Gemma2TextConfig,
    #[serde(default)]
    pub vision_config: Option<SiglipVisionConfig>,
    #[serde(default = "default_mm_tokens_per_image")]
    pub mm_tokens_per_image: usize,
    #[serde(default = "default_boi_token_index")]
    pub boi_token_index: u32,
    #[serde(default = "default_eoi_token_index")]
    pub eoi_token_index: u32,
    #[serde(default = "default_encoder_image_token_index")]
    pub image_token_index: u32,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
}

impl Default for T5Gemma2EncoderConfig {
    fn default() -> Self {
        Self {
            text_config: T5Gemma2TextConfig::default(),
            vision_config: Some(SiglipVisionConfig::default()),
            mm_tokens_per_image: default_mm_tokens_per_image(),
            boi_token_index: default_boi_token_index(),
            eoi_token_index: default_eoi_token_index(),
            image_token_index: default_encoder_image_token_index(),
            tie_word_embeddings: true,
        }
    }
}

/// Top-level `T5Gemma2Config` matching Hugging Face `config.json` for `google/t5gemma-2-270m-270m` and variants.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct T5Gemma2Config {
    #[serde(default)]
    pub model_type: Option<String>,
    #[serde(default)]
    pub encoder: T5Gemma2EncoderConfig,
    #[serde(default)]
    pub decoder: T5Gemma2TextConfig,
    #[serde(default = "default_true")]
    pub is_encoder_decoder: bool,
    #[serde(default = "default_top_image_token_index")]
    pub image_token_index: u32,
    #[serde(default)]
    pub eoi_token_index: Option<u32>,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    #[serde(default)]
    pub pad_token_id: Option<u32>,
    #[serde(default)]
    pub eos_token_id: Option<EosTokenId>,
    #[serde(default)]
    pub decoder_start_token_id: Option<u32>,
    #[serde(default)]
    pub vocab_size: Option<usize>,
    /// Catch-all for extra HF metadata keys without failing deserialization.
    #[serde(flatten)]
    pub extra: HashMap<String, serde_json::Value>,
}

impl Default for T5Gemma2Config {
    fn default() -> Self {
        Self {
            model_type: Some("t5gemma2".to_string()),
            encoder: T5Gemma2EncoderConfig::default(),
            decoder: T5Gemma2TextConfig::default(),
            is_encoder_decoder: true,
            image_token_index: default_top_image_token_index(),
            eoi_token_index: None,
            tie_word_embeddings: true,
            bos_token_id: Some(2),
            pad_token_id: Some(0),
            eos_token_id: Some(EosTokenId::Single(1)),
            decoder_start_token_id: None,
            vocab_size: None,
            extra: HashMap::new(),
        }
    }
}

impl T5Gemma2Config {
    pub fn from_json_str(s: &str) -> anyhow::Result<Self> {
        let mut cfg: Self = serde_json::from_str(s)?;
        cfg.normalize();
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_file(path: impl AsRef<Path>) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        Self::from_json_str(&text)
    }

    /// Mirrors `T5Gemma2Config.__post_init__` in HF transformers.
    pub fn normalize(&mut self) {
        self.encoder.image_token_index = self.image_token_index;
        if self.eoi_token_index.is_none() {
            self.eoi_token_index = Some(self.encoder.eoi_token_index);
        }
        if self.bos_token_id.is_none() {
            self.bos_token_id = self.decoder.bos_token_id;
        }
        if self.pad_token_id.is_none() {
            self.pad_token_id = self.decoder.pad_token_id;
        }
        if self.eos_token_id.is_none() {
            self.eos_token_id = self.decoder.eos_token_id.clone();
        }
        if self.vocab_size.is_none() {
            self.vocab_size = Some(self.decoder.vocab_size);
        }
    }

    pub fn validate(&self) -> anyhow::Result<()> {
        if !self.is_encoder_decoder {
            anyhow::bail!("T5Gemma2Config requires is_encoder_decoder = true");
        }
        if self.encoder.text_config.hidden_size != self.decoder.hidden_size {
            anyhow::bail!(
                "Imbalanced encoder/decoder hidden_size ({} vs {}) is not supported in T5Gemma2",
                self.encoder.text_config.hidden_size,
                self.decoder.hidden_size
            );
        }
        if self.encoder.text_config.vocab_size != self.decoder.vocab_size {
            anyhow::bail!(
                "Imbalanced encoder/decoder vocab_size ({} vs {}) is not supported in T5Gemma2",
                self.encoder.text_config.vocab_size,
                self.decoder.vocab_size
            );
        }
        if self.encoder.text_config.num_attention_heads
            % self.encoder.text_config.num_key_value_heads
            != 0
        {
            anyhow::bail!("encoder num_attention_heads must be divisible by num_key_value_heads");
        }
        if self.decoder.num_attention_heads % self.decoder.num_key_value_heads != 0 {
            anyhow::bail!("decoder num_attention_heads must be divisible by num_key_value_heads");
        }
        Ok(())
    }

    pub fn resolved_eoi_token_index(&self) -> u32 {
        self.eoi_token_index.unwrap_or(self.encoder.eoi_token_index)
    }

    pub fn resolved_decoder_start_token_id(&self) -> u32 {
        self.decoder_start_token_id
            .or(self.decoder.bos_token_id)
            .or(self.bos_token_id)
            .unwrap_or(2)
    }

    pub fn resolved_eos_token_ids(&self) -> Vec<u32> {
        self.eos_token_id
            .as_ref()
            .or(self.decoder.eos_token_id.as_ref())
            .map(EosTokenId::as_vec)
            .unwrap_or_else(|| vec![1])
    }

    pub fn resolved_pad_token_id(&self) -> u32 {
        self.pad_token_id
            .or(self.decoder.pad_token_id)
            .unwrap_or(0)
    }

    pub fn has_vision(&self) -> bool {
        self.encoder.vision_config.is_some()
    }
}

/// Execution precision & quantization selection (modeled after `spancall-model::ComputeType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeType {
    Auto,
    Float32,
    Float16,
    BFloat16,
    /// 8-bit GGML block quantization (works on CPU, Metal, and CUDA).
    Q8_0,
    /// 4-bit GGML block quantization (works on CPU, Metal, and CUDA).
    Q4_0,
    /// 4-bit K-quantization (falls back to Q4_0 where `in_dim % 256 != 0`).
    Q4K,
    /// Adaptive mixed precision: Q8_0 for sensitive layers (lm_head, boundary/full-attention layers,
    /// attention QKV/O, and outlier-heavy down_proj) + Q4K for interior sliding-attention MLPs.
    Mixed,
}

impl ComputeType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Float32 => "float32",
            Self::Float16 => "float16",
            Self::BFloat16 => "bfloat16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::Q4K => "q4k",
            Self::Mixed => "mixed",
        }
    }

    pub fn quant_mode(self) -> QuantMode {
        match self {
            Self::Q8_0 => QuantMode::Q8_0,
            Self::Q4_0 => QuantMode::Q4_0,
            Self::Q4K => QuantMode::Q4K,
            Self::Mixed => QuantMode::Mixed,
            _ => QuantMode::None,
        }
    }

    pub fn resolve_dtype(self, device: &Device) -> DType {
        match self {
            Self::Float32 => DType::F32,
            Self::Float16 => {
                if device.is_cpu() {
                    DType::F32
                } else {
                    DType::F16
                }
            }
            Self::BFloat16 => {
                if device.is_cpu() {
                    DType::F32
                } else {
                    DType::BF16
                }
            }
            // Gemma 3 / T5Gemma 2 activations overflow FP16 (max 65504); use BF16 on GPU (CUDA & Metal)
            // and F32 on CPU for dense Auto mode.
            Self::Auto => {
                if device.is_cuda() || device.is_metal() {
                    DType::BF16
                } else {
                    DType::F32
                }
            }
            // Candle's quantized QMatMul natively operates on F32 activations; using F32 avoids
            // 140-210 redundant BF16<->F32 cast kernels per decode token.
            Self::Q8_0 | Self::Q4_0 | Self::Q4K | Self::Mixed => DType::F32,
        }
    }
}

/// Model loading options (precision/quantization and optional vision tower).
#[derive(Debug, Clone)]
pub struct LoadOptions {
    pub compute_type: ComputeType,
    pub load_vision: bool,
    /// Optionally quantize only the 262k-vocab `lm_head` to `Q8_0` even in dense `BF16`/`F32` mode
    /// (cuts `lm_head` DRAM traffic by ~2x during decode with minimal quality impact).
    pub lm_head_q8: bool,
    /// Optional AWQ per-channel calibration scales folded into RMSNorm + quantized linear weights.
    pub calibration: Option<crate::calibrate::CalibrationScales>,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            compute_type: ComputeType::Auto,
            load_vision: false,
            lm_head_q8: false,
            calibration: None,
        }
    }
}

pub fn parse_compute_type(spec: &str) -> anyhow::Result<ComputeType> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "auto" | "default" => Ok(ComputeType::Auto),
        "fp32" | "float32" | "f32" => Ok(ComputeType::Float32),
        "fp16" | "float16" | "f16" => Ok(ComputeType::Float16),
        "bf16" | "bfloat16" => Ok(ComputeType::BFloat16),
        "q8_0" | "q8" | "int8" => Ok(ComputeType::Q8_0),
        "q4_0" => Ok(ComputeType::Q4_0),
        "q4k" | "q4_k" | "q4" | "int4" => Ok(ComputeType::Q4K),
        "mixed" | "q4_q8" | "q4k_q8" | "adaptive" => Ok(ComputeType::Mixed),
        other => anyhow::bail!(
            "Unsupported compute_type '{other}'; expected auto|fp32|fp16|bf16|q8_0|q4_0|q4k|mixed"
        ),
    }
}

pub fn select_device(spec: &str) -> anyhow::Result<Device> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "cpu" => Ok(Device::Cpu),
        "cuda" => Ok(Device::new_cuda(0)?),
        "metal" => Ok(Device::new_metal(0)?),
        "auto" => {
            #[cfg(feature = "cuda")]
            if let Ok(d) = Device::new_cuda(0) {
                return Ok(d);
            }
            #[cfg(feature = "metal")]
            if let Ok(d) = Device::new_metal(0) {
                return Ok(d);
            }
            Ok(Device::Cpu)
        }
        other => anyhow::bail!("Unsupported device '{other}'; expected auto|cpu|cuda|metal"),
    }
}

fn default_true() -> bool {
    true
}
fn default_vocab_size() -> usize {
    262_208
}
fn default_hidden_size() -> usize {
    640
}
fn default_intermediate_size() -> usize {
    2048
}
fn default_num_hidden_layers() -> usize {
    18
}
fn default_num_attention_heads() -> usize {
    4
}
fn default_num_key_value_heads() -> usize {
    1
}
fn default_head_dim() -> usize {
    256
}
fn default_hidden_activation() -> String {
    "gelu_pytorch_tanh".to_string()
}
fn default_max_position_embeddings() -> usize {
    32_768
}
fn default_rms_norm_eps() -> f64 {
    1e-6
}
fn default_pad_token_id() -> Option<u32> {
    Some(0)
}
fn default_eos_token_id() -> Option<EosTokenId> {
    Some(EosTokenId::Single(1))
}
fn default_bos_token_id() -> Option<u32> {
    Some(2)
}
fn default_query_pre_attn_scalar() -> f64 {
    256.0
}
fn default_sliding_window() -> Option<usize> {
    Some(512)
}
fn default_sliding_window_pattern() -> usize {
    6
}
fn default_vision_hidden_size() -> usize {
    1152
}
fn default_vision_intermediate_size() -> usize {
    4304
}
fn default_vision_num_hidden_layers() -> usize {
    27
}
fn default_vision_num_attention_heads() -> usize {
    16
}
fn default_num_channels() -> usize {
    3
}
fn default_image_size() -> usize {
    896
}
fn default_patch_size() -> usize {
    14
}
fn default_mm_tokens_per_image() -> usize {
    256
}
fn default_boi_token_index() -> u32 {
    255_999
}
fn default_eoi_token_index() -> u32 {
    256_000
}
fn default_encoder_image_token_index() -> u32 {
    262_144
}
fn default_top_image_token_index() -> u32 {
    256_001
}
