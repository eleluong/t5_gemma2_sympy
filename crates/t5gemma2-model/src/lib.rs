pub mod calibrate;
pub mod config;
#[cfg(feature = "cuda")]
pub mod cuda_fused;
pub mod decoder;
pub mod encoder;
pub mod generate;
pub mod hooks;
pub mod kv_cache;
pub mod layers;
pub mod masks;
#[cfg(feature = "metal")]
pub mod metal_fused;
pub mod model;
pub mod quant;
pub mod vision;

pub use calibrate::{collect_calibration_scales, CalibrationCollector, CalibrationScales};
pub use config::{
    parse_compute_type, select_device, ComputeType, EosTokenId, LayerType, LoadOptions,
    SiglipVisionConfig, T5Gemma2Config, T5Gemma2EncoderConfig, T5Gemma2TextConfig,
};
pub use decoder::T5Gemma2Decoder;
pub use encoder::{T5Gemma2Encoder, T5Gemma2TextEncoder};
pub use generate::{
    generate, generate_batch, generate_batch_with_hook_and_stop, generate_with_hook_and_stop,
    sample_batch_on_device, sample_next_token, GenerationConfig, GenerationOutput,
};
pub use hooks::{ModelHook, NoopHook, OpEvent, OpKind, OpSummary, SummaryCollector};
pub use kv_cache::{EncoderDecoderCache, LayerKvCache};
pub use model::{gpu_allocated_bytes, T5Gemma2ForConditionalGeneration};
pub use quant::{CpuBf16Embedding, EmbeddingLayer, Int8Embedding, LinearLayer, QuantMode};
pub use vision::{SiglipVisionModel, T5Gemma2MultiModalProjector};
