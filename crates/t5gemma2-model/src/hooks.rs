use std::collections::BTreeMap;
use std::time::Instant;

use candle_core::{DType, Result, Tensor};
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OpKind {
    VisionPatchEmbed,
    VisionLayer,
    VisionPostNorm,
    MultiModalProjector,
    Embed,
    ImageScatter,
    MaskPrep,
    RopeSlice,
    PreAttnNorm,
    QkvProj,
    QkNorm,
    RopeApply,
    CrossKvProj,
    AttnCore,
    AttnProj,
    PostAttnNorm,
    PreMlpNorm,
    Mlp,
    MlpDownInput,
    PostMlpNorm,
    FinalNorm,
    LmHead,
}

impl OpKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::VisionPatchEmbed => "vision_patch_embed",
            Self::VisionLayer => "vision_layer",
            Self::VisionPostNorm => "vision_post_norm",
            Self::MultiModalProjector => "multi_modal_projector",
            Self::Embed => "embed",
            Self::ImageScatter => "image_scatter",
            Self::MaskPrep => "mask_prep",
            Self::RopeSlice => "rope_slice",
            Self::PreAttnNorm => "pre_attn_norm",
            Self::QkvProj => "qkv_proj",
            Self::QkNorm => "qk_norm",
            Self::RopeApply => "rope_apply",
            Self::CrossKvProj => "cross_kv_proj",
            Self::AttnCore => "attn_core",
            Self::AttnProj => "attn_proj",
            Self::PostAttnNorm => "post_attn_norm",
            Self::PreMlpNorm => "pre_mlp_norm",
            Self::Mlp => "mlp",
            Self::MlpDownInput => "mlp_down_input",
            Self::PostMlpNorm => "post_mlp_norm",
            Self::FinalNorm => "final_norm",
            Self::LmHead => "lm_head",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct OpEvent {
    pub pass: &'static str,
    pub layer_idx: Option<usize>,
    pub is_sliding: Option<bool>,
    pub op: OpKind,
    pub duration_us: u64,
    pub shape: Vec<usize>,
    pub dtype: &'static str,
}

pub fn dtype_name(dt: DType) -> &'static str {
    match dt {
        DType::U8 => "u8",
        DType::U32 => "u32",
        DType::I16 => "i16",
        DType::I32 => "i32",
        DType::I64 => "i64",
        DType::BF16 => "bf16",
        DType::F16 => "f16",
        DType::F32 => "f32",
        DType::F64 => "f64",
        _ => "other",
    }
}

/// Zero-cost profiling & parity tap interface (modeled on `spancall-model::ModelHook`).
pub trait ModelHook {
    fn is_enabled(&self) -> bool {
        true
    }

    fn sync_per_op(&self) -> bool {
        false
    }

    fn on_op(&mut self, _event: OpEvent) {}

    fn wants_tensor_tap(&self, _pass: &'static str, _layer_idx: Option<usize>, _op: OpKind) -> bool {
        false
    }

    fn on_tensor_tap(
        &mut self,
        _pass: &'static str,
        _layer_idx: Option<usize>,
        _op: OpKind,
        _tensor: &Tensor,
    ) {
    }
}

/// Zero-sized no-op hook: LLVM eliminates all hook branches in release builds.
#[derive(Default, Clone, Copy)]
pub struct NoopHook;

impl ModelHook for NoopHook {
    #[inline(always)]
    fn is_enabled(&self) -> bool {
        false
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct OpSummary {
    pub count: usize,
    pub total_us: u64,
}

/// Lightweight per-op wall-clock aggregator.
#[derive(Debug, Clone, Default)]
pub struct SummaryCollector {
    pub sync_per_op: bool,
    pub by_op: BTreeMap<String, OpSummary>,
}

impl SummaryCollector {
    pub fn new(sync_per_op: bool) -> Self {
        Self {
            sync_per_op,
            by_op: BTreeMap::new(),
        }
    }
}

impl ModelHook for SummaryCollector {
    fn sync_per_op(&self) -> bool {
        self.sync_per_op
    }

    fn on_op(&mut self, event: OpEvent) {
        let key = format!("{}.{}", event.pass, event.op.as_str());
        let entry = self.by_op.entry(key).or_default();
        entry.count += 1;
        entry.total_us += event.duration_us;
    }
}

pub trait PrimaryTensor {
    fn primary_tensor(&self) -> &Tensor;
}

impl PrimaryTensor for Tensor {
    #[inline(always)]
    fn primary_tensor(&self) -> &Tensor {
        self
    }
}

impl PrimaryTensor for (Tensor, Tensor) {
    #[inline(always)]
    fn primary_tensor(&self) -> &Tensor {
        &self.0
    }
}

impl PrimaryTensor for (Tensor, Tensor, Tensor) {
    #[inline(always)]
    fn primary_tensor(&self) -> &Tensor {
        &self.0
    }
}

#[inline(always)]
pub fn trace_tensor_op<H, T, F>(
    hook: &mut H,
    pass: &'static str,
    layer_idx: Option<usize>,
    is_sliding: Option<bool>,
    op: OpKind,
    f: F,
) -> Result<T>
where
    H: ModelHook,
    T: PrimaryTensor,
    F: FnOnce() -> Result<T>,
{
    if !hook.is_enabled() {
        return f();
    }
    let t0 = Instant::now();
    let out = f()?;
    let primary = out.primary_tensor();
    if hook.sync_per_op() {
        let _ = primary.device().synchronize();
    }
    let dur = t0.elapsed().as_micros() as u64;
    hook.on_op(OpEvent {
        pass,
        layer_idx,
        is_sliding,
        op,
        duration_us: dur,
        shape: primary.dims().to_vec(),
        dtype: dtype_name(primary.dtype()),
    });
    if hook.wants_tensor_tap(pass, layer_idx, op) {
        hook.on_tensor_tap(pass, layer_idx, op, primary);
    }
    Ok(out)
}
