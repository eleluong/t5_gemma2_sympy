//! Custom fused CUDA NVRTC kernels for T5Gemma 2 (`BF16`, `F16`, and `F32`).
//!
//! Uses headerless inline BF16/F16 conversions so NVRTC compilation succeeds in any CUDA
//! environment (including minimal containers and Colab) without needing `cuda_bf16.h`.
//!
//! Kernels implemented:
//! - `gemma_rmsnorm_{bf16,f16,f32}`: F32-accumulated Gemma `(1 + w)` RMSNorm.
//! - `post_rmsnorm_add_pre_rmsnorm_{bf16,f16,f32}`: Fuses `post_norm(branch)`,
//!   `new_res = residual + post_normed`, and `pre_norm(new_res)` in a single block pass.
//! - `geglu_tanh_{bf16,f16,f32}` & `swiglu_{bf16,f16,f32}`: 2D-grid gated FFN activations.
//! - `qkv_split_qknorm_rope_{bf16,f16,f32}`: Fused QKV split + Gemma QK-RMSNorm + NeoX RoPE.
//!
//! Kill switch: set `T5GEMMA2_DISABLE_CUDA_FUSED=1` to disable all custom CUDA fused kernels.

use std::sync::OnceLock;

use candle_core::cuda_backend::cudarc::driver::{
    CudaSlice, CudaView, DeviceRepr, LaunchConfig, PushKernelArg,
};
use candle_core::cuda_backend::cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use candle_core::cuda_backend::{CudaDevice, CudaStorage, CudaStorageSlice};
use candle_core::op::BackpropOp;
use candle_core::{DType, Result, Shape, Storage, Tensor};
use half::{bf16, f16};

const MODULE_NAME: &str = "t5gemma2_cuda_fused";

const CUDA_FUSED_SRC: &str = r#"
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;

__device__ __forceinline__ float load_f32(const float* p, uint32_t i) { return p[i]; }
__device__ __forceinline__ void store_f32(float* p, uint32_t i, float v) { p[i] = v; }

__device__ __forceinline__ float load_bf16(const uint16_t* p, uint32_t i) {
    return __uint_as_float(((uint32_t)p[i]) << 16);
}
__device__ __forceinline__ void store_bf16(uint16_t* p, uint32_t i, float v) {
    uint32_t u = __float_as_uint(v);
    uint32_t lsb = (u >> 16) & 1u;
    p[i] = (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

__device__ __forceinline__ float load_f16(const uint16_t* p, uint32_t i) {
    float out;
    uint16_t bits = p[i];
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(bits));
    return out;
}
__device__ __forceinline__ void store_f16(uint16_t* p, uint32_t i, float v) {
    uint16_t bits;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(v));
    p[i] = bits;
}

__device__ __forceinline__ float warp_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_sum(float val, float* shared) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    val = warp_sum(val);
    if (lane == 0) shared[wid] = val;
    __syncthreads();
    int num_warps = (blockDim.x + 31) >> 5;
    val = (threadIdx.x < num_warps) ? shared[threadIdx.x] : 0.0f;
    if (wid == 0) val = warp_sum(val);
    if (threadIdx.x == 0) shared[0] = val;
    __syncthreads();
    return shared[0];
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
    float x3 = x * x * x;
    float inner = 0.7978845608028654f * (x + 0.044715f * x3);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

#define DEFINE_KERNELS(SUFFIX, T, LOAD, STORE) \
extern "C" __global__ void gemma_rmsnorm_##SUFFIX( \
    const T* __restrict__ x, \
    const T* __restrict__ w, \
    T* __restrict__ out, \
    uint32_t d, \
    float eps \
) { \
    __shared__ float shared[32]; \
    uint32_t row = blockIdx.x; \
    uint32_t base = row * d; \
    float sum_sq = 0.0f; \
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) { \
        float v = LOAD(x, base + i); \
        sum_sq += v * v; \
    } \
    float total = block_sum(sum_sq, shared); \
    float inv_rms = rsqrtf(total / (float)d + eps); \
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) { \
        float v = LOAD(x, base + i) * inv_rms * (1.0f + LOAD(w, i)); \
        STORE(out, base + i, v); \
    } \
} \
\
extern "C" __global__ void post_rmsnorm_add_pre_rmsnorm_##SUFFIX( \
    const T* __restrict__ res, \
    const T* __restrict__ branch, \
    const T* __restrict__ w_post, \
    const T* __restrict__ w_pre, \
    T* __restrict__ new_res_out, \
    T* __restrict__ normed_out, \
    uint32_t d, \
    float eps \
) { \
    __shared__ float shared[32]; \
    uint32_t row = blockIdx.x; \
    uint32_t base = row * d; \
    float sum_b = 0.0f; \
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) { \
        float b = LOAD(branch, base + i); \
        sum_b += b * b; \
    } \
    float total_b = block_sum(sum_b, shared); \
    float inv_rms_post = rsqrtf(total_b / (float)d + eps); \
    float sum_r = 0.0f; \
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) { \
        float b_norm = LOAD(branch, base + i) * inv_rms_post * (1.0f + LOAD(w_post, i)); \
        float nr = LOAD(res, base + i) + b_norm; \
        STORE(new_res_out, base + i, nr); \
        float nr_q = LOAD(new_res_out, base + i); \
        sum_r += nr_q * nr_q; \
    } \
    float total_r = block_sum(sum_r, shared); \
    float inv_rms_pre = rsqrtf(total_r / (float)d + eps); \
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) { \
        float nr = LOAD(new_res_out, base + i); \
        STORE(normed_out, base + i, nr * inv_rms_pre * (1.0f + LOAD(w_pre, i))); \
    } \
} \
\
extern "C" __global__ void geglu_tanh_##SUFFIX( \
    const T* __restrict__ gate_up, \
    T* __restrict__ out, \
    uint32_t inter \
) { \
    uint32_t col = blockIdx.y * blockDim.x + threadIdx.x; \
    if (col >= inter) return; \
    size_t row = (size_t)blockIdx.x; \
    size_t in_base = row * (size_t)(2u * inter); \
    float g = LOAD(gate_up, in_base + col); \
    float u = LOAD(gate_up, in_base + inter + col); \
    STORE(out, row * (size_t)inter + col, gelu_tanh_f32(g) * u); \
} \
\
extern "C" __global__ void swiglu_##SUFFIX( \
    const T* __restrict__ gate_up, \
    T* __restrict__ out, \
    uint32_t inter \
) { \
    uint32_t col = blockIdx.y * blockDim.x + threadIdx.x; \
    if (col >= inter) return; \
    size_t row = (size_t)blockIdx.x; \
    size_t in_base = row * (size_t)(2u * inter); \
    float g = LOAD(gate_up, in_base + col); \
    float u = LOAD(gate_up, in_base + inter + col); \
    STORE(out, row * (size_t)inter + col, silu_f32(g) * u); \
} \
\
extern "C" __global__ void qkv_split_qknorm_rope_##SUFFIX( \
    const T* __restrict__ qkv, \
    const T* __restrict__ q_norm_w, \
    const T* __restrict__ k_norm_w, \
    const float* __restrict__ cos_tbl, \
    const float* __restrict__ sin_tbl, \
    T* __restrict__ q_out, \
    T* __restrict__ k_out, \
    T* __restrict__ v_out, \
    uint32_t b, \
    uint32_t l, \
    uint32_t hq, \
    uint32_t hkv, \
    uint32_t head_dim, \
    uint32_t cos_has_batch, \
    float eps \
) { \
    uint32_t head_global = blockIdx.x; \
    uint32_t seq_idx = blockIdx.y; \
    uint32_t batch_idx = blockIdx.z; \
    uint32_t total_heads = hq + 2u * hkv; \
    uint32_t half_d = head_dim >> 1; \
    uint32_t src_base = ((batch_idx * l + seq_idx) * total_heads + head_global) * head_dim; \
    if (head_global >= hq + hkv) { \
        uint32_t h = head_global - hq - hkv; \
        uint32_t dst_base = ((batch_idx * hkv + h) * l + seq_idx) * head_dim; \
        for (uint32_t i = threadIdx.x; i < half_d; i += blockDim.x) { \
            v_out[dst_base + i] = qkv[src_base + i]; \
            v_out[dst_base + i + half_d] = qkv[src_base + i + half_d]; \
        } \
        return; \
    } \
    __shared__ float shared[32]; \
    bool is_q = head_global < hq; \
    const T* w = is_q ? q_norm_w : k_norm_w; \
    T* dst = is_q ? q_out : k_out; \
    uint32_t h = is_q ? head_global : (head_global - hq); \
    uint32_t num_h = is_q ? hq : hkv; \
    uint32_t dst_base = ((batch_idx * num_h + h) * l + seq_idx) * head_dim; \
    uint32_t cs_base = (cos_has_batch != 0u ? (batch_idx * l + seq_idx) : seq_idx) * half_d; \
    float sum_sq = 0.0f; \
    for (uint32_t i = threadIdx.x; i < half_d; i += blockDim.x) { \
        float x0 = LOAD(qkv, src_base + i); \
        float x1 = LOAD(qkv, src_base + i + half_d); \
        sum_sq += x0 * x0 + x1 * x1; \
    } \
    float total = block_sum(sum_sq, shared); \
    float inv_rms = rsqrtf(total / (float)head_dim + eps); \
    for (uint32_t i = threadIdx.x; i < half_d; i += blockDim.x) { \
        float n0 = LOAD(qkv, src_base + i) * inv_rms * (1.0f + LOAD(w, i)); \
        float n1 = LOAD(qkv, src_base + i + half_d) * inv_rms * (1.0f + LOAD(w, i + half_d)); \
        float c = cos_tbl[cs_base + i]; \
        float s = sin_tbl[cs_base + i]; \
        STORE(dst, dst_base + i, n0 * c - n1 * s); \
        STORE(dst, dst_base + i + half_d, n1 * c + n0 * s); \
    } \
} \
\
extern "C" __global__ void qkv_split_qknorm_rope_kv_write_##SUFFIX( \
    const T* __restrict__ qkv, \
    const T* __restrict__ q_norm_w, \
    const T* __restrict__ k_norm_w, \
    const float* __restrict__ cos_tbl, \
    const float* __restrict__ sin_tbl, \
    T* __restrict__ q_out, \
    T* __restrict__ k_buf, \
    T* __restrict__ v_buf, \
    uint32_t b, \
    uint32_t l, \
    uint32_t hq, \
    uint32_t hkv, \
    uint32_t head_dim, \
    uint32_t cos_has_batch, \
    uint32_t kv_cap, \
    uint32_t kv_write_off, \
    float eps \
) { \
    uint32_t head_global = blockIdx.x; \
    uint32_t seq_idx = blockIdx.y; \
    uint32_t batch_idx = blockIdx.z; \
    uint32_t total_heads = hq + 2u * hkv; \
    uint32_t half_d = head_dim >> 1; \
    uint32_t src_base = ((batch_idx * l + seq_idx) * total_heads + head_global) * head_dim; \
    if (head_global >= hq + hkv) { \
        uint32_t h = head_global - hq - hkv; \
        uint32_t dst_base = ((batch_idx * hkv + h) * kv_cap + (kv_write_off + seq_idx)) * head_dim; \
        for (uint32_t i = threadIdx.x; i < half_d; i += blockDim.x) { \
            v_buf[dst_base + i] = qkv[src_base + i]; \
            v_buf[dst_base + i + half_d] = qkv[src_base + i + half_d]; \
        } \
        return; \
    } \
    __shared__ float shared[32]; \
    bool is_q = head_global < hq; \
    const T* w = is_q ? q_norm_w : k_norm_w; \
    T* dst = is_q ? q_out : k_buf; \
    uint32_t dst_base = is_q \
        ? (((batch_idx * hq + head_global) * l + seq_idx) * head_dim) \
        : (((batch_idx * hkv + (head_global - hq)) * kv_cap + (kv_write_off + seq_idx)) * head_dim); \
    uint32_t cs_base = (cos_has_batch != 0u ? (batch_idx * l + seq_idx) : seq_idx) * half_d; \
    float sum_sq = 0.0f; \
    for (uint32_t i = threadIdx.x; i < half_d; i += blockDim.x) { \
        float x0 = LOAD(qkv, src_base + i); \
        float x1 = LOAD(qkv, src_base + i + half_d); \
        sum_sq += x0 * x0 + x1 * x1; \
    } \
    float total = block_sum(sum_sq, shared); \
    float inv_rms = rsqrtf(total / (float)head_dim + eps); \
    for (uint32_t i = threadIdx.x; i < half_d; i += blockDim.x) { \
        float n0 = LOAD(qkv, src_base + i) * inv_rms * (1.0f + LOAD(w, i)); \
        float n1 = LOAD(qkv, src_base + i + half_d) * inv_rms * (1.0f + LOAD(w, i + half_d)); \
        float c = cos_tbl[cs_base + i]; \
        float s = sin_tbl[cs_base + i]; \
        STORE(dst, dst_base + i, n0 * c - n1 * s); \
        STORE(dst, dst_base + i + half_d, n1 * c + n0 * s); \
    } \
}

DEFINE_KERNELS(f32, float, load_f32, store_f32)
DEFINE_KERNELS(bf16, uint16_t, load_bf16, store_bf16)
DEFINE_KERNELS(f16, uint16_t, load_f16, store_f16)
"#;

/// Returns `true` unless `T5GEMMA2_DISABLE_CUDA_FUSED=1` (or `true`) is set in the environment.
pub fn cuda_fused_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("T5GEMMA2_DISABLE_CUDA_FUSED")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("1" | "true" | "TRUE" | "yes" | "YES")
        )
    })
}

fn compiled_ptx() -> Result<&'static str> {
    static PTX: OnceLock<std::result::Result<String, String>> = OnceLock::new();
    let res = PTX.get_or_init(|| {
        let opts = CompileOptions {
            use_fast_math: Some(true),
            ..Default::default()
        };
        compile_ptx_with_opts(CUDA_FUSED_SRC, opts)
            .map(|p| p.to_src())
            .map_err(|e| format!("NVRTC compile failed: {e}"))
    });
    match res {
        Ok(s) => Ok(s.as_str()),
        Err(e) => candle_core::bail!("{e}"),
    }
}

fn dtype_suffix(dtype: DType) -> Option<&'static str> {
    match dtype {
        DType::BF16 => Some("bf16"),
        DType::F16 => Some("f16"),
        DType::F32 => Some("f32"),
        _ => None,
    }
}

fn choose_block_dim(work: usize) -> u32 {
    let clamped = work.clamp(32, 256);
    (((clamped + 31) / 32) * 32) as u32
}

fn wrap_cuda_slice<T: DeviceRepr>(
    dev: &CudaDevice,
    slice: CudaSlice<T>,
    to_enum: fn(CudaSlice<T>) -> CudaStorageSlice,
    shape: Shape,
) -> Tensor {
    let storage = CudaStorage {
        slice: to_enum(slice),
        device: dev.clone(),
    };
    Tensor::from_storage(Storage::Cuda(storage), shape, BackpropOp::none(), false)
}

fn slice_view<'a, T>(slice: &'a CudaSlice<T>, offset: usize) -> CudaView<'a, T> {
    slice.slice(offset..)
}

macro_rules! launch_rmsnorm_typed {
    ($dev:expr, $func:expr, $cfg:expr, $xs_s:expr, $xs_off:expr, $w_s:expr, $w_off:expr, $elem_count:expr, $d:expr, $eps:expr, $ty:ty, $variant:path, $shape:expr) => {{
        let xs_v = slice_view($xs_s, $xs_off);
        let w_v = slice_view($w_s, $w_off);
        let out: CudaSlice<$ty> = unsafe { $dev.alloc($elem_count) }
            .map_err(|e| candle_core::Error::Msg(format!("cuda alloc: {e}")))?;
        let d_u32 = $d as u32;
        let eps_f32 = $eps as f32;
        let mut builder = $func.builder();
        builder.arg(&xs_v);
        builder.arg(&w_v);
        builder.arg(&out);
        builder.arg(&d_u32);
        builder.arg(&eps_f32);
        unsafe { builder.launch($cfg) }
            .map_err(|e| candle_core::Error::Msg(format!("cuda launch: {e}")))?;
        Ok(wrap_cuda_slice($dev, out, $variant, $shape))
    }};
}

pub fn fused_gemma_rmsnorm(xs: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let dtype = xs.dtype();
    let suffix = dtype_suffix(dtype)
        .ok_or_else(|| candle_core::Error::Msg(format!("unsupported CUDA fused dtype {dtype:?}")))?;
    let xs = xs.contiguous()?;
    let weight = if weight.dtype() != dtype {
        weight.to_dtype(dtype)?.contiguous()?
    } else {
        weight.contiguous()?
    };

    let dims = xs.dims();
    let d = *dims
        .last()
        .ok_or_else(|| candle_core::Error::Msg("rmsnorm expects rank >= 1".into()))?;
    let elem_count = xs.elem_count();
    let num_rows = elem_count / d.max(1);

    let (xs_s, xs_l) = xs.storage_and_layout();
    let (w_s, w_l) = weight.storage_and_layout();
    let (xs_c, w_c) = match (&*xs_s, &*w_s) {
        (Storage::Cuda(a), Storage::Cuda(b)) => (a, b),
        _ => candle_core::bail!("fused_gemma_rmsnorm requires CUDA tensors"),
    };

    let dev = &xs_c.device;
    let ptx = compiled_ptx()?;
    let func = dev.get_or_load_custom_func(&format!("gemma_rmsnorm_{suffix}"), MODULE_NAME, ptx)?;
    let cfg = LaunchConfig {
        grid_dim: (num_rows as u32, 1, 1),
        block_dim: (choose_block_dim(d), 1, 1),
        shared_mem_bytes: 0,
    };
    let shape = Shape::from_dims(dims);

    match (&xs_c.slice, &w_c.slice) {
        (CudaStorageSlice::BF16(a), CudaStorageSlice::BF16(b)) => launch_rmsnorm_typed!(
            dev, func, cfg, a, xs_l.start_offset(), b, w_l.start_offset(),
            elem_count, d, eps, bf16, CudaStorageSlice::BF16, shape
        ),
        (CudaStorageSlice::F16(a), CudaStorageSlice::F16(b)) => launch_rmsnorm_typed!(
            dev, func, cfg, a, xs_l.start_offset(), b, w_l.start_offset(),
            elem_count, d, eps, f16, CudaStorageSlice::F16, shape
        ),
        (CudaStorageSlice::F32(a), CudaStorageSlice::F32(b)) => launch_rmsnorm_typed!(
            dev, func, cfg, a, xs_l.start_offset(), b, w_l.start_offset(),
            elem_count, d, eps, f32, CudaStorageSlice::F32, shape
        ),
        _ => candle_core::bail!("mismatched CUDA storage dtypes in fused_gemma_rmsnorm"),
    }
}

macro_rules! launch_post_add_pre_typed {
    ($dev:expr, $func:expr, $cfg:expr, $res_s:expr, $res_off:expr, $br_s:expr, $br_off:expr, $wp_s:expr, $wp_off:expr, $wn_s:expr, $wn_off:expr, $elem_count:expr, $d:expr, $eps:expr, $ty:ty, $variant:path, $shape:expr) => {{
        let res_v = slice_view($res_s, $res_off);
        let br_v = slice_view($br_s, $br_off);
        let wp_v = slice_view($wp_s, $wp_off);
        let wn_v = slice_view($wn_s, $wn_off);
        let new_res: CudaSlice<$ty> = unsafe { $dev.alloc($elem_count) }
            .map_err(|e| candle_core::Error::Msg(format!("cuda alloc: {e}")))?;
        let normed: CudaSlice<$ty> = unsafe { $dev.alloc($elem_count) }
            .map_err(|e| candle_core::Error::Msg(format!("cuda alloc: {e}")))?;
        let d_u32 = $d as u32;
        let eps_f32 = $eps as f32;
        let mut builder = $func.builder();
        builder.arg(&res_v);
        builder.arg(&br_v);
        builder.arg(&wp_v);
        builder.arg(&wn_v);
        builder.arg(&new_res);
        builder.arg(&normed);
        builder.arg(&d_u32);
        builder.arg(&eps_f32);
        unsafe { builder.launch($cfg) }
            .map_err(|e| candle_core::Error::Msg(format!("cuda launch: {e}")))?;
        Ok((
            wrap_cuda_slice($dev, new_res, $variant, $shape.clone()),
            wrap_cuda_slice($dev, normed, $variant, $shape),
        ))
    }};
}

pub fn fused_post_rmsnorm_add_pre_rmsnorm(
    residual: &Tensor,
    branch: &Tensor,
    w_post: &Tensor,
    w_pre: &Tensor,
    eps: f64,
) -> Result<(Tensor, Tensor)> {
    let dtype = residual.dtype();
    let suffix = dtype_suffix(dtype)
        .ok_or_else(|| candle_core::Error::Msg(format!("unsupported CUDA fused dtype {dtype:?}")))?;
    let residual = residual.contiguous()?;
    let branch = if branch.dtype() != dtype {
        branch.to_dtype(dtype)?.contiguous()?
    } else {
        branch.contiguous()?
    };
    let w_post = if w_post.dtype() != dtype {
        w_post.to_dtype(dtype)?.contiguous()?
    } else {
        w_post.contiguous()?
    };
    let w_pre = if w_pre.dtype() != dtype {
        w_pre.to_dtype(dtype)?.contiguous()?
    } else {
        w_pre.contiguous()?
    };

    let dims = residual.dims();
    let d = *dims
        .last()
        .ok_or_else(|| candle_core::Error::Msg("fused_post_rmsnorm_add_pre_rmsnorm expects rank >= 1".into()))?;
    let elem_count = residual.elem_count();
    let num_rows = elem_count / d.max(1);

    let (res_s, res_l) = residual.storage_and_layout();
    let (br_s, br_l) = branch.storage_and_layout();
    let (wp_s, wp_l) = w_post.storage_and_layout();
    let (wn_s, wn_l) = w_pre.storage_and_layout();
    let (res_c, br_c, wp_c, wn_c) = match (&*res_s, &*br_s, &*wp_s, &*wn_s) {
        (Storage::Cuda(a), Storage::Cuda(b), Storage::Cuda(c), Storage::Cuda(d)) => (a, b, c, d),
        _ => candle_core::bail!("fused_post_rmsnorm_add_pre_rmsnorm requires CUDA tensors"),
    };

    let dev = &res_c.device;
    let ptx = compiled_ptx()?;
    let func = dev.get_or_load_custom_func(
        &format!("post_rmsnorm_add_pre_rmsnorm_{suffix}"),
        MODULE_NAME,
        ptx,
    )?;
    let cfg = LaunchConfig {
        grid_dim: (num_rows as u32, 1, 1),
        block_dim: (choose_block_dim(d), 1, 1),
        shared_mem_bytes: 0,
    };
    let shape = Shape::from_dims(dims);

    match (&res_c.slice, &br_c.slice, &wp_c.slice, &wn_c.slice) {
        (
            CudaStorageSlice::BF16(a),
            CudaStorageSlice::BF16(b),
            CudaStorageSlice::BF16(c),
            CudaStorageSlice::BF16(e),
        ) => launch_post_add_pre_typed!(
            dev, func, cfg, a, res_l.start_offset(), b, br_l.start_offset(),
            c, wp_l.start_offset(), e, wn_l.start_offset(),
            elem_count, d, eps, bf16, CudaStorageSlice::BF16, shape
        ),
        (
            CudaStorageSlice::F16(a),
            CudaStorageSlice::F16(b),
            CudaStorageSlice::F16(c),
            CudaStorageSlice::F16(e),
        ) => launch_post_add_pre_typed!(
            dev, func, cfg, a, res_l.start_offset(), b, br_l.start_offset(),
            c, wp_l.start_offset(), e, wn_l.start_offset(),
            elem_count, d, eps, f16, CudaStorageSlice::F16, shape
        ),
        (
            CudaStorageSlice::F32(a),
            CudaStorageSlice::F32(b),
            CudaStorageSlice::F32(c),
            CudaStorageSlice::F32(e),
        ) => launch_post_add_pre_typed!(
            dev, func, cfg, a, res_l.start_offset(), b, br_l.start_offset(),
            c, wp_l.start_offset(), e, wn_l.start_offset(),
            elem_count, d, eps, f32, CudaStorageSlice::F32, shape
        ),
        _ => candle_core::bail!("mismatched CUDA storage dtypes in fused_post_rmsnorm_add_pre_rmsnorm"),
    }
}

macro_rules! launch_gated_typed {
    ($dev:expr, $func:expr, $cfg:expr, $gu_s:expr, $gu_off:expr, $out_elems:expr, $inter:expr, $ty:ty, $variant:path, $shape:expr) => {{
        let gu_v = slice_view($gu_s, $gu_off);
        let out: CudaSlice<$ty> = unsafe { $dev.alloc($out_elems) }
            .map_err(|e| candle_core::Error::Msg(format!("cuda alloc: {e}")))?;
        let inter_u32 = $inter as u32;
        let mut builder = $func.builder();
        builder.arg(&gu_v);
        builder.arg(&out);
        builder.arg(&inter_u32);
        unsafe { builder.launch($cfg) }
            .map_err(|e| candle_core::Error::Msg(format!("cuda launch: {e}")))?;
        Ok(wrap_cuda_slice($dev, out, $variant, $shape))
    }};
}

fn fused_gated_act(gate_up: &Tensor, base_name: &str) -> Result<Tensor> {
    let dtype = gate_up.dtype();
    let suffix = dtype_suffix(dtype)
        .ok_or_else(|| candle_core::Error::Msg(format!("unsupported CUDA fused dtype {dtype:?}")))?;
    let gate_up = gate_up.contiguous()?;
    let dims = gate_up.dims();
    let last = *dims
        .last()
        .ok_or_else(|| candle_core::Error::Msg("gated act expects rank >= 1".into()))?;
    if last % 2 != 0 {
        candle_core::bail!("gated act expects even last dim, got {last}");
    }
    let inter = last / 2;
    let num_rows = gate_up.elem_count() / last;
    let out_elems = num_rows * inter;

    let mut out_dims = dims.to_vec();
    *out_dims.last_mut().unwrap() = inter;
    let shape = Shape::from_dims(&out_dims);

    let (gu_s, gu_l) = gate_up.storage_and_layout();
    let gu_c = match &*gu_s {
        Storage::Cuda(c) => c,
        _ => candle_core::bail!("fused_gated_act requires a CUDA tensor"),
    };

    let dev = &gu_c.device;
    let ptx = compiled_ptx()?;
    let func = dev.get_or_load_custom_func(&format!("{base_name}_{suffix}"), MODULE_NAME, ptx)?;
    let block_x = 256u32.min((inter as u32).max(32));
    let grid_y = ((inter as u32) + block_x - 1) / block_x;
    let cfg = LaunchConfig {
        // Put num_rows on gridDim.x (limit 2^31-1) instead of gridDim.y (limit 65,535)
        // so large batches (e.g. bs=128/256 x L=512 -> 65,536..131,072 rows) never hit CUDA_ERROR_INVALID_VALUE.
        grid_dim: (num_rows as u32, grid_y, 1),
        block_dim: (block_x, 1, 1),
        shared_mem_bytes: 0,
    };

    match &gu_c.slice {
        CudaStorageSlice::BF16(a) => launch_gated_typed!(
            dev, func, cfg, a, gu_l.start_offset(), out_elems, inter, bf16, CudaStorageSlice::BF16, shape
        ),
        CudaStorageSlice::F16(a) => launch_gated_typed!(
            dev, func, cfg, a, gu_l.start_offset(), out_elems, inter, f16, CudaStorageSlice::F16, shape
        ),
        CudaStorageSlice::F32(a) => launch_gated_typed!(
            dev, func, cfg, a, gu_l.start_offset(), out_elems, inter, f32, CudaStorageSlice::F32, shape
        ),
        _ => candle_core::bail!("unsupported CUDA dtype in fused_gated_act"),
    }
}

pub fn fused_geglu_tanh(gate_up: &Tensor) -> Result<Tensor> {
    fused_gated_act(gate_up, "geglu_tanh")
}

pub fn fused_swiglu(gate_up: &Tensor) -> Result<Tensor> {
    fused_gated_act(gate_up, "swiglu")
}

macro_rules! launch_qkv_rope_typed {
    ($dev:expr, $func:expr, $cfg:expr, $qkv_s:expr, $qkv_off:expr, $qw_s:expr, $qw_off:expr, $kw_s:expr, $kw_off:expr, $cos_v:expr, $sin_v:expr, $b:expr, $l:expr, $hq:expr, $hkv:expr, $hd:expr, $cos_has_batch:expr, $eps:expr, $ty:ty, $variant:path) => {{
        let qkv_v = slice_view($qkv_s, $qkv_off);
        let qw_v = slice_view($qw_s, $qw_off);
        let kw_v = slice_view($kw_s, $kw_off);
        let q_elems = $b * $hq * $l * $hd;
        let kv_elems = $b * $hkv * $l * $hd;
        let q_out: CudaSlice<$ty> = unsafe { $dev.alloc(q_elems) }
            .map_err(|e| candle_core::Error::Msg(format!("cuda alloc: {e}")))?;
        let k_out: CudaSlice<$ty> = unsafe { $dev.alloc(kv_elems) }
            .map_err(|e| candle_core::Error::Msg(format!("cuda alloc: {e}")))?;
        let v_out: CudaSlice<$ty> = unsafe { $dev.alloc(kv_elems) }
            .map_err(|e| candle_core::Error::Msg(format!("cuda alloc: {e}")))?;
        let b_u32 = $b as u32;
        let l_u32 = $l as u32;
        let hq_u32 = $hq as u32;
        let hkv_u32 = $hkv as u32;
        let hd_u32 = $hd as u32;
        let chb_u32 = $cos_has_batch;
        let eps_f32 = $eps as f32;
        let mut builder = $func.builder();
        builder.arg(&qkv_v);
        builder.arg(&qw_v);
        builder.arg(&kw_v);
        builder.arg(&$cos_v);
        builder.arg(&$sin_v);
        builder.arg(&q_out);
        builder.arg(&k_out);
        builder.arg(&v_out);
        builder.arg(&b_u32);
        builder.arg(&l_u32);
        builder.arg(&hq_u32);
        builder.arg(&hkv_u32);
        builder.arg(&hd_u32);
        builder.arg(&chb_u32);
        builder.arg(&eps_f32);
        unsafe { builder.launch($cfg) }
            .map_err(|e| candle_core::Error::Msg(format!("cuda launch: {e}")))?;
        Ok((
            wrap_cuda_slice($dev, q_out, $variant, Shape::from_dims(&[$b, $hq, $l, $hd])),
            wrap_cuda_slice($dev, k_out, $variant, Shape::from_dims(&[$b, $hkv, $l, $hd])),
            wrap_cuda_slice($dev, v_out, $variant, Shape::from_dims(&[$b, $hkv, $l, $hd])),
        ))
    }};
}

#[allow(clippy::too_many_arguments)]
pub fn fused_qkv_split_qknorm_rope(
    qkv: &Tensor,
    q_norm_w: &Tensor,
    k_norm_w: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    eps: f64,
) -> Result<(Tensor, Tensor, Tensor)> {
    let dtype = qkv.dtype();
    let suffix = dtype_suffix(dtype)
        .ok_or_else(|| candle_core::Error::Msg(format!("unsupported CUDA fused dtype {dtype:?}")))?;
    let (b, l, total_dim) = qkv.dims3()?;
    let expected_dim = (num_heads + 2 * num_kv_heads) * head_dim;
    if total_dim != expected_dim {
        candle_core::bail!("qkv last dim {total_dim} != expected {expected_dim}");
    }
    if head_dim % 2 != 0 {
        candle_core::bail!("head_dim must be even for RoPE, got {head_dim}");
    }

    let qkv = qkv.contiguous()?;
    let q_norm_w = if q_norm_w.dtype() != dtype {
        q_norm_w.to_dtype(dtype)?.contiguous()?
    } else {
        q_norm_w.contiguous()?
    };
    let k_norm_w = if k_norm_w.dtype() != dtype {
        k_norm_w.to_dtype(dtype)?.contiguous()?
    } else {
        k_norm_w.contiguous()?
    };
    let cos = if cos.dtype() != DType::F32 {
        cos.to_dtype(DType::F32)?.contiguous()?
    } else {
        cos.contiguous()?
    };
    let sin = if sin.dtype() != DType::F32 {
        sin.to_dtype(DType::F32)?.contiguous()?
    } else {
        sin.contiguous()?
    };
    let cos_has_batch = if cos.rank() == 3 { 1u32 } else { 0u32 };

    let (qkv_s, qkv_l) = qkv.storage_and_layout();
    let (qw_s, qw_l) = q_norm_w.storage_and_layout();
    let (kw_s, kw_l) = k_norm_w.storage_and_layout();
    let (cos_s, cos_l) = cos.storage_and_layout();
    let (sin_s, sin_l) = sin.storage_and_layout();
    let (qkv_c, qw_c, kw_c, cos_c, sin_c) = match (&*qkv_s, &*qw_s, &*kw_s, &*cos_s, &*sin_s) {
        (
            Storage::Cuda(a),
            Storage::Cuda(b),
            Storage::Cuda(c),
            Storage::Cuda(d),
            Storage::Cuda(e),
        ) => (a, b, c, d, e),
        _ => candle_core::bail!("fused_qkv_split_qknorm_rope requires CUDA tensors"),
    };

    let (cos_slice, sin_slice) = match (&cos_c.slice, &sin_c.slice) {
        (CudaStorageSlice::F32(c), CudaStorageSlice::F32(s)) => {
            (slice_view(c, cos_l.start_offset()), slice_view(s, sin_l.start_offset()))
        }
        _ => candle_core::bail!("cos/sin must be F32 CUDA tensors"),
    };

    let dev = &qkv_c.device;
    let ptx = compiled_ptx()?;
    let func = dev.get_or_load_custom_func(
        &format!("qkv_split_qknorm_rope_{suffix}"),
        MODULE_NAME,
        ptx,
    )?;
    let cfg = LaunchConfig {
        grid_dim: ((num_heads + 2 * num_kv_heads) as u32, l as u32, b as u32),
        block_dim: (choose_block_dim(head_dim / 2), 1, 1),
        shared_mem_bytes: 0,
    };

    match (&qkv_c.slice, &qw_c.slice, &kw_c.slice) {
        (CudaStorageSlice::BF16(a), CudaStorageSlice::BF16(b_w), CudaStorageSlice::BF16(c_w)) => {
            launch_qkv_rope_typed!(
                dev, func, cfg, a, qkv_l.start_offset(), b_w, qw_l.start_offset(),
                c_w, kw_l.start_offset(), cos_slice, sin_slice,
                b, l, num_heads, num_kv_heads, head_dim, cos_has_batch, eps,
                bf16, CudaStorageSlice::BF16
            )
        }
        (CudaStorageSlice::F16(a), CudaStorageSlice::F16(b_w), CudaStorageSlice::F16(c_w)) => {
            launch_qkv_rope_typed!(
                dev, func, cfg, a, qkv_l.start_offset(), b_w, qw_l.start_offset(),
                c_w, kw_l.start_offset(), cos_slice, sin_slice,
                b, l, num_heads, num_kv_heads, head_dim, cos_has_batch, eps,
                f16, CudaStorageSlice::F16
            )
        }
        (CudaStorageSlice::F32(a), CudaStorageSlice::F32(b_w), CudaStorageSlice::F32(c_w)) => {
            launch_qkv_rope_typed!(
                dev, func, cfg, a, qkv_l.start_offset(), b_w, qw_l.start_offset(),
                c_w, kw_l.start_offset(), cos_slice, sin_slice,
                b, l, num_heads, num_kv_heads, head_dim, cos_has_batch, eps,
                f32, CudaStorageSlice::F32
            )
        }
        _ => candle_core::bail!("mismatched CUDA storage dtypes in fused_qkv_split_qknorm_rope"),
    }
}

macro_rules! launch_qkv_rope_kv_typed {
    ($dev:expr, $func:expr, $cfg:expr, $qkv_s:expr, $qkv_off:expr, $qw_s:expr, $qw_off:expr, $kw_s:expr, $kw_off:expr, $cos_v:expr, $sin_v:expr, $kb_s:expr, $kb_off:expr, $vb_s:expr, $vb_off:expr, $b:expr, $l:expr, $hq:expr, $hkv:expr, $hd:expr, $cos_has_batch:expr, $kv_cap:expr, $kv_write_off:expr, $eps:expr, $ty:ty, $variant:path) => {{
        let qkv_v = slice_view($qkv_s, $qkv_off);
        let qw_v = slice_view($qw_s, $qw_off);
        let kw_v = slice_view($kw_s, $kw_off);
        let kb_v = slice_view($kb_s, $kb_off);
        let vb_v = slice_view($vb_s, $vb_off);
        let q_elems = $b * $hq * $l * $hd;
        let q_out: CudaSlice<$ty> = unsafe { $dev.alloc(q_elems) }
            .map_err(|e| candle_core::Error::Msg(format!("cuda alloc: {e}")))?;
        let b_u32 = $b as u32;
        let l_u32 = $l as u32;
        let hq_u32 = $hq as u32;
        let hkv_u32 = $hkv as u32;
        let hd_u32 = $hd as u32;
        let chb_u32 = $cos_has_batch;
        let cap_u32 = $kv_cap as u32;
        let woff_u32 = $kv_write_off as u32;
        let eps_f32 = $eps as f32;
        let mut builder = $func.builder();
        builder.arg(&qkv_v);
        builder.arg(&qw_v);
        builder.arg(&kw_v);
        builder.arg(&$cos_v);
        builder.arg(&$sin_v);
        builder.arg(&q_out);
        builder.arg(&kb_v);
        builder.arg(&vb_v);
        builder.arg(&b_u32);
        builder.arg(&l_u32);
        builder.arg(&hq_u32);
        builder.arg(&hkv_u32);
        builder.arg(&hd_u32);
        builder.arg(&chb_u32);
        builder.arg(&cap_u32);
        builder.arg(&woff_u32);
        builder.arg(&eps_f32);
        unsafe { builder.launch($cfg) }
            .map_err(|e| candle_core::Error::Msg(format!("cuda launch: {e}")))?;
        Ok(wrap_cuda_slice(
            $dev,
            q_out,
            $variant,
            Shape::from_dims(&[$b, $hq, $l, $hd]),
        ))
    }};
}

#[allow(clippy::too_many_arguments)]
pub fn fused_qkv_split_qknorm_rope_into_kv(
    qkv: &Tensor,
    q_norm_w: &Tensor,
    k_norm_w: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    k_buf: &Tensor,
    v_buf: &Tensor,
    kv_write_off: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    eps: f64,
) -> Result<Tensor> {
    let dtype = qkv.dtype();
    let suffix = dtype_suffix(dtype)
        .ok_or_else(|| candle_core::Error::Msg(format!("unsupported CUDA fused dtype {dtype:?}")))?;
    let (b, l, total_dim) = qkv.dims3()?;
    let expected_dim = (num_heads + 2 * num_kv_heads) * head_dim;
    if total_dim != expected_dim {
        candle_core::bail!("qkv last dim {total_dim} != expected {expected_dim}");
    }
    let (kb, kh, kv_cap, kd) = k_buf.dims4()?;
    if kb != b || kh != num_kv_heads || kd != head_dim || kv_write_off + l > kv_cap {
        candle_core::bail!("k_buf shape mismatch in fused_qkv_split_qknorm_rope_into_kv");
    }

    let qkv = qkv.contiguous()?;
    let q_norm_w = if q_norm_w.dtype() != dtype {
        q_norm_w.to_dtype(dtype)?.contiguous()?
    } else {
        q_norm_w.contiguous()?
    };
    let k_norm_w = if k_norm_w.dtype() != dtype {
        k_norm_w.to_dtype(dtype)?.contiguous()?
    } else {
        k_norm_w.contiguous()?
    };
    let cos = if cos.dtype() != DType::F32 {
        cos.to_dtype(DType::F32)?.contiguous()?
    } else {
        cos.contiguous()?
    };
    let sin = if sin.dtype() != DType::F32 {
        sin.to_dtype(DType::F32)?.contiguous()?
    } else {
        sin.contiguous()?
    };
    let cos_has_batch = if cos.rank() == 3 { 1u32 } else { 0u32 };

    let (qkv_s, qkv_l) = qkv.storage_and_layout();
    let (qw_s, qw_l) = q_norm_w.storage_and_layout();
    let (kw_s, kw_l) = k_norm_w.storage_and_layout();
    let (cos_s, cos_l) = cos.storage_and_layout();
    let (sin_s, sin_l) = sin.storage_and_layout();
    let (kb_s, kb_l) = k_buf.storage_and_layout();
    let (vb_s, vb_l) = v_buf.storage_and_layout();
    let (qkv_c, qw_c, kw_c, cos_c, sin_c, kb_c, vb_c) =
        match (&*qkv_s, &*qw_s, &*kw_s, &*cos_s, &*sin_s, &*kb_s, &*vb_s) {
            (
                Storage::Cuda(a),
                Storage::Cuda(b),
                Storage::Cuda(c),
                Storage::Cuda(d),
                Storage::Cuda(e),
                Storage::Cuda(f),
                Storage::Cuda(g),
            ) => (a, b, c, d, e, f, g),
            _ => candle_core::bail!("fused_qkv_split_qknorm_rope_into_kv requires CUDA tensors"),
        };

    let (cos_slice, sin_slice) = match (&cos_c.slice, &sin_c.slice) {
        (CudaStorageSlice::F32(c), CudaStorageSlice::F32(s)) => {
            (slice_view(c, cos_l.start_offset()), slice_view(s, sin_l.start_offset()))
        }
        _ => candle_core::bail!("cos/sin must be F32 CUDA tensors"),
    };

    let dev = &qkv_c.device;
    let ptx = compiled_ptx()?;
    let func = dev.get_or_load_custom_func(
        &format!("qkv_split_qknorm_rope_kv_write_{suffix}"),
        MODULE_NAME,
        ptx,
    )?;
    let cfg = LaunchConfig {
        grid_dim: ((num_heads + 2 * num_kv_heads) as u32, l as u32, b as u32),
        block_dim: (choose_block_dim(head_dim / 2), 1, 1),
        shared_mem_bytes: 0,
    };

    match (&qkv_c.slice, &qw_c.slice, &kw_c.slice, &kb_c.slice, &vb_c.slice) {
        (
            CudaStorageSlice::BF16(a),
            CudaStorageSlice::BF16(b_w),
            CudaStorageSlice::BF16(c_w),
            CudaStorageSlice::BF16(kb),
            CudaStorageSlice::BF16(vb),
        ) => launch_qkv_rope_kv_typed!(
            dev, func, cfg, a, qkv_l.start_offset(), b_w, qw_l.start_offset(),
            c_w, kw_l.start_offset(), cos_slice, sin_slice,
            kb, kb_l.start_offset(), vb, vb_l.start_offset(),
            b, l, num_heads, num_kv_heads, head_dim, cos_has_batch, kv_cap, kv_write_off, eps,
            bf16, CudaStorageSlice::BF16
        ),
        (
            CudaStorageSlice::F16(a),
            CudaStorageSlice::F16(b_w),
            CudaStorageSlice::F16(c_w),
            CudaStorageSlice::F16(kb),
            CudaStorageSlice::F16(vb),
        ) => launch_qkv_rope_kv_typed!(
            dev, func, cfg, a, qkv_l.start_offset(), b_w, qw_l.start_offset(),
            c_w, kw_l.start_offset(), cos_slice, sin_slice,
            kb, kb_l.start_offset(), vb, vb_l.start_offset(),
            b, l, num_heads, num_kv_heads, head_dim, cos_has_batch, kv_cap, kv_write_off, eps,
            f16, CudaStorageSlice::F16
        ),
        (
            CudaStorageSlice::F32(a),
            CudaStorageSlice::F32(b_w),
            CudaStorageSlice::F32(c_w),
            CudaStorageSlice::F32(kb),
            CudaStorageSlice::F32(vb),
        ) => launch_qkv_rope_kv_typed!(
            dev, func, cfg, a, qkv_l.start_offset(), b_w, qw_l.start_offset(),
            c_w, kw_l.start_offset(), cos_slice, sin_slice,
            kb, kb_l.start_offset(), vb, vb_l.start_offset(),
            b, l, num_heads, num_kv_heads, head_dim, cos_has_batch, kv_cap, kv_write_off, eps,
            f32, CudaStorageSlice::F32
        ),
        _ => candle_core::bail!("mismatched CUDA storage dtypes in fused_qkv_split_qknorm_rope_into_kv"),
    }
}
