//! Custom fused Metal compute shaders for T5Gemma 2 (`BF16`, `F16`, and `F32`).
//!
//! Kernels implemented:
//! - `gemma_rmsnorm_{bf16,f16,f32}` (+ `*_vec4`): F32-accumulated Gemma `(1 + w)` RMSNorm.
//! - `post_rmsnorm_add_pre_rmsnorm_{bf16,f16,f32}` (+ `*_vec4`): Fuses `post_norm(branch)`,
//!   `new_res = residual + post_normed`, and `pre_norm(new_res)` in a single threadgroup pass.
//! - `geglu_tanh_{bf16,f16,f32}` (+ `*_vec4`) and `swiglu_{bf16,f16,f32}` (+ `*_vec4`):
//!   2D-grid vectorized gated FFN activations over concatenated `[gate, up]` projections.
//! - `qkv_split_qknorm_rope_{bf16,f16,f32}`: Splits fused `[B, L, (Hq + 2*Hkv)*D]` QKV output
//!   into `[B, H, L, D]` Q/K/V, applying Gemma `(1 + w)` QK-RMSNorm and NeoX RoPE in F32 registers.
//!
//! Kill switch: set `T5GEMMA2_DISABLE_METAL_FUSED=1` to disable all custom Metal fused kernels.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use candle_core::backend::BackendStorage;
use candle_core::metal_backend::{DeviceId, MetalDevice, MetalStorage};
use candle_core::op::BackpropOp;
use candle_core::{DType, Result, Shape, Storage, Tensor};
use candle_metal_kernels::metal::{ComputePipeline, Library};
use candle_metal_kernels::RESOURCE_OPTIONS;
use objc2_metal::MTLSize;

const METAL_FUSED_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

constant float GELU_SQRT_2_OVER_PI = 0.7978845608028654f;
constant float GELU_COEFF = 0.044715f;

inline float gelu_tanh_f32(float x) {
    float x3 = x * x * x;
    float inner = GELU_SQRT_2_OVER_PI * (x + GELU_COEFF * x3);
    return 0.5f * x * (1.0f + tanh(inner));
}

inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

// ============================================================================
// 1. Fused Gemma RMSNorm: out = (x * inv_rms) * (1.0 + w)
// ============================================================================
template <typename T>
kernel void gemma_rmsnorm(
    device const T* x [[buffer(0)]],
    device const T* w [[buffer(1)]],
    device T* out [[buffer(2)]],
    constant uint& d [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float shared[32];
    const uint base = row * d;

    float sum_sq = 0.0f;
    for (uint i = tid; i < d; i += tg_size) {
        float v = float(x[base + i]);
        sum_sq += v * v;
    }

    sum_sq = simd_sum(sum_sq);
    if (simd_lane == 0) {
        shared[simd_id] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_simds = (tg_size + 31u) >> 5;
    float total = (tid < num_simds) ? shared[tid] : 0.0f;
    if (simd_id == 0) {
        total = simd_sum(total);
        if (simd_lane == 0) {
            shared[0] = rsqrt(total / float(d) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = shared[0];

    for (uint i = tid; i < d; i += tg_size) {
        float v = float(x[base + i]) * inv_rms * (1.0f + float(w[i]));
        out[base + i] = T(v);
    }
}

template <typename T4>
kernel void gemma_rmsnorm_vec4(
    device const T4* x [[buffer(0)]],
    device const T4* w [[buffer(1)]],
    device T4* out [[buffer(2)]],
    constant uint& d4 [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float shared[32];
    const uint base = row * d4;

    float sum_sq = 0.0f;
    for (uint i = tid; i < d4; i += tg_size) {
        float4 v = float4(x[base + i]);
        sum_sq += dot(v, v);
    }

    sum_sq = simd_sum(sum_sq);
    if (simd_lane == 0) {
        shared[simd_id] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_simds = (tg_size + 31u) >> 5;
    float total = (tid < num_simds) ? shared[tid] : 0.0f;
    if (simd_id == 0) {
        total = simd_sum(total);
        if (simd_lane == 0) {
            shared[0] = rsqrt(total / float(d4 * 4u) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = shared[0];

    for (uint i = tid; i < d4; i += tg_size) {
        float4 v = float4(x[base + i]);
        float4 wv = float4(w[i]);
        out[base + i] = T4(v * inv_rms * (1.0f + wv));
    }
}

// ============================================================================
// 2. Fused Post-RMSNorm + Residual Add + Pre-RMSNorm
//    new_res = res + post_rmsnorm(branch, w_post)
//    out     = pre_rmsnorm(new_res, w_pre)
// ============================================================================
template <typename T>
kernel void post_rmsnorm_add_pre_rmsnorm(
    device const T* res [[buffer(0)]],
    device const T* branch [[buffer(1)]],
    device const T* w_post [[buffer(2)]],
    device const T* w_pre [[buffer(3)]],
    device T* new_res_out [[buffer(4)]],
    device T* normed_out [[buffer(5)]],
    constant uint& d [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float shared[32];
    const uint base = row * d;
    const uint num_simds = (tg_size + 31u) >> 5;

    // Pass 1: RMS of branch
    float sum_b = 0.0f;
    for (uint i = tid; i < d; i += tg_size) {
        float b = float(branch[base + i]);
        sum_b += b * b;
    }
    sum_b = simd_sum(sum_b);
    if (simd_lane == 0) { shared[simd_id] = sum_b; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_b = (tid < num_simds) ? shared[tid] : 0.0f;
    if (simd_id == 0) {
        total_b = simd_sum(total_b);
        if (simd_lane == 0) { shared[0] = rsqrt(total_b / float(d) + eps); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms_post = shared[0];

    // Pass 2: new_res = res + post_norm(branch), write new_res_out, accumulate RMS of new_res
    float sum_r = 0.0f;
    for (uint i = tid; i < d; i += tg_size) {
        float b_norm = float(branch[base + i]) * inv_rms_post * (1.0f + float(w_post[i]));
        float nr = float(res[base + i]) + b_norm;
        T nr_t = T(nr);
        new_res_out[base + i] = nr_t;
        float nr_q = float(nr_t);
        sum_r += nr_q * nr_q;
    }
    sum_r = simd_sum(sum_r);
    if (simd_lane == 0) { shared[simd_id] = sum_r; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_r = (tid < num_simds) ? shared[tid] : 0.0f;
    if (simd_id == 0) {
        total_r = simd_sum(total_r);
        if (simd_lane == 0) { shared[0] = rsqrt(total_r / float(d) + eps); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms_pre = shared[0];

    // Pass 3: normed_out = pre_norm(new_res)
    for (uint i = tid; i < d; i += tg_size) {
        float nr = float(new_res_out[base + i]);
        normed_out[base + i] = T(nr * inv_rms_pre * (1.0f + float(w_pre[i])));
    }
}

template <typename T4>
kernel void post_rmsnorm_add_pre_rmsnorm_vec4(
    device const T4* res [[buffer(0)]],
    device const T4* branch [[buffer(1)]],
    device const T4* w_post [[buffer(2)]],
    device const T4* w_pre [[buffer(3)]],
    device T4* new_res_out [[buffer(4)]],
    device T4* normed_out [[buffer(5)]],
    constant uint& d4 [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float shared[32];
    const uint base = row * d4;
    const uint num_simds = (tg_size + 31u) >> 5;
    const float inv_d = 1.0f / float(d4 * 4u);

    // Pass 1: RMS of branch
    float sum_b = 0.0f;
    for (uint i = tid; i < d4; i += tg_size) {
        float4 b = float4(branch[base + i]);
        sum_b += dot(b, b);
    }
    sum_b = simd_sum(sum_b);
    if (simd_lane == 0) { shared[simd_id] = sum_b; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_b = (tid < num_simds) ? shared[tid] : 0.0f;
    if (simd_id == 0) {
        total_b = simd_sum(total_b);
        if (simd_lane == 0) { shared[0] = rsqrt(total_b * inv_d + eps); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms_post = shared[0];

    // Pass 2: new_res = res + post_norm(branch), write new_res_out, accumulate RMS of new_res
    float sum_r = 0.0f;
    for (uint i = tid; i < d4; i += tg_size) {
        float4 b_norm = float4(branch[base + i]) * inv_rms_post * (1.0f + float4(w_post[i]));
        float4 nr = float4(res[base + i]) + b_norm;
        T4 nr_t = T4(nr);
        new_res_out[base + i] = nr_t;
        float4 nr_q = float4(nr_t);
        sum_r += dot(nr_q, nr_q);
    }
    sum_r = simd_sum(sum_r);
    if (simd_lane == 0) { shared[simd_id] = sum_r; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_r = (tid < num_simds) ? shared[tid] : 0.0f;
    if (simd_id == 0) {
        total_r = simd_sum(total_r);
        if (simd_lane == 0) { shared[0] = rsqrt(total_r * inv_d + eps); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms_pre = shared[0];

    // Pass 3: normed_out = pre_norm(new_res)
    for (uint i = tid; i < d4; i += tg_size) {
        float4 nr = float4(new_res_out[base + i]);
        normed_out[base + i] = T4(nr * inv_rms_pre * (1.0f + float4(w_pre[i])));
    }
}

// ============================================================================
// 3. Fused Gated FFN Activations: GeGLU (gelu_pytorch_tanh) & SwiGLU
//    gate_up: [num_rows, 2 * inter] -> out: [num_rows, inter]
// ============================================================================
template <typename T>
kernel void geglu_tanh(
    device const T* gate_up [[buffer(0)]],
    device T* out [[buffer(1)]],
    constant uint& inter [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    if (col >= inter) return;
    uint row = gid.y;
    uint in_base = row * (2u * inter);
    float g = float(gate_up[in_base + col]);
    float u = float(gate_up[in_base + inter + col]);
    out[row * inter + col] = T(gelu_tanh_f32(g) * u);
}

template <typename T4>
kernel void geglu_tanh_vec4(
    device const T4* gate_up [[buffer(0)]],
    device T4* out [[buffer(1)]],
    constant uint& inter4 [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    if (col >= inter4) return;
    uint row = gid.y;
    uint in_base = row * (2u * inter4);
    float4 g = float4(gate_up[in_base + col]);
    float4 u = float4(gate_up[in_base + inter4 + col]);
    float4 r = float4(
        gelu_tanh_f32(g.x) * u.x,
        gelu_tanh_f32(g.y) * u.y,
        gelu_tanh_f32(g.z) * u.z,
        gelu_tanh_f32(g.w) * u.w
    );
    out[row * inter4 + col] = T4(r);
}

template <typename T>
kernel void swiglu(
    device const T* gate_up [[buffer(0)]],
    device T* out [[buffer(1)]],
    constant uint& inter [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    if (col >= inter) return;
    uint row = gid.y;
    uint in_base = row * (2u * inter);
    float g = float(gate_up[in_base + col]);
    float u = float(gate_up[in_base + inter + col]);
    out[row * inter + col] = T(silu_f32(g) * u);
}

template <typename T4>
kernel void swiglu_vec4(
    device const T4* gate_up [[buffer(0)]],
    device T4* out [[buffer(1)]],
    constant uint& inter4 [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    if (col >= inter4) return;
    uint row = gid.y;
    uint in_base = row * (2u * inter4);
    float4 g = float4(gate_up[in_base + col]);
    float4 u = float4(gate_up[in_base + inter4 + col]);
    float4 r = float4(
        silu_f32(g.x) * u.x,
        silu_f32(g.y) * u.y,
        silu_f32(g.z) * u.z,
        silu_f32(g.w) * u.w
    );
    out[row * inter4 + col] = T4(r);
}

// ============================================================================
// 4. Fused QKV Split + Gemma QK-RMSNorm + NeoX RoPE
//    qkv: [B, L, (Hq + 2*Hkv)*D] -> Q [B, Hq, L, D], K [B, Hkv, L, D], V [B, Hkv, L, D]
//    Grid: (Hq + 2*Hkv, L, B), TG: min(256, max(32, next_pow2(D/2)))
// ============================================================================
struct QkvRopeParams {
    uint b;
    uint l;
    uint hq;
    uint hkv;
    uint head_dim;
    uint cos_has_batch;
    float eps;
};

template <typename T>
kernel void qkv_split_qknorm_rope(
    device const T* qkv [[buffer(0)]],
    device const T* q_norm_w [[buffer(1)]],
    device const T* k_norm_w [[buffer(2)]],
    device const float* cos_tbl [[buffer(3)]],
    device const float* sin_tbl [[buffer(4)]],
    device T* q_out [[buffer(5)]],
    device T* k_out [[buffer(6)]],
    device T* v_out [[buffer(7)]],
    constant QkvRopeParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tg_size3 [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint tid = tid3.x;
    const uint tg_size = tg_size3.x;
    const uint head_global = tgid.x;
    const uint seq_idx = tgid.y;
    const uint batch_idx = tgid.z;
    const uint total_heads = p.hq + 2u * p.hkv;
    const uint d = p.head_dim;
    const uint half_d = d >> 1;

    const uint src_base = ((batch_idx * p.l + seq_idx) * total_heads + head_global) * d;

    // V heads: direct copy + transpose to [B, Hkv, L, D]
    if (head_global >= p.hq + p.hkv) {
        const uint h = head_global - p.hq - p.hkv;
        const uint dst_base = ((batch_idx * p.hkv + h) * p.l + seq_idx) * d;
        for (uint i = tid; i < half_d; i += tg_size) {
            v_out[dst_base + i] = qkv[src_base + i];
            v_out[dst_base + i + half_d] = qkv[src_base + i + half_d];
        }
        return;
    }

    threadgroup float shared[32];
    const bool is_q = head_global < p.hq;
    device const T* w = is_q ? q_norm_w : k_norm_w;
    device T* dst = is_q ? q_out : k_out;
    const uint h = is_q ? head_global : (head_global - p.hq);
    const uint num_h = is_q ? p.hq : p.hkv;
    const uint dst_base = ((batch_idx * num_h + h) * p.l + seq_idx) * d;
    const uint cs_base = (p.cos_has_batch != 0u ? (batch_idx * p.l + seq_idx) : seq_idx) * half_d;

    // Fast register-resident path when half_d <= tg_size (covers head_dim <= 512, incl. 256!)
    if (half_d <= tg_size) {
        float x0 = 0.0f;
        float x1 = 0.0f;
        float sum_sq = 0.0f;
        if (tid < half_d) {
            x0 = float(qkv[src_base + tid]);
            x1 = float(qkv[src_base + tid + half_d]);
            sum_sq = x0 * x0 + x1 * x1;
        }
        sum_sq = simd_sum(sum_sq);
        if (simd_lane == 0) { shared[simd_id] = sum_sq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint num_simds = (tg_size + 31u) >> 5;
        float total = (tid < num_simds) ? shared[tid] : 0.0f;
        if (simd_id == 0) {
            total = simd_sum(total);
            if (simd_lane == 0) { shared[0] = rsqrt(total / float(d) + p.eps); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = shared[0];

        if (tid < half_d) {
            float n0 = x0 * inv_rms * (1.0f + float(w[tid]));
            float n1 = x1 * inv_rms * (1.0f + float(w[tid + half_d]));
            float c = cos_tbl[cs_base + tid];
            float s = sin_tbl[cs_base + tid];
            dst[dst_base + tid] = T(n0 * c - n1 * s);
            dst[dst_base + tid + half_d] = T(n1 * c + n0 * s);
        }
        return;
    }

    // General loop path for head_dim > 512
    float sum_sq = 0.0f;
    for (uint i = tid; i < half_d; i += tg_size) {
        float x0 = float(qkv[src_base + i]);
        float x1 = float(qkv[src_base + i + half_d]);
        sum_sq += x0 * x0 + x1 * x1;
    }
    sum_sq = simd_sum(sum_sq);
    if (simd_lane == 0) { shared[simd_id] = sum_sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_simds = (tg_size + 31u) >> 5;
    float total = (tid < num_simds) ? shared[tid] : 0.0f;
    if (simd_id == 0) {
        total = simd_sum(total);
        if (simd_lane == 0) { shared[0] = rsqrt(total / float(d) + p.eps); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = shared[0];

    for (uint i = tid; i < half_d; i += tg_size) {
        float n0 = float(qkv[src_base + i]) * inv_rms * (1.0f + float(w[i]));
        float n1 = float(qkv[src_base + i + half_d]) * inv_rms * (1.0f + float(w[i + half_d]));
        float c = cos_tbl[cs_base + i];
        float s = sin_tbl[cs_base + i];
        dst[dst_base + i] = T(n0 * c - n1 * s);
        dst[dst_base + i + half_d] = T(n1 * c + n0 * s);
    }
}

// ============================================================================
// 5. Fused QKV Split + Gemma QK-RMSNorm + NeoX RoPE with Direct KV-Cache Write
//    Writes Q to q_out [B, Hq, L, D] and writes K/V directly into pre-allocated
//    k_buf/v_buf [B, Hkv, kv_cap, D] at sequence offset `kv_write_off + seq_idx`.
// ============================================================================
struct QkvRopeKvParams {
    uint b;
    uint l;
    uint hq;
    uint hkv;
    uint head_dim;
    uint cos_has_batch;
    uint kv_cap;
    uint kv_write_off;
    float eps;
};

template <typename T>
kernel void qkv_split_qknorm_rope_kv_write(
    device const T* qkv [[buffer(0)]],
    device const T* q_norm_w [[buffer(1)]],
    device const T* k_norm_w [[buffer(2)]],
    device const float* cos_tbl [[buffer(3)]],
    device const float* sin_tbl [[buffer(4)]],
    device T* q_out [[buffer(5)]],
    device T* k_buf [[buffer(6)]],
    device T* v_buf [[buffer(7)]],
    constant QkvRopeKvParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tg_size3 [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint tid = tid3.x;
    const uint tg_size = tg_size3.x;
    const uint head_global = tgid.x;
    const uint seq_idx = tgid.y;
    const uint batch_idx = tgid.z;
    const uint total_heads = p.hq + 2u * p.hkv;
    const uint d = p.head_dim;
    const uint half_d = d >> 1;

    const uint src_base = ((batch_idx * p.l + seq_idx) * total_heads + head_global) * d;

    // V heads: write directly into v_buf[batch, h, kv_write_off + seq_idx, :]
    if (head_global >= p.hq + p.hkv) {
        const uint h = head_global - p.hq - p.hkv;
        const uint dst_base = ((batch_idx * p.hkv + h) * p.kv_cap + (p.kv_write_off + seq_idx)) * d;
        for (uint i = tid; i < half_d; i += tg_size) {
            v_buf[dst_base + i] = qkv[src_base + i];
            v_buf[dst_base + i + half_d] = qkv[src_base + i + half_d];
        }
        return;
    }

    threadgroup float shared[32];
    const bool is_q = head_global < p.hq;
    device const T* w = is_q ? q_norm_w : k_norm_w;
    device T* dst = is_q ? q_out : k_buf;
    const uint dst_base = is_q
        ? (((batch_idx * p.hq + head_global) * p.l + seq_idx) * d)
        : (((batch_idx * p.hkv + (head_global - p.hq)) * p.kv_cap + (p.kv_write_off + seq_idx)) * d);
    const uint cs_base = (p.cos_has_batch != 0u ? (batch_idx * p.l + seq_idx) : seq_idx) * half_d;

    if (half_d <= tg_size) {
        float x0 = 0.0f;
        float x1 = 0.0f;
        float sum_sq = 0.0f;
        if (tid < half_d) {
            x0 = float(qkv[src_base + tid]);
            x1 = float(qkv[src_base + tid + half_d]);
            sum_sq = x0 * x0 + x1 * x1;
        }
        sum_sq = simd_sum(sum_sq);
        if (simd_lane == 0) { shared[simd_id] = sum_sq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint num_simds = (tg_size + 31u) >> 5;
        float total = (tid < num_simds) ? shared[tid] : 0.0f;
        if (simd_id == 0) {
            total = simd_sum(total);
            if (simd_lane == 0) { shared[0] = rsqrt(total / float(d) + p.eps); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = shared[0];

        if (tid < half_d) {
            float n0 = x0 * inv_rms * (1.0f + float(w[tid]));
            float n1 = x1 * inv_rms * (1.0f + float(w[tid + half_d]));
            float c = cos_tbl[cs_base + tid];
            float s = sin_tbl[cs_base + tid];
            dst[dst_base + tid] = T(n0 * c - n1 * s);
            dst[dst_base + tid + half_d] = T(n1 * c + n0 * s);
        }
        return;
    }

    float sum_sq = 0.0f;
    for (uint i = tid; i < half_d; i += tg_size) {
        float x0 = float(qkv[src_base + i]);
        float x1 = float(qkv[src_base + i + half_d]);
        sum_sq += x0 * x0 + x1 * x1;
    }
    sum_sq = simd_sum(sum_sq);
    if (simd_lane == 0) { shared[simd_id] = sum_sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_simds = (tg_size + 31u) >> 5;
    float total = (tid < num_simds) ? shared[tid] : 0.0f;
    if (simd_id == 0) {
        total = simd_sum(total);
        if (simd_lane == 0) { shared[0] = rsqrt(total / float(d) + p.eps); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = shared[0];

    for (uint i = tid; i < half_d; i += tg_size) {
        float n0 = float(qkv[src_base + i]) * inv_rms * (1.0f + float(w[i]));
        float n1 = float(qkv[src_base + i + half_d]) * inv_rms * (1.0f + float(w[i + half_d]));
        float c = cos_tbl[cs_base + i];
        float s = sin_tbl[cs_base + i];
        dst[dst_base + i] = T(n0 * c - n1 * s);
        dst[dst_base + i + half_d] = T(n1 * c + n0 * s);
    }
}

// ============================================================================
// 6. Bandwidth-Optimal M=1 GEMV: y[n] = dot(x[0..K], W[n, 0..K]) (+ bias[n])
//    4 simdgroups (128 threads) per threadgroup -> 4 output rows per threadgroup,
//    zero threadgroup barriers, coalesced vec4 loads across 32 lanes.
// ============================================================================
struct GemvParams {
    uint n;
    uint k4;
    uint has_bias;
};

template <typename T, typename T4>
kernel void gemv_vec4(
    device const T4* x [[buffer(0)]],
    device const T4* w [[buffer(1)]],
    device const T* bias [[buffer(2)]],
    device T* out [[buffer(3)]],
    constant GemvParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    uint row = tgid * 4u + simd_id;
    if (row >= p.n) return;

    device const T4* w_row = w + row * p.k4;
    float acc = 0.0f;
    uint k = simd_lane;
    // 2x unrolled inner loop for instruction-level parallelism
    for (; k + 32u < p.k4; k += 64u) {
        acc += dot(float4(x[k]), float4(w_row[k]));
        acc += dot(float4(x[k + 32u]), float4(w_row[k + 32u]));
    }
    if (k < p.k4) {
        acc += dot(float4(x[k]), float4(w_row[k]));
    }
    acc = simd_sum(acc);
    if (simd_lane == 0) {
        if (p.has_bias != 0u) {
            acc += float(bias[row]);
        }
        out[row] = T(acc);
    }
}

// ============================================================================
// 7. 2-Stage Parallel Argmax over Last Dim [B, V] -> [B] (u32) without F32 cast
// ============================================================================
struct ArgmaxParams {
    uint v;
    uint num_blocks;
};

template <typename T>
kernel void argmax_stage1(
    device const T* x [[buffer(0)]],
    device float* block_vals [[buffer(1)]],
    device uint* block_idxs [[buffer(2)]],
    constant ArgmaxParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]
) {
    const uint block_id = tgid.x;
    const uint row = tgid.y;
    const uint tid = tid2.x;
    const uint tg_size = tg_size2.x;

    threadgroup float s_val[256];
    threadgroup uint s_idx[256];

    const uint base = row * p.v;
    const uint chunk = (p.v + p.num_blocks - 1u) / p.num_blocks;
    const uint start = block_id * chunk;
    const uint end = min(start + chunk, p.v);

    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = start + tid; i < end; i += tg_size) {
        float val = float(x[base + i]);
        if (val > best_v) {
            best_v = val;
            best_i = i;
        }
    }

    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = tg_size >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            float ov = s_val[tid + stride];
            uint oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        uint out_off = row * p.num_blocks + block_id;
        block_vals[out_off] = s_val[0];
        block_idxs[out_off] = s_idx[0];
    }
}

kernel void argmax_stage2(
    device const float* block_vals [[buffer(0)]],
    device const uint* block_idxs [[buffer(1)]],
    device uint* out_idx [[buffer(2)]],
    constant uint& num_blocks [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float s_val[256];
    threadgroup uint s_idx[256];

    const uint base = row * num_blocks;
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = tid; i < num_blocks; i += tg_size) {
        float val = block_vals[base + i];
        uint idx = block_idxs[base + i];
        if (val > best_v || (val == best_v && idx < best_i)) {
            best_v = val;
            best_i = idx;
        }
    }

    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = tg_size >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            float ov = s_val[tid + stride];
            uint oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        out_idx[row] = s_idx[0];
    }
}

#define INST_KERNEL_1(name, fn, T) \
    template [[host_name(name)]] [[kernel]] decltype(fn<T>) fn<T>;

#define INST_KERNEL_2(name, fn, T, T4) \
    template [[host_name(name)]] [[kernel]] decltype(fn<T, T4>) fn<T, T4>;

#define INST_ALL_FOR_TYPE(suffix, T, T4) \
    INST_KERNEL_1("gemma_rmsnorm_" #suffix, gemma_rmsnorm, T) \
    INST_KERNEL_1("gemma_rmsnorm_" #suffix "_vec4", gemma_rmsnorm_vec4, T4) \
    INST_KERNEL_1("post_rmsnorm_add_pre_rmsnorm_" #suffix, post_rmsnorm_add_pre_rmsnorm, T) \
    INST_KERNEL_1("post_rmsnorm_add_pre_rmsnorm_" #suffix "_vec4", post_rmsnorm_add_pre_rmsnorm_vec4, T4) \
    INST_KERNEL_1("geglu_tanh_" #suffix, geglu_tanh, T) \
    INST_KERNEL_1("geglu_tanh_" #suffix "_vec4", geglu_tanh_vec4, T4) \
    INST_KERNEL_1("swiglu_" #suffix, swiglu, T) \
    INST_KERNEL_1("swiglu_" #suffix "_vec4", swiglu_vec4, T4) \
    INST_KERNEL_1("qkv_split_qknorm_rope_" #suffix, qkv_split_qknorm_rope, T) \
    INST_KERNEL_1("qkv_split_qknorm_rope_kv_write_" #suffix, qkv_split_qknorm_rope_kv_write, T) \
    INST_KERNEL_2("gemv_vec4_" #suffix, gemv_vec4, T, T4) \
    INST_KERNEL_1("argmax_stage1_" #suffix, argmax_stage1, T)

INST_ALL_FOR_TYPE(f32, float, float4)
INST_ALL_FOR_TYPE(f16, half, half4)
#if defined(__HAVE_BFLOAT__)
INST_ALL_FOR_TYPE(bf16, bfloat, bfloat4)
#endif
"#;

#[repr(C)]
struct QkvRopeParams {
    b: u32,
    l: u32,
    hq: u32,
    hkv: u32,
    head_dim: u32,
    cos_has_batch: u32,
    eps: f32,
}

#[repr(C)]
struct QkvRopeKvParams {
    b: u32,
    l: u32,
    hq: u32,
    hkv: u32,
    head_dim: u32,
    cos_has_batch: u32,
    kv_cap: u32,
    kv_write_off: u32,
    eps: f32,
}

#[repr(C)]
struct GemvParams {
    n: u32,
    k4: u32,
    has_bias: u32,
}

#[repr(C)]
struct ArgmaxParams {
    v: u32,
    num_blocks: u32,
}

/// Returns `true` unless `T5GEMMA2_DISABLE_METAL_FUSED=1` (or `true`) is set in the environment.
pub fn metal_fused_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("T5GEMMA2_DISABLE_METAL_FUSED")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("1" | "true" | "TRUE" | "yes" | "YES")
        )
    })
}

fn dtype_suffix(dtype: DType) -> Option<&'static str> {
    match dtype {
        DType::BF16 => Some("bf16"),
        DType::F16 => Some("f16"),
        DType::F32 => Some("f32"),
        _ => None,
    }
}

fn get_pipeline(dev: &MetalDevice, name: &str) -> Result<ComputePipeline> {
    static LIBRARIES: OnceLock<Mutex<HashMap<DeviceId, Library>>> = OnceLock::new();
    static PIPELINES: OnceLock<Mutex<HashMap<(DeviceId, String), ComputePipeline>>> = OnceLock::new();

    let dev_id = dev.id();
    let pipelines = PIPELINES.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(p) = pipelines
        .lock()
        .map_err(|e| candle_core::Error::Msg(format!("pipeline cache poisoned: {e}")))?
        .get(&(dev_id, name.to_string()))
    {
        return Ok(p.clone());
    }

    let libraries = LIBRARIES.get_or_init(|| Mutex::new(HashMap::new()));
    let lib = {
        let mut guard = libraries
            .lock()
            .map_err(|e| candle_core::Error::Msg(format!("library cache poisoned: {e}")))?;
        if let Some(existing) = guard.get(&dev_id) {
            existing.clone()
        } else {
            let compiled = dev
                .metal_device()
                .new_library_with_source(METAL_FUSED_SRC, None)
                .map_err(|e| candle_core::Error::Msg(format!("Metal fused compile failed: {e}")))?;
            guard.insert(dev_id, compiled.clone());
            compiled
        }
    };

    let func = lib
        .get_function(name, None)
        .map_err(|e| candle_core::Error::Msg(format!("Metal function '{name}' missing: {e}")))?;
    let pipeline = dev
        .metal_device()
        .new_compute_pipeline_state_with_function(&func)
        .map_err(|e| candle_core::Error::Msg(format!("Metal pipeline '{name}' failed: {e}")))?;

    pipelines
        .lock()
        .map_err(|e| candle_core::Error::Msg(format!("pipeline cache poisoned: {e}")))?
        .insert((dev_id, name.to_string()), pipeline.clone());
    Ok(pipeline)
}

fn choose_tg_size(work_items: usize) -> usize {
    let clamped = work_items.clamp(32, 256);
    // Round up to multiple of 32 (Apple Silicon SIMD width)
    ((clamped + 31) / 32) * 32
}

/// Fused Gemma RMSNorm on Metal (`BF16`/`F16`/`F32`).
/// Computes `(x * rsqrt(mean(x^2) + eps)) * (1.0 + weight)` in F32 registers.
pub fn fused_gemma_rmsnorm(xs: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let dtype = xs.dtype();
    let suffix = dtype_suffix(dtype)
        .ok_or_else(|| candle_core::Error::Msg(format!("unsupported Metal fused dtype {dtype:?}")))?;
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
    let (xs_m, w_m) = match (&*xs_s, &*w_s) {
        (Storage::Metal(a), Storage::Metal(b)) => (a, b),
        _ => candle_core::bail!("fused_gemma_rmsnorm requires Metal tensors"),
    };

    let dev = xs_m.device();
    let out_buf = dev.new_buffer(elem_count, dtype, "t5gemma2_gemma_rmsnorm")?;
    let use_vec4 = d % 4 == 0;
    let kernel_name = if use_vec4 {
        format!("gemma_rmsnorm_{suffix}_vec4")
    } else {
        format!("gemma_rmsnorm_{suffix}")
    };
    let pipeline = get_pipeline(dev, &kernel_name)?;

    let work_d = if use_vec4 { d / 4 } else { d };
    let tg_size = choose_tg_size(work_d);
    let d_param = work_d as u32;
    let eps_f32 = eps as f32;
    let elem_bytes = dtype.size_in_bytes();

    let encoder = dev.command_encoder()?;
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_buffer(0, Some(xs_m.buffer()), xs_l.start_offset() * elem_bytes);
    encoder.set_buffer(1, Some(w_m.buffer()), w_l.start_offset() * elem_bytes);
    encoder.set_buffer(2, Some(&out_buf), 0);
    encoder.set_bytes(3, &d_param);
    encoder.set_bytes(4, &eps_f32);
    encoder.dispatch_thread_groups(
        MTLSize {
            width: num_rows,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: tg_size,
            height: 1,
            depth: 1,
        },
    );

    let out_storage = MetalStorage::new(out_buf, dev.clone(), elem_count, dtype);
    Ok(Tensor::from_storage(
        Storage::Metal(out_storage),
        Shape::from_dims(dims),
        BackpropOp::none(),
        false,
    ))
}

/// Fused `post_rmsnorm(branch) + residual` -> `(new_residual, pre_rmsnorm(new_residual))`.
pub fn fused_post_rmsnorm_add_pre_rmsnorm(
    residual: &Tensor,
    branch: &Tensor,
    w_post: &Tensor,
    w_pre: &Tensor,
    eps: f64,
) -> Result<(Tensor, Tensor)> {
    let dtype = residual.dtype();
    let suffix = dtype_suffix(dtype)
        .ok_or_else(|| candle_core::Error::Msg(format!("unsupported Metal fused dtype {dtype:?}")))?;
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
    let (res_m, br_m, wp_m, wn_m) = match (&*res_s, &*br_s, &*wp_s, &*wn_s) {
        (Storage::Metal(a), Storage::Metal(b), Storage::Metal(c), Storage::Metal(d)) => (a, b, c, d),
        _ => candle_core::bail!("fused_post_rmsnorm_add_pre_rmsnorm requires Metal tensors"),
    };

    let dev = res_m.device();
    let new_res_buf = dev.new_buffer(elem_count, dtype, "t5gemma2_post_add_res")?;
    let normed_buf = dev.new_buffer(elem_count, dtype, "t5gemma2_post_add_normed")?;

    let use_vec4 = d % 4 == 0;
    let kernel_name = if use_vec4 {
        format!("post_rmsnorm_add_pre_rmsnorm_{suffix}_vec4")
    } else {
        format!("post_rmsnorm_add_pre_rmsnorm_{suffix}")
    };
    let pipeline = get_pipeline(dev, &kernel_name)?;

    let work_d = if use_vec4 { d / 4 } else { d };
    let tg_size = choose_tg_size(work_d);
    let d_param = work_d as u32;
    let eps_f32 = eps as f32;
    let elem_bytes = dtype.size_in_bytes();

    let encoder = dev.command_encoder()?;
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_buffer(0, Some(res_m.buffer()), res_l.start_offset() * elem_bytes);
    encoder.set_buffer(1, Some(br_m.buffer()), br_l.start_offset() * elem_bytes);
    encoder.set_buffer(2, Some(wp_m.buffer()), wp_l.start_offset() * elem_bytes);
    encoder.set_buffer(3, Some(wn_m.buffer()), wn_l.start_offset() * elem_bytes);
    encoder.set_buffer(4, Some(&new_res_buf), 0);
    encoder.set_buffer(5, Some(&normed_buf), 0);
    encoder.set_bytes(6, &d_param);
    encoder.set_bytes(7, &eps_f32);
    encoder.dispatch_thread_groups(
        MTLSize {
            width: num_rows,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: tg_size,
            height: 1,
            depth: 1,
        },
    );

    let shape = Shape::from_dims(dims);
    let new_res_t = Tensor::from_storage(
        Storage::Metal(MetalStorage::new(new_res_buf, dev.clone(), elem_count, dtype)),
        shape.clone(),
        BackpropOp::none(),
        false,
    );
    let normed_t = Tensor::from_storage(
        Storage::Metal(MetalStorage::new(normed_buf, dev.clone(), elem_count, dtype)),
        shape,
        BackpropOp::none(),
        false,
    );
    Ok((new_res_t, normed_t))
}

fn fused_gated_act(gate_up: &Tensor, base_name: &str) -> Result<Tensor> {
    let dtype = gate_up.dtype();
    let suffix = dtype_suffix(dtype)
        .ok_or_else(|| candle_core::Error::Msg(format!("unsupported Metal fused dtype {dtype:?}")))?;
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

    let (gu_s, gu_l) = gate_up.storage_and_layout();
    let gu_m = match &*gu_s {
        Storage::Metal(m) => m,
        _ => candle_core::bail!("fused_gated_act requires a Metal tensor"),
    };

    let dev = gu_m.device();
    let out_buf = dev.new_buffer(out_elems, dtype, "t5gemma2_gated_act")?;

    let use_vec4 = inter % 4 == 0;
    let kernel_name = if use_vec4 {
        format!("{base_name}_{suffix}_vec4")
    } else {
        format!("{base_name}_{suffix}")
    };
    let pipeline = get_pipeline(dev, &kernel_name)?;

    let work_inter = if use_vec4 { inter / 4 } else { inter };
    let inter_param = work_inter as u32;
    let tg_x = 256usize.min(work_inter.max(32));
    let grid_x = (work_inter + tg_x - 1) / tg_x;
    let elem_bytes = dtype.size_in_bytes();

    let encoder = dev.command_encoder()?;
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_buffer(0, Some(gu_m.buffer()), gu_l.start_offset() * elem_bytes);
    encoder.set_buffer(1, Some(&out_buf), 0);
    encoder.set_bytes(2, &inter_param);
    encoder.dispatch_thread_groups(
        MTLSize {
            width: grid_x,
            height: num_rows,
            depth: 1,
        },
        MTLSize {
            width: tg_x,
            height: 1,
            depth: 1,
        },
    );

    let out_storage = MetalStorage::new(out_buf, dev.clone(), out_elems, dtype);
    Ok(Tensor::from_storage(
        Storage::Metal(out_storage),
        Shape::from_dims(&out_dims),
        BackpropOp::none(),
        false,
    ))
}

/// Fused GeGLU (`gelu_pytorch_tanh(gate) * up`) over concatenated `[..., 2 * inter]`.
pub fn fused_geglu_tanh(gate_up: &Tensor) -> Result<Tensor> {
    fused_gated_act(gate_up, "geglu_tanh")
}

/// Fused SwiGLU (`silu(gate) * up`) over concatenated `[..., 2 * inter]`.
pub fn fused_swiglu(gate_up: &Tensor) -> Result<Tensor> {
    fused_gated_act(gate_up, "swiglu")
}

/// Fused QKV split + Gemma `(1 + w)` QK-RMSNorm + NeoX RoPE.
///
/// - `qkv`: `[B, L, (Hq + 2 * Hkv) * head_dim]`
/// - `q_norm_w`, `k_norm_w`: `[head_dim]`
/// - `cos`, `sin`: `[L, head_dim / 2]` or `[B, L, head_dim / 2]` in `F32`
/// - Returns `(q, k, v)` of shapes `[B, Hq, L, D]`, `[B, Hkv, L, D]`, `[B, Hkv, L, D]`.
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
        .ok_or_else(|| candle_core::Error::Msg(format!("unsupported Metal fused dtype {dtype:?}")))?;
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
    let (qkv_m, qw_m, kw_m, cos_m, sin_m) = match (&*qkv_s, &*qw_s, &*kw_s, &*cos_s, &*sin_s) {
        (
            Storage::Metal(a),
            Storage::Metal(b),
            Storage::Metal(c),
            Storage::Metal(d),
            Storage::Metal(e),
        ) => (a, b, c, d, e),
        _ => candle_core::bail!("fused_qkv_split_qknorm_rope requires Metal tensors"),
    };

    let dev = qkv_m.device();
    let q_elems = b * num_heads * l * head_dim;
    let kv_elems = b * num_kv_heads * l * head_dim;
    let q_buf = dev.new_buffer(q_elems, dtype, "t5gemma2_q_out")?;
    let k_buf = dev.new_buffer(kv_elems, dtype, "t5gemma2_k_out")?;
    let v_buf = dev.new_buffer(kv_elems, dtype, "t5gemma2_v_out")?;

    let kernel_name = format!("qkv_split_qknorm_rope_{suffix}");
    let pipeline = get_pipeline(dev, &kernel_name)?;

    let params = QkvRopeParams {
        b: b as u32,
        l: l as u32,
        hq: num_heads as u32,
        hkv: num_kv_heads as u32,
        head_dim: head_dim as u32,
        cos_has_batch,
        eps: eps as f32,
    };
    let elem_bytes = dtype.size_in_bytes();
    let f32_bytes = DType::F32.size_in_bytes();
    let half_d = head_dim / 2;
    let tg_size = choose_tg_size(half_d);

    let encoder = dev.command_encoder()?;
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_buffer(0, Some(qkv_m.buffer()), qkv_l.start_offset() * elem_bytes);
    encoder.set_buffer(1, Some(qw_m.buffer()), qw_l.start_offset() * elem_bytes);
    encoder.set_buffer(2, Some(kw_m.buffer()), kw_l.start_offset() * elem_bytes);
    encoder.set_buffer(3, Some(cos_m.buffer()), cos_l.start_offset() * f32_bytes);
    encoder.set_buffer(4, Some(sin_m.buffer()), sin_l.start_offset() * f32_bytes);
    encoder.set_buffer(5, Some(&q_buf), 0);
    encoder.set_buffer(6, Some(&k_buf), 0);
    encoder.set_buffer(7, Some(&v_buf), 0);
    encoder.set_bytes(8, &params);
    encoder.dispatch_thread_groups(
        MTLSize {
            width: num_heads + 2 * num_kv_heads,
            height: l,
            depth: b,
        },
        MTLSize {
            width: tg_size,
            height: 1,
            depth: 1,
        },
    );

    let _ = RESOURCE_OPTIONS;
    let q_t = Tensor::from_storage(
        Storage::Metal(MetalStorage::new(q_buf, dev.clone(), q_elems, dtype)),
        Shape::from_dims(&[b, num_heads, l, head_dim]),
        BackpropOp::none(),
        false,
    );
    let k_t = Tensor::from_storage(
        Storage::Metal(MetalStorage::new(k_buf, dev.clone(), kv_elems, dtype)),
        Shape::from_dims(&[b, num_kv_heads, l, head_dim]),
        BackpropOp::none(),
        false,
    );
    let v_t = Tensor::from_storage(
        Storage::Metal(MetalStorage::new(v_buf, dev.clone(), kv_elems, dtype)),
        Shape::from_dims(&[b, num_kv_heads, l, head_dim]),
        BackpropOp::none(),
        false,
    );
    Ok((q_t, k_t, v_t))
}

/// Fused QKV split + Gemma `(1 + w)` QK-RMSNorm + NeoX RoPE with direct in-place write of
/// K and V into pre-allocated `k_buf` / `v_buf` (`[B, Hkv, kv_cap, D]`) at `kv_write_off`.
/// Returns `q_out` of shape `[B, Hq, L, D]`.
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
        .ok_or_else(|| candle_core::Error::Msg(format!("unsupported Metal fused dtype {dtype:?}")))?;
    let (b, l, total_dim) = qkv.dims3()?;
    let expected_dim = (num_heads + 2 * num_kv_heads) * head_dim;
    if total_dim != expected_dim {
        candle_core::bail!("qkv last dim {total_dim} != expected {expected_dim}");
    }
    let (kb, kh, kv_cap, kd) = k_buf.dims4()?;
    if kb != b || kh != num_kv_heads || kd != head_dim || kv_write_off + l > kv_cap {
        candle_core::bail!(
            "k_buf shape ({kb},{kh},{kv_cap},{kd}) incompatible with b={b}, hkv={num_kv_heads}, write_off={kv_write_off}, l={l}, d={head_dim}"
        );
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
    let (qkv_m, qw_m, kw_m, cos_m, sin_m, kb_m, vb_m) =
        match (&*qkv_s, &*qw_s, &*kw_s, &*cos_s, &*sin_s, &*kb_s, &*vb_s) {
            (
                Storage::Metal(a),
                Storage::Metal(b),
                Storage::Metal(c),
                Storage::Metal(d),
                Storage::Metal(e),
                Storage::Metal(f),
                Storage::Metal(g),
            ) => (a, b, c, d, e, f, g),
            _ => candle_core::bail!("fused_qkv_split_qknorm_rope_into_kv requires Metal tensors"),
        };

    let dev = qkv_m.device();
    let q_elems = b * num_heads * l * head_dim;
    let q_buf = dev.new_buffer(q_elems, dtype, "t5gemma2_q_out_kv")?;

    let kernel_name = format!("qkv_split_qknorm_rope_kv_write_{suffix}");
    let pipeline = get_pipeline(dev, &kernel_name)?;

    let params = QkvRopeKvParams {
        b: b as u32,
        l: l as u32,
        hq: num_heads as u32,
        hkv: num_kv_heads as u32,
        head_dim: head_dim as u32,
        cos_has_batch,
        kv_cap: kv_cap as u32,
        kv_write_off: kv_write_off as u32,
        eps: eps as f32,
    };
    let elem_bytes = dtype.size_in_bytes();
    let f32_bytes = DType::F32.size_in_bytes();
    let tg_size = choose_tg_size(head_dim / 2);

    let encoder = dev.command_encoder()?;
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_buffer(0, Some(qkv_m.buffer()), qkv_l.start_offset() * elem_bytes);
    encoder.set_buffer(1, Some(qw_m.buffer()), qw_l.start_offset() * elem_bytes);
    encoder.set_buffer(2, Some(kw_m.buffer()), kw_l.start_offset() * elem_bytes);
    encoder.set_buffer(3, Some(cos_m.buffer()), cos_l.start_offset() * f32_bytes);
    encoder.set_buffer(4, Some(sin_m.buffer()), sin_l.start_offset() * f32_bytes);
    encoder.set_buffer(5, Some(&q_buf), 0);
    encoder.set_buffer(6, Some(kb_m.buffer()), kb_l.start_offset() * elem_bytes);
    encoder.set_buffer(7, Some(vb_m.buffer()), vb_l.start_offset() * elem_bytes);
    encoder.set_bytes(8, &params);
    encoder.dispatch_thread_groups(
        MTLSize {
            width: num_heads + 2 * num_kv_heads,
            height: l,
            depth: b,
        },
        MTLSize {
            width: tg_size,
            height: 1,
            depth: 1,
        },
    );

    Ok(Tensor::from_storage(
        Storage::Metal(MetalStorage::new(q_buf, dev.clone(), q_elems, dtype)),
        Shape::from_dims(&[b, num_heads, l, head_dim]),
        BackpropOp::none(),
        false,
    ))
}

/// Bandwidth-optimal `M=1` GEMV on Metal (`BF16`/`F16`/`F32`, `K % 4 == 0`).
/// Computes `xs @ weight.T (+ bias)` where `xs` has 1 row (`[..., K]`) and `weight` is `[N, K]`.
pub fn fused_gemv_vec4(xs: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    let dtype = xs.dtype();
    let suffix = dtype_suffix(dtype)
        .ok_or_else(|| candle_core::Error::Msg(format!("unsupported Metal gemv dtype {dtype:?}")))?;
    let (n, k) = weight.dims2()?;
    if k % 4 != 0 {
        candle_core::bail!("fused_gemv_vec4 requires K % 4 == 0, got {k}");
    }
    let xs_dims = xs.dims();
    if xs.elem_count() != k {
        candle_core::bail!("fused_gemv_vec4 requires M == 1 (elem_count={k}), got {}", xs.elem_count());
    }

    let xs = xs.contiguous()?;
    let weight = weight.contiguous()?;
    let bias_c = match bias {
        Some(b) => Some(if b.dtype() != dtype {
            b.to_dtype(dtype)?.contiguous()?
        } else {
            b.contiguous()?
        }),
        None => None,
    };

    let (xs_s, xs_l) = xs.storage_and_layout();
    let (w_s, w_l) = weight.storage_and_layout();
    let (xs_m, w_m) = match (&*xs_s, &*w_s) {
        (Storage::Metal(a), Storage::Metal(b)) => (a, b),
        _ => candle_core::bail!("fused_gemv_vec4 requires Metal tensors"),
    };

    let dev = xs_m.device();
    let out_buf = dev.new_buffer(n, dtype, "t5gemma2_gemv_out")?;
    let pipeline = get_pipeline(dev, &format!("gemv_vec4_{suffix}"))?;

    let elem_bytes = dtype.size_in_bytes();
    let params = GemvParams {
        n: n as u32,
        k4: (k / 4) as u32,
        has_bias: if bias_c.is_some() { 1 } else { 0 },
    };

    let encoder = dev.command_encoder()?;
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_buffer(0, Some(xs_m.buffer()), xs_l.start_offset() * elem_bytes);
    encoder.set_buffer(1, Some(w_m.buffer()), w_l.start_offset() * elem_bytes);
    if let Some(ref b) = bias_c {
        let (b_s, b_l) = b.storage_and_layout();
        let b_m = match &*b_s {
            Storage::Metal(m) => m,
            _ => candle_core::bail!("fused_gemv_vec4 bias must be Metal"),
        };
        encoder.set_buffer(2, Some(b_m.buffer()), b_l.start_offset() * elem_bytes);
    } else {
        // Bind xs as a valid dummy buffer when has_bias == 0.
        encoder.set_buffer(2, Some(xs_m.buffer()), 0);
    }
    encoder.set_buffer(3, Some(&out_buf), 0);
    encoder.set_bytes(4, &params);

    let num_tgs = (n + 3) / 4;
    encoder.dispatch_thread_groups(
        MTLSize {
            width: num_tgs,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 128, // 4 simdgroups x 32 lanes
            height: 1,
            depth: 1,
        },
    );

    let mut out_dims = xs_dims.to_vec();
    *out_dims.last_mut().unwrap() = n;
    Ok(Tensor::from_storage(
        Storage::Metal(MetalStorage::new(out_buf, dev.clone(), n, dtype)),
        Shape::from_dims(&out_dims),
        BackpropOp::none(),
        false,
    ))
}

/// 2-stage parallel argmax over the last dimension of `[B, V]` (or `[..., V]`) directly on
/// `BF16`/`F16`/`F32` without casting logits to `F32`. Returns `U32` tensor of shape `[rows]`.
pub fn fused_argmax_last_dim(xs: &Tensor) -> Result<Tensor> {
    let dtype = xs.dtype();
    let suffix = dtype_suffix(dtype)
        .ok_or_else(|| candle_core::Error::Msg(format!("unsupported Metal argmax dtype {dtype:?}")))?;
    let xs = xs.contiguous()?;
    let dims = xs.dims();
    let v = *dims
        .last()
        .ok_or_else(|| candle_core::Error::Msg("argmax expects rank >= 1".into()))?;
    let rows = xs.elem_count() / v.max(1);

    let (xs_s, xs_l) = xs.storage_and_layout();
    let xs_m = match &*xs_s {
        Storage::Metal(m) => m,
        _ => candle_core::bail!("fused_argmax_last_dim requires a Metal tensor"),
    };
    let dev = xs_m.device();

    let num_blocks = if v >= 16384 {
        64usize
    } else if v >= 1024 {
        16usize
    } else {
        1usize
    };
    let tg1 = 256usize;
    let tg2 = num_blocks.next_power_of_two().clamp(32, 256);

    let block_vals = dev.new_buffer(rows * num_blocks, DType::F32, "t5gemma2_argmax_bvals")?;
    let block_idxs = dev.new_buffer(rows * num_blocks, DType::U32, "t5gemma2_argmax_bidxs")?;
    let out_idx = dev.new_buffer(rows, DType::U32, "t5gemma2_argmax_out")?;

    let p1 = get_pipeline(dev, &format!("argmax_stage1_{suffix}"))?;
    let p2 = get_pipeline(dev, "argmax_stage2")?;

    let params = ArgmaxParams {
        v: v as u32,
        num_blocks: num_blocks as u32,
    };
    let elem_bytes = dtype.size_in_bytes();

    {
        let encoder = dev.command_encoder()?;
        encoder.set_compute_pipeline_state(&p1);
        encoder.set_buffer(0, Some(xs_m.buffer()), xs_l.start_offset() * elem_bytes);
        encoder.set_buffer(1, Some(&block_vals), 0);
        encoder.set_buffer(2, Some(&block_idxs), 0);
        encoder.set_bytes(3, &params);
        encoder.dispatch_thread_groups(
            MTLSize {
                width: num_blocks,
                height: rows,
                depth: 1,
            },
            MTLSize {
                width: tg1,
                height: 1,
                depth: 1,
            },
        );
    }

    let nb_u32 = num_blocks as u32;
    {
        let encoder = dev.command_encoder()?;
        encoder.set_compute_pipeline_state(&p2);
        encoder.set_buffer(0, Some(&block_vals), 0);
        encoder.set_buffer(1, Some(&block_idxs), 0);
        encoder.set_buffer(2, Some(&out_idx), 0);
        encoder.set_bytes(3, &nb_u32);
        encoder.dispatch_thread_groups(
            MTLSize {
                width: rows,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg2,
                height: 1,
                depth: 1,
            },
        );
    }

    Ok(Tensor::from_storage(
        Storage::Metal(MetalStorage::new(out_idx, dev.clone(), rows, DType::U32)),
        Shape::from_dims(&[rows]),
        BackpropOp::none(),
        false,
    ))
}
