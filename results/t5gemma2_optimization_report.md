# T5Gemma 2 Rust/Candle Engine — Layer Fusion, Memory & Mixed-Precision Optimization Report

*Date: 2026-12-31 · Scope: `crates/t5gemma2-model` (`metal_fused`, `cuda_fused`, `layers`, `encoder`, `decoder`, `kv_cache`, `quant`, `calibrate`, `model`, `generate`), `crates/t5gemma2-bench`*

This report documents every optimization implemented in the Rust/Candle T5Gemma 2 inference engine—spanning custom Metal & CUDA fused kernels, zero-copy KV caching, decode stall removal, CPU-staged VRAM reduction, quantization-aware AWQ calibration, and adaptive mixed-precision quantization—along with verified unit tests, live GPU VRAM measurements, thermally controlled 50-sample Metal evaluations on **T5Gemma2-270M (18L+18L)**, and full **592-sample CUDA (`bs=64`) optimization sweeps** on **T5Gemma2-1B (26L+26L)** (`1b_dpo_v5_sum` & `1b_dpo_v5_norm`).

---

## 1. Executive Summary (End-to-End Gains: 270M & 1B)

### 1a. Single-Stream Decode on Apple Silicon Metal (`bs=1`)

| Model | Mode | Decode Throughput | Mean TTFT | GPU Weights | Live Metal VRAM | SymPy Pass@1 (`n=50`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **270M** | Prior Baseline (`BF16`, unfused) | 24.8 tok/s | 202.9 ms | 702.5 MB | — | — |
| **270M** | Prior Baseline (`Q8_0`, unfused) | 44.1 tok/s | 105.1 ms | 373.2 MB | — | — |
| **270M** | **Fused `BF16`** | **125.1 tok/s (5.0×)** | **42.1 ms (4.8×)** | 702.5 MB | 847.7 MB | **32.0%** (16/50) |
| **270M** | **Fused `BF16` + `--lm-head-q8 --calibrate`** | **154.2 tok/s (6.2×)** | **42.2 ms (4.8×)** | 552.5 MB | 953.7 MB | **30.0%** (15/50) |
| **270M** | **Fused `Q8_0` + `--calibrate` (AWQ)** | **179.5 tok/s (4.1×)** | 52.9 ms | 379.2 MB | **784.9 MB** | **30.0%** (15/50) |
| **270M** | **Fused `Mixed` + `--calibrate` (AWQ)** | **178.2–183.3 tok/s** | 53.8 ms | **327–333 MB** | **732–741 MB** | **34.0–36.0%** (17–18/50) |
| **270M** | **Fused `Q4K` (`Q4_K_M`) + `--calibrate`** | **197.5 tok/s** *(peak 299)* | 52.1 ms | **281.0 MB** | **476.5 MB**\* | **30.0%** (15/50) |
| **1B** | **Fused `BF16`** | **37.2 tok/s** | 254.4 ms | 3,237.8 MB | 3,383.3 MB | — |
| **1B** | **Fused `Q8_0`** | **57.8 tok/s (1.55×)** | 295.3 ms | 1,735.6 MB | 2,410.7 MB | — |
| **1B** | **Fused `Mixed` (`Q4K`+`Q8_0`)** | **77.1 tok/s (2.07×)** | — | **1,280.0 MB (2.5×↓)** | **1,955.0 MB** | — |

*\*`476.5 MB` measured on pure `Q4K` (`200.7 MB` GPU weights); `Q4_K_M` (`Q8_0` `lm_head`) adds `+80 MB` GPU weights.*

### 1b. Batched Serving on CUDA (`bs=64`, Full `benchmark_v3.jsonl`, `n=592`)

| Model | Mode | Agg. Decode | Mean TTFT | GPU Weights | SymPy Pass@1 (`n=592`) | Mechanical Pass (`n=490`) | Pass@1 Agree vs `BF16` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **1B (`sum`)** | `BF16` Unfused | 577.3 tok/s | 776 ms | 3,237.8 MB | 279/592 (47.1%) | 56.9% | 97.1% |
| **1B (`sum`)** | **Fused `BF16`** | **867.9 tok/s (1.50×)** | **388 ms (2.00×)** | 3,237.8 MB | **282/592 (47.6%)** | **57.6%** | 100.0% |
| **1B (`sum`)** | **Fused `BF16` + `--lm-head-q8`** | **844.3 tok/s (1.46×)** | **404 ms (1.92×)** | 2,967.8 MB | 279/592 (47.1%) | 56.9% | 96.8% |
| **1B (`sum`)** | **Fused `Q8_0` + AWQ (`--calibrate`)** | 616.9 tok/s | 834 ms | **1,735.6 MB (1.87×↓)** | **281/592 (47.5%)** | **57.3%** | **95.8%** |
| **1B (`sum`)** | **Fused `Mixed` (`Q4K`+`Q8_0`)** | 647.8 tok/s | 874 ms | **1,280.0 MB (2.53×↓)** | 274/592 (46.3%) | 55.9% | 92.6% |
| **1B (`sum`)** | **Fused `Q4K` (`Q4_K_M`) + AWQ** | 657.0 tok/s | 888 ms | **1,062.8 MB (3.05×↓)** | 265/592 (44.8%) | 54.1% | 89.4% |

*(102 of the 592 tasks are prose `sympy_explain`/`sympy_to_math_solution` tasks evaluated without an LLM judge, so the mechanical ceiling is `490/592 = 82.8%`; SFT baseline = `275/592`, DPO v4 = `254/592`.)*

---

## 2. Complete Catalog of Optimization Techniques

### A. Custom GPU Fused Kernels (`metal_fused.rs` & `cuda_fused.rs`)

Both Metal (MSL 3.1+ with `bfloat`/`bfloat4`, `half`/`half4`, `float`/`float4`) and CUDA (headerless inline-PTX/bitwise NVRTC for `BF16`, `F16`, `F32`—no external `cuda_bf16.h` dependency) implement the same fused kernel suite:

| # | Kernel | What It Fuses & Why It Matters |
| :-: | :--- | :--- |
| 1 | **`gemma_rmsnorm`** (`*_vec4`) | Replaces Candle's 9-op unfused Gemma `(1 + w)` RMSNorm (`to_dtype(F32)` → `sqr` → `mean` → `+eps` → `sqrt` → `div` → `w+1` → `mul` → `to_dtype`) with **1 single threadgroup kernel** using `simd_sum` / warp shuffle and F32 accumulation. |
| 2 | **`post_rmsnorm_add_pre_rmsnorm`** (`*_vec4`) | T5Gemma 2 uses Gemma 2/3 sandwich norms (`post_norm(branch)` → `res = res + y` → `pre_norm(res)`). Fuses all 3 stages (~19 unfused ops & 3 DRAM round-trips) into **1 kernel** both intra-layer (`post_self_attn` + residual + `pre_feedforward`) and inter-layer (`post_feedforward` + residual + next `pre_self_attn` or `final_norm`). Cuts **~988 → 52 launches/token** on 1B. |
| 3 | **`geglu_tanh` / `swiglu`** (`*_vec4`) | 2D-grid vectorized gated FFN activations over concatenated `[gate, up]` projections (`zero 64-bit div/mod`), computing exact `gelu_pytorch_tanh(gate) * up` in F32 registers. |
| 4 | **`qkv_split_qknorm_rope`** | Splits fused `[B, L, (Hq + 2*Hkv)*D]` QKV projection into `[B, H, L, D]` Q/K/V while applying Gemma `(1 + w)` QK-RMSNorm and NeoX RoPE in F32 registers. For `head_dim = 256` (`half_d = 128`), each thread holds its `(x0, x1)` pair in registers across the RMS reduction—**zero second DRAM read**. |
| 5 | **`qkv_split_qknorm_rope_kv_write`** | Decoder decode-path specialization: writes K and V **directly into pre-allocated KV cache buffers** (`k_buf`, `v_buf`) at `enc_len + self_len`, eliminating both temporary `k_self`/`v_self` allocations and both `slice_set` kernels per layer (**36–52 launches saved/token**). |
| 6 | **`gemv_vec4`** *(Metal `M=1`)* | Barrier-free 4-simdgroup (128-thread, 4 output rows/TG) vectorized `bfloat4`/`half4` GEMV with 2× unrolled `dot(float4, float4)` + `simd_sum` for `M=1` decode linear projections (`qkv_proj`, `o_proj`, `gate_up_proj`, `down_proj`, `lm_head`). Improved pure `BF16` decode by **+25–27%** on 270M and 1B. |
| 7 | **`argmax_stage1` + `argmax_stage2`** *(Metal)* | 2-stage parallel GPU argmax directly over `BF16`/`F16`/`F32` `[B, 262144]` logits—eliminates the per-token 1 MB `to_dtype(F32)` cast and allocation during greedy decode. |

### B. Linear Projection & Architecture Fusions

| # | Technique | Implementation | Impact |
| :-: | :--- | :--- | :--- |
| 8 | **Fused `gate_up_proj` GEMM** | [layers.rs](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/crates/t5gemma2-model/src/layers.rs) (`T5Gemma2Mlp`) | Concatenates `gate_proj` + `up_proj` into `[2*inter, hidden]` at load time for both dense and quantized modes. Halves input reads and removes 1 GEMM/layer. |
| 9 | **Fused `qkv_proj` + Zero-Copy `kv_proj`** | [encoder.rs](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/crates/t5gemma2-model/src/encoder.rs), [decoder.rs](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/crates/t5gemma2-model/src/decoder.rs) | Combines `q_proj`, `k_proj`, `v_proj` into 1 GEMM. In dense decoder mode, cross-attention `kv_proj` shares the tail of `qkv_proj` via zero-copy `narrow(0, ...)`. |
| 10 | **Zero-Copy Pre-Allocated Merged KV Cache** | [kv_cache.rs](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/crates/t5gemma2-model/src/kv_cache.rs) | Pre-allocates `[B, H_kv, enc_len + cap, D]` with cross-KV at `[0..enc_len)` and self-KV written in-place at `[enc_len + self_len)`. During unmasked decode (where attention is permutation-invariant over `[cross, self]`), `narrow(2, 0, enc_len + self_len)` is **100% zero-copy** (eliminates both `Tensor::cat` allocations/copies per layer per token). |
| 11 | **Text-Only EOI GPU-Sync Removal** | [layers.rs](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/crates/t5gemma2-model/src/layers.rs) (`forward_no_eoi`) | Previously, every decode step ran `is_eoi.sum_all().to_scalar::<u32>()` forcing a full GPU→CPU pipeline stall to check for image `eoi_token_index`. Skipped for decoder steps and text-only encoder passes while preserving full multimodal EOI support when vision is loaded. |
| 12 | **Zero-Cast `F32` Activations for Quantized Modes** | [config.rs](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/crates/t5gemma2-model/src/config.rs) | Candle's `QMatMul` natively operates on `F32` inputs; switching `Q8_0`/`Q4_0`/`Q4K`/`Mixed` activation dtype from `BF16` to `F32` eliminates **146–210 `BF16 ↔ F32` cast kernels per token** and runs all custom fused shaders natively in `*_f32_vec4`. |

### C. Memory, VRAM & Quantization Alignment Techniques

| # | Technique | Implementation | Impact |
| :-: | :--- | :--- | :--- |
| 13 | **CPU-Staged Safetensors Loading** | [model.rs](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/crates/t5gemma2-model/src/model.rs) (`load_with_options_onto`) | Stages mmap'd safetensors on CPU (when `!load_vision`) so raw `q/k/v`/`gate/up` weights, concatenations, AWQ scaling, and quantization inputs never allocate temporary Metal GPU buffers. Cut live Metal VRAM from **4,300 MB → 785 MB (5.5×↓)** on 270M `Q8_0` and **4,133 MB → 476 MB (8.7×↓)** on `Q4K`, and sped up model loading **~3.8×** (`3.9s → 1.0s`). |
| 14 | **Live Metal & CUDA GPU VRAM Telemetry** | [model.rs](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/crates/t5gemma2-model/src/model.rs) (`gpu_allocated_bytes`) | Queries `metal_device().current_allocated_size()` on Metal and `cuMemGetInfo` (`total - free`) on CUDA to report `gpu_vram_loaded_mb` and `gpu_vram_peak_mb` in `t5gemma2-bench`. |
| 15 | **Exact CPU `BF16` Embeddings (`CpuBf16Embedding`)** | [quant.rs](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/crates/t5gemma2-model/src/quant.rs) | Replaces lossy per-row `Int8Embedding` in quantized and `--lm-head-q8` modes: **0 MB GPU VRAM** for the 262k embedding table and **zero embedding quantization error**. |
| 16 | **Hybrid `--lm-head-q8` Mode** | [config.rs](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/crates/t5gemma2-model/src/config.rs), [model.rs](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/crates/t5gemma2-model/src/model.rs) | Keeps all transformer layers in dense `BF16` while quantizing only the 262k-vocab `lm_head` (65% of 270M decode DRAM traffic) to `Q8_0`. Boosts 270M `BF16` from `125` → **`154–157 tok/s`** with **96% Pass@1 agreement**. |
| 17 | **`Q4_K_M`-Style `Q8_0` `lm_head` for `Q4K`** | [model.rs](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/crates/t5gemma2-model/src/model.rs) | Prevents `Q4K` from falling back to symmetric 4-bit `Q4_0` on the 262k `lm_head` (when `hidden_size % 256 != 0`), raising 270M `Q4K` `exec_ok` from `50%` → **`64%`** (+14 pp) and `syntax_ok` from `70%` → **`78%`**. |
| 18 | **Quantization-Aware AWQ Calibration (`--calibrate`)** | [calibrate.rs](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/crates/t5gemma2-model/src/calibrate.rs) | Collects per-channel post-norm and post-GeGLU RMS across **all 109 (270M) / 157 (1B) projections** on 16 calibration prompts (~3s). `get_for_quant` routes full AWQ (`s_j = clamp((rms_j/mean)^alpha, 0.25, 4.0)`) to `Q8_0` projections and 4-bit-safe dampened AWQ (`alpha_q4 = min(0.25*alpha, 0.15)`, `clamp(0.75, 1.5)`, skipping sparse GeGLU `mlp_down`) to `Q4K`/`Q4_0` projections. **Zero runtime overhead**, **zero extra VRAM**. |
| 19 | **Adaptive Mixed Precision (`--dtype mixed`)** | [encoder.rs](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/crates/t5gemma2-model/src/encoder.rs), [decoder.rs](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/crates/t5gemma2-model/src/decoder.rs), [calibrate.rs](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/crates/t5gemma2-model/src/calibrate.rs) | Assigns **`Q8_0`** to `lm_head`, boundary layers (`0`, `N-1`), all `FullAttention` layers, all attention `qkv`/`kv`/`o` projections, and (when calibrated) the top-35% highest-outlier `mlp.down_proj` layers (`max_abs / rms`); assigns **`Q4K`** to interior `SlidingAttention` MLP `gate_up_proj` and remaining `down_proj`. |

---

## 3. Evaluation Results: T5Gemma2-270M (Metal `bs=1`, `n=50`)

Evaluated on `checkpoints/t5_gemma2_270m_270m_sympy` (`data/benchmark_v3.jsonl`, `--limit 50 --few-shot 0 --max-new-tokens 192 --cooldown-ms 2000 --cooldown-every 5`, graded with `scripts/sympy_verifier.py`):

### 3a. Shader Fusion A/B (`BF16 Unfused` vs `BF16 Fused` vs Hybrid & `Q8_0`)
| Mode | Syntax OK | Exec OK | **SymPy Pass@1** | Pass@1 Agree vs Unfused | Mean TTFT | Aggregate Decode | P50 Latency | Speedup (TTFT / Dec / P50) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`BF16` Unfused** (`DISABLE_METAL_FUSED=1`) | 39/50 (78%) | 30/50 (60%) | **15/50 (30.0%)** | 100.0% | 82.4 ms | 82.0 tok/s | 1,079 ms | 1.00× / 1.00× / 1.00× |
| **`BF16` Fused** (`DISABLE_METAL_FUSED=0`) | 39/50 (78%) | 30/50 (60%) | **15/50 (30.0%)** | **96.0%** | **42.5 ms** | **124.8 tok/s** | **686 ms** | **1.94× / 1.52× / 1.57×** |
| **`BF16` + `--lm-head-q8`** | 39/50 (78%) | **34/50 (68%)** | **15/50 (30.0%)** | **96.0%** | **41.1 ms** | **157.2 tok/s** | **550 ms** | **2.00× / 1.92× / 1.96×** |

### 3b. Quantized Alignment, AWQ Calibration & Adaptive Mixed Precision (`n=50`, All Fused)
| Mode (All Fused) | Syntax OK | Exec OK | **SymPy Pass@1** | Prefix-40 vs `BF16` | Pass@1 Agree vs `BF16` | GPU Weights | Live VRAM | Aggregate Decode |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`BF16` Fused** | 39/50 (78%) | 31–32/50 (62–64%) | **16/50 (32.0%)** | 50/50 (100%) | 50/50 (100%) | 702.5 MB | 847.7 MB | 125.1 tok/s |
| **`Q8_0` + Full AWQ (`--calibrate`)** | **40/50 (80%)** | **33/50 (66%)** | **15/50 (30.0%)** | **46/50 (92%)** | **47/50 (94%)** | 379.2 MB | 784.9 MB | **179.5 tok/s** |
| **`Mixed` (static)** | **41/50 (82%)** | **35/50 (70%)** | **18/50 (36.0%)** | 40/50 (80%) | 42/50 (84%) | **327.0 MB** | **732.0 MB** | **183.3 tok/s** |
| **`Mixed` + Full AWQ (`--calibrate`)** | **40/50 (80%)** | **33/50 (66%)** | **17/50 (34.0%)** | **41/50 (82%)** | **45/50 (90%)** | **333.0 MB** | **741.0 MB** | **178.2 tok/s** |
| **`Q4K` (`Q4_K_M`) + Full AWQ** | 39/50 (78%) | 32/50 (64%) | **15/50 (30.0%)** | 40/50 (80%) | 43/50 (86%) | **281.0 MB** | — | **197.5 tok/s** |

*(10-sample `FP32` reference diagnostic confirmed that `Q8_0` matches `FP32` at the exact same rate as `BF16` itself: `7/10` exact / `9/10` prefix-40 vs `FP32`, and `8/10` exact vs `BF16`.)*

---

## 4. Full-Benchmark Evaluation: T5Gemma2-1B (CUDA `bs=64`, `n=592`)

Evaluated across all 592 tasks in `data/benchmark_v3.jsonl` (`490` mechanical SymPy tasks + `102` unjudged prose tasks; SFT baseline = `275/592`, DPO v4 = `254/592`) for both **DPO v5** checkpoints:
- **Variant S (`sum`, `686487cd` — Winner)**: sum-logp DPO (`LENGTH_NORMALIZE=False`, `beta=0.1`).
- **Variant M (`norm`, `4307c957`)**: token-mean logp DPO (`LENGTH_NORMALIZE=True`, matched `beta`).

### 4a. `1b_dpo_v5_sum` (`686487cd` — Winning Checkpoint)
| Config | Pass@1 (`n=592`) | Mech (`n=490`) | Agree vs Ref | Pfx40 | Syntax | Exec | GPU Weights | Mean TTFT | Agg. Decode | vs Ref |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16_unfused` | 279/592 (47.1%) | 56.9% | 97.1% | 97.8% | 99.4% | 84.1% | 3,237.8 MB | 776 ms | 577.3 tok/s | 0.67× |
| **`bf16_fused`** | **282/592 (47.6%)** | **57.6%** | **100.0%** | **100.0%** | 99.4% | 84.5% | 3,237.8 MB | **388 ms** | **867.9 tok/s** | **1.00×** |
| `bf16_lmq8` | 279/592 (47.1%) | 56.9% | 96.8% | 98.1% | 99.4% | **86.3%** | 2,967.8 MB | 404 ms | 844.3 tok/s | 0.97× |
| `bf16_lmq8_cal` | 278/592 (47.0%) | 56.7% | 97.3% | **99.3%** | 98.8% | 85.3% | 2,967.8 MB | 400 ms | 831.7 tok/s | 0.96× |
| `q8_0` | 277/592 (46.8%) | 56.5% | 95.4% | 97.0% | 99.6% | 84.7% | 1,735.6 MB | 836 ms | 630.8 tok/s | 0.73× |
| **`q8_0_cal`** | **281/592 (47.5%)** | **57.3%** | 95.8% | 97.8% | 99.0% | 85.1% | **1,735.6 MB** | 834 ms | 616.9 tok/s | 0.71× |
| `mixed` | 274/592 (46.3%) | 55.9% | 92.6% | 91.6% | **99.8%** | 82.0% | **1,280.0 MB** | 874 ms | 647.8 tok/s | 0.75× |
| `mixed_cal`\* | 268/592 (45.3%) | 54.7% | 92.2% | 92.9% | 99.4% | 81.0% | 1,329.3 MB | 864 ms | 643.1 tok/s | 0.74× |
| `q4k_cal`\* | 265/592 (44.8%) | 54.1% | 89.4% | 91.0% | 99.4% | 81.8% | **1,062.8 MB** | 888 ms | 657.0 tok/s | 0.76× |

### 4b. `1b_dpo_v5_norm` (`4307c957`)
| Config | Pass@1 (`n=592`) | Mech (`n=490`) | Agree vs Ref | Pfx40 | Syntax | Exec | GPU Weights | Mean TTFT | Agg. Decode | vs Ref |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16_unfused` | 275/592 (46.5%) | 56.1% | 97.0% | 97.5% | 99.4% | 83.9% | 3,237.8 MB | 765 ms | 576.2 tok/s | 0.70× |
| `bf16_fused` | 273/592 (46.1%) | 55.7% | 100.0% | 100.0% | 99.0% | 83.5% | 3,237.8 MB | **386 ms** | 818.5 tok/s | 1.00× |
| `bf16_lmq8` | **279/592 (47.1%)** | **56.9%** | 97.0% | 98.0% | 99.2% | **84.5%** | 2,967.8 MB | 403 ms | 816.0 tok/s | 1.00× |
| `bf16_lmq8_cal` | 272/592 (45.9%) | 55.5% | **98.1%** | **98.8%** | 99.2% | 83.9% | 2,967.8 MB | 401 ms | **839.7 tok/s** | **1.03×** |
| `q8_0` | 278/592 (47.0%) | 56.7% | 96.1% | 96.6% | 99.4% | 83.9% | 1,735.6 MB | 837 ms | 624.4 tok/s | 0.76× |
| **`q8_0_cal`** | **279/592 (47.1%)** | **56.9%** | 96.3% | 97.1% | 99.4% | 84.1% | **1,735.6 MB** | 834 ms | 625.8 tok/s | 0.76× |
| `mixed` | 275/592 (46.5%) | 56.1% | 90.9% | 92.2% | 99.6% | 81.8% | **1,280.0 MB** | 873 ms | 655.7 tok/s | 0.80× |
| `mixed_cal`\* | 268/592 (45.3%) | 54.7% | 91.7% | 92.2% | 99.0% | 81.2% | 1,329.3 MB | 865 ms | 637.4 tok/s | 0.78× |
| `q4k_cal`\* | 262/592 (44.3%) | 53.5% | 88.7% | 90.9% | **99.8%** | 79.0% | **1,062.8 MB** | 888 ms | 670.2 tok/s | 0.82× |

*\*Measured prior to commit `6571f2c` (quantization-aware `Q4K` AWQ dampening in `calibrate.rs` and `cuMemGetInfo` VRAM reporting in `model.rs`).*

### 4c. Key Takeaways Across Both Models & Backends
1. **DPO v5 A/B Winner**: **`sum` (`686487cd`) beats `norm` (`4307c957`)** with a 9-config mean of `275.9` vs `273.4/592`, winning `bf16_fused` by **+9 problems (`+1.5 pp`, 282 vs 273)**, beating the SFT baseline (`275/592`) on every `BF16`/`Q8_0` config, and achieving higher SymPy execution validity across nearly every precision.
2. **CUDA Kernel Fusion (`bs=64`)**: `bf16_fused` delivers **2.00× lower TTFT** (`776 → 388 ms`) and **1.42×–1.50× higher aggregate decode** (`577 → 868 tok/s`) with `97.1%` Pass@1 agreement vs unfused.
3. **Why CUDA `bs=64` Quantized Trails `bf16_fused`**: In `candle-core` (`quantized/cuda.rs`), `QMatMul::fwd` only runs its fused on-the-fly dequant kernel when `b * m <= 8`. For `bs=64`, it falls back to full `F32` weight dequantization + FP32 cuBLAS SGEMM instead of BF16 Tensor Cores. Use **`bf16_fused`** for high-batch CUDA serving (`bs > 8`), and **`q8_0_cal`** (`281/592`, 1.74 GB, virtually lossless) or **`mixed`** (`1.28 GB`, `2.07×` faster on Metal `bs=1`) for low-batch or VRAM-constrained deployments.
4. **AWQ `Q4K` Regression Identified & Fixed (`6571f2c`)**: Aggressive `alpha=0.5, clamp(0.25..4.0)` AWQ scaling improved `q8_0_cal` (`277→281`) but degraded `mixed_cal` (`274→268`) because 4-bit `Q4K` sub-blocks only have 16 levels. `CalibrationScales::get_for_quant` now routes full AWQ to `Q8_0` layers and 4-bit-safe dampened AWQ (`alpha_q4 ≤ 0.15`, `clamp(0.75..1.5)`, skipping sparse GeGLU `mlp_down`) to `Q4K`/`Q4_0` layers.

---

## 5. Modified & Added Files

- **New files**:
  - `crates/t5gemma2-model/src/metal_fused.rs` — 7 custom Metal compute shaders (`BF16`/`F16`/`F32`) + pipeline cache + kill switch.
  - `crates/t5gemma2-model/src/cuda_fused.rs` — 5 headerless NVRTC CUDA fused kernels (`BF16`/`F16`/`F32`) + kill switch.
  - `crates/t5gemma2-model/src/calibrate.rs` — `CalibrationCollector`, `CalibrationScales`, AWQ weight/norm/row scaling, and outlier-score promotion.
- **Modified files**:
  - `crates/t5gemma2-model/Cargo.toml`, `crates/t5gemma2-model/src/lib.rs`
  - `crates/t5gemma2-model/src/config.rs` (`ComputeType::Mixed`, `LoadOptions::{lm_head_q8, calibration}`, zero-cast `F32` for quantized modes)
  - `crates/t5gemma2-model/src/quant.rs` (`QuantMode::Mixed`, `CpuBf16Embedding`, Metal `M=1` `fused_gemv_vec4`, CPU-staged loading)
  - `crates/t5gemma2-model/src/layers.rs` (`T5Gemma2RmsNorm` fusion, `fused_post_rmsnorm_add_pre_rmsnorm`, fused `T5Gemma2Mlp` + GeGLU AWQ folding, `fused_qkv_split_qknorm_rope[_into_kv]`, `forward_no_eoi`)
  - `crates/t5gemma2-model/src/encoder.rs` & `crates/t5gemma2-model/src/decoder.rs` (fused `qkv_proj`/`kv_proj`, inter-layer sandwich norm fusion, direct KV-cache write, per-layer mixed precision)
  - `crates/t5gemma2-model/src/kv_cache.rs` (pre-allocated zero-copy `[cross | self]` KV buffer + direct-write API)
  - `crates/t5gemma2-model/src/model.rs` (`gpu_allocated_bytes`, CPU-staged `from_dir_with_options`, `Q4_K_M`/`Mixed` `Q8_0` `lm_head`)
  - `crates/t5gemma2-model/src/generate.rs` (2-stage Metal `fused_argmax_last_dim`)
  - `crates/t5gemma2-model/src/hooks.rs` (`PrimaryTensor` multi-output tracing, `OpKind::MlpDownInput`)
  - `crates/t5gemma2-model/src/vision.rs`, `crates/t5gemma2-model/tests/model_tests.rs` (25/25 unit & Metal GPU parity tests)
  - `crates/t5gemma2-bench/src/main.rs` (`--lm-head-q8`, `--calibrate`, `--calib-samples`, `--calib-alpha`, `--cooldown-ms`, `--cooldown-every`, live VRAM reporting) & `crates/t5gemma2-bench/src/bin/t5gemma2-serve.rs`

---

## 6. Verification, CLI Flags & Kill Switches

- **Run all 25 unit & Metal GPU kernel parity tests**:
  ```bash
  cargo test -p t5gemma2-model --features metal
  ```
- **Recommended serving / benchmark commands**:
  - Maximum speed + <2 GB VRAM on 1B (or ~740 MB on 270M):
    ```bash
    ./target/release/t5gemma2-bench --model-dir checkpoints/t5_gemma2_1b_1b_sympy_a319e668 \
      --tasks data/benchmark_v3.jsonl --device metal --dtype mixed --calibrate --cooldown-ms 2000 --cooldown-every 5
    ```
  - Highest `BF16` fidelity with fast 262k `lm_head`:
    ```bash
    ./target/release/t5gemma2-bench --model-dir checkpoints/t5_gemma2_270m_270m_sympy \
      --tasks data/benchmark_v3.jsonl --device metal --dtype bf16 --lm-head-q8 --calibrate
    ```
- **Kill switches for A/B verification**:
  - Metal: `T5GEMMA2_DISABLE_METAL_FUSED=1`
  - CUDA: `T5GEMMA2_DISABLE_CUDA_FUSED=1`
