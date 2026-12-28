# T5Gemma 2 (270M-270M) SymPy v3 — Evaluation Summary

- **Checkpoint:** `convoicon/t5_gemma2_270m_270m_sympy` (`69a05761`, pulled to `checkpoints/t5_gemma2_270m_270m_sympy_69a05761/`, 1.61 GB safetensors; **702.5 MB** text-only BF16 on Metal)
- **Training:** Full fine-tuning (BF16, 3 epochs, 801 steps, 8,515 train / 461 val rows, `lr=5e-5`, best `eval_loss=0.490` at step 483 / epoch 1.81, final `train_loss=0.394`)
- **Benchmark:** `data/benchmark_v3.jsonl` (**592 rows**: 490 mechanical across 8 code tasks + 102 tool-grounded text tasks; includes 30 multi-part tasks `mp_be_00000..00029`)
- **Inference Engine:** Rust `t5gemma2-bench` on Apple Silicon Metal (BF16, `--no-vision`, `--few-shot 0`, `--max-input-tokens 768`, `--max-new-tokens 512`)
- **Reports:** `results/v3_bench592_eval_full_report.json`, `results/v3_bench592_timing_metal_bf16.json`, `results/v3_pipeline_eval_report.json`

---

## 1. Headline Metrics (592 Zero-Shot Tasks from `benchmark_v3.jsonl` vs. v2)

| Metric | v2 (`cd7b9012`, n=200) | v3 (`69a05761`, n=592) | Delta |
|---|---:|---:|---:|
| **Spoken / Chat Sanity Suite (EN + VI)** | 6 / 6 (100.0%) | **6 / 6 (100.0%)** *(via `prompts.py`)* | 0.0 pp *(bare text: 0/6)* |
| **Multi-Part Math (`mp_be_*`, 30 tasks)** | — | **30 / 30 (100.0%)** | New (16/16 solve, 14/14 verify) |
| **AST Syntax Valid** (mechanical) | 144 / 160 (90.0%) | **479 / 490 (97.8%)** | **+7.8 pp** |
| **SymPy Execution Valid** (mechanical) | 116 / 160 (72.5%) | **374 / 490 (76.3%)** | **+3.8 pp** |
| **Caret (`^`) Misuse Errors** | 0 / 160 (0.0%) | **0 / 490 (0.0%)** | 0.0 pp |
| **Mechanical Pass** (8 code tasks) | 62 / 160 (38.8%) | **216 / 490 (44.1%)** *(core excl. mp: 40.4%)* | **+5.3 pp** |
| **LLM-Judge Pass** (`qwen3.8-flash`, 2 text tasks) | 0 / 40 (0.0%) | **2 / 102 (2.0%)** | +2.0 pp |
| **Overall Pass** (all 10 tasks) | 62 / 200 (31.0%) | **218 / 592 (36.8%)** | **+5.8 pp** |
| **EN / VI Pass (Gap)** | 36.0% / 26.0% (10.0 pp) | **38.4% / 35.3% (3.1 pp)** | **−6.9 pp gap** |
| **Decode Speed (Metal BF16)** | 24.8 tok/s · TTFT 202.9 ms | **41.1 tok/s mean · TTFT 88.7 ms** | **+66% speed · −56% TTFT** |

### Breakdown by Task Type

| Task | v2 Pass | v3 Pass (All 592) | v3 Core (Excl. 30 Multi-Part) | Syntax OK | Exec OK | Delta (All vs v2) |
|---|---:|---:|---:|---:|---:|---:|
| `sympy_solve` | 66.7% (16/24) | **72.4% (55/76)** | 65.0% (39/60) | 75/76 | 65/76 | **+5.7 pp** |
| `sympy_verify_solution` | 30.0% (6/20) | **56.8% (42/74)** | **46.7% (28/60)** | 73/74 | 61/74 | **+26.8 pp** |
| `sympy_translate` | 55.0% (11/20) | **56.7% (34/60)** | 56.7% (34/60) | 60/60 | 53/60 | **+1.7 pp** |
| `sympy_prove_identity` | 36.8% (7/19) | **50.8% (30/59)** | **50.8% (30/59)** | 58/59 | 47/59 | **+14.0 pp** |
| `sympy_latex_to_sympy` | 47.4% (9/19) | **42.4% (25/59)** | 42.4% (25/59) | 57/59 | 52/59 | −5.0 pp |
| `sympy_fix` | 40.0% (8/20) | **35.6% (21/59)** | 35.6% (21/59) | 57/59 | 42/59 | −4.4 pp |
| `sympy_verify_step` | 15.8% (3/19) | **9.3% (4/43)** | 9.3% (4/43) | 41/43 | 18/43 | −6.5 pp |
| `sympy_word_problem` | 10.5% (2/19) | **8.3% (5/60)** | 8.3% (5/60) | 58/60 | 36/60 | −2.2 pp |
| `sympy_to_math_solution` *(LLM judge)* | 0.0% (0/21) | **2.3% (1/43)** | 2.3% (1/43) | — | — | +2.3 pp |
| `sympy_explain` *(LLM judge)* | 0.0% (0/19) | **1.7% (1/59)** | 1.7% (1/59) | — | — | +1.7 pp |

### Breakdown by Level, Complexity & Weak Topics (v2 → v3)

| Slice | v2 | v3 |
|---|---:|---:|
| **Level:** `k12_middle` / `k12_high` / `university` | 34.4% · 32.8% · 26.1% | **44.4% · 35.8% · 29.0%** |
| **Complexity:** `L1` / `L2` / `L3` / `L4` | 39.3% · 33.3% · 22.6% · 18.8% | **43.1% · 40.2% · 30.2% · 22.4%** |
| **Top Skills:** `compute_symbolic` / `parametric_reasoning` / `geometric_algebraization` | 78.6% · — · 60.0% | **85.2%** (46/54) · **66.7%** (2/3) · **60.0%** (3/5) |
| **Weak Topics Targeted:** `uni_ode` / `k12_plane_geometry` / `uni_linear_algebra` | 6.2% · 12.5% · 15.0% | **21.7%** (10/46) · **29.6%** (8/27) · **26.5%** (13/49) |

---

## 2. Clean Single-Shot vs. Closed-Loop Pipeline Benchmark (`eval_pipeline.py`)

Evaluated **80 stratified mechanical tasks** (10 per task from `benchmark_v3.jsonl`, `max_input_len=768`, `max_new_tokens=512`, `--include-error-in-repair`, PyTorch MPS BF16; report: `results/v3_pipeline_eval_report.json`):

| Metric (80 mechanical tasks) | v2 Single-Shot → Pipeline | v3 Single-Shot → Pipeline | Delta (v3 vs v2) |
|---|---:|---:|---:|
| **AST Syntax Valid** | 76/80 (95.0%) → 76/80 (95.0%) | **78/80 (97.5%) → 78/80 (97.5%)** | +2.5 pp |
| **SymPy Exec OK** | 58/80 (72.5%) → 58/80 (72.5%) | **64/80 (80.0%) → 66/80 (82.5%)** | **+7.5 pp (+10.0 pp pipe)** |
| **Pass@1 → Pipeline Pass** | 29/80 (36.2%) → 29/80 (36.2%) | **36/80 (45.0%) → 36/80 (45.0%)** | **+8.8 pp** |
| **Runtime Crashes Recovered** | 0 / 22 (0.0%) | **2 / 16 (12.5%)** *(0 GT pass)* | Fewer crashes + first exec recoveries |

Per-task Pass@1 on the 80-task slice: `sympy_translate` **90%** (9/10), `sympy_solve` **70%** (7/10), `sympy_latex_to_sympy` **60%** (6/10), `sympy_verify_solution` **60%** (6/10), `sympy_prove_identity` **40%** (4/10), `sympy_word_problem` **30%** (3/10), `sympy_fix` **10%** (1/10), `sympy_verify_step` **0%** (0/10).

---

## 3. Key Findings & Takeaways

1. **Major wins from v3 upgrades:**
   - **768-token context + targeted data worked:** `sympy_verify_solution` surged **+26.8 pp** (**56.8%** all / **46.7%** core) and `sympy_prove_identity` surged **+14.0 pp** (**50.8%**).
   - **Code hygiene is near-ceiling for 270M:** **97.8%** AST syntax valid (479/490), **76.3%** SymPy execution valid (80.0% on the 80-task slice), **0** caret errors.
   - **Multi-part math (`mp_be_*`) nailed 30 / 30 (100.0%)**, and **EN/VI parity improved dramatically** (gap shrank from 10.0 pp to **3.1 pp**).
   - **Weak topics (`uni_ode`, `k12_plane_geometry`, `uni_linear_algebra`)** all jumped 2–3.5× over v2.
2. **Remaining bottlenecks (architectural limits of a 270M encoder-decoder):**
   - **Prose explanation tasks (`sympy_explain` 1.7%, `sympy_to_math_solution` 2.3%) still fail even with `Computed Result:` grounded in the prompt.** Inspection shows the 270M model still hallucinates nonsensical intermediate algebra in prose (e.g., citing Newton-Leibniz for a linear ratio equation). Recommendation: **drop prose tutoring from the 270M model** and delegate explanation to a larger LLM or deterministic SymPy step formatter.
   - **Monolithic `sympy_verify_step` (9.3%) and one-shot `sympy_word_problem` (8.3%)** remain low; they should be run via **composed multi-call pipelines** (per-step check / `word_to_equations` → `sympy_translate`) rather than single-shot code generation.
   - **Serving wrapper requirement:** Because v3 unified prompts via `scripts/prompts.py`, raw unwrapped queries without a SymPy instruction (`"75 chia 3 bằng mấy"`) now output prose (`0/6`), whereas wrapping with `build_prompt('sympy_solve', lang, {'problem': q}, use_header=False|True)` passes **6/6 (100%)**.
   - **Slight overfitting after epoch 1.81:** `eval_loss` bottomed at **0.490** (step 483, epoch 1.81) and drifted up to **0.522** by epoch 3.0 while `train_loss` fell to `0.142`. For v4, save/load `load_best_model_at_end=True` or stop at ~2 epochs.
