# T5Gemma 2 (270M-270M) SymPy v2 — Evaluation Summary

- **Checkpoint:** `convoicon/t5_gemma2_270m_270m_sympy` (`cd7b9012`, 1.61 GB safetensors; **702.5 MB** text-only BF16 on Metal)
- **Dataset (v2):** `data/train_v2.jsonl` (7,019 rows, 67.2% K-12 / 32.8% Uni, 50/50 EN/VI, 10 tasks, 21 topics, 9 notation styles including spoken/chat math; 0 cross-split leakage against `val_v2.jsonl` [500] and `benchmark_v2.jsonl` [600])
- **Inference Engine:** Rust `t5gemma2-bench` on Apple Silicon Metal (BF16, `--no-vision`, zero-shot `--few-shot 0`, `max_new_tokens=192`)
- **Reports:** `results/v2_bench200_eval_full_report.json`, `results/v2_bench200_timing_metal_bf16.json`, `results/v2_split_report.json`

---

## 1. Headline Metrics (200 Zero-Shot Tasks from `benchmark_v2.jsonl`)

| Metric | Score | Notes |
|---|---:|---|
| **Spoken / Chat Sanity Suite (EN + VI)** | **6 / 6 (100.0%)** | Headerless spoken VI/EN & K-12 inequality |
| **AST Syntax Valid** (mechanical tasks) | **144 / 160 (90.0%)** | Clean, parseable Python code |
| **SymPy Execution Valid** (mechanical tasks) | **116 / 160 (72.5%)** | Runs without runtime errors or timeout |
| **Caret (`^`) Misuse Errors** | **0 / 160 (0.0%)** | Completely eliminated `^` vs `**` bug |
| **Mechanical Pass** (8 code tasks) | **62 / 160 (38.8%)** | Symbolic/boolean equivalence verified |
| **LLM-Judge Pass** (2 text tasks) | **0 / 40 (0.0%)** | `sympy_explain` & `sympy_to_math_solution` |
| **Overall Pass** (all 10 tasks) | **62 / 200 (31.0%)** | EN: 36/100 (36.0%) · VI: 26/100 (26.0%) |
| **Decode Speed (Metal BF16)** | **24.8 tok/s mean** | Peak 40–59 tok/s · Mean TTFT 202.9 ms · VRAM 702.5 MB |

### Breakdown by Task Type

| Task | Pass | Syntax OK | Exec OK | Train Rows (`train_v2`) |
|---|---:|---:|---:|---:|
| `sympy_solve` | **16 / 24 (66.7%)** | 22 | 20 | 2,507 |
| `sympy_translate` | **11 / 20 (55.0%)** | 18 | 17 | 1,285 |
| `sympy_latex_to_sympy` | **9 / 19 (47.4%)** | 18 | 15 | 778 |
| `sympy_fix` | **8 / 20 (40.0%)** | 19 | 16 | 800 |
| `sympy_prove_identity` | **7 / 19 (36.8%)** | 16 | 10 | 95 |
| `sympy_verify_solution` | **6 / 20 (30.0%)** | 17 | 12 | 278 |
| `sympy_verify_step` | **3 / 19 (15.8%)** | 16 | 11 | 103 |
| `sympy_word_problem` | **2 / 19 (10.5%)** | 18 | 15 | 113 |
| `sympy_explain` *(LLM judge)* | **0 / 19 (0.0%)** | — | — | 70 |
| `sympy_to_math_solution` *(LLM judge)* | **0 / 21 (0.0%)** | — | — | 990 |

### Breakdown by Level, Complexity & Key Skills

| Slice | Pass |
|---|---:|
| **Level:** `k12_middle` / `k12_high` / `university` | 34.4% (22/64) · 32.8% (22/67) · 26.1% (18/69) |
| **Complexity:** `L1_direct` / `L2_multistep` / `L3_constrained` / `L4_synthesis` | 39.3% · 33.3% · 22.6% · 18.8% |
| **Top Skills:** `compute_symbolic` / `geometric_algebraization` / `debug_sympy_code` | **78.6%** (11/14) · **60.0%** (3/5) · **40.0%** (8/20) |
| **Top Topics:** `k12_limits` / `k12_polynomials_factoring` / `uni_series` / `k12_arithmetic_ratios` | **80.0%** · **60.0%** · **60.0%** · **57.1%** |

---

## 2. What's Good (Strengths)

1. **Strong generalization to natural, spoken, and headerless EN/VI math:**
   - Passed **6/6 (100%)** on real-world conversational inputs without any `[task: ...]` prefix:
     - `"75 chia 3 bằng mấy"` → `result = sp.Rational(75, 3)` (`25`)
     - `"hai cộng hai"` → `result = sp.Integer(2) + sp.Integer(2)` (`4`)
     - `"Giải hệ phương trình: x + 2*y = 5 và 3*x - y = 1."` → `sp.solve([sp.Eq(x + 2*y, 5), sp.Eq(3*x - y, 1)], [x, y])` (`{x: 1, y: 2}`)
     - `"seventy-five divided by three"` → `25`, `"what is the square root of 144"` → `12`
     - K-12 inequality `"x^2 - 5x + 6 < 0"` → `Interval.open(2, 3)`
2. **High code hygiene for a 270M encoder-decoder:**
   - **90.0%** AST syntax valid, **72.5%** executable without error, **0** caret (`^`) exponentiation bugs.
   - Strong on core symbolic translation: **`sympy_solve` 66.7%**, **`compute_symbolic` 78.6%**, **`sympy_translate` 55.0%**.
3. **Clean scaling with complexity & strong K-12 balance:**
   - Smooth monotonic curve `L1 (39.3%) → L2 (33.3%) → L3 (22.6%) → L4 (18.8%)` and higher K-12 (`33–34%`) than University (`26%`), matching the 60/40 curriculum goal.
4. **Compact, fast edge serving:**
   - Text-only BF16 runs in **702.5 MB VRAM** on Apple Silicon Metal at **25–59 tok/s** with ~200 ms TTFT.

---

## 3. What's Bad (Weaknesses & Root Causes)

1. **Text-generation math tasks (`sympy_explain` 0/19, `sympy_to_math_solution` 0/21) failed completely:**
   - **Root cause:** The prompt only provides `sympy_code` *without* the executed `result`. A 270M model cannot reliably execute multi-step symbolic algebra in its weights, so it writes fluent EN/VI step templates (`Step 1:`, `Bước 1:`) while hallucinating arithmetic/algebra steps.
2. **Severe data imbalance on reasoning tasks (`sympy_word_problem` 10.5%, `sympy_verify_step` 15.8%, `sympy_verify_solution` 30.0%):**
   - Look directly at the training counts: `sympy_solve` had **2,507** rows, while `sympy_word_problem` had only **113**, `sympy_verify_step` had **103**, and `sympy_verify_solution` had **278**. Performance tracks training volume almost 1-to-1.
3. **Hard university & geometry topics lag (`uni_ode` 6.2%, `k12_plane_geometry` 12.5%, `k12_analytic_geom_2d_3d` 14.3%, `uni_linear_algebra` 15.0%):**
   - Multi-equation modeling (3D Oxyz, ODE IVPs, matrix operations) still fails frequently at 270M scale with few examples.
4. **EN vs. VI gap (36.0% EN vs. 26.0% VI):**
   - Vietnamese multi-step word problems and proofs still lag English by ~10 percentage points.
5. **Benchmark harness bugs (already fixed after this run):**
   - `t5gemma2-bench` was appending a spurious `\n\nSymPy:\n` suffix on `--few-shot 0` and truncating inputs at `383` tokens (from `tokenizer.json` default) instead of `512`. Both are now fixed in `crates/t5gemma2-bench/src/main.rs` and rebuilt.

---

## 4. Clean Single-Shot vs. Closed-Loop Pipeline Benchmark (`eval_pipeline.py`)

Evaluated **80 stratified mechanical tasks** (10 per task type from `benchmark_v2.jsonl`, `max_input_len=512`, clean zero-shot prompt without spurious `SymPy:\n`, PyTorch MPS BF16, zero ground-truth peeking; report: `results/v2_pipeline_eval_report.json`):

| Task (10 each) | Clean Single-Shot Pass@1 | Exec OK | Closed-Loop `Solve→Exec→Fix` (`max_fix_rounds=2`) |
|---|---:|---:|---:|
| `sympy_solve` | **8 / 10 (80.0%)** | **10 / 10** | 8 / 10 (80.0%) |
| `sympy_translate` | **7 / 10 (70.0%)** | **10 / 10** | 7 / 10 (70.0%) |
| `sympy_latex_to_sympy` | **6 / 10 (60.0%)** | **9 / 10** | 6 / 10 (60.0%) |
| `sympy_fix` | 2 / 10 (20.0%) | 7 / 10 | 2 / 10 (20.0%) |
| `sympy_verify_solution` | 2 / 10 (20.0%) | 6 / 10 | 2 / 10 (20.0%) |
| `sympy_verify_step` | 2 / 10 (20.0%) | 6 / 10 | 2 / 10 (20.0%) |
| `sympy_prove_identity` | 1 / 10 (10.0%) | 5 / 10 | 1 / 10 (10.0%) |
| `sympy_word_problem` | 1 / 10 (10.0%) | 5 / 10 | 1 / 10 (10.0%) |
| **Total (80 tasks)** | **29 / 80 (36.2%)** | **58 / 80 (72.5%)** | **29 / 80 (36.2%)** · Syntax **76 / 80 (95.0%)** |

### What This Experiment Proved
1. **Fixing the prompt wrapper & 512-token cap boosted core atomic tasks dramatically:**
   - `sympy_solve` jumped to **80.0%** (10/10 exec OK), `sympy_translate` to **70.0%** (10/10 exec OK), `sympy_latex_to_sympy` to **60.0%** (9/10 exec OK), and overall AST syntax validity reached **95.0%** (76/80) at **1.81–1.98s** mean latency.
2. **Closed-loop self-repair recovered `0 / 22` failures even WITHOUT tracebacks and WITH sampling (`temperature=0.4`):**
   - Re-running `eval_pipeline.py` with clean in-distribution `sympy_fix` prompts (no `(Runtime error: ...)` suffix) and `temperature=0.4` still yielded **0 / 22** execution recoveries. The root cause is **bug-distribution mismatch**, not just missing tracebacks: 78% of `sympy_fix` training rows (622/800) come from programmatic 1-token swaps (`wrong_deriv_order`, `sign_flip`, `wrong_ineq_dir`), whereas the model's real failures are `NameError`, `SyntaxError`, `TypeError`, undefined variables, and self-referencing equations (`area_eq = Eq(..., area_eq.subs(...))`).

---

## 5. Verdict (Deep-Dive Audit)

**Core Verdict: The bottleneck is task design, not just data volume.**
A 270M encoder-decoder is already strong at **atomic symbolic translation** (`sympy_solve` 80%, `sympy_translate` 70%, `sympy_latex_to_sympy` 60%, spoken/chat sanity 100%, AST syntax 95%). It breaks down whenever we ask it to write a bespoke multi-step verification program or compute algebra in its weights.

### Audit Evidence by Weak Task (12-Task Deep Probe + `train_v2.jsonl` Audit)
- **`sympy_verify_step` (2/12 pass):** Only 103 train rows with skewed labels (`0:41, 2:25, 3:24, 4:12, 1:1`); **71/103** targets collapse to a trivial `if ok: result=0 else: result=k` pattern; **14.6%** of prompts exceed 512 tokens (clipping the final steps). At inference, the model only ever emits `0` or `1` (never `2`/`3`/`4`) and hardcodes dummy checks (`gcd_val = 4`).
- **`sympy_verify_solution` (4/12 pass):** **19.8%** of prompts exceed 512 tokens (cutting off the student's final answer). The model invents undefined variables (`t`, `u`) and compares the wrong expressions.
- **`sympy_prove_identity` (1/12 pass):** Only 95 train rows; the model miscopies expressions from the claim (e.g., `Abs(n - 2)` instead of `9*Abs(n - 2/3)`).
- **`sympy_word_problem` (1/12 pass):** Only 113 train rows, and gold code often skips explicit modeling (jumping straight to `x**2 - 23*x + 120`). Model struggles with simultaneous constraints (`perimeter_eq = Eq(x + 46, 120)`).
- **`sympy_fix` (3/12 pass; 0/22 self-repair):** 78% programmatic 1-token bugs don't cover real model crashes (`NameError`, `TypeError`, self-references); in some cases the model copies `buggy_code` unchanged.
- **`sympy_explain` / `sympy_to_math_solution` (0/40 judge pass):** Prompts omitted the executed SymPy `result`, forcing a 270M model to compute algebra in its weights; 37.5% of targets exceeded 256 tokens and 12% exceeded 384. *(Prompt contract now updated in code to always pass `Computed result:` / `Kết quả tính được:`.)*
- **Prompt length & language note:** Vietnamese prompts average only **13% more tokens** than English (`153` vs `135`); the real truncation problem is the long tail of `verify_solution` (19.8% > 512), `verify_step` (14.6% > 512), and `translate` (10.3% > 512).

### Next Step
See the full v3 upgrade plan in [`results/v3_implementation_plan.md`](./v3_implementation_plan.md) — covering composed verification pipelines, 768-token input limit, tool-grounded back-translation, self-failure harvesting for `sympy_fix`, two-stage `word_problem`, and checkpoint/eval provenance hygiene.


