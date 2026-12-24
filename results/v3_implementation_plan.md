# v3 Implementation Plan — Task Decomposition, Data & Eval Upgrades

Grounded in the v2 evaluation and deep-dive audit (`results/v2_evaluation_summary.md`), the core finding is **task design, not just data volume**: a 270M encoder-decoder excels at **atomic symbolic translation** (`sympy_solve` **80%**, `sympy_translate` **70%**, `sympy_latex_to_sympy` **60%**, spoken/chat sanity **100%**, AST syntax **95%**), but fails when asked to write bespoke multi-step verification programs or do algebra in its weights.

---

## 1. Architectural Shift: Compose Complex Tasks Instead of Monolithic Programs

| Task | v2 (Monolithic — Failed) | v3 (Composed Atomic Pipeline) | Target Files |
|---|---|---|---|
| **`sympy_verify_solution`** | Model writes a bespoke verification script from a long prompt (19.8% truncated at 512 tokens) | **Step 1:** Model solves problem (`sympy_solve`) → **Step 2:** SymPy executes `sol` → **Step 3:** Extract/translate student final answer (`sympy_translate`) → **Step 4:** SymPy compares `sol == student_ans` | `scripts/eval_pipeline.py`, `scripts/taxonomy.py` |
| **`sympy_verify_step`** | Model writes a 200-token script checking 4 steps at once (71/103 targets collapsed to `if/else 0|k`, model only outputs `0` or `1`) | **Per-step loop:** Translate each step $k$ to a SymPy expression/equation → SymPy checks transition `step[k-1] -> step[k]` → return first failing index `k` (or `0`) | `scripts/eval_pipeline.py`, `scripts/generate_deepseek_data.py` |
| **`sympy_prove_identity`** | Model writes bespoke proof script (often miscopies claim, 1/12 pass) | **Step 1:** Translate `lhs` and `rhs` (and domain assumptions) into SymPy expressions → **Step 2:** SymPy runs `simplify(lhs - rhs) == 0` / `trigsimp` / random numeric counterexample check | `scripts/eval_pipeline.py`, `scripts/generate_deepseek_data.py` |
| **`sympy_word_problem`** | One-shot story → code (gold targets skipped modeling; 1/12 pass) | **Two-stage:** Stage 1 extracts variables & equations in clean math text (`word_to_equations`) → Stage 2 translates equations to SymPy (`sympy_translate`, already 70%) | `scripts/taxonomy.py`, `scripts/generate_deepseek_data.py`, `scripts/eval_pipeline.py` |
| **`sympy_to_math_solution` & `sympy_explain`** | Prompt gave `sympy_code` only; model hallucinated algebra in its weights (0/40) | **Tool-grounded:** Runtime executes SymPy first and passes **`Computed result:` / `Kết quả tính được:`** into the prompt *(already wired in `generate_deepseek_data.py`, `backtranslate_to_natural.py`, `refine_dataset.py`)* | `scripts/upgrade_v2_to_v3_prompts.py` *(new)* |
| **`sympy_fix`** | 78% programmatic 1-token swaps (`wrong_deriv_order`, `sign_flip`); 0/22 recovered on real model crashes | **Self-failure harvesting:** Collect the model's actual failing outputs (`NameError`, `SyntaxError`, `TypeError`, undefined vars, self-references) + exact SymPy tracebacks → pair with gold fixes | `scripts/harvest_fix_pairs.py` *(new)* |

---

## 2. Phased Implementation Checklist

### Phase A — Zero-Cost Upgrade & Prompt-Length Hygiene (Day 1, ~30 min)
1. **Fix 512-token prompt truncation** (currently truncates **19.8%** of `sympy_verify_solution`, **14.6%** of `sympy_verify_step`, and **10.3%** of `sympy_translate`, cutting off the end of student solutions):
   - Bump `MAX_INPUT_LEN` from `512` → **`768`** in:
     - `notebooks/train_t5gemma2.ipynb`
     - `scripts/train_t5gemma2.py`
     - `scripts/eval_hf_checkpoint.py`, `scripts/eval_pipeline.py`
     - `crates/t5gemma2-bench/src/main.rs` (`--max-input-tokens 768`)
   - Enforce `--check-token-len --max-input-len 768 --max-target-len 512` in `scripts/merge_and_split.py` so zero training/eval rows are silently truncated.
2. **Build `scripts/upgrade_v2_to_v3_prompts.py`** (0 API cost, ~15s):
   - Re-executes `sympy_code` on all existing `sympy_to_math_solution` and `sympy_explain` rows in `train_v2.jsonl`, `val_v2.jsonl`, and `benchmark_v2.jsonl` to inject `Computed result:` / `Kết quả tính được:`.
   - Drops any `verify_step` rows with hardcoded/collapsed `0|k` logic or missing step labels.

### Phase B — Test Composed Pipelines on the Current v2 Checkpoint (Day 1, ~1 hr)
Before generating any new data, validate the **composition hypothesis** directly on the existing checkpoint (`cd7b9012`):
1. Extend `scripts/eval_pipeline.py` with `--mode composed`:
   - `verify_solution` via `sympy_solve` + SymPy comparison against student answer
   - `prove_identity` via `lhs/rhs` translation + SymPy `simplify` / numeric counterexample
   - `verify_step` via per-step translation + SymPy transition check
2. Run on **50 rows per task** from `benchmark_v2.jsonl` and record the exact delta vs. monolithic single-shot.

### Phase C — Self-Failure Harvesting for `sympy_fix` (Day 2, ~1–2 hr)
1. **Build `scripts/harvest_fix_pairs.py`:**
   - Run the v2 checkpoint over `data/train_v2.jsonl` (or a 2,500-row slice) to collect **real model failures** (`NameError`, `SyntaxError`, `TypeError`, missing imports, self-referencing equations like `area_eq = Eq(..., area_eq.subs(...))`).
   - Pair each `(problem, model_broken_code, actual_sympy_traceback)` with the verified gold `sympy_code` from that row.
   - Rebalance `sympy_fix` training data: **50% real harvested model failures (with tracebacks)** + **50% LLM/programmatic semantic bugs** (reducing programmatic 1-token template dominance from 78% → ≤25%).

### Phase D — Targeted Data Generation & Rebalancing (Day 2–3)
1. **Add `--topics` flag** to `scripts/generate_deepseek_data.py` and add **`word_to_equations`** (Step 1 of two-stage word problems, where the gold target explicitly writes out variables + equations instead of skipping to a pre-simplified quadratic).
2. **Generate ~2,500 targeted rows** (60% K-12 / 40% Uni, 55% VI / 45% EN):
   - `+800` `word_to_equations` + `sympy_word_problem` (explicit modeling steps, no skipped algebra)
   - `+600` atomic single-step verification (`sympy_verify_step_atomic`: check one transition `Step k-1 -> Step k`)
   - `+600` weak topics (`uni_ode`, `uni_linear_algebra`, `k12_plane_geometry`, `k12_analytic_geom_2d_3d`)
   - `+500` tool-grounded `sympy_explain` & `sympy_to_math_solution` (concise targets ≤384 tokens)
3. **Triage refine (`refine_dataset.py --triage`) + group-safe merge (`merge_and_split.py`)** into `train_v3.jsonl` (~10k rows), `val_v3.jsonl` (600 rows), `benchmark_v3.jsonl` (600 rows) with `--check-token-len` enforced.

### Phase E — Evaluation & Checkpoint Hygiene (Ongoing)
1. **Immutable checkpoint folders:** Pull each HF commit into `checkpoints/<repo>_<sha8>/` (never overwrite in-place so stale `train_summary.json` from v1 can never mix with v2 weights).
2. **Provenance in every eval report:** Record `checkpoint_sha`, `max_input_len`, `max_new_tokens`, and `eval_mode` in `eval_multitask.py` and `eval_pipeline.py` JSON outputs.
3. **Minimum sample size:** Benchmark at least **50 rows per task** (500+ total) before drawing conclusions on per-task deltas.

---

## 3. Success Criteria for v3
- **Core atomic tasks (`solve`, `translate`, `latex_to_sympy`):** maintain ≥70–85% mechanical pass, ≥95% AST syntax, 0 caret errors.
- **Composed `verify_solution` & `prove_identity`:** lift from 10–30% → **≥60–75%**.
- **Two-stage `word_problem`:** lift from 10% → **≥45–60%**.
- **Traceback-trained `sympy_fix` closed-loop repair:** recover **≥30–50%** of runtime/syntax failures (up from 0/22).
- **Tool-grounded `sympy_to_math_solution` & `sympy_explain`:** lift from 0% → **≥65–80%** on LLM judge.
