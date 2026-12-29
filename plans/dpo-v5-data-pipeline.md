# Data v5 Plan — End-to-End Verifiable DPO Data Pipeline

## 1. Goal & Design Principle

Replace post-hoc filtering with a **4-stage, verifiable-by-construction pipeline** where every stage enforces an explicit verification contract (**deterministic code oracle**, **behavioral check**, and/or **independent LLM judge**) and attaches a full provenance/audit trail to every emitted row.

No unverified prompt, broken gold, hardcoded shortcut, or preference inversion should ever reach `dpo_v5_train.jsonl`.

```mermaid
flowchart LR
    S1["Stage 1: Verifiable Seed Creation<br/>Tier A: Programmatic Oracle<br/>Tier B: LLM + Blind Solver + Judge"] --> S2["Stage 2: On-Policy Rollouts<br/>Rust t5gemma2-bench (K=8)"]
    S2 --> S3["Stage 3: Dual Candidate Verification<br/>3A: Code + Behavioral Checks<br/>3B: Semantic Fidelity Judge"]
    S3 --> S4["Stage 4: Contrastive Pair Builder<br/>Near-Miss Math Contrasts +<br/>Length & Task Balance"]
    S4 --> S5["Stage 5: Audit Artifact<br/>dpo_v5_audit.json + 100-pair check"]
```

---

## 2. Existing Bugs to Fix Immediately

All 6 bugs below were verified directly in the codebase and v4 data ([dpo-data-quality-review.md](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/plans/dpo-data-quality-review.md)):

| # | Location | Bug | Fix |
|---|---|---|---|
| B1 | `notebooks/train_t5gemma2_1b_dpo_sum.ipynb` & `norm.ipynb` | `NLL_WEIGHT = 0.15` claimed to match `067e0908`, but `checkpoints/t5_gemma2_1b_1b_sympy_dpo_067e0908/dpo_train_summary.json` actually used `nll_weight: 0.1`. | Set `NLL_WEIGHT = 0.1` in both notebooks so Variant S is an exact control for `067e0908`. |
| B2 | `scripts/sympy_verifier.py` | `check_verify_solution_uses_sympy` missed trivial `sp.Eq(var, <literal>)` hardcoding (row 5: `eq = sp.Eq(v, 20); sols = sp.solve(eq, v); result = valid_vs[0]`) and was only enabled on 3 of 8 tasks (`verify_solution`, `prove_identity`, `verify_step`). | Add AST check rejecting trivial `Eq(symbol, literal)`-only solves & apply general anti-shortcut / non-triviality checks to all 8 mechanical code tasks. |
| B3 | `scripts/generate_dpo_seed_prompts.py` | `DEFAULT_TRAIN_TASK_WEIGHTS` heavily overweighted `word_problem` (`2.8`) and `verify_step` (`2.8`) while starving `solve` (`0.3`), and `--llm-word-ratio 0.40` forced 40% of LLM seeds into `word_problem`. | Rebalance `DEFAULT_TRAIN_TASK_WEIGHTS` toward `benchmark_v3` shares (`solve`, `latex_to_sympy`, `fix`, `verify_solution` up; `word_problem` & `verify_step` down) and lower `--llm-word-ratio` default to `0.15`. |
| B4 | `notebooks/generate_dpo_data_1b.ipynb` (Cell 7 & Cell 17) | `ALLOW_GOLD_RESCUE = True` rescued unverified LLM-authored golds (`llm_unseen_*`), injecting preference inversions (rows 962, 1055, 1297, 1298). | Restrict `gold_rescue` strictly to deterministic programmatic/verified oracle sources (`GOLD_RESCUE_ALLOWED_SOURCES`); drop 0/K-pass LLM seeds unless dual-verified. |
| B5 | `notebooks/generate_dpo_data_1b.ipynb` (Cell 17) | `clean_passes.sort(key=lambda c: (..., len(c["text"])))` picked the **shortest** passing rollout, creating a 59% shorter-chosen length bias (`273.2` vs `296.7` chars) and favoring terse shortcuts. | Rank passing rollouts by symbolic SymPy quality + median/length-balanced length (not shortest-first). |
| B6 | `notebooks/generate_dpo_data_1b.ipynb` (Cell 17) | Reject loop iterated `("math_wrong", "runtime_error", "anti_shortcut", "syntax_or_caret")` picking 1 per category, forcing `runtime_error` crashes up to 38.5% and ranking crashes *ahead* of `anti_shortcut`. | Prioritize `math_wrong` (highest similarity to `chosen` = near-miss contrast) and `anti_shortcut` ahead of `runtime_error`, and enforce a hard global cap (`MAX_RUNTIME_ERROR_SHARE = 0.20`). |

---

## 3. Stage-by-Stage Verifiable Architecture (Data v5)

### Stage 1: Verifiable Seed Creation (`scripts/generate_dpo_seed_prompts.py`)

Every seed enters `seed_prompts_dpo_v5.jsonl` with a verified provenance contract:

- **Tier A — Programmatic Oracle Seeds (`seed_tier = "programmatic_oracle"`)**
  - Expand `FRESH_PROGRAMMATIC_COUNT` (e.g. 1,500–2,000) covering all 8 mechanical tasks, especially starved `sympy_solve`, `sympy_latex_to_sympy`, `sympy_fix`, and `sympy_verify_solution`.
  - Each seed emits `(id, prompt, gold_target, expected_repr, eval_mode, task_type, lang, seed_tier, param_spec)`.
  - **Verification at birth:**
    1. Execute `gold_target` in `sympy_verifier.py` with `require_sympy_verify=True` -> must `PASS`.
    2. For `sympy_fix`, `buggy_code` must `DEFINITE_FAIL`.
    3. Zero-leakage check against `val_v4_sympy.jsonl`, `benchmark_v3.jsonl`, `benchmark_v4_hard_open.jsonl`.

- **Tier B — LLM-Authored Unseen Seeds (`seed_tier = "llm_dual_verified"`)**
  - **Step 1 (Author):** Generator LLM produces `(prompt, gold_code)` — always executable SymPy.
  - **Step 2 (Code Execution):** Execute `gold_code` in `sympy_verifier.py` -> extract `expected_repr_author`.
  - **Step 3 (Independent Blind Solver + Well-Posedness Judge):**
    - A second independent call receives **only `prompt`** (never sees `gold_code` or `expected_repr_author`).
    - Returns JSON: `{ "well_posed": bool, "issues": str, "sympy_code": str }`.
    - Execute `sympy_code` in `sympy_verifier.py` -> extract `expected_repr_blind`.
  - **Admission Gate:** Admit the seed **only if**:
    1. `well_posed == True`
    2. Both `gold_code` and `blind_solver_code` pass `sympy_verifier.py` (clean AST, no shortcuts)
    3. `expected_repr_author ≡ expected_repr_blind` symbolically under `eval_mode`.
  - **Result:** Kills ill-posed prompts (row 1298), undefined operations (row 1183), and mis-parsed golds (rows 962, 1297) **before rollouts ever run**.

- **Upfront Task Budget (aligned to `benchmark_v3` mechanical tasks)**

| Task | `benchmark_v3` mechanical share | Target v5 pair share |
|---|---|---|
| `sympy_solve` | 15.5% (76/490) | 14–16% |
| `sympy_verify_solution` | 15.1% (74/490) | 14–16% |
| `sympy_word_problem` | 12.2% (60/490) | 12–14% |
| `sympy_translate` | 12.2% (60/490) | 12–14% |
| `sympy_latex_to_sympy` | 12.0% (59/490) | 11–13% |
| `sympy_prove_identity` | 12.0% (59/490) | 11–13% |
| `sympy_fix` | 12.0% (59/490) | 11–13% |
| `sympy_verify_step` | 8.8% (43/490) | 8–10% |

*(Note: `sympy_to_math_solution` (43) and `sympy_explain` (59) are natural-language tasks graded 0/102 by the mechanical runner; they belong on a separate SFT + LLM-judge track, not SymPy-verifier DPO.)*

---

### Stage 2: On-Policy Rollout Generation (Rust `t5gemma2-bench`)

- Generate `K = 8` rollouts (1 greedy + 7 sampled, `temp=0.75, top_p=0.95`) per verified Stage-1 seed.
- Carry forward `seed_tier`, `task_type`, `expected_repr`, `gold_target` on every prompt record.

---

### Stage 3: Dual Candidate Verification (Code + Behavioral + Judge)

Every rollout receives a structured verification record instead of a bare `PASS/FAIL`:

- **Layer 3A — Code & Behavioral Verification (`scripts/sympy_verifier.py`)**
  1. **Syntax & Hygiene:** Valid Python AST, no `^` exponent, no bare float division traps, no timeouts.
  2. **Symbolic Equivalence:** `result ≡ expected_repr` under `eval_mode`.
  3. **General Anti-Shortcut & Dataflow Check (all 8 code tasks):**
     - Reject hardcoded literal `result`, trivial `sp.Eq(sym, <literal>)` solves (row 5), tautological comparisons (`x == x`), commutative self-subtractions (`A*B - B*A`), hardcoded `stepN_valid = True` flags, and uncompared `bool(sp.simplify(...))`.
     - Require backward dataflow from `result` to depend on non-trivial SymPy computation.
  4. **Counterfactual Flip Test (boolean tasks: `verify_solution`, `verify_step`, `prove_identity`):**
     - For passing candidates on boolean tasks, mutate the claimed constant/expression in the AST (e.g., `+ 999999` on numeric claim or negate claimed expression) and re-execute.
     - If the boolean output does **not** flip (`True -> True`), demote to `DEFINITE_FAIL` (`anti_shortcut:counterfactual_invariant`). One general check eliminates all tautologies without enumerating patterns.

- **Layer 3B — Semantic Fidelity Judge (integrated into Stage 3 scoring)**
  - Runs on candidates that pass Layer 3A whose AST skeleton differs from the seed's verified `gold_target` (exact AST matches to verified gold skip the judge automatically).
  - Prompt input: `(prompt, candidate_code, expected_repr)`.
  - Structured JSON output:
    ```json
    {
      "models_prompt_faithfully": true,
      "no_shortcut_or_hardcode": true,
      "verdict": "VALID_PASS",
      "reason": "short explanation"
    }
    ```
  - Candidates with `verdict == "FALSE_PASS"` (e.g., inverted ODE coincidentally returning `0`, or proving the wrong identity) are **reclassified as `anti_shortcut` negatives** instead of `chosen`!

---

### Stage 4: Principled Contrastive Pair Builder (`notebooks/generate_dpo_data_1b.ipynb`)

1. **Eligible `chosen`:**
   - Only `VALID_PASS` on-policy rollouts, OR verified `gold_target` strictly from `seed_tier in {"programmatic_oracle", "llm_dual_verified"}` (never unverified single-pass LLM golds), capped at `MAX_OFF_POLICY_FRACTION = 0.10`.
   - **Quality ranking (not shortest-first):** Among `VALID_PASS` rollouts, score by symbolic SymPy cleanliness (`sp.Rational`, symbolic `solve`/`simplify`/`Matrix`/`diff`/`integrate`, no fragile bare indexing) and prefer candidates whose length is closest to the prompt's median rollout length.
2. **Near-miss `rejected` selection:**
   - **Priority 1:** Clean-executing `math_wrong` with **highest token/AST Jaccard similarity** to `chosen` (maximizes shared prefix so DPO gradient concentrates on the exact math decision).
   - **Priority 2:** `anti_shortcut` / `FALSE_PASS` (teaches the model *not* to reward-hack).
   - **Priority 3:** `runtime_error` / `syntax_or_caret`, subject to global cap `MAX_RUNTIME_ERROR_SHARE = 0.20`.
3. **Length & Task Balance by Construction:**
   - Enforce `0.70 <= len(chosen) / len(rejected) <= 1.35` on paired candidates where possible, targeting overall `chosen_gt_rejected_pct ∈ [45%, 55%]`.
   - Enforce per-task quotas matching the `benchmark_v3` table above (`MAX_TASK_SHARE = 0.18`).
4. **Full Provenance per Row in `dpo_v5_train.jsonl`:**
   - Fields: `pair_id`, `source_id`, `seed_tier`, `task_type`, `lang`, `prompt`, `chosen`, `rejected`, `chosen_source`, `rejected_category`, `contrast_similarity`, `len_ratio`, `greedy_passed`, `layer3a_ok`, `layer3b_judge` (`skipped_gold_match` | `VALID_PASS`).

---

### Stage 5: Pre-Training Acceptance Gates (`dpo_v5_audit.json`)

Do **not** launch DPO training on v5 until all gates pass:

| Gate | Target |
|---|---|
| Leakage vs `val_v4` / `benchmark_v3` / `benchmark_v4_hard_open` | `0` exact / problem-hash overlaps |
| `chosen_gt_rejected_pct` | `45% – 55%` |
| `runtime_error` share of rejects | `≤ 20%` |
| `gold_rescue` share (verified oracle only) | `≤ 10%` |
| Max single-task share | `≤ 18%` (aligned to `benchmark_v3`) |
| 100-pair stratified audit defect rate (hardcode / tautology / wrong-model / inversion) | `< 2%` defects, `0` preference inversions |

---

## 4. Implementation Order

1. **Phase 1 (Immediate bug fixes):** Fix B1–B6 across `sympy_verifier.py`, `generate_dpo_seed_prompts.py`, `generate_dpo_data_1b.ipynb`, and the two training notebooks (`sum` / `norm`).
2. **Phase 2 (Behavioral verification):** Add counterfactual flip test to `sympy_verifier.py` + unit tests in `scripts/test_sympy_verifier.py`.
3. **Phase 3 (Seed dual-verification + Layer 3B judge):** Add blind-solver + well-posedness gate in `scripts/generate_dpo_seed_prompts.py` and Layer 3B semantic fidelity judge in `scripts/judge_dpo_candidates.py` (invoked cleanly from `generate_dpo_data_1b.ipynb`).
4. **Phase 4 (Build v5 & Audit):** Run Stage 1–4, inspect `dpo_v5_audit.json` + 100-pair sample, then run the Sum vs Norm DPO A/B notebooks on clean v5 data.
