# DPO Data / Quality / Target Review — v4_1b

Scope: `data/dpo_v4_1b/dpo_1b_train.jsonl` + `dpo_1b_train_summary.json` + `seed_prompts_dpo_summary.json` + `from_train_hard_summary.json`,
the pair-builder in `notebooks/generate_dpo_data_1b.ipynb`, the verifier in `scripts/sympy_verifier.py`, and the eval reports
`results/1b_sft_870d6128_benchmark_v3_cuda_bf16_bs128_eval_report.json` and `results/1b_dpo_4-merged_benchmark_v3_cuda_bf16_bs128_eval_report.json`.

## 1. Verdict

The dataset is **aggregate-healthy but signal-noisy**. The 1305 pairs are clean at the mechanical level (87% on-policy chosen,
843 unique chosen AST skeletons, group-dedup by source+prompt, leakage 0 vs val/benchmarks), yet:

1. **Target distribution does not match the benchmark** (word_problem/verify_step overweighted, solve/latex_to_sympy/fix/verify_solution underweighted, 102/592 judge-only tasks have zero pairs).
2. **The chosen side contains wrong-model and hardcoded "solutions" that pass final-result-only verification**, and some pairs are **preference inversions** (the mathematically correct candidate is the rejected/loser).
3. **70% of the accepted signal is not about math reasoning**: 58.1% of rejects are `math_wrong`, 38.5% `runtime_error` (mostly single-token API/IndexError hygiene), 1.8% syntax, 1.6% anti_shortcut.
4. **Length asymmetry + sum-logp objective** make the DPO gradient a length reward: chosen is shorter than rejected in 59% of pairs (273.2 vs 296.7 chars), which is exactly the shape of the 067e0908 likelihood displacement.

So: **do not treat the DPO loss drop as progress** (067e0908 drove `dpo_loss` to 0.284 yet regressed benchmark 275 → 254); and **data v5 must fix chosen-side validity, prompt↔gold consistency, and task balance** before any further DPO tuning can be interpreted.

## 2. Funnel and drop accounting (verified)

| Stage | Count |
|---|---|
| Seed prompts (`seed_prompts_dpo_summary.json`) | 6562 |
| Scored prompts (`num_prompts_scored`) | 5119 |
| Final pairs | 1305 |
| Chosen source | on_policy 1136 (87.0%), gold_rescue 169 (13.0%) |

Drop stats: `prompt_no_definite_fail` 3404, `off_policy_len_bias_dropped` 1658, `off_policy_capped` 1027, `greedy_pass_capped` 670,
`ambiguous_cand_dropped` 496, `timeout_cand_dropped` 65, `prompt_all_rej_filtered` 64, `task_capped:sympy_word_problem` 31,
`prompt_0pass_and_gold_unclean` 9.

**Clarification on `greedy_failed_pct: 78.2`** — not an inconsistency. Notebook line 1161 computes it over `final_pairs` (1305),
not over scored prompts:
`greedy_fail_pct = 100.0 * sum(1 for p in final_pairs if not p.get("greedy_passed", False)) / max(1, len(final_pairs))`.
The same file's `pass1_by_task` sums to 3946/5119 = 77.1% greedy PASS on scored prompts. Both are correct because the denominators differ
(pairs vs prompts). The operational meaning: ~78% of pairs come from greedy-failing prompts and ~22% (~285 pairs) from greedy-passing prompts,
consistent with `MAX_GREEDY_PASS_FRACTION = 0.25` and the `greedy_pass_capped: 670` stat.

## 3. Target alignment vs benchmark_v3

Benchmark v3 = 592 tasks. Overall: SFT 275/592 (46.45%), DPO v4-merged 254/592 (42.91%).

| Task | Pairs | Share of pairs | Bench n | Bench share | Pass SFT | Pass DPO |
|---|---|---|---|---|---|---|
| word_problem | 374 | 28.7% | 60 | 10.1% | 12 | 12 |
| verify_step | 261 | 20.0% | 43 | 7.3% | 13 | 10 |
| translate | 190 | 14.6% | 60 | 10.1% | 40 | 36 |
| prove_identity | 167 | 12.8% | 59 | 10.0% | 38 | 33 |
| verify_solution | 133 | 10.2% | 74 | 12.5% | 48 | 46 |
| fix | 97 | 7.4% | 59 | 10.0% | 33 | 31 |
| solve | 45 | 3.4% | 76 | 12.8% | 58 | 57 |
| latex_to_sympy | 38 | 2.9% | 59 | 10.0% | 33 | 29 |
| to_math_solution | 0 | 0% | 43 | 7.3% | 0 | 0 |
| explain | 0 | 0% | 59 | 10.0% | 0 | 0 |

Consequences (verified in the two eval reports):

- Overweight: word_problem 2.8×, verify_step 2.7×. Underweight: solve 0.27×, latex_to_sympy 0.29×, fix 0.74×, verify_solution 0.82×.
- **Every trained task regressed or stayed flat after DPO** (solve −1, latex −4, prove −5, verify_solution −2, word_problem 0, fix −2, translate −4, verify_step −3), while zero-pair tasks (`to_math_solution`, `explain`) were unchanged at 0. That is the signature of a preference objective optimized on the wrong distribution.
- Syntax validity worsened on 4 tasks (verify_step 43→40, verify_solution 73→71, latex 59→57, word_problem 60→59): the DPO pairs teach "shorter" without teaching "parseable".
- Judge-only families (102/592 = 17.2% of the benchmark) score 0/102 and cannot be moved by code-verifier DPO pairs. They need separate SFT/natural-language work, not reranking.

## 4. Chosen-side quality: wrong targets that pass final-result verification

Verbatim row evidence from `data/dpo_v4_1b/dpo_1b_train.jsonl`:

| Row | Pair id | Defect |
|---|---|---|
| 5 | `dpo_v4_llm1_00399_p1` | Chosen hardcodes the answer: `eq = sp.Eq(v, 20); sols = sp.solve(eq, v); valid_vs = [sol for sol in sols if sol > 0]; result = valid_vs[0]` → `20` matching `expected_repr "20"`. Rejected is a real solve that crashes (`IndexError`). Teaches "hardcode beats solving". |
| 18 | `dpo_v4_01305_p1` | `greedy_passed: true`. Wrong ODE model (`-6/120*y + 9/120*y`; in/out roles inverted), `sp.dsolve` with `ics={y(0):0}`, returns limit `0`, and `expected_repr` is `0` — accepted because a wrong model coincidentally gives the same number. |
| 6 | `dpo_v4_00867_p0` | Tautology: `jacobian_x*jacobian_y - jacobian_y*jacobian_x` expanded to 0 → `True`. Gold `expected_repr "True"` while true `J = -253`. Rejected is the correct 2×2 determinant → `False`, labeled `math_wrong` (`bool_eq_mismatch`). **Preference inversion.** |
| 1297 | `dpo_v4_llm1_00466_p0` | Gold-rescue misuse: prompt `f(t)=t^3 - 11/5 t^2 + 12t`; chosen mis-parses as `t**3 - 11*t**2 + 5*t + 12` and `expected_repr` matches the mis-parse. Correct candidate rejected (`value_mismatch:collection`). **Preference inversion.** |
| 1298 | `dpo_v4_llm0_00235_p1` | Inconsistent prompt ("tens digit double units digit; digit sum 18"); chosen solves an unrelated `x + (x+3) = 15` → `96`, gold `96`. **Preference inversion / prompt↔gold mismatch.** |

Rows still to audit (from the same dump, not yet read in full):
`1055` (`dpo_v4_llm0_00350_p1`, false identity, literal `binomial(7,3)+binomial(7,4)` chosen),
`962` (`dpo_v4_llm0_00437_p0`, asked tr(B)+det(B) for B³=A but chosen computes tr(A²)−2det(A)),
`304/870` (`dpo_v4_00606_p0/p1`, arithmetic sequence proof using geometric sum `u1/(1-d)`),
`131/398` (`dpo_v4_llm0_00078_p1/p0`, total distance computed as `sp.integrate(x, (t,0,4))`),
`877` (`dpo_v4_llm1_00436_p1`, AB commutativity claim with non-commuting A, B),
`1183` (`dpo_v4_02167_p1`, modular-inverse claim checked via `sp.Mod(11,8)` vs `sp.Mod(10,8)`),
`1301` (`dpo_v4_00074_p1`, integration by parts on ∫(3n+7)√n dn),
`9` (`dpo_v4_02409_p1`, prove_identity prompt mixes two distinct identities),
`8` (`dpo_v4_llm1_00168_p0`, non-minimal double integral prompt),
`11/700` (`dpo_v4_01161_p1/p0`, garbled prompt "s(t) = t^3 - 15t^2 + mu").
Duplicate `source_id` rows exist (5/583, 6/565, 304/870, 669/705, 1057/1058, …): dedup is by source+prompt, but some sources emit two pairs with the same prompt under different categories.

Root causes in the generator:
- `check_verify_solution_uses_sympy` (sympy_verifier.py line 268) catches literals, simple tautologies, `A*B - B*A`, hardcoded step flags, and raw-expression `bool(...)` — **only for `sympy_verify_solution`**. Expression-built tautologies (`jacobian_x*jacobian_y - jacobian_y*jacobian_x`) and numeric coincidences still pass, and nothing guards `word_problem`, `solve`, `latex_to_sympy`, `fix`, `translate`.
- `ALLOW_GOLD_RESCUE = True` (notebook line ~250) recycles LLM-derived `expected` on 0/K-pass prompts; `generate_dpo_seed_prompts.py` derives that expected from `eval_mode` (default `bool_eq`) and the LLM's own proposed solution. 169 gold_rescue pairs (13%) carry this provenance risk — rows 1297 and 1298 are exactly that path.

## 5. Negative composition and label semantics

`by_rejected_category`: `math_wrong` 758 (58.1%), `runtime_error` 502 (38.5%), `syntax_or_caret` 24 (1.8%), `anti_shortcut` 21 (1.6%).

- `MAX_PAIRS_PER_PROMPT = 2` with the comment "prefers 1 math-wrong + 1 runtime/syntax crash" — one of the two pairs per prompt is explicitly allowed to be a crash. Most `runtime_error` rejects are single-token API misuse (`sp.mod_inverse(14,20)`, `and` on a `Relational`, empty-solve `IndexError`), i.e. negatives the model should already avoid without DPO.
- True reasoning errors are a minority of the gradient: 58.1% math_wrong, of which some are preference inversions as above.
- `MAX_TASK_SHARE = 0.28` binds on word_problem (374 pairs, `task_capped:sympy_word_problem: 31`) — the task with the worst shortcuts and the lowest pass@1 (40.3%) and flat benchmark 12/60.

## 6. Length asymmetry and objective interaction

- `length_stats`: chosen_mean_chars 273.2, rejected_mean_chars 296.7, `chosen_gt_rejected_pct: 41.0` → **chosen is shorter in 59% of pairs**.
- With sum-logp DPO (`LENGTH_NORMALIZE=False`), pair preference is partly a length preference: `logp_ch - logp_rj` gains from shorter targets. 067e0908 shows the result: margin grew to +1.93 while `r+` stayed negative (−0.0058 → −0.1042) and only `r−` fell (−0.0009 → −2.0366). Margin growth came from pushing rejected rewards down (likelihood displacement), which degraded the base SFT policy.
- Dataset size: 1305 pairs × 0.95 ≈ 1240 train → ~39 optimizer steps at effective batch 32 (BATCH_SIZE 2 × GRAD_ACCUM 16), warmup ~4 steps, versus 65 steps on 067e0908 (2061 pairs). The v4 run is both shorter and noisier.
- Config mismatch: notebook line 196 has `NLL_WEIGHT = 0.15` with a comment claiming "matches proven 067e0908", but `checkpoints/t5_gemma2_1b_1b_sympy_dpo_067e0908/dpo_train_summary.json` records `nll_weight: 0.1`. Fix to 0.1 for Variant S comparability.

## 7. What this means for the two-variant A/B

Immediate (objective) work is still valid and must not be conflated with data work:

- **Variant S** (`LENGTH_NORMALIZE=False`, `BETA=0.1`, `NLL_WEIGHT=0.1`) reproduces the 067e0908 recipe on v4 data — this is the honest control.
- **Variant M** (`LENGTH_NORMALIZE=True`, `BETA=clamp(round(0.1*avg_target_tokens),4,20)`) tests the token-mean geometry with matched preference pressure. Token-mean partially removes the length bias, so it is the more likely variant to benefit from the same data.
- Both must be judged on benchmark_v3 vs SFT 275 and DPO v4 254, with `r+ ≥ 0`, **not** on `dpo_loss`.

Data v5 must be fixed before either objective can be pushed further — otherwise a lower loss just means faster learning of hardcoded/wrong-model answers (rows 5, 18) and preference inversions (rows 6, 1297, 1298).

## 8. Remediation plan (maps to todo items 10–14)

1. **Chosen-side validity gate, all code tasks** — port the anti-shortcut AST checks out of `check_verify_solution_uses_sympy` into a generic post-verifier applied to every chosen candidate: no final literal result equal to `expected`, no `Eq(symbol, literal)`-only solve, no tautological subtraction (including expression-built `A*B - B*A` via `sp.expand` equality), require that the free symbols used in the final expression are derived from prompt quantities, and flag programs whose answer is independent of the input expression.
2. **Prompt↔gold consistency gate** — re-verify prompt arithmetic/parameters independently (LLM prompts: re-run the stated numbers through SymPy; reject when the prompt constraints are inconsistent, as row 1298, or when the gold matches a mis-parse, as row 1297). For `ALLOW_GOLD_RESCUE`, require the gold to come from a non-LLM oracle (programmatic generator), not from the LLM's own proposed solution; keep gold_rescue but only with a verified oracle.
3. **Task balance toward benchmark_v3 weights** — per-task pair quotas proportional to benchmark share: upweight solve, latex_to_sympy, fix, verify_solution; downweight word_problem/verify_step. Add pair coverage for `to_math_solution` (43) and `explain` (59) — but these need natural-language/reference-answer targets, so treat them as a separate SFT-style data track, not DPO.
4. **Reject composition** — cap `runtime_error` to ≤25% of rejects per prompt family; build API-hygiene negatives deliberately (missing symbols, wrong SymPy attribute) separately from math_error negatives, and require math_wrong to dominate the DPO signal.
5. **Re-measure after remediation** — pass@1/pass@K per task from `dpo_1b_train_summary.json`, plus a chosen-side audit of 200 sampled pairs (label a defect rate: hardcode / tautology / wrong-model / prompt-gold mismatch / inversion) before training again.

## 9. Open questions to answer before data v5 is run

- Is `greedy_passed: true` on row 18 an intended acceptance (the 0.25 cap) or a bug that lets wrong-model prompts into the pair set? The cap is real (notebook line 1112), so the issue is validation of the chosen answer, not the cap.
- Should the pair-builder drop pairs whose rejected is a crash and whose chosen is a gold_rescue (both weak-signal) when a math_wrong alternative exists?
- For `to_math_solution` + `explain`, is the plan to re-enter the SFT dataset (natural-language targets) or to add a reference-based DPO pair family?
