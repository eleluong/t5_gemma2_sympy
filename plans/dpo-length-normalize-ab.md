# DPO A/B Plan — `LENGTH_NORMALIZE` False vs True

## Goal
Run **two** DPO variants on `data/dpo_v4_1b/dpo_1b_train.jsonl`:
1. **Variant S (sum-logp, proven v3 recipe)** — `LENGTH_NORMALIZE=False`, `BETA=0.1`, `NLL_WEIGHT=0.15`
2. **Variant M (token-mean logp)** — `LENGTH_NORMALIZE=True`, `BETA=matched` (see below)

Everything else held identical (same seed, data, LoRA, lr, grad-accum, epochs) so the only difference is the logprob normalization and its matched β.

## Critical design point: β must be rescaled for the normalized variant

DPO objective per pair is `-log sigmoid(beta * (logp_ch - logp_rj - ref_ch + ref_rj))`.

- Sum-logp: `logp = sum_t log p(t)`, magnitude ~ `L * mean_logp`
- Mean-logp: `logp = mean_t log p(t)`, magnitude ~ `mean_logp`

Same policy ⇒ `beta_mean * delta_mean == beta_sum * delta_sum` requires:

```
BETA_NORM ≈ BETA_SUM * avg_target_tokens
```

With choosen targets averaging ~250-300 chars (~80-120 tokens), `BETA_NORM ≈ 8-12`.

**If you run `LENGTH_NORMALIZE=True` with `BETA=0.1`, the margin shrinks by ~L× and the DPO loss will sit flat at ln(2)=0.693 — exactly the Case A symptom.** The measurement cell below makes the rescaling data-driven instead of guessed.

## Variant matrix

| Field | Variant S | Variant M |
|---|---|---|
| `LENGTH_NORMALIZE` | False | True |
| `BETA` | 0.1 | matched (`round(0.1 * avg_tokens)`, clamp 4..20) |
| `NLL_WEIGHT` | 0.15 | 0.15 |
| `LR` | 1e-5 | 1e-5 |
| `GRAD_ACCUM` / `BATCH_SIZE` | 16 / 2 | 16 / 2 |
| `EPOCHS` | 1 | 1 |
| `WARMUP_RATIO` | 0.10 | 0.10 |
| `OUT_DIR` | `checkpoints/t5gemma2-1b-sympy-dpo-v4-s-sum-merged` | `checkpoints/t5gemma2-1b-sympy-dpo-v4-s-norm-merged` |
| `ADAPTER_DIR` | `checkpoints/t5gemma2-1b-sympy-dpo-v4-s-sum-lora` | `checkpoints/t5gemma2-1b-sympy-dpo-v4-s-norm-lora` |

## Workflow

```mermaid
flowchart TD
    A[Dpo v4 pairs 1305] --> B[Measure avg target tokens]
    B --> C[Set BETA_NORM = 0.1 * avg_tokens]
    C --> D[Variant S: sum logp beta 0.1]
    C --> E[Variant M: mean logp beta matched]
    D --> F[Train 1 epoch LoRA DPO]
    E --> F
    F --> G[Record dpo_train_summary]
    G --> H[Eval both merged checkpoints on benchmark_v3]
    H --> I[Compare vs SFT 275 and DPO v4 254]
    I --> J[Pick winner by benchmark pass, not dpo_loss]
```

## Notebook restructuring

Section 3 becomes:
- Shared config (data path, LoRA, lr, epochs, seed, etc.)
- `VARIANTS` dict with per-variant `beta`, `length_normalize`, `out_dir`, `adapter_dir`
- `RUN_VARIANTS = ["sum", "norm"]`
- Token-length measurement cell that tokenizes the chosen/rejected pairs and prints `avg_tokens`, derived `BETA_NORM`

Section 4 becomes:
- `def run_variant(name, cfg)` that builds the subprocess cmd (append `--length-normalize` when needed), streams stdout with the existing tqdm logic, and raises on nonzero exit
- `for name in RUN_VARIANTS: run_variant(name, VARIANTS[name])`

## Trainer changes (`scripts/train_t5gemma2_dpo.py`)

1. Record `beta` and `length_normalize` in `dpo_train_summary.json` (already there)
2. Add a **step-0 sanity metric**: at the first optimizer step, `pi_ch - ref_ch` and `pi_rj - ref_rj` must be ~0 (LoRA B=0 ⇒ policy == reference). Print mean `|pi_ch - ref_ch|` so a broken ref pass / shift bug is caught immediately.
3. Log `margin_per_token = reward_margin / beta / avg_target_tokens` so sum/mean variants are directly comparable on the same scale.

## Evaluation & decision criteria

For each variant, compare on `benchmark_v3` (592 tasks, same eval flow as the existing reports):
- Overall pass vs SFT `275/592` and DPO v4 `254/592`
- Per-task pass (verify_step, translate, prove_identity, latex_to_sympy, verify_solution, fix, solve, word_problem)
- Training signals: chosen reward `r+` stays ≥ 0 (no displacement), `sft_loss` does not drift upward, and loss leaves 0.693 within the first few steps

**Decision rule:** choose the variant that maximizes benchmark overall pass, subject to `r+ ≥ 0`. A lower DPO loss does not win by itself (the 067e0908 run drove its loss to 0.28 yet regressed the benchmark).

## Pitfalls / watch-list

- **Normalized variant flat at ~0.693** ⇒ `BETA_NORM` still too low; raise and rerun.
- **Normalized variant margin grows but `r+` goes negative** ⇒ displacement; raise `nll_weight` or try token-diff masked DPO later.
- **Stale outputs in the notebook** (they show an old 11-pair run) — clear cell outputs before the final run so results are unambiguous.
- Both variants must use the same grouped train/val split: the split is seeded by `--seed 42`, so as long as `RUN_VARIANTS` shares the seed the split is identical.
