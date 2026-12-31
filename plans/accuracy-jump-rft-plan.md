# Accuracy Jump Plan — Data v5 + LoRA Training + DPO v6 vs. RFT Bake-Off (1B, `benchmark_v3`)

*Updated: 2026-12-31 · Full strategy details: [accuracy_jump_strategy_report.md](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/results/accuracy_jump_strategy_report.md) · 80-sample pilot review: [pilot_10_quality_review.md](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/results/pilot_10_quality_review.md)*

## Verdict & Core Principles

Current champion: **1B DPO v5 sum = `282/592` (`47.6%`)** · Mechanical = **`282/490` (`57.6%`)** · Prose = **`0/102`** · SFT base = `275/490` (`56.1%`).

| Segment | n | Current | Realistic Target | Primary Lever |
|---|---:|---:|---:|---|
| Mechanical SymPy | 490 | 282 (57.6%) | **360–410 (73–84%)** | SFT v5 (`#` CoT, real EN/VI, rebalanced tasks, LoRA `r=32/64`) + Winning Post-Training Arm |
| Prose (`explain` / `to_math_solution`) | 102 | 0 (0%) | **60–80 (59–78%)** | Grounded prose SFT (compact inline math) + LLM-judge eval wiring |
| Real-World VI/EN Sanity | 8+ | fails `17^4 * 7` | **100%** | Minimal-pair anti-template contrasts + natural `"Viết mã SymPy..."` wrapping |
| **Total (`benchmark_v3`)** | **592** | **282 (47.6%)** | **~420–490 (71–83%)** | Track Mechanical (`n=490`) and Prose (`n=102`) strictly separately |

### Non-Negotiable Guardrails (Learned from Audit & 10-Sample Pilot)
1. **LoRA-only for now (no full fine-tuning):** Use `--mode lora` (`r=32/α=64` or `r=64/α=128` for SFT/RFT, `r=16/α=32` for DPO) so all runs stay fast on 24 GB+ GPUs.
2. **Test RFT vs. Proven DPO — do not blindly replace DPO:** `1b_dpo_v5_sum` is the only post-training method with verified benchmark gains (`+7`). Run **Arm A (Scaled Clean DPO v6)** vs. **Arm B (Hybrid RFT)** vs. **Arm C (RFT → DPO v6)** from the *exact same base checkpoint* and *exact same unseen `K=16` rollouts*.
3. **Zero `train_v4_hard` in Phase 0 / post-training seeds:** `data/dpo_v5_1b/seed_prompts_dpo.jsonl` had `44.4%` (`2,000/4,500`) already-seen SFT prompts, which inflated `pass@1` by 20–25 pp over `benchmark_v3`.
4. **Mandatory Stage-1 Blind-Solver gate before scaling:** Our 10-sample pilot caught inherited mis-parsed seed `dpo_v5_llm_unseen_01048` (`t^3 - 11/5 t^2 + 12t` mis-parsed as `t**3 - 11*t**2 + 5*t + 12`). Always run `scripts/judge_dpo_candidates.py verify-seeds` on unseen LLM seeds **before** `cot-upgrade`, `grounded-prose`, or rollout mining.
5. **No shortest-first ranking & Layer 3B enabled:** Hard-filter `anti_shortcut` first, rank by symbolic cleanliness + counterfactual sensitivity + median length, and enable Layer 3B Semantic Fidelity Judge so `FALSE_PASS` rollouts never enter RFT or DPO chosen.

---

## Completed Implementation (Ready & Tested)

- [x] **Phase 0 Unseen Ceiling Pipeline:** [eval_unseen_ceiling.py](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/scripts/eval_unseen_ceiling.py) + generated `1,200` 100%-unseen seeds (`0%` programmatic) at [phase0_unseen_seeds.jsonl](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/data/phase0_unseen_seeds.jsonl).
- [x] **SFT v5 Data Generators & Builder:** [generate_sft_v5_data.py](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/scripts/generate_sft_v5_data.py) (`minimal-pairs`, `harvest-fix`, `cot-upgrade`, `grounded-prose` with compact inline math) + [build_sft_v5_dataset.py](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/scripts/build_sft_v5_dataset.py) (≤15% prog cap, failure-weighted task balance, 60/40 VI/EN, 40/35/25 prompt styles, zero leakage).
- [x] **2-Stage LoRA Hard-Focus Annealing:** Added `--stage2-file`, `--stage2-lr`, `--stage2-epochs` to [train_t5gemma2.py](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/scripts/train_t5gemma2.py).
- [x] **Unified Arm A (DPO v6) + Arm B (Hybrid RFT) Builder:** [build_posttrain_datasets.py](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/scripts/build_posttrain_datasets.py).
- [x] **Serving-Time Execute-and-Repair & BoN:** [eval_repair_bon.py](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/scripts/eval_repair_bon.py).
- [x] **Cloud Bake-Off Notebook & Unit Tests:** [accuracy_jump_bakeoff_1b.ipynb](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/notebooks/accuracy_jump_bakeoff_1b.ipynb) + `8/8` passing tests in [test_accuracy_jump_pipeline.py](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/scripts/test_accuracy_jump_pipeline.py).
- [x] **10-Sample-Per-Category Pilot:** `80` samples generated and compiled in [pilot_10_quality_review.md](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/results/pilot_10_quality_review.md).

---

## Next Steps (Ordered Execution Checklist)

### Step 1 — Clean Unseen Seeds with Stage-1 Blind Solver (Fixes Pilot Bug #1)
Run dual-verification on `data/phase0_unseen_seeds.jsonl` to drop any mis-parsed or ill-posed inherited seeds (like `dpo_v5_llm_unseen_01048`):
```bash
.venv/bin/python scripts/judge_dpo_candidates.py verify-seeds \
  --in data/phase0_unseen_seeds.jsonl \
  --out data/phase0_unseen_seeds_verified.jsonl
```

### Step 2 — Phase 0 True Unseen `K=16` Ceiling Check (Cloud GPU, ~30–40 min)
Mine `K=16` rollouts on `phase0_unseen_seeds_verified.jsonl` with Rust `t5gemma2-bench` (`bf16`, `temp=0.9`, `top_p=0.95`) and score unbiased `pass@1 → pass@16`:
```bash
./target/release/t5gemma2-bench --model-dir checkpoints/t5_gemma2_1b_1b_sympy \
  --tasks data/phase0_unseen_seeds_verified.jsonl \
  --out data/posttrain_v6/phase0_unseen_k16.jsonl \
  --device cuda --dtype bf16 --batch-size 64 --max-new-tokens 384 \
  --num-samples 16 --include-greedy --temperature 0.9 --top-p 0.95 --resume

.venv/bin/python scripts/eval_unseen_ceiling.py score-rollouts \
  --seeds data/phase0_unseen_seeds_verified.jsonl \
  --rollouts data/posttrain_v6/phase0_unseen_k16.jsonl \
  --workers 8 --out results/phase0_unseen_ceiling_report.json
```

### Step 3 — Controlled Post-Training Bake-Off: Arm A (DPO v6) vs. Arm B (Hybrid RFT)
Run [accuracy_jump_bakeoff_1b.ipynb](file:///Users/tinhluong/work_dir/research_prjs/t5_serving/notebooks/accuracy_jump_bakeoff_1b.ipynb) Cells 4–7 (with `--enable-layer3b`) on the verified `K=16` rollouts:
- **Arm A (Control):** Scaled Clean DPO v6 (`sum`, `β=0.1`, `λ_NLL=0.1`, LoRA `r=16`, `lr=1e-5`).
- **Arm B (Test):** Hybrid RFT (`LoRA r=32/α=64`, `lr=3e-5`, 1 epoch + 18% replay).
- **Gate:** Compare both on `benchmark_v3` Mechanical (`n=490`, `bf16_fused`) + `sanity_vi_en_realworld.jsonl` + 1-Step Execute-and-Repair. If Arm B beats Arm A by `≥3 pp`, test **Arm C (RFT → DPO v6)** on top.

### Step 4 — Scale SFT v5 Data + 2-Stage LoRA Training (Biggest Jump: +12–20 pp)
1. Harvest real 1B crashes into `sympy_fix` (`generate_sft_v5_data.py harvest-fix`).
2. Generate `2,000+` minimal-pair CoT rows (`minimal-pairs`) + upgrade verified hard EN/VI tasks (`word_problem`, `verify_step`, `latex_to_sympy`) with `# Step ...` CoT (`cot-upgrade`).
3. Assemble `train_v5_sympy.jsonl` + `train_v5_hard_anneal.jsonl` (`build_sft_v5_dataset.py`, ≤15% prog, 60% VI / 40% EN, 40/35/25 prompt styles).
4. Train 1B LoRA (`r=32/α=64` or `r=64/α=128`, `max_target_len=512`) with Stage-1 broad SFT (`lr=2e-4`, 2 epochs) → Stage-2 hard-focus annealing (`--stage2-file data/train_v5_hard_anneal.jsonl --stage2-lr 3e-5 --stage2-epochs 1`).
5. Apply the winning post-training arm (Arm A, B, or C from Step 3) on top of SFT v5.

### Step 5 — Grounded Prose Track (`+60–80` on `n=102`) & Final Ship
1. Generate `3,000–5,000` compact grounded prose rows (`generate_sft_v5_data.py grounded-prose`), mix at `20%` via `build_sft_v5_dataset.py --prose-file`, and verify Mechanical (`n=490`) does not regress `>0.5 pp`.
2. Evaluate full `benchmark_v3` (`n=490` Mechanical + `n=102` LLM-judged Prose) + `sanity_vi_en_realworld.jsonl` + optional 1-Step Execute-and-Repair, then publish final merged safetensors & model card.
