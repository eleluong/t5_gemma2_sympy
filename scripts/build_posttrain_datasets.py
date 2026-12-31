#!/usr/bin/env python3
"""Unified Post-Training Dataset Builder: Arm A (Scaled DPO v6) + Arm B (Hybrid RFT).

Consumes ONE K=16 unseen rollout file (`t5gemma2-bench --num-samples 16 --include-greedy`)
and ONE verified unseen seed file, applies strict verification (Layer 3A AST/exec +
Counterfactual Flip + optional Layer 3B Semantic Fidelity Judge), and builds BOTH
post-training datasets from the exact same rollouts for a clean apples-to-apples bake-off:

1. **Arm A (`dpo_v6_train.jsonl`) — Scaled Clean DPO v6 (`sum`)**
   - Hard-filters `anti_shortcut` FIRST, then ranks passing rollouts by symbolic
     cleanliness + median rollout length (NEVER shortest-first).
   - Prioritizes near-miss `math_wrong` & `anti_shortcut` negatives over `runtime_error`
     (hard global cap `runtime_error <= 20%`).
   - Enforces length balance (`chosen_gt_rejected_pct` ~ 45-55%), `off_policy <= 10%`,
     and `max_task_share <= 18%`.

2. **Arm B (`rft_v6_train.jsonl`) — Hybrid RFT (STaR)**
   - For prompts with `pass@16 > 0`: keeps the single best verified on-policy PASS
     (ranked by: clean/no-shortcut -> counterfactual-sensitive -> symbolic cleanliness
     -> closest to median length; NEVER shortest-first).
   - For hard prompts with `pass@16 == 0`: rescues with verified teacher/gold target
     (up to `45%` cap on weak tasks `sympy_word_problem`/`sympy_verify_step`, `20%`
     on other tasks) — only from verified oracle/dual-verified tiers.
   - Mixes in `15-20%` replay rows from clean `train_v4_sympy.jsonl` (`sympy_solve`,
     `sympy_verify_solution`) to prevent regression on strong tasks.
   - Balances toward `60% VI / 40% EN` so VI isn't starved by lower rollout pass rates.
"""

from __future__ import annotations

import argparse
import asyncio
import difflib
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sympy_verifier import (  # noqa: E402
    ast_skeleton_hash,
    load_jsonl,
    verify_sympy_code,
)

WEAK_TASKS = {"sympy_word_problem", "sympy_verify_step"}
VERIFIED_GOLD_TIERS = {"programmatic_oracle", "llm_dual_verified", "v5_minimal_pair"}


def _eval_mode_and_req(row: dict[str, Any]) -> tuple[str, bool]:
    t = row.get("task_type", "sympy_translate")
    if t in {"sympy_verify_solution", "sympy_prove_identity"}:
        return (row.get("eval_mode") or "bool_eq"), True
    if t == "sympy_verify_step":
        return "exact", True
    if t == "sympy_word_problem":
        return row.get("eval_mode", "expr_eq"), True
    return row.get("eval_mode", "expr_eq"), False


def symbolic_quality_score(code: str) -> float:
    """Higher is cleaner symbolic SymPy (rewards Rational, symbolic ops, # CoT; penalizes brittle [0])."""
    score = 0.0
    if "sp.Rational(" in code:
        score += 1.0
    if any(k in code for k in ("sp.simplify(", "sp.solve(", "sp.solveset(", "sp.Eq(", "sp.diff(", "sp.integrate(")):
        score += 1.0
    if "#" in code:
        score += 0.5
    if "[0]" in code and "if " not in code:
        score -= 0.75
    return score


def select_best_passing_candidate(
    passing: list[dict[str, Any]],
    median_len: float,
) -> dict[str, Any]:
    """Rank verified PASS candidates cleanly: NEVER shortest-first.

    Priority:
      1. Zero anti-shortcut warnings (`verify_anti_shortcut_ok == True`)
      2. Counterfactual-sensitive (for boolean tasks)
      3. Higher symbolic cleanliness score
      4. Closest to prompt's median rollout length (removes brevity bias)
    """
    def _rank_key(c: dict[str, Any]) -> tuple[int, int, float, float]:
        res = c["verify"]
        clean = 1 if res.get("verify_anti_shortcut_ok", True) else 0
        cf = 1 if res.get("counterfactual_sensitive", True) else 0
        qual = symbolic_quality_score(c["text"])
        dist_med = abs(len(c["text"]) - median_len)
        return (-clean, -cf, -qual, dist_med)

    return min(passing, key=_rank_key)


def classify_failure(res: dict[str, Any]) -> str:
    reason = str(res.get("verdict_reason") or res.get("error") or "").lower()
    if not res.get("syntax_ok", True) or res.get("caret_error", False):
        return "syntax_or_caret"
    if not res.get("verify_anti_shortcut_ok", True) or "shortcut" in reason or "tautology" in reason or "counterfactual" in reason:
        return "anti_shortcut"
    if not res.get("exec_ok", True):
        return "runtime_error"
    return "math_wrong"


def _verify_worker(payload: tuple[str, str | None, str, bool, float]) -> dict[str, Any]:
    code, exp, eval_mode, req_sp, timeout_s = payload
    return verify_sympy_code(
        code,
        expected_repr=exp,
        eval_mode=eval_mode,
        timeout_s=timeout_s,
        require_sympy_verify=req_sp,
        check_counterfactual=(eval_mode == "bool_eq"),
        forbid_caret=True,
    )


def score_all_rollouts(
    seeds: dict[str, dict[str, Any]],
    rollout_rows: list[dict[str, Any]],
    timeout_s: float = 4.0,
    workers: int = 8,
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rollout_rows:
        rid = str(row.get("id", ""))
        if rid not in seeds:
            continue
        if isinstance(row.get("samples"), list):
            for idx, s in enumerate(row["samples"]):
                text = (s.get("prediction", s.get("text", "")) if isinstance(s, dict) else str(s)).strip()
                is_greedy = bool(s.get("is_greedy", idx == 0)) if isinstance(s, dict) else (idx == 0)
                grouped[rid].append({"text": text, "is_greedy": is_greedy, "sample_idx": idx})
        else:
            grouped[rid].append(
                {
                    "text": str(row.get("prediction", "")).strip(),
                    "is_greedy": bool(row.get("is_greedy", row.get("sample_idx", 0) == 0)),
                    "sample_idx": int(row.get("sample_idx", len(grouped[rid]))),
                }
            )

    jobs: list[tuple[str, int, tuple[str, str | None, str, bool, float]]] = []
    for rid, cands in grouped.items():
        s = seeds[rid]
        eval_mode, req_sp = _eval_mode_and_req(s)
        exp = s.get("expected_repr")
        for idx, c in enumerate(cands):
            jobs.append((rid, idx, (c["text"], exp, eval_mode, req_sp, timeout_s)))

    if workers > 1 and len(jobs) > 16:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            verdicts = list(ex.map(_verify_worker, [j[2] for j in jobs], chunksize=16))
    else:
        verdicts = [_verify_worker(j[2]) for j in jobs]

    for (rid, idx, _), v in zip(jobs, verdicts):
        grouped[rid][idx]["verify"] = v
    return grouped


def build_arm_a_dpo_pairs(
    seeds: dict[str, dict[str, Any]],
    scored: dict[str, list[dict[str, Any]]],
    *,
    max_pairs_per_prompt: int = 2,
    max_runtime_share: float = 0.20,
    max_off_policy_share: float = 0.10,
    max_task_share: float = 0.18,
    max_greedy_pass_share: float = 0.25,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build Arm A (Scaled Clean DPO v6) pairs with strict length, task, and reject gates."""
    rng = random.Random(seed)
    raw_pairs: list[dict[str, Any]] = []
    drops = Counter()

    for rid, cands in scored.items():
        s = seeds[rid]
        if not cands:
            continue
        lengths = [len(c["text"]) for c in cands if c["text"]]
        med_len = statistics.median(lengths) if lengths else 250.0

        passing = [c for c in cands if c["verify"].get("verdict") == "PASS" and c["verify"].get("verify_anti_shortcut_ok", True)]
        failing = [c for c in cands if c["verify"].get("verdict") != "PASS" and c["text"]]

        if not failing:
            drops["no_definite_fail"] += 1
            continue

        greedy_passed = any(c["is_greedy"] and c["verify"].get("verdict") == "PASS" for c in cands)
        chosen_source = "on_policy"

        if passing:
            best_c = select_best_passing_candidate(passing, med_len)
            chosen_text = best_c["text"]
        else:
            # Off-policy gold rescue ONLY for verified oracle/dual-verified seeds
            tier = str(s.get("seed_tier") or s.get("seed_source") or "")
            gold = (s.get("target") or s.get("sympy_code") or "").strip()
            if tier in VERIFIED_GOLD_TIERS and gold:
                chosen_text = gold
                chosen_source = "verified_gold_rescue"
            else:
                drops["zero_pass_unverified_no_rescue"] += 1
                continue

        # Sort failing candidates: prefer near-miss math_wrong & anti_shortcut over runtime_error
        cat_order = {"math_wrong": 0, "anti_shortcut": 1, "runtime_error": 2, "syntax_or_caret": 3}

        def _neg_rank(c: dict[str, Any]) -> tuple[int, float, float]:
            cat = classify_failure(c["verify"])
            sim = difflib.SequenceMatcher(None, chosen_text, c["text"]).ratio()
            len_diff = abs(len(chosen_text) - len(c["text"]))
            # Higher similarity = sharper near-miss contrast; smaller len_diff = length-balanced
            return (cat_order.get(cat, 4), -sim, len_diff)

        failing.sort(key=_neg_rank)
        used_skels: set[str] = set()
        emitted = 0
        for neg in failing:
            if emitted >= max_pairs_per_prompt:
                break
            if neg["text"] == chosen_text:
                continue
            skel = ast_skeleton_hash(neg["text"])
            if skel in used_skels:
                continue
            used_skels.add(skel)
            cat = classify_failure(neg["verify"])
            raw_pairs.append(
                {
                    "id": f"dpo_v6_{rid}_p{emitted}",
                    "source_id": rid,
                    "prompt": s["prompt"],
                    "chosen": chosen_text,
                    "rejected": neg["text"],
                    "task_type": s.get("task_type", "unknown"),
                    "lang": s.get("lang", "en"),
                    "chosen_source": chosen_source,
                    "rejected_category": cat,
                    "greedy_passed": greedy_passed,
                    "chosen_chars": len(chosen_text),
                    "rejected_chars": len(neg["text"]),
                }
            )
            emitted += 1

    rng.shuffle(raw_pairs)

    # Enforce global gates: off_policy <= 10%, runtime_error <= 20%, greedy_pass <= 25%, max_task_share <= 18%
    on_policy = [p for p in raw_pairs if p["chosen_source"] == "on_policy"]
    off_policy = [p for p in raw_pairs if p["chosen_source"] != "on_policy"]
    max_off = int((max_off_policy_share / max(1e-6, 1.0 - max_off_policy_share)) * len(on_policy))
    pool = on_policy + off_policy[:max_off]
    drops["off_policy_capped"] += max(0, len(off_policy) - max_off)

    non_rt = [p for p in pool if p["rejected_category"] != "runtime_error"]
    rt = [p for p in pool if p["rejected_category"] == "runtime_error"]
    max_rt = int((max_runtime_share / max(1e-6, 1.0 - max_runtime_share)) * len(non_rt))
    pool = non_rt + rt[:max_rt]
    drops["runtime_capped"] += max(0, len(rt) - max_rt)

    g_fail = [p for p in pool if not p["greedy_passed"]]
    g_pass = [p for p in pool if p["greedy_passed"]]
    max_gp = int((max_greedy_pass_share / max(1e-6, 1.0 - max_greedy_pass_share)) * len(g_fail))
    pool = g_fail + g_pass[:max_gp]
    drops["greedy_pass_capped"] += max(0, len(g_pass) - max_gp)

    # Enforce per-task share cap
    rng.shuffle(pool)
    by_t: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in pool:
        by_t[p["task_type"]].append(p)
    cap_per_task = max(1, int(round(len(pool) * max_task_share)))
    final_pairs: list[dict[str, Any]] = []
    for tt, items in by_t.items():
        if len(items) > cap_per_task:
            drops[f"task_capped:{tt}"] += len(items) - cap_per_task
        final_pairs.extend(items[:cap_per_task])
    rng.shuffle(final_pairs)

    n = max(1, len(final_pairs))
    ch_gt_rj = 100.0 * sum(1 for p in final_pairs if p["chosen_chars"] > p["rejected_chars"]) / n
    rt_pct = 100.0 * sum(1 for p in final_pairs if p["rejected_category"] == "runtime_error") / n
    off_pct = 100.0 * sum(1 for p in final_pairs if p["chosen_source"] != "on_policy") / n
    t_counts = Counter(p["task_type"] for p in final_pairs)
    max_t_pct = 100.0 * max(t_counts.values(), default=0) / n

    audit = {
        "total_pairs": len(final_pairs),
        "chosen_gt_rejected_pct": round(ch_gt_rj, 2),
        "runtime_error_share_pct": round(rt_pct, 2),
        "off_policy_share_pct": round(off_pct, 2),
        "max_task_share_pct": round(max_t_pct, 2),
        "by_task": dict(t_counts),
        "by_lang": dict(Counter(p["lang"] for p in final_pairs)),
        "by_rejected_category": dict(Counter(p["rejected_category"] for p in final_pairs)),
        "drops": dict(drops),
    }
    return final_pairs, audit


def build_arm_b_rft_dataset(
    seeds: dict[str, dict[str, Any]],
    scored: dict[str, list[dict[str, Any]]],
    replay_pool: list[dict[str, Any]],
    *,
    prose_replay_pool: list[dict[str, Any]] | None = None,
    prose_replay_share: float = 0.12,
    weak_task_gold_cap: float = 0.45,
    other_task_gold_cap: float = 0.20,
    replay_share: float = 0.18,
    vi_target_share: float = 0.60,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build Arm B (Hybrid RFT / STaR) SFT dataset with zero shortest-first bias."""
    rng = random.Random(seed)
    on_policy_rows: list[dict[str, Any]] = []
    rescue_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    on_policy_by_task: Counter[str] = Counter()
    seen_skels: set[str] = set()
    stats = Counter()

    for rid, cands in scored.items():
        s = seeds[rid]
        tt = s.get("task_type", "unknown")
        lengths = [len(c["text"]) for c in cands if c["text"]]
        med_len = statistics.median(lengths) if lengths else 250.0
        passing = [c for c in cands if c["verify"].get("verdict") == "PASS" and c["verify"].get("verify_anti_shortcut_ok", True)]

        if passing:
            best_c = select_best_passing_candidate(passing, med_len)
            skel = f"{tt}:{ast_skeleton_hash(best_c['text'])}"
            if skel in seen_skels:
                stats["ast_dedup_dropped"] += 1
                continue
            seen_skels.add(skel)
            on_policy_by_task[tt] += 1
            on_policy_rows.append(
                {
                    "id": f"rft_v6_on_{rid}",
                    "lang": s.get("lang", "en"),
                    "task_type": tt,
                    "prompt": s["prompt"],
                    "sympy_code": best_c["text"],
                    "target": best_c["text"],
                    "expected_repr": s.get("expected_repr"),
                    "eval_mode": s.get("eval_mode", "expr_eq"),
                    "rft_source": "on_policy_pass",
                }
            )
        else:
            tier = str(s.get("seed_tier") or s.get("seed_source") or "")
            gold = (s.get("target") or s.get("sympy_code") or "").strip()
            if tier in VERIFIED_GOLD_TIERS and gold:
                rescue_by_task[tt].append(
                    {
                        "id": f"rft_v6_gold_{rid}",
                        "lang": s.get("lang", "en"),
                        "task_type": tt,
                        "prompt": s["prompt"],
                        "sympy_code": gold,
                        "target": gold,
                        "expected_repr": s.get("expected_repr"),
                        "eval_mode": s.get("eval_mode", "expr_eq"),
                        "rft_source": "verified_gold_rescue",
                    }
                )
            else:
                stats["zero_pass_dropped"] += 1

    # Apply per-task gold rescue cap (45% for weak tasks, 20% for others)
    rescued_rows: list[dict[str, Any]] = []
    for tt, items in rescue_by_task.items():
        rng.shuffle(items)
        cap_ratio = weak_task_gold_cap if tt in WEAK_TASKS else other_task_gold_cap
        n_on = on_policy_by_task[tt]
        max_gold = int((cap_ratio / max(1e-6, 1.0 - cap_ratio)) * max(1, n_on))
        rescued_rows.extend(items[:max_gold])
        stats[f"gold_capped:{tt}"] += max(0, len(items) - max_gold)

    core_rows = on_policy_rows + rescued_rows

    # Balance toward 60% VI / 40% EN without dropping VI rows
    vi_rows = [r for r in core_rows if r["lang"] == "vi"]
    en_rows = [r for r in core_rows if r["lang"] == "en"]
    rng.shuffle(vi_rows)
    rng.shuffle(en_rows)
    if vi_rows and en_rows and vi_target_share > 0.5:
        max_en = int(((1.0 - vi_target_share) / vi_target_share) * len(vi_rows))
        if len(en_rows) > max_en:
            stats["en_downsampled_for_vi_quota"] += len(en_rows) - max_en
            en_rows = en_rows[:max_en]
    core_rows = vi_rows + en_rows

    # Add 15-20% replay mix from strong tasks (solve, verify_solution)
    strong_replay = [
        {
            "id": f"rft_v6_replay_{r.get('id', i)}",
            "lang": r.get("lang", "en"),
            "task_type": r.get("task_type", "sympy_solve"),
            "prompt": r["prompt"],
            "sympy_code": r.get("target") or r.get("sympy_code", ""),
            "target": r.get("target") or r.get("sympy_code", ""),
            "expected_repr": r.get("expected_repr"),
            "eval_mode": r.get("eval_mode", "expr_eq"),
            "rft_source": "replay_strong_gold",
        }
        for i, r in enumerate(replay_pool)
        if r.get("task_type") in {"sympy_solve", "sympy_verify_solution"}
    ]
    rng.shuffle(strong_replay)
    n_replay = int((replay_share / max(1e-6, 1.0 - replay_share)) * len(core_rows))
    final_rows = core_rows + strong_replay[:n_replay]

    # Optional grounded prose replay so RFT on multi-task SFT v5 preserves prose tasks
    if prose_replay_pool and prose_replay_share > 0:
        prose_items = [
            {
                "id": f"rft_v6_prose_{r.get('id', i)}",
                "lang": r.get("lang", "en"),
                "task_type": r.get("task_type", "sympy_explain"),
                "prompt": r["prompt"],
                "sympy_code": r.get("sympy_code", ""),
                "target": r.get("target", ""),
                "expected_repr": r.get("expected_repr"),
                "eval_mode": r.get("eval_mode", "llm_judge"),
                "rft_source": "replay_grounded_prose",
            }
            for i, r in enumerate(prose_replay_pool)
            if r.get("task_type") in {"sympy_explain", "sympy_to_math_solution"} and r.get("target")
        ]
        rng.shuffle(prose_items)
        n_prose = int((prose_replay_share / max(1e-6, 1.0 - prose_replay_share)) * len(final_rows))
        final_rows.extend(prose_items[:n_prose])

    rng.shuffle(final_rows)

    n = max(1, len(final_rows))
    audit = {
        "total_rows": len(final_rows),
        "by_rft_source": dict(Counter(r["rft_source"] for r in final_rows)),
        "by_task": dict(Counter(r["task_type"] for r in final_rows)),
        "by_lang": dict(Counter(r["lang"] for r in final_rows)),
        "vi_share_pct": round(100.0 * sum(1 for r in final_rows if r["lang"] == "vi") / n, 2),
        "stats": dict(stats),
    }
    return final_rows, audit


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=Path, required=True, help="Unseen verified seeds JSONL")
    parser.add_argument("--rollouts", type=Path, required=True, help="K=16 rollouts JSONL from t5gemma2-bench")
    parser.add_argument("--replay-file", type=Path, default=Path("data/train_v4_sympy.jsonl"))
    parser.add_argument("--prose-replay", type=Path, default=None, help="Optional grounded prose JSONL to preserve prose tasks during RFT")
    parser.add_argument("--prose-replay-share", type=float, default=0.12)
    parser.add_argument("--out-dpo", type=Path, default=Path("data/posttrain_v6/dpo_v6_train.jsonl"))
    parser.add_argument("--out-rft", type=Path, default=Path("data/posttrain_v6/rft_v6_train.jsonl"))
    parser.add_argument("--audit-out", type=Path, default=Path("data/posttrain_v6/posttrain_build_audit.json"))
    parser.add_argument("--timeout-s", type=float, default=4.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--enable-layer3b", action="store_true", help="Run semantic fidelity judge on passing candidates")
    parser.add_argument("--judge-model", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seeds = {r["id"]: r for r in load_jsonl(args.seeds)}
    rollouts = load_jsonl(args.rollouts)
    replay_pool = load_jsonl(args.replay_file) if args.replay_file and args.replay_file.exists() else []
    prose_pool = load_jsonl(args.prose_replay) if args.prose_replay and args.prose_replay.exists() else None

    scored = score_all_rollouts(seeds, rollouts, timeout_s=args.timeout_s, workers=args.workers)

    layer3b_stats: dict[str, Any] = {"enabled": False}
    if args.enable_layer3b:
        from judge_dpo_candidates import judge_candidates_batch  # noqa: E402

        items_to_judge: list[dict[str, Any]] = []
        for rid, cands in scored.items():
            s = seeds[rid]
            gold_skel = ast_skeleton_hash(s.get("target") or s.get("sympy_code") or "")
            for idx, c in enumerate(cands):
                if c["verify"].get("verdict") == "PASS" and ast_skeleton_hash(c["text"]) != gold_skel:
                    items_to_judge.append(
                        {
                            "key": f"{rid}::{idx}",
                            "prompt": s["prompt"],
                            "candidate_code": c["text"],
                            "expected_repr": s.get("expected_repr", ""),
                        }
                    )
        if items_to_judge:
            verdicts = asyncio.run(judge_candidates_batch(items_to_judge, model_override=args.judge_model))
            false_passes = 0
            for key, v in verdicts.items():
                if v.get("verdict") == "FALSE_PASS":
                    rid, idx_s = key.rsplit("::", 1)
                    c = scored[rid][int(idx_s)]
                    c["verify"]["verdict"] = "DEFINITE_FAIL"
                    c["verify"]["verify_anti_shortcut_ok"] = False
                    c["verify"]["verdict_reason"] = f"layer3b_false_pass:{v.get('reason', '')[:80]}"
                    false_passes += 1
            layer3b_stats = {"enabled": True, "judged": len(items_to_judge), "false_passes_demoted": false_passes}

    dpo_pairs, dpo_audit = build_arm_a_dpo_pairs(seeds, scored, seed=args.seed)
    rft_rows, rft_audit = build_arm_b_rft_dataset(
        seeds,
        scored,
        replay_pool,
        prose_replay_pool=prose_pool,
        prose_replay_share=args.prose_replay_share,
        seed=args.seed,
    )

    _write_jsonl(args.out_dpo, dpo_pairs)
    _write_jsonl(args.out_rft, rft_rows)
    audit = {
        "layer3b": layer3b_stats,
        "arm_a_dpo_v6": dpo_audit,
        "arm_b_rft_v6": rft_audit,
    }
    args.audit_out.parent.mkdir(parents=True, exist_ok=True)
    args.audit_out.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Arm A DPO v6 -> {len(dpo_pairs)} pairs ({args.out_dpo})")
    print(f"Arm B RFT v6 -> {len(rft_rows)} rows ({args.out_rft})")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
