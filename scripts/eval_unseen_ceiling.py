#!/usr/bin/env python3
"""Phase 0: True Unseen-Only K=16 Ceiling Check (Zero train_v4_hard Contamination).

Why this exists:
`data/dpo_v5_1b/seed_prompts_dpo.jsonl` contained 44.4% `train_v4_hard` (prompts already
seen in SFT) and 28.9% programmatic templates, inflating pass@1 by 20-25 pp relative to
`benchmark_v3.jsonl`.

This script provides two subcommands:
1. `prepare-seeds`: Extracts a 100% unseen seed set (zero `train_v4_hard`, programmatic
   capped at <=10%, zero leakage vs train/val/benchmark files) ready for Rust
   `t5gemma2-bench --num-samples 16 --include-greedy --temperature 0.9 --top-p 0.95`.
2. `score-rollouts`: Scores K-sample rollouts with `sympy_verifier.py` (anti-shortcut +
   counterfactual flip), computes unbiased pass@1 / pass@4 / pass@8 / pass@16 per task
   and per language, and prints an automatic recommendation for Hybrid RFT vs Scaled DPO.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sympy_verifier import (  # noqa: E402
    dedup_hash,
    load_jsonl,
    problem_hash,
    verify_sympy_code,
)

SEEN_SOURCES = {"train_v4_hard", "train_v3_hard", "train_hard", "train_replay"}
PROG_SOURCES = {"unseen_hard_prog", "unseen_multiclaim", "fresh_programmatic", "programmatic"}


def _eval_mode_and_req(row: dict[str, Any]) -> tuple[str, bool]:
    t = row.get("task_type", "sympy_translate")
    if t in {"sympy_verify_solution", "sympy_prove_identity"}:
        return (row.get("eval_mode") or "bool_eq"), True
    if t == "sympy_verify_step":
        return "exact", True
    if t == "sympy_word_problem":
        return row.get("eval_mode", "expr_eq"), True
    return row.get("eval_mode", "expr_eq"), False


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased Chen et al. (2021) estimator for pass@k given n samples and c passes."""
    if n <= 0 or k <= 0:
        return 0.0
    k_eff = min(k, n)
    if n - c < k_eff:
        return 1.0
    return 1.0 - math.comb(n - c, k_eff) / math.comb(n, k_eff)


def _row_hashes(row: dict[str, Any]) -> tuple[str, str]:
    norm = row if row.get("sympy_code") else {**row, "sympy_code": row.get("target", "")}
    return dedup_hash(norm), problem_hash(norm)


def _collect_exclusions(paths: list[Path]) -> tuple[set[str], set[str]]:
    d_hashes: set[str] = set()
    p_hashes: set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        for row in load_jsonl(p):
            dh, ph = _row_hashes(row)
            d_hashes.add(dh)
            p_hashes.add(ph)
    return d_hashes, p_hashes


def prepare_unseen_seeds(
    input_paths: list[Path],
    exclude_paths: list[Path],
    target_count: int = 1200,
    max_prog_share: float = 0.10,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    excl_d, excl_p = _collect_exclusions(exclude_paths)

    seen_d: set[str] = set()
    seen_p: set[str] = set()
    natural_pool: list[dict[str, Any]] = []
    prog_pool: list[dict[str, Any]] = []
    dropped = Counter()

    for path in input_paths:
        if not path.exists():
            continue
        for row in load_jsonl(path):
            src = str(row.get("seed_source") or row.get("source") or "unknown")
            if src in SEEN_SOURCES:
                dropped["seen_source_filtered"] += 1
                continue
            dh, ph = _row_hashes(row)
            if dh in excl_d or ph in excl_p:
                dropped["leakage_excluded"] += 1
                continue
            if dh in seen_d or ph in seen_p:
                dropped["duplicate"] += 1
                continue
            seen_d.add(dh)
            seen_p.add(ph)
            if src in PROG_SOURCES:
                prog_pool.append(row)
            else:
                natural_pool.append(row)

    rng.shuffle(natural_pool)
    rng.shuffle(prog_pool)

    max_prog = int(round(target_count * max_prog_share))
    selected_nat = natural_pool[:target_count]
    remaining = max(0, target_count - len(selected_nat))
    selected_prog = prog_pool[: min(remaining, max_prog)]
    # If natural_pool alone fills target_count, still allow up to max_prog only if requested
    selected = selected_nat + selected_prog
    rng.shuffle(selected)

    summary = {
        "total_selected": len(selected),
        "natural_count": len(selected_nat),
        "programmatic_count": len(selected_prog),
        "programmatic_share_pct": round(100.0 * len(selected_prog) / max(1, len(selected)), 2),
        "by_task": dict(Counter(r.get("task_type", "unknown") for r in selected)),
        "by_lang": dict(Counter(r.get("lang", "unknown") for r in selected)),
        "by_seed_source": dict(Counter(r.get("seed_source", "unknown") for r in selected)),
        "dropped": dict(dropped),
    }
    return selected, summary


def _verify_one_candidate(args: tuple[str, str | None, str, bool, float]) -> dict[str, Any]:
    code, expected_repr, eval_mode, req_sp, timeout_s = args
    return verify_sympy_code(
        code,
        expected_repr=expected_repr,
        eval_mode=eval_mode,
        timeout_s=timeout_s,
        require_sympy_verify=req_sp,
        check_counterfactual=(eval_mode == "bool_eq"),
        forbid_caret=True,
    )


def score_rollouts_file(
    seeds_path: Path,
    rollouts_path: Path,
    timeout_s: float = 4.0,
    workers: int = 8,
) -> dict[str, Any]:
    seeds = {r["id"]: r for r in load_jsonl(seeds_path)}
    rollouts_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in load_jsonl(rollouts_path):
        rid = str(row.get("id", ""))
        if rid not in seeds:
            continue
        # Support both flat per-sample rows (t5gemma2-bench) and grouped {"samples": [...]} rows
        if isinstance(row.get("samples"), list):
            for idx, s in enumerate(row["samples"]):
                text = s.get("prediction", s.get("text", "")) if isinstance(s, dict) else str(s)
                is_greedy = bool(s.get("is_greedy", idx == 0)) if isinstance(s, dict) else (idx == 0)
                rollouts_by_id[rid].append({"prediction": text, "is_greedy": is_greedy, "sample_idx": idx})
        else:
            is_greedy = bool(row.get("is_greedy", row.get("sample_idx", 0) == 0))
            rollouts_by_id[rid].append(
                {
                    "prediction": row.get("prediction", ""),
                    "is_greedy": is_greedy,
                    "sample_idx": int(row.get("sample_idx", len(rollouts_by_id[rid]))),
                }
            )

    jobs: list[tuple[str, int, tuple[str, str | None, str, bool, float]]] = []
    for rid, cands in rollouts_by_id.items():
        seed_row = seeds[rid]
        eval_mode, req_sp = _eval_mode_and_req(seed_row)
        exp = seed_row.get("expected_repr")
        for idx, cand in enumerate(cands):
            jobs.append((rid, idx, (cand["prediction"], exp, eval_mode, req_sp, timeout_s)))

    results_map: dict[tuple[str, int], dict[str, Any]] = {}
    if workers > 1 and len(jobs) > 16:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            verdicts = list(ex.map(_verify_one_candidate, [j[2] for j in jobs], chunksize=16))
        for (rid, idx, _), res in zip(jobs, verdicts):
            results_map[(rid, idx)] = res
    else:
        for rid, idx, payload in jobs:
            results_map[(rid, idx)] = _verify_one_candidate(payload)

    by_task: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    by_lang: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    overall = defaultdict(float)
    zero_pass_ids: list[str] = []
    fail_reasons = Counter()

    for rid, cands in rollouts_by_id.items():
        seed_row = seeds[rid]
        task = seed_row.get("task_type", "unknown")
        lang = seed_row.get("lang", "unknown")
        n = len(cands)
        passes = 0
        greedy_pass = 0
        for idx, cand in enumerate(cands):
            res = results_map[(rid, idx)]
            ok = res.get("verdict") == "PASS"
            if ok:
                passes += 1
                if cand["is_greedy"]:
                    greedy_pass = 1
            else:
                fail_reasons[str(res.get("verdict_reason") or res.get("error") or "fail")[:60]] += 1

        if passes == 0:
            zero_pass_ids.append(rid)

        p1 = estimate_pass_at_k(n, passes, 1)
        p4 = estimate_pass_at_k(n, passes, 4)
        p8 = estimate_pass_at_k(n, passes, 8)
        p16 = estimate_pass_at_k(n, passes, 16)

        for bucket in (overall, by_task[task], by_lang[lang]):
            bucket["n_prompts"] += 1
            bucket["greedy_pass"] += greedy_pass
            bucket["pass@1"] += p1
            bucket["pass@4"] += p4
            bucket["pass@8"] += p8
            bucket["pass@16"] += p16
            bucket["zero_pass"] += 1 if passes == 0 else 0

    def _finalize(b: dict[str, float]) -> dict[str, Any]:
        np = max(1, int(b["n_prompts"]))
        g = 100.0 * b["greedy_pass"] / np
        p1 = 100.0 * b["pass@1"] / np
        p4 = 100.0 * b["pass@4"] / np
        p8 = 100.0 * b["pass@8"] / np
        p16 = 100.0 * b["pass@16"] / np
        zp = 100.0 * b["zero_pass"] / np
        return {
            "n_prompts": int(b["n_prompts"]),
            "greedy_pct": round(g, 2),
            "pass@1_pct": round(p1, 2),
            "pass@4_pct": round(p4, 2),
            "pass@8_pct": round(p8, 2),
            "pass@16_pct": round(p16, 2),
            "headroom_p16_minus_greedy_pp": round(p16 - g, 2),
            "zero_pass_pct": round(zp, 2),
        }

    overall_fin = _finalize(overall)
    headroom = overall_fin["headroom_p16_minus_greedy_pp"]
    zero_pct = overall_fin["zero_pass_pct"]
    if headroom >= 15.0 and zero_pct <= 35.0:
        rec = "HIGH_RFT_HEADROOM: Run Arm B (Hybrid RFT) vs Arm A (Scaled DPO v6) head-to-head."
    elif zero_pct > 35.0:
        rec = "HIGH_ZERO_PASS: Base model lacks capability on many unseen prompts — prioritize Hybrid RFT with 40-50% teacher # CoT rescue + SFT v5."
    else:
        rec = "MODERATE_HEADROOM: Run Arm A (Scaled DPO v6) vs Arm B (Hybrid RFT) bake-off and prioritize SFT v5 data scaling."

    return {
        "overall": overall_fin,
        "by_task": {k: _finalize(v) for k, v in sorted(by_task.items())},
        "by_lang": {k: _finalize(v) for k, v in sorted(by_lang.items())},
        "top_failure_reasons": fail_reasons.most_common(20),
        "zero_pass_count": len(zero_pass_ids),
        "recommendation": rec,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare-seeds", help="Build 100% unseen Phase 0 seed file")
    p_prep.add_argument("--inputs", nargs="+", type=Path, default=[Path("data/dpo_v5_1b/seed_prompts_dpo.jsonl")])
    p_prep.add_argument(
        "--exclude",
        nargs="*",
        type=Path,
        default=[
            Path("data/train_v4_sympy.jsonl"),
            Path("data/val_v4_sympy.jsonl"),
            Path("data/benchmark_v3.jsonl"),
            Path("data/benchmark_v4_hard_open.jsonl"),
        ],
    )
    p_prep.add_argument("--target-count", type=int, default=1200)
    p_prep.add_argument("--max-prog-share", type=float, default=0.10)
    p_prep.add_argument("--seed", type=int, default=42)
    p_prep.add_argument("--out", type=Path, default=Path("data/phase0_unseen_seeds.jsonl"))
    p_prep.add_argument("--summary-out", type=Path, default=Path("results/phase0_unseen_seeds_summary.json"))

    p_score = sub.add_parser("score-rollouts", help="Score K=16 unseen rollouts and report pass@K ceiling")
    p_score.add_argument("--seeds", type=Path, required=True)
    p_score.add_argument("--rollouts", type=Path, required=True)
    p_score.add_argument("--timeout-s", type=float, default=4.0)
    p_score.add_argument("--workers", type=int, default=8)
    p_score.add_argument("--out", type=Path, default=Path("results/phase0_unseen_ceiling_report.json"))

    args = parser.parse_args()
    if args.cmd == "prepare-seeds":
        rows, summary = prepare_unseen_seeds(
            input_paths=args.inputs,
            exclude_paths=args.exclude,
            target_count=args.target_count,
            max_prog_share=args.max_prog_share,
            seed=args.seed,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {len(rows)} unseen seeds -> {args.out}")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        report = score_rollouts_file(
            seeds_path=args.seeds,
            rollouts_path=args.rollouts,
            timeout_s=args.timeout_s,
            workers=args.workers,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(report["overall"], indent=2))
        print("Recommendation:", report["recommendation"])
        print(f"Full report written -> {args.out}")


if __name__ == "__main__":
    main()
