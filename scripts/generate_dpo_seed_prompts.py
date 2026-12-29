#!/usr/bin/env python3
"""Zero-leakage seed prompt generator for offline 1B DPO rollout mining.

Combines two complementary sources of verifiable mechanical SymPy prompts:
1. Fresh unseen programmatic bilingual (EN/VI) math problems generated via
   `generate_programmatic_data.py` with a new seed, strictly deduplicated against
   `train_v3.jsonl`, `val_v3.jsonl`, and `benchmark_v3.jsonl` (forces genuine
   generalization errors rather than memorized SFT prompts).
2. Stratified hard/diverse mechanical prompts from `train_v3.jsonl` (covering
   rich LLM-authored word problems, step verification, ODEs, and geometry),
   strictly checked for zero leakage against `val_v3.jsonl` and `benchmark_v3.jsonl`.

Every emitted seed prompt is verified with the hardened `sympy_verifier.py`
(`verdict == "PASS"`) and written in a format directly consumable by Rust
`t5gemma2-bench --num-samples K --include-greedy`.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_programmatic_data import SEED_GENERATORS, expand_seed_multiview  # noqa: E402
from prompts import sample_diverse_prompt  # noqa: E402
from sympy_verifier import (  # noqa: E402
    dedup_hash,
    load_jsonl,
    problem_hash,
    verify_sympy_code,
)

MECHANICAL_TASKS = {
    "sympy_solve",
    "sympy_translate",
    "sympy_latex_to_sympy",
    "sympy_fix",
    "sympy_verify_solution",
    "sympy_verify_step",
    "sympy_prove_identity",
    "sympy_word_problem",
}

# Benchmark_v3-aligned mechanical task weights (avoid starving solve/latex_to_sympy
# or overweighting word_problem/verify_step)
DEFAULT_TRAIN_TASK_WEIGHTS = {
    "sympy_solve": 1.5,
    "sympy_verify_solution": 1.5,
    "sympy_word_problem": 1.2,
    "sympy_translate": 1.2,
    "sympy_latex_to_sympy": 1.3,
    "sympy_prove_identity": 1.2,
    "sympy_fix": 1.3,
    "sympy_verify_step": 0.9,
}

COMPLEXITY_WEIGHTS = {
    "L5_extreme": 0.30,
    "L4_synthesis": 0.30,
    "L3_constrained": 0.25,
    "L2_multistep": 0.15,
}


def _eval_mode_and_req(row: dict[str, Any]) -> tuple[str, bool]:
    t = row.get("task_type", "sympy_translate")
    if t in {"sympy_verify_solution", "sympy_prove_identity"}:
        return (row.get("eval_mode") or "bool_eq"), True
    if t == "sympy_verify_step":
        return "exact", True
    if t == "sympy_word_problem":
        return row.get("eval_mode", "expr_eq"), True
    return row.get("eval_mode", "expr_eq"), False


def _verify_gold_row(row: dict[str, Any], timeout_s: float) -> bool:
    code = row.get("target") or row.get("sympy_code", "")
    eval_mode, req_sp = _eval_mode_and_req(row)
    res = verify_sympy_code(
        code,
        expected_repr=row.get("expected_repr"),
        eval_mode=eval_mode,
        timeout_s=timeout_s,
        require_sympy_verify=req_sp,
        check_counterfactual=(eval_mode == "bool_eq"),
        forbid_caret=True,
    )
    if res["verdict"] != "PASS":
        return False
    if row.get("task_type") == "sympy_fix" and row.get("buggy_code"):
        bres = verify_sympy_code(
            row["buggy_code"],
            expected_repr=row.get("expected_repr"),
            eval_mode=eval_mode,
            timeout_s=timeout_s,
            forbid_caret=True,
        )
        if bres["verdict"] == "PASS":
            return False
    return True


def _collect_exclusion_sets(paths: list[Path]) -> tuple[set[str], set[str], set[str]]:
    d_hashes: set[str] = set()
    p_hashes: set[str] = set()
    groups: set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        for row in load_jsonl(p):
            d_hashes.add(dedup_hash(row))
            p_hashes.add(problem_hash(row))
            gid = row.get("problem_group_id")
            if gid:
                groups.add(str(gid))
    return d_hashes, p_hashes, groups


def generate_fresh_programmatic(
    target_count: int,
    seed: int,
    views_per_seed: int,
    excl_dedup: set[str],
    excl_prob: set[str],
    timeout_s: float,
    verify: bool,
) -> tuple[list[dict[str, Any]], int]:
    if target_count <= 0:
        return [], 0

    rng = random.Random(seed)
    funcs = [f for f, _ in SEED_GENERATORS]
    # Round-robin through a shuffled cycle of ALL generators so every topic/template gets even coverage
    cycle: list[Any] = []

    accepted: list[dict[str, Any]] = []
    seen_d = set(excl_dedup)
    seen_p = set(excl_prob)
    counter = 0
    group_idx = 0
    rejected = 0
    attempts = 0
    max_attempts = target_count * 12

    def next_id() -> str:
        nonlocal counter
        rid = f"dpo_prog_{counter:05d}"
        counter += 1
        return rid

    while len(accepted) < target_count and attempts < max_attempts:
        attempts += 1
        if not cycle:
            cycle = list(funcs)
            rng.shuffle(cycle)
        gen_fn = cycle.pop()
        try:
            seed_obj = gen_fn(rng)
        except Exception:  # noqa: BLE001
            rejected += 1
            continue

        group_id = f"grp_dpo_prog_{group_idx:05d}"
        group_idx += 1
        views = expand_seed_multiview(
            seed_obj,
            group_id=group_id,
            rng=rng,
            next_id_fn=next_id,
            max_views=views_per_seed,
        )
        for row in views:
            if len(accepted) >= target_count:
                break
            if row.get("task_type") not in MECHANICAL_TASKS:
                continue
            dh = dedup_hash(row)
            ph = problem_hash(row)
            if dh in seen_d or ph in seen_p:
                rejected += 1
                continue
            if verify and not _verify_gold_row(row, timeout_s=timeout_s):
                rejected += 1
                continue
            seen_d.add(dh)
            seen_p.add(ph)
            row["seed_source"] = "fresh_programmatic"
            row["seed_tier"] = "programmatic_oracle"
            accepted.append(row)

    return accepted, rejected


def sample_hard_from_train(
    train_path: Path,
    target_count: int,
    seed: int,
    excl_dedup: set[str],
    excl_prob: set[str],
    excl_groups: set[str],
    timeout_s: float,
    verify: bool,
) -> tuple[list[dict[str, Any]], int]:
    if target_count <= 0 or not train_path.exists():
        return [], 0

    rng = random.Random(seed + 1337)
    rows = load_jsonl(train_path)
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    skipped = 0

    for row in rows:
        t = row.get("task_type")
        if t not in MECHANICAL_TASKS or row.get("eval_method", "mechanical") != "mechanical":
            continue
        dh = dedup_hash(row)
        ph = problem_hash(row)
        gid = row.get("problem_group_id")
        if dh in excl_dedup or ph in excl_prob or (gid and str(gid) in excl_groups):
            skipped += 1
            continue
        by_task[t].append(row)

    # Order each task pool using a balanced L3 (40%) / L2 (30%) / L4 (30%) interleave
    # so DPO sees the sweet spot where Pass@1 < Pass@K (not 100% L4).
    for t, pool in by_task.items():
        by_comp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in pool:
            by_comp[r.get("complexity", "L1_direct")].append(r)
        for c_list in by_comp.values():
            rng.shuffle(c_list)
        interleaved: list[dict[str, Any]] = []
        pattern = ["L5_extreme", "L4_synthesis", "L3_constrained", "L5_extreme", "L4_synthesis", "L3_constrained", "L2_multistep", "L4_synthesis", "L3_constrained", "L5_extreme"]
        while any(by_comp[c] for c in ("L2_multistep", "L3_constrained", "L4_synthesis", "L5_extreme")):
            progressed = False
            for c in pattern:
                if by_comp[c]:
                    interleaved.append(by_comp[c].pop())
                    progressed = True
            if not progressed:
                break
        # Append any remaining L1_direct rows at the end as fallback
        interleaved.extend(by_comp["L1_direct"])
        by_task[t] = interleaved

    # Allocate quotas across tasks using DEFAULT_TRAIN_TASK_WEIGHTS
    avail_tasks = [t for t in sorted(by_task) if by_task[t]]
    if not avail_tasks:
        return [], skipped
    total_w = sum(DEFAULT_TRAIN_TASK_WEIGHTS.get(t, 1.0) for t in avail_tasks)
    quotas = {
        t: max(1, int(round(target_count * DEFAULT_TRAIN_TASK_WEIGHTS.get(t, 1.0) / total_w)))
        for t in avail_tasks
    }

    accepted: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    # Pass 1: fill task quotas
    for t in avail_tasks:
        taken = 0
        for row in by_task[t]:
            if taken >= quotas[t] or len(accepted) >= target_count:
                break
            if row["id"] in seen_ids:
                continue
            if verify and not _verify_gold_row(row, timeout_s=timeout_s):
                skipped += 1
                continue
            seen_ids.add(row["id"])
            out_row = dict(row)
            out_row["seed_source"] = "train_v3_hard"
            accepted.append(out_row)
            taken += 1

    # Pass 2: top up from any remaining pool if quotas fell short
    if len(accepted) < target_count:
        leftovers = [r for t in avail_tasks for r in by_task[t] if r["id"] not in seen_ids]
        rng.shuffle(leftovers)
        for row in leftovers:
            if len(accepted) >= target_count:
                break
            if verify and not _verify_gold_row(row, timeout_s=timeout_s):
                skipped += 1
                continue
            seen_ids.add(row["id"])
            out_row = dict(row)
            out_row["seed_source"] = "train_v3_hard"
            accepted.append(out_row)

    return accepted, skipped


def generate_fresh_llm(
    target_count: int,
    cache_path: Path,
    seed: int,
    concurrency: int,
    llm_model: str | None,
    llm_tasks: list[str] | None,
    word_problem_ratio: float,
    dedup_files: list[Path],
    excl_dedup: set[str],
    excl_prob: set[str],
    excl_groups: set[str],
    timeout_s: float,
    verify: bool,
) -> tuple[list[dict[str, Any]], int]:
    """Generate brand-new unseen EN/VI mechanical problems via `generate_deepseek_data.py`
    (resumable via `cache_path`) and re-verify with the hardened `sympy_verifier.py`."""
    if target_count <= 0:
        return [], 0

    gen_script = Path(__file__).resolve().parent / "generate_deepseek_data.py"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_jsonl(cache_path) if cache_path.exists() else []

    if len(existing) < target_count:
        def _run_deepseek(out_p: Path, count: int, tasks_list: list[str], sub_seed: int) -> None:
            if count <= 0:
                return
            cmd = [
                sys.executable,
                str(gen_script),
                "--preset", "full",
                "--split", "train",
                "--out", str(out_p),
                "--target-count", str(count),
                "--chunk-size", str(min(100, max(12, count))),
                "--concurrency", str(concurrency),
                "--seed", str(sub_seed),
                "--timeout", str(timeout_s),
                "--tasks", *tasks_list,
                "--dedup-against", *[str(p) for p in dedup_files if p.exists()],
            ]
            if llm_model:
                cmd += ["--model", llm_model]
            print("Running LLM seed generator:", " ".join(cmd))
            subprocess.run(cmd, check=True)

        if llm_tasks:
            _run_deepseek(cache_path, target_count, llm_tasks, seed)
        else:
            # Default: split into fresh unseen `sympy_word_problem` + remaining 7 mechanical tasks
            wp_target = int(round(target_count * max(0.0, min(1.0, word_problem_ratio))))
            other_tasks = sorted(MECHANICAL_TASKS - {"sympy_word_problem"})
            wp_cache = cache_path.with_name(cache_path.stem + "_word.jsonl")
            other_cache = cache_path.with_name(cache_path.stem + "_other.jsonl")
            _run_deepseek(wp_cache, wp_target, ["sympy_word_problem"], seed + 101)
            _run_deepseek(other_cache, target_count - wp_target, other_tasks, seed + 202)
            merged: list[dict[str, Any]] = []
            if wp_cache.exists():
                merged.extend(load_jsonl(wp_cache))
            if other_cache.exists():
                merged.extend(load_jsonl(other_cache))
            with cache_path.open("w", encoding="utf-8") as fh:
                for row in merged:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    raw_rows = load_jsonl(cache_path) if cache_path.exists() else []
    accepted: list[dict[str, Any]] = []
    seen_d = set(excl_dedup)
    seen_p = set(excl_prob)
    rejected = 0

    for idx, row in enumerate(raw_rows):
        if len(accepted) >= target_count:
            break
        if row.get("task_type") not in MECHANICAL_TASKS:
            rejected += 1
            continue
        dh = dedup_hash(row)
        ph = problem_hash(row)
        # Note: Do NOT filter fresh LLM rows by problem_group_id string because
        # generate_deepseek_data.py resets sequential `grp_train_00001` IDs on each run.
        if dh in seen_d or ph in seen_p:
            rejected += 1
            continue
        if verify and not _verify_gold_row(row, timeout_s=timeout_s):
            rejected += 1
            continue
        seen_d.add(dh)
        seen_p.add(ph)
        out_row = dict(row)
        out_row["id"] = f"dpo_llm_{idx:05d}"
        out_row["problem_group_id"] = f"grp_dpo_llm_{idx:05d}"
        out_row["seed_source"] = "fresh_llm"
        accepted.append(out_row)

    return accepted, rejected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/dpo_1b/seed_prompts_dpo.jsonl"))
    parser.add_argument("--fresh-llm-count", type=int, default=2000, help="Count of fresh unseen LLM-generated mechanical prompts (>=50%% default)")
    parser.add_argument("--llm-cache", type=Path, default=None, help="Resumable JSONL cache for fresh LLM prompts")
    parser.add_argument("--llm-concurrency", type=int, default=12)
    parser.add_argument("--llm-model", type=str, default=None, help="Optional LLM model override (else .env BASE_MODEL)")
    parser.add_argument("--llm-tasks", nargs="*", default=None, help="Optional subset of mechanical tasks for LLM generation")
    parser.add_argument("--llm-word-ratio", type=float, default=0.15, help="Fraction of fresh LLM prompts dedicated to unseen sympy_word_problem")
    parser.add_argument("--fresh-programmatic", type=int, default=1000, help="Count of fresh unseen programmatic prompts")
    parser.add_argument("--from-train-count", type=int, default=1000, help="Count of hard/diverse prompts sampled from train_v3")
    parser.add_argument("--train-file", type=Path, default=Path("data/train_v4_sympy.jsonl"))
    parser.add_argument(
        "--exclude-files",
        type=Path,
        nargs="*",
        default=[
            Path("data/val_v4_sympy.jsonl"),
            Path("data/benchmark_v3.jsonl"),
            Path("data/benchmark_v4_hard_open.jsonl"),
        ],
    )
    parser.add_argument("--diverse-prompts", action="store_true", default=True, help="Re-render DPO seeds across N-template pool (structured/headerless/open-ended)")
    parser.add_argument("--views-per-seed", type=int, default=1)
    parser.add_argument("--seed", type=int, default=202601)
    parser.add_argument("--timeout", type=float, default=3.0)
    parser.add_argument("--no-verify", action="store_true", help="Skip SymPy verification of gold targets (not recommended)")
    parser.add_argument(
        "--dual-verify-llm",
        action="store_true",
        help="Run Stage-1 independent blind-solver + well-posedness dual-verification on non-programmatic seeds",
    )
    args = parser.parse_args()

    t0 = time.time()
    # Hard leakage barrier: NEVER overlap val_v3 or benchmark_v3
    leak_d, leak_p, leak_g = _collect_exclusion_sets(args.exclude_files)
    # For fresh prompts (LLM & programmatic), ALSO exclude train_v3 so they are 100% unseen
    train_d, train_p, train_g = _collect_exclusion_sets([args.train_file])
    unseen_excl_d = leak_d | train_d
    unseen_excl_p = leak_p | train_p
    unseen_excl_g = leak_g | train_g

    llm_cache = args.llm_cache or (args.out.parent / "llm_fresh_seeds.jsonl")
    llm_rows, llm_rej = generate_fresh_llm(
        target_count=args.fresh_llm_count,
        cache_path=llm_cache,
        seed=args.seed,
        concurrency=args.llm_concurrency,
        llm_model=args.llm_model,
        llm_tasks=args.llm_tasks,
        word_problem_ratio=args.llm_word_ratio,
        dedup_files=[args.train_file, *args.exclude_files],
        excl_dedup=unseen_excl_d,
        excl_prob=unseen_excl_p,
        excl_groups=unseen_excl_g,
        timeout_s=args.timeout,
        verify=(not args.no_verify),
    )

    # Also exclude newly generated LLM hashes from fresh programmatic
    for r in llm_rows:
        unseen_excl_d.add(dedup_hash(r))
        unseen_excl_p.add(problem_hash(r))

    fresh_rows, fresh_rej = generate_fresh_programmatic(
        target_count=args.fresh_programmatic,
        seed=args.seed,
        views_per_seed=args.views_per_seed,
        excl_dedup=unseen_excl_d,
        excl_prob=unseen_excl_p,
        timeout_s=args.timeout,
        verify=(not args.no_verify),
    )

    train_rows, train_skip = sample_hard_from_train(
        train_path=args.train_file,
        target_count=args.from_train_count,
        seed=args.seed,
        excl_dedup=leak_d,
        excl_prob=leak_p,
        excl_groups=leak_g,
        timeout_s=args.timeout,
        verify=(not args.no_verify),
    )

    combined = llm_rows + fresh_rows + train_rows
    if args.diverse_prompts:
        prng = random.Random(args.seed + 777)
        for row in combined:
            if row.get("preserve_prompt") and row.get("prompt"):
                continue
            p_txt, p_style = sample_diverse_prompt(
                row["task_type"],
                row.get("lang", "en"),
                row,
                rng=prng,
                structured_prob=0.40,
                headerless_prob=0.30,
            )
            row["prompt"] = p_txt
            row["prompt_style"] = p_style
    random.Random(args.seed).shuffle(combined)

    stage1_audit: dict[str, Any] | None = None
    if args.dual_verify_llm and combined:
        import asyncio
        from judge_dpo_candidates import verify_seeds_blind_async

        cache_p = args.out.with_name(args.out.stem + "_stage1_judge_cache.jsonl")
        admitted, rejected_seeds, stage1_audit = asyncio.run(
            verify_seeds_blind_async(
                combined,
                model_override=args.llm_model,
                concurrency=args.llm_concurrency,
                timeout_s=args.timeout,
                cache_path=cache_p,
            )
        )
        rej_path = args.out.with_name(args.out.stem + "_stage1_rejected.jsonl")
        rej_path.parent.mkdir(parents=True, exist_ok=True)
        with rej_path.open("w", encoding="utf-8") as rfh:
            for r in rejected_seeds:
                rfh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(
            f"[Stage-1 Dual-Verify] Admitted {len(admitted)}/{len(combined)} "
            f"({stage1_audit['admit_rate_pct']}%) | rejected={len(rejected_seeds)} -> {rej_path}"
        )
        combined = admitted
    else:
        for row in combined:
            row.setdefault(
                "seed_tier",
                "programmatic_oracle" if row.get("seed_source") == "fresh_programmatic" else "unverified_llm",
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for row in combined:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    llm_pct = (100.0 * len(llm_rows) / len(combined)) if combined else 0.0
    summary = {
        "out": str(args.out),
        "total_prompts": len(combined),
        "fresh_llm": len(llm_rows),
        "fresh_llm_pct": round(llm_pct, 1),
        "fresh_llm_rejected": llm_rej,
        "fresh_programmatic": len(fresh_rows),
        "fresh_rejected": fresh_rej,
        "from_train_hard": len(train_rows),
        "train_skipped": train_skip,
        "by_source": dict(Counter(r["seed_source"] for r in combined)),
        "by_seed_tier": dict(Counter(r.get("seed_tier", "unknown") for r in combined)),
        "by_task_type": dict(Counter(r["task_type"] for r in combined)),
        "by_lang": dict(Counter(r.get("lang", "en") for r in combined)),
        "by_level": dict(Counter(r.get("level", "unknown") for r in combined)),
        "by_complexity": dict(Counter(r.get("complexity", "unknown") for r in combined)),
        "stage1_dual_verify": stage1_audit,
        "elapsed_s": round(time.time() - t0, 2),
    }
    summary_path = args.out.with_name(args.out.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"=== DPO Seed Prompts Generated ===\n"
        f"Saved:      {len(combined)} prompts -> {args.out} ({summary['elapsed_s']}s)\n"
        f"Sources:    {summary['by_source']} (fresh_llm={llm_pct:.1f}%, llm_rej={llm_rej}, prog_rej={fresh_rej}, train_skip={train_skip})\n"
        f"By task:    {summary['by_task_type']}\n"
        f"By lang:    {summary['by_lang']}\n"
        f"By level:   {summary['by_level']}\n"
        f"Complexity: {summary['by_complexity']}"
    )


if __name__ == "__main__":
    main()
