#!/usr/bin/env python3
"""Merge, deduplicate, group-safely split, and audit multi-track SymPy datasets.

Guarantees zero leakage across train / val / benchmark splits by:
1. Merging rows sharing either `problem_group_id` OR canonical `problem_hash` (via union-find).
2. Deduplicating exact/near-exact rows via `dedup_hash`.
3. Optionally excluding any problem groups present in held-out legacy benchmarks
   (`--exclude-against data/benchmark_en_vi_200.jsonl data/sympy_tasks.jsonl`).
4. Stratifying `benchmark` and `val` splits across `(lang, level, task_type)` while
   keeping every group strictly inside a single split.
5. Running an explicit post-split leakage check and emitting a summary report.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sympy_verifier import dedup_hash, load_jsonl, problem_hash  # noqa: E402


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
            return x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize_split(name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_lang = Counter(r.get("lang", "unknown") for r in rows)
    by_level = Counter(r.get("level", "unknown") for r in rows)
    by_complexity = Counter(r.get("complexity", "unknown") for r in rows)
    by_task = Counter(r.get("task_type", "unknown") for r in rows)
    by_skill = Counter(r.get("skill", "unknown") for r in rows)
    by_style = Counter(r.get("notation_style", "unknown") for r in rows)
    groups = len({r.get("problem_group_id", r.get("id")) for r in rows})
    k12 = by_level.get("k12_middle", 0) + by_level.get("k12_high", 0)
    k12_pct = (100.0 * k12 / len(rows)) if rows else 0.0
    return {
        "name": name,
        "count": len(rows),
        "groups": groups,
        "k12_pct": round(k12_pct, 1),
        "by_lang": dict(sorted(by_lang.items())),
        "by_level": dict(sorted(by_level.items())),
        "by_complexity": dict(sorted(by_complexity.items())),
        "by_task": dict(sorted(by_task.items())),
        "by_skill": dict(sorted(by_skill.items())),
        "by_style": dict(sorted(by_style.items())),
    }


def print_summary(summary: dict[str, Any]) -> None:
    print(
        f"\n--- {summary['name']} (n={summary['count']}, groups={summary['groups']}, K-12={summary['k12_pct']}%) ---\n"
        f"  lang:       {summary['by_lang']}\n"
        f"  level:      {summary['by_level']}\n"
        f"  complexity: {summary['by_complexity']}\n"
        f"  task:       {summary['by_task']}\n"
        f"  style:      {summary['by_style']}"
    )


def select_eval_groups(
    groups: list[list[dict[str, Any]]],
    target_rows: int,
    rng: random.Random,
    max_per_group: int,
) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]]]:
    """Greedily pick diverse groups to hit `target_rows` with balanced (lang, level, task)."""
    if target_rows <= 0 or not groups:
        return [], groups

    selected_rows: list[dict[str, Any]] = []
    remaining: list[list[dict[str, Any]]] = []
    # Track counts of (lang, level, task_type) to prefer underrepresented strata
    strata_counts: Counter[tuple[str, str, str]] = Counter()
    lang_counts: Counter[str] = Counter()

    pool = list(groups)
    rng.shuffle(pool)

    # Multi-pass greedy selection: prefer smallest stratum count
    unused_indices = set(range(len(pool)))
    while len(selected_rows) < target_rows and unused_indices:
        # Sample a candidate window for speed on large datasets
        cand_indices = list(unused_indices)
        if len(cand_indices) > 200:
            cand_indices = rng.sample(cand_indices, 200)

        best_idx = None
        best_score = float("inf")
        for idx in cand_indices:
            g = pool[idx]
            # Score by average rarity of rows we would take from this group
            take = g[:max_per_group] if max_per_group > 0 else g
            score = sum(
                strata_counts[(r.get("lang", "en"), r.get("level", "unknown"), r.get("task_type", "unknown"))] * 2.0
                + lang_counts[r.get("lang", "en")] * 0.25
                for r in take
            ) / max(1, len(take))
            if score < best_score:
                best_score = score
                best_idx = idx

        if best_idx is None:
            break
        unused_indices.remove(best_idx)
        g = pool[best_idx]
        rng.shuffle(g)
        take = g[:max_per_group] if max_per_group > 0 else g
        # Ensure we don't overshoot target_rows by more than needed
        need = target_rows - len(selected_rows)
        take = take[:need]
        for r in take:
            selected_rows.append(r)
            strata_counts[(r.get("lang", "en"), r.get("level", "unknown"), r.get("task_type", "unknown"))] += 1
            lang_counts[r.get("lang", "en")] += 1

    for idx in sorted(unused_indices):
        remaining.append(pool[idx])

    return selected_rows, remaining


def verify_no_leakage(splits: dict[str, list[dict[str, Any]]]) -> dict[str, int]:
    names = list(splits.keys())
    overlaps = {"dedup_hash": 0, "problem_hash": 0, "problem_group_id": 0}
    sets_dh = {n: {dedup_hash(r) for r in rows} for n, rows in splits.items()}
    sets_ph = {n: {problem_hash(r) for r in rows} for n, rows in splits.items()}
    sets_gid = {n: {str(r.get("problem_group_id", "")) for r in rows if r.get("problem_group_id")} for n, rows in splits.items()}

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            overlaps["dedup_hash"] += len(sets_dh[a] & sets_dh[b])
            overlaps["problem_hash"] += len(sets_ph[a] & sets_ph[b])
            overlaps["problem_group_id"] += len(sets_gid[a] & sets_gid[b])
    return overlaps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True, help="Input JSONL files to merge")
    parser.add_argument("--train-out", type=Path, required=True)
    parser.add_argument("--val-out", type=Path, required=True)
    parser.add_argument("--bench-out", type=Path, required=True)
    parser.add_argument("--val-size", type=int, default=600)
    parser.add_argument("--bench-size", type=int, default=600)
    parser.add_argument("--max-per-group-eval", type=int, default=1, help="Max rows per problem_group_id in val/bench (0=all)")
    parser.add_argument("--exclude-against", type=Path, nargs="*", default=[], help="Held-out JSONLs to exclude by problem_hash/group_id")
    parser.add_argument("--check-token-len", action="store_true")
    parser.add_argument("--tokenizer-model", type=str, default="google/t5gemma-2-270m-270m")
    parser.add_argument("--max-input-len", type=int, default=512)
    parser.add_argument("--max-target-len", type=int, default=256)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    tokenizer = None
    if args.check_token_len:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_model)

    # Load exclusion hashes from legacy held-out benchmarks
    excl_dh: set[str] = set()
    excl_ph: set[str] = set()
    excl_gid: set[str] = set()
    for ep in args.exclude_against:
        if ep.exists():
            for r in load_jsonl(ep):
                excl_dh.add(dedup_hash(r))
                excl_ph.add(problem_hash(r))
                if r.get("problem_group_id"):
                    excl_gid.add(str(r["problem_group_id"]))

    # Load, deduplicate, and filter inputs
    all_rows: list[dict[str, Any]] = []
    seen_dh: set[str] = set()
    stats = Counter()

    for inp in args.inputs:
        if not inp.exists():
            print(f"[WARN] Input not found, skipping: {inp}")
            continue
        rows = load_jsonl(inp)
        stats["total_read"] += len(rows)
        for r in rows:
            dh = dedup_hash(r)
            ph = problem_hash(r)
            gid = str(r.get("problem_group_id") or f"grp_legacy_{ph}")
            r["problem_group_id"] = gid

            if dh in seen_dh:
                stats["dropped_dup"] += 1
                continue
            if dh in excl_dh or ph in excl_ph or gid in excl_gid:
                stats["dropped_excluded"] += 1
                continue
            if tokenizer is not None:
                in_len = len(tokenizer(r["prompt"], add_special_tokens=True)["input_ids"])
                tgt = r.get("target") or r.get("sympy_code", "")
                tgt_len = len(tokenizer(tgt, add_special_tokens=False)["input_ids"]) + 1
                if in_len > args.max_input_len or tgt_len > args.max_target_len:
                    stats["dropped_too_long"] += 1
                    continue

            seen_dh.add(dh)
            all_rows.append(r)

    # Union-Find to merge any rows sharing either problem_group_id OR problem_hash
    uf = _UnionFind()
    for r in all_rows:
        g_key = f"gid:{r['problem_group_id']}"
        p_key = f"ph:{problem_hash(r)}"
        uf.union(g_key, p_key)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in all_rows:
        root = uf.find(f"gid:{r['problem_group_id']}")
        grouped[root].append(r)

    group_list = list(grouped.values())
    print(
        f"=== Merge & Group-Safe Split ===\n"
        f"Read: {stats['total_read']} | Kept: {len(all_rows)} | "
        f"Dups dropped: {stats['dropped_dup']} | Excluded: {stats['dropped_excluded']} | "
        f"Too long: {stats['dropped_too_long']} | Merged groups: {len(group_list)}"
    )

    bench_rows, rem_groups = select_eval_groups(group_list, args.bench_size, rng, args.max_per_group_eval)
    val_rows, train_groups = select_eval_groups(rem_groups, args.val_size, rng, args.max_per_group_eval)
    train_rows = [r for g in train_groups for r in g]
    rng.shuffle(train_rows)

    splits = {"train": train_rows, "val": val_rows, "benchmark": bench_rows}
    overlaps = verify_no_leakage(splits)
    print(f"Cross-split leakage check: {overlaps}")
    if any(v > 0 for v in overlaps.values()):
        raise SystemExit(f"ERROR: Cross-split leakage detected: {overlaps}")

    write_jsonl(args.train_out, train_rows)
    write_jsonl(args.val_out, val_rows)
    write_jsonl(args.bench_out, bench_rows)

    summaries = {name: summarize_split(name, rows) for name, rows in splits.items()}
    for s in summaries.values():
        print_summary(s)

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(
                {
                    "inputs": [str(p) for p in args.inputs],
                    "outputs": {
                        "train": str(args.train_out),
                        "val": str(args.val_out),
                        "benchmark": str(args.bench_out),
                    },
                    "filter_stats": dict(stats),
                    "overlaps": overlaps,
                    "splits": summaries,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"\nSaved split report to {args.report}")


if __name__ == "__main__":
    main()
