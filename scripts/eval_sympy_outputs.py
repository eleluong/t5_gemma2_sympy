#!/usr/bin/env python3
"""Evaluate model-predicted SymPy code against `data/sympy_tasks.jsonl` with per-category,
per-difficulty, and error-taxonomy breakdowns."""

from __future__ import annotations

import argparse
import ast
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def normalize_code(s: str) -> str:
    return "\n".join(line.strip() for line in s.strip().splitlines() if line.strip())


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, default=Path("data/sympy_tasks.jsonl"))
    parser.add_argument("--preds", type=Path, required=True)
    args = parser.parse_args()

    tasks = {row["id"]: row for row in load_jsonl(args.tasks)}
    preds = load_jsonl(args.preds)

    try:
        import sympy as sp  # type: ignore

        has_sympy = True
        base_eval_ns: dict[str, Any] = dict(vars(sp))
        base_eval_ns.update(
            {
                "x": sp.Symbol("x"),
                "y": sp.Symbol("y"),
                "z": sp.Symbol("z"),
                "k": sp.Symbol("k"),
                "C1": sp.Symbol("C1"),
                "C2": sp.Symbol("C2"),
            }
        )
    except ModuleNotFoundError:
        sp = None
        has_sympy = False
        base_eval_ns = {}

    syntax_ok = 0
    exec_ok = 0
    exact_match = 0
    sym_ok = 0
    caret_errors = 0

    by_cat: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "syntax": 0, "sym": 0})
    by_diff: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "syntax": 0, "sym": 0})

    for row in preds:
        tid = row["id"]
        pred = row.get("prediction", "")
        gold = tasks.get(tid)
        if gold is None:
            continue

        cat = gold["category"]
        diff = gold["difficulty"]
        by_cat[cat]["n"] += 1
        by_diff[diff]["n"] += 1

        if "^" in pred:
            caret_errors += 1

        if normalize_code(pred) == normalize_code(gold["sympy_code"]):
            exact_match += 1
        try:
            ast.parse(pred)
            syntax_ok += 1
            by_cat[cat]["syntax"] += 1
            by_diff[diff]["syntax"] += 1
        except SyntaxError:
            continue

        if has_sympy:
            ns: dict[str, Any] = {}
            try:
                exec(pred, ns)  # noqa: S102
                if "result" not in ns:
                    continue
                exec_ok += 1
                res = ns["result"]
                eval_ns = dict(base_eval_ns)
                eval_ns.update({k: v for k, v in ns.items() if not k.startswith("__")})
                exp = eval(gold["expected_repr"], eval_ns)  # noqa: S307
                mode = gold["eval_mode"]
                if mode == "expr_eq":
                    ok = sp.simplify(res - exp) == 0
                elif mode == "set_eq":
                    ok = set(res) == set(exp)
                elif mode == "dict_eq":
                    ok = dict(res) == dict(exp)
                elif mode == "ode_eq":
                    ok = str(res) == str(exp)
                else:
                    ok = res == exp
                if ok:
                    sym_ok += 1
                    by_cat[cat]["sym"] += 1
                    by_diff[diff]["sym"] += 1
            except Exception:  # noqa: BLE001
                pass

    n = len(preds)
    pct = lambda k, d: f"{(100.0 * k / d):.1f}%" if d else "0.0%"
    print(f"=== SymPy Model Evaluation ({args.preds.name}) ===")
    print(f"Evaluated:          {n}")
    print(f"AST Syntax Valid:   {syntax_ok}/{n} ({pct(syntax_ok, n)})")
    print(f"SymPy Exec Valid:   {exec_ok}/{n} ({pct(exec_ok, n)})")
    print(f"Symbolic Match:     {sym_ok}/{n} ({pct(sym_ok, n)})")
    print(f"Exact Code Match:   {exact_match}/{n} ({pct(exact_match, n)})")
    print(f"Caret ('^') Usage:  {caret_errors}/{n}")

    print("\n--- By Difficulty ---")
    for d in ["easy", "medium", "hard"]:
        if d in by_diff:
            s = by_diff[d]
            print(f"  {d:<8} n={s['n']:2d}  syntax={s['syntax']:2d}/{s['n']:2d}  sym_match={s['sym']:2d}/{s['n']:2d} ({pct(s['sym'], s['n'])})")

    print("\n--- By Category ---")
    for c in sorted(by_cat):
        s = by_cat[c]
        print(f"  {c:<22} n={s['n']:2d}  syntax={s['syntax']:2d}/{s['n']:2d}  sym_match={s['sym']:2d}/{s['n']:2d} ({pct(s['sym'], s['n'])})")


if __name__ == "__main__":
    main()
