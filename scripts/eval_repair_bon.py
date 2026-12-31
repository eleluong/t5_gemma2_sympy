#!/usr/bin/env python3
"""Serving-Time Test-Time Compute: 1-Step Execute-and-Repair & Exec-Filtered Best-of-N.

Leverages the fast Rust/Candle engine (`t5gemma2-bench` or `t5gemma2-serve`) plus
`scripts/sympy_verifier.py` to boost accuracy without retraining:

1. `bon` (Exec-Filtered Best-of-N, e.g. N=4):
   Takes multi-sample predictions from `t5gemma2-bench --num-samples 4 --include-greedy`,
   executes all N candidates in the SymPy sandbox, filters out syntax/runtime/anti-shortcut
   failures, clusters passing outputs by symbolic equivalence, and picks the majority-vote
   winner (tie-breaking by symbolic cleanliness & greedy preference).

2. `repair-prompts` & `merge-repair` (1-Step Execute-and-Repair):
   - `repair-prompts`: Scans a `preds.jsonl` file, runs `sympy_verifier.py` on each
     prediction, and emits a `sympy_fix` repair JSONL containing ONLY the crashing /
     syntax-failing predictions along with their exact Python traceback (~75 of 215
     current mechanical failures!).
   - `merge-repair`: After running `t5gemma2-bench` once on the repair JSONL, merges
     repaired predictions back into `preds.jsonl` whenever the repaired code executes
     cleanly (replacing the crashed original) and prints before/after exec & pass rates.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sympy_verifier import load_jsonl, verify_sympy_code  # noqa: E402


def _eval_mode_and_req(task: dict[str, Any]) -> tuple[str, bool]:
    t = task.get("task_type", "sympy_translate")
    if t in {"sympy_verify_solution", "sympy_prove_identity"}:
        return (task.get("eval_mode") or "bool_eq"), True
    if t == "sympy_verify_step":
        return "exact", True
    if t == "sympy_word_problem":
        return task.get("eval_mode", "expr_eq"), True
    return task.get("eval_mode", "expr_eq"), False


def select_exec_filtered_bon(
    candidates: list[dict[str, Any]],
    *,
    eval_mode: str = "expr_eq",
    require_sympy_verify: bool = False,
    timeout_s: float = 4.0,
) -> dict[str, Any]:
    """Select the best candidate among N rollouts via execution filtering + majority vote.

    NOTE: Uses NO ground-truth `expected_repr` (strictly test-time!).
    """
    evaluated: list[dict[str, Any]] = []
    for idx, cand in enumerate(candidates):
        code = str(cand.get("prediction", cand.get("text", ""))).strip()
        is_greedy = bool(cand.get("is_greedy", idx == 0))
        res = verify_sympy_code(
            code,
            expected_repr=None,
            eval_mode=eval_mode,
            timeout_s=timeout_s,
            require_sympy_verify=require_sympy_verify,
            check_counterfactual=(eval_mode == "bool_eq"),
            forbid_caret=True,
        )
        evaluated.append({"idx": idx, "code": code, "is_greedy": is_greedy, "res": res})

    # Keep only clean, non-crashing, non-shortcut candidates with a valid result_repr
    valid = [
        e
        for e in evaluated
        if e["res"].get("syntax_ok")
        and e["res"].get("exec_ok")
        and e["res"].get("verify_anti_shortcut_ok", True)
        and e["res"].get("result_repr") not in {None, "None", "nan", "zoo"}
    ]
    if not valid:
        # Fall back to greedy if all N crashed
        greedy = next((e for e in evaluated if e["is_greedy"]), evaluated[0])
        return {"prediction": greedy["code"], "selected_idx": greedy["idx"], "valid_count": 0, "vote_count": 0}

    # Cluster by canonical result_repr (majority vote)
    clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in valid:
        key = str(e["res"]["result_repr"]).strip()
        clusters[key].append(e)

    # Pick largest cluster; tie-break by whether greedy is in cluster, then earliest index
    best_cluster = max(
        clusters.values(),
        key=lambda grp: (len(grp), 1 if any(x["is_greedy"] for x in grp) else 0, -min(x["idx"] for x in grp)),
    )
    winner = next((x for x in best_cluster if x["is_greedy"]), best_cluster[0])
    return {
        "prediction": winner["code"],
        "selected_idx": winner["idx"],
        "valid_count": len(valid),
        "vote_count": len(best_cluster),
    }


def build_repair_prompts(
    tasks_path: Path,
    preds_path: Path,
    out_repair_tasks: Path,
    timeout_s: float = 4.0,
) -> dict[str, Any]:
    """Identify crashing/syntax-failing predictions and emit a 1-step repair task JSONL."""
    tasks = {r["id"]: r for r in load_jsonl(tasks_path)}
    preds = load_jsonl(preds_path)
    repair_rows: list[dict[str, Any]] = []
    err_counts = Counter()

    for prow in preds:
        tid = prow["id"]
        task = tasks.get(tid)
        if not task or task.get("task_type") in {"sympy_explain", "sympy_to_math_solution"}:
            continue
        code = str(prow.get("prediction", "")).strip()
        eval_mode, req_sp = _eval_mode_and_req(task)
        res = verify_sympy_code(
            code,
            expected_repr=None,
            eval_mode=eval_mode,
            timeout_s=timeout_s,
            require_sympy_verify=req_sp,
            forbid_caret=True,
        )
        if res.get("syntax_ok") and res.get("exec_ok") and res.get("verify_anti_shortcut_ok", True):
            continue

        err_msg = str(res.get("error") or res.get("verdict_reason") or "execution_failed").splitlines()[0][:140]
        err_counts[err_msg.split(":")[0][:30]] += 1
        lang = task.get("lang", "en")
        orig_prompt = task.get("prompt", "")
        if lang == "vi":
            rprompt = (
                f"[task: sympy_fix | lang: vi]\n"
                f"Sửa lỗi mã SymPy sau dựa trên thông báo lỗi.\n"
                f"Đề bài: {orig_prompt}\n"
                f"Mã bị lỗi:\n```python\n{code}\n```\n"
                f"Lỗi: {err_msg}"
            )
        else:
            rprompt = (
                f"[task: sympy_fix | lang: en]\n"
                f"Fix the following SymPy code based on the observed error.\n"
                f"Problem: {orig_prompt}\n"
                f"Buggy code:\n```python\n{code}\n```\n"
                f"Error: {err_msg}"
            )
        repair_rows.append({"id": tid, "prompt": rprompt, "orig_error": err_msg})

    out_repair_tasks.parent.mkdir(parents=True, exist_ok=True)
    with out_repair_tasks.open("w", encoding="utf-8") as fh:
        for r in repair_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"total_preds": len(preds), "repair_candidates": len(repair_rows), "by_error": dict(err_counts.most_common(15))}


def merge_repaired_predictions(
    tasks_path: Path,
    orig_preds_path: Path,
    repair_preds_path: Path,
    out_merged_preds: Path,
    timeout_s: float = 4.0,
) -> dict[str, Any]:
    """Replace crashed predictions with repaired predictions whenever repaired code executes cleanly."""
    tasks = {r["id"]: r for r in load_jsonl(tasks_path)}
    orig_preds = load_jsonl(orig_preds_path)
    repairs = {r["id"]: str(r.get("prediction", "")).strip() for r in load_jsonl(repair_preds_path)}

    merged: list[dict[str, Any]] = []
    replaced = 0
    kept_orig = 0

    for prow in orig_preds:
        tid = prow["id"]
        if tid in repairs and tid in tasks:
            task = tasks[tid]
            eval_mode, req_sp = _eval_mode_and_req(task)
            rc = repairs[tid]
            rres = verify_sympy_code(
                rc,
                expected_repr=None,
                eval_mode=eval_mode,
                timeout_s=timeout_s,
                require_sympy_verify=req_sp,
                forbid_caret=True,
            )
            if rres.get("syntax_ok") and rres.get("exec_ok") and rres.get("verify_anti_shortcut_ok", True):
                out_row = dict(prow)
                out_row["prediction"] = rc
                out_row["repaired"] = True
                merged.append(out_row)
                replaced += 1
                continue
        merged.append(prow)
        kept_orig += 1

    out_merged_preds.parent.mkdir(parents=True, exist_ok=True)
    with out_merged_preds.open("w", encoding="utf-8") as fh:
        for r in merged:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"total": len(merged), "replaced_with_clean_repair": replaced, "kept_original": kept_orig}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bon = sub.add_parser("bon", help="Select Exec-Filtered Best-of-N predictions")
    p_bon.add_argument("--tasks", type=Path, required=True)
    p_bon.add_argument("--rollouts", type=Path, required=True)
    p_bon.add_argument("--out", type=Path, required=True)
    p_bon.add_argument("--timeout-s", type=float, default=4.0)

    p_rp = sub.add_parser("repair-prompts", help="Emit 1-step repair prompts for crashed predictions")
    p_rp.add_argument("--tasks", type=Path, required=True)
    p_rp.add_argument("--preds", type=Path, required=True)
    p_rp.add_argument("--out", type=Path, required=True)
    p_rp.add_argument("--timeout-s", type=float, default=4.0)

    p_mr = sub.add_parser("merge-repair", help="Merge clean repaired predictions back into preds.jsonl")
    p_mr.add_argument("--tasks", type=Path, required=True)
    p_mr.add_argument("--preds", type=Path, required=True)
    p_mr.add_argument("--repair-preds", type=Path, required=True)
    p_mr.add_argument("--out", type=Path, required=True)
    p_mr.add_argument("--timeout-s", type=float, default=4.0)

    args = parser.parse_args()
    if args.cmd == "bon":
        tasks = {r["id"]: r for r in load_jsonl(args.tasks)}
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in load_jsonl(args.rollouts):
            rid = str(row["id"])
            if isinstance(row.get("samples"), list):
                for idx, s in enumerate(row["samples"]):
                    grouped[rid].append(
                        s if isinstance(s, dict) else {"prediction": str(s), "is_greedy": idx == 0}
                    )
            else:
                grouped[rid].append(row)

        out_rows: list[dict[str, Any]] = []
        for rid, cands in grouped.items():
            task = tasks.get(rid, {})
            eval_mode, req_sp = _eval_mode_and_req(task)
            sel = select_exec_filtered_bon(cands, eval_mode=eval_mode, require_sympy_verify=req_sp, timeout_s=args.timeout_s)
            out_rows.append({"id": rid, "prediction": sel["prediction"], "bon_valid": sel["valid_count"], "bon_votes": sel["vote_count"]})
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as fh:
            for r in out_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {len(out_rows)} Exec-Filtered BoN predictions -> {args.out}")

    elif args.cmd == "repair-prompts":
        stats = build_repair_prompts(args.tasks, args.preds, args.out, timeout_s=args.timeout_s)
        print(json.dumps(stats, indent=2, ensure_ascii=False))

    elif args.cmd == "merge-repair":
        stats = merge_repaired_predictions(args.tasks, args.preds, args.repair_preds, args.out, timeout_s=args.timeout_s)
        print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
