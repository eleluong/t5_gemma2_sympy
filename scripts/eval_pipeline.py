#!/usr/bin/env python3
"""Benchmark Single-Shot vs. Closed-Loop Step Pipeline (`Solve -> Exec -> Fix`) for T5Gemma 2.

Measures fair workflow performance without peeking at ground-truth answers during inference:
1. Step 1 (Single-Shot): Run the model zero-shot on the task prompt.
2. SymPy Execution Check (unsupervised): Check AST syntax, caret '^', `result` assignment,
   anti-shortcut SymPy usage (for verify/prove tasks), and sandboxed execution.
3. Step 2..K (Self-Repair via `sympy_fix`): If execution fails, feed the problem context +
   failing code + concise error message back into the SAME model using the canonical
   `sympy_fix` format (up to `--max-fix-rounds` attempts).
4. Ground-Truth Evaluation: Grade both Single-Shot (Pass@1) and Pipeline (Pass@K) against
   `expected_repr` and report side-by-side lift by task, level, and complexity.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_deepseek_data import build_prompt  # noqa: E402
from sympy_verifier import load_jsonl, strip_markdown_fences, verify_sympy_code  # noqa: E402


def compare_two_sympy_codes(code_a: str, code_b: str, timeout_s: float = 3.0) -> tuple[bool | None, str]:
    """Execute two SymPy snippets and check symbolic equivalence of their `result` values."""
    ra = verify_sympy_code(code_a, expected_repr=None, eval_mode="exact", timeout_s=timeout_s)
    if not (ra["syntax_ok"] and ra["exec_ok"] and ra["result_repr"] is not None):
        return None, f"solve_exec_fail:{ra['error']}"
    # Compare code_b's result against code_a's result_repr across expr_eq, set_eq, dict_eq, ineq_eq
    for mode in ("expr_eq", "set_eq", "dict_eq", "ineq_eq"):
        rb = verify_sympy_code(code_b, expected_repr=ra["result_repr"], eval_mode=mode, timeout_s=timeout_s)
        if not (rb["syntax_ok"] and rb["exec_ok"]):
            return None, f"translate_exec_fail:{rb['error']}"
        if rb["match"]:
            return True, "matched"
    return False, f"diff:{ra['result_repr'][:80]}"


def select_device(pref: str) -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def generate_text(
    model: Any,
    tokenizer: Any,
    prompt: str,
    device: torch.device,
    max_input_len: int,
    max_new_tokens: int,
    temperature: float = 0.0,
) -> tuple[str, float]:
    t0 = time.time()
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_len,
    ).to(device)
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0.0,
    }
    if temperature > 0.0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.9
    with torch.no_grad():
        out_ids = model.generate(**inputs, **gen_kwargs)
    text = tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()
    return strip_markdown_fences(text), (time.time() - t0) * 1000.0


def build_repair_prompt(row: dict[str, Any], failing_code: str, error_msg: str, include_error: bool = False) -> str:
    lang = row.get("lang", "en")
    base_problem = row.get("problem") or row.get("text_solution") or row.get("prompt", "")
    if include_error and error_msg:
        err_short = error_msg[:160]
        prob = f"{base_problem}\n(Lỗi chạy thử: {err_short})" if lang == "vi" else f"{base_problem}\n(Runtime error: {err_short})"
    else:
        prob = base_problem
    return build_prompt("sympy_fix", lang, {"problem": prob, "buggy_code": failing_code}, use_header=True)


def eval_mode_for_row(row: dict[str, Any]) -> tuple[str, bool]:
    task_type = row.get("task_type", "sympy_solve")
    if task_type in {"sympy_verify_solution", "sympy_prove_identity"}:
        return (row.get("eval_mode") or "bool_eq"), True
    if task_type == "sympy_verify_step":
        return "exact", True
    return row.get("eval_mode", "expr_eq"), False


def select_stratified_mechanical(rows: list[dict[str, Any]], per_task: int | None, limit: int | None) -> list[dict[str, Any]]:
    mech = [r for r in rows if r.get("eval_method", "mechanical") == "mechanical"]
    if per_task is not None:
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in mech:
            t = r.get("task_type", "unknown")
            if len(buckets[t]) < per_task:
                buckets[t].append(r)
        selected: list[dict[str, Any]] = []
        for t in sorted(buckets):
            selected.extend(buckets[t])
        return selected
    if limit is not None:
        return mech[:limit]
    return mech


def pct(k: int, n: int) -> str:
    return f"{(100.0 * k / n):.1f}%" if n else "0.0%"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--out-report", type=Path, required=True)
    parser.add_argument("--per-task", type=int, default=10, help="Stratified tasks per mechanical task type (None uses --limit)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-fix-rounds", type=int, default=2)
    parser.add_argument("--mode", choices=["repair", "composed_verify"], default="repair", help="repair=Solve->Exec->Fix | composed_verify=test composed verify_solution via solve+translate")
    parser.add_argument("--checkpoint-sha", type=str, default="unknown", help="Provenance SHA recorded in report")
    parser.add_argument("--max-input-len", type=int, default=768)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--repair-temperature", type=float, default=0.4)
    parser.add_argument("--include-error-in-repair", action="store_true")
    parser.add_argument("--timeout", type=float, default=3.0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", type=str, default="bf16")
    args = parser.parse_args()

    device = select_device(args.device)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]

    all_rows = load_jsonl(args.tasks)

    if args.mode == "composed_verify":
        vrows = [r for r in all_rows if r.get("task_type") == "sympy_verify_solution" and r.get("problem") and r.get("text_solution")]
        if args.limit is not None:
            vrows = vrows[: args.limit]
        print(f"Loading {args.model} on {device} ({dtype}) | mode=composed_verify | tasks={len(vrows)}")
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForSeq2SeqLM.from_pretrained(args.model, dtype=dtype).to(device)
        for _n, _m in model.named_modules():
            if _n.split(".")[-1] in ("vision_tower", "multi_modal_projector", "vision_model"):
                _m.to("cpu")
        model.eval()

        mono_ok = comp_ok = comp_exec = 0
        details_cv: list[dict[str, Any]] = []
        t0 = time.time()
        for idx, row in enumerate(vrows, start=1):
            exp_bool = str(row.get("expected_repr", "True")) == "True"
            lang = row.get("lang", "en")
            # 1. Monolithic verify_solution
            m_code, m_ms = generate_text(model, tokenizer, row["prompt"], device, args.max_input_len, args.max_new_tokens)
            m_res = verify_sympy_code(m_code, expected_repr=row["expected_repr"], eval_mode="bool_eq", timeout_s=args.timeout, require_sympy_verify=True)
            m_pass = bool(m_res["syntax_ok"] and m_res["exec_ok"] and m_res["match"] and m_res["verify_anti_shortcut_ok"])
            mono_ok += int(m_pass)

            # 2. Composed: sympy_solve(problem) + sympy_translate(text_solution) -> SymPy compare
            p_solve = build_prompt("sympy_solve", lang, {"problem": row["problem"]}, use_header=True)
            p_trans = build_prompt("sympy_translate", lang, {"text_solution": row["text_solution"]}, use_header=True)
            c_solve, ms_s = generate_text(model, tokenizer, p_solve, device, args.max_input_len, args.max_new_tokens)
            c_trans, ms_t = generate_text(model, tokenizer, p_trans, device, args.max_input_len, args.max_new_tokens)
            pred_bool, reason = compare_two_sympy_codes(c_solve, c_trans, timeout_s=args.timeout)
            c_pass = (pred_bool is not None) and (pred_bool == exp_bool)
            if pred_bool is not None:
                comp_exec += 1
            comp_ok += int(c_pass)
            details_cv.append({
                "id": row["id"], "lang": lang, "level": row.get("level"), "expected": exp_bool,
                "mono_pass": m_pass, "comp_pred": pred_bool, "comp_pass": c_pass, "reason": reason,
                "mono_ms": round(m_ms, 1), "comp_ms": round(ms_s + ms_t, 1),
            })
            if idx % 10 == 0 or idx == len(vrows):
                print(f"  [{idx:2d}/{len(vrows)}] Monolithic={mono_ok}/{idx} ({pct(mono_ok, idx)}) vs Composed={comp_ok}/{idx} ({pct(comp_ok, idx)}) [exec={comp_exec}/{idx}] | {time.time()-t0:.1f}s")

        print(f"\n=== Composed verify_solution Summary ({len(vrows)} rows) ===")
        print(f"Monolithic Pass: {mono_ok}/{len(vrows)} ({pct(mono_ok, len(vrows))})")
        print(f"Composed Pass:   {comp_ok}/{len(vrows)} ({pct(comp_ok, len(vrows))}) (both-exec={comp_exec}/{len(vrows)})")
        args.out_report.parent.mkdir(parents=True, exist_ok=True)
        args.out_report.write_text(json.dumps({
            "mode": "composed_verify", "model": args.model, "checkpoint_sha": args.checkpoint_sha,
            "max_input_len": args.max_input_len, "max_new_tokens": args.max_new_tokens,
            "evaluated": len(vrows), "mono_pass": mono_ok, "comp_pass": comp_ok, "comp_exec": comp_exec,
            "details": details_cv,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved composed report to {args.out_report}")
        return

    rows = select_stratified_mechanical(all_rows, per_task=args.per_task, limit=args.limit)
    print(f"Loading {args.model} on {device} ({dtype}) | tasks={len(rows)} | max_fix_rounds={args.max_fix_rounds}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, dtype=dtype).to(device)
    for _n, _m in model.named_modules():
        if _n.split(".")[-1] in ("vision_tower", "multi_modal_projector", "vision_model"):
            _m.to("cpu")
    model.eval()

    by_task = defaultdict(lambda: {"n": 0, "p1_exec": 0, "p1_pass": 0, "pipe_exec": 0, "pipe_pass": 0, "repaired": 0})
    by_level = defaultdict(lambda: {"n": 0, "p1_pass": 0, "pipe_pass": 0})
    by_comp = defaultdict(lambda: {"n": 0, "p1_pass": 0, "pipe_pass": 0})

    tot_n = 0
    p1_syn = p1_exec = p1_pass = 0
    pipe_syn = pipe_exec = pipe_pass = 0
    repairs_attempted = repairs_fixed_exec = repairs_fixed_pass = 0
    lat_p1_ms: list[float] = []
    lat_pipe_ms: list[float] = []
    details: list[dict[str, Any]] = []

    t_start = time.time()
    for i, row in enumerate(rows, start=1):
        task_type = row.get("task_type", "sympy_solve")
        level = row.get("level", "unknown")
        comp = row.get("complexity", "unknown")
        eval_mode, require_sp = eval_mode_for_row(row)

        # --- Step 1: Single-Shot ---
        code1, ms1 = generate_text(model, tokenizer, row["prompt"], device, args.max_input_len, args.max_new_tokens)
        lat_p1_ms.append(ms1)

        # Unsupervised execution check (no ground truth!)
        unsup1 = verify_sympy_code(code1, expected_repr=None, eval_mode="exact", timeout_s=args.timeout, require_sympy_verify=require_sp)
        exec_clean1 = bool(unsup1["syntax_ok"] and unsup1["exec_ok"] and not unsup1["caret_error"] and unsup1["verify_anti_shortcut_ok"])

        # Ground-truth check for Pass@1
        gt1 = verify_sympy_code(code1, expected_repr=row.get("expected_repr"), eval_mode=eval_mode, timeout_s=args.timeout, require_sympy_verify=require_sp)
        ok1 = bool(gt1["syntax_ok"] and gt1["exec_ok"] and gt1["match"] and gt1["verify_anti_shortcut_ok"])

        # --- Step 2..K: Closed-Loop Repair ONLY if unsupervised execution failed ---
        final_code = code1
        final_gt = gt1
        total_ms = ms1
        rounds_used = 0
        repair_err = unsup1["error"]

        if not exec_clean1 and args.max_fix_rounds > 0:
            repairs_attempted += 1
            cur_code = code1
            for r_idx in range(1, args.max_fix_rounds + 1):
                rounds_used = r_idx
                fix_prompt = build_repair_prompt(row, cur_code, str(repair_err or ""), include_error=args.include_error_in_repair)
                cand_code, ms_r = generate_text(
                    model,
                    tokenizer,
                    fix_prompt,
                    device,
                    args.max_input_len,
                    args.max_new_tokens,
                    temperature=args.repair_temperature,
                )
                total_ms += ms_r
                unsup_r = verify_sympy_code(cand_code, expected_repr=None, eval_mode="exact", timeout_s=args.timeout, require_sympy_verify=require_sp)
                cur_code = cand_code
                repair_err = unsup_r["error"]
                if unsup_r["syntax_ok"] and unsup_r["exec_ok"] and not unsup_r["caret_error"] and unsup_r["verify_anti_shortcut_ok"]:
                    final_code = cand_code
                    final_gt = verify_sympy_code(cand_code, expected_repr=row.get("expected_repr"), eval_mode=eval_mode, timeout_s=args.timeout, require_sympy_verify=require_sp)
                    repairs_fixed_exec += 1
                    break
            else:
                final_code = cur_code
                final_gt = verify_sympy_code(cur_code, expected_repr=row.get("expected_repr"), eval_mode=eval_mode, timeout_s=args.timeout, require_sympy_verify=require_sp)

        lat_pipe_ms.append(total_ms)
        ok_pipe = bool(final_gt["syntax_ok"] and final_gt["exec_ok"] and final_gt["match"] and final_gt["verify_anti_shortcut_ok"])
        if ok_pipe and not ok1:
            repairs_fixed_pass += 1
            by_task[task_type]["repaired"] += 1

        tot_n += 1
        p1_syn += int(gt1["syntax_ok"])
        p1_exec += int(gt1["exec_ok"])
        p1_pass += int(ok1)
        pipe_syn += int(final_gt["syntax_ok"])
        pipe_exec += int(final_gt["exec_ok"])
        pipe_pass += int(ok_pipe)

        by_task[task_type]["n"] += 1
        by_task[task_type]["p1_exec"] += int(gt1["exec_ok"])
        by_task[task_type]["p1_pass"] += int(ok1)
        by_task[task_type]["pipe_exec"] += int(final_gt["exec_ok"])
        by_task[task_type]["pipe_pass"] += int(ok_pipe)

        by_level[level]["n"] += 1
        by_level[level]["p1_pass"] += int(ok1)
        by_level[level]["pipe_pass"] += int(ok_pipe)

        by_comp[comp]["n"] += 1
        by_comp[comp]["p1_pass"] += int(ok1)
        by_comp[comp]["pipe_pass"] += int(ok_pipe)

        details.append(
            {
                "id": row["id"],
                "lang": row.get("lang", "en"),
                "task_type": task_type,
                "level": level,
                "complexity": comp,
                "p1_exec": gt1["exec_ok"],
                "p1_pass": ok1,
                "pipe_exec": final_gt["exec_ok"],
                "pipe_pass": ok_pipe,
                "rounds_used": rounds_used,
                "p1_ms": round(ms1, 1),
                "pipe_ms": round(total_ms, 1),
                "p1_error": gt1["error"],
                "pipe_error": final_gt["error"],
            }
        )

        if i % 10 == 0 or i == len(rows):
            print(
                f"  [{i:3d}/{len(rows)}] P@1={p1_pass}/{tot_n} ({pct(p1_pass, tot_n)}) -> "
                f"Pipe={pipe_pass}/{tot_n} ({pct(pipe_pass, tot_n)}) | "
                f"repairs={repairs_attempted} (exec_fixed={repairs_fixed_exec}, pass_fixed={repairs_fixed_pass}) | "
                f"elapsed={time.time() - t_start:.1f}s"
            )

    print("\n=== Single-Shot vs. Closed-Loop Pipeline Summary ===")
    print(f"Tasks evaluated:      {tot_n} (mechanical only, 0 ground-truth peeking)")
    print(f"Single-Shot Syntax:   {p1_syn}/{tot_n} ({pct(p1_syn, tot_n)}) -> Pipeline: {pipe_syn}/{tot_n} ({pct(pipe_syn, tot_n)})")
    print(f"Single-Shot Exec OK:  {p1_exec}/{tot_n} ({pct(p1_exec, tot_n)}) -> Pipeline: {pipe_exec}/{tot_n} ({pct(pipe_exec, tot_n)})")
    print(f"Single-Shot Pass@1:   {p1_pass}/{tot_n} ({pct(p1_pass, tot_n)}) -> Pipeline: {pipe_pass}/{tot_n} ({pct(pipe_pass, tot_n)})")
    print(f"Repairs attempted:    {repairs_attempted} | Exec recovered: {repairs_fixed_exec} | Ground-truth recovered: {repairs_fixed_pass}")
    print(f"Mean latency:         Single-Shot={sum(lat_p1_ms)/max(1,tot_n):.0f}ms | Pipeline={sum(lat_pipe_ms)/max(1,tot_n):.0f}ms")

    print("\n--- By Task Type (Single-Shot -> Pipeline) ---")
    for t in sorted(by_task):
        s = by_task[t]
        print(
            f"  {t:<24} P@1={s['p1_pass']:2d}/{s['n']:2d} ({pct(s['p1_pass'], s['n']):>5}) -> "
            f"Pipe={s['pipe_pass']:2d}/{s['n']:2d} ({pct(s['pipe_pass'], s['n']):>5}) | "
            f"exec: {s['p1_exec']}->{s['pipe_exec']} (+{s['repaired']} pass)"
        )

    print("\n--- By Level (Single-Shot -> Pipeline) ---")
    for lv in ["k12_middle", "k12_high", "university"]:
        if lv in by_level:
            s = by_level[lv]
            print(f"  {lv:<14} P@1={s['p1_pass']:2d}/{s['n']:2d} ({pct(s['p1_pass'], s['n']):>5}) -> Pipe={s['pipe_pass']:2d}/{s['n']:2d} ({pct(s['pipe_pass'], s['n']):>5})")

    print("\n--- By Complexity (Single-Shot -> Pipeline) ---")
    for cx in ["L1_direct", "L2_multistep", "L3_constrained", "L4_synthesis"]:
        if cx in by_comp:
            s = by_comp[cx]
            print(f"  {cx:<16} P@1={s['p1_pass']:2d}/{s['n']:2d} ({pct(s['p1_pass'], s['n']):>5}) -> Pipe={s['pipe_pass']:2d}/{s['n']:2d} ({pct(s['pipe_pass'], s['n']):>5})")

    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(
        json.dumps(
            {
                "model": args.model,
                "checkpoint_sha": args.checkpoint_sha,
                "max_input_len": args.max_input_len,
                "max_new_tokens": args.max_new_tokens,
                "tasks": str(args.tasks),
                "max_fix_rounds": args.max_fix_rounds,
                "evaluated": tot_n,
                "single_shot": {"syntax": p1_syn, "exec": p1_exec, "pass": p1_pass, "mean_ms": sum(lat_p1_ms) / max(1, tot_n)},
                "pipeline": {"syntax": pipe_syn, "exec": pipe_exec, "pass": pipe_pass, "mean_ms": sum(lat_pipe_ms) / max(1, tot_n)},
                "repairs": {"attempted": repairs_attempted, "fixed_exec": repairs_fixed_exec, "fixed_pass": repairs_fixed_pass},
                "by_task": dict(by_task),
                "by_level": dict(by_level),
                "by_complexity": dict(by_comp),
                "details": details,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved pipeline report to {args.out_report}")


if __name__ == "__main__":
    main()
