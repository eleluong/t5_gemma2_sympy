#!/usr/bin/env python3
"""Hybrid evaluator for bilingual (EN/VI) multi-task SymPy benchmarks.

1. Mechanical Verification (primary): AST parse -> caret check -> timeout-sandboxed
   SymPy execution -> symbolic / boolean equivalence (`expr_eq`, `set_eq`, `dict_eq`,
   `ode_eq`, `bool_eq`, `exact`). Also enforces anti-shortcut checks on
   `sympy_verify_solution`.
2. LLM-as-a-Judge (for non-mechanical tasks like `sympy_explain`, or when
   `--llm-judge-fallback` is set): Calls the configured DeepSeek endpoint (`.env`)
   at temperature=0.0 returning structured JSON `{pass, score, reason}`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import AsyncOpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sympy_verifier import load_jsonl, normalize_code, verify_sympy_code  # noqa: E402


def extract_json_object(text: str) -> dict[str, Any]:
    s = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        s = m.group(1)
    else:
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end != -1 and end > start:
            s = s[start : end + 1]
    return json.loads(s)


async def judge_one(
    client: AsyncOpenAI,
    model: str,
    task: dict[str, Any],
    prediction: str,
    sem: asyncio.Semaphore,
) -> dict[str, Any]:
    lang = task.get("lang", "en")
    task_type = task.get("task_type", "sympy_explain")
    sys_msg = (
        "You are a strict, deterministic math & SymPy evaluator. "
        "Respond with a single JSON object only: "
        '{"pass": true|false, "score": 1..5, "reason": "short explanation"}.'
    )
    user_msg = (
        f"Task type: {task_type}\n"
        f"Required language: {lang}\n"
        f"Prompt:\n{task.get('prompt', '')}\n\n"
        f"Reference answer:\n{task.get('target', task.get('text_solution', ''))}\n\n"
        f"Expected SymPy value: {task.get('expected_repr', '')}\n\n"
        f"Model prediction:\n{prediction}\n\n"
        "Grade whether the model prediction is mathematically accurate, matches the reference answer/result, "
        "and is written in the required language. Set pass=true if score >= 4."
    )
    async with sem:
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.0,
                max_tokens=256,
                extra_body={"enable_thinking": False},
            )
            raw = resp.choices[0].message.content or ""
            parsed = extract_json_object(raw)
            return {
                "pass": bool(parsed.get("pass", False)),
                "score": int(parsed.get("score", 0)),
                "reason": str(parsed.get("reason", ""))[:200],
            }
        except Exception as exc:  # noqa: BLE001
            return {"pass": False, "score": 0, "reason": f"judge_error: {exc}"}


def pct(k: int, d: int) -> str:
    return f"{(100.0 * k / d):.1f}%" if d else "0.0%"


async def run_eval(args: argparse.Namespace) -> None:
    tasks = {row["id"]: row for row in load_jsonl(args.tasks)}
    preds = load_jsonl(args.preds)

    load_dotenv(Path(".env"))
    base_url = os.getenv("BASE_URL")
    api_key = os.getenv("API_KEY")
    judge_model = args.judge_model or os.getenv("BASE_MODEL", "deepseek-v4.1-flash-1214")
    client: AsyncOpenAI | None = None
    if (not args.no_llm_judge) and base_url and api_key:
        client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=60.0)
    sem = asyncio.Semaphore(args.concurrency)

    n = 0
    syntax_ok = 0
    exec_ok = 0
    exact_match = 0
    caret_errors = 0
    mech_total = 0
    mech_pass = 0
    judge_total = 0
    judge_pass = 0
    overall_pass = 0

    by_lang = defaultdict(lambda: {"n": 0, "pass": 0})
    by_task = defaultdict(lambda: {"n": 0, "pass": 0, "syntax": 0, "exec": 0})
    by_diff = defaultdict(lambda: {"n": 0, "pass": 0})
    by_cat = defaultdict(lambda: {"n": 0, "pass": 0})

    judge_queue: list[tuple[dict[str, Any], str, dict[str, Any]]] = []
    detailed: list[dict[str, Any]] = []

    for prow in preds:
        tid = prow["id"]
        gold = tasks.get(tid)
        if gold is None:
            continue
        pred = prow.get("prediction", "")
        task_type = gold.get("task_type", "sympy_translate")
        lang = gold.get("lang", "en")
        diff = gold.get("difficulty", "unknown")
        cat = gold.get("category", "unknown")
        eval_method = gold.get("eval_method", "llm_judge" if task_type == "sympy_explain" else "mechanical")
        target = gold.get("target", gold.get("sympy_code", ""))

        n += 1
        by_lang[lang]["n"] += 1
        by_task[task_type]["n"] += 1
        by_diff[diff]["n"] += 1
        by_cat[cat]["n"] += 1

        if normalize_code(pred) == normalize_code(target):
            exact_match += 1

        record: dict[str, Any] = {
            "id": tid,
            "lang": lang,
            "task_type": task_type,
            "category": cat,
            "difficulty": diff,
            "eval_method": eval_method,
            "passed": False,
        }

        if eval_method == "mechanical":
            mech_total += 1
            res = verify_sympy_code(
                pred,
                expected_repr=gold.get("expected_repr"),
                eval_mode="bool_eq" if task_type == "sympy_verify_solution" else gold.get("eval_mode", "expr_eq"),
                timeout_s=args.timeout,
                require_sympy_verify=(task_type == "sympy_verify_solution"),
            )
            if res["caret_error"]:
                caret_errors += 1
            if res["syntax_ok"]:
                syntax_ok += 1
                by_task[task_type]["syntax"] += 1
            if res["exec_ok"]:
                exec_ok += 1
                by_task[task_type]["exec"] += 1

            passed = bool(res["syntax_ok"] and res["exec_ok"] and res["match"])
            record["mech_result"] = res
            if passed:
                mech_pass += 1
                overall_pass += 1
                by_lang[lang]["pass"] += 1
                by_task[task_type]["pass"] += 1
                by_diff[diff]["pass"] += 1
                by_cat[cat]["pass"] += 1
                record["passed"] = True
            elif args.llm_judge_fallback and client is not None:
                judge_queue.append((gold, pred, record))
                mech_total -= 1  # re-classified to judge
                judge_total += 1
                record["eval_method"] = "llm_judge_fallback"
            detailed.append(record)
        else:
            judge_total += 1
            record["eval_method"] = "llm_judge"
            if client is not None:
                judge_queue.append((gold, pred, record))
            else:
                record["judge_result"] = {"pass": False, "score": 0, "reason": "llm_judge_disabled_or_missing_env"}
            detailed.append(record)

    if judge_queue and client is not None:
        print(f"Running LLM-as-a-Judge ({judge_model}) on {len(judge_queue)} samples...")
        j_results = await asyncio.gather(
            *[judge_one(client, judge_model, g, p, sem) for g, p, _ in judge_queue]
        )
        for (gold, _pred, record), jr in zip(judge_queue, j_results):
            record["judge_result"] = jr
            if jr["pass"]:
                judge_pass += 1
                overall_pass += 1
                by_lang[gold.get("lang", "en")]["pass"] += 1
                by_task[gold.get("task_type", "sympy_explain")]["pass"] += 1
                by_diff[gold.get("difficulty", "unknown")]["pass"] += 1
                by_cat[gold.get("category", "unknown")]["pass"] += 1
                record["passed"] = True

    print(f"\n=== Multi-Task Bilingual SymPy Evaluation ({args.preds.name}) ===")
    print(f"Evaluated:            {n}")
    print(f"Overall Pass:         {overall_pass}/{n} ({pct(overall_pass, n)})")
    print(f"Mechanical Pass:      {mech_pass}/{mech_total} ({pct(mech_pass, mech_total)})")
    print(f"LLM-Judge Pass:       {judge_pass}/{judge_total} ({pct(judge_pass, judge_total)})")
    print(f"AST Syntax Valid:     {syntax_ok}/{mech_total + (judge_total if args.llm_judge_fallback else 0)}")
    print(f"SymPy Exec Valid:     {exec_ok}/{mech_total + (judge_total if args.llm_judge_fallback else 0)}")
    print(f"Exact Match:          {exact_match}/{n} ({pct(exact_match, n)})")
    print(f"Caret ('^') Errors:   {caret_errors}")

    print("\n--- By Language ---")
    for lg in sorted(by_lang):
        s = by_lang[lg]
        print(f"  {lg:<6} {s['pass']:3d}/{s['n']:3d} ({pct(s['pass'], s['n'])})")

    print("\n--- By Task Type ---")
    for t in sorted(by_task):
        s = by_task[t]
        print(
            f"  {t:<24} pass={s['pass']:3d}/{s['n']:3d} ({pct(s['pass'], s['n'])})  "
            f"syntax={s['syntax']:3d}  exec={s['exec']:3d}"
        )

    print("\n--- By Difficulty ---")
    for d in ["easy", "medium", "hard"]:
        if d in by_diff:
            s = by_diff[d]
            print(f"  {d:<8} {s['pass']:3d}/{s['n']:3d} ({pct(s['pass'], s['n'])})")

    print("\n--- By Category ---")
    for c in sorted(by_cat):
        s = by_cat[c]
        print(f"  {c:<22} {s['pass']:3d}/{s['n']:3d} ({pct(s['pass'], s['n'])})")

    if args.out_report is not None:
        args.out_report.parent.mkdir(parents=True, exist_ok=True)
        summary = {
            "preds": str(args.preds),
            "tasks": str(args.tasks),
            "evaluated": n,
            "overall_pass": overall_pass,
            "overall_pct": overall_pass / max(1, n),
            "mech_pass": mech_pass,
            "mech_total": mech_total,
            "judge_pass": judge_pass,
            "judge_total": judge_total,
            "exact_match": exact_match,
            "caret_errors": caret_errors,
            "by_lang": dict(by_lang),
            "by_task": dict(by_task),
            "by_diff": dict(by_diff),
            "by_cat": dict(by_cat),
            "details": detailed,
        }
        args.out_report.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved detailed report to {args.out_report}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--preds", type=Path, required=True)
    parser.add_argument("--out-report", type=Path, default=None)
    parser.add_argument("--timeout", type=float, default=3.0)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--judge-model", type=str, default=None)
    parser.add_argument("--llm-judge-fallback", action="store_true")
    parser.add_argument("--no-llm-judge", action="store_true")
    args = parser.parse_args()
    asyncio.run(run_eval(args))


if __name__ == "__main__":
    main()
