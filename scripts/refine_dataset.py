#!/usr/bin/env python3
"""LLM-backed + mechanical refinement and quality-gate pipeline for generated SymPy JSONL datasets.

For each sample:
1. Runs deterministic hygiene checks (comment stripping, meta-leak detection, real SymPy call check).
2. Calls the configured `.env` LLM (with `enable_thinking: False`, `temperature=0.0`) as a strict
   reviewer that decides:
   - `keep`: sample is clean and accurate
   - `refine`: returns fixed fields (`problem`, `text_solution`, `buggy_code`, `sympy_code`, `expected_repr`, `eval_mode`)
   - `drop`: sample is fundamentally broken / off-category / unfixable
3. Re-builds the canonical prompt and re-runs full mechanical verification (`sympy_verifier.py`)
   on every kept/refined sample. Any refined sample that fails mechanical verification is dropped.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import AsyncOpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_deepseek_data import build_prompt  # noqa: E402
from sympy_verifier import (  # noqa: E402
    check_verify_solution_uses_sympy,
    has_caret_operator,
    has_meta_leak,
    load_jsonl,
    strip_markdown_fences,
    strip_python_comments,
    verify_sympy_code,
)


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
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        repaired = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", s)
        return json.loads(repaired)


REVIEW_SYSTEM_PROMPT = """You are a strict mathematics, Vietnamese/English linguistics, and SymPy dataset quality reviewer.
Inspect the given training sample and return ONE valid JSON object with no extra text:
{
  "action": "keep" | "refine" | "drop",
  "issues": ["short issue tags"],
  "refined": {
    "problem": "...",
    "text_solution": "...",
    "buggy_code": "...",
    "sympy_code": "...",
    "expected_repr": "...",
    "eval_mode": "..."
  }
}

Check ALL of these criteria:
1. Category match: Does the math problem genuinely match `category`? (If completely wrong category, e.g., integral labeled as `number_theory`, `drop`.)
2. Language & terminology quality:
   - If `lang == "vi"`, Vietnamese math terms MUST be accurate (e.g. do NOT confuse "tích phân từng phần" with "tính chất tuyến tính", natural diacritics, no awkward self-corrections like "Chờ đã").
   - If `lang == "en"`, clear accurate English.
3. For `sympy_verify_solution`:
   - If `is_valid == false`, `text_solution` MUST read like a confident student attempt that genuinely makes a mistake and gives the wrong final answer. It MUST NOT self-correct, say "Wait...", or narrate "The proposed solution claims... due to a sign error". If it leaks/self-corrects, `refine` `text_solution` into a realistic flawed student solution!
   - `sympy_code` MUST genuinely check the math with SymPy and evaluate to `True` (if `is_valid`) or `False` (if invalid).
4. For `sympy_fix`:
   - `problem` must NOT hint at the coding bug.
   - `buggy_code` must NOT have `#` comments explaining the bug, and must actually be broken/wrong.
   - `sympy_code` must be clean, concise, comment-free, and solve `problem`.
5. For `sympy_solve` / `sympy_translate`:
   - `sympy_code` must genuinely solve the problem using SymPy (NO dead/unused SymPy equations followed by hardcoded Python loops/arithmetic).
   - Keep `sympy_code` concise without rambling comments.
6. For `sympy_explain`:
   - `text_solution` MUST explicitly state the exact final mathematical answer in the target language.

Rules:
- Our evaluation harness reads the variable `result` directly from the execution namespace. `sympy_code` MUST NOT call `print(...)` and must NEVER be flagged or refined for not printing `result`.
- If the sample already meets all criteria cleanly, return `{"action": "keep", "issues": []}`.
- If fixable cleanly, return `{"action": "refine", "issues": [...], "refined": {...}}` (include only fields you are updating, or all relevant fields).
- If fundamentally unfixable or wrong category, return `{"action": "drop", "issues": [...]}`.
"""


def mechanical_check_row(row: dict[str, Any], timeout_s: float) -> tuple[bool, str]:
    task_type = row["task_type"]
    code = strip_python_comments(strip_markdown_fences(str(row.get("sympy_code", ""))))
    row["sympy_code"] = code

    if not code or has_caret_operator(code):
        return False, "empty_or_caret_code"

    leak = has_meta_leak(str(row.get("text_solution", "")))
    if leak is not None:
        return False, f"meta_leak:{leak}"

    if task_type in {"sympy_translate", "sympy_solve", "sympy_fix", "sympy_verify_solution"}:
        uses_sp, reason = check_verify_solution_uses_sympy(code)
        if not uses_sp:
            return False, f"no_real_sympy:{reason}"

    if task_type == "sympy_verify_solution":
        exp_bool = "True" if row.get("is_valid") else "False"
        row["expected_repr"] = exp_bool
        row["eval_mode"] = "bool_eq"
        res = verify_sympy_code(
            code,
            expected_repr=exp_bool,
            eval_mode="bool_eq",
            timeout_s=timeout_s,
            require_sympy_verify=True,
        )
        if not (res["syntax_ok"] and res["exec_ok"] and res["match"] and res["verify_anti_shortcut_ok"]):
            return False, f"mech_verify_fail:{res['error']}"
        row["prompt"] = build_prompt(task_type, row["lang"], {"problem": row["problem"], "text_solution": row["text_solution"]})
        row["target"] = code
        return True, "ok"

    if task_type == "sympy_fix":
        buggy = strip_python_comments(strip_markdown_fences(str(row.get("buggy_code", ""))))
        row["buggy_code"] = buggy
        if not buggy or buggy.strip() == code.strip():
            return False, "invalid_buggy_code"
        fix_res = verify_sympy_code(code, expected_repr=row.get("expected_repr"), eval_mode=row.get("eval_mode", "expr_eq"), timeout_s=timeout_s)
        if not (fix_res["syntax_ok"] and fix_res["exec_ok"] and fix_res["match"]):
            return False, f"fix_fail:{fix_res['error']}"
        bug_res = verify_sympy_code(buggy, expected_repr=row.get("expected_repr"), eval_mode=row.get("eval_mode", "expr_eq"), timeout_s=timeout_s, forbid_caret=True)
        if bug_res["syntax_ok"] and bug_res["exec_ok"] and bug_res["match"] and not bug_res["caret_error"]:
            return False, "buggy_code_passed"
        row["prompt"] = build_prompt(task_type, row["lang"], {"problem": row["problem"], "buggy_code": buggy})
        row["target"] = code
        return True, "ok"

    if task_type == "sympy_translate":
        res = verify_sympy_code(code, expected_repr=row.get("expected_repr"), eval_mode=row.get("eval_mode", "expr_eq"), timeout_s=timeout_s)
        if not (res["syntax_ok"] and res["exec_ok"] and res["match"]):
            return False, f"translate_fail:{res['error']}"
        row["prompt"] = build_prompt(task_type, row["lang"], {"text_solution": row["text_solution"]})
        row["target"] = code
        return True, "ok"

    if task_type == "sympy_solve":
        res = verify_sympy_code(code, expected_repr=row.get("expected_repr"), eval_mode=row.get("eval_mode", "expr_eq"), timeout_s=timeout_s)
        if not (res["syntax_ok"] and res["exec_ok"] and res["match"]):
            return False, f"solve_fail:{res['error']}"
        row["prompt"] = build_prompt(task_type, row["lang"], {"problem": row["problem"]})
        row["target"] = code
        return True, "ok"

    if task_type == "sympy_explain":
        res = verify_sympy_code(code, expected_repr=row.get("expected_repr"), eval_mode=row.get("eval_mode", "expr_eq"), timeout_s=timeout_s)
        if not (res["syntax_ok"] and res["exec_ok"] and res["match"]):
            return False, f"explain_fail:{res['error']}"
        row["prompt"] = build_prompt(task_type, row["lang"], {"sympy_code": code})
        row["target"] = row["text_solution"]
        return True, "ok"

    return False, f"unknown_task:{task_type}"


async def refine_one(
    client: AsyncOpenAI,
    model: str,
    row: dict[str, Any],
    sem: asyncio.Semaphore,
    timeout_s: float,
) -> tuple[str, dict[str, Any] | None, dict[str, Any]]:
    """Returns (status: 'kept'|'refined'|'dropped', final_row_or_None, log_entry)."""
    # Prepare compact view for reviewer
    view = {
        k: row[k]
        for k in [
            "id",
            "lang",
            "task_type",
            "category",
            "difficulty",
            "problem",
            "text_solution",
            "buggy_code",
            "sympy_code",
            "expected_repr",
            "eval_mode",
            "is_valid",
            "error_type",
        ]
        if k in row
    }
    async with sem:
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": REVIEW_SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(view, ensure_ascii=False, indent=2)},
                ],
                temperature=0.0,
                max_tokens=1024,
                extra_body={"enable_thinking": False},
            )
            raw = resp.choices[0].message.content or ""
            verdict = extract_json_object(raw)
        except Exception as exc:  # noqa: BLE001
            # Fallback to deterministic check only if API fails
            cand = dict(row)
            ok, reason = await asyncio.to_thread(mechanical_check_row, cand, timeout_s)
            if ok:
                return "kept", cand, {"id": row["id"], "status": "kept_api_fallback", "error": str(exc)}
            return "dropped", None, {"id": row["id"], "status": "dropped_api_fallback", "reason": reason}

    action = str(verdict.get("action", "drop")).lower()
    issues = verdict.get("issues", [])

    if action == "drop":
        return "dropped", None, {"id": row["id"], "status": "dropped_by_reviewer", "issues": issues}

    cand = dict(row)
    if action == "refine" and isinstance(verdict.get("refined"), dict):
        for field in ["problem", "text_solution", "buggy_code", "sympy_code", "expected_repr", "eval_mode"]:
            val = verdict["refined"].get(field)
            if isinstance(val, str) and val.strip():
                cand[field] = val.strip()

    ok, reason = await asyncio.to_thread(mechanical_check_row, cand, timeout_s)
    if not ok:
        return "dropped", None, {
            "id": row["id"],
            "status": f"dropped_post_{action}_mech_fail",
            "issues": issues,
            "mech_reason": reason,
        }

    final_status = "refined" if action == "refine" else "kept"
    return final_status, cand, {"id": row["id"], "status": final_status, "issues": issues}


async def run_refine(args: argparse.Namespace) -> None:
    load_dotenv(Path(".env"))
    base_url = os.getenv("BASE_URL")
    api_key = os.getenv("API_KEY")
    model = args.model or os.getenv("BASE_MODEL", "qwen3.8-flash")
    if not base_url or not api_key:
        raise SystemExit("Missing BASE_URL or API_KEY in .env")

    rows = load_jsonl(args.input)
    client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=60.0)
    sem = asyncio.Semaphore(args.concurrency)

    print(f"=== Refining {len(rows)} samples from {args.input} using {model} ===")
    t0 = time.time()
    results = await asyncio.gather(
        *[refine_one(client, model, r, sem, args.timeout) for r in rows]
    )

    counts: Counter[str] = Counter()
    kept_rows: list[dict[str, Any]] = []
    logs: list[dict[str, Any]] = []

    for status, final_row, log_entry in results:
        counts[status] += 1
        logs.append(log_entry)
        if final_row is not None:
            kept_rows.append(final_row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in kept_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(
                {
                    "input": str(args.input),
                    "output": str(args.out),
                    "total_in": len(rows),
                    "total_out": len(kept_rows),
                    "counts": dict(counts),
                    "elapsed_s": round(time.time() - t0, 2),
                    "logs": logs,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    dt = time.time() - t0
    print(
        f"Done in {dt:.1f}s | in={len(rows)} -> out={len(kept_rows)} "
        f"(kept={counts['kept']}, refined={counts['refined']}, dropped={counts['dropped']})"
    )
    for entry in logs:
        if entry["status"] != "kept":
            print(f"  - {entry['id']}: {entry['status']} | issues={entry.get('issues', [])} {entry.get('mech_reason', '')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=3.0)
    args = parser.parse_args()
    asyncio.run(run_refine(args))


if __name__ == "__main__":
    main()
