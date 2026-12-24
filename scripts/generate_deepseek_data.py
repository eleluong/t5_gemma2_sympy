#!/usr/bin/env python3
"""Chunked async DeepSeek data generator for bilingual (EN/VI) multi-task SymPy datasets.

Supports two presets:
- `--preset test`: generates 10 samples (chunk_size=10) to validate the pipeline end-to-end.
- `--preset full`: generates 100 samples per chunk (resumable, flushed after each chunk)
  until reaching `--target-count` (or `--max-chunks`).

Every generated sample is verified with `sympy_verifier.py` (AST syntax, no '^' power
misuse, sandboxed execution with timeout, symbolic/boolean equivalence, and anti-shortcut
checks for `sympy_verify_solution`) before being written to disk.

Output JSONL rows stay 100% compatible with the Rust `t5gemma2-bench` runner
(`id`, `category`, `difficulty`, `prompt`, `text_solution`, `sympy_code`).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import AsyncOpenAI

# Allow importing sibling script
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sympy_verifier import (  # noqa: E402
    check_verify_solution_uses_sympy,
    dedup_hash,
    has_caret_operator,
    has_meta_leak,
    load_jsonl,
    problem_hash,
    strip_markdown_fences,
    strip_python_comments,
    verify_sympy_code,
)

CATEGORIES = [
    "linear_equation",
    "quadratic_equation",
    "system_of_equations",
    "algebra_manipulation",
    "derivative",
    "indefinite_integral",
    "definite_integral",
    "limit",
    "series_expansion",
    "matrix",
    "ode",
    "number_theory",
]

DIFFICULTIES = ["easy", "medium", "hard"]

# Share weights matching the plan
TASK_WEIGHTS: dict[str, int] = {
    "sympy_translate": 25,
    "sympy_verify_solution": 25,
    "sympy_solve": 20,
    "sympy_fix": 20,
    "sympy_explain": 10,
}

# Canonical prompt builders (unified T5-style prefix for zero-shot serving)
def build_prompt(task_type: str, lang: str, payload: dict[str, str]) -> str:
    header = f"[task: {task_type} | lang: {lang}]\n"
    if task_type == "sympy_translate":
        if lang == "vi":
            return (
                header
                + "Chuyển lời giải toán học từng bước sau thành mã Python SymPy chạy được "
                "và gán đáp án cuối cùng cho biến `result`.\n\n"
                f"Lời giải:\n{payload['text_solution']}"
            )
        return (
            header
            + "Translate the following step-by-step mathematical solution into executable "
            "SymPy Python code that assigns the final answer to `result`.\n\n"
            f"Solution:\n{payload['text_solution']}"
        )
    if task_type == "sympy_verify_solution":
        if lang == "vi":
            return (
                header
                + "Viết mã Python SymPy để kiểm tra lời giải đề xuất cho bài toán sau. "
                "Thực hiện kiểm tra bằng phép tính SymPy (không gán trực tiếp True/False) "
                "và gán kết quả kiểm tra (boolean) cho biến `result`.\n\n"
                f"Bài toán:\n{payload['problem']}\n\n"
                f"Lời giải đề xuất:\n{payload['text_solution']}"
            )
        return (
            header
            + "Write executable SymPy Python code to verify the proposed solution to the math problem below. "
            "Perform actual symbolic checks using SymPy (do not hardcode True/False) "
            "and assign the boolean verification outcome to `result`.\n\n"
            f"Problem:\n{payload['problem']}\n\n"
            f"Proposed Solution:\n{payload['text_solution']}"
        )
    if task_type == "sympy_solve":
        if lang == "vi":
            return (
                header
                + "Mô hình hóa và giải bài toán sau bằng mã Python SymPy chạy được, "
                "gán đáp án cuối cùng cho biến `result`.\n\n"
                f"Bài toán:\n{payload['problem']}"
            )
        return (
            header
            + "Model and solve the following math problem in executable SymPy Python code "
            "that assigns the final answer to `result`.\n\n"
            f"Problem:\n{payload['problem']}"
        )
    if task_type == "sympy_fix":
        if lang == "vi":
            return (
                header
                + "Sửa đoạn mã SymPy Python bị lỗi bên dưới để nó chạy đúng và giải đúng bài toán, "
                "gán đáp án cuối cùng cho biến `result`.\n\n"
                f"Bài toán:\n{payload['problem']}\n\n"
                f"Mã lỗi:\n{payload['buggy_code']}"
            )
        return (
            header
            + "Fix the buggy SymPy Python code below so it executes cleanly and correctly solves the problem, "
            "assigning the final answer to `result`.\n\n"
            f"Problem:\n{payload['problem']}\n\n"
            f"Buggy code:\n{payload['buggy_code']}"
        )
    if task_type == "sympy_explain":
        if lang == "vi":
            return (
                header
                + "Giải thích ngắn gọn bằng tiếng Việt đoạn mã SymPy sau làm gì, "
                "các bước toán học chính và kết quả cuối cùng.\n\n"
                f"Mã SymPy:\n{payload['sympy_code']}"
            )
        return (
            header
            + "Briefly explain in English what the following SymPy code computes, "
            "the key mathematical steps, and the final result.\n\n"
            f"SymPy code:\n{payload['sympy_code']}"
        )
    raise ValueError(f"Unknown task_type: {task_type}")


def extract_json_object(text: str) -> dict[str, Any]:
    s = text.strip()
    # Strip markdown code fences if present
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
        # Repair unescaped LaTeX backslashes (e.g. \sin, \frac, \pi, \sqrt) inside JSON strings
        repaired = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", s)
        return json.loads(repaired)


def make_system_prompt() -> str:
    return (
        "You are an expert mathematics and SymPy Python data generator. "
        "You always output a single valid JSON object with no extra prose. "
        "All SymPy code must:\n"
        "1. Start with `import sympy as sp`.\n"
        "2. Define all symbols explicitly with `sp.Symbol(...)` or `sp.symbols(...)`.\n"
        "3. Use `**` for exponentiation (NEVER `^` in valid SymPy code) and explicit `*` for multiplication.\n"
        "4. Assign the final answer to a variable named `result`.\n"
        "5. Be concise (prefer 3-12 lines, minimal comments), self-contained, and execute in < 1 second without plotting or I/O.\n"
        "6. NEVER include meta-commentary referencing prompts, `expected_repr`, verification formats, or evaluation scripts.\n"
        "When language is `vi`, write natural, accurate Vietnamese mathematical text (with proper diacritics). "
        "When language is `en`, write clear English mathematical text."
    )


def build_generation_user_prompt(
    task_type: str,
    lang: str,
    category: str,
    difficulty: str,
    seed_hint: str,
    verify_should_be_valid: bool | None = None,
    diversity_hint: str = "",
) -> str:
    lang_name = "Vietnamese (tiếng Việt, with diacritics)" if lang == "vi" else "English"
    common = (
        f"Generate ONE original math task sample.\n"
        f"- task_type: {task_type}\n"
        f"- language: {lang} ({lang_name})\n"
        f"- category: {category}\n"
        f"- difficulty: {difficulty}\n"
        f"- uniqueness_seed: {seed_hint}\n"
        f"- diversity_constraint: Avoid overused textbook clichés (do NOT use x^2 - 5x + 6 = 0, 3x + 5 = 20, or (x^2 - 1)/(x - 1)). {diversity_hint}\n\n"
    )

    if task_type == "sympy_translate":
        return common + (
            "Return JSON with exact keys:\n"
            "{\n"
            '  "text_solution": "A concise step-by-step math solution in the target language showing the problem, steps, and final answer.",\n'
            '  "sympy_code": "import sympy as sp\\n...\\nresult = ...",\n'
            '  "expected_repr": "Valid SymPy Python expression matching `result` (e.g., [2, 3], 12*x**3 - 4*x, Rational(5, 2))",\n'
            '  "eval_mode": "one of: expr_eq | set_eq | dict_eq | ode_eq | exact"\n'
            "}\n"
            "Tips: For solve() single/multi roots use `set_eq` and list expected_repr like `[2, 3]`. "
            "For systems returning a dict use `dict_eq` like `{x: 2, y: 1}`. "
            "For expressions/derivatives/integrals/limits/series/matrix determinants use `expr_eq`. "
            "For ODE dsolve use `ode_eq` and ensure C1/C2 match."
        )

    if task_type == "sympy_verify_solution":
        validity_note = (
            "The proposed solution MUST be MATHEMATICALLY CORRECT, so `sympy_code` MUST compute `result = True` using real SymPy checks."
            if verify_should_be_valid
            else (
                "The proposed solution MUST be written in confident first-person as a genuine student attempt that makes ONE SUBTLE MATHEMATICAL ERROR "
                "(e.g. sign error, missing root, wrong derivative rule, arithmetic slip, wrong factor) and concludes with the wrong final answer. "
                "NEVER self-correct, NEVER write 'Wait...' or 'Let's double-check', and NEVER mention 'proposed solution', 'flawed', or 'sign error' inside `text_solution`."
            )
        )
        exp_bool = "True" if verify_should_be_valid else "False"
        return common + (
            f"{validity_note}\n"
            "CRITICAL: `sympy_code` MUST actually encode the mathematical problem and the claimed solution/answer "
            "and compare them using SymPy functions (e.g., `sp.simplify(lhs - rhs) == 0`, `sp.solve(...)`, `sp.diff(...)`, "
            "`sp.integrate(...)`, `sp.Matrix(...).det()`, etc.). Do NOT hardcode `result = True` or `result = False`.\n"
            "Return JSON with exact keys:\n"
            "{\n"
            '  "problem": "The math problem statement in the target language.",\n'
            '  "text_solution": "The proposed step-by-step solution (correct or subtly flawed as instructed) in the target language.",\n'
            '  "is_valid": ' + ("true" if verify_should_be_valid else "false") + ",\n"
            '  "error_type": "none if valid, else short tag like sign_error | wrong_coeff | missing_root | calc_error",\n'
            '  "sympy_code": "import sympy as sp\\n...\\nresult = bool(...)",\n'
            f'  "expected_repr": "{exp_bool}",\n'
            '  "eval_mode": "bool_eq"\n'
            "}"
        )

    if task_type == "sympy_solve":
        return common + (
            "Return JSON with exact keys:\n"
            "{\n"
            '  "problem": "A self-contained math problem (equation, calculus, matrix, ODE, or word problem) in the target language.",\n'
            '  "text_solution": "A short reference solution explanation in the target language.",\n'
            '  "sympy_code": "import sympy as sp\\n...\\nresult = ...",\n'
            '  "expected_repr": "Valid SymPy Python expression matching `result`",\n'
            '  "eval_mode": "one of: expr_eq | set_eq | dict_eq | ode_eq | exact"\n'
            "}"
        )

    if task_type == "sympy_fix":
        bug_hints = [
            "using `^` instead of `**`",
            "missing `*` multiplication operator (e.g. `2x` instead of `2*x`)",
            "using a wrong sign or wrong coefficient from the problem statement",
            "passing an equation incorrectly (e.g. using `=` instead of `sp.Eq`)",
            "forgetting the `sp.` prefix or using a wrong SymPy function argument",
        ]
        bug_hint = bug_hints[hash(seed_hint) % len(bug_hints)]
        return common + (
            f"Create a realistic buggy SymPy snippet strictly matching category `{category}` featuring this bug: {bug_hint}, "
            "along with the corrected working SymPy code. "
            "Do NOT hint at or reveal the bug inside `problem`, do NOT put any `#` comments inside `buggy_code`, "
            "and write `text_solution` as a pure mathematical derivation (do NOT mention code bugs).\n"
            "Return JSON with exact keys:\n"
            "{\n"
            '  "problem": "The pure math problem statement in the target language (no coding hints).",\n'
            '  "text_solution": "Concise step-by-step mathematical solution to the problem in the target language (no code debugging notes).",\n'
            '  "buggy_code": "The broken SymPy code snippet (MUST fail to parse, fail to execute, or produce the wrong result).",\n'
            '  "sympy_code": "import sympy as sp\\n...\\nresult = ...",\n'
            '  "expected_repr": "Valid SymPy Python expression matching `result` of the FIXED code",\n'
            '  "eval_mode": "one of: expr_eq | set_eq | dict_eq | ode_eq | exact"\n'
            "}"
        )

    if task_type == "sympy_explain":
        return common + (
            "Return JSON with exact keys:\n"
            "{\n"
            '  "sympy_code": "import sympy as sp\\n...\\nresult = ...",\n'
            '  "text_solution": "Concise mathematical explanation in the target language describing what the code does, key steps, and MUST explicitly state the exact final mathematical answer.",\n'
            '  "expected_repr": "Valid SymPy Python expression matching `result` of `sympy_code`",\n'
            '  "eval_mode": "one of: expr_eq | set_eq | dict_eq | ode_eq | exact"\n'
            "}"
        )

    raise ValueError(f"Unknown task_type: {task_type}")


def build_slot_plan(
    count: int,
    rng: random.Random,
    start_index: int = 0,
    split: str = "train",
) -> list[dict[str, Any]]:
    """Build a balanced EN/VI, task-type, category, and difficulty slot plan."""
    tasks: list[str] = []
    if count == 10:
        # Clean 10-sample pipeline test: 5 EN + 5 VI, exactly 1 of each task per language!
        for t in ["sympy_translate", "sympy_verify_solution", "sympy_solve", "sympy_fix", "sympy_explain"]:
            tasks.append(t)
        slots: list[dict[str, Any]] = []
        cats = CATEGORIES[:]
        rng.shuffle(cats)
        cat_i = 0
        for t_i, task_type in enumerate(tasks):
            for lang in ["en", "vi"]:
                idx = start_index + len(slots)
                slots.append(
                    {
                        "slot_id": f"{split}_{idx:05d}",
                        "task_type": task_type,
                        "lang": lang,
                        "category": cats[cat_i % len(cats)],
                        "difficulty": DIFFICULTIES[(idx // 2) % len(DIFFICULTIES)],
                        "verify_should_be_valid": (lang == "en") if (t_i % 2 == 0) else (lang == "vi"),
                    }
                )
                cat_i += 1
        return slots

    # General balanced weighted schedule
    weighted_pool: list[str] = []
    for t, w in TASK_WEIGHTS.items():
        weighted_pool.extend([t] * w)

    slots = []
    half = count // 2
    langs = ["en"] * half + ["vi"] * (count - half)
    rng.shuffle(langs)

    # Track alternating validity for sympy_verify_solution
    verify_counter = {"en": 0, "vi": 0}
    for i in range(count):
        idx = start_index + i
        lang = langs[i]
        task_type = weighted_pool[(idx * 7 + rng.randint(0, 99)) % len(weighted_pool)]
        category = CATEGORIES[(idx + rng.randint(0, len(CATEGORIES) - 1)) % len(CATEGORIES)]
        difficulty = DIFFICULTIES[idx % len(DIFFICULTIES)]
        v_valid: bool | None = None
        if task_type == "sympy_verify_solution":
            v_valid = (verify_counter[lang] % 2) == 0
            verify_counter[lang] += 1
        slots.append(
            {
                "slot_id": f"{split}_{idx:05d}",
                "task_type": task_type,
                "lang": lang,
                "category": category,
                "difficulty": difficulty,
                "verify_should_be_valid": v_valid,
            }
        )
    return slots


def validate_and_build_row(
    slot: dict[str, Any],
    data: dict[str, Any],
    timeout_s: float,
) -> tuple[dict[str, Any] | None, str]:
    task_type = slot["task_type"]
    lang = slot["lang"]
    category = slot["category"]
    difficulty = slot["difficulty"]

    sympy_code = strip_python_comments(strip_markdown_fences(str(data.get("sympy_code", ""))))
    expected_repr = str(data.get("expected_repr", "")).strip()
    eval_mode = str(data.get("eval_mode", "expr_eq")).strip()
    text_solution = str(data.get("text_solution", "")).strip()

    if not sympy_code or not text_solution:
        return None, "missing_required_fields"
    if has_caret_operator(sympy_code):
        return None, "caret_in_valid_code"
    if has_meta_leak(text_solution) is not None:
        return None, f"meta_leak:{has_meta_leak(text_solution)}"

    if task_type in {"sympy_translate", "sympy_solve", "sympy_fix"}:
        uses_sp, reason = check_verify_solution_uses_sympy(sympy_code)
        if not uses_sp:
            return None, f"no_real_sympy:{reason}"

    if task_type == "sympy_verify_solution":
        problem = str(data.get("problem", "")).strip()
        if not problem:
            return None, "missing_problem"
        exp_bool = "True" if slot["verify_should_be_valid"] else "False"
        res = verify_sympy_code(
            sympy_code,
            expected_repr=exp_bool,
            eval_mode="bool_eq",
            timeout_s=timeout_s,
            require_sympy_verify=True,
        )
        if not (res["syntax_ok"] and res["exec_ok"] and res["match"] and res["verify_anti_shortcut_ok"]):
            return None, f"verify_failed:{res['error']}"
        prompt = build_prompt(task_type, lang, {"problem": problem, "text_solution": text_solution})
        row = {
            "id": slot["slot_id"],
            "lang": lang,
            "task_type": task_type,
            "category": category,
            "difficulty": difficulty,
            "prompt": prompt,
            "problem": problem,
            "text_solution": text_solution,
            "sympy_code": sympy_code,
            "target": sympy_code,
            "expected_repr": exp_bool,
            "eval_mode": "bool_eq",
            "eval_method": "mechanical",
            "is_valid": bool(slot["verify_should_be_valid"]),
            "error_type": str(data.get("error_type", "none")),
        }
        return row, "ok"

    if task_type == "sympy_translate":
        res = verify_sympy_code(sympy_code, expected_repr=expected_repr, eval_mode=eval_mode, timeout_s=timeout_s)
        if not (res["syntax_ok"] and res["exec_ok"] and res["match"]):
            return None, f"translate_failed:{res['error']}"
        prompt = build_prompt(task_type, lang, {"text_solution": text_solution})
        row = {
            "id": slot["slot_id"],
            "lang": lang,
            "task_type": task_type,
            "category": category,
            "difficulty": difficulty,
            "prompt": prompt,
            "text_solution": text_solution,
            "sympy_code": sympy_code,
            "target": sympy_code,
            "expected_repr": expected_repr,
            "eval_mode": eval_mode,
            "eval_method": "mechanical",
        }
        return row, "ok"

    if task_type == "sympy_solve":
        problem = str(data.get("problem", "")).strip()
        if not problem:
            return None, "missing_problem"
        res = verify_sympy_code(sympy_code, expected_repr=expected_repr, eval_mode=eval_mode, timeout_s=timeout_s)
        if not (res["syntax_ok"] and res["exec_ok"] and res["match"]):
            return None, f"solve_failed:{res['error']}"
        prompt = build_prompt(task_type, lang, {"problem": problem})
        row = {
            "id": slot["slot_id"],
            "lang": lang,
            "task_type": task_type,
            "category": category,
            "difficulty": difficulty,
            "prompt": prompt,
            "problem": problem,
            "text_solution": text_solution,
            "sympy_code": sympy_code,
            "target": sympy_code,
            "expected_repr": expected_repr,
            "eval_mode": eval_mode,
            "eval_method": "mechanical",
        }
        return row, "ok"

    if task_type == "sympy_fix":
        problem = str(data.get("problem", "")).strip()
        buggy_code = strip_python_comments(strip_markdown_fences(str(data.get("buggy_code", ""))))
        if not problem or not buggy_code:
            return None, "missing_problem_or_buggy"
        if buggy_code.strip() == sympy_code.strip():
            return None, "buggy_equals_fixed"
        # Fixed code must PASS
        fix_res = verify_sympy_code(sympy_code, expected_repr=expected_repr, eval_mode=eval_mode, timeout_s=timeout_s)
        if not (fix_res["syntax_ok"] and fix_res["exec_ok"] and fix_res["match"]):
            return None, f"fix_target_failed:{fix_res['error']}"
        # Buggy code must FAIL (syntax, caret, exec, or mismatch)
        bug_res = verify_sympy_code(
            buggy_code,
            expected_repr=expected_repr,
            eval_mode=eval_mode,
            timeout_s=timeout_s,
            forbid_caret=True,
        )
        if bug_res["syntax_ok"] and bug_res["exec_ok"] and bug_res["match"] and not bug_res["caret_error"]:
            return None, "buggy_code_actually_passed"
        prompt = build_prompt(task_type, lang, {"problem": problem, "buggy_code": buggy_code})
        row = {
            "id": slot["slot_id"],
            "lang": lang,
            "task_type": task_type,
            "category": category,
            "difficulty": difficulty,
            "prompt": prompt,
            "problem": problem,
            "buggy_code": buggy_code,
            "text_solution": text_solution,
            "sympy_code": sympy_code,
            "target": sympy_code,
            "expected_repr": expected_repr,
            "eval_mode": eval_mode,
            "eval_method": "mechanical",
        }
        return row, "ok"

    if task_type == "sympy_explain":
        res = verify_sympy_code(sympy_code, expected_repr=expected_repr, eval_mode=eval_mode, timeout_s=timeout_s)
        if not (res["syntax_ok"] and res["exec_ok"] and res["match"]):
            return None, f"explain_code_failed:{res['error']}"
        prompt = build_prompt(task_type, lang, {"sympy_code": sympy_code})
        row = {
            "id": slot["slot_id"],
            "lang": lang,
            "task_type": task_type,
            "category": category,
            "difficulty": difficulty,
            "prompt": prompt,
            "text_solution": text_solution,
            "sympy_code": sympy_code,
            "target": text_solution,
            "expected_repr": expected_repr,
            "eval_mode": eval_mode,
            "eval_method": "llm_judge",
        }
        return row, "ok"

    return None, f"unknown_task:{task_type}"


async def generate_one(
    client: AsyncOpenAI,
    model: str,
    slot: dict[str, Any],
    sem: asyncio.Semaphore,
    rng: random.Random,
    max_retries: int,
    timeout_s: float,
    temperature: float,
    disable_thinking: bool = True,
) -> tuple[dict[str, Any] | None, list[str]]:
    reasons: list[str] = []
    sys_prompt = make_system_prompt()
    for attempt in range(max_retries):
        seed_hint = f"{slot['slot_id']}-try{attempt}-{rng.randint(1000, 99999)}"
        c1, c2, c3 = rng.randint(2, 11), rng.randint(-9, 9) or 3, rng.randint(1, 15)
        var_name = rng.choice(["x", "x", "x", "t", "u"])
        diversity_hint = f"Use distinct numbers inspired by ({c1}, {c2}, {c3}) and primary variable `{var_name}` where natural."
        user_prompt = build_generation_user_prompt(
            task_type=slot["task_type"],
            lang=slot["lang"],
            category=slot["category"],
            difficulty=slot["difficulty"],
            seed_hint=seed_hint,
            verify_should_be_valid=slot.get("verify_should_be_valid"),
            diversity_hint=diversity_hint,
        )
        req_kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": 1024,
        }
        if disable_thinking:
            req_kwargs["extra_body"] = {"enable_thinking": False}
        async with sem:
            try:
                resp = await client.chat.completions.create(**req_kwargs)
                raw = resp.choices[0].message.content or ""
            except Exception as exc:  # noqa: BLE001
                reasons.append(f"api_error:{type(exc).__name__}:{exc}")
                await asyncio.sleep(min(2.0 * (attempt + 1), 8.0))
                continue

        try:
            parsed = extract_json_object(raw)
        except Exception as exc:  # noqa: BLE001
            reasons.append(f"json_parse_error:{exc}")
            continue

        row, status = await asyncio.to_thread(validate_and_build_row, slot, parsed, timeout_s)
        if row is not None:
            return row, reasons
        reasons.append(status)

    return None, reasons


def load_seen_hashes(paths: list[Path]) -> tuple[set[str], set[str]]:
    dedup_set: set[str] = set()
    prob_set: set[str] = set()
    for p in paths:
        if p.exists():
            for row in load_jsonl(p):
                dedup_set.add(dedup_hash(row))
                prob_set.add(problem_hash(row))
    return dedup_set, prob_set


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


async def run_generation(args: argparse.Namespace) -> None:
    load_dotenv(Path(".env"))
    base_url = os.getenv("BASE_URL")
    api_key = os.getenv("API_KEY")
    model = args.model or os.getenv("BASE_MODEL", "deepseek-v4.1-flash-1214")

    if not api_key or not base_url:
        raise SystemExit("Missing BASE_URL or API_KEY in .env")

    client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=60.0)
    rng = random.Random(args.seed)
    disable_thinking = not args.enable_thinking

    # Preset defaults
    if args.preset == "test":
        chunk_size = args.chunk_size or 10
        target_count = args.target_count or 10
    else:
        chunk_size = args.chunk_size or 100
        target_count = args.target_count or 1600

    out_path: Path = args.out
    existing_rows = load_jsonl(out_path) if out_path.exists() else []
    already_have = len(existing_rows)

    dedup_paths = [out_path] + list(args.dedup_against or [])
    seen_dedup, seen_prob = load_seen_hashes(dedup_paths)

    print(
        f"=== DeepSeek Data Generation ===\n"
        f"Model:        {model}\n"
        f"Split:        {args.split} | Preset: {args.preset}\n"
        f"Output:       {out_path} (existing={already_have})\n"
        f"Target count: {target_count} | Chunk size: {chunk_size}\n"
        f"Concurrency:  {args.concurrency} | Max retries: {args.max_retries}\n"
        f"Dedup hashes: {len(seen_dedup)} exact, {len(seen_prob)} problem\n"
    )

    if already_have >= target_count:
        print(f"Target count {target_count} already reached ({already_have} rows). Nothing to do.")
        return

    sem = asyncio.Semaphore(args.concurrency)
    chunks_done = 0
    total_added = 0
    total_rejected = 0
    reject_counter: Counter[str] = Counter()
    start_time = time.time()

    # Monotonic slot ID counter to guarantee unique IDs across chunks even when earlier slots fail
    next_slot_id = already_have
    for r in existing_rows:
        m = re.search(r"(\d+)$", str(r.get("id", "")))
        if m:
            next_slot_id = max(next_slot_id, int(m.group(1)) + 1)

    while (already_have + total_added) < target_count:
        if args.max_chunks is not None and chunks_done >= args.max_chunks:
            print(f"Reached --max-chunks={args.max_chunks}. Stopping cleanly.")
            break

        remaining = target_count - (already_have + total_added)
        this_chunk = min(chunk_size, remaining)
        slot_start = next_slot_id
        next_slot_id += this_chunk
        slots = build_slot_plan(this_chunk, rng=rng, start_index=slot_start, split=args.split)

        t0 = time.time()
        print(f"[Chunk {chunks_done + 1}] Generating {this_chunk} samples (slots {slot_start}..{slot_start + this_chunk - 1})...")
        tasks = [
            generate_one(
                client=client,
                model=model,
                slot=slot,
                sem=sem,
                rng=rng,
                max_retries=args.max_retries,
                timeout_s=args.timeout,
                temperature=args.temperature,
                disable_thinking=disable_thinking,
            )
            for slot in slots
        ]
        results = await asyncio.gather(*tasks)

        accepted: list[dict[str, Any]] = []
        chunk_rej = 0
        for row, reasons in results:
            for r in reasons:
                reject_counter[r.split(":", 1)[0]] += 1
            if row is None:
                chunk_rej += 1
                continue
            dh = dedup_hash(row)
            ph = problem_hash(row)
            if dh in seen_dedup or (args.split == "benchmark" and ph in seen_prob):
                chunk_rej += 1
                reject_counter["duplicate"] += 1
                continue
            seen_dedup.add(dh)
            seen_prob.add(ph)
            accepted.append(row)

        if accepted:
            append_jsonl(out_path, accepted)

        chunks_done += 1
        total_added += len(accepted)
        total_rejected += chunk_rej
        dt = time.time() - t0
        by_lang = Counter(r["lang"] for r in accepted)
        by_task = Counter(r["task_type"] for r in accepted)
        print(
            f"[Chunk {chunks_done}] Saved {len(accepted)}/{this_chunk} "
            f"(rejected={chunk_rej}) in {dt:.1f}s | langs={dict(by_lang)} | tasks={dict(by_task)}"
        )

    elapsed = time.time() - start_time
    print(
        f"\n=== Summary ===\n"
        f"Chunks completed: {chunks_done}\n"
        f"Added samples:    {total_added} (total in file: {already_have + total_added})\n"
        f"Rejected slots:   {total_rejected}\n"
        f"Elapsed:          {elapsed:.1f}s\n"
        f"Top rejection reasons: {dict(reject_counter.most_common(10))}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=["test", "full"], default="test")
    parser.add_argument("--split", choices=["train", "val", "benchmark", "test"], default="test")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=None, help="Override preset chunk size (test=10, full=100)")
    parser.add_argument("--target-count", type=int, default=None, help="Total target rows in output JSONL")
    parser.add_argument("--max-chunks", type=int, default=None, help="Stop after N chunks")
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=3.0)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--enable-thinking", action="store_true", help="Allow model reasoning/thinking (disabled by default)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dedup-against",
        type=Path,
        nargs="*",
        default=[Path("data/sympy_tasks.jsonl")],
        help="Additional JSONL files to deduplicate against",
    )
    args = parser.parse_args()
    asyncio.run(run_generation(args))


if __name__ == "__main__":
    main()
