#!/usr/bin/env python3
"""Chunked async DeepSeek data generator for bilingual (EN/VI) K-12 & University SymPy datasets.

Supports orthogonal sampling across:
- Level (60% K-12 / 40% University): k12_middle (18%), k12_high (42%), university (40%)
- Topic & Sub-topic: 21 structured topics with 3-6 concrete sub-topics each
- Complexity tier: L1_direct (25%), L2_multistep (35%), L3_constrained (25%), L4_synthesis (15%)
- Skill: 10 mathematical/symbolic skills
- Task: 9 tasks (5 original + 4 new: sympy_verify_step, sympy_word_problem,
  sympy_prove_identity, sympy_latex_to_sympy)
- Notation style: LaTeX, ASCII, Unicode, EN/VI exam & textbook styles

Every generated sample is verified with `sympy_verifier.py` before being written to disk.
Output JSONL rows remain 100% compatible with the Rust `t5gemma2-bench` runner and existing
training/eval scripts.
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

# Allow importing sibling scripts
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sympy_verifier import (  # noqa: E402
    ast_skeleton_hash,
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
from taxonomy import (  # noqa: E402
    COMPLEXITY_DESCRIPTIONS,
    NOTATION_HINTS,
    TASK_WEIGHTS,
    sample_bug,
    sample_slot_axes,
    sample_student_mistake,
    weighted_choice,
)


def _base_metadata(slot: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": slot["slot_id"],
        "lang": slot["lang"],
        "task_type": slot["task_type"],
        "category": slot["category"],
        "difficulty": slot["difficulty"],
        "level": slot["level"],
        "topic": slot["topic"],
        "subtopic": slot["subtopic"],
        "skill": slot["skill"],
        "complexity": slot["complexity"],
        "notation_style": slot["notation_style"],
        "problem_group_id": slot["problem_group_id"],
    }


# Multi-template natural prompt paraphrases (reduces rigid template overfitting).
# Canonical header is kept when `use_header=True` (~60% during training / always in eval).
_NATURAL_TEMPLATES: dict[str, dict[str, list[str]]] = {
    "sympy_solve": {
        "en": [
            "Model and solve the following math problem in executable SymPy Python code that assigns the final answer to `result`.\n\nProblem:\n{problem}",
            "Solve this using SymPy (assign the answer to `result`):\n{problem}",
            "Write Python SymPy code to compute the answer to this question (`result = ...`).\n{problem}",
            "Turn this math question into SymPy code and store the final answer in `result`:\n{problem}",
        ],
        "vi": [
            "Mô hình hóa và giải bài toán sau bằng mã Python SymPy chạy được, gán đáp án cuối cùng cho biến `result`.\n\nBài toán:\n{problem}",
            "Giải bài này bằng SymPy (gán kết quả vào biến `result`):\n{problem}",
            "Viết code Python SymPy để tính đáp án cho yêu cầu sau (`result = ...`):\n{problem}",
            "Chuyển câu hỏi toán sau thành mã SymPy và lưu kết quả cuối vào `result`:\n{problem}",
        ],
    },
    "sympy_to_math_solution": {
        "en": [
            "Using the SymPy code and its exact computed result below, write a natural, human-readable step-by-step mathematical solution (do not just describe Python syntax) ending with the verified answer.\n\nSymPy code:\n{sympy_code}\n\nComputed result:\n{computed_result}",
            "Write a clear textbook-style math solution from this SymPy code and its verified output:\n\nSymPy code:\n{sympy_code}\n\nComputed result:\n{computed_result}",
            "Back-translate this SymPy snippet and computed result into a normal step-by-step math derivation:\n\nSymPy code:\n{sympy_code}\n\nComputed result:\n{computed_result}",
        ],
        "vi": [
            "Dựa vào đoạn mã SymPy và kết quả tính được bên dưới, hãy viết lời giải toán học tự nhiên từng bước (dễ hiểu như lời giải trong sách, không chỉ mô tả cú pháp Python) kết thúc bằng đáp án đã tính.\n\nMã SymPy:\n{sympy_code}\n\nKết quả tính được:\n{computed_result}",
            "Viết lại đoạn code SymPy và kết quả chạy được dưới đây thành lời giải toán bình thường từng bước:\n\nMã SymPy:\n{sympy_code}\n\nKết quả tính được:\n{computed_result}",
            "Dịch ngược mã SymPy cùng kết quả tính được sau thành bài giải toán dễ hiểu:\n\nMã SymPy:\n{sympy_code}\n\nKết quả tính được:\n{computed_result}",
        ],
    },
}


# Canonical prompt builders (unified T5-style prefix or natural paraphrased prompt)
def build_prompt(
    task_type: str,
    lang: str,
    payload: dict[str, str],
    rng: random.Random | None = None,
    use_header: bool = True,
) -> str:
    header = f"[task: {task_type} | lang: {lang}]\n" if use_header else ""
    if task_type in _NATURAL_TEMPLATES and lang in _NATURAL_TEMPLATES[task_type]:
        tpls = _NATURAL_TEMPLATES[task_type][lang]
        tpl = rng.choice(tpls) if (rng is not None) else tpls[0]
        return header + tpl.format(**payload)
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
    if task_type == "sympy_verify_step":
        if lang == "vi":
            return (
                header
                + "Viết mã Python SymPy để kiểm tra từng bước của lời giải sau. "
                "Gán số thứ tự (bắt đầu từ 1) của bước sai đầu tiên cho biến `result`, "
                "hoặc gán `0` nếu tất cả các bước đều đúng.\n\n"
                f"Bài toán:\n{payload['problem']}\n\n"
                f"Các bước giải:\n{payload['text_solution']}"
            )
        return (
            header
            + "Write executable SymPy Python code to check each numbered step of the solution below. "
            "Assign the 1-indexed number of the first incorrect step to `result`, "
            "or `0` if every step is mathematically valid.\n\n"
            f"Problem:\n{payload['problem']}\n\n"
            f"Steps:\n{payload['text_solution']}"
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
    if task_type == "word_to_equations":
        if lang == "vi":
            return (
                header
                + "Đọc bài toán thực tế sau và trích xuất rõ các biến, điều kiện và hệ phương trình/biểu thức toán học cần giải (không cần viết code Python).\n\n"
                f"Bài toán:\n{payload['problem']}"
            )
        return (
            header
            + "Read the applied word problem below and extract the variables, domain constraints, and mathematical equations/expressions to solve (plain math text, no Python code).\n\n"
            f"Problem:\n{payload['problem']}"
        )
    if task_type == "sympy_word_problem":
        if lang == "vi":
            return (
                header
                + "Đọc bài toán thực tế sau, thiết lập phương trình/ràng buộc và viết mã Python SymPy "
                "để giải, gán đáp án cuối cùng cho biến `result`.\n\n"
                f"Bài toán:\n{payload['problem']}"
            )
        return (
            header
            + "Read the applied word problem below, formulate the mathematical equations/constraints, "
            "and write executable SymPy Python code assigning the final answer to `result`.\n\n"
            f"Problem:\n{payload['problem']}"
        )
    if task_type == "sympy_prove_identity":
        if lang == "vi":
            return (
                header
                + "Viết mã Python SymPy để kiểm chứng khẳng định/đẳng thức toán học sau là đúng hay sai. "
                "Sử dụng phép biến đổi ký hiệu SymPy (không gán trực tiếp True/False) "
                "và gán kết quả boolean cho biến `result`.\n\n"
                f"Khẳng định:\n{payload['problem']}"
            )
        return (
            header
            + "Write executable SymPy Python code to test whether the mathematical identity or claim below holds. "
            "Use symbolic SymPy operations (do not hardcode True/False) "
            "and assign the boolean outcome to `result`.\n\n"
            f"Claim:\n{payload['problem']}"
        )
    if task_type == "sympy_latex_to_sympy":
        if lang == "vi":
            return (
                header
                + "Chuyển biểu thức hoặc yêu cầu toán học dạng LaTeX sau thành mã Python SymPy chạy được "
                "và gán kết quả cho biến `result`.\n\n"
                f"LaTeX:\n{payload['problem']}"
            )
        return (
            header
            + "Convert the following LaTeX mathematical expression or request into executable "
            "SymPy Python code that assigns the computed value to `result`.\n\n"
            f"LaTeX:\n{payload['problem']}"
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
    if task_type == "sympy_to_math_solution":
        return common + (
            "Write a SymPy snippet AND back-translate it into a natural, human-readable step-by-step math solution in the target language "
            "(show the algebraic/calculus steps and final answer clearly in normal math prose, NOT a line-by-line Python code walkthrough).\n"
            "Return JSON with exact keys:\n"
            "{\n"
            '  "sympy_code": "import sympy as sp\\n...\\nresult = ...",\n'
            '  "text_solution": "Natural step-by-step math solution in the target language stating the problem and exact final answer.",\n'
            '  "expected_repr": "Valid SymPy Python expression matching `result` of `sympy_code`",\n'
            '  "eval_mode": "one of: expr_eq | set_eq | dict_eq | ineq_eq | ode_eq | exact"\n'
            "}"
        )

    if task_type == "sympy_explain":
        comp_res = payload.get("computed_result", "")
        if lang == "vi":
            res_block = f"\n\nKết quả tính được:\n{comp_res}" if comp_res else ""
            return (
                header
                + "Giải thích ngắn gọn bằng tiếng Việt đoạn mã SymPy sau làm gì, "
                "các bước toán học chính và kết quả cuối cùng.\n\n"
                f"Mã SymPy:\n{payload['sympy_code']}{res_block}"
            )
        res_block = f"\n\nComputed result:\n{comp_res}" if comp_res else ""
        return (
            header
            + "Briefly explain in English what the following SymPy code computes, "
            "the key mathematical steps, and the final result.\n\n"
            f"SymPy code:\n{payload['sympy_code']}{res_block}"
        )
    raise ValueError(f"Unknown task_type: {task_type}")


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


def make_system_prompt() -> str:
    return (
        "You are an expert K-12 & university mathematics and SymPy Python data generator. "
        "You always output a single valid JSON object with no extra prose. "
        "All valid SymPy code must:\n"
        "1. Start with `import sympy as sp`.\n"
        "2. Define all symbols explicitly with `sp.Symbol(...)` or `sp.symbols(...)` (use `real=True` or `positive=True` when domain requires).\n"
        "3. Use `**` for exponentiation (NEVER `^` in valid SymPy code), explicit `*` for multiplication, and `sp.Rational(p, q)` instead of bare float fractions like `1/3`.\n"
        "4. Assign the final answer to a variable named `result` (do NOT call `print(...)`).\n"
        "5. Be concise (prefer 3-14 lines, zero `#` comments), self-contained, and execute in < 1 second without plotting or I/O.\n"
        "6. NEVER include meta-commentary referencing prompts, `expected_repr`, verification formats, or evaluation scripts.\n"
        "When language is `vi`, write natural, accurate Vietnamese mathematical text (with proper diacritics). "
        "When language is `en`, write clear English mathematical text."
    )


def build_generation_user_prompt(
    slot: dict[str, Any],
    seed_hint: str,
    diversity_hint: str = "",
) -> str:
    task_type = slot["task_type"]
    lang = slot["lang"]
    lang_name = "Vietnamese (tiếng Việt, with diacritics)" if lang == "vi" else "English"
    comp_desc = COMPLEXITY_DESCRIPTIONS.get(slot["complexity"], "")
    style_hint = NOTATION_HINTS.get(slot["notation_style"], "")

    common = (
        f"Generate ONE original math task sample.\n"
        f"- task_type: {task_type}\n"
        f"- language: {lang} ({lang_name})\n"
        f"- education_level: {slot['level']}\n"
        f"- topic: {slot['topic']} | subtopic: {slot['subtopic']}\n"
        f"- skill: {slot['skill']}\n"
        f"- complexity: {slot['complexity']} ({comp_desc})\n"
        f"- notation_style: {slot['notation_style']} — {style_hint}\n"
        f"- uniqueness_seed: {seed_hint}\n"
        f"- diversity_constraint: Avoid overused textbook clichés (do NOT use x^2 - 5x + 6 = 0, 3x + 5 = 20, or (x^2 - 1)/(x - 1)). {diversity_hint}\n\n"
    )

    if task_type == "sympy_translate":
        return common + (
            "Return JSON with exact keys:\n"
            "{\n"
            '  "text_solution": "A concise step-by-step math solution in the target language showing the problem, steps, and final answer.",\n'
            '  "sympy_code": "import sympy as sp\\n...\\nresult = ...",\n'
            '  "expected_repr": "Valid SymPy Python expression matching `result` (e.g., [2, 3], 12*x**3 - 4*x, Rational(5, 2), Interval.open(-1, 3))",\n'
            '  "eval_mode": "one of: expr_eq | set_eq | dict_eq | ineq_eq | ode_eq | exact"\n'
            "}\n"
            "Tips: For solve() roots use `set_eq`. For systems returning a dict use `dict_eq`. "
            "For inequalities returning Interval/Union/Relational use `ineq_eq`. "
            "For ODE dsolve use `ode_eq`."
        )

    if task_type == "sympy_verify_solution":
        should_be_valid = bool(slot.get("verify_should_be_valid"))
        err_code, err_desc = slot.get("mistake_spec") or ("sign_error", "subtle sign error")
        validity_note = (
            "The proposed solution MUST be MATHEMATICALLY CORRECT, so `sympy_code` MUST compute `result = True` using real SymPy checks."
            if should_be_valid
            else (
                f"The proposed solution MUST be written in confident first-person as a genuine student attempt that makes ONE error of type `{err_code}` ({err_desc}) "
                "and concludes with the wrong final answer. "
                "NEVER self-correct, NEVER write 'Wait...' or 'Chờ đã', and NEVER mention 'proposed solution', 'flawed', or the error name inside `text_solution`."
            )
        )
        exp_bool = "True" if should_be_valid else "False"
        return common + (
            f"{validity_note}\n"
            "CRITICAL: `sympy_code` MUST encode the problem and the student's claimed answer and verify them with real SymPy calls. Do NOT hardcode `result = True` or `result = False`.\n"
            "Return JSON with exact keys:\n"
            "{\n"
            '  "problem": "The math problem statement in the target language.",\n'
            '  "text_solution": "The proposed step-by-step solution in the target language.",\n'
            f'  "is_valid": {"true" if should_be_valid else "false"},\n'
            f'  "error_type": "{"none" if should_be_valid else err_code}",\n'
            '  "sympy_code": "import sympy as sp\\n...\\nresult = bool(...)",\n'
            f'  "expected_repr": "{exp_bool}",\n'
            '  "eval_mode": "bool_eq"\n'
            "}"
        )

    if task_type == "sympy_verify_step":
        bad_step = int(slot.get("bad_step_index", 0))
        err_code, err_desc = slot.get("mistake_spec") or ("sign_error", "subtle sign error")
        if bad_step == 0:
            step_note = (
                "Write 3 to 4 numbered steps (`Step 1: ...`, `Step 2: ...` or `Bước 1: ...`, `Bước 2: ...`) where EVERY step is mathematically correct. "
                "`sympy_code` MUST check each step symbolically and assign `result = 0`."
            )
        else:
            step_note = (
                f"Write 3 to 4 numbered steps (`Step 1: ...`, `Step 2: ...` or `Bước 1: ...`, `Bước 2: ...`) where steps before {bad_step} are valid, "
                f"and Step {bad_step} introduces a genuine student mistake of type `{err_code}` ({err_desc}). "
                "Do NOT self-correct or point out the mistake in `text_solution`. "
                f"`sympy_code` MUST check the steps sequentially using SymPy and assign the integer `result = {bad_step}` (computed by checking each step, NOT hardcoded)."
            )
        return common + (
            f"{step_note}\n"
            "Return JSON with exact keys:\n"
            "{\n"
            '  "problem": "The math problem statement in the target language.",\n'
            '  "text_solution": "Numbered step-by-step solution (3-4 steps) in the target language.",\n'
            f'  "first_bad_step": {bad_step},\n'
            f'  "error_type": "{"none" if bad_step == 0 else err_code}",\n'
            '  "sympy_code": "import sympy as sp\\n...\\nresult = first_bad_int",\n'
            f'  "expected_repr": "{bad_step}",\n'
            '  "eval_mode": "exact"\n'
            "}"
        )

    if task_type == "sympy_solve":
        return common + (
            "Return JSON with exact keys:\n"
            "{\n"
            '  "problem": "A self-contained math problem in the target language.",\n'
            '  "text_solution": "A short reference solution explanation in the target language.",\n'
            '  "sympy_code": "import sympy as sp\\n...\\nresult = ...",\n'
            '  "expected_repr": "Valid SymPy Python expression matching `result`",\n'
            '  "eval_mode": "one of: expr_eq | set_eq | dict_eq | ineq_eq | ode_eq | exact"\n'
            "}"
        )

    if task_type == "word_to_equations":
        return common + (
            "Create a realistic applied word problem AND its clean intermediate mathematical formulation (explicit variables, constraints, and equations/expressions BEFORE solving), plus the verified SymPy code.\n"
            "Return JSON with exact keys:\n"
            "{\n"
            '  "problem": "A clear applied word problem in the target language.",\n'
            '  "text_solution": "Explicit variable definitions, domain constraints, and equations to solve (Step 1 of modeling, concise math text in the target language).",\n'
            '  "sympy_code": "import sympy as sp\\n...\\nresult = ...",\n'
            '  "expected_repr": "Valid SymPy Python expression matching `result`",\n'
            '  "eval_mode": "one of: expr_eq | set_eq | dict_eq | ineq_eq | exact"\n'
            "}"
        )

    if task_type == "sympy_word_problem":
        return common + (
            "Create a realistic, self-contained applied word problem (physics, motion/rates, finance, geometry, probability, optimization, or real-life scenario) matching the topic and level.\n"
            "Return JSON with exact keys:\n"
            "{\n"
            '  "problem": "A clear applied word problem in the target language.",\n'
            '  "text_solution": "Concise step-by-step mathematical modeling and solution in the target language.",\n'
            '  "sympy_code": "import sympy as sp\\n...\\nresult = ...",\n'
            '  "expected_repr": "Valid SymPy Python expression matching `result`",\n'
            '  "eval_mode": "one of: expr_eq | set_eq | dict_eq | ineq_eq | exact"\n'
            "}"
        )

    if task_type == "sympy_prove_identity":
        should_be_valid = bool(slot.get("verify_should_be_valid"))
        claim_note = (
            "The mathematical identity/claim MUST be TRUE for its stated domain, so `sympy_code` verifies it symbolically and produces `result = True`."
            if should_be_valid
            else "The mathematical identity/claim MUST be FALSE (a plausible but invalid identity, e.g., wrong trig/log/algebra identity), so `sympy_code` tests it symbolically and produces `result = False`."
        )
        exp_bool = "True" if should_be_valid else "False"
        return common + (
            f"{claim_note}\n"
            "CRITICAL: `sympy_code` MUST use real SymPy checks (`sp.simplify`, `sp.trigsimp`, `sp.expand_log`, `sp.equals`, etc.). Do NOT hardcode `result = True` or `result = False`.\n"
            "Return JSON with exact keys:\n"
            "{\n"
            '  "problem": "The identity or mathematical claim to verify in the target language (with domain if needed).",\n'
            '  "text_solution": "Concise proof or counterexample explanation in the target language.",\n'
            f'  "is_valid": {"true" if should_be_valid else "false"},\n'
            '  "sympy_code": "import sympy as sp\\n...\\nresult = bool(...)",\n'
            f'  "expected_repr": "{exp_bool}",\n'
            '  "eval_mode": "bool_eq"\n'
            "}"
        )

    if task_type == "sympy_latex_to_sympy":
        return common + (
            "Create a pure LaTeX mathematical expression or request (e.g. `\\int_0^{\\pi} \\sin^2(x)\\,dx`, `\\lim_{x \\to 0} \\frac{\\tan x - x}{x^3}`, `\\det \\begin{pmatrix} ... \\end{pmatrix}`, or solving a LaTeX equation/inequality).\n"
            "Return JSON with exact keys:\n"
            "{\n"
            '  "problem": "The LaTeX math expression/equation/request (minimal words, mostly LaTeX).",\n'
            '  "text_solution": "Short final result explanation in the target language.",\n'
            '  "sympy_code": "import sympy as sp\\n...\\nresult = ...",\n'
            '  "expected_repr": "Valid SymPy Python expression matching `result`",\n'
            '  "eval_mode": "one of: expr_eq | set_eq | dict_eq | ineq_eq | ode_eq | exact"\n'
            "}"
        )

    if task_type == "sympy_fix":
        bug_tier, bug_type, bug_desc = slot.get("bug_spec") or ("api", "sign_flip", "wrong sign on one term")
        return common + (
            f"Create a realistic buggy SymPy snippet strictly matching topic `{slot['topic']}` featuring this bug: [{bug_tier}:{bug_type}] {bug_desc}\n"
            "IMPORTANT RULES:\n"
            "- Do NOT hint at or reveal the coding bug inside `problem`.\n"
            "- Do NOT put ANY `#` comments inside `buggy_code` or `sympy_code`.\n"
            "- Write `text_solution` as a PURE mathematical derivation of the answer (NEVER mention code, bugs, syntax errors, or debugging).\n"
            "Return JSON with exact keys:\n"
            "{\n"
            '  "problem": "The pure math problem statement in the target language (no coding hints).",\n'
            '  "text_solution": "Pure step-by-step mathematical solution in the target language (no code debugging notes).",\n'
            '  "buggy_code": "The broken SymPy code snippet (MUST fail to parse, fail to execute, use `^`, or produce the wrong result).",\n'
            '  "sympy_code": "import sympy as sp\\n...\\nresult = ...",\n'
            '  "expected_repr": "Valid SymPy Python expression matching `result` of the FIXED code",\n'
            '  "eval_mode": "one of: expr_eq | set_eq | dict_eq | ineq_eq | ode_eq | exact"\n'
            "}"
        )

    if task_type == "sympy_to_math_solution":
        return common + (
            "Write a SymPy snippet AND back-translate it into a natural, human-readable step-by-step math solution in the target language "
            "(show the algebraic/calculus steps and final answer clearly in normal math prose, NOT a line-by-line Python code walkthrough).\n"
            "Return JSON with exact keys:\n"
            "{\n"
            '  "sympy_code": "import sympy as sp\\n...\\nresult = ...",\n'
            '  "text_solution": "Natural step-by-step math solution in the target language stating the problem and exact final answer.",\n'
            '  "expected_repr": "Valid SymPy Python expression matching `result` of `sympy_code`",\n'
            '  "eval_mode": "one of: expr_eq | set_eq | dict_eq | ineq_eq | ode_eq | exact"\n'
            "}"
        )

    if task_type == "sympy_explain":
        return common + (
            "Return JSON with exact keys:\n"
            "{\n"
            '  "sympy_code": "import sympy as sp\\n...\\nresult = ...",\n'
            '  "text_solution": "Concise mathematical explanation in the target language describing what the code does, key steps, and MUST explicitly state the exact final mathematical answer.",\n'
            '  "expected_repr": "Valid SymPy Python expression matching `result` of `sympy_code`",\n'
            '  "eval_mode": "one of: expr_eq | set_eq | dict_eq | ineq_eq | ode_eq | exact"\n'
            "}"
        )

    raise ValueError(f"Unknown task_type: {task_type}")


def build_slot_plan(
    count: int,
    rng: random.Random,
    start_index: int = 0,
    split: str = "train",
    allowed_tasks: list[str] | None = None,
    allowed_topics: list[str] | None = None,
    forced_level: str | None = None,
    forced_complexity: str | None = None,
) -> list[dict[str, Any]]:
    """Build a balanced EN/VI, 60% K-12 / 40% Uni, multi-axis slot plan."""
    from taxonomy import COMPLEXITY_TO_DIFFICULTY, COMPLEXITY_WEIGHTS, NOTATION_STYLES_EN, NOTATION_STYLES_VI, TASK_DEFAULT_SKILL, TOPICS

    task_weights = {t: w for t, w in TASK_WEIGHTS.items() if (not allowed_tasks or t in allowed_tasks)}
    if not task_weights:
        raise ValueError(f"No valid tasks selected from: {allowed_tasks}")

    half = count // 2
    langs = ["en"] * half + ["vi"] * (count - half)
    rng.shuffle(langs)

    # Round-robin for very small pilot counts to ensure broad coverage
    use_round_robin = count <= len(task_weights) * 2
    task_keys = list(task_weights.keys())

    slots: list[dict[str, Any]] = []
    verify_counter = {"en": 0, "vi": 0}
    prove_counter = {"en": 0, "vi": 0}
    step_counter = {"en": 0, "vi": 0}

    for i in range(count):
        idx = start_index + i
        lang = langs[i]
        task_type = task_keys[i % len(task_keys)] if use_round_robin else weighted_choice(rng, task_weights)
        if allowed_topics:
            valid_topics = [t for t in allowed_topics if t in TOPICS]
            if not valid_topics:
                raise ValueError(f"No valid topics in --topics: {allowed_topics}")
            topic_key = rng.choice(valid_topics)
            tmeta = TOPICS[topic_key]
            comp = forced_complexity or weighted_choice(rng, COMPLEXITY_WEIGHTS)
            axes = {
                "level": tmeta["level"],
                "topic": topic_key,
                "category": tmeta["legacy_category"],
                "subtopic": rng.choice(tmeta["subtopics"]),
                "skill": TASK_DEFAULT_SKILL.get(task_type, rng.choice(tmeta["skills"])),
                "complexity": comp,
                "difficulty": COMPLEXITY_TO_DIFFICULTY[comp],
                "notation_style": rng.choice(NOTATION_STYLES_VI if lang == "vi" else NOTATION_STYLES_EN),
            }
        else:
            axes = sample_slot_axes(rng, task_type=task_type, lang=lang, level=forced_level, complexity=forced_complexity)

        v_valid: bool | None = None
        bad_step_index: int | None = None
        mistake_spec: tuple[str, str] | None = None
        bug_spec: tuple[str, str, str] | None = None

        if task_type == "sympy_verify_solution":
            v_valid = (verify_counter[lang] % 2) == 0
            verify_counter[lang] += 1
            if not v_valid:
                mistake_spec = sample_student_mistake(rng, axes["topic"])
        elif task_type == "sympy_prove_identity":
            v_valid = (prove_counter[lang] % 2) == 0
            prove_counter[lang] += 1
        elif task_type == "sympy_verify_step":
            # 30% valid (0), 70% erroneous at step 1/2/3/4
            if step_counter[lang] % 3 == 0:
                bad_step_index = 0
            else:
                bad_step_index = rng.choice([2, 2, 3, 3, 1, 4])
                mistake_spec = sample_student_mistake(rng, axes["topic"])
            step_counter[lang] += 1
        elif task_type == "sympy_fix":
            bug_spec = sample_bug(rng, axes["complexity"])

        slots.append(
            {
                "slot_id": f"{split}_{idx:05d}",
                "problem_group_id": f"grp_{split}_{idx:05d}",
                "task_type": task_type,
                "lang": lang,
                **axes,
                "verify_should_be_valid": v_valid,
                "bad_step_index": bad_step_index,
                "mistake_spec": mistake_spec,
                "bug_spec": bug_spec,
            }
        )
    return slots


def validate_and_build_row(
    slot: dict[str, Any],
    data: dict[str, Any],
    timeout_s: float,
    tokenizer: Any | None = None,
    max_input_len: int = 512,
    max_target_len: int = 256,
) -> tuple[dict[str, Any] | None, str]:
    task_type = slot["task_type"]
    lang = slot["lang"]

    sympy_code = strip_python_comments(strip_markdown_fences(str(data.get("sympy_code", ""))))
    expected_repr = str(data.get("expected_repr", "")).strip()
    eval_mode = str(data.get("eval_mode", "expr_eq")).strip()
    text_solution = str(data.get("text_solution", "")).strip()

    if not sympy_code or not text_solution:
        return None, "missing_required_fields"
    if has_caret_operator(sympy_code):
        return None, "caret_in_valid_code"
    leak = has_meta_leak(text_solution)
    if leak is not None:
        return None, f"meta_leak:{leak}"

    if task_type not in {"sympy_explain", "sympy_to_math_solution"}:
        uses_sp, reason = check_verify_solution_uses_sympy(sympy_code)
        if not uses_sp:
            return None, f"no_real_sympy:{reason}"

    base = _base_metadata(slot)
    row: dict[str, Any] | None = None

    if task_type in {"sympy_verify_solution", "sympy_prove_identity"}:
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
            return None, f"{task_type}_failed:{res['error']}"
        prompt = build_prompt(task_type, lang, {"problem": problem, "text_solution": text_solution})
        row = {
            **base,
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

    elif task_type == "sympy_verify_step":
        problem = str(data.get("problem", "")).strip()
        if not problem:
            return None, "missing_problem"
        exp_step = str(int(slot.get("bad_step_index", 0)))
        res = verify_sympy_code(
            sympy_code,
            expected_repr=exp_step,
            eval_mode="exact",
            timeout_s=timeout_s,
            require_sympy_verify=True,
        )
        if not (res["syntax_ok"] and res["exec_ok"] and res["match"] and res["verify_anti_shortcut_ok"]):
            return None, f"verify_step_failed:{res['error']}"
        prompt = build_prompt(task_type, lang, {"problem": problem, "text_solution": text_solution})
        row = {
            **base,
            "prompt": prompt,
            "problem": problem,
            "text_solution": text_solution,
            "sympy_code": sympy_code,
            "target": sympy_code,
            "expected_repr": exp_step,
            "eval_mode": "exact",
            "eval_method": "mechanical",
            "first_bad_step": int(exp_step),
            "error_type": str(data.get("error_type", "none")),
        }

    elif task_type == "sympy_translate":
        res = verify_sympy_code(sympy_code, expected_repr=expected_repr, eval_mode=eval_mode, timeout_s=timeout_s)
        if not (res["syntax_ok"] and res["exec_ok"] and res["match"]):
            return None, f"translate_failed:{res['error']}"
        prompt = build_prompt(task_type, lang, {"text_solution": text_solution})
        row = {
            **base,
            "prompt": prompt,
            "text_solution": text_solution,
            "sympy_code": sympy_code,
            "target": sympy_code,
            "expected_repr": expected_repr,
            "eval_mode": eval_mode,
            "eval_method": "mechanical",
        }

    elif task_type == "word_to_equations":
        problem = str(data.get("problem", "")).strip()
        if not problem:
            return None, "missing_problem"
        res = verify_sympy_code(sympy_code, expected_repr=expected_repr, eval_mode=eval_mode, timeout_s=timeout_s)
        if not (res["syntax_ok"] and res["exec_ok"] and res["match"]):
            return None, f"word_to_equations_failed:{res['error']}"
        prompt = build_prompt(task_type, lang, {"problem": problem})
        row = {
            **base,
            "prompt": prompt,
            "problem": problem,
            "text_solution": text_solution,
            "sympy_code": sympy_code,
            "target": text_solution,
            "expected_repr": expected_repr,
            "eval_mode": eval_mode,
            "eval_method": "llm_judge",
        }

    elif task_type in {"sympy_solve", "sympy_word_problem", "sympy_latex_to_sympy"}:
        problem = str(data.get("problem", "")).strip()
        if not problem:
            return None, "missing_problem"
        res = verify_sympy_code(sympy_code, expected_repr=expected_repr, eval_mode=eval_mode, timeout_s=timeout_s)
        if not (res["syntax_ok"] and res["exec_ok"] and res["match"]):
            return None, f"{task_type}_failed:{res['error']}"
        prompt = build_prompt(task_type, lang, {"problem": problem})
        row = {
            **base,
            "prompt": prompt,
            "problem": problem,
            "text_solution": text_solution,
            "sympy_code": sympy_code,
            "target": sympy_code,
            "expected_repr": expected_repr,
            "eval_mode": eval_mode,
            "eval_method": "mechanical",
        }

    elif task_type == "sympy_fix":
        problem = str(data.get("problem", "")).strip()
        buggy_code = strip_python_comments(strip_markdown_fences(str(data.get("buggy_code", ""))))
        if not problem or not buggy_code:
            return None, "missing_problem_or_buggy"
        if buggy_code.strip() == sympy_code.strip():
            return None, "buggy_equals_fixed"
        fix_res = verify_sympy_code(sympy_code, expected_repr=expected_repr, eval_mode=eval_mode, timeout_s=timeout_s)
        if not (fix_res["syntax_ok"] and fix_res["exec_ok"] and fix_res["match"]):
            return None, f"fix_target_failed:{fix_res['error']}"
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
        bug_spec = slot.get("bug_spec")
        row = {
            **base,
            "prompt": prompt,
            "problem": problem,
            "buggy_code": buggy_code,
            "bug_type": bug_spec[1] if bug_spec else "unknown",
            "text_solution": text_solution,
            "sympy_code": sympy_code,
            "target": sympy_code,
            "expected_repr": expected_repr,
            "eval_mode": eval_mode,
            "eval_method": "mechanical",
        }

    elif task_type in {"sympy_explain", "sympy_to_math_solution"}:
        res = verify_sympy_code(sympy_code, expected_repr=expected_repr, eval_mode=eval_mode, timeout_s=timeout_s)
        if not (res["syntax_ok"] and res["exec_ok"] and res["match"]):
            return None, f"{task_type}_code_failed:{res['error']}"
        comp_res = str(res.get("result_repr") or expected_repr)
        prompt = build_prompt(task_type, lang, {"sympy_code": sympy_code, "computed_result": comp_res})
        row = {
            **base,
            "prompt": prompt,
            "text_solution": text_solution,
            "sympy_code": sympy_code,
            "computed_result": comp_res,
            "target": text_solution,
            "expected_repr": expected_repr,
            "eval_mode": eval_mode,
            "eval_method": "llm_judge",
        }

    else:
        return None, f"unknown_task:{task_type}"

    if tokenizer is not None and row is not None:
        in_len = len(tokenizer(row["prompt"], add_special_tokens=True)["input_ids"])
        tgt_len = len(tokenizer(row["target"], add_special_tokens=False)["input_ids"]) + 1
        if in_len > max_input_len:
            return None, f"prompt_too_long:{in_len}"
        if tgt_len > max_target_len:
            return None, f"target_too_long:{tgt_len}"

    return row, "ok"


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
    tokenizer: Any | None = None,
    max_input_len: int = 512,
    max_target_len: int = 256,
) -> tuple[dict[str, Any] | None, list[str]]:
    reasons: list[str] = []
    sys_prompt = make_system_prompt()
    use_json_mode = True
    for attempt in range(max_retries):
        seed_hint = f"{slot['slot_id']}-try{attempt}-{rng.randint(1000, 99999)}"
        c1, c2, c3 = rng.randint(2, 13), rng.randint(-11, 11) or 3, rng.randint(1, 19)
        var_name = rng.choice(["x", "x", "t", "u", "n"])
        diversity_hint = f"Use distinct numbers inspired by ({c1}, {c2}, {c3}) and primary variable `{var_name}` where natural."
        user_prompt = build_generation_user_prompt(slot=slot, seed_hint=seed_hint, diversity_hint=diversity_hint)
        req_kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": 1200,
        }
        if use_json_mode:
            req_kwargs["response_format"] = {"type": "json_object"}
        if disable_thinking:
            req_kwargs["extra_body"] = {"enable_thinking": False}
        async with sem:
            try:
                resp = await client.chat.completions.create(**req_kwargs)
                raw = resp.choices[0].message.content or ""
            except Exception as exc:  # noqa: BLE001
                err_str = str(exc)
                if use_json_mode and "response_format" in err_str.lower():
                    use_json_mode = False
                    continue
                reasons.append(f"api_error:{type(exc).__name__}:{exc}")
                await asyncio.sleep(min(2.0 * (attempt + 1), 8.0))
                continue

        try:
            parsed = extract_json_object(raw)
        except Exception as exc:  # noqa: BLE001
            reasons.append(f"json_parse_error:{exc}")
            continue

        row, status = await asyncio.to_thread(
            validate_and_build_row,
            slot,
            parsed,
            timeout_s,
            tokenizer,
            max_input_len,
            max_target_len,
        )
        if row is not None:
            return row, reasons
        reasons.append(status)

    return None, reasons


def load_seen_hashes(paths: list[Path]) -> tuple[set[str], set[str], Counter[tuple[str, str, str]]]:
    dedup_set: set[str] = set()
    prob_set: set[str] = set()
    skel_counter: Counter[tuple[str, str, str]] = Counter()
    for p in paths:
        if p.exists():
            for row in load_jsonl(p):
                dedup_set.add(dedup_hash(row))
                prob_set.add(problem_hash(row))
                code = row.get("sympy_code", "")
                if code:
                    key = (row.get("task_type", ""), row.get("topic") or row.get("category", ""), ast_skeleton_hash(code))
                    skel_counter[key] += 1
    return dedup_set, prob_set, skel_counter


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

    tokenizer = None
    if args.check_token_len:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_model)

    client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=60.0)
    rng = random.Random(args.seed)
    disable_thinking = not args.enable_thinking

    if args.preset == "test":
        chunk_size = args.chunk_size or 18
        target_count = args.target_count or 18
    else:
        chunk_size = args.chunk_size or 100
        target_count = args.target_count or 12000

    out_path: Path = args.out
    existing_rows = load_jsonl(out_path) if out_path.exists() else []
    already_have = len(existing_rows)

    dedup_paths = [out_path] + list(args.dedup_against or [])
    seen_dedup, seen_prob, skel_counter = load_seen_hashes(dedup_paths)

    print(
        f"=== DeepSeek K-12/Uni Data Generation ===\n"
        f"Model:        {model}\n"
        f"Split:        {args.split} | Preset: {args.preset}\n"
        f"Output:       {out_path} (existing={already_have})\n"
        f"Target count: {target_count} | Chunk size: {chunk_size}\n"
        f"Concurrency:  {args.concurrency} | Max retries: {args.max_retries}\n"
        f"Skeleton cap: {args.max_skeleton_repeats} per (task, topic, ast_skeleton)\n"
        f"Token guard:  {args.check_token_len} (in<={args.max_input_len}, tgt<={args.max_target_len})\n"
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
        slots = build_slot_plan(
            this_chunk,
            rng=rng,
            start_index=slot_start,
            split=args.split,
            allowed_tasks=args.tasks,
            allowed_topics=args.topics,
            forced_level=args.level,
            forced_complexity=args.complexity,
        )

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
                tokenizer=tokenizer,
                max_input_len=args.max_input_len,
                max_target_len=args.max_target_len,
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
            if dh in seen_dedup or (args.split in {"benchmark", "val"} and ph in seen_prob):
                chunk_rej += 1
                reject_counter["duplicate"] += 1
                continue
            skel_key = (row["task_type"], row["topic"], ast_skeleton_hash(row["sympy_code"]))
            if args.max_skeleton_repeats > 0 and skel_counter[skel_key] >= args.max_skeleton_repeats:
                chunk_rej += 1
                reject_counter["skeleton_cap"] += 1
                continue
            seen_dedup.add(dh)
            seen_prob.add(ph)
            skel_counter[skel_key] += 1
            accepted.append(row)

        if accepted:
            append_jsonl(out_path, accepted)
        elif chunks_done >= 1 and total_added == 0:
            print("Circuit breaker: 2 consecutive chunks produced 0 accepted samples. Stopping.")
            break

        chunks_done += 1
        total_added += len(accepted)
        total_rejected += chunk_rej
        dt = time.time() - t0
        by_level = Counter(r["level"] for r in accepted)
        by_task = Counter(r["task_type"] for r in accepted)
        print(
            f"[Chunk {chunks_done}] Saved {len(accepted)}/{this_chunk} "
            f"(rejected={chunk_rej}) in {dt:.1f}s | levels={dict(by_level)} | tasks={dict(by_task)}"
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
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--target-count", type=int, default=None)
    parser.add_argument("--max-chunks", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=3.0)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tasks", nargs="*", default=None, help="Optional subset of task types")
    parser.add_argument("--topics", nargs="*", default=None, help="Optional subset of topics (e.g. uni_ode uni_linear_algebra)")
    parser.add_argument("--level", choices=["k12_middle", "k12_high", "university"], default=None)
    parser.add_argument("--complexity", choices=["L1_direct", "L2_multistep", "L3_constrained", "L4_synthesis"], default=None)
    parser.add_argument("--max-skeleton-repeats", type=int, default=15, help="Cap identical AST skeletons per (task, topic); 0 disables")
    parser.add_argument("--check-token-len", action="store_true", help="Drop rows exceeding tokenizer lengths")
    parser.add_argument("--tokenizer-model", type=str, default="google/t5gemma-2-270m-270m")
    parser.add_argument("--max-input-len", type=int, default=768)
    parser.add_argument("--max-target-len", type=int, default=512)
    parser.add_argument(
        "--dedup-against",
        type=Path,
        nargs="*",
        default=[Path("data/sympy_tasks.jsonl")],
    )
    args = parser.parse_args()
    asyncio.run(run_generation(args))


if __name__ == "__main__":
    main()
