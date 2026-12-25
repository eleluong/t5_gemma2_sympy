#!/usr/bin/env python3
"""Single source of truth for bilingual (EN/VI) SymPy prompt templates.

Design principles:
- Concise, unambiguous instructions (no 50-token filler).
- Explicit multi-part rules:
  - `sympy_solve`: use a list `[a, b, ...]` when a prompt asks multiple sub-questions.
  - `sympy_verify_solution`: check ALL parts/claims and set `result = True` only if every part holds.
- Diverse paraphrases + natural headerless variants for ALL 11 tasks so the model
  works cleanly both with structured `[task: ... | lang: ...]` headers and casual user inputs
  (e.g. `Problem:\\n...\\nVerify Proposed Solution:\\n...`).
"""

from __future__ import annotations

import random
from typing import Any

# Canonical (index 0) + natural paraphrases (index 1..k) for every task & language.
TEMPLATES: dict[str, dict[str, list[str]]] = {
    "sympy_solve": {
        "en": [
            "Write SymPy code to solve the problem and assign the answer to `result` (use a list `[a, b, ...]` if there are multiple parts).\n\nProblem:\n{problem}",
            "Solve with SymPy (`result = ...`; use a list for multiple sub-questions):\n{problem}",
            "Problem:\n{problem}\n\nWrite SymPy Python code assigning the final answer to `result`.",
            "Turn this math question into SymPy code (`result = ...`):\n{problem}",
        ],
        "vi": [
            "Viết mã SymPy giải bài toán sau và gán đáp án vào `result` (dùng list `[a, b, ...]` nếu có nhiều ý).\n\nBài toán:\n{problem}",
            "Giải bằng SymPy (`result = ...`; dùng list nếu có nhiều câu hỏi nhỏ):\n{problem}",
            "Bài toán:\n{problem}\n\nViết code Python SymPy gán kết quả vào biến `result`.",
            "Chuyển yêu cầu toán sau sang mã SymPy (`result = ...`):\n{problem}",
        ],
    },
    "sympy_translate": {
        "en": [
            "Translate the math solution into SymPy code assigning the final answer to `result`.\n\nSolution:\n{text_solution}",
            "Convert these solution steps into executable SymPy code (`result = ...`):\n{text_solution}",
            "Solution:\n{text_solution}\n\nWrite SymPy code matching this derivation (`result = ...`).",
            "Encode this step-by-step math solution in SymPy (`result = ...`):\n{text_solution}",
        ],
        "vi": [
            "Chuyển lời giải toán sau thành mã SymPy và gán đáp án cuối vào `result`.\n\nLời giải:\n{text_solution}",
            "Đổi các bước giải sau sang code SymPy chạy được (`result = ...`):\n{text_solution}",
            "Lời giải:\n{text_solution}\n\nViết mã SymPy tương ứng và gán đáp án cho `result`.",
            "Viết mã SymPy mô phỏng lời giải toán sau (`result = ...`):\n{text_solution}",
        ],
    },
    "sympy_verify_solution": {
        "en": [
            "Write SymPy code to verify every claim in the proposed solution. Set `result = True` only if all parts are correct, else `False`.\n\nProblem:\n{problem}\n\nProposed Solution:\n{text_solution}",
            "Verify the proposed solution with SymPy (`result = True` if all parts hold, else `False`).\n\nProblem:\n{problem}\n\nProposed Solution:\n{text_solution}",
            "Check all parts of this solution in SymPy (`result = bool(...)`):\n\nProblem:\n{problem}\n\nProposed Solution:\n{text_solution}",
            "Problem:\n{problem}\n\nProposed Solution:\n{text_solution}\n\nWrite SymPy code checking all claims (`result = True/False`).",
        ],
        "vi": [
            "Viết mã SymPy kiểm tra tất cả các ý trong lời giải đề xuất. Gán `result = True` chỉ khi mọi ý đều đúng, ngược lại `False`.\n\nBài toán:\n{problem}\n\nLời giải đề xuất:\n{text_solution}",
            "Kiểm tra lời giải đề xuất bằng SymPy (`result = True` nếu mọi ý đều đúng, ngược lại `False`).\n\nBài toán:\n{problem}\n\nLời giải đề xuất:\n{text_solution}",
            "Dùng SymPy kiểm tra toàn bộ lời giải sau (`result = bool(...)`):\n\nBài toán:\n{problem}\n\nLời giải:\n{text_solution}",
            "Bài toán:\n{problem}\n\nLời giải cần kiểm tra:\n{text_solution}\n\nViết mã SymPy kiểm tra tất cả các ý (`result = True/False`).",
        ],
    },
    "sympy_verify_step": {
        "en": [
            "Write SymPy code to check each numbered step. Assign the 1-indexed first wrong step to `result`, or `0` if all steps are valid.\n\nProblem:\n{problem}\n\nSteps:\n{text_solution}",
            "Find the first wrong step using SymPy (`result = 0` if all steps are valid, else 1-indexed step number):\n\nProblem:\n{problem}\n\nSteps:\n{text_solution}",
            "Problem:\n{problem}\n\nVerify Steps (SymPy, `result` = first bad step or 0):\n{text_solution}",
        ],
        "vi": [
            "Viết mã SymPy kiểm tra từng bước giải. Gán số thứ tự (từ 1) của bước sai đầu tiên cho `result`, hoặc `0` nếu tất cả đều đúng.\n\nBài toán:\n{problem}\n\nCác bước giải:\n{text_solution}",
            "Dùng SymPy tìm bước sai đầu tiên (`result = 0` nếu đúng hết, ngược lại số bước từ 1):\n\nBài toán:\n{problem}\n\nCác bước:\n{text_solution}",
            "Bài toán:\n{problem}\n\nKiểm tra từng bước bằng SymPy (`result` = bước sai đầu tiên hoặc 0):\n{text_solution}",
        ],
    },
    "sympy_word_problem": {
        "en": [
            "Model the word problem as equations/constraints and solve it in SymPy (`result = ...`).\n\nProblem:\n{problem}",
            "Solve this applied word problem with SymPy (`result = ...`):\n{problem}",
            "Word Problem:\n{problem}\n\nWrite SymPy code assigning the answer to `result`.",
        ],
        "vi": [
            "Lập phương trình/ràng buộc từ bài toán thực tế sau và giải bằng SymPy (`result = ...`).\n\nBài toán:\n{problem}",
            "Giải bài toán có lời văn sau bằng SymPy (`result = ...`):\n{problem}",
            "Bài toán:\n{problem}\n\nMô hình hóa và viết mã SymPy gán đáp án cho `result`.",
        ],
    },
    "word_to_equations": {
        "en": [
            "Extract the variables, domain constraints, and mathematical equations from this word problem (plain math text, no Python).\n\nProblem:\n{problem}",
            "Formulate the equations and constraints for this word problem:\n{problem}",
            "Word Problem:\n{problem}\n\nList the variables, constraints, and equations to solve.",
        ],
        "vi": [
            "Trích xuất các biến, điều kiện và hệ phương trình/biểu thức từ bài toán sau (văn bản toán học, không viết Python).\n\nBài toán:\n{problem}",
            "Lập biến, điều kiện và phương trình cho bài toán thực tế sau:\n{problem}",
            "Bài toán:\n{problem}\n\nNêu rõ ẩn số, điều kiện xác định và phương trình cần giải.",
        ],
    },
    "sympy_prove_identity": {
        "en": [
            "Write SymPy code to symbolically test whether the claim holds (`result = True` or `False`).\n\nClaim:\n{problem}",
            "Verify this mathematical identity/claim using SymPy (`result = bool(...)`):\n{problem}",
            "Claim:\n{problem}\n\nCheck with SymPy and assign True/False to `result`.",
        ],
        "vi": [
            "Viết mã SymPy kiểm chứng khẳng định/đẳng thức sau đúng hay sai (`result = True` hoặc `False`).\n\nKhẳng định:\n{problem}",
            "Dùng SymPy kiểm tra đẳng thức/khẳng định sau (`result = bool(...)`):\n{problem}",
            "Khẳng định:\n{problem}\n\nKiểm chứng bằng SymPy và gán True/False vào `result`.",
        ],
    },
    "sympy_latex_to_sympy": {
        "en": [
            "Convert the LaTeX math into SymPy code assigning the result to `result`.\n\nLaTeX:\n{problem}",
            "Translate this LaTeX expression/request to SymPy (`result = ...`):\n{problem}",
            "LaTeX:\n{problem}\n\nSymPy code (`result = ...`):",
        ],
        "vi": [
            "Chuyển biểu thức/yêu cầu LaTeX sau sang mã SymPy và gán kết quả vào `result`.\n\nLaTeX:\n{problem}",
            "Đổi công thức LaTeX sau thành code SymPy (`result = ...`):\n{problem}",
            "LaTeX:\n{problem}\n\nMã SymPy (`result = ...`):",
        ],
    },
    "sympy_fix": {
        "en": [
            "Fix the buggy SymPy code so it correctly solves the problem (`result = ...`).\n\nProblem:\n{problem}\n\nBuggy Code:\n{buggy_code}",
            "Debug this SymPy snippet for the problem below and assign the answer to `result`:\n\nProblem:\n{problem}\n\nBuggy Code:\n{buggy_code}",
            "Problem:\n{problem}\n\nFix SymPy Code:\n{buggy_code}",
        ],
        "vi": [
            "Sửa đoạn mã SymPy bị lỗi bên dưới để giải đúng bài toán (`result = ...`).\n\nBài toán:\n{problem}\n\nMã lỗi:\n{buggy_code}",
            "Tìm và sửa lỗi trong đoạn code SymPy sau cho bài toán:\n\nBài toán:\n{problem}\n\nMã lỗi:\n{buggy_code}",
            "Bài toán:\n{problem}\n\nSửa mã SymPy:\n{buggy_code}",
        ],
    },
    "sympy_to_math_solution": {
        "en": [
            "Write a clear, natural step-by-step math solution from the SymPy code and its computed result below.\n\nSymPy Code:\n{sympy_code}\n\nComputed Result:\n{computed_result}",
            "Back-translate this SymPy code and verified result into a textbook-style math solution:\n\nSymPy Code:\n{sympy_code}\n\nComputed Result:\n{computed_result}",
            "SymPy Code:\n{sympy_code}\n\nComputed Result:\n{computed_result}\n\nWrite the corresponding step-by-step math solution.",
        ],
        "vi": [
            "Viết lời giải toán tự nhiên từng bước từ mã SymPy và kết quả đã tính bên dưới.\n\nMã SymPy:\n{sympy_code}\n\nKết quả tính được:\n{computed_result}",
            "Dịch ngược mã SymPy và kết quả sau thành bài giải toán dễ hiểu:\n\nMã SymPy:\n{sympy_code}\n\nKết quả tính được:\n{computed_result}",
            "Mã SymPy:\n{sympy_code}\n\nKết quả tính được:\n{computed_result}\n\nTrình bày lời giải toán học từng bước.",
        ],
    },
    "sympy_explain": {
        "en": [
            "Briefly explain what the SymPy code computes, the key math steps, and the final result.\n\nSymPy Code:\n{sympy_code}\n\nComputed Result:\n{computed_result}",
            "Explain this SymPy snippet and its computed result concisely:\n\nSymPy Code:\n{sympy_code}\n\nComputed Result:\n{computed_result}",
            "SymPy Code:\n{sympy_code}\n\nComputed Result:\n{computed_result}\n\nShort explanation:",
        ],
        "vi": [
            "Giải thích ngắn gọn đoạn mã SymPy sau tính gì, các bước toán học chính và kết quả cuối cùng.\n\nMã SymPy:\n{sympy_code}\n\nKết quả tính được:\n{computed_result}",
            "Giải thích ngắn gọn code SymPy và kết quả tính được sau:\n\nMã SymPy:\n{sympy_code}\n\nKết quả tính được:\n{computed_result}",
            "Mã SymPy:\n{sympy_code}\n\nKết quả tính được:\n{computed_result}\n\nGiải thích ngắn gọn:",
        ],
    },
}


def build_prompt(
    task_type: str,
    lang: str,
    payload: dict[str, Any],
    rng: random.Random | None = None,
    use_header: bool = True,
) -> str:
    """Render a clean canonical or paraphrased prompt for any of the 11 tasks."""
    if task_type not in TEMPLATES:
        raise ValueError(f"Unknown task_type: {task_type}")
    lang_key = lang if lang in TEMPLATES[task_type] else "en"
    tpls = TEMPLATES[task_type][lang_key]
    tpl = rng.choice(tpls) if rng is not None else tpls[0]
    safe_payload = {
        "problem": str(payload.get("problem", "")),
        "text_solution": str(payload.get("text_solution", "")),
        "buggy_code": str(payload.get("buggy_code", "")),
        "sympy_code": str(payload.get("sympy_code", "")),
        "computed_result": str(payload.get("computed_result") or payload.get("expected_repr", "")),
    }
    header = f"[task: {task_type} | lang: {lang_key}]\n" if use_header else ""
    return header + tpl.format(**safe_payload)
