#!/usr/bin/env python3
"""Single source of truth for bilingual (EN/VI) SymPy prompt templates (v4).

Design principles:
- 100% SymPy-only serving focus across the 8 mechanically verifiable tasks
  (`SYMPY_ONLY_TASKS`), with legacy prose templates retained for backward compatibility.
- 12 EN + 12 VI diverse templates per SymPy task, organized into 3 tiers:
  - `structured` (idx 0..3): explicit SymPy + `result` phrasing (idx 0 is canonical).
  - `headerless` (idx 4..7): natural explicit SymPy phrasing, varied ordering.
  - `open_ended` (idx 8..11): natural/casual/implicit math & debugging requests
    with NO mention of `SymPy` or `result`, so the model compiles ANY math input
    directly into executable SymPy code.
"""

from __future__ import annotations

import random
from typing import Any

SYMPY_ONLY_TASKS: tuple[str, ...] = (
    "sympy_solve",
    "sympy_translate",
    "sympy_verify_solution",
    "sympy_verify_step",
    "sympy_word_problem",
    "sympy_prove_identity",
    "sympy_latex_to_sympy",
    "sympy_fix",
)

# Per-task, per-language templates.
# For each of the 8 SYMPY_ONLY_TASKS:
#   indices 0..3  -> structured / explicit
#   indices 4..7  -> headerless / varied ordering
#   indices 8..11 -> open-ended / implicit / casual (no mention of SymPy or `result`)
TEMPLATES: dict[str, dict[str, list[str]]] = {
    "sympy_solve": {
        "en": [
            # structured (0..3)
            "Write SymPy code to solve the problem and assign the answer to `result` (use a list `[a, b, ...]` if there are multiple parts).\n\nProblem:\n{problem}",
            "Solve with SymPy (`result = ...`; use a list for multiple sub-questions):\n{problem}",
            "Problem:\n{problem}\n\nWrite SymPy Python code assigning the final answer to `result`.",
            "Turn this math question into SymPy code (`result = ...`):\n{problem}",
            # headerless (4..7)
            "Compute the exact symbolic answer in SymPy and store it in `result`.\n{problem}",
            "{problem}\n\nRespond with executable SymPy code (`result = ...`).",
            "Use Python SymPy to find the exact answer (assign to `result`, list if multi-part):\n\n{problem}",
            "Math task:\n{problem}\n\nSymPy solution (`result = ...`):",
            # open_ended (8..11)
            "Solve the following math problem:\n{problem}",
            "Find the exact answer:\n{problem}",
            "{problem}",
            "Can you solve this for me?\n{problem}",
        ],
        "vi": [
            # structured (0..3)
            "Viết mã SymPy giải bài toán sau và gán đáp án vào `result` (dùng list `[a, b, ...]` nếu có nhiều ý).\n\nBài toán:\n{problem}",
            "Giải bằng SymPy (`result = ...`; dùng list nếu có nhiều câu hỏi nhỏ):\n{problem}",
            "Bài toán:\n{problem}\n\nViết code Python SymPy gán kết quả vào biến `result`.",
            "Chuyển yêu cầu toán sau sang mã SymPy (`result = ...`):\n{problem}",
            # headerless (4..7)
            "Tính kết quả chính xác bằng SymPy và lưu vào `result`.\n{problem}",
            "{problem}\n\nViết mã SymPy chạy được (`result = ...`).",
            "Dùng Python SymPy để giải chính xác bài toán sau (gán `result`, dùng list nếu nhiều ý):\n\n{problem}",
            "Đề bài:\n{problem}\n\nCode SymPy (`result = ...`):",
            # open_ended (8..11)
            "Giải bài toán sau:\n{problem}",
            "Tìm đáp án chính xác:\n{problem}",
            "{problem}",
            "Giúp mình giải bài này với:\n{problem}",
        ],
    },
    "sympy_translate": {
        "en": [
            # structured (0..3)
            "Translate the math solution into SymPy code assigning the final answer to `result`.\n\nSolution:\n{text_solution}",
            "Convert these solution steps into executable SymPy code (`result = ...`):\n{text_solution}",
            "Solution:\n{text_solution}\n\nWrite SymPy code matching this derivation (`result = ...`).",
            "Encode this step-by-step math solution in SymPy (`result = ...`):\n{text_solution}",
            # headerless (4..7)
            "Reproduce the following derivation in Python SymPy and assign the final value to `result`:\n\n{text_solution}",
            "{text_solution}\n\nConvert the derivation above into SymPy code (`result = ...`).",
            "Implement these mathematical steps symbolically in SymPy (`result = ...`):\n{text_solution}",
            "Derivation:\n{text_solution}\n\nExecutable SymPy (`result = ...`):",
            # open_ended (8..11)
            "Turn this worked solution into code:\n{text_solution}",
            "Code up this math derivation:\n{text_solution}",
            "Here is a step-by-step solution. Reproduce the computation:\n{text_solution}",
            "Translate the steps below into executable math code:\n{text_solution}",
        ],
        "vi": [
            # structured (0..3)
            "Chuyển lời giải toán sau thành mã SymPy và gán đáp án cuối vào `result`.\n\nLời giải:\n{text_solution}",
            "Đổi các bước giải sau sang code SymPy chạy được (`result = ...`):\n{text_solution}",
            "Lời giải:\n{text_solution}\n\nViết mã SymPy tương ứng và gán đáp án cho `result`.",
            "Viết mã SymPy mô phỏng lời giải toán sau (`result = ...`):\n{text_solution}",
            # headerless (4..7)
            "Biểu diễn lại các bước giải toán dưới đây bằng Python SymPy và gán đáp số vào `result`:\n\n{text_solution}",
            "{text_solution}\n\nChuyển lời giải trên sang code SymPy (`result = ...`).",
            "Cài đặt các bước tính toán sau bằng SymPy (`result = ...`):\n{text_solution}",
            "Các bước giải:\n{text_solution}\n\nMã SymPy tương ứng (`result = ...`):",
            # open_ended (8..11)
            "Chuyển lời giải chi tiết này sang code:\n{text_solution}",
            "Viết code mô phỏng lại cách giải sau:\n{text_solution}",
            "Đây là lời giải từng bước, hãy lập trình lại phép tính:\n{text_solution}",
            "Đổi bài giải sau thành đoạn mã tính toán:\n{text_solution}",
        ],
    },
    "sympy_verify_solution": {
        "en": [
            # structured (0..3)
            "Write SymPy code to verify every claim in the proposed solution. Set `result = True` only if all parts are correct, else `False`.\n\nProblem:\n{problem}\n\nProposed Solution:\n{text_solution}",
            "Verify the proposed solution with SymPy (`result = True` if all parts hold, else `False`).\n\nProblem:\n{problem}\n\nProposed Solution:\n{text_solution}",
            "Check all parts of this solution in SymPy (`result = bool(...)`):\n\nProblem:\n{problem}\n\nProposed Solution:\n{text_solution}",
            "Problem:\n{problem}\n\nProposed Solution:\n{text_solution}\n\nWrite SymPy code checking all claims (`result = True/False`).",
            # headerless (4..7)
            "Use SymPy to audit whether the student's answer below is completely correct (`result = True/False`).\n\nQuestion:\n{problem}\n\nStudent Solution:\n{text_solution}",
            "Question:\n{problem}\n\nAnswer to check:\n{text_solution}\n\nVerify symbolically with SymPy (`result = True` or `False`).",
            "Write a SymPy verification script returning `result = True` iff the proposed solution is valid for all parts:\n\nProblem:\n{problem}\nSolution:\n{text_solution}",
            "Determine via SymPy (`result = bool(...)`) if this solution is right:\n\n{problem}\n\nProposed:\n{text_solution}",
            # open_ended (8..11)
            "Is this solution correct?\n\nProblem:\n{problem}\n\nSolution:\n{text_solution}",
            "Check my answer for this problem:\n{problem}\n\nMy solution:\n{text_solution}",
            "Verify whether the following solution is right or wrong:\n\n{problem}\n\nProposed answer:\n{text_solution}",
            "Can you double-check if this worked answer is valid?\nProblem: {problem}\nAnswer: {text_solution}",
        ],
        "vi": [
            # structured (0..3)
            "Viết mã SymPy kiểm tra tất cả các ý trong lời giải đề xuất. Gán `result = True` chỉ khi mọi ý đều đúng, ngược lại `False`.\n\nBài toán:\n{problem}\n\nLời giải đề xuất:\n{text_solution}",
            "Kiểm tra lời giải đề xuất bằng SymPy (`result = True` nếu mọi ý đều đúng, ngược lại `False`).\n\nBài toán:\n{problem}\n\nLời giải đề xuất:\n{text_solution}",
            "Dùng SymPy kiểm tra toàn bộ lời giải sau (`result = bool(...)`):\n\nBài toán:\n{problem}\n\nLời giải:\n{text_solution}",
            "Bài toán:\n{problem}\n\nLời giải cần kiểm tra:\n{text_solution}\n\nViết mã SymPy kiểm tra tất cả các ý (`result = True/False`).",
            # headerless (4..7)
            "Dùng Python SymPy thẩm định xem bài làm sau có đúng hoàn toàn không (`result = True/False`).\n\nĐề bài:\n{problem}\n\nBài làm:\n{text_solution}",
            "Đề bài:\n{problem}\n\nĐáp án đề xuất:\n{text_solution}\n\nKiểm chứng bằng SymPy (`result = True` hoặc `False`).",
            "Viết script SymPy gán `result = True` nếu mọi phần trong lời giải đều chính xác, ngược lại `False`:\n\nBài toán:\n{problem}\nLời giải:\n{text_solution}",
            "Kiểm tra tính đúng đắn bằng SymPy (`result = bool(...)`):\n\n{problem}\n\nLời giải:\n{text_solution}",
            # open_ended (8..11)
            "Lời giải này có đúng không?\n\nBài toán:\n{problem}\n\nLời giải:\n{text_solution}",
            "Kiểm tra giúp mình bài làm này nhé:\n{problem}\n\nBài làm của mình:\n{text_solution}",
            "Xem thử đáp án dưới đây đúng hay sai:\n\n{problem}\n\nĐáp án:\n{text_solution}",
            "Check hộ mình xem cách giải này có chuẩn không:\nĐề: {problem}\nGiải: {text_solution}",
        ],
    },
    "sympy_verify_step": {
        "en": [
            # structured (0..3)
            "Write SymPy code to check each numbered step. Assign the 1-indexed first wrong step to `result`, or `0` if all steps are valid.\n\nProblem:\n{problem}\n\nSteps:\n{text_solution}",
            "Find the first wrong step using SymPy (`result = 0` if all steps are valid, else 1-indexed step number):\n\nProblem:\n{problem}\n\nSteps:\n{text_solution}",
            "Problem:\n{problem}\n\nVerify Steps (SymPy, `result` = first bad step or 0):\n{text_solution}",
            "Audit each step below in SymPy and set `result` to the first incorrect step number (1-based), or `0` if every step holds.\n\nProblem:\n{problem}\n\nSteps:\n{text_solution}",
            # headerless (4..7)
            "Check the numbered derivation step-by-step in Python SymPy (`result = 0` if valid, else index of first mistake).\n\nQuestion:\n{problem}\n\nDerivation:\n{text_solution}",
            "Question:\n{problem}\n\nStudent steps:\n{text_solution}\n\nWrite SymPy code to localize the first wrong step (`result = 0` if none).",
            "Use SymPy to test each step sequentially and assign `result` to the first failing step index (or `0`):\n\n{problem}\n\n{text_solution}",
            "Problem:\n{problem}\n\nSteps:\n{text_solution}\n\nSymPy step checker (`result` = first error step or `0`):",
            # open_ended (8..11)
            "Which step is the first mistake (or 0 if all steps are right)?\n\nProblem:\n{problem}\n\nSteps:\n{text_solution}",
            "Find the first wrong step in this solution:\n\n{problem}\n\n{text_solution}",
            "Spot the first error in these steps (return 0 if everything is valid):\nProblem:\n{problem}\nSteps:\n{text_solution}",
            "Where did the student first go wrong?\n\n{problem}\n\nSteps:\n{text_solution}",
        ],
        "vi": [
            # structured (0..3)
            "Viết mã SymPy kiểm tra từng bước giải. Gán số thứ tự (từ 1) của bước sai đầu tiên cho `result`, hoặc `0` nếu tất cả đều đúng.\n\nBài toán:\n{problem}\n\nCác bước giải:\n{text_solution}",
            "Dùng SymPy tìm bước sai đầu tiên (`result = 0` nếu đúng hết, ngược lại số bước từ 1):\n\nBài toán:\n{problem}\n\nCác bước:\n{text_solution}",
            "Bài toán:\n{problem}\n\nKiểm tra từng bước bằng SymPy (`result` = bước sai đầu tiên hoặc 0):\n{text_solution}",
            "Kiểm chứng tuần tự từng bước dưới đây bằng SymPy; gán `result` bằng chỉ số bước sai đầu tiên (từ 1), hoặc `0` nếu mọi bước đều đúng.\n\nBài toán:\n{problem}\n\nCác bước:\n{text_solution}",
            # headerless (4..7)
            "Kiểm tra từng bước biến đổi bằng Python SymPy (`result = 0` nếu đúng hết, ngược lại là số thứ tự bước sai đầu tiên).\n\nĐề bài:\n{problem}\n\nBài làm:\n{text_solution}",
            "Đề bài:\n{problem}\n\nCác bước của học sinh:\n{text_solution}\n\nViết code SymPy xác định bước sai đầu tiên (`result = 0` nếu không có lỗi).",
            "Dùng SymPy kiểm tra lần lượt từng bước và gán `result` là bước lỗi đầu tiên (hoặc `0`):\n\n{problem}\n\n{text_solution}",
            "Bài toán:\n{problem}\n\nCác bước:\n{text_solution}\n\nCode SymPy tìm bước sai đầu tiên (`result` = số bước hoặc `0`):",
            # open_ended (8..11)
            "Bước nào bị sai đầu tiên (trả về 0 nếu tất cả đều đúng)?\n\nBài toán:\n{problem}\n\nCác bước:\n{text_solution}",
            "Tìm chỗ sai đầu tiên trong bài giải sau:\n\n{problem}\n\n{text_solution}",
            "Kiểm tra các bước giải sau xem sai từ bước nào (0 nếu đúng hết):\nBài toán:\n{problem}\nCác bước:\n{text_solution}",
            "Học sinh bắt đầu làm sai ở bước mấy?\n\n{problem}\n\nCác bước:\n{text_solution}",
        ],
    },
    "sympy_word_problem": {
        "en": [
            # structured (0..3)
            "Model the word problem as equations/constraints and solve it in SymPy (`result = ...`).\n\nProblem:\n{problem}",
            "Solve this applied word problem with SymPy (`result = ...`):\n{problem}",
            "Word Problem:\n{problem}\n\nWrite SymPy code assigning the answer to `result`.",
            "Set up variables, constraints, and equations in SymPy to solve the problem (`result = ...`):\n\n{problem}",
            # headerless (4..7)
            "Formulate and solve this word problem in Python SymPy (store final value in `result`):\n{problem}",
            "{problem}\n\nModel with equations in SymPy and assign the answer to `result`.",
            "Translate this scenario into SymPy equations/inequalities and compute `result`:\n\n{problem}",
            "Applied problem:\n{problem}\n\nSymPy model & solution (`result = ...`):",
            # open_ended (8..11)
            "Solve this word problem:\n{problem}",
            "Work out the answer to this problem:\n{problem}",
            "{problem}",
            "Help me set up and solve this problem:\n{problem}",
        ],
        "vi": [
            # structured (0..3)
            "Lập phương trình/ràng buộc từ bài toán thực tế sau và giải bằng SymPy (`result = ...`).\n\nBài toán:\n{problem}",
            "Giải bài toán có lời văn sau bằng SymPy (`result = ...`):\n{problem}",
            "Bài toán:\n{problem}\n\nMô hình hóa và viết mã SymPy gán đáp án cho `result`.",
            "Đặt ẩn, lập điều kiện và phương trình trong SymPy để giải bài toán sau (`result = ...`):\n\n{problem}",
            # headerless (4..7)
            "Mô hình hóa và giải bài toán thực tế sau bằng Python SymPy (gán kết quả cuối vào `result`):\n{problem}",
            "{problem}\n\nLập phương trình bằng SymPy và gán đáp số cho `result`.",
            "Chuyển đề bài lời văn sau thành hệ phương trình/điều kiện SymPy và tính `result`:\n\n{problem}",
            "Bài toán thực tế:\n{problem}\n\nLời giải SymPy (`result = ...`):",
            # open_ended (8..11)
            "Giải bài toán có lời văn sau:\n{problem}",
            "Tính đáp số cho bài toán sau:\n{problem}",
            "{problem}",
            "Giúp mình lập phương trình và giải bài này:\n{problem}",
        ],
    },
    "sympy_prove_identity": {
        "en": [
            # structured (0..3)
            "Write SymPy code to symbolically test whether the claim holds (`result = True` or `False`).\n\nClaim:\n{problem}",
            "Verify this mathematical identity/claim using SymPy (`result = bool(...)`):\n{problem}",
            "Claim:\n{problem}\n\nCheck with SymPy and assign True/False to `result`.",
            "Test whether the mathematical statement below is true or false in SymPy (`result = True/False`):\n\n{problem}",
            # headerless (4..7)
            "Use Python SymPy to prove or refute this identity/statement (`result = True` or `False`):\n{problem}",
            "{problem}\n\nWrite SymPy code checking if this claim holds (`result = bool(...)`).",
            "Symbolically check the validity of the following claim in SymPy (`result = True/False`):\n\n{problem}",
            "Statement:\n{problem}\n\nSymPy proof/check (`result = True/False`):",
            # open_ended (8..11)
            "Is this mathematical claim true or false?\n{problem}",
            "Prove or disprove the following statement:\n{problem}",
            "Does this identity always hold?\n{problem}",
            "Check whether this statement is valid:\n{problem}",
        ],
        "vi": [
            # structured (0..3)
            "Viết mã SymPy kiểm chứng khẳng định/đẳng thức sau đúng hay sai (`result = True` hoặc `False`).\n\nKhẳng định:\n{problem}",
            "Dùng SymPy kiểm tra đẳng thức/khẳng định sau (`result = bool(...)`):\n{problem}",
            "Khẳng định:\n{problem}\n\nKiểm chứng bằng SymPy và gán True/False vào `result`.",
            "Kiểm tra mệnh đề toán học sau đúng hay sai bằng SymPy (`result = True/False`):\n\n{problem}",
            # headerless (4..7)
            "Dùng Python SymPy chứng minh hoặc bác bỏ đẳng thức/mệnh đề sau (`result = True` hoặc `False`):\n{problem}",
            "{problem}\n\nViết mã SymPy kiểm tra khẳng định này có đúng không (`result = bool(...)`).",
            "Kiểm chứng hình thức tính đúng sai của phát biểu sau bằng SymPy (`result = True/False`):\n\n{problem}",
            "Mệnh đề:\n{problem}\n\nKiểm tra bằng SymPy (`result = True/False`):",
            # open_ended (8..11)
            "Khẳng định toán học này đúng hay sai?\n{problem}",
            "Chứng minh hoặc tìm phản ví dụ cho phát biểu sau:\n{problem}",
            "Đẳng thức sau có luôn đúng không?\n{problem}",
            "Kiểm tra xem mệnh đề sau có đúng không:\n{problem}",
        ],
    },
    "sympy_latex_to_sympy": {
        "en": [
            # structured (0..3)
            "Convert the LaTeX math into SymPy code assigning the result to `result`.\n\nLaTeX:\n{problem}",
            "Translate this LaTeX expression/request to SymPy (`result = ...`):\n{problem}",
            "LaTeX:\n{problem}\n\nSymPy code (`result = ...`):",
            "Parse and evaluate this LaTeX math in SymPy (`result = ...`):\n\n{problem}",
            # headerless (4..7)
            "Rewrite the following LaTeX formula/problem in Python SymPy (`result = ...`):\n{problem}",
            "{problem}\n\nConvert the LaTeX above to executable SymPy code (`result = ...`).",
            "Turn this LaTeX math snippet into SymPy (`result = ...`):\n\n{problem}",
            "Input LaTeX:\n{problem}\n\nPython SymPy (`result = ...`):",
            # open_ended (8..11)
            "Convert this LaTeX to code and compute it:\n{problem}",
            "Evaluate this LaTeX math:\n{problem}",
            "{problem}",
            "Compute the following LaTeX expression:\n{problem}",
        ],
        "vi": [
            # structured (0..3)
            "Chuyển biểu thức/yêu cầu LaTeX sau sang mã SymPy và gán kết quả vào `result`.\n\nLaTeX:\n{problem}",
            "Đổi công thức LaTeX sau thành code SymPy (`result = ...`):\n{problem}",
            "LaTeX:\n{problem}\n\nMã SymPy (`result = ...`):",
            "Phân tích và tính biểu thức LaTeX sau bằng SymPy (`result = ...`):\n\n{problem}",
            # headerless (4..7)
            "Viết lại công thức/bài toán LaTeX dưới đây bằng Python SymPy (`result = ...`):\n{problem}",
            "{problem}\n\nChuyển đoạn LaTeX trên sang mã SymPy chạy được (`result = ...`).",
            "Đổi đoạn toán LaTeX sau sang SymPy (`result = ...`):\n\n{problem}",
            "Công thức LaTeX:\n{problem}\n\nCode SymPy (`result = ...`):",
            # open_ended (8..11)
            "Chuyển công thức LaTeX này sang code và tính kết quả:\n{problem}",
            "Tính giá trị biểu thức LaTeX sau:\n{problem}",
            "{problem}",
            "Giải/tính công thức LaTeX dưới đây:\n{problem}",
        ],
    },
    "sympy_fix": {
        "en": [
            # structured (0..3)
            "Fix the buggy SymPy code so it correctly solves the problem (`result = ...`).\n\nProblem:\n{problem}\n\nBuggy Code:\n{buggy_code}",
            "Debug this SymPy snippet for the problem below and assign the answer to `result`:\n\nProblem:\n{problem}\n\nBuggy Code:\n{buggy_code}",
            "Problem:\n{problem}\n\nFix SymPy Code:\n{buggy_code}",
            "Correct all syntax, runtime, and math bugs in the SymPy code below (`result = ...`).\n\nProblem:\n{problem}\n\nBuggy Code:\n{buggy_code}",
            # headerless (4..7)
            "The SymPy code below fails or computes the wrong answer. Return the corrected code (`result = ...`).\n\nTask:\n{problem}\n\nCode:\n{buggy_code}",
            "Task:\n{problem}\n\nBroken code:\n{buggy_code}\n\nFixed SymPy code (`result = ...`):",
            "Repair this Python SymPy script so it produces the exact answer in `result`:\n\nProblem:\n{problem}\n\nCode:\n{buggy_code}",
            "Fix the error in this SymPy solution (`result = ...`):\n\n{problem}\n\n```python\n{buggy_code}\n```",
            # open_ended (8..11)
            "This code has a bug—please fix it for the problem below:\n\nProblem:\n{problem}\n\nCode:\n{buggy_code}",
            "Fix this broken math script:\n{problem}\n\n{buggy_code}",
            "Debug and return the corrected code:\nProblem: {problem}\n\n{buggy_code}",
            "My code isn't giving the right answer for this problem. Can you fix it?\n\n{problem}\n\n{buggy_code}",
        ],
        "vi": [
            # structured (0..3)
            "Sửa đoạn mã SymPy bị lỗi bên dưới để giải đúng bài toán (`result = ...`).\n\nBài toán:\n{problem}\n\nMã lỗi:\n{buggy_code}",
            "Tìm và sửa lỗi trong đoạn code SymPy sau cho bài toán:\n\nBài toán:\n{problem}\n\nMã lỗi:\n{buggy_code}",
            "Bài toán:\n{problem}\n\nSửa mã SymPy:\n{buggy_code}",
            "Khắc phục mọi lỗi cú pháp, lỗi chạy hoặc sai toán học trong đoạn code SymPy sau (`result = ...`).\n\nBài toán:\n{problem}\n\nMã lỗi:\n{buggy_code}",
            # headerless (4..7)
            "Đoạn code SymPy dưới đây bị lỗi hoặc tính sai. Hãy viết lại bản đúng (`result = ...`).\n\nĐề bài:\n{problem}\n\nCode:\n{buggy_code}",
            "Đề bài:\n{problem}\n\nCode sai:\n{buggy_code}\n\nCode SymPy đã sửa (`result = ...`):",
            "Sửa script Python SymPy này để ra đúng đáp án trong `result`:\n\nBài toán:\n{problem}\n\nCode:\n{buggy_code}",
            "Sửa lỗi đoạn giải SymPy sau (`result = ...`):\n\n{problem}\n\n```python\n{buggy_code}\n```",
            # open_ended (8..11)
            "Đoạn code này bị lỗi, sửa giúp mình cho bài toán sau:\n\nBài toán:\n{problem}\n\nCode:\n{buggy_code}",
            "Sửa đoạn code tính toán bị sai này:\n{problem}\n\n{buggy_code}",
            "Debug và trả về đoạn code đúng:\nBài toán: {problem}\n\n{buggy_code}",
            "Code của mình chạy không ra đúng kết quả cho bài này, sửa hộ mình với:\n\n{problem}\n\n{buggy_code}",
        ],
    },
    # --- Legacy non-SymPy templates (retained for backward compatibility only) ---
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

STYLE_INDEX_SLICES: dict[str, tuple[int, int]] = {
    "canonical": (0, 1),
    "structured": (0, 4),
    "headerless": (4, 8),
    "open_ended": (8, 12),
}


def build_prompt(
    task_type: str,
    lang: str,
    payload: dict[str, Any],
    rng: random.Random | None = None,
    use_header: bool = True,
    style: str = "any",
) -> str:
    """Render a canonical, structured, headerless, or open-ended prompt.

    When `style == "open_ended"`, `use_header` is automatically forced to False so
    the prompt matches real-world unwrapped user queries.
    """
    if task_type not in TEMPLATES:
        raise ValueError(f"Unknown task_type: {task_type}")
    lang_key = lang if lang in TEMPLATES[task_type] else "en"
    tpls = TEMPLATES[task_type][lang_key]

    if style in STYLE_INDEX_SLICES and len(tpls) >= 12:
        lo, hi = STYLE_INDEX_SLICES[style]
        pool = tpls[lo:hi]
    else:
        pool = tpls

    tpl = rng.choice(pool) if rng is not None else pool[0]
    safe_payload = {
        "problem": str(payload.get("problem", "")),
        "text_solution": str(payload.get("text_solution", "")),
        "buggy_code": str(payload.get("buggy_code", "")),
        "sympy_code": str(payload.get("sympy_code", "")),
        "computed_result": str(payload.get("computed_result") or payload.get("expected_repr", "")),
    }
    emit_header = use_header and (style != "open_ended") and (style != "headerless")
    header = f"[task: {task_type} | lang: {lang_key}]\n" if emit_header else ""
    return header + tpl.format(**safe_payload)


def sample_diverse_prompt(
    task_type: str,
    lang: str,
    payload: dict[str, Any],
    rng: random.Random,
    structured_prob: float = 0.40,
    headerless_prob: float = 0.30,
) -> tuple[str, str]:
    """Sample a prompt across structured / headerless / open_ended tiers.

    Returns `(prompt_text, chosen_style)`.
    """
    u = rng.random()
    if u < structured_prob:
        style = "structured"
        use_header = True
    elif u < structured_prob + headerless_prob:
        style = "headerless"
        use_header = False
    else:
        style = "open_ended"
        use_header = False
    return build_prompt(task_type, lang, payload, rng=rng, use_header=use_header, style=style), style
