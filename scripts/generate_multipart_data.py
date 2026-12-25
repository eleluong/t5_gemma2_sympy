#!/usr/bin/env python3
"""Deterministic, zero-API-cost generator for multi-part EN/VI math problems & verifications.

Directly addresses compound real-world queries such as:
- Spoken/chat multi-part solve:
    "tìm kết quả của 75 chia 25 và 3 nhân 8"
    -> result = [sp.Rational(75, 25), sp.Integer(3) * sp.Integer(8)]
- Spoken/chat multi-part verify:
    Problem: tìm kết quả của 75 chia 25 và 3 nhân 8
    Verify Proposed Solution:
    75 chia 25 được 3
    3 nhân 8 được 24
    -> c1 = sp.simplify(sp.Rational(75, 25) - 3) == 0
       c2 = sp.simplify(sp.Integer(3) * sp.Integer(8) - 24) == 0
       result = bool(c1 and c2)
- Homework a) / b) / c) multi-part questions mixing arithmetic, linear equations,
  quadratics, derivatives, definite integrals, and GCD/LCM.

Every generated row is mechanically verified via `sympy_verifier.py` before writing.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backtranslate_to_natural import num_to_en_words, num_to_vi_words  # noqa: E402
from prompts import build_prompt  # noqa: E402
from sympy_verifier import dedup_hash, verify_sympy_code  # noqa: E402


def _make_subproblem(rng: random.Random, lang: str, spoken_only: bool = False) -> dict[str, Any]:
    """Build one atomic sub-problem with SymPy expression, exact answer, and plausible wrong answer."""
    kinds = ["div", "mul", "add", "sub", "sqrt", "pow"] if spoken_only else [
        "div", "mul", "add", "sub", "sqrt", "pow", "lin_eq", "deriv", "gcd"
    ]
    kind = rng.choice(kinds)
    use_words = rng.random() < 0.45

    def fn(v: int) -> str:
        if not use_words:
            return str(v)
        return num_to_vi_words(v) if lang == "vi" else num_to_en_words(v)

    if kind == "div":
        b = rng.randint(2, 25)
        q = rng.randint(2, 25)
        a = b * q
        ans = sp.Integer(q)
        wrong = sp.Integer(q + rng.choice([-2, -1, 1, 2]))
        if lang == "vi":
            q_txt = f"{fn(a)} chia {fn(b)}"
            ok_txt = f"{a} chia {b} được {q}"
            bad_txt = f"{a} chia {b} được {wrong}"
        else:
            q_txt = f"{fn(a)} divided by {fn(b)}"
            ok_txt = f"{a} divided by {b} is {q}"
            bad_txt = f"{a} divided by {b} is {wrong}"
        expr_code = f"sp.Rational({a}, {b})"
        return {"q": q_txt, "ok": ok_txt, "bad": bad_txt, "expr": expr_code, "ans": ans, "wrong": wrong, "needs_x": False, "level": "k12_middle", "topic": "k12_arithmetic_ratios"}

    if kind == "mul":
        a, b = rng.randint(2, 25), rng.randint(2, 19)
        ans = sp.Integer(a * b)
        wrong = sp.Integer(a * b + rng.choice([-a, -1, 1, b]))
        if lang == "vi":
            q_txt = f"{fn(a)} nhân {fn(b)}"
            ok_txt = f"{a} nhân {b} được {ans}"
            bad_txt = f"{a} nhân {b} được {wrong}"
        else:
            q_txt = f"{fn(a)} times {fn(b)}"
            ok_txt = f"{a} times {b} is {ans}"
            bad_txt = f"{a} times {b} is {wrong}"
        expr_code = f"sp.Integer({a}) * sp.Integer({b})"
        return {"q": q_txt, "ok": ok_txt, "bad": bad_txt, "expr": expr_code, "ans": ans, "wrong": wrong, "needs_x": False, "level": "k12_middle", "topic": "k12_arithmetic_ratios"}

    if kind == "add":
        a, b = rng.randint(3, 80), rng.randint(3, 80)
        ans = sp.Integer(a + b)
        wrong = sp.Integer(a + b + rng.choice([-10, -2, -1, 1, 2, 10]))
        if lang == "vi":
            q_txt = f"{fn(a)} cộng {fn(b)}"
            ok_txt = f"{a} cộng {b} bằng {ans}"
            bad_txt = f"{a} cộng {b} bằng {wrong}"
        else:
            q_txt = f"{fn(a)} plus {fn(b)}"
            ok_txt = f"{a} plus {b} equals {ans}"
            bad_txt = f"{a} plus {b} equals {wrong}"
        expr_code = f"sp.Integer({a}) + sp.Integer({b})"
        return {"q": q_txt, "ok": ok_txt, "bad": bad_txt, "expr": expr_code, "ans": ans, "wrong": wrong, "needs_x": False, "level": "k12_middle", "topic": "k12_arithmetic_ratios"}

    if kind == "sub":
        a = rng.randint(15, 95)
        b = rng.randint(2, a - 1)
        ans = sp.Integer(a - b)
        wrong = sp.Integer(a - b + rng.choice([-5, -1, 1, 5]))
        if lang == "vi":
            q_txt = f"{fn(a)} trừ {fn(b)}"
            ok_txt = f"{a} trừ {b} bằng {ans}"
            bad_txt = f"{a} trừ {b} bằng {wrong}"
        else:
            q_txt = f"{fn(a)} minus {fn(b)}"
            ok_txt = f"{a} minus {b} equals {ans}"
            bad_txt = f"{a} minus {b} equals {wrong}"
        expr_code = f"sp.Integer({a}) - sp.Integer({b})"
        return {"q": q_txt, "ok": ok_txt, "bad": bad_txt, "expr": expr_code, "ans": ans, "wrong": wrong, "needs_x": False, "level": "k12_middle", "topic": "k12_arithmetic_ratios"}

    if kind == "sqrt":
        k = rng.randint(2, 18)
        n = k * k
        ans = sp.Integer(k)
        wrong = sp.Integer(k + rng.choice([-1, 1, 2]))
        if lang == "vi":
            q_txt = f"căn bậc hai của {fn(n)}"
            ok_txt = f"căn bậc hai của {n} là {k}"
            bad_txt = f"căn bậc hai của {n} là {wrong}"
        else:
            q_txt = f"square root of {fn(n)}"
            ok_txt = f"square root of {n} is {k}"
            bad_txt = f"square root of {n} is {wrong}"
        expr_code = f"sp.sqrt({n})"
        return {"q": q_txt, "ok": ok_txt, "bad": bad_txt, "expr": expr_code, "ans": ans, "wrong": wrong, "needs_x": False, "level": "k12_middle", "topic": "k12_arithmetic_ratios"}

    if kind == "pow":
        a, b = rng.randint(2, 9), rng.randint(2, 3)
        ans = sp.Integer(a**b)
        wrong = sp.Integer(a * b if a * b != a**b else a**b + a)
        if lang == "vi":
            q_txt = f"{fn(a)} mũ {fn(b)}"
            ok_txt = f"{a} mũ {b} bằng {ans}"
            bad_txt = f"{a} mũ {b} bằng {wrong}"
        else:
            q_txt = f"{fn(a)} to the power of {fn(b)}"
            ok_txt = f"{a}^{b} = {ans}"
            bad_txt = f"{a}^{b} = {wrong}"
        expr_code = f"sp.Integer({a})**{b}"
        return {"q": q_txt, "ok": ok_txt, "bad": bad_txt, "expr": expr_code, "ans": ans, "wrong": wrong, "needs_x": False, "level": "k12_middle", "topic": "k12_arithmetic_ratios"}

    if kind == "lin_eq":
        a = rng.randint(2, 8)
        x0 = rng.randint(-6, 9)
        b = rng.randint(-12, 12)
        c = a * x0 + b
        ans = sp.Integer(x0)
        wrong = sp.Integer(x0 + rng.choice([-2, -1, 1, 2]))
        eq_str = f"{a}x + {b} = {c}" if b >= 0 else f"{a}x - {-b} = {c}"
        if lang == "vi":
            q_txt = f"giải phương trình {eq_str}"
            ok_txt = f"từ {eq_str} suy ra x = {x0}"
            bad_txt = f"từ {eq_str} suy ra x = {wrong}"
        else:
            q_txt = f"solve {eq_str}"
            ok_txt = f"solving {eq_str} gives x = {x0}"
            bad_txt = f"solving {eq_str} gives x = {wrong}"
        expr_code = f"sp.solve(sp.Eq({a}*x + ({b}), {c}), x)[0]"
        return {"q": q_txt, "ok": ok_txt, "bad": bad_txt, "expr": expr_code, "ans": ans, "wrong": wrong, "needs_x": True, "level": "k12_middle", "topic": "k12_linear_algebra_basic"}

    if kind == "deriv":
        x = sp.Symbol("x")
        a = rng.randint(2, 6)
        n = rng.randint(2, 4)
        b = rng.randint(1, 9)
        expr = a * x**n + b * x
        ans = sp.diff(expr, x)
        wrong = a * x**(n - 1) + b  # forgot power factor
        if lang == "vi":
            q_txt = f"tính đạo hàm của {a}x^{n} + {b}x"
            ok_txt = f"đạo hàm của {a}x^{n} + {b}x là {ans}"
            bad_txt = f"đạo hàm của {a}x^{n} + {b}x là {wrong}"
        else:
            q_txt = f"find the derivative of {a}x^{n} + {b}x"
            ok_txt = f"the derivative of {a}x^{n} + {b}x is {ans}"
            bad_txt = f"the derivative of {a}x^{n} + {b}x is {wrong}"
        expr_code = f"sp.diff({a}*x**{n} + {b}*x, x)"
        return {"q": q_txt, "ok": ok_txt, "bad": bad_txt, "expr": expr_code, "ans": ans, "wrong": wrong, "needs_x": True, "level": "k12_high", "topic": "k12_functions_calculus"}

    # gcd
    g = rng.randint(2, 9)
    a, b = g * rng.randint(2, 7), g * rng.randint(2, 7)
    ans = sp.Integer(int(sp.gcd(a, b)))
    wrong = sp.Integer(int(ans) + 1)
    if lang == "vi":
        q_txt = f"tìm ƯCLN({a}, {b})"
        ok_txt = f"ƯCLN({a}, {b}) = {ans}"
        bad_txt = f"ƯCLN({a}, {b}) = {wrong}"
    else:
        q_txt = f"find gcd({a}, {b})"
        ok_txt = f"gcd({a}, {b}) = {ans}"
        bad_txt = f"gcd({a}, {b}) = {wrong}"
    expr_code = f"sp.gcd({a}, {b})"
    return {"q": q_txt, "ok": ok_txt, "bad": bad_txt, "expr": expr_code, "ans": ans, "wrong": wrong, "needs_x": False, "level": "k12_middle", "topic": "k12_number_theory_basic"}


def generate_multipart_rows(count: int, rng: random.Random, split: str = "mp") -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    idx = 0
    attempts = 0
    while len(rows) < count and attempts < count * 8:
        attempts += 1
        lang = "vi" if (len(rows) % 2 == 0) else "en"
        task_type = "sympy_verify_solution" if ((len(rows) // 2) % 2 == 1) else "sympy_solve"
        n_parts = 2 if rng.random() < 0.75 else 3
        spoken_only = rng.random() < 0.55
        parts = [_make_subproblem(rng, lang, spoken_only=spoken_only) for _ in range(n_parts)]
        needs_x = any(p["needs_x"] for p in parts)

        # Format compound problem statement (inline "và"/"and" OR homework "a) ... b) ...")
        if n_parts == 2 and rng.random() < 0.65:
            if lang == "vi":
                lead = rng.choice(["tìm kết quả của ", "tính ", "hãy tính ", ""])
                problem = f"{lead}{parts[0]['q']} và {parts[1]['q']}"
            else:
                lead = rng.choice(["find ", "compute ", "calculate ", ""])
                problem = f"{lead}{parts[0]['q']} and {parts[1]['q']}"
            style = "spoken_word_form" if spoken_only else "mixed_chat_informal"
        else:
            labels = ["a)", "b)", "c)"]
            problem = "\n".join(f"{labels[k]} {p['q']}" for k, p in enumerate(parts))
            style = "mixed_chat_informal"

        use_header = rng.random() < 0.55
        group_id = f"grp_{split}_{idx:05d}"
        level = "k12_high" if any(p["level"] == "k12_high" for p in parts) else "k12_middle"
        topic = parts[0]["topic"]

        header_lines = ["import sympy as sp"]
        if needs_x:
            header_lines.append("x = sp.Symbol('x', real=True)")

        if task_type == "sympy_solve":
            body = [f"a{k+1} = {p['expr']}" for k, p in enumerate(parts)]
            res_list = ", ".join(f"a{k+1}" for k in range(n_parts))
            code = "\n".join(header_lines + body + [f"result = [{res_list}]"])
            exp_repr = "[" + ", ".join(repr(p["ans"]) for p in parts) + "]"
            sol_text = "\n".join(p["ok"] for p in parts)
            res = verify_sympy_code(code, expected_repr=exp_repr, eval_mode="expr_eq", timeout_s=3.0)
            if not (res["syntax_ok"] and res["exec_ok"] and res["match"]):
                continue
            prompt = build_prompt("sympy_solve", lang, {"problem": problem}, rng=rng, use_header=use_header)
            row = {
                "id": f"{split}_{idx:05d}",
                "lang": lang,
                "task_type": "sympy_solve",
                "category": "algebra_manipulation",
                "difficulty": "easy" if spoken_only else "medium",
                "level": level,
                "topic": topic,
                "subtopic": "multipart_compound_query",
                "skill": "compute_symbolic",
                "complexity": "L2_multistep",
                "notation_style": style,
                "problem_group_id": group_id,
                "prompt": prompt,
                "problem": problem,
                "text_solution": sol_text,
                "sympy_code": code,
                "target": code,
                "expected_repr": exp_repr,
                "eval_mode": "expr_eq",
                "eval_method": "mechanical",
            }
        else:
            is_valid = (len(rows) // 2) % 2 == 0
            bad_idx = -1 if is_valid else rng.randrange(n_parts)
            sol_lines = []
            check_lines = []
            for k, p in enumerate(parts):
                if k == bad_idx:
                    sol_lines.append(p["bad"])
                    claimed = repr(p["wrong"])
                else:
                    sol_lines.append(p["ok"])
                    claimed = repr(p["ans"])
                check_lines.append(f"c{k+1} = sp.simplify(({p['expr']}) - ({claimed})) == 0")
            sol_text = "\n".join(sol_lines)
            and_expr = " and ".join(f"c{k+1}" for k in range(n_parts))
            code = "\n".join(header_lines + check_lines + [f"result = bool({and_expr})"])
            exp_repr = "True" if is_valid else "False"
            res = verify_sympy_code(code, expected_repr=exp_repr, eval_mode="bool_eq", timeout_s=3.0, require_sympy_verify=True)
            if not (res["syntax_ok"] and res["exec_ok"] and res["match"] and res["verify_anti_shortcut_ok"]):
                continue
            prompt = build_prompt(
                "sympy_verify_solution",
                lang,
                {"problem": problem, "text_solution": sol_text},
                rng=rng,
                use_header=use_header,
            )
            row = {
                "id": f"{split}_{idx:05d}",
                "lang": lang,
                "task_type": "sympy_verify_solution",
                "category": "algebra_manipulation",
                "difficulty": "easy" if spoken_only else "medium",
                "level": level,
                "topic": topic,
                "subtopic": "multipart_compound_verify",
                "skill": "verify_and_audit",
                "complexity": "L2_multistep",
                "notation_style": style,
                "problem_group_id": group_id,
                "prompt": prompt,
                "problem": problem,
                "text_solution": sol_text,
                "sympy_code": code,
                "target": code,
                "expected_repr": exp_repr,
                "eval_mode": "bool_eq",
                "eval_method": "mechanical",
                "is_valid": is_valid,
                "error_type": "none" if is_valid else "calc_error",
            }

        dh = dedup_hash(row)
        if dh in seen:
            continue
        seen.add(dh)
        rows.append(row)
        idx += 1
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target-count", type=int, default=600)
    parser.add_argument("--split", type=str, default="mp")
    parser.add_argument("--seed", type=int, default=77)
    args = parser.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    rows = generate_multipart_rows(args.target_count, rng=rng, split=args.split)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(
        f"Saved {len(rows)}/{args.target_count} verified multi-part rows -> {args.out} in {time.time() - t0:.1f}s\n"
        f"Tasks: {dict(Counter(r['task_type'] for r in rows))} | Langs: {dict(Counter(r['lang'] for r in rows))}"
    )


if __name__ == "__main__":
    main()
