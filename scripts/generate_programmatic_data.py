#!/usr/bin/env python3
"""Programmatic SymPy-first dataset generator with multi-view expansion.

Generates exact, zero-API-cost bilingual (EN/VI) math problems directly in SymPy
across ~60% K-12 and ~40% University topics, computing ground-truth `expected_repr`
symbolically. Each seed problem is tagged with a unique `problem_group_id` and
expanded into multiple complementary views (`sympy_solve`, `sympy_latex_to_sympy`,
`sympy_verify_solution`, `sympy_fix`, `sympy_prove_identity`).

All emitted rows pass `sympy_verifier.py` and keep 100% compatibility with
`t5gemma2-bench`, `train_t5gemma2.py`, and `eval_multitask.py`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_deepseek_data import build_prompt  # noqa: E402
from sympy_verifier import (  # noqa: E402
    ast_skeleton_hash,
    dedup_hash,
    load_jsonl,
    verify_sympy_code,
)
from taxonomy import COMPLEXITY_TO_DIFFICULTY, TASK_DEFAULT_SKILL, TOPICS  # noqa: E402


def _fmt_latex(expr: Any) -> str:
    return sp.latex(expr)


def _nz(rng: random.Random, lo: int, hi: int) -> int:
    choices = [v for v in range(lo, hi + 1) if v != 0]
    return rng.choice(choices)


def _base_row(
    row_id: str,
    group_id: str,
    lang: str,
    task_type: str,
    seed: dict[str, Any],
    notation_style: str,
) -> dict[str, Any]:
    topic = seed["topic"]
    comp = seed["complexity"]
    return {
        "id": row_id,
        "lang": lang,
        "task_type": task_type,
        "category": TOPICS[topic]["legacy_category"],
        "difficulty": COMPLEXITY_TO_DIFFICULTY[comp],
        "level": TOPICS[topic]["level"],
        "topic": topic,
        "subtopic": seed["subtopic"],
        "skill": TASK_DEFAULT_SKILL.get(task_type, seed["skill"]),
        "complexity": comp,
        "notation_style": notation_style,
        "problem_group_id": group_id,
    }


# ---------------------------------------------------------------------------
# SymPy-First Seed Generators (returning structured seed dicts)
# ---------------------------------------------------------------------------
def seed_linear_eq(rng: random.Random) -> dict[str, Any]:
    x = sp.Symbol("x", real=True)
    a = _nz(rng, -9, 9)
    b = rng.randint(-15, 15)
    c = _nz(rng, -7, 7)
    while c == a:
        c = _nz(rng, -7, 7)
    d = rng.randint(-15, 15)
    lhs = a * x + b
    rhs = c * x + d
    sol = sp.solve(sp.Eq(lhs, rhs), x)[0]
    wrong = sol + _nz(rng, -3, 3)
    code = (
        "import sympy as sp\n"
        "x = sp.Symbol('x', real=True)\n"
        f"result = sp.solve(sp.Eq({lhs}, {rhs}), x)"
    )
    buggy = (
        "import sympy as sp\n"
        "x = sp.Symbol('x', real=True)\n"
        f"result = sp.solve(sp.Eq({lhs}, {-rhs}), x)"
    )
    verify_ok = (
        "import sympy as sp\n"
        "x = sp.Symbol('x', real=True)\n"
        f"eq = sp.Eq({lhs}, {rhs})\n"
        f"result = bool(sp.simplify((eq.lhs - eq.rhs).subs(x, sp.Rational({sol.p}, {sol.q}))) == 0)"
    )
    verify_bad = (
        "import sympy as sp\n"
        "x = sp.Symbol('x', real=True)\n"
        f"eq = sp.Eq({lhs}, {rhs})\n"
        f"result = bool(sp.simplify((eq.lhs - eq.rhs).subs(x, sp.Rational({wrong.p}, {wrong.q}))) == 0)"
    )
    return {
        "topic": "k12_linear_algebra_basic",
        "subtopic": "single_var_linear_eq",
        "skill": "compute_symbolic",
        "complexity": "L1_direct",
        "problem_en": f"Solve for x: ${_fmt_latex(lhs)} = {_fmt_latex(rhs)}$",
        "problem_vi": f"Giải phương trình: ${_fmt_latex(lhs)} = {_fmt_latex(rhs)}$",
        "latex": f"{_fmt_latex(lhs)} = {_fmt_latex(rhs)}",
        "sol_en": f"Rearranging gives x = {sol}.",
        "sol_vi": f"Chuyển vế và thu gọn ta được x = {sol}.",
        "wrong_sol_en": f"Rearranging both sides, we get x = {wrong}.",
        "wrong_sol_vi": f"Chuyển vế hai bên, ta tìm được x = {wrong}.",
        "sympy_code": code,
        "buggy_code": buggy,
        "bug_type": "sign_flip",
        "verify_ok_code": verify_ok,
        "verify_bad_code": verify_bad,
        "expected_repr": f"[Rational({sol.p}, {sol.q})]",
        "eval_mode": "set_eq",
    }


def seed_linear_ineq(rng: random.Random) -> dict[str, Any]:
    x = sp.Symbol("x", real=True)
    a = _nz(rng, -8, -1) if rng.random() < 0.6 else _nz(rng, 2, 8)
    b = rng.randint(-12, 12)
    c = rng.randint(-12, 12)
    expr = a * x + b
    sol = sp.solve_univariate_inequality(expr > c, x, relational=False)
    code = (
        "import sympy as sp\n"
        "x = sp.Symbol('x', real=True)\n"
        f"result = sp.solve_univariate_inequality({expr} > {c}, x, relational=False)"
    )
    buggy = (
        "import sympy as sp\n"
        "x = sp.Symbol('x', real=True)\n"
        f"result = sp.solve_univariate_inequality({expr} < {c}, x, relational=False)"
    )
    return {
        "topic": "k12_linear_algebra_basic",
        "subtopic": "linear_inequality_one_var",
        "skill": "enforce_domain_constraints",
        "complexity": "L2_multistep",
        "problem_en": f"Solve the inequality for real x: ${_fmt_latex(expr)} > {c}$",
        "problem_vi": f"Giải bất phương trình trên tập số thực: ${_fmt_latex(expr)} > {c}$",
        "latex": f"{_fmt_latex(expr)} > {c}",
        "sol_en": f"The solution interval is {_fmt_latex(sol)}.",
        "sol_vi": f"Tập nghiệm là {_fmt_latex(sol)}.",
        "sympy_code": code,
        "buggy_code": buggy,
        "bug_type": "wrong_ineq_dir",
        "expected_repr": repr(sol),
        "eval_mode": "ineq_eq",
    }


def seed_system_2x2(rng: random.Random) -> dict[str, Any]:
    x, y = sp.symbols("x y", real=True)
    x0, y0 = rng.randint(-6, 6), rng.randint(-6, 6)
    a1, b1 = _nz(rng, -5, 5), _nz(rng, -5, 5)
    a2, b2 = _nz(rng, -5, 5), _nz(rng, -5, 5)
    while a1 * b2 - a2 * b1 == 0:
        a2, b2 = _nz(rng, -5, 5), _nz(rng, -5, 5)
    c1 = a1 * x0 + b1 * y0
    c2 = a2 * x0 + b2 * y0
    eq1_lhs = a1 * x + b1 * y
    eq2_lhs = a2 * x + b2 * y
    code = (
        "import sympy as sp\n"
        "x, y = sp.symbols('x y', real=True)\n"
        f"result = sp.solve([sp.Eq({eq1_lhs}, {c1}), sp.Eq({eq2_lhs}, {c2})], [x, y])"
    )
    buggy = (
        "import sympy as sp\n"
        "x, y = sp.symbols('x y', real=True)\n"
        f"result = sp.solve([sp.Eq({eq1_lhs}, {-c1}), sp.Eq({eq2_lhs}, {c2})], [x, y])"
    )
    wrong_x = x0 + _nz(rng, -2, 2)
    verify_ok = (
        "import sympy as sp\n"
        "x, y = sp.symbols('x y', real=True)\n"
        f"s = {{x: {x0}, y: {y0}}}\n"
        f"result = bool((({eq1_lhs}).subs(s) == {c1}) and (({eq2_lhs}).subs(s) == {c2}))"
    )
    verify_bad = (
        "import sympy as sp\n"
        "x, y = sp.symbols('x y', real=True)\n"
        f"s = {{x: {wrong_x}, y: {y0}}}\n"
        f"result = bool((({eq1_lhs}).subs(s) == {c1}) and (({eq2_lhs}).subs(s) == {c2}))"
    )
    return {
        "topic": "k12_linear_algebra_basic",
        "subtopic": "system_2x2_linear",
        "skill": "compute_symbolic",
        "complexity": "L2_multistep",
        "problem_en": f"Solve the system: $${_fmt_latex(eq1_lhs)} = {c1}, \\quad {_fmt_latex(eq2_lhs)} = {c2}$$",
        "problem_vi": f"Giải hệ phương trình: $${_fmt_latex(eq1_lhs)} = {c1}, \\quad {_fmt_latex(eq2_lhs)} = {c2}$$",
        "latex": f"\\begin{{cases}} {_fmt_latex(eq1_lhs)} = {c1} \\\\ {_fmt_latex(eq2_lhs)} = {c2} \\end{{cases}}",
        "sol_en": f"Solving the system yields x = {x0}, y = {y0}.",
        "sol_vi": f"Giải hệ phương trình ta được x = {x0}, y = {y0}.",
        "wrong_sol_en": f"Eliminating y gives x = {wrong_x} and y = {y0}.",
        "wrong_sol_vi": f"Khử y ta tìm được x = {wrong_x} và y = {y0}.",
        "sympy_code": code,
        "buggy_code": buggy,
        "bug_type": "sign_flip",
        "verify_ok_code": verify_ok,
        "verify_bad_code": verify_bad,
        "expected_repr": f"{{x: {x0}, y: {y0}}}",
        "eval_mode": "dict_eq",
    }


def seed_quadratic(rng: random.Random) -> dict[str, Any]:
    x = sp.Symbol("x", real=True)
    r1 = rng.randint(-8, 8)
    r2 = rng.randint(-8, 8)
    while r1 == r2:
        r2 = rng.randint(-8, 8)
    a = _nz(rng, 1, 4)
    poly = sp.expand(a * (x - r1) * (x - r2))
    roots_sorted = sorted([r1, r2])
    code = (
        "import sympy as sp\n"
        "x = sp.Symbol('x', real=True)\n"
        f"result = sp.solve(sp.Eq({poly}, 0), x)"
    )
    buggy = (
        "import sympy as sp\n"
        "x = sp.Symbol('x', real=True)\n"
        f"result = sp.solve(sp.Eq({str(poly).replace('**', '^')}, 0), x)"
    )
    verify_ok = (
        "import sympy as sp\n"
        "x = sp.Symbol('x', real=True)\n"
        f"expr = {poly}\n"
        f"roots = sp.solve(expr, x)\n"
        f"result = bool(set(roots) == set({roots_sorted}))"
    )
    verify_bad = (
        "import sympy as sp\n"
        "x = sp.Symbol('x', real=True)\n"
        f"expr = {poly}\n"
        f"roots = sp.solve(expr, x)\n"
        f"result = bool(set(roots) == {{{r2}}})"
    )
    return {
        "topic": "k12_quadratics_vieta",
        "subtopic": "quadratic_roots_discriminant",
        "skill": "compute_symbolic",
        "complexity": "L1_direct",
        "problem_en": f"Solve the quadratic equation: ${_fmt_latex(poly)} = 0$",
        "problem_vi": f"Giải phương trình bậc hai: ${_fmt_latex(poly)} = 0$",
        "latex": f"{_fmt_latex(poly)} = 0",
        "sol_en": f"Factoring gives roots x = {roots_sorted[0]} and x = {roots_sorted[1]}.",
        "sol_vi": f"Phân tích nhân tử cho hai nghiệm x = {roots_sorted[0]} và x = {roots_sorted[1]}.",
        "wrong_sol_en": f"Solving the equation gives the root x = {r2}.",
        "wrong_sol_vi": f"Giải phương trình ta thu được nghiệm duy nhất x = {r2}.",
        "sympy_code": code,
        "buggy_code": buggy,
        "bug_type": "caret_xor",
        "verify_ok_code": verify_ok,
        "verify_bad_code": verify_bad,
        "expected_repr": repr(roots_sorted),
        "eval_mode": "set_eq",
    }


def seed_vieta_symmetric(rng: random.Random) -> dict[str, Any]:
    x = sp.Symbol("x", real=True)
    r1 = rng.randint(-6, 6)
    r2 = rng.randint(-6, 6)
    while r1 == 0 and r2 == 0:
        r1 = _nz(rng, -6, 6)
    a = _nz(rng, 1, 3)
    poly = sp.expand(a * (x - r1) * (x - r2))
    val = sp.simplify(r1**2 + r2**2)
    code = (
        "import sympy as sp\n"
        "x = sp.Symbol('x', real=True)\n"
        f"roots = sp.solve({poly}, x)\n"
        "result = sp.simplify(sum(r**2 for r in roots))"
    )
    buggy = (
        "import sympy as sp\n"
        "x = sp.Symbol('x', real=True)\n"
        f"roots = sp.solve({poly}, x)\n"
        "result = sp.simplify(sum(r for r in roots)**2)"
    )
    return {
        "topic": "k12_quadratics_vieta",
        "subtopic": "vieta_symmetric_expressions",
        "skill": "parametric_reasoning",
        "complexity": "L2_multistep",
        "problem_en": f"Let $x_1, x_2$ be the roots of ${_fmt_latex(poly)} = 0$. Find $x_1^2 + x_2^2$.",
        "problem_vi": f"Gọi $x_1, x_2$ là hai nghiệm của phương trình ${_fmt_latex(poly)} = 0$. Tính $x_1^2 + x_2^2$.",
        "latex": f"x_1^2 + x_2^2 \\text{{ for }} {_fmt_latex(poly)} = 0",
        "sol_en": f"By Vieta's formulas, $x_1^2 + x_2^2 = (x_1 + x_2)^2 - 2x_1x_2 = {val}$.",
        "sol_vi": f"Theo định lý Vi-ét, $x_1^2 + x_2^2 = (x_1 + x_2)^2 - 2x_1x_2 = {val}$.",
        "sympy_code": code,
        "buggy_code": buggy,
        "bug_type": "freshman_dream",
        "expected_repr": repr(val),
        "eval_mode": "expr_eq",
    }


def seed_poly_factor(rng: random.Random) -> dict[str, Any]:
    x = sp.Symbol("x")
    a, b, c, d = _nz(rng, 1, 3), _nz(rng, -5, 5), _nz(rng, 1, 3), _nz(rng, -5, 5)
    factored = (a * x + b) * (c * x + d)
    expanded = sp.expand(factored)
    code = (
        "import sympy as sp\n"
        "x = sp.Symbol('x')\n"
        f"result = sp.factor({expanded})"
    )
    buggy = (
        "import sympy as sp\n"
        "x = sp.Symbol('x')\n"
        f"result = sp.expand({expanded})"
    )
    return {
        "topic": "k12_polynomials_factoring",
        "subtopic": "polynomial_factoring_by_grouping",
        "skill": "compute_symbolic",
        "complexity": "L1_direct",
        "problem_en": f"Factor the polynomial: ${_fmt_latex(expanded)}$",
        "problem_vi": f"Phân tích đa thức sau thành nhân tử: ${_fmt_latex(expanded)}$",
        "latex": _fmt_latex(expanded),
        "sol_en": f"Factoring gives ${_fmt_latex(sp.factor(expanded))}$.",
        "sol_vi": f"Phân tích thành nhân tử được ${_fmt_latex(sp.factor(expanded))}$.",
        "sympy_code": code,
        "buggy_code": buggy,
        "bug_type": "wrong_sympy_func",
        "expected_repr": repr(sp.factor(expanded)),
        "eval_mode": "expr_eq",
    }


def seed_gcd_lcm(rng: random.Random) -> dict[str, Any]:
    g = rng.randint(2, 12)
    m = rng.randint(2, 11)
    n = rng.randint(2, 11)
    while m == n:
        n = rng.randint(2, 11)
    a, b = g * m, g * n
    use_lcm = rng.random() < 0.5
    fn = "lcm" if use_lcm else "gcd"
    ans = int(sp.lcm(a, b) if use_lcm else sp.gcd(a, b))
    code = f"import sympy as sp\nresult = sp.{fn}({a}, {b})"
    buggy = f"import sympy as sp\nresult = sp.{'gcd' if use_lcm else 'lcm'}({a}, {b})"
    label_en = "LCM" if use_lcm else "GCD"
    label_vi = "BCNN" if use_lcm else "ƯCLN"
    return {
        "topic": "k12_number_theory_basic",
        "subtopic": "gcd_lcm_word_problem",
        "skill": "compute_symbolic",
        "complexity": "L1_direct",
        "problem_en": f"Find $\\operatorname{{{label_en}}}({a}, {b})$.",
        "problem_vi": f"Tìm {label_vi}({a}, {b}).",
        "latex": f"\\operatorname{{{fn}}}({a}, {b})",
        "sol_en": f"The {label_en} of {a} and {b} is {ans}.",
        "sol_vi": f"{label_vi} của {a} và {b} là {ans}.",
        "sympy_code": code,
        "buggy_code": buggy,
        "bug_type": "wrong_sympy_func",
        "expected_repr": str(ans),
        "eval_mode": "exact",
    }


def seed_quad_ineq(rng: random.Random) -> dict[str, Any]:
    x = sp.Symbol("x", real=True)
    r1 = rng.randint(-6, 4)
    r2 = r1 + rng.randint(2, 6)
    a = _nz(rng, 1, 3)
    expr = sp.expand(a * (x - r1) * (x - r2))
    op = "<" if rng.random() < 0.5 else ">"
    sol = sp.solve_univariate_inequality(expr < 0 if op == "<" else expr > 0, x, relational=False)
    code = (
        "import sympy as sp\n"
        "x = sp.Symbol('x', real=True)\n"
        f"result = sp.solve_univariate_inequality({expr} {op} 0, x, relational=False)"
    )
    buggy = (
        "import sympy as sp\n"
        "x = sp.Symbol('x', real=True)\n"
        f"result = sp.solve_univariate_inequality({expr} {'>' if op == '<' else '<'} 0, x, relational=False)"
    )
    return {
        "topic": "k12_equations_inequalities",
        "subtopic": "rational_inequality_sign_table",
        "skill": "enforce_domain_constraints",
        "complexity": "L3_constrained",
        "problem_en": f"Solve the quadratic inequality for real x: ${_fmt_latex(expr)} {op} 0$",
        "problem_vi": f"Tìm tập nghiệm thực của bất phương trình: ${_fmt_latex(expr)} {op} 0$",
        "latex": f"{_fmt_latex(expr)} {op} 0",
        "sol_en": f"The roots are {r1} and {r2}; the solution set is {_fmt_latex(sol)}.",
        "sol_vi": f"Hai nghiệm là {r1} và {r2}; tập nghiệm là {_fmt_latex(sol)}.",
        "sympy_code": code,
        "buggy_code": buggy,
        "bug_type": "wrong_ineq_dir",
        "expected_repr": repr(sol),
        "eval_mode": "ineq_eq",
    }


def _sp_prefix(expr: Any) -> str:
    s = str(expr)
    import re as _re
    return _re.sub(r"\b(sin|cos|tan|cot|sec|csc|exp|log|sqrt|Abs|pi)\b", r"sp.\1", s)


def seed_derivative(rng: random.Random) -> dict[str, Any]:
    x = sp.Symbol("x")
    a = _nz(rng, -6, 6)
    b = _nz(rng, -6, 6)
    c = rng.randint(-9, 9)
    n = rng.randint(2, 4)
    kind = rng.choice(["poly", "trig", "exp"])
    if kind == "poly":
        expr = a * x**n + b * x + c
    elif kind == "trig":
        expr = a * sp.sin(b * x) + c * x**2
    else:
        expr = a * sp.exp(b * x) + c * x
    deriv = sp.diff(expr, x)
    expr_s = _sp_prefix(expr)
    code = (
        "import sympy as sp\n"
        "x = sp.Symbol('x')\n"
        f"result = sp.diff({expr_s}, x)"
    )
    buggy = (
        "import sympy as sp\n"
        "x = sp.Symbol('x')\n"
        f"result = sp.diff({expr_s}, x, 2)"
    )
    return {
        "topic": "k12_functions_calculus",
        "subtopic": "derivative_chain_product_quotient",
        "skill": "compute_symbolic",
        "complexity": "L1_direct" if kind == "poly" else "L2_multistep",
        "problem_en": f"Compute the first derivative of $f(x) = {_fmt_latex(expr)}$.",
        "problem_vi": f"Tính đạo hàm cấp một của hàm số $f(x) = {_fmt_latex(expr)}$.",
        "latex": f"\\frac{{d}}{{dx}}\\left({_fmt_latex(expr)}\\right)",
        "sol_en": f"Differentiating gives $f'(x) = {_fmt_latex(deriv)}$.",
        "sol_vi": f"Đạo hàm là $f'(x) = {_fmt_latex(deriv)}$.",
        "sympy_code": code,
        "buggy_code": buggy,
        "bug_type": "wrong_deriv_order",
        "expected_repr": repr(deriv),
        "eval_mode": "expr_eq",
    }


def seed_definite_integral(rng: random.Random) -> dict[str, Any]:
    x = sp.Symbol("x")
    a = _nz(rng, -5, 5)
    b = rng.randint(-6, 6)
    c = rng.randint(-6, 6)
    lo = rng.randint(-2, 1)
    hi = lo + rng.randint(1, 3)
    expr = a * x**2 + b * x + c
    ans = sp.integrate(expr, (x, lo, hi))
    code = (
        "import sympy as sp\n"
        "x = sp.Symbol('x')\n"
        f"result = sp.integrate({expr}, (x, {lo}, {hi}))"
    )
    buggy = (
        "import sympy as sp\n"
        "x = sp.Symbol('x')\n"
        f"result = sp.integrate({expr}, (x, {hi}, {lo}))"
    )
    return {
        "topic": "k12_integrals_applications",
        "subtopic": "definite_integral_basic",
        "skill": "compute_symbolic",
        "complexity": "L2_multistep",
        "problem_en": f"Evaluate $\\int_{{{lo}}}^{{{hi}}} ({_fmt_latex(expr)})\\,dx$.",
        "problem_vi": f"Tính tích phân $\\int_{{{lo}}}^{{{hi}}} ({_fmt_latex(expr)})\\,dx$.",
        "latex": f"\\int_{{{lo}}}^{{{hi}}} ({_fmt_latex(expr)})\\,dx",
        "sol_en": f"Evaluating the antiderivative from {lo} to {hi} yields {_fmt_latex(ans)}.",
        "sol_vi": f"Thế cận từ {lo} đến {hi} ta thu được {_fmt_latex(ans)}.",
        "sympy_code": code,
        "buggy_code": buggy,
        "bug_type": "wrong_integrate_bounds",
        "expected_repr": repr(ans),
        "eval_mode": "expr_eq",
    }


def seed_limit(rng: random.Random) -> dict[str, Any]:
    x = sp.Symbol("x")
    r = _nz(rng, -5, 5)
    s = rng.randint(-6, 6)
    num = sp.expand((x - r) * (x + s))
    den = x - r
    ans = sp.limit(num / den, x, r)
    code = (
        "import sympy as sp\n"
        "x = sp.Symbol('x')\n"
        f"result = sp.limit(({num})/({den}), x, {r})"
    )
    buggy = (
        "import sympy as sp\n"
        "x = sp.Symbol('x')\n"
        f"result = sp.limit(({num})/({den}), x, {-r})"
    )
    return {
        "topic": "k12_limits",
        "subtopic": "indeterminate_0_over_0_factor_conjugate",
        "skill": "compute_symbolic",
        "complexity": "L2_multistep",
        "problem_en": f"Evaluate $\\lim_{{x \\to {r}}} \\frac{{{_fmt_latex(num)}}}{{{_fmt_latex(den)}}}$.",
        "problem_vi": f"Tính giới hạn $\\lim_{{x \\to {r}}} \\frac{{{_fmt_latex(num)}}}{{{_fmt_latex(den)}}}$.",
        "latex": f"\\lim_{{x \\to {r}}} \\frac{{{_fmt_latex(num)}}}{{{_fmt_latex(den)}}}",
        "sol_en": f"Canceling $(x - ({r}))$ and substituting $x = {r}$ gives {ans}.",
        "sol_vi": f"Rút gọn nhân tử và thay $x = {r}$ cho kết quả {ans}.",
        "sympy_code": code,
        "buggy_code": buggy,
        "bug_type": "sign_flip",
        "expected_repr": repr(ans),
        "eval_mode": "expr_eq",
    }


def seed_trig_identity(rng: random.Random) -> dict[str, Any]:
    x = sp.Symbol("x", real=True)
    identities = [
        (sp.sin(x)**2 + sp.cos(x)**2, sp.Integer(1), True, "\\sin^2(x) + \\cos^2(x) = 1"),
        (sp.sin(2 * x), 2 * sp.sin(x) * sp.cos(x), True, "\\sin(2x) = 2\\sin(x)\\cos(x)"),
        (sp.cos(2 * x), sp.cos(x)**2 - sp.sin(x)**2, True, "\\cos(2x) = \\cos^2(x) - \\sin^2(x)"),
        (sp.cos(2 * x), 2 * sp.cos(x)**2 - 1, True, "\\cos(2x) = 2\\cos^2(x) - 1"),
        (sp.sin(2 * x), sp.sin(x) + sp.cos(x), False, "\\sin(2x) = \\sin(x) + \\cos(x)"),
        (sp.cos(2 * x), sp.cos(x)**2 + sp.sin(x)**2, False, "\\cos(2x) = \\cos^2(x) + \\sin^2(x)"),
        (sp.sin(x)**2 - sp.cos(x)**2, sp.Integer(1), False, "\\sin^2(x) - \\cos^2(x) = 1"),
    ]
    lhs, rhs, is_true, tex = rng.choice(identities)
    code = (
        "import sympy as sp\n"
        "x = sp.Symbol('x', real=True)\n"
        f"result = bool(sp.trigsimp(({_sp_prefix(lhs)}) - ({_sp_prefix(rhs)})) == 0)"
    )
    return {
        "topic": "k12_trigonometry",
        "subtopic": "trig_identity_simplification",
        "skill": "prove_or_counterexample",
        "complexity": "L3_constrained" if is_true else "L2_multistep",
        "is_identity_only": True,
        "is_valid": is_true,
        "problem_en": f"Verify whether the trigonometric identity holds for all real x: ${tex}$",
        "problem_vi": f"Kiểm chứng đẳng thức lượng giác sau có đúng với mọi số thực x không: ${tex}$",
        "latex": tex,
        "sol_en": "The identity holds symbolically for all real x." if is_true else "The identity does NOT hold for all real x.",
        "sol_vi": "Đẳng thức đúng với mọi số thực x." if is_true else "Đẳng thức KHÔNG đúng với mọi số thực x.",
        "sympy_code": code,
        "expected_repr": "True" if is_true else "False",
        "eval_mode": "bool_eq",
    }


def seed_log_eq(rng: random.Random) -> dict[str, Any]:
    x = sp.Symbol("x", real=True, positive=True)
    b = rng.randint(1, 5)
    c = rng.randint(2, 5)
    k = rng.randint(1, 3)
    # log(x + b) = k -> x = e^k - b (or base 2/10)
    base = rng.choice([2, 10])
    ans = base**k - b
    code = (
        "import sympy as sp\n"
        "x = sp.Symbol('x', real=True)\n"
        f"sols = sp.solve(sp.Eq(sp.log(x + {b}, {base}), {k}), x)\n"
        f"result = [s for s in sols if s + {b} > 0]"
    )
    buggy = (
        "import sympy as sp\n"
        "x = sp.Symbol('x', real=True)\n"
        f"sols = sp.solve(sp.Eq(sp.log(x + {b}, {base}), {k}), x)\n"
        f"result = [s for s in sols if s + {b} < 0]"
    )
    return {
        "topic": "k12_exp_log",
        "subtopic": "log_equation_domain_check",
        "skill": "enforce_domain_constraints",
        "complexity": "L3_constrained",
        "problem_en": f"Solve for real x (respecting domain): $\\log_{{{base}}}(x + {b}) = {k}$",
        "problem_vi": f"Giải phương trình lôgarit (lưu ý điều kiện xác định): $\\log_{{{base}}}(x + {b}) = {k}$",
        "latex": f"\\log_{{{base}}}(x + {b}) = {k}",
        "sol_en": f"With $x + {b} > 0$, we obtain $x = {base}^{k} - {b} = {ans}$.",
        "sol_vi": f"Với điều kiện $x + {b} > 0$, ta có $x = {base}^{k} - {b} = {ans}$.",
        "sympy_code": code,
        "buggy_code": buggy,
        "bug_type": "wrong_ineq_dir",
        "expected_repr": f"[{ans}]",
        "eval_mode": "set_eq",
    }


def seed_matrix_det(rng: random.Random) -> dict[str, Any]:
    size = 3 if rng.random() < 0.6 else 2
    entries = [[rng.randint(-5, 5) for _ in range(size)] for _ in range(size)]
    M = sp.Matrix(entries)
    det_val = int(M.det())
    code = (
        "import sympy as sp\n"
        f"M = sp.Matrix({entries})\n"
        "result = M.det()"
    )
    buggy = (
        "import sympy as sp\n"
        f"M = sp.Matrix({entries})\n"
        "result = M.trace()"
    )
    return {
        "topic": "uni_linear_algebra",
        "subtopic": "matrix_determinant_3x3_4x4",
        "skill": "compute_symbolic",
        "complexity": "L2_multistep" if size == 3 else "L1_direct",
        "problem_en": f"Compute the determinant of $M = {_fmt_latex(M)}$.",
        "problem_vi": f"Tính định thức của ma trận $M = {_fmt_latex(M)}$.",
        "latex": f"\\det({_fmt_latex(M)})",
        "sol_en": f"The determinant is $\\det(M) = {det_val}$.",
        "sol_vi": f"Định thức là $\\det(M) = {det_val}$.",
        "sympy_code": code,
        "buggy_code": buggy,
        "bug_type": "wrong_sympy_func",
        "expected_repr": str(det_val),
        "eval_mode": "expr_eq",
    }


def seed_ode_first_order(rng: random.Random) -> dict[str, Any]:
    x = sp.Symbol("x")
    y = sp.Function("y")
    k = _nz(rng, -5, 5)
    ode = sp.Eq(sp.diff(y(x), x) + k * y(x), 0)
    sol = sp.dsolve(ode, y(x))
    code = (
        "import sympy as sp\n"
        "x = sp.Symbol('x')\n"
        "y = sp.Function('y')\n"
        f"result = sp.dsolve(sp.Eq(sp.diff(y(x), x) + ({k})*y(x), 0), y(x))"
    )
    buggy = (
        "import sympy as sp\n"
        "x = sp.Symbol('x')\n"
        "y = sp.Function('y')\n"
        f"result = sp.dsolve(sp.Eq(sp.diff(y(x), x) - ({k})*y(x), 0), y(x))"
    )
    return {
        "topic": "uni_ode",
        "subtopic": "separable_first_order_ode",
        "skill": "compute_symbolic",
        "complexity": "L2_multistep",
        "problem_en": f"Solve the ODE: ${ _fmt_latex(ode) }$",
        "problem_vi": f"Giải phương trình vi phân: ${ _fmt_latex(ode) }$",
        "latex": _fmt_latex(ode),
        "sol_en": f"The general solution is ${ _fmt_latex(sol) }$.",
        "sol_vi": f"Nghiệm tổng quát là ${ _fmt_latex(sol) }$.",
        "sympy_code": code,
        "buggy_code": buggy,
        "bug_type": "sign_flip",
        "expected_repr": repr(sol),
        "eval_mode": "ode_eq",
    }


def seed_taylor_series(rng: random.Random) -> dict[str, Any]:
    x = sp.Symbol("x")
    k = rng.randint(1, 3)
    fn_name = rng.choice(["sin", "cos", "exp"])
    fn = getattr(sp, fn_name)
    order = rng.randint(4, 6)
    expr = fn(k * x)
    ser = sp.series(expr, x, 0, order).removeO()
    code = (
        "import sympy as sp\n"
        "x = sp.Symbol('x')\n"
        f"result = sp.series(sp.{fn_name}({k}*x), x, 0, {order}).removeO()"
    )
    buggy = (
        "import sympy as sp\n"
        "x = sp.Symbol('x')\n"
        f"result = sp.series(sp.{fn_name}({k}*x), x, 0, {order - 1}).removeO()"
    )
    return {
        "topic": "uni_series",
        "subtopic": "taylor_maclaurin_expansion",
        "skill": "compute_symbolic",
        "complexity": "L2_multistep",
        "problem_en": f"Find the Maclaurin polynomial of ${_fmt_latex(expr)}$ up to degree {order - 1} (excluding $O(x^{order})$).",
        "problem_vi": f"Tìm khai triển Maclaurin của ${_fmt_latex(expr)}$ đến bậc {order - 1} (bỏ số hạng $O(x^{order})$).",
        "latex": f"\\operatorname{{Maclaurin}}({_fmt_latex(expr)}, x^{order - 1})",
        "sol_en": f"The expansion is ${_fmt_latex(ser)}$.",
        "sol_vi": f"Khai triển là ${_fmt_latex(ser)}$.",
        "sympy_code": code,
        "buggy_code": buggy,
        "bug_type": "wrong_order",
        "expected_repr": repr(ser),
        "eval_mode": "expr_eq",
    }


def seed_partial_deriv(rng: random.Random) -> dict[str, Any]:
    x, y = sp.symbols("x y")
    a, b, c = _nz(rng, -5, 5), _nz(rng, -5, 5), _nz(rng, -5, 5)
    p, q = rng.randint(2, 4), rng.randint(1, 3)
    expr = a * x**p * y**q + b * x + c * y**2
    wrt = "x" if rng.random() < 0.5 else "y"
    ans = sp.diff(expr, x if wrt == "x" else y)
    code = (
        "import sympy as sp\n"
        "x, y = sp.symbols('x y')\n"
        f"result = sp.diff({expr}, {wrt})"
    )
    buggy = (
        "import sympy as sp\n"
        "x, y = sp.symbols('x y')\n"
        f"result = sp.diff({expr}, {'y' if wrt == 'x' else 'x'})"
    )
    return {
        "topic": "uni_multivariable",
        "subtopic": "partial_derivatives_mixed",
        "skill": "compute_symbolic",
        "complexity": "L2_multistep",
        "problem_en": f"Compute the partial derivative $\\frac{{\\partial}}{{\\partial {wrt}}}\\left({_fmt_latex(expr)}\\right)$.",
        "problem_vi": f"Tính đạo hàm riêng $\\frac{{\\partial}}{{\\partial {wrt}}}\\left({_fmt_latex(expr)}\\right)$.",
        "latex": f"\\frac{{\\partial}}{{\\partial {wrt}}}\\left({_fmt_latex(expr)}\\right)",
        "sol_en": f"The partial derivative with respect to {wrt} is ${_fmt_latex(ans)}$.",
        "sol_vi": f"Đạo hàm riêng theo {wrt} là ${_fmt_latex(ans)}$.",
        "sympy_code": code,
        "buggy_code": buggy,
        "bug_type": "wrong_deriv_order",
        "expected_repr": repr(ans),
        "eval_mode": "expr_eq",
    }


def seed_mod_inverse(rng: random.Random) -> dict[str, Any]:
    m = rng.choice([7, 11, 13, 17, 19, 23, 29, 31, 37])
    a = rng.randint(2, m - 1)
    ans = int(sp.mod_inverse(a, m))
    code = f"import sympy as sp\nresult = sp.mod_inverse({a}, {m})"
    buggy = f"import sympy as sp\nresult = sp.gcd({a}, {m})"
    return {
        "topic": "uni_number_theory_discrete",
        "subtopic": "modular_inverse_linear_congruence",
        "skill": "compute_symbolic",
        "complexity": "L3_constrained",
        "problem_en": f"Find the modular multiplicative inverse of {a} modulo {m}.",
        "problem_vi": f"Tìm nghịch đảo modular của {a} theo modulo {m}.",
        "latex": f"{a}^{{-1}} \\pmod{{{m}}}",
        "sol_en": f"Since ${a} \\cdot {ans} \\equiv 1 \\pmod{{{m}}}$, the inverse is {ans}.",
        "sol_vi": f"Vì ${a} \\cdot {ans} \\equiv 1 \\pmod{{{m}}}$, nghịch đảo là {ans}.",
        "sympy_code": code,
        "buggy_code": buggy,
        "bug_type": "wrong_sympy_func",
        "expected_repr": str(ans),
        "eval_mode": "exact",
    }


# Weighted 60% K-12 (18% middle + 42% high) / 40% University seed schedule
SEED_GENERATORS: list[tuple[Any, int]] = [
    # K-12 Middle (~18%)
    (seed_linear_eq, 4),
    (seed_linear_ineq, 3),
    (seed_system_2x2, 3),
    (seed_quadratic, 3),
    (seed_vieta_symmetric, 2),
    (seed_poly_factor, 2),
    (seed_gcd_lcm, 1),
    # K-12 High (~42%)
    (seed_quad_ineq, 7),
    (seed_derivative, 9),
    (seed_definite_integral, 8),
    (seed_limit, 6),
    (seed_trig_identity, 6),
    (seed_log_eq, 6),
    # University (~40%)
    (seed_matrix_det, 10),
    (seed_ode_first_order, 9),
    (seed_taylor_series, 7),
    (seed_partial_deriv, 7),
    (seed_mod_inverse, 7),
]


def expand_seed_multiview(
    seed: dict[str, Any],
    group_id: str,
    rng: random.Random,
    next_id_fn: Any,
    max_views: int = 3,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if seed.get("is_identity_only"):
        for lang in (["en", "vi"] if max_views >= 2 else [rng.choice(["en", "vi"])]):
            prob = seed[f"problem_{lang}"]
            row = _base_row(next_id_fn(), group_id, lang, "sympy_prove_identity", seed, "clean_latex")
            row.update(
                {
                    "prompt": build_prompt("sympy_prove_identity", lang, {"problem": prob}),
                    "problem": prob,
                    "text_solution": seed[f"sol_{lang}"],
                    "sympy_code": seed["sympy_code"],
                    "target": seed["sympy_code"],
                    "expected_repr": seed["expected_repr"],
                    "eval_mode": "bool_eq",
                    "eval_method": "mechanical",
                    "is_valid": bool(seed["is_valid"]),
                }
            )
            rows.append(row)
        return rows

    lang = rng.choice(["en", "vi"])
    # View 1: sympy_solve
    prob = seed[f"problem_{lang}"]
    r1 = _base_row(next_id_fn(), group_id, lang, "sympy_solve", seed, "clean_latex")
    r1.update(
        {
            "prompt": build_prompt("sympy_solve", lang, {"problem": prob}),
            "problem": prob,
            "text_solution": seed[f"sol_{lang}"],
            "sympy_code": seed["sympy_code"],
            "target": seed["sympy_code"],
            "expected_repr": seed["expected_repr"],
            "eval_mode": seed["eval_mode"],
            "eval_method": "mechanical",
        }
    )
    rows.append(r1)

    if len(rows) >= max_views:
        return rows

    # View 2: sympy_latex_to_sympy (opposite lang for bilingual diversity)
    opp_lang = "vi" if lang == "en" else "en"
    r2 = _base_row(next_id_fn(), group_id, opp_lang, "sympy_latex_to_sympy", seed, "clean_latex")
    r2.update(
        {
            "prompt": build_prompt("sympy_latex_to_sympy", opp_lang, {"problem": seed["latex"]}),
            "problem": seed["latex"],
            "text_solution": seed[f"sol_{opp_lang}"],
            "sympy_code": seed["sympy_code"],
            "target": seed["sympy_code"],
            "expected_repr": seed["expected_repr"],
            "eval_mode": seed["eval_mode"],
            "eval_method": "mechanical",
        }
    )
    rows.append(r2)

    if len(rows) >= max_views:
        return rows

    # View 3: sympy_fix or sympy_verify_solution
    if "verify_ok_code" in seed and rng.random() < 0.5:
        is_valid = rng.random() < 0.5
        v_code = seed["verify_ok_code"] if is_valid else seed["verify_bad_code"]
        v_sol = seed[f"sol_{lang}"] if is_valid else seed[f"wrong_sol_{lang}"]
        r3 = _base_row(next_id_fn(), group_id, lang, "sympy_verify_solution", seed, "clean_latex")
        r3.update(
            {
                "prompt": build_prompt("sympy_verify_solution", lang, {"problem": prob, "text_solution": v_sol}),
                "problem": prob,
                "text_solution": v_sol,
                "sympy_code": v_code,
                "target": v_code,
                "expected_repr": "True" if is_valid else "False",
                "eval_mode": "bool_eq",
                "eval_method": "mechanical",
                "is_valid": is_valid,
                "error_type": "none" if is_valid else "calc_error",
            }
        )
        rows.append(r3)
    elif "buggy_code" in seed:
        r3 = _base_row(next_id_fn(), group_id, lang, "sympy_fix", seed, "clean_latex")
        r3.update(
            {
                "prompt": build_prompt("sympy_fix", lang, {"problem": prob, "buggy_code": seed["buggy_code"]}),
                "problem": prob,
                "buggy_code": seed["buggy_code"],
                "bug_type": seed.get("bug_type", "unknown"),
                "text_solution": seed[f"sol_{lang}"],
                "sympy_code": seed["sympy_code"],
                "target": seed["sympy_code"],
                "expected_repr": seed["expected_repr"],
                "eval_mode": seed["eval_mode"],
                "eval_method": "mechanical",
            }
        )
        rows.append(r3)

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target-count", type=int, default=600)
    parser.add_argument("--split", type=str, default="prog")
    parser.add_argument("--views-per-seed", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=3.0)
    parser.add_argument("--max-skeleton-repeats", type=int, default=0, help="0 disables (programmatic templates are intentionally reused)")
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--dedup-against", type=Path, nargs="*", default=[])
    args = parser.parse_args()

    rng = random.Random(args.seed)
    funcs = [f for f, _ in SEED_GENERATORS]
    weights = [w for _, w in SEED_GENERATORS]

    seen_hashes: set[str] = set()
    skel_counts: Counter[tuple[str, str, str]] = Counter()
    for p in args.dedup_against:
        if p.exists():
            for row in load_jsonl(p):
                seen_hashes.add(dedup_hash(row))

    counter = 0

    def next_id() -> str:
        nonlocal counter
        rid = f"{args.split}_{counter:05d}"
        counter += 1
        return rid

    accepted: list[dict[str, Any]] = []
    attempts = 0
    rejected = 0
    max_attempts = args.target_count * 10
    t0 = time.time()
    group_idx = 0

    while len(accepted) < args.target_count and attempts < max_attempts:
        attempts += 1
        gen_fn = rng.choices(funcs, weights=weights, k=1)[0]
        try:
            seed = gen_fn(rng)
        except Exception:  # noqa: BLE001
            rejected += 1
            continue

        group_id = f"grp_{args.split}_{group_idx:05d}"
        group_idx += 1
        views = expand_seed_multiview(seed, group_id=group_id, rng=rng, next_id_fn=next_id, max_views=args.views_per_seed)

        for row in views:
            if len(accepted) >= args.target_count:
                break
            dh = dedup_hash(row)
            if dh in seen_hashes:
                rejected += 1
                continue
            sk = (row["task_type"], row["topic"], ast_skeleton_hash(row["sympy_code"]))
            if args.max_skeleton_repeats > 0 and skel_counts[sk] >= args.max_skeleton_repeats:
                rejected += 1
                continue
            if not args.no_verify:
                res = verify_sympy_code(
                    row["sympy_code"],
                    expected_repr=row["expected_repr"],
                    eval_mode=row["eval_mode"],
                    timeout_s=args.timeout,
                    require_sympy_verify=(row["task_type"] in {"sympy_verify_solution", "sympy_prove_identity"}),
                )
                if not (res["syntax_ok"] and res["exec_ok"] and res["match"] and res["verify_anti_shortcut_ok"]):
                    rejected += 1
                    continue
                if row["task_type"] == "sympy_fix":
                    bres = verify_sympy_code(
                        row["buggy_code"],
                        expected_repr=row["expected_repr"],
                        eval_mode=row["eval_mode"],
                        timeout_s=args.timeout,
                        forbid_caret=True,
                    )
                    if bres["syntax_ok"] and bres["exec_ok"] and bres["match"] and not bres["caret_error"]:
                        rejected += 1
                        continue
            seen_hashes.add(dh)
            skel_counts[sk] += 1
            accepted.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for row in accepted:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    dt = time.time() - t0
    by_level = Counter(r["level"] for r in accepted)
    by_task = Counter(r["task_type"] for r in accepted)
    k12 = by_level["k12_middle"] + by_level["k12_high"]
    k12_pct = (100.0 * k12 / len(accepted)) if accepted else 0.0
    print(
        f"=== Programmatic Multi-View Generation ===\n"
        f"Saved:     {len(accepted)}/{args.target_count} -> {args.out} in {dt:.1f}s (rejected={rejected})\n"
        f"Levels:    {dict(sorted(by_level.items()))} (K-12={k12_pct:.1f}%)\n"
        f"Tasks:     {dict(sorted(by_task.items()))}\n"
        f"Groups:    {len(set(r['problem_group_id'] for r in accepted))}"
    )


if __name__ == "__main__":
    main()
