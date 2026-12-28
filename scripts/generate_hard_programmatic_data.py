#!/usr/bin/env python3
"""Programmatic generator for L4_synthesis & L5_extreme bilingual (EN/VI) SymPy-only data.

Covers 14 deep multi-stage symbolic families across starved/hard topics and weak tasks:
- Parametric Vieta + discriminant + integer/domain filtering
- 2nd-order non-homogeneous ODE IVPs & coupled 2x2 linear ODE systems
- Constrained optimization via Lagrange multipliers
- 3D analytic geometry (Oxyz: skew lines, point-plane projection, tetrahedron volume)
- Linear recurrence relations (`sp.rsolve`)
- Modular systems (`crt`) & linear Diophantine counting
- Complex numbers & modulus/locus optimization
- Parametric 3x3 matrix singularity & matrix polynomial traces
- Improper & parametric definite integrals
- Multivariable critical points & Hessian extrema
- Multi-constraint word problems (`sympy_word_problem`)
- Balanced 4-step error localization (`sympy_verify_step`, labels 0..4)
- Tricky symbolic identities & counterexamples (`sympy_prove_identity`, True/False)
- Multi-view expansions (`sympy_verify_solution`, `sympy_fix`, `sympy_latex_to_sympy`)

Every emitted row is mechanically verified via `sympy_verifier.py` (`verdict == "PASS"`),
strictly deduplicated against exclusion splits, and rendered with diverse N-templates.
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
from prompts import sample_diverse_prompt  # noqa: E402
from sympy_verifier import (  # noqa: E402
    dedup_hash,
    load_jsonl,
    problem_hash,
    verify_sympy_code,
)


def _fmt_num(v: Any) -> str:
    return str(v)


# ---------------------------------------------------------------------------
# 14 Hard / Extreme Generators -> each returns a base dict or full task row
# ---------------------------------------------------------------------------

def gen_parametric_vieta_l5(rng: random.Random) -> dict[str, Any]:
    """Find integer values of m in [-B, B] with 2 distinct positive roots & Vieta bound."""
    a = rng.choice([1, 2])
    k1 = rng.choice([-2, -1, 1, 2])
    k2 = rng.randint(1, 5)
    c1 = rng.choice([1, 2])
    c2 = rng.randint(-4, 4)
    bound = rng.randint(6, 12)
    target_sum_sq = rng.randint(10, 45)
    lang = rng.choice(["en", "vi"])

    m = sp.Symbol("m", integer=True)
    b_expr = k1 * m - k2
    c_expr = c1 * m + c2
    disc = sp.expand(b_expr**2 - 4 * a * c_expr)
    s_roots = -b_expr / sp.Integer(a)
    p_roots = c_expr / sp.Integer(a)
    sum_sq = sp.expand(s_roots**2 - 2 * p_roots)

    valid_ms = [
        int(mv)
        for mv in range(-bound, bound + 1)
        if disc.subs(m, mv) > 0
        and s_roots.subs(m, mv) > 0
        and p_roots.subs(m, mv) > 0
        and sum_sq.subs(m, mv) <= target_sum_sq
    ]
    if not valid_ms:
        valid_ms = []

    b_str = str(b_expr)
    c_str = str(c_expr)
    if lang == "en":
        prob = (
            f"Find the number of integer values of parameter m in [{-bound}, {bound}] such that "
            f"the quadratic equation {a}*x^2 + ({b_str})*x + ({c_str}) = 0 has two distinct positive "
            f"real roots x1, x2 satisfying x1^2 + x2^2 <= {target_sum_sq}."
        )
    else:
        prob = (
            f"Tìm số giá trị nguyên của tham số m thuộc đoạn [{-bound}, {bound}] để phương trình bậc hai "
            f"{a}*x^2 + ({b_str})*x + ({c_str}) = 0 có hai nghiệm thực dương phân biệt x1, x2 thỏa mãn "
            f"x1^2 + x2^2 <= {target_sum_sq}."
        )

    code = (
        "import sympy as sp\n"
        "m = sp.Symbol('m', integer=True)\n"
        f"a = sp.Integer({a})\n"
        f"b = {b_str}\n"
        f"c = {c_str}\n"
        "disc = sp.expand(b**2 - 4*a*c)\n"
        "s_roots = -b / a\n"
        "p_roots = c / a\n"
        "sum_sq = sp.expand(s_roots**2 - 2*p_roots)\n"
        f"valid = [mv for mv in range({-bound}, {bound + 1}) "
        f"if disc.subs(m, mv) > 0 and s_roots.subs(m, mv) > 0 and p_roots.subs(m, mv) > 0 and sum_sq.subs(m, mv) <= {target_sum_sq}]\n"
        "result = sp.Integer(len(valid))"
    )
    return {
        "lang": lang,
        "task_type": "sympy_solve",
        "category": "quadratic_equation",
        "difficulty": "extreme",
        "level": "k12_high",
        "topic": "k12_quadratics_vieta",
        "subtopic": "parametric_vieta_integer_count",
        "skill": "parametric_reasoning",
        "complexity": "L5_extreme",
        "notation_style": "vi_thpt_exam_style" if lang == "vi" else "sat_ap_exam_style",
        "problem": prob,
        "sympy_code": code,
        "expected_repr": str(len(valid_ms)),
        "eval_mode": "expr_eq",
    }


def gen_ode_ivp_2nd_order_l5(rng: random.Random) -> dict[str, Any]:
    """2nd-order non-homogeneous ODE with IVP, evaluated at x = x1."""
    r1 = rng.choice([-3, -2, -1, 1, 2])
    r2 = rng.choice([-2, -1, 1, 2, 3])
    while r2 == r1:
        r2 = rng.choice([-3, -2, -1, 1, 2, 3])
    p = -(r1 + r2)
    q = r1 * r2
    rhs_type = rng.choice(["exp", "poly", "trig"])
    y0 = rng.randint(-3, 4)
    yp0 = rng.randint(-3, 4)
    eval_x = rng.choice([1, 2])
    lang = rng.choice(["en", "vi"])

    x = sp.Symbol("x")
    y = sp.Function("y")
    if rhs_type == "exp":
        k = rng.choice([-2, -1, 1, 2, 3])
        while k in (r1, r2):
            k += 1
        c = rng.choice([-3, -2, 1, 2, 3, 4])
        rhs_py = f"{c}*sp.exp({k}*x)"
        rhs_txt = f"{c}*e^({k}*x)"
        rhs_sym = c * sp.exp(k * x)
    elif rhs_type == "poly":
        c1 = rng.choice([-2, -1, 1, 2, 3])
        c0 = rng.randint(-4, 4)
        rhs_py = f"{c1}*x + ({c0})"
        rhs_txt = f"{c1}*x + ({c0})"
        rhs_sym = c1 * x + c0
    else:
        c = rng.choice([1, 2, 3])
        w = rng.choice([1, 2])
        rhs_py = f"{c}*sp.cos({w}*x)"
        rhs_txt = f"{c}*cos({w}*x)"
        rhs_sym = c * sp.cos(w * x)

    ode_expr = sp.Eq(sp.diff(y(x), x, 2) + p * sp.diff(y(x), x) + q * y(x), rhs_sym)
    sol = sp.dsolve(ode_expr, y(x), ics={y(0): y0, y(x).diff(x).subs(x, 0): yp0})
    ans = sp.simplify(sol.rhs.subs(x, eval_x))

    if lang == "en":
        prob = (
            f"Solve the initial value problem y'' + ({p})*y' + ({q})*y = {rhs_txt} "
            f"with y(0) = {y0}, y'(0) = {yp0}, and compute the exact value y({eval_x})."
        )
    else:
        prob = (
            f"Giải bài toán giá trị ban đầu y'' + ({p})*y' + ({q})*y = {rhs_txt} "
            f"với y(0) = {y0}, y'(0) = {yp0}, và tính giá trị chính xác y({eval_x})."
        )

    code = (
        "import sympy as sp\n"
        "x = sp.Symbol('x')\n"
        "y = sp.Function('y')\n"
        f"ode = sp.Eq(sp.diff(y(x), x, 2) + ({p})*sp.diff(y(x), x) + ({q})*y(x), {rhs_py})\n"
        f"sol = sp.dsolve(ode, y(x), ics={{y(0): {y0}, y(x).diff(x).subs(x, 0): {yp0}}})\n"
        f"result = sp.simplify(sol.rhs.subs(x, {eval_x}))"
    )
    return {
        "lang": lang,
        "task_type": "sympy_solve",
        "category": "ode",
        "difficulty": "extreme",
        "level": "university",
        "topic": "uni_ode",
        "subtopic": "second_order_nonhomogeneous_ivp",
        "skill": "compute_symbolic",
        "complexity": "L5_extreme",
        "notation_style": "plain_ascii",
        "problem": prob,
        "sympy_code": code,
        "expected_repr": str(ans),
        "eval_mode": "expr_eq",
    }


def gen_coupled_ode_system_l5(rng: random.Random) -> dict[str, Any]:
    """Coupled 2x2 linear ODE system via matrix exponential."""
    lam1 = rng.choice([-2, -1, 1, 2])
    lam2 = rng.choice([-3, -1, 1, 3])
    while lam2 == lam1:
        lam2 = rng.choice([-3, -2, 1, 2, 3])
    # Construct diagonalizable integer matrix A = P diag(lam1, lam2) P^-1 with det(P)=1
    p11, p12 = 1, rng.choice([-1, 1])
    p21, p22 = rng.choice([0, 1]), 1
    if p11 * p22 - p12 * p21 != 1:
        p11, p12, p21, p22 = 1, 1, 0, 1
    P = sp.Matrix([[p11, p12], [p21, p22]])
    A = P * sp.diag(lam1, lam2) * P.inv()
    a, b, c, d = int(A[0, 0]), int(A[0, 1]), int(A[1, 0]), int(A[1, 1])
    x0, y0 = rng.randint(-3, 4), rng.randint(-3, 4)
    t_eval = rng.choice([1, 2])
    lang = rng.choice(["en", "vi"])

    t = sp.Symbol("t")
    vec = (A * t).exp() * sp.Matrix([x0, y0])
    ans = sp.simplify(vec[0].subs(t, t_eval) + vec[1].subs(t, t_eval))

    if lang == "en":
        prob = (
            f"Consider the coupled linear ODE system x'(t) = ({a})*x + ({b})*y, "
            f"y'(t) = ({c})*x + ({d})*y with x(0) = {x0}, y(0) = {y0}. "
            f"Find the exact value of x({t_eval}) + y({t_eval})."
        )
    else:
        prob = (
            f"Xét hệ phương trình vi phân tuyến tính x'(t) = ({a})*x + ({b})*y, "
            f"y'(t) = ({c})*x + ({d})*y với x(0) = {x0}, y(0) = {y0}. "
            f"Tính giá trị chính xác của x({t_eval}) + y({t_eval})."
        )

    code = (
        "import sympy as sp\n"
        "t = sp.Symbol('t')\n"
        f"A = sp.Matrix([[{a}, {b}], [{c}, {d}]])\n"
        f"v0 = sp.Matrix([{x0}, {y0}])\n"
        "sol = (A * t).exp() * v0\n"
        f"result = sp.simplify((sol[0] + sol[1]).subs(t, {t_eval}))"
    )
    return {
        "lang": lang,
        "task_type": "sympy_solve",
        "category": "ode",
        "difficulty": "extreme",
        "level": "university",
        "topic": "uni_ode",
        "subtopic": "coupled_linear_ode_system",
        "skill": "compute_symbolic",
        "complexity": "L5_extreme",
        "notation_style": "clean_latex",
        "problem": prob,
        "sympy_code": code,
        "expected_repr": str(ans),
        "eval_mode": "expr_eq",
    }


def gen_lagrange_optimization_l5(rng: random.Random) -> dict[str, Any]:
    """Maximize/minimize linear objective a*x + b*y on ellipse c1*x^2 + c2*y^2 = R."""
    a = rng.choice([-5, -3, -2, 2, 3, 4, 5])
    b = rng.choice([-5, -4, -2, 2, 3, 5])
    c1 = rng.choice([1, 2, 4])
    c2 = rng.choice([1, 3, 4])
    R = rng.choice([4, 9, 12, 16, 25])
    want_max = rng.choice([True, False])
    lang = rng.choice(["en", "vi"])

    x, y, lam = sp.symbols("x y lam", real=True)
    f = a * x + b * y
    g = c1 * x**2 + c2 * y**2 - R
    L = f - lam * g
    sols = sp.solve([sp.diff(L, x), sp.diff(L, y), g], [x, y, lam], dict=True)
    vals = [sp.simplify(f.subs(s)) for s in sols]
    ans = max(vals) if want_max else min(vals)

    op_en = "maximum" if want_max else "minimum"
    op_vi = "lớn nhất" if want_max else "nhỏ nhất"
    fn_name = "max" if want_max else "min"
    if lang == "en":
        prob = (
            f"Using Lagrange multipliers, find the exact {op_en} value of "
            f"f(x, y) = ({a})*x + ({b})*y subject to the constraint {c1}*x^2 + {c2}*y^2 = {R}."
        )
    else:
        prob = (
            f"Dùng nhân tử Lagrange, tìm giá trị {op_vi} chính xác của "
            f"f(x, y) = ({a})*x + ({b})*y với điều kiện {c1}*x^2 + {c2}*y^2 = {R}."
        )

    code = (
        "import sympy as sp\n"
        "x, y, lam = sp.symbols('x y lam', real=True)\n"
        f"f = ({a})*x + ({b})*y\n"
        f"g = {c1}*x**2 + {c2}*y**2 - {R}\n"
        "L = f - lam * g\n"
        "sols = sp.solve([sp.diff(L, x), sp.diff(L, y), g], [x, y, lam], dict=True)\n"
        "vals = [sp.simplify(f.subs(s)) for s in sols]\n"
        f"result = {fn_name}(vals)"
    )
    return {
        "lang": lang,
        "task_type": "sympy_solve",
        "category": "derivative",
        "difficulty": "extreme",
        "level": "university",
        "topic": "uni_multivariable",
        "subtopic": "lagrange_multipliers_optimization",
        "skill": "enforce_domain_constraints",
        "complexity": "L5_extreme",
        "notation_style": "plain_ascii",
        "problem": prob,
        "sympy_code": code,
        "expected_repr": str(ans),
        "eval_mode": "expr_eq",
    }


def gen_3d_oxyz_geometry_l4_l5(rng: random.Random) -> dict[str, Any]:
    """3D Oxyz: distance between two skew lines OR tetrahedron volume."""
    mode = rng.choice(["skew_lines", "tetra_volume", "point_plane_proj"])
    lang = rng.choice(["en", "vi"])

    if mode == "skew_lines":
        p1 = [rng.randint(-3, 3) for _ in range(3)]
        p2 = [rng.randint(-3, 3) for _ in range(3)]
        d1 = [rng.choice([-2, -1, 1, 2]), rng.randint(-2, 2), rng.randint(-2, 2)]
        d2 = [rng.randint(-2, 2), rng.choice([-2, -1, 1, 2]), rng.randint(-2, 2)]
        v1 = sp.Matrix(d1)
        v2 = sp.Matrix(d2)
        n = v1.cross(v2)
        if n.norm() == 0:
            d2 = [d1[1], -d1[0], 1]
            v2 = sp.Matrix(d2)
            n = v1.cross(v2)
        ans = sp.simplify(sp.Abs((sp.Matrix(p2) - sp.Matrix(p1)).dot(n)) / n.norm())
        if lang == "en":
            prob = (
                f"In 3D space Oxyz, line d1 passes through A{tuple(p1)} with direction vector u1 = {tuple(d1)}, "
                f"and line d2 passes through B{tuple(p2)} with direction vector u2 = {tuple(d2)}. "
                f"Compute the exact distance between d1 and d2."
            )
        else:
            prob = (
                f"Trong không gian Oxyz, đường thẳng d1 đi qua A{tuple(p1)} có vectơ chỉ phương u1 = {tuple(d1)}, "
                f"đường thẳng d2 đi qua B{tuple(p2)} có vectơ chỉ phương u2 = {tuple(d2)}. "
                f"Tính khoảng cách chính xác giữa hai đường thẳng d1 và d2."
            )
        code = (
            "import sympy as sp\n"
            f"A = sp.Matrix({p1})\n"
            f"B = sp.Matrix({p2})\n"
            f"u1 = sp.Matrix({d1})\n"
            f"u2 = sp.Matrix({d2})\n"
            "n = u1.cross(u2)\n"
            "result = sp.simplify(sp.Abs((B - A).dot(n)) / n.norm())"
        )
        comp = "L5_extreme"
        diff = "extreme"
    elif mode == "tetra_volume":
        pts = [[rng.randint(-4, 4) for _ in range(3)] for _ in range(4)]
        A, B, C, D = [sp.Matrix(p) for p in pts]
        vol = sp.Abs((B - A).dot((C - A).cross(D - A))) / sp.Integer(6)
        if vol == 0:
            pts[3][2] += 3
            D = sp.Matrix(pts[3])
            vol = sp.Abs((B - A).dot((C - A).cross(D - A))) / sp.Integer(6)
        ans = sp.simplify(vol)
        if lang == "en":
            prob = (
                f"In 3D coordinate space Oxyz, find the exact volume of tetrahedron ABCD with vertices "
                f"A{tuple(pts[0])}, B{tuple(pts[1])}, C{tuple(pts[2])}, D{tuple(pts[3])}."
            )
        else:
            prob = (
                f"Trong không gian Oxyz, tính thể tích chính xác của tứ diện ABCD có các đỉnh "
                f"A{tuple(pts[0])}, B{tuple(pts[1])}, C{tuple(pts[2])}, D{tuple(pts[3])}."
            )
        code = (
            "import sympy as sp\n"
            f"A = sp.Matrix({pts[0]})\n"
            f"B = sp.Matrix({pts[1]})\n"
            f"C = sp.Matrix({pts[2]})\n"
            f"D = sp.Matrix({pts[3]})\n"
            "result = sp.simplify(sp.Abs((B - A).dot((C - A).cross(D - A))) / sp.Integer(6))"
        )
        comp = "L4_synthesis"
        diff = "hard"
    else:
        p0 = [rng.randint(-4, 4) for _ in range(3)]
        nvec = [rng.choice([-2, -1, 1, 2]), rng.choice([-2, -1, 1, 2]), rng.choice([-2, -1, 1, 2])]
        d_const = rng.randint(-6, 6)
        P = sp.Matrix(p0)
        nv = sp.Matrix(nvec)
        t_val = -(nv.dot(P) + d_const) / nv.dot(nv)
        H = P + t_val * nv
        ans = sp.simplify(H[0] + H[1] + H[2])
        if lang == "en":
            prob = (
                f"In Oxyz, let H(x0, y0, z0) be the orthogonal projection of point M{tuple(p0)} "
                f"onto the plane ({nvec[0]})*x + ({nvec[1]})*y + ({nvec[2]})*z + ({d_const}) = 0. "
                f"Compute x0 + y0 + z0."
            )
        else:
            prob = (
                f"Trong không gian Oxyz, gọi H(x0, y0, z0) là hình chiếu vuông góc của điểm M{tuple(p0)} "
                f"lên mặt phẳng ({nvec[0]})*x + ({nvec[1]})*y + ({nvec[2]})*z + ({d_const}) = 0. "
                f"Tính tổng x0 + y0 + z0."
            )
        code = (
            "import sympy as sp\n"
            f"M = sp.Matrix({p0})\n"
            f"n = sp.Matrix({nvec})\n"
            f"d = sp.Integer({d_const})\n"
            "t = -(n.dot(M) + d) / n.dot(n)\n"
            "H = M + t * n\n"
            "result = sp.simplify(H[0] + H[1] + H[2])"
        )
        comp = "L4_synthesis"
        diff = "hard"

    return {
        "lang": lang,
        "task_type": "sympy_solve",
        "category": "matrix",
        "difficulty": diff,
        "level": "k12_high",
        "topic": "k12_analytic_geom_2d_3d",
        "subtopic": f"oxyz_{mode}",
        "skill": "geometric_algebraization",
        "complexity": comp,
        "notation_style": "vi_thpt_exam_style" if lang == "vi" else "plain_ascii",
        "problem": prob,
        "sympy_code": code,
        "expected_repr": str(ans),
        "eval_mode": "expr_eq",
    }


def gen_recurrence_rsolve_l5(rng: random.Random) -> dict[str, Any]:
    """2nd-order linear recurrence solved with sp.rsolve, evaluated at n = N."""
    r1 = rng.choice([-2, 1, 2, 3])
    r2 = rng.choice([-1, 1, 2, 3, 4])
    while r2 == r1:
        r2 = rng.choice([-2, -1, 1, 2, 3, 4])
    p = -(r1 + r2)
    q = r1 * r2
    a0 = rng.randint(1, 5)
    a1 = rng.randint(-3, 7)
    N = rng.randint(6, 12)
    lang = rng.choice(["en", "vi"])

    n = sp.Symbol("n", integer=True, nonnegative=True)
    y = sp.Function("y")
    closed = sp.rsolve(y(n + 2) + p * y(n + 1) + q * y(n), y(n), {y(0): a0, y(1): a1})
    ans = sp.simplify(closed.subs(n, N))

    if lang == "en":
        prob = (
            f"A sequence satisfies a_{{n+2}} + ({p})*a_{{n+1}} + ({q})*a_n = 0 for n >= 0, "
            f"with a_0 = {a0} and a_1 = {a1}. Find the exact value of a_{N}."
        )
    else:
        prob = (
            f"Cho dãy số (a_n) thỏa mãn a_{{n+2}} + ({p})*a_{{n+1}} + ({q})*a_n = 0 với n >= 0, "
            f"và a_0 = {a0}, a_1 = {a1}. Tìm giá trị chính xác của a_{N}."
        )

    code = (
        "import sympy as sp\n"
        "n = sp.Symbol('n', integer=True, nonnegative=True)\n"
        "y = sp.Function('y')\n"
        f"closed = sp.rsolve(y(n + 2) + ({p})*y(n + 1) + ({q})*y(n), y(n), {{y(0): {a0}, y(1): {a1}}})\n"
        f"result = sp.simplify(closed.subs(n, {N}))"
    )
    return {
        "lang": lang,
        "task_type": "sympy_solve",
        "category": "series_expansion",
        "difficulty": "extreme",
        "level": "university",
        "topic": "k12_sequences",
        "subtopic": "linear_recurrence_rsolve",
        "skill": "compute_symbolic",
        "complexity": "L5_extreme",
        "notation_style": "clean_latex",
        "problem": prob,
        "sympy_code": code,
        "expected_repr": str(ans),
        "eval_mode": "expr_eq",
    }


def gen_crt_number_theory_l5(rng: random.Random) -> dict[str, Any]:
    """Chinese Remainder Theorem with 3 pairwise coprime moduli + lower bound."""
    mods = rng.sample([3, 5, 7, 11, 13], 3)
    rems = [rng.randint(1, m - 1) for m in mods]
    min_val = rng.choice([100, 200, 500, 1000])
    lang = rng.choice(["en", "vi"])

    from sympy.ntheory.modular import crt

    x0, M = crt(mods, rems)
    x_ans = int(x0)
    while x_ans < min_val:
        x_ans += int(M)

    if lang == "en":
        prob = (
            f"Find the smallest integer x >= {min_val} satisfying the system of congruences: "
            f"x ≡ {rems[0]} (mod {mods[0]}), x ≡ {rems[1]} (mod {mods[1]}), and x ≡ {rems[2]} (mod {mods[2]})."
        )
    else:
        prob = (
            f"Tìm số nguyên nhỏ nhất x >= {min_val} thỏa mãn hệ đồng dư: "
            f"x ≡ {rems[0]} (mod {mods[0]}), x ≡ {rems[1]} (mod {mods[1]}), và x ≡ {rems[2]} (mod {mods[2]})."
        )

    code = (
        "import sympy as sp\n"
        "from sympy.ntheory.modular import crt\n"
        f"x0, M = crt({mods}, {rems})\n"
        "x = int(x0)\n"
        f"while x < {min_val}:\n"
        "    x += int(M)\n"
        "result = sp.Integer(x)"
    )
    return {
        "lang": lang,
        "task_type": "sympy_solve",
        "category": "number_theory",
        "difficulty": "extreme",
        "level": "university",
        "topic": "uni_number_theory_discrete",
        "subtopic": "chinese_remainder_constrained",
        "skill": "enforce_domain_constraints",
        "complexity": "L5_extreme",
        "notation_style": "unicode_math",
        "problem": prob,
        "sympy_code": code,
        "expected_repr": str(x_ans),
        "eval_mode": "expr_eq",
    }


def gen_complex_modulus_l4_l5(rng: random.Random) -> dict[str, Any]:
    """Complex locus: given |z - z1| = R, find max/min of |z - z2|."""
    a1, b1 = rng.randint(-5, 5), rng.randint(-5, 5)
    a2, b2 = rng.randint(-5, 5), rng.randint(-5, 5)
    while (a1, b1) == (a2, b2):
        a2 += 2
    R = rng.randint(1, 6)
    want_max = rng.choice([True, False])
    lang = rng.choice(["en", "vi"])

    z1 = sp.Integer(a1) + sp.Integer(b1) * sp.I
    z2 = sp.Integer(a2) + sp.Integer(b2) * sp.I
    dist = sp.Abs(z1 - z2)
    ans = sp.simplify(dist + R) if want_max else sp.simplify(sp.Abs(dist - R))

    op_en = "maximum" if want_max else "minimum"
    op_vi = "lớn nhất" if want_max else "nhỏ nhất"
    z1_s = str(z1).replace("*I", "i").replace("I", "i")
    z2_s = str(z2).replace("*I", "i").replace("I", "i")
    if lang == "en":
        prob = (
            f"Let z be a complex number satisfying |z - ({z1_s})| = {R}. "
            f"Find the exact {op_en} value of |z - ({z2_s})|."
        )
    else:
        prob = (
            f"Cho số phức z thỏa mãn |z - ({z1_s})| = {R}. "
            f"Tìm giá trị {op_vi} chính xác của |z - ({z2_s})|."
        )

    expr_py = f"dist + sp.Integer({R})" if want_max else f"sp.Abs(dist - sp.Integer({R}))"
    code = (
        "import sympy as sp\n"
        f"z1 = sp.Integer({a1}) + sp.Integer({b1})*sp.I\n"
        f"z2 = sp.Integer({a2}) + sp.Integer({b2})*sp.I\n"
        "dist = sp.Abs(z1 - z2)\n"
        f"result = sp.simplify({expr_py})"
    )
    return {
        "lang": lang,
        "task_type": "sympy_solve",
        "category": "algebra_manipulation",
        "difficulty": "hard",
        "level": "k12_high",
        "topic": "k12_complex_numbers",
        "subtopic": "complex_circle_modulus_extrema",
        "skill": "geometric_algebraization",
        "complexity": "L4_synthesis",
        "notation_style": "vi_thpt_exam_style" if lang == "vi" else "plain_ascii",
        "problem": prob,
        "sympy_code": code,
        "expected_repr": str(ans),
        "eval_mode": "expr_eq",
    }


def gen_parametric_matrix_l5(rng: random.Random) -> dict[str, Any]:
    """Find all values of m making a 3x3 parametric matrix singular, or trace(A^3 + c*A)."""
    mode = rng.choice(["singular_m", "matrix_poly_trace"])
    lang = rng.choice(["en", "vi"])

    if mode == "singular_m":
        a11, a12, a13 = rng.randint(-2, 3), rng.randint(-2, 3), rng.randint(-2, 3)
        a21, a23 = rng.randint(-2, 3), rng.randint(-2, 3)
        a31, a32 = rng.randint(-2, 3), rng.randint(-2, 3)
        m = sp.Symbol("m")
        M = sp.Matrix([[m + a11, a12, a13], [a21, m, a23], [a31, a32, m - a11]])
        sols = sp.solve(sp.Eq(M.det(), 0), m)
        ans = sp.simplify(sum(sols))
        if lang == "en":
            prob = (
                f"Consider the 3x3 matrix A(m) = [[m + ({a11}), {a12}, {a13}], "
                f"[{a21}, m, {a23}], [{a31}, {a32}, m - ({a11})]]. "
                f"Find the sum of all complex values of m (counted with multiplicity) for which A(m) is singular."
            )
        else:
            prob = (
                f"Xét ma trận 3x3 A(m) = [[m + ({a11}), {a12}, {a13}], "
                f"[{a21}, m, {a23}], [{a31}, {a32}, m - ({a11})]]. "
                f"Tính tổng tất cả các giá trị phức của m (kể cả bội) để ma trận A(m) suy biến (det(A) = 0)."
            )
        code = (
            "import sympy as sp\n"
            "m = sp.Symbol('m')\n"
            f"A = sp.Matrix([[m + ({a11}), {a12}, {a13}], [{a21}, m, {a23}], [{a31}, {a32}, m - ({a11})]])\n"
            "poly = sp.Poly(A.det(), m)\n"
            "roots_dict = sp.roots(poly)\n"
            "result = sp.simplify(sum(r * mult for r, mult in roots_dict.items()))"
        )
    else:
        vals = [[rng.randint(-2, 3) for _ in range(3)] for _ in range(3)]
        c_val = rng.choice([-3, -2, 1, 2, 3])
        k_pow = rng.choice([2, 3])
        A = sp.Matrix(vals)
        ans = sp.simplify((A**k_pow + c_val * A).trace())
        if lang == "en":
            prob = f"Given the 3x3 matrix A = {vals}, compute the trace of A^{k_pow} + ({c_val})*A."
        else:
            prob = f"Cho ma trận 3x3 A = {vals}, hãy tính vết (trace) của ma trận A^{k_pow} + ({c_val})*A."
        code = (
            "import sympy as sp\n"
            f"A = sp.Matrix({vals})\n"
            f"B = A**{k_pow} + ({c_val})*A\n"
            "result = sp.simplify(B.trace())"
        )

    return {
        "lang": lang,
        "task_type": "sympy_solve",
        "category": "matrix",
        "difficulty": "extreme",
        "level": "university",
        "topic": "uni_linear_algebra",
        "subtopic": f"parametric_matrix_{mode}",
        "skill": "parametric_reasoning",
        "complexity": "L5_extreme",
        "notation_style": "plain_ascii",
        "problem": prob,
        "sympy_code": code,
        "expected_repr": str(ans),
        "eval_mode": "expr_eq",
    }


def gen_improper_integral_l5(rng: random.Random) -> dict[str, Any]:
    """Improper integral int_0^oo x^k * exp(-a*x) dx or int_0^oo 1/(x^2 + a^2)^2 dx."""
    mode = rng.choice(["gamma_exp", "rational_inf"])
    lang = rng.choice(["en", "vi"])
    x = sp.Symbol("x", real=True, positive=True)

    if mode == "gamma_exp":
        k = rng.randint(2, 5)
        a = rng.randint(2, 6)
        c = rng.choice([1, 2, 3])
        ans = sp.simplify(sp.integrate(c * x**k * sp.exp(-a * x), (x, 0, sp.oo)))
        if lang == "en":
            prob = f"Evaluate the improper integral ∫_0^∞ {c}*x^{k}*e^(-{a}*x) dx."
        else:
            prob = f"Tính tích phân suy rộng ∫_0^∞ {c}*x^{k}*e^(-{a}*x) dx."
        code = (
            "import sympy as sp\n"
            "x = sp.Symbol('x', real=True, positive=True)\n"
            f"result = sp.simplify(sp.integrate({c}*x**{k}*sp.exp(-{a}*x), (x, 0, sp.oo)))"
        )
    else:
        a = rng.randint(1, 5)
        c = rng.choice([1, 2, 4])
        ans = sp.simplify(sp.integrate(c / (x**2 + a**2) ** 2, (x, 0, sp.oo)))
        if lang == "en":
            prob = f"Evaluate the improper integral ∫_0^∞ {c} / (x^2 + {a**2})^2 dx."
        else:
            prob = f"Tính tích phân suy rộng ∫_0^∞ {c} / (x^2 + {a**2})^2 dx."
        code = (
            "import sympy as sp\n"
            "x = sp.Symbol('x', real=True, positive=True)\n"
            f"result = sp.simplify(sp.integrate({c} / (x**2 + {a**2})**2, (x, 0, sp.oo)))"
        )

    return {
        "lang": lang,
        "task_type": "sympy_solve",
        "category": "definite_integral",
        "difficulty": "extreme",
        "level": "university",
        "topic": "k12_integrals_applications",
        "subtopic": f"improper_integral_{mode}",
        "skill": "compute_symbolic",
        "complexity": "L5_extreme",
        "notation_style": "unicode_math",
        "problem": prob,
        "sympy_code": code,
        "expected_repr": str(ans),
        "eval_mode": "expr_eq",
    }


def gen_multivar_hessian_min_l5(rng: random.Random) -> dict[str, Any]:
    """Find global minimum of strictly convex quadratic form f(x, y)."""
    a = rng.randint(2, 5)
    c = rng.randint(2, 5)
    b = rng.choice([-2, -1, 1, 2])
    while 4 * a * c - b**2 <= 0:
        c += 1
    d = rng.randint(-6, 6)
    e = rng.randint(-6, 6)
    f0 = rng.randint(-5, 5)
    lang = rng.choice(["en", "vi"])

    x, y = sp.symbols("x y", real=True)
    expr = a * x**2 + b * x * y + c * y**2 + d * x + e * y + f0
    sol = sp.solve([sp.diff(expr, x), sp.diff(expr, y)], [x, y])
    ans = sp.simplify(expr.subs(sol))

    if lang == "en":
        prob = (
            f"Find the exact global minimum value of f(x, y) = {a}*x^2 + ({b})*x*y + {c}*y^2 "
            f"+ ({d})*x + ({e})*y + ({f0}) over all real numbers x, y."
        )
    else:
        prob = (
            f"Tìm giá trị nhỏ nhất toàn cục chính xác của hàm số f(x, y) = {a}*x^2 + ({b})*x*y + {c}*y^2 "
            f"+ ({d})*x + ({e})*y + ({f0}) trên R^2."
        )

    code = (
        "import sympy as sp\n"
        "x, y = sp.symbols('x y', real=True)\n"
        f"f = {a}*x**2 + ({b})*x*y + {c}*y**2 + ({d})*x + ({e})*y + ({f0})\n"
        "crit = sp.solve([sp.diff(f, x), sp.diff(f, y)], [x, y])\n"
        "result = sp.simplify(f.subs(crit))"
    )
    return {
        "lang": lang,
        "task_type": "sympy_solve",
        "category": "derivative",
        "difficulty": "extreme",
        "level": "university",
        "topic": "uni_multivariable",
        "subtopic": "convex_quadratic_global_min",
        "skill": "compute_symbolic",
        "complexity": "L5_extreme",
        "notation_style": "plain_ascii",
        "problem": prob,
        "sympy_code": code,
        "expected_repr": str(ans),
        "eval_mode": "expr_eq",
    }


def gen_hard_word_problem_l4_l5(rng: random.Random) -> dict[str, Any]:
    """Multi-constraint applied word problems (positive domain filtering, optimization, rates)."""
    mode = rng.choice(["box_volume_opt", "two_pipes_delay", "rect_fence_cost", "kinematics_catchup"])
    lang = rng.choice(["en", "vi"])

    if mode == "box_volume_opt":
        A = rng.choice([12, 18, 24, 30, 36])
        x = sp.Symbol("x", real=True, positive=True)
        V = x * (A - 2 * x) ** 2
        crit = [c for c in sp.solve(sp.diff(V, x), x) if c > 0 and c < sp.Rational(A, 2)]
        ans = sp.simplify(V.subs(x, crit[0]))
        if lang == "en":
            prob = (
                f"An open-top box is formed by cutting equal squares of side x from the four corners of a "
                f"{A} cm by {A} cm square sheet of cardboard and folding up the sides. "
                f"Find the exact maximum possible volume of the box (in cm^3)."
            )
        else:
            prob = (
                f"Từ một tấm bìa hình vuông cạnh {A} cm, người ta cắt bốn hình vuông bằng nhau cạnh x ở bốn góc "
                f"rồi gấp lại thành một chiếc hộp không nắp. Tính thể tích lớn nhất có thể của chiếc hộp (cm^3)."
            )
        code = (
            "import sympy as sp\n"
            "x = sp.Symbol('x', real=True, positive=True)\n"
            f"V = x * ({A} - 2*x)**2\n"
            f"crits = [c for c in sp.solve(sp.diff(V, x), x) if c > 0 and c < sp.Rational({A}, 2)]\n"
            "result = sp.simplify(V.subs(x, crits[0]))"
        )
        topic = "k12_functions_calculus"
        cat = "derivative"
    elif mode == "two_pipes_delay":
        t1 = rng.randint(4, 10)
        t2 = rng.randint(5, 12)
        delay = rng.randint(1, min(3, t1 - 1))
        t = sp.Symbol("t", real=True, positive=True)
        eq = sp.Eq(sp.Rational(delay, t1) + t * (sp.Rational(1, t1) + sp.Rational(1, t2)), 1)
        t_after = sp.solve(eq, t)[0]
        ans = sp.simplify(delay + t_after)
        if lang == "en":
            prob = (
                f"Pipe A alone can fill a tank in {t1} hours, and Pipe B alone can fill it in {t2} hours. "
                f"Pipe A is opened first for {delay} hours, after which Pipe B is also opened until the tank is full. "
                f"What is the total time (in hours) required to fill the tank?"
            )
        else:
            prob = (
                f"Vòi A chảy một mình đầy bể trong {t1} giờ, vòi B chảy một mình đầy bể trong {t2} giờ. "
                f"Người ta mở vòi A chảy trước {delay} giờ, sau đó mở thêm vòi B cùng chảy cho đến khi đầy bể. "
                f"Hỏi tổng thời gian để bể đầy là bao nhiêu giờ?"
            )
        code = (
            "import sympy as sp\n"
            "t = sp.Symbol('t', real=True, positive=True)\n"
            f"eq = sp.Eq(sp.Rational({delay}, {t1}) + t * (sp.Rational(1, {t1}) + sp.Rational(1, {t2})), 1)\n"
            "t_both = sp.solve(eq, t)[0]\n"
            f"result = sp.simplify(sp.Integer({delay}) + t_both)"
        )
        topic = "k12_equations_inequalities"
        cat = "linear_equation"
    elif mode == "rect_fence_cost":
        area = rng.choice([200, 300, 450, 600, 800])
        c_front = rng.choice([10, 12, 15, 20])
        c_side = rng.choice([4, 5, 6, 8])
        x = sp.Symbol("x", real=True, positive=True)
        cost = (c_front + c_side) * x + 2 * c_side * (sp.Integer(area) / x)
        crit = [c for c in sp.solve(sp.diff(cost, x), x) if c > 0][0]
        ans = sp.simplify(cost.subs(x, crit))
        if lang == "en":
            prob = (
                f"A rectangular garden must have an area of {area} m^2. The front fence costs ${c_front}/m, "
                f"while the back and two side fences cost ${c_side}/m. Find the exact minimum total fencing cost."
            )
        else:
            prob = (
                f"Một khu vườn hình chữ nhật cần có diện tích {area} m^2. Chi phí làm hàng rào mặt trước là {c_front} nghìn/m, "
                f"còn mặt sau và hai mặt bên có chi phí {c_side} nghìn/m. Tìm tổng chi phí làm hàng rào nhỏ nhất (nghìn đồng)."
            )
        code = (
            "import sympy as sp\n"
            "x = sp.Symbol('x', real=True, positive=True)\n"
            f"y = sp.Integer({area}) / x\n"
            f"cost = ({c_front} + {c_side})*x + 2*{c_side}*y\n"
            "x_opt = [c for c in sp.solve(sp.diff(cost, x), x) if c > 0][0]\n"
            "result = sp.simplify(cost.subs(x, x_opt))"
        )
        topic = "k12_functions_calculus"
        cat = "derivative"
    else:
        v0 = rng.randint(10, 25)
        a_acc = rng.choice([2, 4, 6])
        head = rng.randint(20, 80)
        t = sp.Symbol("t", real=True, positive=True)
        eq = sp.Eq(sp.Rational(1, 2) * a_acc * t**2, head + v0 * t)
        sols = [s for s in sp.solve(eq, t) if s > 0]
        ans = sp.simplify(sols[0])
        if lang == "en":
            prob = (
                f"Car A starts from rest with constant acceleration {a_acc} m/s^2 to catch Car B, "
                f"which is {head} m ahead moving at a constant velocity of {v0} m/s in the same direction. "
                f"Find the exact time t > 0 (in seconds) when Car A catches Car B."
            )
        else:
            prob = (
                f"Xe A khởi hành từ trạng thái nghỉ với gia tốc không đổi {a_acc} m/s^2 để đuổi theo xe B "
                f"đang ở phía trước {head} m và chuyển động đều với vận tốc {v0} m/s cùng chiều. "
                f"Tìm thời gian chính xác t > 0 (giây) để xe A đuổi kịp xe B."
            )
        code = (
            "import sympy as sp\n"
            "t = sp.Symbol('t', real=True, positive=True)\n"
            f"eq = sp.Eq(sp.Rational(1, 2)*{a_acc}*t**2, {head} + {v0}*t)\n"
            "sols = [s for s in sp.solve(eq, t) if s > 0]\n"
            "result = sp.simplify(sols[0])"
        )
        topic = "k12_quadratics_vieta"
        cat = "quadratic_equation"

    return {
        "lang": lang,
        "task_type": "sympy_word_problem",
        "category": cat,
        "difficulty": "extreme" if mode in ("box_volume_opt", "rect_fence_cost") else "hard",
        "level": "k12_high",
        "topic": topic,
        "subtopic": f"word_{mode}",
        "skill": "model_word_problem",
        "complexity": "L5_extreme" if mode in ("box_volume_opt", "rect_fence_cost") else "L4_synthesis",
        "notation_style": "casual_student_phrasing",
        "problem": prob,
        "sympy_code": code,
        "expected_repr": str(ans),
        "eval_mode": "expr_eq",
    }


def gen_balanced_verify_step_l4_l5(rng: random.Random) -> dict[str, Any]:
    """4-step derivations with BALANCED labels {0, 1, 2, 3, 4} and genuine sequential SymPy checks."""
    wrong_step = rng.choice([0, 1, 2, 3, 4])
    lang = rng.choice(["en", "vi"])
    a = rng.randint(2, 5)
    b = rng.randint(1, 5)
    c = rng.randint(1, 4)
    x0 = rng.randint(1, 3)

    x = sp.Symbol("x")
    f_expr = a * x**3 - b * x**2 + c * x + 1
    df_true = sp.diff(f_expr, x)
    d2f_true = sp.diff(df_true, x)
    slope_true = df_true.subs(x, x0)
    val_true = f_expr.subs(x, x0)
    tan_true = sp.expand(slope_true * (x - x0) + val_true)

    # Inject a specific error ONLY at wrong_step (1..4); subsequent steps use true or drifted values
    s1_expr = df_true + (a * x if wrong_step == 1 else 0)
    s2_val = val_true + (2 if wrong_step == 2 else 0)
    s3_val = slope_true + (-3 if wrong_step == 3 else 0)
    s4_expr = tan_true + (5 if wrong_step == 4 else 0)

    if lang == "en":
        prob = f"Find the equation of the tangent line y = L(x) to f(x) = {f_expr} at x = {x0}."
        steps_txt = (
            f"Step 1: Compute the derivative f'(x) = {s1_expr}.\n"
            f"Step 2: Evaluate f({x0}) = {s2_val}.\n"
            f"Step 3: Evaluate the slope f'({x0}) = {s3_val}.\n"
            f"Step 4: Form the tangent line y = {s4_expr}."
        )
    else:
        prob = f"Tìm phương trình tiếp tuyến y = L(x) của đồ thị hàm số f(x) = {f_expr} tại x = {x0}."
        steps_txt = (
            f"Bước 1: Tính đạo hàm f'(x) = {s1_expr}.\n"
            f"Bước 2: Tính giá trị f({x0}) = {s2_val}.\n"
            f"Bước 3: Tính hệ số góc f'({x0}) = {s3_val}.\n"
            f"Bước 4: Viết phương trình tiếp tuyến y = {s4_expr}."
        )

    code = (
        "import sympy as sp\n"
        "x = sp.Symbol('x')\n"
        f"f = {f_expr}\n"
        f"x0 = sp.Integer({x0})\n"
        "df = sp.diff(f, x)\n"
        "ok1 = sp.simplify(df - (" + str(s1_expr) + ")) == 0\n"
        "ok2 = sp.simplify(f.subs(x, x0) - (" + str(s2_val) + ")) == 0\n"
        "ok3 = sp.simplify(df.subs(x, x0) - (" + str(s3_val) + ")) == 0\n"
        "tan_true = sp.expand(df.subs(x, x0)*(x - x0) + f.subs(x, x0))\n"
        "ok4 = sp.simplify(tan_true - (" + str(s4_expr) + ")) == 0\n"
        "checks = [ok1, ok2, ok3, ok4]\n"
        "result = next((i + 1 for i, ok in enumerate(checks) if not ok), 0)"
    )

    return {
        "lang": lang,
        "task_type": "sympy_verify_step",
        "category": "derivative",
        "difficulty": "hard",
        "level": "k12_high",
        "topic": "k12_functions_calculus",
        "subtopic": "tangent_line_4step_audit",
        "skill": "localize_step_error",
        "complexity": "L4_synthesis",
        "notation_style": "plain_ascii",
        "problem": prob,
        "text_solution": steps_txt,
        "sympy_code": code,
        "expected_repr": str(wrong_step),
        "eval_mode": "exact",
    }


def gen_tricky_identity_l4_l5(rng: random.Random) -> dict[str, Any]:
    """Balanced True/False nontrivial identities across trig, hyperbolic, matrix, and algebra."""
    is_true = rng.choice([True, False])
    mode = rng.choice(["trig", "hyperbolic", "poly_sum", "matrix_det"])
    lang = rng.choice(["en", "vi"])

    if mode == "trig":
        k = rng.choice([2, 3, 4])
        if is_true:
            lhs_s, rhs_s = f"sin({k}*x)^2 + cos({k}*x)^2 - 1", "0"
            lhs_py, rhs_py = f"sp.sin({k}*x)**2 + sp.cos({k}*x)**2 - 1", "0"
        else:
            lhs_s, rhs_s = f"sin({k}*x) + cos({k}*x)", f"sin({k + 1}*x)"
            lhs_py, rhs_py = f"sp.sin({k}*x) + sp.cos({k}*x)", f"sp.sin({k + 1}*x)"
        claim_en = f"For all real x, {lhs_s} = {rhs_s}."
        claim_vi = f"Với mọi số thực x, {lhs_s} = {rhs_s}."
        code = (
            "import sympy as sp\n"
            "x = sp.Symbol('x', real=True)\n"
            f"diff_expr = sp.trigsimp(({lhs_py}) - ({rhs_py}))\n"
            "result = bool(diff_expr == 0)"
        )
        topic = "k12_trigonometry"
    elif mode == "hyperbolic":
        k = rng.choice([1, 2, 3])
        if is_true:
            lhs_s, rhs_s = f"cosh({k}*x)^2 - sinh({k}*x)^2", "1"
            lhs_py, rhs_py = f"sp.cosh({k}*x)**2 - sp.sinh({k}*x)**2", "1"
        else:
            lhs_s, rhs_s = f"cosh({k}*x)^2 + sinh({k}*x)^2", "1"
            lhs_py, rhs_py = f"sp.cosh({k}*x)**2 + sp.sinh({k}*x)**2", "1"
        claim_en = f"For all real x, {lhs_s} = {rhs_s}."
        claim_vi = f"Với mọi số thực x, {lhs_s} = {rhs_s}."
        code = (
            "import sympy as sp\n"
            "x = sp.Symbol('x', real=True)\n"
            f"diff_expr = sp.simplify(({lhs_py}) - ({rhs_py}))\n"
            "result = bool(diff_expr == 0)"
        )
        topic = "k12_exp_log"
    elif mode == "poly_sum":
        n_lim = rng.randint(4, 9)
        if is_true:
            claim_en = f"The finite sum Σ_{{k=1}}^{{{n_lim}}} k^3 equals ({n_lim}*({n_lim}+1)/2)^2."
            claim_vi = f"Tổng hữu hạn Σ_{{k=1}}^{{{n_lim}}} k^3 bằng ({n_lim}*({n_lim}+1)/2)^2."
            rhs_py = f"(sp.Integer({n_lim})*({n_lim} + 1) / sp.Integer(2))**2"
        else:
            claim_en = f"The finite sum Σ_{{k=1}}^{{{n_lim}}} k^3 equals ({n_lim}*({n_lim}+1)/2)^2 + {n_lim}."
            claim_vi = f"Tổng hữu hạn Σ_{{k=1}}^{{{n_lim}}} k^3 bằng ({n_lim}*({n_lim}+1)/2)^2 + {n_lim}."
            rhs_py = f"(sp.Integer({n_lim})*({n_lim} + 1) / sp.Integer(2))**2 + sp.Integer({n_lim})"
        code = (
            "import sympy as sp\n"
            "k = sp.Symbol('k', integer=True)\n"
            f"lhs = sp.summation(k**3, (k, 1, {n_lim}))\n"
            f"rhs = {rhs_py}\n"
            "result = bool(sp.simplify(lhs - rhs) == 0)"
        )
        topic = "uni_series"
    else:
        a = rng.randint(1, 3)
        b = rng.randint(1, 3)
        if is_true:
            claim_en = f"For A = [[{a}, 1], [0, {b}]] and B = [[1, {b}], [{a}, 2]], det(A*B) = det(A)*det(B)."
            claim_vi = f"Với A = [[{a}, 1], [0, {b}]] và B = [[1, {b}], [{a}, 2]], ta có det(A*B) = det(A)*det(B)."
            check_py = "sp.simplify((A*B).det() - A.det()*B.det()) == 0"
        else:
            claim_en = f"For A = [[{a}, 1], [0, {b}]] and B = [[1, {b}], [{a}, 2]], (A + B)^2 = A^2 + 2*A*B + B^2."
            claim_vi = f"Với A = [[{a}, 1], [0, {b}]] và B = [[1, {b}], [{a}, 2]], ta có (A + B)^2 = A^2 + 2*A*B + B^2."
            check_py = "((A + B)**2 - (A**2 + 2*A*B + B**2)) == sp.zeros(2, 2)"
        code = (
            "import sympy as sp\n"
            f"A = sp.Matrix([[{a}, 1], [0, {b}]])\n"
            f"B = sp.Matrix([[1, {b}], [{a}, 2]])\n"
            f"result = bool({check_py})"
        )
        topic = "uni_linear_algebra"

    return {
        "lang": lang,
        "task_type": "sympy_prove_identity",
        "category": "algebra_manipulation",
        "difficulty": "hard",
        "level": "university" if topic.startswith("uni_") else "k12_high",
        "topic": topic,
        "subtopic": f"identity_{mode}",
        "skill": "prove_or_counterexample",
        "complexity": "L4_synthesis",
        "notation_style": "unicode_math",
        "problem": claim_en if lang == "en" else claim_vi,
        "sympy_code": code,
        "expected_repr": str(is_true),
        "eval_mode": "bool_eq",
    }


def _mutate_for_fix(code: str, rng: random.Random) -> str | None:
    """Create a realistic buggy SymPy snippet (syntax/runtime/math bug) that fails verification."""
    mutations = [
        lambda s: s.replace("sp.simplify(", "simplify("),  # NameError
        lambda s: s.replace("sp.Integer(", "Integer("),    # NameError
        lambda s: s.replace("**2", "**3", 1),              # Math wrong
        lambda s: s.replace(" + ", " - ", 1),              # Sign flip
        lambda s: s.replace("import sympy as sp\n", ""),   # Missing import
        lambda s: s.replace("result = ", "ans = "),        # Missing result var
    ]
    rng.shuffle(mutations)
    for fn in mutations:
        buggy = fn(code)
        if buggy != code:
            return buggy
    return None


def _make_verify_solution_view(base: dict[str, Any], rng: random.Random) -> dict[str, Any] | None:
    """Create a sympy_verify_solution view (50% True, 50% False) from a solve row."""
    if base["task_type"] not in {"sympy_solve", "sympy_word_problem"}:
        return None
    is_true = rng.choice([True, False])
    exp_str = base["expected_repr"]
    try:
        exp_sym = sp.sympify(exp_str)
    except Exception:
        return None
    proposed = exp_sym if is_true else sp.simplify(exp_sym + rng.choice([1, -1, 2]))
    if not is_true and sp.simplify(proposed - exp_sym) == 0:
        proposed = exp_sym + 3

    lang = base["lang"]
    if lang == "en":
        sol_txt = f"After solving symbolically, the final answer is {proposed}."
    else:
        sol_txt = f"Sau khi biến đổi và giải, kết quả cuối cùng là {proposed}."

    # Append symbolic equivalence check onto base code
    inner_lines = []
    for ln in base["sympy_code"].splitlines():
        if ln.strip().startswith("result ="):
            inner_lines.append(ln.replace("result =", "computed =", 1))
        else:
            inner_lines.append(ln)
    inner_lines.append(f"proposed = sp.sympify({repr(str(proposed))})")
    inner_lines.append("result = bool(sp.simplify(computed - proposed) == 0)")
    vcode = "\n".join(inner_lines)

    row = dict(base)
    row["task_type"] = "sympy_verify_solution"
    row["skill"] = "verify_and_audit"
    row["text_solution"] = sol_txt
    row["sympy_code"] = vcode
    row["expected_repr"] = str(is_true)
    row["eval_mode"] = "bool_eq"
    return row


def _make_fix_view(base: dict[str, Any], rng: random.Random) -> dict[str, Any] | None:
    if base["task_type"] not in {"sympy_solve", "sympy_word_problem"}:
        return None
    buggy = _mutate_for_fix(base["sympy_code"], rng)
    if not buggy:
        return None
    row = dict(base)
    row["task_type"] = "sympy_fix"
    row["skill"] = "debug_sympy_code"
    row["buggy_code"] = buggy
    return row


HARD_GENERATORS = [
    (gen_parametric_vieta_l5, 14),
    (gen_ode_ivp_2nd_order_l5, 10),
    (gen_coupled_ode_system_l5, 8),
    (gen_lagrange_optimization_l5, 10),
    (gen_3d_oxyz_geometry_l4_l5, 12),
    (gen_recurrence_rsolve_l5, 8),
    (gen_crt_number_theory_l5, 8),
    (gen_complex_modulus_l4_l5, 8),
    (gen_parametric_matrix_l5, 10),
    (gen_improper_integral_l5, 8),
    (gen_multivar_hessian_min_l5, 8),
    (gen_hard_word_problem_l4_l5, 16),
    (gen_balanced_verify_step_l4_l5, 16),
    (gen_tricky_identity_l4_l5, 14),
]


def _pick_generator(rng: random.Random):
    fns = [f for f, _ in HARD_GENERATORS]
    wts = [w for _, w in HARD_GENERATORS]
    return rng.choices(fns, weights=wts, k=1)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/v4_hard_prog.jsonl"))
    parser.add_argument("--target-count", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--timeout", type=float, default=6.0)
    parser.add_argument(
        "--dedup-against",
        type=Path,
        nargs="*",
        default=[
            Path("data/train_v3.jsonl"),
            Path("data/val_v3.jsonl"),
            Path("data/benchmark_v3.jsonl"),
        ],
    )
    args = parser.parse_args()

    rng = random.Random(args.seed)
    seen_dedup: set[str] = set()
    seen_prob: set[str] = set()
    for p in args.dedup_against:
        if p.exists():
            for r in load_jsonl(p):
                seen_dedup.add(dedup_hash(r))
                seen_prob.add(problem_hash(r))

    accepted: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    gid = 0
    rid = 0
    attempts = 0
    max_attempts = args.target_count * 8
    t0 = time.time()

    while len(accepted) < args.target_count and attempts < max_attempts:
        attempts += 1
        gen_fn = _pick_generator(rng)
        try:
            base = gen_fn(rng)
        except Exception:
            stats["gen_error"] += 1
            continue

        gid += 1
        group_id = f"grp_v4_hard_{gid:05d}"

        # Build candidate views (always base + optional verify_solution / fix view)
        views = [base]
        if base["task_type"] in {"sympy_solve", "sympy_word_problem"}:
            if rng.random() < 0.35:
                vv = _make_verify_solution_view(base, rng)
                if vv:
                    views.append(vv)
            if rng.random() < 0.35:
                fv = _make_fix_view(base, rng)
                if fv:
                    views.append(fv)

        for row in views:
            if len(accepted) >= args.target_count:
                break
            row["problem_group_id"] = group_id
            row["target"] = row["sympy_code"]
            row["eval_method"] = "mechanical"

            prompt_txt, pstyle = sample_diverse_prompt(
                row["task_type"], row["lang"], row, rng=rng,
                structured_prob=0.40, headerless_prob=0.30,
            )
            row["prompt"] = prompt_txt
            row["prompt_style"] = pstyle

            dh = dedup_hash(row)
            if dh in seen_dedup:
                stats["dup"] += 1
                continue

            req_sp = row["task_type"] in {"sympy_verify_solution", "sympy_prove_identity", "sympy_verify_step"}
            vres = verify_sympy_code(
                row["sympy_code"],
                expected_repr=row["expected_repr"],
                eval_mode=row["eval_mode"],
                timeout_s=args.timeout,
                require_sympy_verify=req_sp,
                forbid_caret=True,
            )
            if vres["verdict"] != "PASS":
                stats[f"fail_{row['task_type']}"] += 1
                continue

            if row["task_type"] == "sympy_fix" and row.get("buggy_code"):
                bres = verify_sympy_code(
                    row["buggy_code"],
                    expected_repr=row["expected_repr"],
                    eval_mode=row["eval_mode"],
                    timeout_s=args.timeout,
                    forbid_caret=True,
                )
                if bres["verdict"] == "PASS":
                    stats["buggy_passed"] += 1
                    continue

            rid += 1
            row["id"] = f"v4_hard_prog_{rid:05d}"
            seen_dedup.add(dh)
            seen_prob.add(problem_hash(row))
            accepted.append(row)
            stats["accepted"] += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in accepted:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    dt = time.time() - t0
    print(f"Wrote {len(accepted)} verified L4/L5 rows to {args.out} in {dt:.1f}s")
    print("Stats:", dict(stats))
    print("By task:", dict(Counter(r["task_type"] for r in accepted)))
    print("By complexity:", dict(Counter(r["complexity"] for r in accepted)))
    print("By topic:", dict(Counter(r["topic"] for r in accepted)))
    print("By prompt_style:", dict(Counter(r["prompt_style"] for r in accepted)))


if __name__ == "__main__":
    main()
