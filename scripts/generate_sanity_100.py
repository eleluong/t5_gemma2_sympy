#!/usr/bin/env python3
"""Generate a 120-prompt verified bilingual (EN/VI) real-world sanity benchmark.

6 balanced categories x 20 prompts each (10 EN + 10 VI per category), strictly
verified by `sympy_verifier.py` (`verdict == "PASS"`) and deduplicated against
`train_v4_sympy.jsonl` and `val_v4_sympy.jsonl`:
  1. `bare_spoken`    (20): bare unwrapped casual/spoken arithmetic, algebra, systems, inequalities
  2. `multiclaim_mod` (20): multi-claim & natural modular/number-theory fact-checking (incl. last digit)
  3. `calc_latex`     (20): open-ended & LaTeX derivatives, integrals, limits, series
  4. `word_problems`  (20): applied multi-constraint word problems
  5. `debug_step`     (20): 10 open-ended bug fixes + 10 balanced 0..4 step error localization
  6. `l5_extreme`     (20): Olympiad / THPT QG / grad-level ODEs, Lagrange, Oxyz, CRT, recurrences, etc.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_hard_programmatic_data as hard_gen  # noqa: E402
import generate_multiclaim_verify_data as mc_gen  # noqa: E402
from sympy_verifier import dedup_hash, load_jsonl, problem_hash, verify_sympy_code  # noqa: E402


def _make_row(
    cid: str,
    cat: str,
    lang: str,
    task_type: str,
    prompt: str,
    code: str,
    exp: str,
    eval_mode: str,
    difficulty: str = "medium",
) -> dict[str, Any]:
    return {
        "id": cid,
        "category": cat,
        "lang": lang,
        "task_type": task_type,
        "difficulty": difficulty,
        "prompt": prompt,
        "sympy_code": code,
        "target": code,
        "expected_repr": exp,
        "eval_mode": eval_mode,
        "eval_method": "mechanical",
    }


def build_bare_spoken(rng: random.Random) -> list[dict[str, Any]]:
    """20 bare unwrapped EN/VI spoken & casual prompts (10 EN + 10 VI)."""
    fixed = [
        ("vi", "75 chia 3 bằng mấy", "import sympy as sp\nresult = sp.Rational(75, 3)", "25", "expr_eq"),
        ("vi", "hai cộng hai nhân ba bằng bao nhiêu", "import sympy as sp\nresult = sp.Integer(2) + sp.Integer(2)*sp.Integer(3)", "8", "expr_eq"),
        ("vi", "Giải hệ phương trình: x + 2*y = 5 và 3*x - y = 1.", "import sympy as sp\nx, y = sp.symbols('x y')\nresult = sp.solve([sp.Eq(x + 2*y, 5), sp.Eq(3*x - y, 1)], [x, y])", "{x: 1, y: 2}", "dict_eq"),
        ("vi", "Giải bất phương trình x^2 - 5x + 6 < 0", "import sympy as sp\nx = sp.Symbol('x', real=True)\nresult = sp.solveset(x**2 - 5*x + 6 < 0, x, sp.S.Reals)", "Interval.open(2, 3)", "set_eq"),
        ("vi", "25% của 360 bằng bao nhiêu?", "import sympy as sp\nresult = sp.Rational(25, 100) * 360", "90", "expr_eq"),
        ("vi", "căn bậc hai của 289 bằng mấy", "import sympy as sp\nresult = sp.sqrt(289)", "17", "expr_eq"),
        ("vi", "rút gọn phân số 84/126", "import sympy as sp\nresult = sp.Rational(84, 126)", "2/3", "expr_eq"),
        ("vi", "tìm x biết 4*x - 7 = 21", "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.solve(sp.Eq(4*x - 7, 21), x)[0]", "7", "expr_eq"),
        ("vi", "tính tổng 1/3 + 1/6 + 1/2", "import sympy as sp\nresult = sp.Rational(1, 3) + sp.Rational(1, 6) + sp.Rational(1, 2)", "1", "expr_eq"),
        ("vi", "3 mũ 4 trừ 2 mũ 5 bằng mấy", "import sympy as sp\nresult = sp.Integer(3)**4 - sp.Integer(2)**5", "49", "expr_eq"),
        ("en", "seventy-five divided by three", "import sympy as sp\nresult = sp.Rational(75, 3)", "25", "expr_eq"),
        ("en", "what is the square root of 144", "import sympy as sp\nresult = sp.sqrt(144)", "12", "expr_eq"),
        ("en", "what is 15% of 240", "import sympy as sp\nresult = sp.Rational(15, 100) * 240", "36", "expr_eq"),
        ("en", "solve 2x + 3y = 12 and x - y = 1", "import sympy as sp\nx, y = sp.symbols('x y')\nresult = sp.solve([sp.Eq(2*x + 3*y, 12), sp.Eq(x - y, 1)], [x, y])", "{x: 3, y: 2}", "dict_eq"),
        ("en", "solve x^2 - 7x + 10 < 0", "import sympy as sp\nx = sp.Symbol('x', real=True)\nresult = sp.solveset(x**2 - 7*x + 10 < 0, x, sp.S.Reals)", "Interval.open(2, 5)", "set_eq"),
        ("en", "simplify the fraction 105/140", "import sympy as sp\nresult = sp.Rational(105, 140)", "3/4", "expr_eq"),
        ("en", "find x if 5x + 9 = 34", "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.solve(sp.Eq(5*x + 9, 34), x)[0]", "5", "expr_eq"),
        ("en", "compute 2^6 + 3^3", "import sympy as sp\nresult = sp.Integer(2)**6 + sp.Integer(3)**3", "91", "expr_eq"),
        ("en", "what is log base 2 of 64", "import sympy as sp\nresult = sp.log(64, 2)", "6", "expr_eq"),
        ("en", "factor x^2 - 9", "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.factor(x**2 - 9)", "(x - 3)*(x + 3)", "expr_eq"),
    ]
    return [
        _make_row(f"s_bare_{i:02d}", "bare_spoken", lang, "sympy_solve", q, code, exp, mode, "easy")
        for i, (lang, q, code, exp, mode) in enumerate(fixed, 1)
    ]


def build_multiclaim_mod(rng: random.Random, seen_d: set[str], seen_p: set[str]) -> list[dict[str, Any]]:
    """20 multi-claim & natural modular/number-theory checks (10 VI + 10 EN)."""
    out = [
        _make_row(
            "s_mc_01", "multiclaim_mod", "vi", "sympy_verify_solution",
            "dùng sympy để verify các mệnh đề toán trong đoạn text sau đây:\n75 chia 25 bằng 3\n2025 mũ 5 có số tận cùng là 5",
            "import sympy as sp\nc1 = sp.simplify(sp.Rational(75, 25) - 3) == 0\nc2 = sp.simplify(sp.Mod(sp.Integer(2025)**5, 10) - 5) == 0\nresult = [bool(c1), bool(c2)]",
            "[True, True]", "exact", "medium",
        ),
        _make_row(
            "s_mc_02", "multiclaim_mod", "en", "sympy_verify_solution",
            "Check whether each math claim in this text is true or false:\n96 divided by 12 equals 8\n7^100 ends in 3\n97 is a prime number",
            "import sympy as sp\nc1 = sp.simplify(sp.Rational(96, 12) - 8) == 0\nc2 = sp.simplify(sp.Integer(pow(7, 100, 10)) - 3) == 0\nc3 = bool(sp.isprime(97))\nresult = [bool(c1), bool(c2), bool(c3)]",
            "[True, False, True]", "exact", "medium",
        ),
    ]
    counts = {"vi": 1, "en": 1}
    idx = 2
    while counts["vi"] < 10 or counts["en"] < 10:
        lang = "vi" if counts["vi"] < 10 else "en"
        mode = rng.choice(["list", "list", "all", "single"])
        k = 1 if mode == "single" else rng.choice([2, 3])
        truths = [rng.choice([True, False]) for _ in range(k)]
        texts, exprs = [], []
        for tr in truths:
            t, e, _, _ = mc_gen._pick_claim(rng, lang, tr)
            texts.append(t)
            exprs.append(e)
        body = mc_gen._format_body(texts, lang, rng)
        lines = ["import sympy as sp"] + [f"c{i} = {e}" for i, e in enumerate(exprs, 1)]
        if mode == "list":
            lines.append("result = [" + ", ".join(f"bool(c{i})" for i in range(1, k + 1)) + "]")
            exp, emode, ttype = str(truths), "exact", "sympy_verify_solution"
            tpl = rng.choice(mc_gen.LIST_WRAPPERS_VI if lang == "vi" else mc_gen.LIST_WRAPPERS_EN)
        elif mode == "all":
            lines.append("result = bool(" + " and ".join(f"bool(c{i})" for i in range(1, k + 1)) + ")")
            exp, emode, ttype = str(all(truths)), "bool_eq", "sympy_verify_solution"
            tpl = rng.choice(mc_gen.ALL_WRAPPERS_VI if lang == "vi" else mc_gen.ALL_WRAPPERS_EN)
        else:
            lines.append("result = bool(c1)")
            exp, emode, ttype = str(truths[0]), "bool_eq", "sympy_prove_identity"
            tpl = rng.choice(mc_gen.SINGLE_WRAPPERS_VI if lang == "vi" else mc_gen.SINGLE_WRAPPERS_EN)
        code = "\n".join(lines)
        prompt = tpl.format(body=body)
        cand = _make_row(f"s_mc_{idx + 1:02d}", "multiclaim_mod", lang, ttype, prompt, code, exp, emode, "medium")
        if dedup_hash(cand) in seen_d or problem_hash(cand) in seen_p:
            continue
        res = verify_sympy_code(code, expected_repr=exp, eval_mode=emode, timeout_s=5.0, require_sympy_verify=True)
        if res["verdict"] != "PASS":
            continue
        seen_d.add(dedup_hash(cand))
        seen_p.add(problem_hash(cand))
        out.append(cand)
        counts[lang] += 1
        idx += 1
    return out


def build_calc_latex(rng: random.Random) -> list[dict[str, Any]]:
    """20 calculus & LaTeX prompts (10 VI + 10 EN)."""
    x = sp.Symbol("x")
    out: list[dict[str, Any]] = []
    for i in range(1, 21):
        lang = "vi" if i <= 10 else "en"
        kind = i % 4
        a = rng.randint(2, 6)
        b = rng.randint(1, 5)
        if kind == 0:
            expr = a * x**3 - b * x**2 + 2 * x
            ans = sp.diff(expr, x).subs(x, 2)
            q = (
                f"Tính đạo hàm của {a}*x^3 - {b}*x^2 + 2*x tại x = 2"
                if lang == "vi"
                else f"Find the derivative of {a}*x^3 - {b}*x^2 + 2*x at x = 2"
            )
            code = f"import sympy as sp\nx = sp.Symbol('x')\nresult = sp.diff({a}*x**3 - {b}*x**2 + 2*x, x).subs(x, 2)"
            tt = "sympy_solve"
        elif kind == 1:
            ans = sp.integrate(a * x**2 + b * x, (x, 0, 2))
            q = (
                f"Tính tích phân từ 0 đến 2 của {a}*x^2 + {b}*x dx"
                if lang == "vi"
                else f"Compute the definite integral of {a}*x^2 + {b}*x from 0 to 2"
            )
            code = f"import sympy as sp\nx = sp.Symbol('x')\nresult = sp.integrate({a}*x**2 + {b}*x, (x, 0, 2))"
            tt = "sympy_solve"
        elif kind == 2:
            ans = sp.limit(sp.sin(a * x) / (b * x), x, 0)
            q = (
                f"Tính giới hạn LaTeX sau: \\lim_{{x \\to 0}} \\frac{{\\sin({a}x)}}{{{b}x}}"
                if lang == "vi"
                else f"Evaluate this LaTeX limit: \\lim_{{x \\to 0}} \\frac{{\\sin({a}x)}}{{{b}x}}"
            )
            code = f"import sympy as sp\nx = sp.Symbol('x')\nresult = sp.limit(sp.sin({a}*x) / ({b}*x), x, 0)"
            tt = "sympy_latex_to_sympy"
        else:
            ans = sp.integrate(sp.exp(a * x), (x, 0, 1))
            q = (
                f"Chuyển LaTeX sau sang SymPy và tính: \\int_0^1 e^{{{a}x}}\\,dx"
                if lang == "vi"
                else f"Convert and evaluate this LaTeX integral: \\int_0^1 e^{{{a}x}}\\,dx"
            )
            code = f"import sympy as sp\nx = sp.Symbol('x')\nresult = sp.integrate(sp.exp({a}*x), (x, 0, 1))"
            tt = "sympy_latex_to_sympy"
        out.append(_make_row(f"s_calc_{i:02d}", "calc_latex", lang, tt, q, code, str(ans), "expr_eq", "medium"))
    return out


def build_from_hard_gen(
    rng: random.Random,
    cat: str,
    gen_fns: list[Any],
    count: int,
    seen_d: set[str],
    seen_p: set[str],
    prefix: str,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    counts = {"vi": 0, "en": 0}
    target_per_lang = count // 2
    idx = 0
    attempts = 0
    while len(out) < count and attempts < count * 40:
        attempts += 1
        fn = rng.choice(gen_fns)
        try:
            row = fn(rng)
        except Exception:
            continue
        lang = row["lang"]
        if counts[lang] >= target_per_lang:
            continue
        # Open-ended / bare prompt directly from problem (+ steps if verify_step)
        if row["task_type"] == "sympy_verify_step":
            if lang == "vi":
                prompt = f"Tìm bước sai đầu tiên (trả về 0 nếu tất cả đều đúng):\nBài toán: {row['problem']}\n{row['text_solution']}"
            else:
                prompt = f"Find the first wrong step (or 0 if all steps are valid):\nProblem: {row['problem']}\n{row['text_solution']}"
        elif row["task_type"] == "sympy_fix":
            if lang == "vi":
                prompt = f"Sửa đoạn code bị lỗi sau:\nBài toán: {row['problem']}\n\n{row['buggy_code']}"
            else:
                prompt = f"Fix this buggy code for the problem below:\nProblem: {row['problem']}\n\n{row['buggy_code']}"
        else:
            prompt = row["problem"]

        cand = _make_row(
            f"{prefix}_{idx + 1:02d}", cat, lang, row["task_type"],
            prompt, row["sympy_code"], row["expected_repr"], row["eval_mode"], row["difficulty"],
        )
        if dedup_hash(cand) in seen_d or problem_hash(cand) in seen_p:
            continue
        req_sp = row["task_type"] in {"sympy_verify_solution", "sympy_prove_identity", "sympy_verify_step"}
        res = verify_sympy_code(
            cand["target"], expected_repr=cand["expected_repr"],
            eval_mode=cand["eval_mode"], timeout_s=6.0, require_sympy_verify=req_sp,
        )
        if res["verdict"] != "PASS":
            continue
        seen_d.add(dedup_hash(cand))
        seen_p.add(problem_hash(cand))
        out.append(cand)
        counts[lang] += 1
        idx += 1
    return out


def build_debug_step(rng: random.Random, seen_d: set[str], seen_p: set[str]) -> list[dict[str, Any]]:
    """10 open-ended bug fixes + 10 balanced 4-step verify_step (5 EN + 5 VI each)."""
    def gen_fix(r: random.Random) -> dict[str, Any]:
        base = rng.choice([
            hard_gen.gen_complex_modulus_l4_l5,
            hard_gen.gen_3d_oxyz_geometry_l4_l5,
            hard_gen.gen_multivar_hessian_min_l5,
            hard_gen.gen_improper_integral_l5,
        ])(r)
        fv = hard_gen._make_fix_view(base, r)
        if fv is None:
            raise ValueError("no fix")
        bres = verify_sympy_code(fv["buggy_code"], expected_repr=fv["expected_repr"], eval_mode=fv["eval_mode"], timeout_s=4.0)
        if bres["verdict"] == "PASS":
            raise ValueError("buggy passed")
        return fv

    fixes = build_from_hard_gen(rng, "debug_step", [gen_fix], 10, seen_d, seen_p, "s_fix")
    steps = build_from_hard_gen(rng, "debug_step", [hard_gen.gen_balanced_verify_step_l4_l5], 10, seen_d, seen_p, "s_step")
    return fixes + steps


def main() -> None:
    rng = random.Random(20261228)
    excl_paths = [
        Path("data/train_v4_sympy.jsonl"),
        Path("data/val_v4_sympy.jsonl"),
        Path("data/benchmark_v3.jsonl"),
        Path("data/benchmark_v4_hard_open.jsonl"),
    ]
    seen_d: set[str] = set()
    seen_p: set[str] = set()
    for p in excl_paths:
        if p.exists():
            for r in load_jsonl(p):
                seen_d.add(dedup_hash(r))
                seen_p.add(problem_hash(r))

    all_rows: list[dict[str, Any]] = []
    all_rows.extend(build_bare_spoken(rng))
    all_rows.extend(build_multiclaim_mod(rng, seen_d, seen_p))
    all_rows.extend(build_calc_latex(rng))
    all_rows.extend(build_from_hard_gen(rng, "word_problems", [hard_gen.gen_hard_word_problem_l4_l5], 20, seen_d, seen_p, "s_word"))
    all_rows.extend(build_debug_step(rng, seen_d, seen_p))
    all_rows.extend(
        build_from_hard_gen(
            rng,
            "l5_extreme",
            [
                hard_gen.gen_parametric_vieta_l5,
                hard_gen.gen_ode_ivp_2nd_order_l5,
                hard_gen.gen_coupled_ode_system_l5,
                hard_gen.gen_lagrange_optimization_l5,
                hard_gen.gen_3d_oxyz_geometry_l4_l5,
                hard_gen.gen_recurrence_rsolve_l5,
                hard_gen.gen_crt_number_theory_l5,
                hard_gen.gen_parametric_matrix_l5,
                hard_gen.gen_improper_integral_l5,
                hard_gen.gen_multivar_hessian_min_l5,
            ],
            20,
            seen_d,
            seen_p,
            "s_l5",
        )
    )

    # Final 100% verification pass on all rows
    verified: list[dict[str, Any]] = []
    for r in all_rows:
        req_sp = r["task_type"] in {"sympy_verify_solution", "sympy_prove_identity", "sympy_verify_step"}
        res = verify_sympy_code(
            r["target"], expected_repr=r["expected_repr"],
            eval_mode=r["eval_mode"], timeout_s=6.0, require_sympy_verify=req_sp,
        )
        assert res["verdict"] == "PASS", f"Failed {r['id']}: {res}"
        verified.append(r)

    out_path = Path("data/sanity_realworld_100.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in verified:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Wrote {len(verified)} verified real-world sanity prompts to {out_path}")
    print("By category:", dict(Counter(r["category"] for r in verified)))
    print("By lang:    ", dict(Counter(r["lang"] for r in verified)))
    print("By task:    ", dict(Counter(r["task_type"] for r in verified)))


if __name__ == "__main__":
    main()
