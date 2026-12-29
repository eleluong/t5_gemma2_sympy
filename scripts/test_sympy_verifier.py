#!/usr/bin/env python3
"""Unit tests for hardened scripts/sympy_verifier.py (false negatives, false positives, and DPO verdicts)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sympy_verifier import verify_sympy_code  # noqa: E402


def assert_pass(name: str, code: str, expected_repr: str, eval_mode: str = "expr_eq", **kwargs) -> None:
    res = verify_sympy_code(code, expected_repr=expected_repr, eval_mode=eval_mode, **kwargs)
    assert res["match"] and res["verdict"] == "PASS", f"[{name}] expected PASS, got: {res}"


def assert_fail(name: str, code: str, expected_repr: str, eval_mode: str = "expr_eq", expected_verdict: str = "DEFINITE_FAIL", **kwargs) -> None:
    res = verify_sympy_code(code, expected_repr=expected_repr, eval_mode=eval_mode, **kwargs)
    assert (not res["match"]) and res["verdict"] == expected_verdict, (
        f"[{name}] expected {expected_verdict} (match=False), got: {res}"
    )


def run_all() -> None:
    # 1. Container equivalence: symbol-keyed dict vs ordered tuple (real bug: train_03122)
    assert_pass(
        "dict_vs_tuple_ordered",
        "import sympy as sp\nu, v = sp.symbols('u v')\nresult = {u: -sp.Rational(2, 5), v: sp.Rational(34, 5)}",
        "(sp.Rational(-2, 5), sp.Rational(34, 5))",
        eval_mode="exact",
    )
    assert_fail(
        "exact_bool_must_not_match_int_1",
        "import sympy as sp\nresult = True",
        "1",
        eval_mode="exact",
        expected_verdict="DEFINITE_FAIL",
    )
    # Must NOT match if order is swapped!
    assert_fail(
        "dict_vs_tuple_wrong_order",
        "import sympy as sp\nu, v = sp.symbols('u v')\nresult = {u: sp.Rational(34, 5), v: -sp.Rational(2, 5)}",
        "(-Rational(2, 5), Rational(34, 5))",
        expected_verdict="AMBIGUOUS",
    )

    # 2. Container equivalence: list of 2-tuples (exact) vs value-keyed dict (float) (real bug: train_02031)
    assert_pass(
        "list_of_tuples_vs_value_dict_with_float",
        "import sympy as sp\nresult = [(-sp.Rational(1,2) + sp.sqrt(57)/2, -sp.Rational(7,2) + sp.sqrt(57)/2), "
        "(-sp.sqrt(57)/2 - sp.Rational(1,2), -sp.sqrt(57)/2 - sp.Rational(7,2))]",
        "{-0.5 + sqrt(57)/2: -3.5 + sqrt(57)/2, -sqrt(57)/2 - 0.5: -sqrt(57)/2 - 3.5}",
    )

    # 3. FiniteSet vs list under expr_eq, and sp.Tuple vs Python tuple
    assert_pass(
        "finiteset_vs_list",
        "import sympy as sp\nresult = sp.FiniteSet(2, -3)",
        "[-3, 2]",
        eval_mode="expr_eq",
    )
    assert_pass(
        "linsolve_finiteset_tuple_vs_tuple",
        "import sympy as sp\nx, y = sp.symbols('x y')\nresult = sp.linsolve([x + y - 3, x - y - 1], (x, y))",
        "(2, 1)",
        eval_mode="expr_eq",
    )
    assert_pass(
        "list_of_dicts_vs_list_of_tuples",
        "import sympy as sp\nx, y = sp.symbols('x y')\nresult = [{x: 1, y: 2}, {x: -1, y: -2}]",
        "[(-1, -2), (1, 2)]",
        eval_mode="expr_eq",
    )

    # 4. Symbol assumptions mismatch (real=True / positive=True vs plain Symbol)
    assert_pass(
        "symbol_assumptions_strip",
        "import sympy as sp\nx = sp.Symbol('x', positive=True)\nresult = x**2 + 3*x",
        "x**2 + 3*x",
    )

    # 5. Namespace isolation: model defining E, I, S, x must NOT corrupt expected_repr
    assert_pass(
        "namespace_isolation_E_I",
        "import sympy as sp\nE = 999\nI = 123\nx = 42\nresult = sp.E**2 + sp.I",
        "E**2 + I",
    )
    assert_fail(
        "namespace_isolation_wrong_value",
        "import sympy as sp\nE = 5\nresult = E",
        "E",
        expected_verdict="DEFINITE_FAIL",
    )

    # 6. Numeric float vs exact constant & multi-point symbolic probing
    assert_pass(
        "float_vs_exact_constant",
        "import sympy as sp\nresult = sp.sqrt(2) + sp.Rational(1, 3)",
        "1.7475468957064283",
    )
    assert_pass(
        "trig_log_equiv_probing",
        "import sympy as sp\nx = sp.Symbol('x', positive=True)\nresult = sp.log(x**2) - sp.log(x)",
        "log(x)",
    )
    assert_fail(
        "wrong_symbolic_expr",
        "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.sin(x)**2 - sp.cos(x)**2",
        "1",
        expected_verdict="DEFINITE_FAIL",
    )

    # 7. ODE constant reparameterization
    assert_pass(
        "ode_constant_scale",
        "import sympy as sp\nt, C1 = sp.symbols('t C1')\nresult = 3*C1*sp.exp(-2*t/17)",
        "C1*exp(-2*t/17)",
        eval_mode="ode_eq",
    )
    assert_pass(
        "ode_constant_swap",
        "import sympy as sp\nx, C1, C2 = sp.symbols('x C1 C2')\nresult = C2*sp.exp(x) + C1*sp.exp(-x)",
        "C1*exp(x) + C2*exp(-x)",
        eval_mode="ode_eq",
    )
    assert_fail(
        "ode_wrong_exponent",
        "import sympy as sp\nt, C1 = sp.symbols('t C1')\nresult = C1*sp.exp(-t/17)",
        "C1*exp(-2*t/17)",
        eval_mode="ode_eq",
        expected_verdict="DEFINITE_FAIL",
    )

    # 8. Anti-shortcut dataflow check on verify_solution
    assert_fail(
        "anti_shortcut_dummy_sympy_call",
        "import sympy as sp\nx = sp.Symbol('x')\n_ = sp.simplify(x)\nresult = (1 == 1)",
        "True",
        eval_mode="bool_eq",
        require_sympy_verify=True,
        expected_verdict="DEFINITE_FAIL",
    )
    assert_pass(
        "anti_shortcut_legit_branch",
        "import sympy as sp\nx = sp.Symbol('x')\nsol = sp.solve(x - 2, x)\nif 2 in sol:\n    result = True\nelse:\n    result = False",
        "True",
        eval_mode="bool_eq",
        require_sympy_verify=True,
    )
    assert_pass(
        "anti_shortcut_legit_verify_step_loop",
        "import sympy as sp\nx = sp.Symbol('x')\nsteps = [x + 1, x + 2]\nresult = 0\nfor i in range(1, len(steps)):\n    if sp.simplify(steps[i] - steps[i-1]) != 0:\n        result = i\n        break",
        "1",
        eval_mode="exact",
        require_sympy_verify=True,
    )

    # 9. Hygiene flag forbid_float_div
    assert_fail(
        "forbid_float_div_strict",
        "import sympy as sp\nresult = 1/2",
        "Rational(1, 2)",
        forbid_float_div=True,
        expected_verdict="DEFINITE_FAIL",
    )

    # 10. 3-way verdict: AMBIGUOUS vs DEFINITE_FAIL
    assert_fail(
        "ambiguous_custom_dict_vs_scalar",
        "import sympy as sp\nresult = {'rank': 1, 'null_space': []}",
        "1",
        expected_verdict="AMBIGUOUS",
    )
    assert_fail(
        "definite_fail_scalar_mismatch",
        "import sympy as sp\nresult = 31",
        "93",
        expected_verdict="DEFINITE_FAIL",
    )
    assert_fail(
        "definite_fail_runtime_error",
        "import sympy as sp\nresult = undefined_var + 1",
        "2",
        expected_verdict="DEFINITE_FAIL",
    )
    assert_fail(
        "definite_fail_empty_list",
        "import sympy as sp\nresult = []",
        "[-sqrt(29), sqrt(29)]",
        expected_verdict="DEFINITE_FAIL",
    )

    assert_fail(
        "anti_shortcut_trivial_eq_hardcode",
        "import sympy as sp\nt, v = sp.symbols('t v', real=True)\neq = sp.Eq(v, 20)\nsols = sp.solve(eq, v)\nvalid_vs = [sol for sol in sols if sol > 0]\nresult = valid_vs[0]",
        "20",
        eval_mode="expr_eq",
        require_sympy_verify=True,
        expected_verdict="DEFINITE_FAIL",
    )
    assert_fail(
        "anti_shortcut_tautology_jacobian_sub",
        "import sympy as sp\nu, v, m, n = sp.symbols('u v m n', real=True)\nx = m*u + 11*v\ny = 14*u + n*v\njx = sp.diff(x, u)\njy = sp.diff(y, v)\nresult = bool(sp.expand(jx * jy - jy * jx) == 0)",
        "True",
        eval_mode="bool_eq",
        require_sympy_verify=True,
        expected_verdict="DEFINITE_FAIL",
    )
    assert_pass(
        "anti_shortcut_legit_system_with_one_simple_eq",
        "import sympy as sp\nx, y = sp.symbols('x y')\neq1 = sp.Eq(x + 2*y, 10)\neq2 = sp.Eq(y, 3)\nsol = sp.solve([eq1, eq2], (x, y))\nresult = sol[x]",
        "4",
        eval_mode="expr_eq",
        require_sympy_verify=True,
    )

    # 11. Behavioral counterfactual flip test (catches arbitrary tautologies without regexes)
    assert_fail(
        "counterfactual_sneaky_expand_tautology",
        "import sympy as sp\nx = sp.Symbol('x')\nf = x**2 + 3*x + 5\nresult = bool(sp.simplify(f - sp.expand(f)) == 0)",
        "True",
        eval_mode="bool_eq",
        require_sympy_verify=True,
        check_counterfactual=True,
        expected_verdict="DEFINITE_FAIL",
    )
    assert_pass(
        "counterfactual_legit_algebraic_identity",
        "import sympy as sp\nx = sp.Symbol('x')\nlhs = (x + 1)**2\nrhs = x**2 + 2*x + 1\nresult = bool(sp.simplify(lhs - rhs) == 0)",
        "True",
        eval_mode="bool_eq",
        require_sympy_verify=True,
        check_counterfactual=True,
    )
    assert_pass(
        "counterfactual_legit_pure_symbolic_trig_identity",
        "import sympy as sp\nx = sp.Symbol('x')\nlhs = sp.tan(x)\nrhs = sp.sin(x) / sp.cos(x)\nresult = bool(sp.simplify(lhs - rhs) == 0)",
        "True",
        eval_mode="bool_eq",
        require_sympy_verify=True,
        check_counterfactual=True,
    )

    print("ALL 27 SYMPY VERIFIER UNIT TESTS PASSED!")


if __name__ == "__main__":
    run_all()
