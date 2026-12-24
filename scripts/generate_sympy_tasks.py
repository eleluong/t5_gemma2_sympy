#!/usr/bin/env python3
"""Generate an expanded 60-task synthetic text-solution -> SymPy model benchmark.

Outputs JSONL to `data/sympy_tasks.jsonl` and validates Python AST syntax of every
`sympy_code` target. With `--verify`, executes every snippet in SymPy and checks
symbolic equivalence against `expected_repr`.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any

PROMPT_PREFIX = (
    "Translate the following step-by-step mathematical solution into executable "
    "SymPy Python code that assigns the final answer to `result`.\n\n"
    "Solution:\n"
)


def make_task(
    task_id: str,
    category: str,
    difficulty: str,
    text_solution: str,
    sympy_code: str,
    expected_repr: str,
    eval_mode: str = "expr_eq",
) -> dict[str, Any]:
    return {
        "id": task_id,
        "category": category,
        "difficulty": difficulty,
        "prompt": f"{PROMPT_PREFIX}{text_solution}",
        "text_solution": text_solution,
        "sympy_code": sympy_code.strip(),
        "expected_repr": expected_repr,
        "eval_mode": eval_mode,
    }


def build_tasks() -> list[dict[str, Any]]:
    return [
        # === Diverse few-shot anchor tasks (first 5 cover solve+**, diff, integrate, simplify, Matrix) ===
        make_task(
            "demo_quad",
            "quadratic_equation",
            "easy",
            "Factor x^2 - 5x + 6 = 0 into (x - 2)(x - 3) = 0, giving x = 2 and x = 3.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.solve(sp.Eq(x**2 - 5*x + 6, 0), x)",
            "[2, 3]",
            "set_eq",
        ),
        make_task(
            "demo_diff",
            "derivative",
            "easy",
            "Differentiate f(x) = 3x^4 - 2x^2 + 7 with respect to x to obtain 12x^3 - 4x.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.diff(3*x**4 - 2*x**2 + 7, x)",
            "12*x**3 - 4*x",
            "expr_eq",
        ),
        make_task(
            "demo_int",
            "definite_integral",
            "easy",
            "Evaluate the definite integral of x^2 from 0 to 3. The antiderivative is x^3/3, yielding 9.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.integrate(x**2, (x, 0, 3))",
            "9",
            "expr_eq",
        ),
        make_task(
            "demo_simp",
            "algebra_manipulation",
            "easy",
            "Simplify (x^2 - 1) / (x - 1) by factoring the numerator and canceling (x - 1) to get x + 1.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.simplify((x**2 - 1)/(x - 1))",
            "x + 1",
            "expr_eq",
        ),
        make_task(
            "demo_mat",
            "matrix",
            "easy",
            "Compute the determinant of the 2x2 matrix [[3, 2], [1, 4]]: 3*4 - 2*1 = 10.",
            "import sympy as sp\nM = sp.Matrix([[3, 2], [1, 4]])\nresult = M.det()",
            "10",
            "expr_eq",
        ),
        # === 1. Linear equations ===
        make_task(
            "lin_01",
            "linear_equation",
            "easy",
            "To solve 3x + 5 = 20, subtract 5 from both sides to get 3x = 15, then divide by 3 to obtain x = 5.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.solve(sp.Eq(3*x + 5, 20), x)",
            "[5]",
            "set_eq",
        ),
        make_task(
            "lin_02",
            "linear_equation",
            "easy",
            "Start with 2(x - 4) = x + 7. Expand to 2x - 8 = x + 7, then collect terms to get x = 15.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.solve(sp.Eq(2*(x - 4), x + 7), x)",
            "[15]",
            "set_eq",
        ),
        make_task(
            "lin_03",
            "linear_equation",
            "medium",
            "Solve (x + 1)/3 + (x - 2)/2 = 4. Multiply both sides by 6 to get 2(x + 1) + 3(x - 2) = 24, so 5x - 4 = 24 and x = 28/5.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.solve(sp.Eq((x + 1)/3 + (x - 2)/2, 4), x)",
            "[Rational(28, 5)]",
            "set_eq",
        ),
        make_task(
            "lin_04",
            "linear_equation",
            "medium",
            "A rectangle has perimeter 42 and width x while its length is 2x + 3. Setting 2(x + 2x + 3) = 42 gives 6x + 6 = 42, so x = 6.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.solve(sp.Eq(2*(x + 2*x + 3), 42), x)",
            "[6]",
            "set_eq",
        ),
        # === 2. Quadratic & polynomial equations ===
        make_task(
            "quad_01",
            "quadratic_equation",
            "easy",
            "Solve x^2 - 7x + 12 = 0 by factoring into (x - 3)(x - 4) = 0, yielding x = 3 and x = 4.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.solve(sp.Eq(x**2 - 7*x + 12, 0), x)",
            "[3, 4]",
            "set_eq",
        ),
        make_task(
            "quad_02",
            "quadratic_equation",
            "medium",
            "Using the quadratic formula on 2x^2 + 3x - 2 = 0, the discriminant is 25, giving x = -2 and x = 1/2.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.solve(sp.Eq(2*x**2 + 3*x - 2, 0), x)",
            "[-2, Rational(1, 2)]",
            "set_eq",
        ),
        make_task(
            "quad_03",
            "quadratic_equation",
            "medium",
            "Solve x^2 + 4 = 0 over the complex numbers. Subtracting 4 gives x^2 = -4, so x = -2i and x = 2i.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.solve(sp.Eq(x**2 + 4, 0), x)",
            "[-2*I, 2*I]",
            "set_eq",
        ),
        make_task(
            "poly_01",
            "polynomial_equation",
            "medium",
            "Factor out x from x^3 - 4x = 0 to get x(x - 2)(x + 2) = 0. The roots are -2, 0, and 2.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.solve(sp.Eq(x**3 - 4*x, 0), x)",
            "[-2, 0, 2]",
            "set_eq",
        ),
        make_task(
            "poly_02",
            "polynomial_equation",
            "hard",
            "Solve x^3 - 6x^2 + 11x - 6 = 0. Factoring yields (x - 1)(x - 2)(x - 3) = 0, so the roots are 1, 2, and 3.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.solve(sp.Eq(x**3 - 6*x**2 + 11*x - 6, 0), x)",
            "[1, 2, 3]",
            "set_eq",
        ),
        # === 3. Systems of equations ===
        make_task(
            "sys_01",
            "linear_system",
            "medium",
            "Given x + y = 10 and x - y = 4, add the two equations to get 2x = 14, so x = 7 and y = 3.",
            "import sympy as sp\nx, y = sp.symbols('x y')\nresult = sp.solve([sp.Eq(x + y, 10), sp.Eq(x - y, 4)], [x, y])",
            "{x: 7, y: 3}",
            "dict_eq",
        ),
        make_task(
            "sys_02",
            "linear_system",
            "medium",
            "Solve the system 2x + 3y = 12 and x - y = 1. Substituting x = y + 1 gives 5y = 10, so y = 2 and x = 3.",
            "import sympy as sp\nx, y = sp.symbols('x y')\nresult = sp.solve([sp.Eq(2*x + 3*y, 12), sp.Eq(x - y, 1)], [x, y])",
            "{x: 3, y: 2}",
            "dict_eq",
        ),
        make_task(
            "sys_03",
            "linear_system",
            "hard",
            "Solve the 3-variable linear system x + y + z = 6, 2x - y + z = 3, and x + 2y - z = 2. Elimination yields x = 1, y = 2, z = 3.",
            "import sympy as sp\nx, y, z = sp.symbols('x y z')\nresult = sp.solve([sp.Eq(x + y + z, 6), sp.Eq(2*x - y + z, 3), sp.Eq(x + 2*y - z, 2)], [x, y, z])",
            "{x: 1, y: 2, z: 3}",
            "dict_eq",
        ),
        # === 4. Algebra manipulation ===
        make_task(
            "alg_01",
            "algebra_manipulation",
            "easy",
            "Expand (x + 3)(x - 5) using FOIL to obtain x^2 - 2x - 15.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.expand((x + 3)*(x - 5))",
            "x**2 - 2*x - 15",
            "expr_eq",
        ),
        make_task(
            "alg_02",
            "algebra_manipulation",
            "easy",
            "Factor x^2 - 9 as a difference of squares to obtain (x - 3)(x + 3).",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.factor(x**2 - 9)",
            "(x - 3)*(x + 3)",
            "expr_eq",
        ),
        make_task(
            "alg_03",
            "algebra_manipulation",
            "medium",
            "Expand (x + 2)^3 using the binomial theorem to get x^3 + 6x^2 + 12x + 8.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.expand((x + 2)**3)",
            "x**3 + 6*x**2 + 12*x + 8",
            "expr_eq",
        ),
        make_task(
            "alg_04",
            "algebra_manipulation",
            "medium",
            "Simplify the rational expression (x^2 - 4) / (x^2 - 4x + 4). Factoring gives (x - 2)(x + 2)/(x - 2)^2 = (x + 2)/(x - 2).",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.simplify((x**2 - 4)/(x**2 - 4*x + 4))",
            "(x + 2)/(x - 2)",
            "expr_eq",
        ),
        make_task(
            "alg_05",
            "algebra_manipulation",
            "hard",
            "Compute the partial fraction decomposition of 1 / (x^2 - 1), yielding 1/(2(x - 1)) - 1/(2(x + 1)).",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.apart(1/(x**2 - 1), x)",
            "1/(2*(x - 1)) - 1/(2*(x + 1))",
            "expr_eq",
        ),
        # === 5. Trigonometry & logs ===
        make_task(
            "trig_01",
            "trigonometry",
            "easy",
            "By the Pythagorean identity, sin^2(x) + cos^2(x) simplifies to 1.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.simplify(sp.sin(x)**2 + sp.cos(x)**2)",
            "1",
            "expr_eq",
        ),
        make_task(
            "trig_02",
            "trigonometry",
            "medium",
            "Rewrite 2*sin(x)*cos(x) using the double-angle identity to get sin(2x).",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.trigsimp(2*sp.sin(x)*sp.cos(x))",
            "sin(2*x)",
            "expr_eq",
        ),
        make_task(
            "trig_03",
            "trigonometry",
            "medium",
            "Simplify (1 - cos^2(x)) / sin(x). Replacing 1 - cos^2(x) with sin^2(x) gives sin(x).",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.simplify((1 - sp.cos(x)**2)/sp.sin(x))",
            "sin(x)",
            "expr_eq",
        ),
        make_task(
            "log_01",
            "logarithm_exponential",
            "medium",
            "Solve e^(2x) = 7 for x. Taking the natural logarithm of both sides gives 2x = log(7), so x = log(7)/2.",
            "import sympy as sp\nx = sp.Symbol('x', real=True)\nresult = sp.solve(sp.Eq(sp.exp(2*x), 7), x)",
            "[log(7)/2]",
            "set_eq",
        ),
        make_task(
            "log_02",
            "logarithm_exponential",
            "easy",
            "Evaluate log(e^5). Since log and exp are inverses, the result is 5.",
            "import sympy as sp\nresult = sp.simplify(sp.log(sp.exp(5)))",
            "5",
            "expr_eq",
        ),
        # === 6. Derivatives ===
        make_task(
            "diff_01",
            "derivative",
            "easy",
            "Differentiate f(x) = 5x^3 - 4x + 9 with respect to x using the power rule to get 15x^2 - 4.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.diff(5*x**3 - 4*x + 9, x)",
            "15*x**2 - 4",
            "expr_eq",
        ),
        make_task(
            "diff_02",
            "derivative",
            "medium",
            "Apply the chain rule to differentiate sin(x^2) with respect to x, giving 2x*cos(x^2).",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.diff(sp.sin(x**2), x)",
            "2*x*cos(x**2)",
            "expr_eq",
        ),
        make_task(
            "diff_03",
            "derivative",
            "medium",
            "Compute the second derivative of e^(3x) with respect to x. First derivative is 3e^(3x); second is 9e^(3x).",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.diff(sp.exp(3*x), x, 2)",
            "9*exp(3*x)",
            "expr_eq",
        ),
        make_task(
            "diff_04",
            "derivative",
            "medium",
            "Differentiate x * log(x) with respect to x using the product rule: log(x) + x*(1/x) = log(x) + 1.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.diff(x*sp.log(x), x)",
            "log(x) + 1",
            "expr_eq",
        ),
        make_task(
            "diff_05",
            "partial_derivative",
            "medium",
            "For f(x, y) = x^2 * y + sin(y), compute the partial derivative with respect to y to get x^2 + cos(y).",
            "import sympy as sp\nx, y = sp.symbols('x y')\nresult = sp.diff(x**2 * y + sp.sin(y), y)",
            "x**2 + cos(y)",
            "expr_eq",
        ),
        make_task(
            "diff_06",
            "partial_derivative",
            "hard",
            "For f(x, y) = x^3 * y^2 + 2xy, compute the mixed partial derivative d^2 f / (dx dy) to get 6x^2*y + 2.",
            "import sympy as sp\nx, y = sp.symbols('x y')\nresult = sp.diff(x**3 * y**2 + 2*x*y, x, y)",
            "6*x**2*y + 2",
            "expr_eq",
        ),
        # === 7. Integrals ===
        make_task(
            "int_01",
            "indefinite_integral",
            "easy",
            "Integrate 3x^2 + 2x with respect to x using the power rule to obtain x^3 + x^2.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.integrate(3*x**2 + 2*x, x)",
            "x**3 + x**2",
            "expr_eq",
        ),
        make_task(
            "int_02",
            "indefinite_integral",
            "medium",
            "Integrate cos(2x) with respect to x using substitution u = 2x to get sin(2x)/2.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.integrate(sp.cos(2*x), x)",
            "sin(2*x)/2",
            "expr_eq",
        ),
        make_task(
            "int_03",
            "indefinite_integral",
            "hard",
            "Integrate x * e^x with respect to x using integration by parts to get (x - 1) * e^x.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.integrate(x*sp.exp(x), x)",
            "(x - 1)*exp(x)",
            "expr_eq",
        ),
        make_task(
            "int_04",
            "definite_integral",
            "medium",
            "Compute the definite integral of sin(x) from 0 to pi. Evaluating -cos(x) from 0 to pi yields 2.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.integrate(sp.sin(x), (x, 0, sp.pi))",
            "2",
            "expr_eq",
        ),
        make_task(
            "int_05",
            "definite_integral",
            "medium",
            "Evaluate the definite integral of 1/x from 1 to e. The antiderivative is log(x), so log(e) - log(1) = 1.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.integrate(1/x, (x, 1, sp.E))",
            "1",
            "expr_eq",
        ),
        make_task(
            "int_06",
            "improper_integral",
            "hard",
            "Integrate e^(-x) from 0 to infinity. Evaluating -e^(-x) from 0 to oo gives 0 - (-1) = 1.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.integrate(sp.exp(-x), (x, 0, sp.oo))",
            "1",
            "expr_eq",
        ),
        make_task(
            "int_07",
            "improper_integral",
            "hard",
            "Evaluate the improper integral of 1 / (1 + x^2) from -infinity to +infinity. Since arctan(x) ranges from -pi/2 to pi/2, the integral is pi.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.integrate(1/(1 + x**2), (x, -sp.oo, sp.oo))",
            "pi",
            "expr_eq",
        ),
        # === 8. Limits ===
        make_task(
            "lim_01",
            "limit",
            "easy",
            "Evaluate the limit of sin(x)/x as x approaches 0, which equals 1.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.limit(sp.sin(x)/x, x, 0)",
            "1",
            "expr_eq",
        ),
        make_task(
            "lim_02",
            "limit",
            "medium",
            "Find the limit of (2x^2 + 3x) / (x^2 + 1) as x approaches infinity. Dividing by x^2 gives 2.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.limit((2*x**2 + 3*x)/(x**2 + 1), x, sp.oo)",
            "2",
            "expr_eq",
        ),
        make_task(
            "lim_03",
            "limit",
            "medium",
            "Compute the limit of (1 + 1/x)^x as x approaches infinity, which is Euler's number e.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.limit((1 + 1/x)**x, x, sp.oo)",
            "E",
            "expr_eq",
        ),
        make_task(
            "lim_04",
            "limit",
            "hard",
            "Evaluate the limit of (1 - cos(x)) / x^2 as x approaches 0. By L'Hopital's rule twice, the limit is 1/2.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.limit((1 - sp.cos(x))/x**2, x, 0)",
            "Rational(1, 2)",
            "expr_eq",
        ),
        # === 9. Series & summation ===
        make_task(
            "ser_01",
            "series_expansion",
            "medium",
            "Find the Taylor series expansion of e^x around x = 0 up to the x^3 term (removing O(x^4)): 1 + x + x^2/2 + x^3/6.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.series(sp.exp(x), x, 0, 4).removeO()",
            "x**3/6 + x**2/2 + x + 1",
            "expr_eq",
        ),
        make_task(
            "ser_02",
            "series_expansion",
            "medium",
            "Find the Maclaurin series of sin(x) up to the x^5 term (removing O(x^6)): x - x^3/6 + x^5/120.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.series(sp.sin(x), x, 0, 6).removeO()",
            "x - x**3/6 + x**5/120",
            "expr_eq",
        ),
        make_task(
            "sum_01",
            "summation",
            "easy",
            "Sum the first 10 positive integers from k = 1 to 10. Using n(n+1)/2 gives 55.",
            "import sympy as sp\nk = sp.Symbol('k')\nresult = sp.summation(k, (k, 1, 10))",
            "55",
            "expr_eq",
        ),
        make_task(
            "sum_02",
            "summation",
            "medium",
            "Compute the sum of squares k^2 for k from 1 to 5: 1 + 4 + 9 + 16 + 25 = 55.",
            "import sympy as sp\nk = sp.Symbol('k')\nresult = sp.summation(k**2, (k, 1, 5))",
            "55",
            "expr_eq",
        ),
        make_task(
            "sum_03",
            "summation",
            "hard",
            "Evaluate the infinite geometric series sum_{k=0}^{oo} (1/2)^k, which equals 1 / (1 - 1/2) = 2.",
            "import sympy as sp\nk = sp.Symbol('k')\nresult = sp.summation(sp.Rational(1, 2)**k, (k, 0, sp.oo))",
            "2",
            "expr_eq",
        ),
        # === 10. Linear algebra / matrices ===
        make_task(
            "mat_01",
            "matrix",
            "easy",
            "Compute the determinant of the 2x2 matrix [[5, 3], [2, 4]]: 5*4 - 3*2 = 14.",
            "import sympy as sp\nM = sp.Matrix([[5, 3], [2, 4]])\nresult = M.det()",
            "14",
            "expr_eq",
        ),
        make_task(
            "mat_02",
            "matrix",
            "medium",
            "Find the inverse of the 2x2 matrix [[1, 2], [3, 4]]. The determinant is -2, so the inverse is [[-2, 1], [3/2, -1/2]].",
            "import sympy as sp\nM = sp.Matrix([[1, 2], [3, 4]])\nresult = M.inv()",
            "Matrix([[-2, 1], [Rational(3, 2), -Rational(1, 2)]])",
            "matrix_eq",
        ),
        make_task(
            "mat_03",
            "matrix",
            "medium",
            "Multiply the matrices A = [[1, 2], [3, 4]] and B = [[2, 0], [1, 2]] to obtain [[4, 4], [10, 8]].",
            "import sympy as sp\nA = sp.Matrix([[1, 2], [3, 4]])\nB = sp.Matrix([[2, 0], [1, 2]])\nresult = A * B",
            "Matrix([[4, 4], [10, 8]])",
            "matrix_eq",
        ),
        make_task(
            "mat_04",
            "matrix",
            "hard",
            "Compute the eigenvalues of [[2, 0], [0, 5]], giving 2 and 5 each with multiplicity 1.",
            "import sympy as sp\nM = sp.Matrix([[2, 0], [0, 5]])\nresult = M.eigenvals()",
            "{2: 1, 5: 1}",
            "dict_eq",
        ),
        make_task(
            "mat_05",
            "matrix",
            "medium",
            "Compute the trace of the 3x3 matrix [[1, 2, 3], [4, 5, 6], [7, 8, 9]], which is 1 + 5 + 9 = 15.",
            "import sympy as sp\nM = sp.Matrix([[1, 2, 3], [4, 5, 6], [7, 8, 9]])\nresult = M.trace()",
            "15",
            "expr_eq",
        ),
        # === 11. ODEs ===
        make_task(
            "ode_01",
            "ode",
            "hard",
            "Solve the first-order ODE y'(x) = 2*y(x). Separating variables gives y(x) = C1 * exp(2x).",
            "import sympy as sp\nx = sp.Symbol('x')\ny = sp.Function('y')\nresult = sp.dsolve(sp.Eq(sp.diff(y(x), x), 2*y(x)), y(x))",
            "Eq(y(x), C1*exp(2*x))",
            "ode_eq",
        ),
        make_task(
            "ode_02",
            "ode",
            "hard",
            "Solve the harmonic oscillator ODE y''(x) + y(x) = 0, giving y(x) = C1*sin(x) + C2*cos(x).",
            "import sympy as sp\nx = sp.Symbol('x')\ny = sp.Function('y')\nresult = sp.dsolve(sp.Eq(sp.diff(y(x), x, 2) + y(x), 0), y(x))",
            "Eq(y(x), C1*sin(x) + C2*cos(x))",
            "ode_eq",
        ),
        # === 12. Number theory & combinatorics ===
        make_task(
            "nt_01",
            "number_theory",
            "easy",
            "Compute the greatest common divisor of 48 and 18 using Euclid's algorithm, obtaining 6.",
            "import sympy as sp\nresult = sp.gcd(48, 18)",
            "6",
            "expr_eq",
        ),
        make_task(
            "nt_02",
            "number_theory",
            "easy",
            "Compute the binomial coefficient C(10, 3) = 10! / (3! 7!) = 120.",
            "import sympy as sp\nresult = sp.binomial(10, 3)",
            "120",
            "expr_eq",
        ),
        make_task(
            "nt_03",
            "number_theory",
            "medium",
            "Find the prime factorization of 360: 360 = 2^3 * 3^2 * 5^1.",
            "import sympy as sp\nresult = sp.factorint(360)",
            "{2: 3, 3: 2, 5: 1}",
            "dict_eq",
        ),
        # === 13. Substitution ===
        make_task(
            "sub_01",
            "substitution",
            "easy",
            "Substitute x = 3 into x^2 + 2x - 1 to get 9 + 6 - 1 = 14.",
            "import sympy as sp\nx = sp.Symbol('x')\nresult = (x**2 + 2*x - 1).subs(x, 3)",
            "14",
            "expr_eq",
        ),
    ]


def verify_syntax(tasks: list[dict[str, Any]]) -> None:
    for task in tasks:
        try:
            ast.parse(task["sympy_code"])
        except SyntaxError as exc:
            raise ValueError(f"Syntax error in {task['id']}: {exc}") from exc


def verify_with_sympy(tasks: list[dict[str, Any]]) -> tuple[int, list[str]]:
    import sympy as sp  # type: ignore

    passed = 0
    failures: list[str] = []
    base_eval_ns: dict[str, Any] = dict(vars(sp))
    base_eval_ns.update(
        {
            "x": sp.Symbol("x"),
            "y": sp.Symbol("y"),
            "z": sp.Symbol("z"),
            "k": sp.Symbol("k"),
            "C1": sp.Symbol("C1"),
            "C2": sp.Symbol("C2"),
        }
    )
    for task in tasks:
        ns: dict[str, Any] = {}
        try:
            exec(task["sympy_code"], ns)  # noqa: S102
            result = ns.get("result")
            eval_ns = dict(base_eval_ns)
            eval_ns.update({k: v for k, v in ns.items() if not k.startswith("__")})
            expected = eval(task["expected_repr"], eval_ns)  # noqa: S307
            mode = task["eval_mode"]
            if mode == "expr_eq":
                ok = sp.simplify(result - expected) == 0
            elif mode == "set_eq":
                ok = set(result) == set(expected)
            elif mode == "matrix_eq":
                ok = result == expected
            elif mode == "dict_eq":
                ok = dict(result) == dict(expected)
            elif mode == "ode_eq":
                ok = str(result) == str(expected)
            else:
                ok = result == expected
            if ok:
                passed += 1
            else:
                failures.append(f"{task['id']}: got {result!r}, expected {expected!r}")
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{task['id']}: raised {exc!r}")
    return passed, failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/sympy_tasks.jsonl"),
        help="Output JSONL path",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Execute tasks with SymPy if installed",
    )
    args = parser.parse_args()

    tasks = build_tasks()
    verify_syntax(tasks)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for task in tasks:
            fh.write(json.dumps(task, ensure_ascii=False) + "\n")

    print(f"Wrote {len(tasks)} AST-validated SymPy tasks to {args.out}")

    if args.verify:
        try:
            passed, failures = verify_with_sympy(tasks)
        except ModuleNotFoundError:
            print("WARNING: sympy is not installed; skipped runtime symbolic verification.")
            return
        print(f"SymPy verification: {passed}/{len(tasks)} passed")
        for msg in failures:
            print(f"  FAIL: {msg}")
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
