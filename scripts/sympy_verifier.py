#!/usr/bin/env python3
"""Shared AST + timeout-sandboxed SymPy verifier for multi-task EN/VI SymPy datasets.

Supports:
- AST syntax validation
- Caret ('^') bitwise-XOR misuse detection (power should be '**')
- Subprocess-isolated execution with strict per-sample timeout
- Symbolic equivalence checks: expr_eq, set_eq, dict_eq, ode_eq, bool_eq, exact
- Anti-shortcut AST check for `sympy_verify_solution` (ensures real SymPy usage,
  not hardcoded `result = True` or `result = False`)
- Optional dataset-wide auditing (CLI)
"""

from __future__ import annotations

import argparse
import ast
import atexit
import hashlib
import json
import math
import multiprocessing as mp
import os
import queue
import re
import sys
import threading
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Names of SymPy calls/attributes that count as genuine symbolic verification
_SYMPY_VERIFY_ATTRS = {
    "simplify",
    "expand",
    "factor",
    "cancel",
    "trigsimp",
    "ratsimp",
    "nsimplify",
    "solve",
    "solveset",
    "linsolve",
    "nonlinsolve",
    "dsolve",
    "diff",
    "integrate",
    "limit",
    "series",
    "summation",
    "Eq",
    "Matrix",
    "det",
    "inv",
    "eigenvals",
    "eigenvects",
    "rref",
    "subs",
    "evalf",
    "equals",
    "is_prime",
    "isprime",
    "gcd",
    "lcm",
    "factorial",
    "binomial",
    "apart",
    "together",
    "collect",
    "checkodesol",
    "rsolve",
    "product",
    "solve_univariate_inequality",
    "reduce_inequalities",
    "diophantine",
    "crt",
    "totient",
    "factorint",
    "mod_inverse",
    "divisors",
    "nullspace",
    "rank",
    "jacobian",
    "hessian",
    "re",
    "im",
    "Abs",
    "arg",
    "conjugate",
    "expand_trig",
    "expand_log",
    "logcombine",
    "radsimp",
    "combsimp",
    "solveset",
    "FiniteSet",
    "Interval",
    "Union",
    "Intersection",
    "Complement",
    "EmptySet",
    "binomial",
    "factorial",
    "permutations",
}


def normalize_code(s: str) -> str:
    return "\n".join(line.strip() for line in s.strip().splitlines() if line.strip())


def strip_markdown_fences(s: str) -> str:
    text = s.strip()
    m = re.match(r"^```(?:python|py)?\s*\n(.*?)\n```$", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text


def has_caret_operator(code: str) -> bool:
    """Detect '^' outside Python comments and string literals."""
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.BitXor):
                return True
        return False
    except SyntaxError:
        # Fallback regex when AST fails (strip simple comments)
        stripped = re.sub(r"#.*$", "", code, flags=re.MULTILINE)
        return "^" in stripped


def has_bare_float_division(code: str) -> bool:
    """Detect literal integer division like `1/3` (outside Rational calls).

    Note: `1/2`, `2/3`, etc. evaluate to Python floats in Python 3, which can
    introduce floating-point artifacts in symbolic SymPy expressions.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            left_is_int = isinstance(node.left, ast.Constant) and isinstance(node.left.value, int) and not isinstance(node.left.value, bool)
            right_is_int = isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) and not isinstance(node.right.value, bool)
            if left_is_int and right_is_int and node.right.value != 0:
                if node.left.value % node.right.value != 0:
                    return True
    return False


def ast_skeleton_hash(code: str) -> str:
    """Hash a normalized AST skeleton (ignoring numeric constants and variable names)
    to detect structurally identical templates for diversity capping."""
    try:
        tree = ast.parse(strip_python_comments(strip_markdown_fences(code)))
    except SyntaxError:
        return dedup_hash({"sympy_code": code})

    class _SkeletonNormalizer(ast.NodeTransformer):
        def visit_Constant(self, node: ast.Constant) -> ast.AST:
            if isinstance(node.value, bool):
                return ast.copy_location(ast.Constant(value="__BOOL__"), node)
            if isinstance(node.value, (int, float, complex)):
                return ast.copy_location(ast.Constant(value="__NUM__"), node)
            if isinstance(node.value, str):
                return ast.copy_location(ast.Constant(value="__STR__"), node)
            return node

        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id in {"sp", "result"}:
                return node
            return ast.copy_location(ast.Name(id="__VAR__", ctx=node.ctx), node)

    norm = _SkeletonNormalizer().visit(tree)
    dump = ast.dump(norm, include_attributes=False)
    return hashlib.sha256(dump.encode("utf-8")).hexdigest()[:16]


def strip_python_comments(code: str) -> str:
    """Remove full-line and inline '#' comments from Python code safely using tokenize,
    falling back to line-based stripping if code has intentional syntax errors."""
    import io
    import tokenize

    cleaned_lines: list[str] = []
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
        out_tokens = [tok for tok in tokens if tok.type != tokenize.COMMENT]
        rebuilt = tokenize.untokenize(out_tokens)
        for line in rebuilt.splitlines():
            if line.strip():
                cleaned_lines.append(line.rstrip())
        return "\n".join(cleaned_lines)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        for line in code.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            # Strip trailing inline comment if outside quotes (simple heuristic)
            if "#" in line and "'" not in line.split("#", 1)[1] and '"' not in line.split("#", 1)[1]:
                line = line.split("#", 1)[0].rstrip()
            if line.strip():
                cleaned_lines.append(line)
        return "\n".join(cleaned_lines)


_LEAK_PHRASES = [
    "proposed solution",
    "flawed solution",
    "due to a sign error",
    "due to an arithmetic error",
    "incorrectly calculating",
    "wait, looking",
    "wait,",
    "let's double-check",
    "expected_repr",
    "lỗi sai",
    "chờ đã",
    "lời giải đề xuất",
]


def has_meta_leak(text: str) -> str | None:
    low = text.lower()
    for phrase in _LEAK_PHRASES:
        if phrase in low:
            return phrase
    return None


def _expr_has_verify_call(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Attribute) and sub.func.attr in _SYMPY_VERIFY_ATTRS:
                return True
            if isinstance(sub.func, ast.Name) and sub.func.id in _SYMPY_VERIFY_ATTRS:
                return True
    return False


def _expr_uses_names(node: ast.AST, names: set[str]) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id in names:
            return True
    return False


def _expr_is_pure_literal_or_const_compare(node: ast.AST) -> bool:
    """Return True if node contains only literals/constants/boolops/compares/unary/binops (no Names or Calls)."""
    for sub in ast.walk(node):
        if isinstance(sub, (ast.Name, ast.Call, ast.Attribute, ast.Subscript)):
            return False
    return True


def _collect_assigned_names(target: ast.AST) -> list[str]:
    names: list[str] = []
    for sub in ast.walk(target):
        if isinstance(sub, ast.Name):
            names.append(sub.id)
    return names


def check_verify_solution_uses_sympy(code: str) -> tuple[bool, str]:
    """Ensure a verification script actually performs SymPy work that flows into `result`
    rather than hardcoding `result = True`/`False` or doing unused dummy SymPy calls."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error: {exc.msg}"

    # Reject top-level unconditional constant bool or pure-literal assignment to `result`
    for idx, node in enumerate(tree.body):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "result":
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, bool):
                        return False, "hardcoded_bool_result"
                    if _expr_is_pure_literal_or_const_compare(node.value):
                        # Allow `result = 0` ONLY as an early initializer before control flow,
                        # NEVER as the final top-level statement overwriting prior checks!
                        is_int_init = (
                            isinstance(node.value, ast.Constant)
                            and isinstance(node.value.value, int)
                            and not isinstance(node.value.value, bool)
                        )
                        if not is_int_init:
                            return False, "hardcoded_literal_result"
                        if idx == len(tree.body) - 1:
                            return False, "final_hardcoded_result"

    # Reject tautological comparisons (a == a, a != a, x == y where x and y have identical RHS AST,
    # or A*B - B*A), hardcoded `step1_valid = True` dummy flags, and raw SymPy expressions
    # (like `ode_check = sp.simplify(...)` without `== 0`) coerced directly via `bool(...)`.
    var_ast_dumps: dict[str, str] = {}
    var_assign_counts: Counter[str] = Counter()
    hardcoded_step_vars: set[str] = set()
    raw_sympy_expr_vars: set[str] = set()
    _RAW_EXPR_FUNCS = {"simplify", "trigsimp", "expand", "factor", "diff", "integrate", "Derivative", "limit"}
    _STEP_FLAG_RE = re.compile(r"^step_?\d+_?(valid|ok|correct|pass|check)$", re.IGNORECASE)

    def _canonical_mul_factors(expr: ast.AST) -> list[str] | None:
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult):
            left = _canonical_mul_factors(expr.left) or [ast.dump(expr.left)]
            right = _canonical_mul_factors(expr.right) or [ast.dump(expr.right)]
            return sorted(left + right)
        return None

    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            vname = stmt.targets[0].id
            var_assign_counts[vname] += 1
            var_ast_dumps[vname] = ast.dump(stmt.value)
            if _STEP_FLAG_RE.match(vname) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, bool):
                hardcoded_step_vars.add(vname)
            elif vname in hardcoded_step_vars:
                hardcoded_step_vars.discard(vname)
            if isinstance(stmt.value, ast.Call):
                fn = stmt.value.func
                fname = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
                if fname in _RAW_EXPR_FUNCS:
                    raw_sympy_expr_vars.add(vname)
                elif vname in raw_sympy_expr_vars:
                    raw_sympy_expr_vars.discard(vname)

    if any(var_assign_counts[v] == 1 for v in hardcoded_step_vars):
        return False, "hardcoded_step_flag"

    # Reject trivial `sp.Eq(var, <literal>)` hardcoding (e.g. `eq = sp.Eq(v, 20); sp.solve(eq, v)`)
    # when ALL Eq(...) calls in the script are bare-symbol-equals-literal and no other
    # algebraic SymPy ops (diff, integrate, Matrix, etc.) are present.
    _TRIVIAL_EQ_ALLOWED_OPS = {"Symbol", "symbols", "Eq", "solve", "solveset", "Rational", "Integer", "Float", "S"}
    eq_calls: list[ast.Call] = []
    other_sympy_ops: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            fname = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if fname == "Eq" and len(node.args) == 2:
                eq_calls.append(node)
            elif fname in _SYMPY_VERIFY_ATTRS and fname not in _TRIVIAL_EQ_ALLOWED_OPS:
                other_sympy_ops.add(fname)

    if eq_calls and not other_sympy_ops:
        def _is_trivial_eq(call: ast.Call) -> bool:
            a, b = call.args[0], call.args[1]
            return (
                (isinstance(a, ast.Name) and _expr_is_pure_literal_or_const_compare(b))
                or (isinstance(b, ast.Name) and _expr_is_pure_literal_or_const_compare(a))
            )

        if all(_is_trivial_eq(c) for c in eq_calls):
            return False, "trivial_eq_hardcode"

    for node in ast.walk(tree):
        # 1) Tautological comparison: `x == x`, `x != x`, or `x == y` where x and y share identical RHS AST
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            if isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
                l_dump = ast.dump(node.left)
                r_dump = ast.dump(node.comparators[0])
                if l_dump == r_dump:
                    return False, "tautology_compare"
                if isinstance(node.left, ast.Name) and isinstance(node.comparators[0], ast.Name):
                    ld = var_ast_dumps.get(node.left.id)
                    rd = var_ast_dumps.get(node.comparators[0].id)
                    if ld is not None and ld == rd:
                        return False, "tautology_compare"
        # 2) Commutative self-subtraction: `A * B - B * A` or `X - X`
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
            if ast.dump(node.left) == ast.dump(node.right):
                return False, "tautology_sub"
            lf = _canonical_mul_factors(node.left)
            rf = _canonical_mul_factors(node.right)
            if lf is not None and rf is not None and lf == rf:
                return False, "tautology_sub"
        # 3) Raw SymPy expression (e.g. `ode_check = sp.simplify(...)`) passed directly into `bool(...)` without `== 0`
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "bool" and node.args:
            arg0 = node.args[0]
            if isinstance(arg0, ast.Name) and arg0.id in raw_sympy_expr_vars:
                return False, "missing_comparison_on_sympy_expr"
            if isinstance(arg0, ast.BoolOp):
                for val in arg0.values:
                    if isinstance(val, ast.Name) and val.id in raw_sympy_expr_vars:
                        return False, "missing_comparison_on_sympy_expr"

    used_verify_call = _expr_has_verify_call(tree)
    if not used_verify_call:
        return False, "no_sympy_verification_call"

    # Forward dataflow check: ensure at least one SymPy-derived value or SymPy-guarded
    # branch contributes to `result`.
    sympy_tainted: set[str] = set()
    result_depends_on_sympy = False

    def _is_sympy_expr(expr: ast.AST) -> bool:
        if _expr_has_verify_call(expr) or _expr_uses_names(expr, sympy_tainted):
            return True
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == "sp":
                return True
        return False

    def _walk_stmts(stmts: list[ast.stmt], in_sympy_branch: bool) -> None:
        nonlocal result_depends_on_sympy
        for stmt in stmts:
            if isinstance(stmt, ast.Assign):
                val_tainted = _is_sympy_expr(stmt.value)
                for tgt in stmt.targets:
                    for name in _collect_assigned_names(tgt):
                        if name == "result":
                            if val_tainted or in_sympy_branch:
                                result_depends_on_sympy = True
                        elif val_tainted or in_sympy_branch:
                            sympy_tainted.add(name)
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                val_tainted = _is_sympy_expr(stmt.value)
                for name in _collect_assigned_names(stmt.target):
                    if name == "result":
                        if val_tainted or in_sympy_branch:
                            result_depends_on_sympy = True
                    elif val_tainted or in_sympy_branch:
                        sympy_tainted.add(name)
            elif isinstance(stmt, ast.AugAssign):
                val_tainted = _is_sympy_expr(stmt.value)
                for name in _collect_assigned_names(stmt.target):
                    if name == "result" and (val_tainted or in_sympy_branch):
                        result_depends_on_sympy = True
                    elif val_tainted or in_sympy_branch:
                        sympy_tainted.add(name)
            elif isinstance(stmt, ast.Expr):
                # Propagate taint through in-place container mutations like `lst.append(val)` inside a SymPy branch
                if isinstance(stmt.value, ast.Call) and isinstance(stmt.value.func, ast.Attribute):
                    if in_sympy_branch or _is_sympy_expr(stmt.value):
                        for name in _collect_assigned_names(stmt.value.func.value):
                            sympy_tainted.add(name)
            elif isinstance(stmt, ast.If):
                branch_tainted = in_sympy_branch or _is_sympy_expr(stmt.test)
                _walk_stmts(stmt.body, branch_tainted)
                _walk_stmts(stmt.orelse, branch_tainted)
            elif isinstance(stmt, ast.For):
                iter_tainted = in_sympy_branch or _is_sympy_expr(stmt.iter)
                if iter_tainted:
                    for name in _collect_assigned_names(stmt.target):
                        sympy_tainted.add(name)
                _walk_stmts(stmt.body, iter_tainted)
                _walk_stmts(stmt.orelse, iter_tainted)
            elif isinstance(stmt, ast.While):
                cond_tainted = in_sympy_branch or _is_sympy_expr(stmt.test)
                _walk_stmts(stmt.body, cond_tainted)
                _walk_stmts(stmt.orelse, cond_tainted)
            elif isinstance(stmt, ast.Try):
                _walk_stmts(stmt.body, in_sympy_branch)
                for h in stmt.handlers:
                    _walk_stmts(h.body, in_sympy_branch)
                _walk_stmts(stmt.orelse, in_sympy_branch)
                _walk_stmts(stmt.finalbody, in_sympy_branch)
            elif isinstance(stmt, ast.With):
                _walk_stmts(stmt.body, in_sympy_branch)
            elif isinstance(stmt, ast.FunctionDef):
                # If a helper function uses SymPy, mark its name tainted
                if _is_sympy_expr(stmt):
                    sympy_tainted.add(stmt.name)

    _walk_stmts(tree.body, in_sympy_branch=False)
    if not result_depends_on_sympy:
        return False, "result_independent_of_sympy"
    return True, "ok"


def _generate_counterfactual_mutations(code: str, max_mutations: int = 3) -> list[str]:
    """Generate behavioral counterfactual mutations of a boolean SymPy script.

    1) First tries perturbing numeric constants in problem setup / expressions
       (skipping `== 0` / `!= 0` thresholds, exponents, subscripts, and `diff` orders).
       A genuine verifier depends on the problem numbers and flips `True -> False`;
       a tautology like `f - expand(f) == 0` or `jx*jy - jy*jx == 0` stays `True`.
    2) If no mutable numeric constants exist (e.g. pure symbolic trig identity),
       falls back to perturbing an explicit `rhs` / `claimed*` assignment by `+ 997`.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    # Collect AST node ids to skip (compare-to-zero, exponents, subscripts, diff/range args)
    skip_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            for op, comp in zip(node.ops, node.comparators):
                if isinstance(op, (ast.Eq, ast.NotEq)) and isinstance(comp, ast.Constant) and comp.value == 0:
                    skip_ids.add(id(comp))
            if isinstance(node.left, ast.Constant) and node.left.value == 0:
                skip_ids.add(id(node.left))
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            skip_ids.add(id(node.right))
        elif isinstance(node, ast.Subscript):
            for sub in ast.walk(node.slice):
                skip_ids.add(id(sub))
        elif isinstance(node, ast.Call):
            fn = node.func
            fname = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if fname in {"range", "diff", "Derivative", "series", "Rational"}:
                # Skip derivative order / range bounds / Rational denominator
                for arg in node.args[1:]:
                    for sub in ast.walk(arg):
                        skip_ids.add(id(sub))

    # Locate mutable numeric constants (non-bool int/float)
    target_const_indices: list[int] = []
    all_consts: list[ast.Constant] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
        ):
            idx = len(all_consts)
            all_consts.append(node)
            if id(node) not in skip_ids:
                target_const_indices.append(idx)

    mutated_codes: list[str] = []
    if target_const_indices:
        # Spread mutations across up to `max_mutations` distinct constants (prefer later ones first,
        # which are closer to claimed values / problem parameters)
        chosen_idxs = list(reversed(target_const_indices))[:max_mutations]
        for target_idx in chosen_idxs:
            t_copy = ast.parse(code)
            cur = 0
            for node in ast.walk(t_copy):
                if (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, (int, float))
                    and not isinstance(node.value, bool)
                ):
                    if cur == target_idx:
                        node.value = node.value + 997
                        break
                    cur += 1
            try:
                mutated_codes.append(ast.unparse(t_copy))
            except Exception:  # noqa: BLE001
                continue
        return mutated_codes

    # Fallback for purely symbolic identities with no numeric constants: perturb `rhs` / `claimed*`
    _CLAIM_VAR_RE = re.compile(r"^(rhs|claimed.*|claim.*|student.*|proposed.*)$", re.IGNORECASE)
    for stmt_idx, stmt in enumerate(tree.body):
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and _CLAIM_VAR_RE.match(stmt.targets[0].id)
        ):
            t_copy = ast.parse(code)
            orig_val = t_copy.body[stmt_idx].value  # type: ignore[attr-defined]
            t_copy.body[stmt_idx].value = ast.BinOp(  # type: ignore[attr-defined]
                left=orig_val, op=ast.Add(), right=ast.Constant(value=997)
            )
            try:
                mutated_codes.append(ast.unparse(t_copy))
            except Exception:  # noqa: BLE001
                continue
            if len(mutated_codes) >= max_mutations:
                break
    return mutated_codes


def check_boolean_counterfactual_sensitivity(
    code: str,
    timeout_s: float = 2.0,
    max_mutations: int = 3,
) -> tuple[bool, str]:
    """Behavioral anti-tautology test for boolean SymPy scripts returning `True`.

    Perturbs problem constants (or `rhs`/`claimed*`) and re-executes in the sandbox.
    If at least one perturbation flips `result` away from `True` (or raises), the script
    genuinely depends on the problem statement; if ALL perturbations still return `True`,
    it is flagged as `counterfactual_invariant` (a tautology).
    """
    mutations = _generate_counterfactual_mutations(code, max_mutations=max_mutations)
    if not mutations:
        return True, "no_mutable_targets"

    pool = _get_pool()
    any_executed = False
    for m_code in mutations:
        payload = pool.run(m_code, "True", "bool_eq", timeout_s)
        if not payload.get("exec_ok"):
            # Perturbation broke a domain/assumption -> depends on input
            return True, "flipped_or_errored"
        any_executed = True
        if not payload.get("match"):
            # Result flipped away from True!
            return True, "flipped"
    if any_executed:
        return False, "counterfactual_invariant"
    return True, "no_exec"


def _strip_symbol_assumptions(val: Any, sp: Any) -> Any:
    """Canonicalize sp.Symbol assumptions (e.g. Symbol('x', real=True) -> Symbol('x'))
    so equivalent expressions with different assumptions compare equal."""
    if isinstance(val, (bool, int, float, complex, str, bytes, type(None))):
        return val
    if isinstance(val, dict):
        return {_strip_symbol_assumptions(k, sp): _strip_symbol_assumptions(v, sp) for k, v in val.items()}
    if isinstance(val, list):
        return [_strip_symbol_assumptions(x, sp) for x in val]
    if isinstance(val, tuple):
        return tuple(_strip_symbol_assumptions(x, sp) for x in val)
    if isinstance(val, (set, frozenset)):
        return type(val)(_strip_symbol_assumptions(x, sp) for x in val)
    if hasattr(sp, "MatrixBase") and isinstance(val, sp.MatrixBase):
        try:
            return val.applyfunc(lambda el: _strip_symbol_assumptions(el, sp))
        except Exception:  # noqa: BLE001
            return val
    if hasattr(sp, "Basic") and isinstance(val, sp.Basic):
        try:
            syms = [s for s in val.atoms(sp.Symbol) if type(s) is sp.Symbol and s.assumptions0]
            if syms:
                return val.subs({s: sp.Symbol(s.name) for s in syms})
        except Exception:  # noqa: BLE001
            pass
    return val


def _is_tuple_like(val: Any, sp: Any) -> bool:
    if isinstance(val, (tuple, list)):
        return True
    if hasattr(sp, "Tuple") and isinstance(val, sp.Tuple):
        return True
    return False


def _is_set_like(val: Any, sp: Any) -> bool:
    if isinstance(val, (set, frozenset)):
        return True
    if hasattr(sp, "FiniteSet") and isinstance(val, sp.FiniteSet):
        return True
    return False


def _is_scalar_expr(val: Any, sp: Any) -> bool:
    if isinstance(val, bool) or (hasattr(sp, "logic") and isinstance(val, sp.logic.boolalg.BooleanAtom)):
        return False
    if isinstance(val, (int, float, complex)):
        return True
    if hasattr(sp, "Expr") and isinstance(val, sp.Expr):
        return True
    return False


def _canonical_set_items(val: Any, sp: Any) -> list[Any]:
    if _is_tuple_like(val, sp) or _is_set_like(val, sp):
        return list(val)
    return [val]


def _sets_equiv(res: Any, exp: Any, sp: Any) -> bool:
    # Delegate non-finite SymPy Sets (Interval, Union, Complement, ImageSet) or
    # Relationals/Booleans to _ineq_equiv (.as_set() + symmetric_difference == EmptySet).
    def _is_nonfinite_set_or_rel(v: Any) -> bool:
        if hasattr(sp, "Set") and isinstance(v, sp.Set) and not isinstance(v, sp.FiniteSet):
            return True
        if hasattr(sp, "Relational") and isinstance(v, sp.Relational):
            return True
        if hasattr(sp, "logic") and isinstance(v, sp.logic.boolalg.Boolean) and not isinstance(v, sp.logic.boolalg.BooleanAtom):
            return True
        return False

    if _is_nonfinite_set_or_rel(res) or _is_nonfinite_set_or_rel(exp):
        return _ineq_equiv(res, exp, sp)
    try:
        r_items = _canonical_set_items(res, sp)
        e_items = _canonical_set_items(exp, sp)
        if len(r_items) != len(e_items):
            return False
        matched = [False] * len(e_items)
        for ri in r_items:
            found = False
            for j, ej in enumerate(e_items):
                if matched[j]:
                    continue
                if _expr_equiv(ri, ej, sp):
                    matched[j] = True
                    found = True
                    break
            if not found:
                return False
        return True
    except Exception:  # noqa: BLE001
        return False


def _numeric_close(rv: complex, ev: complex, rtol: float = 1e-6, atol: float = 1e-8) -> bool:
    if not (math.isfinite(rv.real) and math.isfinite(rv.imag) and math.isfinite(ev.real) and math.isfinite(ev.imag)):
        return False
    return abs(rv - ev) <= max(atol, rtol * max(1.0, abs(rv), abs(ev)))


def _numeric_equiv(res: Any, exp: Any, sp: Any) -> bool:
    """Numeric equivalence check for constant expressions (including Float vs Rational)
    and multi-point deterministic probing for symbolic expressions with identical free symbols."""
    try:
        r_expr = sp.sympify(res)
        e_expr = sp.sympify(exp)
    except Exception:  # noqa: BLE001
        return False

    if not (hasattr(r_expr, "free_symbols") and hasattr(e_expr, "free_symbols")):
        return False

    r_syms = sorted(r_expr.free_symbols, key=lambda s: str(s))
    e_syms = sorted(e_expr.free_symbols, key=lambda s: str(s))

    # Constant expressions (no free symbols)
    if not r_syms and not e_syms:
        try:
            rv = complex(sp.N(r_expr, 30))
            ev = complex(sp.N(e_expr, 30))
            return _numeric_close(rv, ev)
        except Exception:  # noqa: BLE001
            return False

    # Symbolic expressions with identical free symbol names: multi-point probing
    if [str(s) for s in r_syms] != [str(s) for s in e_syms]:
        return False

    # Deterministic non-integer positive test points avoiding 0, 1, and common poles
    probe_grid = [
        (1.37, 2.19, 3.41, 4.73, 5.89, 1.63, 2.83),
        (2.11, 3.53, 1.79, 5.21, 2.47, 4.13, 3.17),
        (3.29, 1.43, 4.67, 2.31, 1.91, 5.47, 2.09),
        (4.51, 2.77, 1.57, 3.89, 4.19, 2.63, 5.03),
        (5.13, 4.07, 2.93, 1.83, 3.61, 1.29, 4.37),
    ]
    valid_points = 0
    for row in probe_grid:
        r_subs = {sym: sp.Float(row[i % len(row)]) for i, sym in enumerate(r_syms)}
        e_subs = {sym: sp.Float(row[i % len(row)]) for i, sym in enumerate(e_syms)}
        try:
            rv = complex(sp.N(r_expr.subs(r_subs), 20))
            ev = complex(sp.N(e_expr.subs(e_subs), 20))
        except Exception:  # noqa: BLE001
            continue
        if not (math.isfinite(rv.real) and math.isfinite(rv.imag) and math.isfinite(ev.real) and math.isfinite(ev.imag)):
            continue
        valid_points += 1
        if not _numeric_close(rv, ev):
            return False
    return valid_points >= 3


def _dict_vs_container_equiv(d: dict[Any, Any], other: Any, sp: Any) -> bool:
    """Handle common SymPy solve/linsolve/nonlinsolve representation equivalences:
    1) Symbol-keyed dict `{u: a, v: b}` vs ordered tuple/list `(a, b)` (sorted by symbol name)
    2) Value-keyed dict `{x1: y1, x2: y2}` vs list/set of 2-tuples `[(x1, y1), (x2, y2)]`
    """
    if not _is_tuple_like(other, sp) and not _is_set_like(other, sp):
        return False
    items = list(other)

    # Case 1: Symbol-keyed dict `{u: -2/5, v: 34/5}` vs tuple/list `(-2/5, 34/5)`
    if _is_tuple_like(other, sp) and len(d) == len(items) and d:
        if all(hasattr(sp, "Symbol") and isinstance(k, sp.Symbol) for k in d.keys()):
            if not any(isinstance(it, dict) for it in items):
                ordered_vals = [d[k] for k in sorted(d.keys(), key=lambda s: str(s))]
                if all(_expr_equiv(a, b, sp) for a, b in zip(ordered_vals, items)):
                    return True

    # Case 2: Value-keyed dict `{x1: y1, x2: y2}` vs collection of 2-tuples `[(x1, y1), (x2, y2)]`
    if len(d) == len(items) and d:
        if all(_is_tuple_like(it, sp) and len(it) == 2 for it in items):
            d_pairs = [(k, v) for k, v in d.items()]
            o_pairs = [(it[0], it[1]) for it in items]
            if _sets_equiv(d_pairs, o_pairs, sp):
                return True

    return False


def _list_of_dicts_vs_tuples_equiv(dicts_list: list[dict[Any, Any]], other: Any, sp: Any) -> bool:
    """Compare `[{'x': 1, 'y': 2}, ...]` against `[(1, 2), ...]` or `FiniteSet(Tuple(1, 2), ...)`."""
    if not dicts_list or not all(isinstance(d, dict) for d in dicts_list):
        return False
    if not (_is_tuple_like(other, sp) or _is_set_like(other, sp)):
        return False
    other_items = list(other)
    if len(dicts_list) != len(other_items):
        return False
    if not all(_is_tuple_like(it, sp) for it in other_items):
        return False
    keys = sorted(dicts_list[0].keys(), key=lambda s: str(s))
    if not all(sorted(d.keys(), key=lambda s: str(s)) == keys for d in dicts_list):
        return False
    dict_tuples = [tuple(d[k] for k in keys) for d in dicts_list]
    other_tuples = [tuple(it) for it in other_items]
    return _sets_equiv(dict_tuples, other_tuples, sp)


def _expr_equiv(res: Any, exp: Any, sp: Any) -> bool:
    res = _strip_symbol_assumptions(res, sp)
    exp = _strip_symbol_assumptions(exp, sp)

    # Handle exact booleans cleanly (True == 1 in Python, so guard!)
    is_res_bool = isinstance(res, bool) or (hasattr(sp, "logic") and isinstance(res, sp.logic.boolalg.BooleanAtom))
    is_exp_bool = isinstance(exp, bool) or (hasattr(sp, "logic") and isinstance(exp, sp.logic.boolalg.BooleanAtom))
    if is_res_bool or is_exp_bool:
        return is_res_bool and is_exp_bool and bool(res) == bool(exp)
    if res is None or exp is None:
        return res is None and exp is None
    if res == exp:
        return True

    # Matrices
    if hasattr(sp, "MatrixBase") and isinstance(res, sp.MatrixBase) and isinstance(exp, sp.MatrixBase):
        if res.shape != exp.shape:
            return False
        try:
            return all(_expr_equiv(res[i, j], exp[i, j], sp) for i in range(res.rows) for j in range(res.cols))
        except Exception:  # noqa: BLE001
            return False

    # Unwrap single-element FiniteSet(Tuple(...)) / [elem] / (elem,) vs non-container or Tuple
    if _is_set_like(res, sp) and len(res) == 1 and not _is_set_like(exp, sp):
        single = next(iter(res))
        if _expr_equiv(single, exp, sp):
            return True
    if _is_set_like(exp, sp) and len(exp) == 1 and not _is_set_like(res, sp):
        single = next(iter(exp))
        if _expr_equiv(res, single, sp):
            return True
    if _is_tuple_like(res, sp) and len(res) == 1 and not (_is_tuple_like(exp, sp) or _is_set_like(exp, sp)):
        return _expr_equiv(res[0], exp, sp)
    if _is_tuple_like(exp, sp) and len(exp) == 1 and not (_is_tuple_like(res, sp) or _is_set_like(res, sp)):
        return _expr_equiv(res, exp[0], sp)

    # Tuples / lists / sp.Tuple
    if _is_tuple_like(res, sp) and _is_tuple_like(exp, sp):
        if len(res) != len(exp):
            return False
        if all(_expr_equiv(a, b, sp) for a, b in zip(res, exp)):
            return True
        # Also allow list-of-dicts vs list-of-tuples
        if all(isinstance(d, dict) for d in res) and _list_of_dicts_vs_tuples_equiv(list(res), exp, sp):
            return True
        if all(isinstance(d, dict) for d in exp) and _list_of_dicts_vs_tuples_equiv(list(exp), res, sp):
            return True
        return False

    # FiniteSet / set vs FiniteSet / set OR vs list/tuple (e.g. solveset vs solve)
    if _is_set_like(res, sp) and (_is_set_like(exp, sp) or _is_tuple_like(exp, sp)):
        if _is_tuple_like(exp, sp) and all(isinstance(d, dict) for d in exp):
            if _list_of_dicts_vs_tuples_equiv(list(exp), res, sp):
                return True
        return _sets_equiv(res, exp, sp)
    if _is_set_like(exp, sp) and _is_tuple_like(res, sp):
        if all(isinstance(d, dict) for d in res):
            if _list_of_dicts_vs_tuples_equiv(list(res), exp, sp):
                return True
        return _sets_equiv(res, exp, sp)

    # Dicts (dict vs dict, or dict vs tuple/list-of-tuples)
    if isinstance(res, dict) and isinstance(exp, dict):
        return _dicts_equiv(res, exp, sp)
    if isinstance(res, dict) and (_is_tuple_like(exp, sp) or _is_set_like(exp, sp)):
        return _dict_vs_container_equiv(res, exp, sp)
    if isinstance(exp, dict) and (_is_tuple_like(res, sp) or _is_set_like(res, sp)):
        return _dict_vs_container_equiv(exp, res, sp)

    # SymPy Equality vs Equality OR Equality vs RHS expression (common in ODE/solve)
    if hasattr(sp, "Equality"):
        if isinstance(res, sp.Equality) and isinstance(exp, sp.Equality):
            try:
                return _expr_equiv(res.lhs, exp.lhs, sp) and _expr_equiv(res.rhs, exp.rhs, sp)
            except Exception:  # noqa: BLE001
                return str(res) == str(exp)
        if isinstance(res, sp.Equality) and not isinstance(exp, sp.Equality):
            return _expr_equiv(res.rhs, exp, sp)
        if isinstance(exp, sp.Equality) and not isinstance(res, sp.Equality):
            return _expr_equiv(res, exp.rhs, sp)

    # SymPy expressions: layered symbolic + numeric equivalence
    if _is_scalar_expr(res, sp) and _is_scalar_expr(exp, sp):
        try:
            diff = res - exp
            if diff == 0:
                return True
            if sp.simplify(diff) == 0:
                return True
        except Exception:  # noqa: BLE001
            diff = None
        try:
            if hasattr(res, "equals") and res.equals(exp) is True:
                return True
        except Exception:  # noqa: BLE001
            pass
        if diff is not None:
            for fn in (sp.trigsimp, sp.radsimp, sp.cancel, lambda e: sp.expand_log(e, force=True)):
                try:
                    if fn(diff) == 0:
                        return True
                except Exception:  # noqa: BLE001
                    pass
        if _numeric_equiv(res, exp, sp):
            return True

    try:
        return str(sp.simplify(res)) == str(sp.simplify(exp))
    except Exception:  # noqa: BLE001
        return str(res) == str(exp)


def _dicts_equiv(res: Any, exp: Any, sp: Any) -> bool:
    if _is_tuple_like(res, sp) and len(res) == 1 and isinstance(res[0], dict):
        res = res[0]
    if _is_tuple_like(exp, sp) and len(exp) == 1 and isinstance(exp[0], dict):
        exp = exp[0]
    if not isinstance(res, dict) or not isinstance(exp, dict):
        if isinstance(res, dict) and (_is_tuple_like(exp, sp) or _is_set_like(exp, sp)):
            return _dict_vs_container_equiv(res, exp, sp)
        if isinstance(exp, dict) and (_is_tuple_like(res, sp) or _is_set_like(res, sp)):
            return _dict_vs_container_equiv(exp, res, sp)
        return False
    if len(res) != len(exp):
        return False
    used_keys: set[Any] = set()
    for rk, rv in res.items():
        found = False
        for ek, ev in exp.items():
            if ek in used_keys:
                continue
            key_ok = (rk == ek) or (str(rk) == str(ek)) or _expr_equiv(rk, ek, sp)
            if key_ok and _expr_equiv(rv, ev, sp):
                used_keys.add(ek)
                found = True
                break
        if not found:
            return False
    return True


def _ode_equiv(res: Any, exp: Any, sp: Any) -> bool:
    """Compare ODE solutions, allowing equivalent integration-constant parameterizations
    (e.g. C1*exp(2*x) vs 3*C1*exp(2*x), or C1/C2 swapping)."""
    r = _strip_symbol_assumptions(res, sp)
    e = _strip_symbol_assumptions(exp, sp)
    if str(r) == str(e) or _expr_equiv(r, e, sp):
        return True

    # Unwrap Eq(y(x), rhs)
    if hasattr(sp, "Equality"):
        if isinstance(r, sp.Equality):
            r = r.rhs
        if isinstance(e, sp.Equality):
            e = e.rhs
    if not (_is_scalar_expr(r, sp) and _is_scalar_expr(e, sp)):
        return False

    try:
        r_expr = sp.sympify(r)
        e_expr = sp.sympify(e)
        r_consts = sorted([s for s in r_expr.free_symbols if re.fullmatch(r"C\d+", s.name)], key=lambda s: s.name)
        e_consts = sorted([s for s in e_expr.free_symbols if re.fullmatch(r"C\d+", s.name)], key=lambda s: s.name)
        if not r_consts or len(r_consts) != len(e_consts):
            return False

        # Independent variable(s)
        indep = [s for s in (r_expr.free_symbols | e_expr.free_symbols) if not re.fullmatch(r"C\d+", s.name)]

        # 1-constant affine family: r = r_p + C1 * r_h, e = e_p + C1 * e_h
        if len(r_consts) == 1:
            rc, ec = r_consts[0], e_consts[0]
            r_h = sp.diff(r_expr, rc)
            e_h = sp.diff(e_expr, ec)
            if sp.diff(r_h, rc) == 0 and sp.diff(e_h, ec) == 0 and r_h != 0 and e_h != 0:
                ratio = sp.simplify(r_h / e_h)
                if all(sp.simplify(sp.diff(ratio, v)) == 0 for v in indep):
                    r_p = r_expr.subs(rc, 0)
                    e_p = e_expr.subs(ec, 0)
                    p_diff = sp.simplify(r_p - e_p)
                    if p_diff == 0:
                        return True
                    p_ratio = sp.simplify(p_diff / e_h)
                    if all(sp.simplify(sp.diff(p_ratio, v)) == 0 for v in indep):
                        return True

        # 2-constant check: allow swapping C1 <-> C2 (and/or sign flip)
        if len(r_consts) == 2:
            c1, c2 = r_consts[0], r_consts[1]
            e1, e2 = e_consts[0], e_consts[1]
            for s1 in (1, -1):
                for s2 in (1, -1):
                    for map_pair in ({c1: s1 * e1, c2: s2 * e2}, {c1: s1 * e2, c2: s2 * e1}):
                        if _expr_equiv(r_expr.subs(map_pair, simultaneous=True), e_expr, sp):
                            return True
    except Exception:  # noqa: BLE001
        pass
    return False


def _ineq_equiv(res: Any, exp: Any, sp: Any) -> bool:
    """Compare SymPy inequality solutions (Set, Interval, Union, Relational, Boolean)."""
    res = _strip_symbol_assumptions(res, sp)
    exp = _strip_symbol_assumptions(exp, sp)
    if res == exp:
        return True
    try:
        r_set = res.as_set() if hasattr(res, "as_set") else res
        e_set = exp.as_set() if hasattr(exp, "as_set") else exp
        if hasattr(r_set, "symmetric_difference") and isinstance(r_set, sp.Set) and isinstance(e_set, sp.Set):
            if r_set == e_set:
                return True
            diff = r_set.symmetric_difference(e_set)
            if diff is sp.EmptySet or diff == sp.EmptySet:
                return True
            if sp.simplify(diff) == sp.EmptySet:
                return True
    except Exception:  # noqa: BLE001
        pass
    try:
        if hasattr(sp, "Relational") and isinstance(res, sp.Relational) and isinstance(exp, sp.Relational):
            return bool(sp.simplify(res.lhs - res.rhs - (exp.lhs - exp.rhs)) == 0 and res.rel_op == exp.rel_op)
    except Exception:  # noqa: BLE001
        pass
    return _expr_equiv(res, exp, sp)


def _eval_mode_match(res: Any, exp: Any, eval_mode: str, sp: Any) -> bool:
    if eval_mode == "bool_eq":
        if isinstance(res, (bool, sp.logic.boolalg.BooleanAtom)):
            return bool(res) == bool(exp)
        return False
    if eval_mode == "expr_eq":
        return _expr_equiv(res, exp, sp)
    if eval_mode == "set_eq":
        return _sets_equiv(res, exp, sp)
    if eval_mode == "dict_eq":
        return _dicts_equiv(res, exp, sp)
    if eval_mode == "ineq_eq":
        return _ineq_equiv(res, exp, sp)
    if eval_mode == "ode_eq":
        return _ode_equiv(res, exp, sp)
    if eval_mode == "exact":
        is_r_bool = isinstance(res, bool) or (hasattr(sp, "logic") and isinstance(res, sp.logic.boolalg.BooleanAtom))
        is_e_bool = isinstance(exp, bool) or (hasattr(sp, "logic") and isinstance(exp, sp.logic.boolalg.BooleanAtom))
        if is_r_bool != is_e_bool:
            return False
        if str(res).strip() == str(exp).strip() or res == exp:
            return True
        # For non-primitive SymPy containers/expressions labeled `exact`, allow symbolic equivalence
        if not isinstance(exp, (int, str, bool)):
            return _expr_equiv(res, exp, sp)
        return False
    return _expr_equiv(res, exp, sp)


_PY_BUILTINS = {
    "True", "False", "None", "set", "dict", "list", "tuple", "frozenset",
    "complex", "float", "int", "str", "bool", "abs", "min", "max", "sum",
}


def _eval_expected_repr(expected_repr: str, model_ns: dict[str, Any], base_sp_vars: dict[str, Any], base_syms: dict[str, Any], sp: Any) -> Any:
    """Safely evaluate `expected_repr` in an isolated SymPy namespace so model variables
    (e.g. `E = 5`, `I = 2`, `x = 10`) can NEVER shadow SymPy constants or ground-truth symbols."""
    eval_ns: dict[str, Any] = dict(base_sp_vars)
    eval_ns.update(base_syms)
    eval_ns["sp"] = sp
    eval_ns["sympy"] = sp

    # Only import user-defined sp.Function subclasses from model_ns when not shadowing SymPy
    for k_name, v_val in model_ns.items():
        if k_name.startswith("__") or k_name == "result" or k_name in base_sp_vars:
            continue
        if isinstance(v_val, type) and issubclass(v_val, sp.Function):
            eval_ns[k_name] = v_val

    # Populate any remaining undefined identifiers in expected_repr as sp.Function or sp.Symbol
    try:
        tree = ast.parse(expected_repr, mode="eval")
        called_names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                called_names.add(node.func.id)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id not in eval_ns and node.id not in _PY_BUILTINS:
                if node.id in called_names:
                    eval_ns[node.id] = sp.Function(node.id)
                else:
                    eval_ns[node.id] = sp.Symbol(node.id)
    except SyntaxError:
        pass

    return eval(expected_repr, eval_ns)  # noqa: S307


def _type_bucket(val: Any, sp: Any) -> str:
    if val is None:
        return "none"
    if isinstance(val, bool) or (hasattr(sp, "logic") and isinstance(val, sp.logic.boolalg.BooleanAtom)):
        return "bool"
    if hasattr(sp, "MatrixBase") and isinstance(val, sp.MatrixBase):
        return f"matrix:{val.shape}"
    if isinstance(val, dict):
        return "dict"
    if hasattr(sp, "Set") and isinstance(val, sp.Set) and not isinstance(val, sp.FiniteSet):
        return "set_interval"
    if _is_set_like(val, sp) or _is_tuple_like(val, sp):
        return "collection"
    if hasattr(sp, "Equality") and isinstance(val, sp.Equality):
        return "scalar"
    if _is_scalar_expr(val, sp):
        return "scalar"
    return type(val).__name__


def _classify_mismatch_verdict(res: Any, exp: Any, eval_mode: str, sp: Any) -> tuple[str, str]:
    """Distinguish unambiguous math errors (`DEFINITE_FAIL`) from format/container
    mismatches (`AMBIGUOUS`) so offline DPO never trains on false negatives."""
    if res is None:
        return "DEFINITE_FAIL", "returned_none"
    if eval_mode == "bool_eq" or (eval_mode == "exact" and isinstance(exp, (int, str, bool))):
        return "DEFINITE_FAIL", f"{eval_mode}_mismatch"

    rb = _type_bucket(res, sp)
    eb = _type_bucket(exp, sp)
    if rb == eb:
        return "DEFINITE_FAIL", f"value_mismatch:{rb}"
    # Unwrapping single-element collection vs scalar is already handled in _expr_equiv;
    # empty collection [] vs non-empty scalar/collection is a definite miss
    if rb == "collection" and len(list(res)) == 0:
        return "DEFINITE_FAIL", "empty_collection"
    return "AMBIGUOUS", f"type_mismatch:{rb}_vs_{eb}"


def _build_base_syms(sp: Any) -> dict[str, Any]:
    return {
        name: sp.Symbol(name)
        for name in (
            "x", "y", "z", "t", "n", "k", "a", "b", "c", "d",
            "m", "p", "q", "r", "s", "u", "v", "w", "C1", "C2", "C3",
        )
    }


def _eval_worker(
    code: str,
    expected_repr: str | None,
    eval_mode: str,
    conn: Any,
) -> None:
    try:
        import sympy as sp

        ns: dict[str, Any] = {}
        exec(code, ns)  # noqa: S102
        if "result" not in ns:
            conn.send({
                "exec_ok": False,
                "match": False,
                "error": "missing_result",
                "result_repr": None,
                "verdict": "DEFINITE_FAIL",
                "verdict_reason": "missing_result",
            })
            return

        res = ns["result"]
        res_repr = repr(res)

        if expected_repr is None:
            conn.send({
                "exec_ok": True,
                "match": True,
                "error": None,
                "result_repr": res_repr,
                "verdict": "PASS",
                "verdict_reason": "exec_only_ok",
            })
            return

        exp = _eval_expected_repr(expected_repr, ns, dict(vars(sp)), _build_base_syms(sp), sp)
        ok = _eval_mode_match(res, exp, eval_mode, sp)
        if ok:
            verdict, v_reason = "PASS", "verified_match"
        else:
            verdict, v_reason = _classify_mismatch_verdict(res, exp, eval_mode, sp)

        conn.send(
            {
                "exec_ok": True,
                "match": bool(ok),
                "error": None if ok else f"mismatch: got={res_repr[:120]} exp={repr(exp)[:120]}",
                "result_repr": res_repr,
                "verdict": verdict,
                "verdict_reason": v_reason,
            }
        )
    except Exception as exc:  # noqa: BLE001
        conn.send(
            {
                "exec_ok": False,
                "match": False,
                "error": f"{type(exc).__name__}: {exc}",
                "result_repr": None,
                "verdict": "DEFINITE_FAIL",
                "verdict_reason": f"runtime_error:{type(exc).__name__}",
            }
        )
    finally:
        conn.close()


def _persistent_worker_loop(req_conn: Any) -> None:
    """Long-lived spawned worker that imports sympy ONCE and serves verification requests."""
    import sympy as sp

    base_sp_vars = dict(vars(sp))
    base_syms = _build_base_syms(sp)
    # Signal readiness AFTER cold-starting Python and importing SymPy so the first
    # task's timeout_s budget is never consumed by worker startup.
    req_conn.send("READY")

    while True:
        try:
            msg = req_conn.recv()
        except EOFError:
            break
        if msg is None:
            break
        code, expected_repr, eval_mode = msg
        try:
            ns: dict[str, Any] = {}
            exec(code, ns)  # noqa: S102
            if "result" not in ns:
                req_conn.send({
                    "exec_ok": False,
                    "match": False,
                    "error": "missing_result",
                    "result_repr": None,
                    "verdict": "DEFINITE_FAIL",
                    "verdict_reason": "missing_result",
                })
                continue

            res = ns["result"]
            res_repr = repr(res)

            if expected_repr is None:
                req_conn.send({
                    "exec_ok": True,
                    "match": True,
                    "error": None,
                    "result_repr": res_repr,
                    "verdict": "PASS",
                    "verdict_reason": "exec_only_ok",
                })
                continue

            exp = _eval_expected_repr(expected_repr, ns, base_sp_vars, base_syms, sp)
            ok = _eval_mode_match(res, exp, eval_mode, sp)
            if ok:
                verdict, v_reason = "PASS", "verified_match"
            else:
                verdict, v_reason = _classify_mismatch_verdict(res, exp, eval_mode, sp)

            req_conn.send(
                {
                    "exec_ok": True,
                    "match": bool(ok),
                    "error": None if ok else f"mismatch: got={res_repr[:120]} exp={repr(exp)[:120]}",
                    "result_repr": res_repr,
                    "verdict": verdict,
                    "verdict_reason": v_reason,
                }
            )
        except Exception as exc:  # noqa: BLE001
            req_conn.send(
                {
                    "exec_ok": False,
                    "match": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "result_repr": None,
                    "verdict": "DEFINITE_FAIL",
                    "verdict_reason": f"runtime_error:{type(exc).__name__}",
                }
            )


class _WorkerSlot:
    def __init__(self) -> None:
        self.ctx = mp.get_context("spawn")
        self.parent_conn: Any = None
        self.proc: Any = None
        self._start()

    def _start(self) -> None:
        self.parent_conn, child_conn = self.ctx.Pipe(duplex=True)
        self.proc = self.ctx.Process(target=_persistent_worker_loop, args=(child_conn,), daemon=True)
        self.proc.start()
        child_conn.close()
        # Wait for worker to finish importing SymPy before accepting timed jobs
        if self.parent_conn.poll(30.0):
            try:
                _ = self.parent_conn.recv()
            except Exception:  # noqa: BLE001
                pass

    def close(self) -> None:
        try:
            if self.parent_conn is not None:
                self.parent_conn.send(None)
                self.parent_conn.close()
        except Exception:  # noqa: BLE001
            pass
        if self.proc is not None and self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(timeout=0.5)
            if self.proc.is_alive():
                self.proc.kill()

    def restart(self) -> None:
        self.close()
        self._start()

    def run(self, code: str, expected_repr: str | None, eval_mode: str, timeout_s: float) -> dict[str, Any]:
        if self.proc is None or not self.proc.is_alive():
            self.restart()
        try:
            self.parent_conn.send((code, expected_repr, eval_mode))
            if self.parent_conn.poll(timeout_s):
                return self.parent_conn.recv()
            self.restart()
            return {
                "exec_ok": False,
                "match": False,
                "error": f"timeout_{timeout_s}s",
                "result_repr": None,
                "verdict": "DEFINITE_FAIL",
                "verdict_reason": f"timeout_{timeout_s}s",
            }
        except Exception as exc:  # noqa: BLE001
            self.restart()
            return {
                "exec_ok": False,
                "match": False,
                "error": f"worker_error:{exc}",
                "result_repr": None,
                "verdict": "DEFINITE_FAIL",
                "verdict_reason": "worker_error",
            }


class _SymPyWorkerPool:
    def __init__(self, size: int = 4) -> None:
        self._size = size
        self._q: queue.Queue[_WorkerSlot] = queue.Queue()
        self._lock = threading.Lock()
        self._created = 0
        self._all_slots: list[_WorkerSlot] = []
        atexit.register(self.shutdown)

    def _acquire(self) -> _WorkerSlot:
        try:
            return self._q.get_nowait()
        except queue.Empty:
            with self._lock:
                if self._created < self._size:
                    slot = _WorkerSlot()
                    self._created += 1
                    self._all_slots.append(slot)
                    return slot
            return self._q.get()

    def run(self, code: str, expected_repr: str | None, eval_mode: str, timeout_s: float) -> dict[str, Any]:
        slot = self._acquire()
        try:
            return slot.run(code, expected_repr, eval_mode, timeout_s)
        finally:
            self._q.put(slot)

    def shutdown(self) -> None:
        for s in self._all_slots:
            s.close()
        self._all_slots.clear()


_GLOBAL_POOL: _SymPyWorkerPool | None = None
_POOL_LOCK = threading.Lock()


def configure_worker_pool(size: int) -> None:
    """Resize the global persistent SymPy worker pool (safe to call before parallel verification)."""
    global _GLOBAL_POOL
    size = max(1, int(size))
    with _POOL_LOCK:
        if _GLOBAL_POOL is not None:
            if _GLOBAL_POOL._size == size:
                return
            _GLOBAL_POOL.shutdown()
        _GLOBAL_POOL = _SymPyWorkerPool(size=size)


def _get_pool() -> _SymPyWorkerPool:
    global _GLOBAL_POOL
    if _GLOBAL_POOL is None:
        with _POOL_LOCK:
            if _GLOBAL_POOL is None:
                default_size = int(os.environ.get("SYMPY_VERIFY_WORKERS", "4"))
                _GLOBAL_POOL = _SymPyWorkerPool(size=max(1, default_size))
    return _GLOBAL_POOL


def verify_sympy_code(
    code: str,
    expected_repr: str | None = None,
    eval_mode: str = "expr_eq",
    timeout_s: float = 3.0,
    require_sympy_verify: bool = False,
    check_counterfactual: bool = False,
    forbid_caret: bool = True,
    forbid_float_div: bool = False,
) -> dict[str, Any]:
    """Verify a SymPy Python code snippet with AST checks and timeout-isolated execution.

    Returns a dict including `verdict` in {"PASS", "AMBIGUOUS", "DEFINITE_FAIL"} and
    `verdict_reason` for zero-noise offline DPO pair filtering.
    """
    cleaned = strip_markdown_fences(code)
    result: dict[str, Any] = {
        "syntax_ok": False,
        "caret_error": False,
        "float_div_warning": False,
        "verify_anti_shortcut_ok": True,
        "exec_ok": False,
        "match": False,
        "error": None,
        "result_repr": None,
        "verdict": "DEFINITE_FAIL",
        "verdict_reason": "unverified",
    }

    if not cleaned:
        result["error"] = "empty_code"
        result["verdict_reason"] = "empty_code"
        return result

    result["caret_error"] = has_caret_operator(cleaned)
    if forbid_caret and result["caret_error"]:
        result["error"] = "caret_operator_used"

    try:
        ast.parse(cleaned)
        result["syntax_ok"] = True
    except SyntaxError as exc:
        result["error"] = f"SyntaxError: {exc.msg}"
        result["verdict_reason"] = "syntax_error"
        return result

    result["float_div_warning"] = has_bare_float_division(cleaned)

    if require_sympy_verify:
        anti_ok, anti_msg = check_verify_solution_uses_sympy(cleaned)
        result["verify_anti_shortcut_ok"] = anti_ok
        if not anti_ok:
            result["error"] = anti_msg
            result["verdict_reason"] = f"anti_shortcut:{anti_msg}"
            return result

    payload = _get_pool().run(cleaned, expected_repr, eval_mode, timeout_s)
    result.update(payload)
    if forbid_caret and result["caret_error"]:
        result["match"] = False
        result["error"] = f"caret_operator_used ({result['error']})"
        result["verdict"] = "DEFINITE_FAIL"
        result["verdict_reason"] = "caret_operator_used"
    elif forbid_float_div and result["float_div_warning"]:
        result["match"] = False
        result["error"] = f"bare_float_division ({result['error']})"
        result["verdict"] = "DEFINITE_FAIL"
        result["verdict_reason"] = "bare_float_division"
    elif (
        check_counterfactual
        and eval_mode == "bool_eq"
        and result["verdict"] == "PASS"
        and result.get("result_repr") == "True"
    ):
        cf_ok, cf_msg = check_boolean_counterfactual_sensitivity(cleaned, timeout_s=min(timeout_s, 2.0))
        result["counterfactual_ok"] = cf_ok
        if not cf_ok:
            result["verify_anti_shortcut_ok"] = False
            result["match"] = False
            result["error"] = cf_msg
            result["verdict"] = "DEFINITE_FAIL"
            result["verdict_reason"] = f"anti_shortcut:{cf_msg}"
    return result


def dedup_hash(row: dict[str, Any]) -> str:
    """Compute a normalized deduplication hash for a dataset row."""
    task_type = row.get("task_type", "sympy_translate")
    lang = row.get("lang", "en")
    code = normalize_code(row.get("sympy_code", ""))
    sol = re.sub(r"\s+", " ", row.get("text_solution", "").strip().lower())
    key = f"{task_type}|{lang}|{code}|{sol[:200]}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def problem_hash(row: dict[str, Any]) -> str:
    """Cross-language/task hash on canonical math content to reduce train/test leakage."""
    sol = re.sub(r"[^a-z0-9]+", "", row.get("text_solution", "").lower())
    code = re.sub(r"[^a-z0-9]+", "", row.get("sympy_code", "").lower())
    # Drop common sympy boilerplate
    code = code.replace("importsympyassp", "").replace("result", "")
    key = f"{code}|{sol[:120]}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def audit_dataset(path: Path, timeout_s: float = 3.0) -> int:
    rows = load_jsonl(path)
    total = len(rows)
    ok_count = 0
    by_task: dict[str, Counter[str]] = defaultdict(Counter)
    by_lang: Counter[str] = Counter()
    by_cat: Counter[str] = Counter()
    by_diff: Counter[str] = Counter()
    by_level: Counter[str] = Counter()
    by_complexity: Counter[str] = Counter()
    by_skill: Counter[str] = Counter()
    failures: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    skeleton_counts: Counter[str] = Counter()
    dups = 0
    float_div_warnings = 0

    for row in rows:
        tid = row.get("id", "?")
        task_type = row.get("task_type", "sympy_translate")
        lang = row.get("lang", "en")
        cat = row.get("topic") or row.get("category", "?")
        diff = row.get("difficulty", "?")
        by_lang[lang] += 1
        by_cat[cat] += 1
        by_diff[diff] += 1
        if "level" in row:
            by_level[row["level"]] += 1
        if "complexity" in row:
            by_complexity[row["complexity"]] += 1
        if "skill" in row:
            by_skill[row["skill"]] += 1
        by_task[task_type]["total"] += 1

        h = dedup_hash(row)
        if h in seen_hashes:
            dups += 1
        seen_hashes.add(h)

        # Verify source/target SymPy code
        code = row.get("sympy_code", "")
        skeleton_counts[ast_skeleton_hash(code)] += 1
        if has_bare_float_division(code):
            float_div_warnings += 1

        eval_mode = row.get("eval_mode", "expr_eq")
        expected_repr = row.get("expected_repr")

        if task_type in {"sympy_explain", "sympy_to_math_solution", "word_to_equations"}:
            res = verify_sympy_code(code, expected_repr=None, eval_mode="exact", timeout_s=timeout_s)
            passed = res["syntax_ok"] and res["exec_ok"]
        elif task_type in {"sympy_verify_solution", "sympy_prove_identity"}:
            res = verify_sympy_code(
                code,
                expected_repr=expected_repr,
                eval_mode="bool_eq",
                timeout_s=timeout_s,
                require_sympy_verify=True,
            )
            passed = res["syntax_ok"] and res["exec_ok"] and res["match"] and res["verify_anti_shortcut_ok"]
        elif task_type == "sympy_verify_step":
            res = verify_sympy_code(
                code,
                expected_repr=expected_repr,
                eval_mode="exact",
                timeout_s=timeout_s,
                require_sympy_verify=True,
            )
            passed = res["syntax_ok"] and res["exec_ok"] and res["match"] and res["verify_anti_shortcut_ok"]
        else:
            res = verify_sympy_code(
                code,
                expected_repr=expected_repr,
                eval_mode=eval_mode,
                timeout_s=timeout_s,
            )
            passed = res["syntax_ok"] and res["exec_ok"] and res["match"]

        if passed:
            ok_count += 1
            by_task[task_type]["passed"] += 1
        else:
            failures.append({"id": tid, "task_type": task_type, "lang": lang, "error": res["error"]})

    pct = (100.0 * ok_count / total) if total else 0.0
    print(f"=== Dataset Audit: {path} ===")
    print(f"Total rows:           {total}")
    print(f"Verified OK:          {ok_count}/{total} ({pct:.1f}%)")
    print(f"Duplicates:           {dups}")
    print(f"Unique AST skeletons: {len(skeleton_counts)}/{total}")
    print(f"Float-div warnings:   {float_div_warnings}")
    print(f"By language:          {dict(by_lang)}")
    if by_level:
        print(f"By level:             {dict(sorted(by_level.items()))}")
    if by_complexity:
        print(f"By complexity:        {dict(sorted(by_complexity.items()))}")
    if by_skill:
        print(f"By skill:             {dict(sorted(by_skill.items()))}")
    print(f"By difficulty:        {dict(by_diff)}")
    print("By task:")
    for t, c in sorted(by_task.items()):
        print(f"  {t:<24} {c['passed']:4d}/{c['total']:4d}")
    print(f"Topics/Categories ({len(by_cat)}): {dict(sorted(by_cat.items()))}")

    if failures:
        print(f"\nFailures ({len(failures)}):")
        for f in failures[:20]:
            print(f"  - {f['id']} [{f['task_type']}|{f['lang']}]: {f['error']}")
        if len(failures) > 20:
            print(f"  ... and {len(failures) - 20} more")

    return 0 if ok_count == total and dups == 0 else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True, help="JSONL dataset file to audit")
    parser.add_argument("--timeout", type=float, default=3.0, help="Per-sample execution timeout (s)")
    args = parser.parse_args()
    sys.exit(audit_dataset(args.audit, timeout_s=args.timeout))


if __name__ == "__main__":
    main()
