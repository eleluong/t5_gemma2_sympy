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
import multiprocessing as mp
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


def check_verify_solution_uses_sympy(code: str) -> tuple[bool, str]:
    """Ensure a `sympy_verify_solution` script actually performs SymPy work
    rather than hardcoding `result = True` / `result = False`."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error: {exc.msg}"

    # Reject trivial constant assignment to `result`
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "result":
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, bool):
                        return False, "hardcoded_bool_result"

    used_sympy = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr in _SYMPY_VERIFY_ATTRS:
                used_sympy = True
                break
            if isinstance(node.func, ast.Name) and node.func.id in _SYMPY_VERIFY_ATTRS:
                used_sympy = True
                break
        elif isinstance(node, ast.Compare):
            # Equality checks combined with SymPy imports are fine if we also saw a call
            pass

    if not used_sympy:
        return False, "no_sympy_verification_call"
    return True, "ok"


def _canonical_set_items(val: Any, sp: Any) -> list[Any]:
    if isinstance(val, (list, tuple, set, frozenset)):
        items = list(val)
    elif hasattr(sp, "FiniteSet") and isinstance(val, sp.FiniteSet):
        items = list(val)
    else:
        items = [val]
    return items


def _sets_equiv(res: Any, exp: Any, sp: Any) -> bool:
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


def _expr_equiv(res: Any, exp: Any, sp: Any) -> bool:
    # Handle exact booleans cleanly (True == 1 in Python, so guard!)
    if isinstance(res, bool) or isinstance(exp, bool):
        return type(res) is type(exp) and res == exp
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
    # Tuples / lists
    if isinstance(res, (tuple, list)) and isinstance(exp, (tuple, list)):
        if len(res) != len(exp):
            return False
        return all(_expr_equiv(a, b, sp) for a, b in zip(res, exp))
    # Dicts
    if isinstance(res, dict) and isinstance(exp, dict):
        return _dicts_equiv(res, exp, sp)
    # Unwrap single-element list/tuple/FiniteSet vs scalar (e.g. [5] vs 5)
    if hasattr(sp, "FiniteSet"):
        if isinstance(res, sp.FiniteSet) and len(res) == 1 and not isinstance(exp, (list, tuple, set, sp.Set)):
            return _expr_equiv(next(iter(res)), exp, sp)
        if isinstance(exp, sp.FiniteSet) and len(exp) == 1 and not isinstance(res, (list, tuple, set, sp.Set)):
            return _expr_equiv(res, next(iter(exp)), sp)
    if isinstance(res, (list, tuple)) and len(res) == 1 and not isinstance(exp, (list, tuple, set)):
        return _expr_equiv(res[0], exp, sp)
    if isinstance(exp, (list, tuple)) and len(exp) == 1 and not isinstance(res, (list, tuple, set)):
        return _expr_equiv(res, exp[0], sp)
    # SymPy Equality vs Equality OR Equality vs RHS expression (common in ODE/solve)
    if hasattr(sp, "Equality"):
        if isinstance(res, sp.Equality) and isinstance(exp, sp.Equality):
            try:
                return bool(sp.simplify(res.lhs - exp.lhs) == 0 and sp.simplify(res.rhs - exp.rhs) == 0)
            except Exception:  # noqa: BLE001
                return str(res) == str(exp)
        if isinstance(res, sp.Equality) and not isinstance(exp, sp.Equality):
            return _expr_equiv(res.rhs, exp, sp)
        if isinstance(exp, sp.Equality) and not isinstance(res, sp.Equality):
            return _expr_equiv(res, exp.rhs, sp)
    # SymPy expressions
    try:
        diff = sp.simplify(res - exp)
        if diff == 0:
            return True
    except Exception:  # noqa: BLE001
        pass
    try:
        if hasattr(res, "equals") and res.equals(exp) is True:
            return True
    except Exception:  # noqa: BLE001
        pass
    try:
        return str(sp.simplify(res)) == str(sp.simplify(exp))
    except Exception:  # noqa: BLE001
        return str(res) == str(exp)


def _dicts_equiv(res: Any, exp: Any, sp: Any) -> bool:
    if isinstance(res, (list, tuple)) and len(res) == 1 and isinstance(res[0], dict):
        res = res[0]
    if isinstance(exp, (list, tuple)) and len(exp) == 1 and isinstance(exp[0], dict):
        exp = exp[0]
    if not isinstance(res, dict) or not isinstance(exp, dict):
        return False
    if len(res) != len(exp):
        return False
    used_keys: set[Any] = set()
    for rk, rv in res.items():
        found = False
        for ek, ev in exp.items():
            if ek in used_keys:
                continue
            key_ok = (rk == ek) or (str(rk) == str(ek))
            if not key_ok:
                try:
                    key_ok = bool(sp.simplify(rk - ek) == 0)
                except Exception:  # noqa: BLE001
                    key_ok = False
            if key_ok and _expr_equiv(rv, ev, sp):
                used_keys.add(ek)
                found = True
                break
        if not found:
            return False
    return True


def _ineq_equiv(res: Any, exp: Any, sp: Any) -> bool:
    """Compare SymPy inequality solutions (Set, Interval, Union, Relational, Boolean)."""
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
        return (str(res) == str(exp)) or _expr_equiv(res, exp, sp)
    if eval_mode == "exact":
        return str(res).strip() == str(exp).strip() or res == exp
    return _expr_equiv(res, exp, sp)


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
            conn.send({"exec_ok": False, "match": False, "error": "missing_result", "result_repr": None})
            return

        res = ns["result"]
        res_repr = repr(res)

        if expected_repr is None:
            conn.send({"exec_ok": True, "match": True, "error": None, "result_repr": res_repr})
            return

        base_eval_ns: dict[str, Any] = dict(vars(sp))
        base_eval_ns.update(
            {
                "x": sp.Symbol("x"),
                "y": sp.Symbol("y"),
                "z": sp.Symbol("z"),
                "t": sp.Symbol("t"),
                "n": sp.Symbol("n"),
                "k": sp.Symbol("k"),
                "a": sp.Symbol("a"),
                "b": sp.Symbol("b"),
                "c": sp.Symbol("c"),
                "C1": sp.Symbol("C1"),
                "C2": sp.Symbol("C2"),
            }
        )
        # Allow user-defined symbols/functions from executed code (e.g. f = sp.Function('f'))
        for k_name, v_val in ns.items():
            if not k_name.startswith("__") and k_name != "result":
                base_eval_ns[k_name] = v_val

        exp = eval(expected_repr, base_eval_ns)  # noqa: S307
        ok = _eval_mode_match(res, exp, eval_mode, sp)

        conn.send(
            {
                "exec_ok": True,
                "match": bool(ok),
                "error": None if ok else f"mismatch: got={res_repr[:120]} exp={repr(exp)[:120]}",
                "result_repr": res_repr,
            }
        )
    except Exception as exc:  # noqa: BLE001
        conn.send(
            {
                "exec_ok": False,
                "match": False,
                "error": f"{type(exc).__name__}: {exc}",
                "result_repr": None,
            }
        )
    finally:
        conn.close()


def _persistent_worker_loop(req_conn: Any) -> None:
    """Long-lived spawned worker that imports sympy ONCE and serves verification requests."""
    import sympy as sp

    base_sp_vars = dict(vars(sp))
    base_syms = {
        "x": sp.Symbol("x"),
        "y": sp.Symbol("y"),
        "z": sp.Symbol("z"),
        "t": sp.Symbol("t"),
        "n": sp.Symbol("n"),
        "k": sp.Symbol("k"),
        "a": sp.Symbol("a"),
        "b": sp.Symbol("b"),
        "c": sp.Symbol("c"),
        "C1": sp.Symbol("C1"),
        "C2": sp.Symbol("C2"),
    }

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
                req_conn.send({"exec_ok": False, "match": False, "error": "missing_result", "result_repr": None})
                continue

            res = ns["result"]
            res_repr = repr(res)

            if expected_repr is None:
                req_conn.send({"exec_ok": True, "match": True, "error": None, "result_repr": res_repr})
                continue

            eval_ns: dict[str, Any] = dict(base_sp_vars)
            eval_ns.update(base_syms)
            for k_name, v_val in ns.items():
                if not k_name.startswith("__") and k_name != "result":
                    eval_ns[k_name] = v_val

            exp = eval(expected_repr, eval_ns)  # noqa: S307
            ok = _eval_mode_match(res, exp, eval_mode, sp)

            req_conn.send(
                {
                    "exec_ok": True,
                    "match": bool(ok),
                    "error": None if ok else f"mismatch: got={res_repr[:120]} exp={repr(exp)[:120]}",
                    "result_repr": res_repr,
                }
            )
        except Exception as exc:  # noqa: BLE001
            req_conn.send(
                {
                    "exec_ok": False,
                    "match": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "result_repr": None,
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
            return {"exec_ok": False, "match": False, "error": f"timeout_{timeout_s}s", "result_repr": None}
        except Exception as exc:  # noqa: BLE001
            self.restart()
            return {"exec_ok": False, "match": False, "error": f"worker_error:{exc}", "result_repr": None}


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


def _get_pool() -> _SymPyWorkerPool:
    global _GLOBAL_POOL
    if _GLOBAL_POOL is None:
        with _POOL_LOCK:
            if _GLOBAL_POOL is None:
                _GLOBAL_POOL = _SymPyWorkerPool(size=4)
    return _GLOBAL_POOL


def verify_sympy_code(
    code: str,
    expected_repr: str | None = None,
    eval_mode: str = "expr_eq",
    timeout_s: float = 3.0,
    require_sympy_verify: bool = False,
    forbid_caret: bool = True,
) -> dict[str, Any]:
    """Verify a SymPy Python code snippet with AST checks and timeout-isolated execution."""
    cleaned = strip_markdown_fences(code)
    result: dict[str, Any] = {
        "syntax_ok": False,
        "caret_error": False,
        "verify_anti_shortcut_ok": True,
        "exec_ok": False,
        "match": False,
        "error": None,
        "result_repr": None,
    }

    if not cleaned:
        result["error"] = "empty_code"
        return result

    result["caret_error"] = has_caret_operator(cleaned)
    if forbid_caret and result["caret_error"]:
        result["error"] = "caret_operator_used"

    try:
        ast.parse(cleaned)
        result["syntax_ok"] = True
    except SyntaxError as exc:
        result["error"] = f"SyntaxError: {exc.msg}"
        return result

    if require_sympy_verify:
        anti_ok, anti_msg = check_verify_solution_uses_sympy(cleaned)
        result["verify_anti_shortcut_ok"] = anti_ok
        if not anti_ok:
            result["error"] = anti_msg
            return result

    payload = _get_pool().run(cleaned, expected_repr, eval_mode, timeout_s)
    result.update(payload)
    if forbid_caret and result["caret_error"]:
        result["match"] = False
        result["error"] = f"caret_operator_used ({result['error']})"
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
