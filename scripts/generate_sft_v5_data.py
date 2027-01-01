#!/usr/bin/env python3
"""SFT v5 Data Generation & Upgrade Toolkit (Data Improvement Track).

Implements the four core data-improvement generators from
`results/accuracy_jump_strategy_report.md`:

1. `minimal-pairs` (Deterministic + Zero-API):
   Generates verified minimal-pair anti-template contrast problems in EN & VI
   with concise `# Step ...` executable CoT comments (including the exact
   `17^4 -> last 2 digits * 7` vs `last 2 digits * last 2 digits of 7^2` family,
   plus modular arithmetic, algebra, calculus, and constraint perturbations).
   Directly kills programmatic template memorization.

2. `harvest-fix` (Deterministic + Zero-API):
   Harvests real 1B model rollout crashes (`IndexError`, `TypeError`,
   `AttributeError`, `SyntaxError`) and math-wrong rollouts from
   `rust_rollouts_*.jsonl`, pairing `(prompt, buggy_code, error_msg)` with
   verified passing solutions into high-signal `sympy_fix` training rows.

3. `cot-upgrade` (LLM + SymPy Dual-Verified):
   Upgrades existing verified SymPy solutions (especially `word_problem`,
   `verify_step`, `latex_to_sympy`, `prove_identity`) with 2-4 concise
   `# Step ...` planning comments, re-verifying via `sympy_verifier.py` that
   the upgraded code still passes identically.

4. `grounded-prose` (LLM + SymPy Grounded):
   Generates `sympy_explain` and `sympy_to_math_solution` rows by executing
   SymPy FIRST, capturing the exact verified `result_repr`, and prompting the
   teacher to write EN/VI explanations strictly grounded on that executed value.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_args: Any, **_kwargs: Any) -> bool:  # type: ignore[misc]
        return False

try:
    from openai import AsyncOpenAI
except ImportError:
    AsyncOpenAI = None  # type: ignore[assignment,misc]

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sympy_verifier import (  # noqa: E402
    ast_skeleton_hash,
    dedup_hash,
    load_jsonl,
    strip_markdown_fences,
    verify_sympy_code,
)


def _make_async_client(
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> tuple[AsyncOpenAI, str]:
    if AsyncOpenAI is None:
        raise RuntimeError("openai package is required for LLM subcommands.")
    load_dotenv(Path(".env"))
    key = (api_key or os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
    url = (base_url or os.getenv("BASE_URL") or "").strip()
    mdl = (model or os.getenv("BASE_MODEL") or "deepseek-v4.1-flash-1214").strip()
    if not key:
        raise RuntimeError("Missing API key: set API_KEY in .env or pass --api-key.")
    client = AsyncOpenAI(api_key=key, base_url=url, timeout=90.0) if url else AsyncOpenAI(api_key=key, timeout=90.0)
    return client, mdl


# ---------------------------------------------------------------------------
# 1. Minimal-Pair Anti-Template Contrasts (Zero-API, Verified by Execution)
# ---------------------------------------------------------------------------

def generate_minimal_pairs(count: int = 400, seed: int = 42, vi_ratio: float = 0.60) -> list[dict[str, Any]]:
    """Generate paired anti-template contrast rows with concise `# Step` CoT comments.

    Every pair shares similar surface phrasing but differs in a single mathematical
    operation (e.g., `mod 100 then * k` vs `mod 100 * (k^e mod 100)`), forcing the
    model to read every clause instead of firing a memorized template.
    """
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    pair_idx = 0

    def _emit(
        lang: str,
        task_type: str,
        prompt: str,
        code: str,
        eval_mode: str,
        subtopic: str,
        complexity: str = "L2_multistep",
        difficulty: str = "medium",
    ) -> dict[str, Any] | None:
        nonlocal pair_idx
        res = verify_sympy_code(
            code,
            expected_repr=None,
            eval_mode=eval_mode,
            timeout_s=4.0,
            require_sympy_verify=(task_type in {"sympy_verify_solution", "sympy_verify_step", "sympy_prove_identity"}),
            forbid_caret=True,
        )
        if not res["exec_ok"] or res["result_repr"] in {None, "None", "nan", "zoo"}:
            return None
        pair_idx += 1
        return {
            "id": f"v5_minpair_{pair_idx:05d}",
            "lang": lang,
            "task_type": task_type,
            "category": "number_theory" if "mod" in subtopic else "algebra_manipulation",
            "difficulty": difficulty,
            "level": "k12_high",
            "topic": subtopic,
            "subtopic": subtopic,
            "skill": "compute_symbolic",
            "complexity": complexity,
            "notation_style": "mixed_chat_informal" if lang == "vi" else "casual_student_phrasing",
            "prompt_style": "open_ended",
            "problem_group_id": f"grp_v5_minpair_{pair_idx // 2:05d}",
            "problem": prompt,
            "prompt": prompt,
            "sympy_code": code,
            "target": code,
            "expected_repr": res["result_repr"],
            "eval_mode": eval_mode,
            "eval_method": "mechanical",
            "preserve_prompt": True,
            "seed_source": "v5_minimal_pair",
            "has_cot_comments": True,
        }

    templates = ["last_digits_mul_vs_pow", "last_digits_add_vs_mod", "root_sum_vs_positive_root", "deriv_at_pt_vs_integral", "step_index_contrast"]

    attempts = 0
    while len(rows) < count and attempts < count * 6:
        attempts += 1
        lang = "vi" if rng.random() < vi_ratio else "en"
        tpl = templates[attempts % len(templates)]

        if tpl == "last_digits_mul_vs_pow":
            a = rng.randint(11, 29)
            e1 = rng.randint(3, 8)
            k = rng.randint(3, 19)
            e2 = rng.randint(2, 5)
            d = rng.choice([2, 3])
            mod = 10**d
            # Variant A: take last d digits of a^e1, then multiply by plain k (NOT k^e2 mod)
            if lang == "vi":
                p1 = rng.choice([
                    f"Viết mã SymPy để tính: tính {a}^{e1} sau đó lấy {d} chữ số cuối để nhân {k} bằng bao nhiêu",
                    f"Tính {a}^{e1}, lấy {d} chữ số tận cùng rồi nhân với {k}.",
                ])
                p2 = rng.choice([
                    f"Viết mã SymPy để tính: lấy {d} chữ số cuối của {a}^{e1} nhân với {d} chữ số cuối của {k}^{e2}",
                    f"Tìm tích của {d} chữ số tận cùng của {a}^{e1} và {d} chữ số tận cùng của {k}^{e2}.",
                ])
            else:
                p1 = f"Write SymPy code to compute: calculate {a}^{e1}, take its last {d} digits, and multiply by {k}."
                p2 = f"Write SymPy code to compute: multiply the last {d} digits of {a}^{e1} by the last {d} digits of {k}^{e2}."

            c1 = (
                "import sympy as sp\n"
                f"# Step 1: Compute the last {d} digits of {a}^{e1} using modulo {mod}\n"
                f"last_digits = sp.Integer(pow({a}, {e1}, {mod}))\n"
                f"# Step 2: Multiply directly by {k}\n"
                f"result = last_digits * sp.Integer({k})"
            )
            c2 = (
                "import sympy as sp\n"
                f"# Step 1: Compute the last {d} digits of {a}^{e1} modulo {mod}\n"
                f"d1 = sp.Integer(pow({a}, {e1}, {mod}))\n"
                f"# Step 2: Compute the last {d} digits of {k}^{e2} modulo {mod}\n"
                f"d2 = sp.Integer(pow({k}, {e2}, {mod}))\n"
                "# Step 3: Multiply the two remainders\n"
                "result = d1 * d2"
            )
            for p, c in ((p1, c1), (p2, c2)):
                row = _emit(lang, "sympy_solve", p, c, "expr_eq", "anti_template_mod_mul")
                if row:
                    rows.append(row)

        elif tpl == "last_digits_add_vs_mod":
            a = rng.randint(7, 23)
            e1 = rng.randint(4, 10)
            b = rng.randint(5, 45)
            mod = 100
            if lang == "vi":
                p1 = f"Viết mã SymPy để tính: lấy 2 chữ số cuối của {a}^{e1} rồi cộng thêm {b}"
                p2 = f"Viết mã SymPy để tính: tìm 2 chữ số cuối của ({a}^{e1} + {b})"
            else:
                p1 = f"Write SymPy code: take the last 2 digits of {a}^{e1} and add {b}."
                p2 = f"Write SymPy code: find the last 2 digits of ({a}^{e1} + {b})."
            c1 = (
                "import sympy as sp\n"
                f"# Step 1: Extract the last 2 digits of {a}^{e1}\n"
                f"last2 = sp.Integer(pow({a}, {e1}, {mod}))\n"
                f"# Step 2: Add {b} without taking modulo again\n"
                f"result = last2 + sp.Integer({b})"
            )
            c2 = (
                "import sympy as sp\n"
                f"# Step 1: Compute ({a}^{e1} + {b}) modulo {mod} for the last 2 digits\n"
                f"result = sp.Mod(sp.Integer(pow({a}, {e1}, {mod})) + sp.Integer({b}), {mod})"
            )
            for p, c in ((p1, c1), (p2, c2)):
                row = _emit(lang, "sympy_solve", p, c, "expr_eq", "anti_template_mod_add")
                if row:
                    rows.append(row)

        elif tpl == "root_sum_vs_positive_root":
            r1 = rng.randint(2, 9)
            r2 = -rng.randint(1, 7)
            b_coef = -(r1 + r2)
            c_coef = r1 * r2
            eq_str = f"x^2 + ({b_coef})*x + ({c_coef}) = 0"
            if lang == "vi":
                p1 = f"Viết mã SymPy để tìm nghiệm dương của phương trình {eq_str}"
                p2 = f"Viết mã SymPy để tìm tổng tất cả các nghiệm của phương trình {eq_str}"
            else:
                p1 = f"Write SymPy code to find the positive root of {eq_str}"
                p2 = f"Write SymPy code to find the sum of all roots of {eq_str}"
            c1 = (
                "import sympy as sp\n"
                "# Step 1: Solve the quadratic equation symbolically\n"
                "x = sp.Symbol('x', real=True)\n"
                f"sols = sp.solve(sp.Eq(x**2 + ({b_coef})*x + ({c_coef}), 0), x)\n"
                "# Step 2: Filter safely for positive roots\n"
                "pos = [s for s in sols if s > 0]\n"
                "result = pos[0] if len(pos) == 1 else pos"
            )
            c2 = (
                "import sympy as sp\n"
                "# Step 1: Solve the quadratic equation symbolically\n"
                "x = sp.Symbol('x')\n"
                f"sols = sp.solve(sp.Eq(x**2 + ({b_coef})*x + ({c_coef}), 0), x)\n"
                "# Step 2: Sum all roots\n"
                "result = sp.simplify(sum(sols))"
            )
            for p, c in ((p1, c1), (p2, c2)):
                row = _emit(lang, "sympy_word_problem", p, c, "expr_eq", "anti_template_roots")
                if row:
                    rows.append(row)

        elif tpl == "deriv_at_pt_vs_integral":
            c3 = rng.randint(1, 5)
            c2 = rng.randint(-6, 6)
            c1_v = rng.randint(1, 9)
            pt = rng.randint(1, 4)
            if lang == "vi":
                p1 = f"Viết mã SymPy để tính đạo hàm của f(x) = {c3}*x^3 + ({c2})*x^2 + {c1_v}*x tại x = {pt}"
                p2 = f"Viết mã SymPy để tính tích phân xác định của f(x) = {c3}*x^3 + ({c2})*x^2 + {c1_v}*x từ 0 đến {pt}"
            else:
                p1 = f"Write SymPy code to compute the derivative of f(x) = {c3}*x^3 + ({c2})*x^2 + {c1_v}*x at x = {pt}"
                p2 = f"Write SymPy code to compute the definite integral of f(x) = {c3}*x^3 + ({c2})*x^2 + {c1_v}*x from 0 to {pt}"
            c1_code = (
                "import sympy as sp\n"
                "# Step 1: Define f(x) and differentiate with respect to x\n"
                "x = sp.Symbol('x')\n"
                f"f = {c3}*x**3 + ({c2})*x**2 + {c1_v}*x\n"
                f"# Step 2: Evaluate f'(x) at x = {pt}\n"
                f"result = sp.diff(f, x).subs(x, {pt})"
            )
            c2_code = (
                "import sympy as sp\n"
                "# Step 1: Define f(x)\n"
                "x = sp.Symbol('x')\n"
                f"f = {c3}*x**3 + ({c2})*x**2 + {c1_v}*x\n"
                f"# Step 2: Integrate f(x) from 0 to {pt}\n"
                f"result = sp.integrate(f, (x, 0, {pt}))"
            )
            for p, c in ((p1, c1_code), (p2, c2_code)):
                row = _emit(lang, "sympy_solve", p, c, "expr_eq", "anti_template_calculus")
                if row:
                    rows.append(row)

        elif tpl == "step_index_contrast":
            # Teaches explicit 1-based step verification loop (fixes verify_step off-by-1 errors)
            a = rng.randint(2, 6)
            b = rng.randint(1, 9)
            rhs = a * rng.randint(2, 7) + b
            wrong_step = rng.choice([0, 1, 2])  # 0 = all valid, 1 = step 1 wrong, 2 = step 2 wrong
            s1_rhs = rhs - b if wrong_step != 1 else rhs + b
            s2_val = f"sp.Rational({rhs - b}, {a})" if wrong_step != 2 else f"sp.Rational({rhs - b}, {a + 1})"
            if lang == "vi":
                prompt = (
                    f"Kiểm tra từng bước giải phương trình {a}*x + {b} = {rhs} "
                    f"(trả về số thứ tự bước sai đầu tiên, hoặc 0 nếu tất cả đều đúng):\n"
                    f"Bước 1: {a}*x = {s1_rhs}\n"
                    f"Bước 2: x = {s2_val.replace('sp.Rational(', '').replace(', ', '/').replace(')', '')}"
                )
            else:
                prompt = (
                    f"Verify each step solving {a}*x + {b} = {rhs} "
                    f"(return the 1-based index of the first wrong step, or 0 if all steps are valid):\n"
                    f"Step 1: {a}*x = {s1_rhs}\n"
                    f"Step 2: x = {s2_val.replace('sp.Rational(', '').replace(', ', '/').replace(')', '')}"
                )
            code = (
                "import sympy as sp\n"
                "# Step 1: Solve the original equation to get the true solution\n"
                "x = sp.Symbol('x')\n"
                f"orig_sol = set(sp.solve(sp.Eq({a}*x + {b}, {rhs}), x))\n"
                "# Step 2: Check each step in 1-based order against orig_sol\n"
                f"steps = [sp.Eq({a}*x, {s1_rhs}), sp.Eq(x, {s2_val})]\n"
                "result = 0\n"
                "for idx, eq in enumerate(steps, start=1):\n"
                "    if set(sp.solve(eq, x)) != orig_sol:\n"
                "        result = idx\n"
                "        break"
            )
            row = _emit(lang, "sympy_verify_step", prompt, code, "exact", "anti_template_verify_step", complexity="L3_constrained")
            if row:
                rows.append(row)

    return rows[:count]


# ---------------------------------------------------------------------------
# 2. Harvest Real 1B Failures -> `sympy_fix` Training Rows (Zero-API)
# ---------------------------------------------------------------------------

def harvest_fix_from_rollouts(
    seeds_path: Path,
    rollouts_path: Path,
    max_rows: int = 2000,
    timeout_s: float = 4.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Convert real 1B rollout failures (IndexError, TypeError, math_wrong) into `sympy_fix` rows."""
    seeds = {r["id"]: r for r in load_jsonl(seeds_path)}
    grouped: dict[str, list[str]] = defaultdict(list)

    for row in load_jsonl(rollouts_path):
        rid = str(row.get("id", ""))
        if rid not in seeds:
            continue
        if isinstance(row.get("samples"), list):
            for s in row["samples"]:
                grouped[rid].append(s.get("prediction", s.get("text", "")) if isinstance(s, dict) else str(s))
        else:
            grouped[rid].append(row.get("prediction", ""))

    harvested: list[dict[str, Any]] = []
    stats = Counter()
    seen_skels: set[str] = set()

    for rid, preds in grouped.items():
        if len(harvested) >= max_rows:
            break
        seed_row = seeds[rid]
        eval_mode = seed_row.get("eval_mode", "expr_eq")
        exp = seed_row.get("expected_repr")
        lang = seed_row.get("lang", "en")
        req_sp = seed_row.get("task_type") in {"sympy_verify_solution", "sympy_verify_step", "sympy_prove_identity", "sympy_word_problem"}

        passing_code: str | None = None
        failing_items: list[tuple[str, str]] = []

        for pred in preds:
            res = verify_sympy_code(
                pred,
                expected_repr=exp,
                eval_mode=eval_mode,
                timeout_s=timeout_s,
                require_sympy_verify=req_sp,
                check_counterfactual=(eval_mode == "bool_eq"),
                forbid_caret=True,
            )
            if res["verdict"] == "PASS":
                if passing_code is None:
                    passing_code = pred.strip()
            else:
                err = str(res.get("error") or res.get("verdict_reason") or "wrong_result").splitlines()[0][:120]
                failing_items.append((pred.strip(), err))

        # Fall back to verified gold if on-policy had 0 passes (only for non-unverified sources)
        if passing_code is None:
            gold = (seed_row.get("target") or seed_row.get("sympy_code") or "").strip()
            if gold:
                gres = verify_sympy_code(
                    gold,
                    expected_repr=exp,
                    eval_mode=eval_mode,
                    timeout_s=timeout_s,
                    require_sympy_verify=req_sp,
                    forbid_caret=True,
                )
                if gres["verdict"] == "PASS":
                    passing_code = gold

        if not passing_code or not failing_items:
            continue

        # Prioritize runtime crashes (IndexError, TypeError, AttributeError) first
        def _fail_priority(item: tuple[str, str]) -> int:
            err = item[1]
            if "IndexError" in err:
                return 0
            if "TypeError" in err or "AttributeError" in err:
                return 1
            if "SyntaxError" in err or "caret" in err.lower():
                return 2
            return 3

        failing_items.sort(key=_fail_priority)
        buggy_code, err_msg = failing_items[0]
        if not buggy_code or buggy_code == passing_code:
            continue

        skel = ast_skeleton_hash(buggy_code) + ":" + ast_skeleton_hash(passing_code)
        if skel in seen_skels:
            continue
        seen_skels.add(skel)

        orig_problem = seed_row.get("problem") or seed_row.get("prompt") or ""
        if lang == "vi":
            fix_prompt = (
                f"Sửa mã SymPy bị lỗi cho bài toán sau.\n"
                f"Bài toán: {orig_problem}\n"
                f"Mã bị lỗi:\n```python\n{buggy_code}\n```\n"
                f"Lỗi gặp phải: {err_msg}\n"
                f"Viết lại mã SymPy đúng gán kết quả vào biến `result`."
            )
        else:
            fix_prompt = (
                f"Fix the buggy SymPy code for the following math problem.\n"
                f"Problem: {orig_problem}\n"
                f"Buggy code:\n```python\n{buggy_code}\n```\n"
                f"Observed error: {err_msg}\n"
                f"Return corrected SymPy code assigning the answer to `result`."
            )

        stats[err_msg.split(":")[0][:30]] += 1
        harvested.append(
            {
                "id": f"v5_hfix_{len(harvested) + 1:05d}",
                "lang": lang,
                "task_type": "sympy_fix",
                "category": seed_row.get("category", "algebra_manipulation"),
                "difficulty": seed_row.get("difficulty", "hard"),
                "level": seed_row.get("level", "k12_high"),
                "topic": seed_row.get("topic", "harvested_1b_fix"),
                "complexity": seed_row.get("complexity", "L3_constrained"),
                "problem_group_id": f"grp_hfix_{rid}",
                "problem": orig_problem,
                "buggy_code": buggy_code,
                "prompt": fix_prompt,
                "sympy_code": passing_code,
                "target": passing_code,
                "expected_repr": exp,
                "eval_mode": eval_mode,
                "eval_method": "mechanical",
                "preserve_prompt": True,
                "seed_source": "v5_harvested_1b_fix",
            }
        )

    return harvested, {"total_harvested": len(harvested), "by_error_type": dict(stats.most_common(20))}


# ---------------------------------------------------------------------------
# 3. CoT Comment Upgrade (LLM + SymPy Re-Verification)
# ---------------------------------------------------------------------------

COT_UPGRADE_SYSTEM = (
    "You are a SymPy expert. Add 2 to 4 concise `# Step ...` planning comments directly inside "
    "the given Python SymPy script to explain the mathematical plan before computing `result`. "
    "Rules:\n"
    "1. Keep the code 100% valid Python starting with `import sympy as sp` and ending with `result = ...`.\n"
    "2. Do NOT change the mathematical result.\n"
    "3. Write comments in English (short, technical, <=12 words each) even if the prompt is Vietnamese.\n"
    "4. Output ONLY the Python code, no markdown fences or extra prose."
)


async def upgrade_cot_async(
    rows: list[dict[str, Any]],
    *,
    client: AsyncOpenAI,
    model: str,
    concurrency: int = 12,
    timeout_s: float = 4.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sem = asyncio.Semaphore(concurrency)
    stats = Counter()

    async def _one(row: dict[str, Any]) -> dict[str, Any] | None:
        code = (row.get("target") or row.get("sympy_code") or "").strip()
        if "#" in code:
            stats["already_has_cot"] += 1
            return row
        user_msg = f"Prompt:\n{row.get('prompt', '')}\n\nSymPy code:\n{code}"
        try:
            async with sem:
                resp = await client.chat.completions.create(
                    model=model,
                    temperature=0.0,
                    messages=[
                        {"role": "system", "content": COT_UPGRADE_SYSTEM},
                        {"role": "user", "content": user_msg},
                    ],
                    extra_body={"enable_thinking": False},
                )
            new_code = strip_markdown_fences(resp.choices[0].message.content or "").strip()
        except Exception:  # noqa: BLE001
            stats["llm_error"] += 1
            return None

        if "#" not in new_code or "import sympy" not in new_code or "result" not in new_code:
            stats["format_rejected"] += 1
            return None

        eval_mode = row.get("eval_mode", "expr_eq")
        req_sp = row.get("task_type") in {"sympy_verify_solution", "sympy_verify_step", "sympy_prove_identity", "sympy_word_problem"}
        res = verify_sympy_code(
            new_code,
            expected_repr=row.get("expected_repr"),
            eval_mode=eval_mode,
            timeout_s=timeout_s,
            require_sympy_verify=req_sp,
            check_counterfactual=(eval_mode == "bool_eq"),
            forbid_caret=True,
        )
        if res["verdict"] != "PASS":
            stats["verify_failed"] += 1
            return None
        stats["upgraded"] += 1
        out = dict(row)
        out["sympy_code"] = new_code
        out["target"] = new_code
        out["has_cot_comments"] = True
        return out

    results = await asyncio.gather(*[_one(r) for r in rows])
    kept = [r for r in results if r is not None]
    return kept, dict(stats)


# ---------------------------------------------------------------------------
# 4. Grounded Prose Track (`sympy_explain` & `sympy_to_math_solution`)
# ---------------------------------------------------------------------------

GROUNDED_PROSE_SYSTEM = (
    "You are a rigorous bilingual (EN/VI) mathematics tutor. "
    "You are given a math problem, its verified SymPy script, and the EXACT executed SymPy output. "
    "Write a clear, concise, mathematically accurate explanation or worked solution in the requested language (<=180 words). "
    "Use compact inline math ($...$) instead of multi-line display blocks so the response stays concise and never truncates. "
    "CRITICAL: Every final value MUST match the executed SymPy output verbatim—never invent or alter numbers."
)


def format_grounded_prose_prompt(
    task_type: str,
    lang: str,
    code: str,
    executed_val: str,
    problem: str = "",
    variant: int = 0,
) -> tuple[str, str]:
    """Match benchmark_v3's diverse EN/VI prose prompt formats (ALWAYS including computed result!)."""
    code_clean = code.strip()
    val_clean = str(executed_val).strip()
    if task_type == "sympy_explain":
        if lang == "vi":
            templates = [
                (f"[task: sympy_explain | lang: vi]\nGiải thích ngắn gọn đoạn mã SymPy sau tính gì, các bước toán học chính và kết quả cuối cùng.\n\nMã SymPy:\n{code_clean}\n\nKết quả tính được:\n{val_clean}", "structured"),
                (f"[task: sympy_explain | lang: vi]\nMã SymPy:\n{code_clean}\n\nKết quả tính được:\n{val_clean}", "structured"),
                (f"Giải thích ngắn gọn đoạn mã SymPy sau tính gì, các bước toán học chính và kết quả cuối cùng.\n\nMã SymPy:\n{code_clean}\n\nKết quả tính được:\n{val_clean}", "headerless"),
            ]
        else:
            templates = [
                (f"[task: sympy_explain | lang: en]\nBriefly explain what the SymPy code computes, the key math steps, and the final result.\n\nSymPy Code:\n{code_clean}\n\nComputed Result:\n{val_clean}", "structured"),
                (f"[task: sympy_explain | lang: en]\nSymPy Code:\n{code_clean}\n\nComputed Result:\n{val_clean}", "structured"),
                (f"Briefly explain what the SymPy code computes, the key math steps, and the final result.\n\nSymPy Code:\n{code_clean}\n\nComputed Result:\n{val_clean}", "headerless"),
            ]
    else:
        if lang == "vi":
            templates = [
                (f"[task: sympy_to_math_solution | lang: vi]\nViết lời giải toán tự nhiên từng bước từ mã SymPy và kết quả đã tính bên dưới.\n\nMã SymPy:\n{code_clean}\n\nKết quả tính được:\n{val_clean}", "structured"),
                (f"Viết lời giải toán tự nhiên từng bước từ mã SymPy và kết quả đã tính bên dưới.\n\nMã SymPy:\n{code_clean}\n\nKết quả tính được:\n{val_clean}", "headerless"),
            ]
        else:
            templates = [
                (f"[task: sympy_to_math_solution | lang: en]\nWrite a clear, natural step-by-step math solution from the SymPy code and its computed result below.\n\nSymPy Code:\n{code_clean}\n\nComputed Result:\n{val_clean}", "structured"),
                (f"Write a clear, natural step-by-step math solution from the SymPy code and its computed result below.\n\nSymPy Code:\n{code_clean}\n\nComputed Result:\n{val_clean}", "headerless"),
            ]
    return templates[variant % len(templates)]


async def generate_grounded_prose_async(
    source_rows: list[dict[str, Any]],
    *,
    client: AsyncOpenAI,
    model: str,
    concurrency: int = 12,
    timeout_s: float = 4.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sem = asyncio.Semaphore(concurrency)
    stats = Counter()

    async def _one(idx: int, row: dict[str, Any]) -> dict[str, Any] | None:
        code = (row.get("target") or row.get("sympy_code") or "").strip()
        if not code:
            stats["no_code"] += 1
            return None
        res = verify_sympy_code(code, expected_repr=row.get("expected_repr"), eval_mode=row.get("eval_mode", "expr_eq"), timeout_s=timeout_s)
        if not res["exec_ok"] or res["result_repr"] in {None, "None", "nan", "zoo"}:
            stats["exec_failed"] += 1
            return None

        executed_val = str(res["result_repr"])
        lang = row.get("lang", "en")
        task_type = "sympy_explain" if idx % 2 == 0 else "sympy_to_math_solution"
        prob = row.get("problem") or row.get("prompt") or ""

        user_prompt, pstyle = format_grounded_prose_prompt(task_type, lang, code, executed_val, problem=prob, variant=idx)
        if task_type == "sympy_explain":
            if lang == "vi":
                llm_req = f"Language: Vietnamese (vi)\nExplain concisely (<=160 words) what this SymPy code computes and state the exact verified result `{executed_val}`.\nCode:\n{code}"
            else:
                llm_req = f"Language: English (en)\nExplain concisely (<=160 words) what this SymPy code computes and state the exact verified result `{executed_val}`.\nCode:\n{code}"
        else:
            if lang == "vi":
                llm_req = f"Language: Vietnamese (vi)\nWrite a concise worked math solution (<=180 words) grounded on the SymPy code and exact verified result `{executed_val}`.\nProblem: {prob}\nCode:\n{code}"
            else:
                llm_req = f"Language: English (en)\nWrite a concise worked math solution (<=180 words) grounded on the SymPy code and exact verified result `{executed_val}`.\nProblem: {prob}\nCode:\n{code}"

        try:
            async with sem:
                resp = await client.chat.completions.create(
                    model=model,
                    temperature=0.2,
                    max_tokens=450,
                    messages=[
                        {"role": "system", "content": GROUNDED_PROSE_SYSTEM},
                        {"role": "user", "content": llm_req},
                    ],
                    extra_body={"enable_thinking": False},
                )
            prose = (resp.choices[0].message.content or "").strip()
        except Exception:  # noqa: BLE001
            stats["llm_error"] += 1
            return None

        if len(prose) < 40:
            stats["too_short"] += 1
            return None

        stats[f"ok:{task_type}:{lang}"] += 1
        return {
            "id": f"v5_prose_{idx + 1:05d}",
            "lang": lang,
            "task_type": task_type,
            "category": row.get("category", "algebra_manipulation"),
            "difficulty": row.get("difficulty", "medium"),
            "level": row.get("level", "k12_high"),
            "complexity": row.get("complexity", "L2_multistep"),
            "problem_group_id": f"grp_prose_{row.get('id', idx)}",
            "problem": prob,
            "prompt": user_prompt,
            "sympy_code": code,
            "target": prose,
            "expected_repr": executed_val,
            "eval_method": "llm_judge",
            "prompt_style": pstyle,
            "preserve_prompt": True,
            "seed_source": "v5_grounded_prose",
        }

    results = await asyncio.gather(*[_one(i, r) for i, r in enumerate(source_rows)])
    kept = [r for r in results if r is not None]
    return kept, dict(stats)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_mp = sub.add_parser("minimal-pairs", help="Generate zero-API minimal-pair anti-template contrasts with # CoT")
    p_mp.add_argument("--count", type=int, default=600)
    p_mp.add_argument("--vi-ratio", type=float, default=0.60)
    p_mp.add_argument("--seed", type=int, default=42)
    p_mp.add_argument("--out", type=Path, default=Path("data/v5_minimal_pairs_cot.jsonl"))

    p_hf = sub.add_parser("harvest-fix", help="Harvest real 1B rollout failures into sympy_fix rows")
    p_hf.add_argument("--seeds", type=Path, required=True)
    p_hf.add_argument("--rollouts", type=Path, required=True)
    p_hf.add_argument("--max-rows", type=int, default=2000)
    p_hf.add_argument("--timeout-s", type=float, default=4.0)
    p_hf.add_argument("--out", type=Path, default=Path("data/v5_harvested_1b_fix.jsonl"))

    p_cot = sub.add_parser("cot-upgrade", help="Add verified # Step CoT comments to existing SymPy JSONL")
    p_cot.add_argument("--input", type=Path, required=True)
    p_cot.add_argument("--limit", type=int, default=None)
    p_cot.add_argument("--concurrency", type=int, default=12)
    p_cot.add_argument("--model", type=str, default=None)
    p_cot.add_argument("--api-key", type=str, default=None)
    p_cot.add_argument("--base-url", type=str, default=None)
    p_cot.add_argument("--out", type=Path, default=Path("data/v5_cot_upgraded.jsonl"))

    p_pr = sub.add_parser("grounded-prose", help="Generate SymPy-grounded explain / to_math_solution rows")
    p_pr.add_argument("--input", type=Path, required=True)
    p_pr.add_argument("--limit", type=int, default=3000)
    p_pr.add_argument("--concurrency", type=int, default=12)
    p_pr.add_argument("--model", type=str, default=None)
    p_pr.add_argument("--api-key", type=str, default=None)
    p_pr.add_argument("--base-url", type=str, default=None)
    p_pr.add_argument("--out", type=Path, default=Path("data/v5_grounded_prose.jsonl"))

    args = parser.parse_args()

    if args.cmd == "minimal-pairs":
        rows = generate_minimal_pairs(count=args.count, seed=args.seed, vi_ratio=args.vi_ratio)
        _write_jsonl(args.out, rows)
        print(f"Wrote {len(rows)} minimal-pair CoT rows -> {args.out}")
        print("By task:", dict(Counter(r["task_type"] for r in rows)))
        print("By lang:", dict(Counter(r["lang"] for r in rows)))

    elif args.cmd == "harvest-fix":
        rows, stats = harvest_fix_from_rollouts(args.seeds, args.rollouts, max_rows=args.max_rows, timeout_s=args.timeout_s)
        _write_jsonl(args.out, rows)
        print(f"Wrote {len(rows)} harvested sympy_fix rows -> {args.out}")
        print(json.dumps(stats, indent=2, ensure_ascii=False))

    elif args.cmd == "cot-upgrade":
        src = load_jsonl(args.input)
        if args.limit:
            src = src[: args.limit]
        client, model = _make_async_client(args.api_key, args.base_url, args.model)
        rows, stats = asyncio.run(upgrade_cot_async(src, client=client, model=model, concurrency=args.concurrency))
        _write_jsonl(args.out, rows)
        print(f"Wrote {len(rows)} CoT-upgraded rows -> {args.out} | stats={stats}")

    elif args.cmd == "grounded-prose":
        src = load_jsonl(args.input)
        if args.limit:
            src = src[: args.limit]
        client, model = _make_async_client(args.api_key, args.base_url, args.model)
        rows, stats = asyncio.run(generate_grounded_prose_async(src, client=client, model=model, concurrency=args.concurrency))
        _write_jsonl(args.out, rows)
        print(f"Wrote {len(rows)} grounded prose rows -> {args.out} | stats={stats}")


if __name__ == "__main__":
    main()
