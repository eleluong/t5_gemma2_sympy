#!/usr/bin/env python3
"""Generate verified bilingual (EN/VI) multi-claim & natural number-theory verification rows.

Specifically closes two real-world OOD gaps:
1. Natural-language number-theory / modular-arithmetic phrasings:
   - Last digit / last 2 digits ("có số tận cùng là 5", "chữ số tận cùng", "ends in 5", "units digit")
   - Divisibility & remainders ("chia hết cho", "chia k dư r", "is divisible by", "leaves remainder")
   - Primality, perfect squares, parity, coprimality, GCD/LCM
   - Spoken arithmetic, roots, percentages, logs, derivatives, integrals, roots of equations, finite sums
2. Multi-claim passage / bullet-list verification (2-4 claims in one text):
   - Per-claim boolean list (`result = [bool(c1), bool(c2), ...]`)
   - All-hold boolean (`result = bool(c1 and c2 and ...)`)
   - Single-claim natural verification (`result = bool(c1)`)

Every row is mechanically verified via `sympy_verifier.py` (`verdict == "PASS"`).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sympy_verifier import dedup_hash, load_jsonl, problem_hash, verify_sympy_code  # noqa: E402


# ---------------------------------------------------------------------------
# Individual Claim Builders -> (text_claim, sympy_bool_expr_str, expected_bool, topic)
# ---------------------------------------------------------------------------

def claim_last_digit(rng: random.Random, lang: str, force_true: bool) -> tuple[str, str, bool, str]:
    base = rng.choice([2, 3, 4, 5, 6, 7, 8, 9, 12, 17, 23, 25, 37, 2024, 2025, 2026, 2027])
    exp = rng.choice([3, 4, 5, 6, 7, 10, 15, 20, 50, 100, 2025])
    true_d = pow(base, exp, 10)
    d = true_d if force_true else (true_d + rng.choice([1, 2, 3, 5])) % 10

    if exp <= 20:
        sym_expr = f"sp.simplify(sp.Mod(sp.Integer({base})**{exp}, 10) - {d}) == 0"
    else:
        sym_expr = f"sp.simplify(sp.Integer(pow({base}, {exp}, 10)) - {d}) == 0"

    if lang == "vi":
        phrasings = [
            f"{base} mũ {exp} có số tận cùng là {d}",
            f"{base}^{exp} có chữ số tận cùng là {d}",
            f"chữ số tận cùng của {base}^{exp} bằng {d}",
            f"chữ số hàng đơn vị của {base} mũ {exp} là {d}",
            f"{base}^{exp} tận cùng bằng chữ số {d}",
        ]
    else:
        phrasings = [
            f"{base}^{exp} ends in {d}",
            f"the last digit of {base}^{exp} is {d}",
            f"the units digit of {base} to the power {exp} is {d}",
            f"{base}^{exp} has last digit {d}",
        ]
    return rng.choice(phrasings), sym_expr, force_true, "uni_number_theory_discrete"


def claim_last_two_digits(rng: random.Random, lang: str, force_true: bool) -> tuple[str, str, bool, str]:
    base = rng.choice([7, 13, 25, 76, 125, 2025])
    exp = rng.choice([2, 3, 4, 5, 8, 20])
    true_d = pow(base, exp, 100)
    d = true_d if force_true else (true_d + rng.choice([1, 5, 10, 11])) % 100
    sym_expr = f"sp.simplify(sp.Integer(pow({base}, {exp}, 100)) - {d}) == 0"
    if lang == "vi":
        txt = rng.choice([
            f"hai chữ số tận cùng của {base}^{exp} là {d:02d}",
            f"{base} mũ {exp} có hai chữ số tận cùng là {d}",
        ])
    else:
        txt = rng.choice([
            f"the last two digits of {base}^{exp} are {d:02d}",
            f"{base}^{exp} mod 100 equals {d}",
        ])
    return txt, sym_expr, force_true, "uni_number_theory_discrete"


def claim_divisible_or_remainder(rng: random.Random, lang: str, force_true: bool) -> tuple[str, str, bool, str]:
    m = rng.choice([3, 4, 5, 6, 7, 8, 9, 11, 13])
    mode = rng.choice(["divisible", "remainder", "power_mod"])
    if mode == "divisible":
        q = rng.randint(5, 80)
        n = m * q if force_true else m * q + rng.randint(1, m - 1)
        sym_expr = f"sp.simplify(sp.Mod(sp.Integer({n}), {m})) == 0"
        if lang == "vi":
            txt = rng.choice([f"{n} chia hết cho {m}", f"{n} là bội của {m}", f"{m} là ước của {n}"])
        else:
            txt = rng.choice([f"{n} is divisible by {m}", f"{n} is a multiple of {m}", f"{m} divides {n}"])
    elif mode == "remainder":
        q = rng.randint(5, 60)
        true_r = rng.randint(1, m - 1)
        n = m * q + true_r
        r = true_r if force_true else (true_r + rng.randint(1, m - 1)) % m
        sym_expr = f"sp.simplify(sp.Mod(sp.Integer({n}), {m}) - {r}) == 0"
        if lang == "vi":
            txt = f"{n} chia {m} dư {r}"
        else:
            txt = f"{n} leaves remainder {r} when divided by {m}"
    else:
        base = rng.randint(2, 12)
        exp = rng.choice([5, 7, 10, 12, 20])
        true_r = pow(base, exp, m)
        r = true_r if force_true else (true_r + rng.randint(1, m - 1)) % m
        sym_expr = f"sp.simplify(sp.Integer(pow({base}, {exp}, {m})) - {r}) == 0"
        if lang == "vi":
            txt = f"{base}^{exp} chia {m} dư {r}"
        else:
            txt = f"{base}^{exp} leaves remainder {r} when divided by {m}"
    return txt, sym_expr, force_true, "k12_number_theory_basic"


def claim_arithmetic_spoken(rng: random.Random, lang: str, force_true: bool) -> tuple[str, str, bool, str]:
    op = rng.choice(["div", "mul", "add_mul", "pct", "sqrt"])
    if op == "div":
        b = rng.randint(2, 35)
        q = rng.randint(2, 30)
        a = b * q
        shown = q if force_true else q + rng.choice([-2, -1, 1, 2])
        sym_expr = f"sp.simplify(sp.Rational({a}, {b}) - {shown}) == 0"
        if lang == "vi":
            txt = rng.choice([f"{a} chia {b} bằng {shown}", f"{a} / {b} = {shown}", f"thương của {a} và {b} là {shown}"])
        else:
            txt = rng.choice([f"{a} divided by {b} equals {shown}", f"{a} / {b} = {shown}"])
    elif op == "mul":
        a, b = rng.randint(4, 30), rng.randint(3, 25)
        val = a * b
        shown = val if force_true else val + rng.choice([-10, -3, 2, 5])
        sym_expr = f"sp.simplify(sp.Integer({a}) * sp.Integer({b}) - {shown}) == 0"
        txt = f"{a} nhân {b} bằng {shown}" if lang == "vi" else f"{a} times {b} is {shown}"
    elif op == "add_mul":
        a, b, c = rng.randint(2, 15), rng.randint(2, 12), rng.randint(2, 9)
        val = a + b * c
        shown = val if force_true else (a + b) * c
        if not force_true and shown == val:
            shown = val + 3
        sym_expr = f"sp.simplify(sp.Integer({a}) + sp.Integer({b}) * sp.Integer({c}) - {shown}) == 0"
        txt = f"{a} + {b} * {c} = {shown}"
    elif op == "pct":
        p = rng.choice([10, 15, 20, 25, 30, 40, 50, 75])
        n = rng.choice([40, 60, 80, 120, 200, 300, 400])
        val = sp.Rational(p, 100) * n
        shown = int(val) if force_true else int(val) + rng.choice([-5, 4, 10])
        sym_expr = f"sp.simplify(sp.Rational({p}, 100) * sp.Integer({n}) - {shown}) == 0"
        txt = f"{p}% của {n} bằng {shown}" if lang == "vi" else f"{p}% of {n} is {shown}"
    else:
        r = rng.randint(3, 25)
        n = r * r
        shown = r if force_true else r + rng.choice([-1, 1, 2])
        sym_expr = f"sp.simplify(sp.sqrt({n}) - {shown}) == 0"
        txt = f"căn bậc hai của {n} là {shown}" if lang == "vi" else f"the square root of {n} is {shown}"
    return txt, sym_expr, force_true, "k12_arithmetic_ratios"


def claim_prime_or_square_or_gcd(rng: random.Random, lang: str, force_true: bool) -> tuple[str, str, bool, str]:
    mode = rng.choice(["prime", "perfect_square", "gcd", "coprime"])
    if mode == "prime":
        primes = [17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 127, 131]
        comps = [21, 27, 33, 39, 49, 51, 57, 63, 69, 77, 81, 87, 91, 93, 99, 111, 119, 121, 133, 143]
        n = rng.choice(primes) if force_true else rng.choice(comps)
        sym_expr = f"bool(sp.isprime({n}))"
        txt = f"{n} là số nguyên tố" if lang == "vi" else f"{n} is a prime number"
    elif mode == "perfect_square":
        r = rng.randint(5, 35)
        n = r * r if force_true else r * r + rng.choice([1, 2, 3])
        sym_expr = f"sp.simplify(sp.sqrt({n}) - sp.Integer(sp.sqrt({n}))) == 0" if force_true else f"sp.Integer({n}).is_square"
        # Use uniform SymPy expression that works cleanly for both True and False
        sym_expr = f"sp.simplify(sp.sqrt({n}) - sp.floor(sp.sqrt({n}))) == 0"
        txt = f"{n} là số chính phương" if lang == "vi" else f"{n} is a perfect square"
    elif mode == "gcd":
        g = rng.choice([3, 4, 6, 7, 8, 9, 12, 15])
        a = g * rng.choice([2, 3, 5])
        b = g * rng.choice([4, 7, 11])
        true_g = math.gcd(a, b)
        shown = true_g if force_true else true_g + rng.choice([1, 2, 3])
        sym_expr = f"sp.simplify(sp.gcd({a}, {b}) - {shown}) == 0"
        txt = f"ƯCLN của {a} và {b} là {shown}" if lang == "vi" else f"the gcd of {a} and {b} is {shown}"
    else:
        pairs_coprime = [(8, 15), (9, 14), (10, 21), (12, 35), (14, 25), (15, 28), (16, 27), (21, 26)]
        pairs_not = [(12, 18), (14, 21), (15, 25), (18, 24), (21, 35), (24, 36), (26, 39)]
        a, b = rng.choice(pairs_coprime) if force_true else rng.choice(pairs_not)
        sym_expr = f"sp.simplify(sp.gcd({a}, {b}) - 1) == 0"
        txt = f"{a} và {b} nguyên tố cùng nhau" if lang == "vi" else f"{a} and {b} are coprime"
    return txt, sym_expr, force_true, "k12_number_theory_basic"


def claim_algebra_or_calc(rng: random.Random, lang: str, force_true: bool) -> tuple[str, str, bool, str]:
    mode = rng.choice(["root", "deriv_at", "sum_1_to_n", "log_val", "factorial"])
    if mode == "root":
        r1 = rng.randint(-5, 6)
        r2 = rng.randint(-5, 6)
        b = -(r1 + r2)
        c = r1 * r2
        x_claim = r1 if force_true else (max(r1, r2) + 2)
        sym_expr = f"sp.simplify(({x_claim})**2 + ({b})*({x_claim}) + ({c})) == 0"
        if lang == "vi":
            txt = f"x = {x_claim} là nghiệm của phương trình x^2 + ({b})*x + ({c}) = 0"
        else:
            txt = f"x = {x_claim} is a root of x^2 + ({b})*x + ({c}) = 0"
        topic = "k12_quadratics_vieta"
    elif mode == "deriv_at":
        a = rng.randint(1, 4)
        b = rng.randint(-4, 4)
        x0 = rng.randint(1, 4)
        x = sp.Symbol("x")
        val = int(sp.diff(a * x**3 + b * x, x).subs(x, x0))
        shown = val if force_true else val + rng.choice([-3, 2, 4])
        sym_expr = f"sp.simplify(sp.diff({a}*sp.Symbol('x')**3 + ({b})*sp.Symbol('x'), sp.Symbol('x')).subs(sp.Symbol('x'), {x0}) - ({shown})) == 0"
        if lang == "vi":
            txt = f"đạo hàm của {a}*x^3 + ({b})*x tại x = {x0} bằng {shown}"
        else:
            txt = f"the derivative of {a}*x^3 + ({b})*x at x = {x0} is {shown}"
        topic = "k12_functions_calculus"
    elif mode == "sum_1_to_n":
        n = rng.randint(10, 100)
        val = n * (n + 1) // 2
        shown = val if force_true else val + rng.choice([-n, 5, 10])
        sym_expr = f"sp.simplify(sp.summation(sp.Symbol('k'), (sp.Symbol('k'), 1, {n})) - {shown}) == 0"
        if lang == "vi":
            txt = f"tổng các số nguyên từ 1 đến {n} bằng {shown}"
        else:
            txt = f"the sum of integers from 1 to {n} equals {shown}"
        topic = "k12_sequences"
    elif mode == "log_val":
        base = rng.choice([2, 3, 5, 10])
        k = rng.randint(2, 5)
        n = base**k
        shown = k if force_true else k + rng.choice([-1, 1, 2])
        sym_expr = f"sp.simplify(sp.log({n}, {base}) - {shown}) == 0"
        if lang == "vi":
            txt = f"log cơ số {base} của {n} bằng {shown}"
        else:
            txt = f"log base {base} of {n} equals {shown}"
        topic = "k12_exp_log"
    else:
        n = rng.randint(4, 8)
        val = math.factorial(n)
        shown = val if force_true else val + rng.choice([6, 12, -10])
        sym_expr = f"sp.simplify(sp.factorial({n}) - {shown}) == 0"
        txt = f"{n}! = {shown}"
        topic = "k12_combinatorics_prob"
    return txt, sym_expr, force_true, topic


CLAIM_BUILDERS = [
    (claim_last_digit, 24),
    (claim_last_two_digits, 10),
    (claim_divisible_or_remainder, 22),
    (claim_arithmetic_spoken, 18),
    (claim_prime_or_square_or_gcd, 14),
    (claim_algebra_or_calc, 12),
]


def _pick_claim(rng: random.Random, lang: str, force_true: bool):
    fns = [f for f, _ in CLAIM_BUILDERS]
    wts = [w for _, w in CLAIM_BUILDERS]
    return rng.choices(fns, weights=wts, k=1)[0](rng, lang, force_true)


# Prompt wrappers (EN & VI) for per-claim list vs all-hold vs single-claim
LIST_WRAPPERS_VI = [
    "dùng sympy để verify các mệnh đề toán trong đoạn text sau đây:\n{body}",
    "Dùng SymPy kiểm tra từng mệnh đề toán học trong đoạn văn sau (trả về list True/False trong `result`):\n{body}",
    "Kiểm tra từng khẳng định toán học sau đúng hay sai:\n{body}",
    "Check các mệnh đề toán sau giúp mình:\n{body}",
    "Xác minh từng phát biểu toán học trong đoạn text dưới đây:\n{body}",
]

LIST_WRAPPERS_EN = [
    "Use SymPy to verify each math claim in the following text:\n{body}",
    "Verify every mathematical statement in the text below (return a list of booleans in `result`):\n{body}",
    "Check whether each math claim in this passage is true or false:\n{body}",
    "Fact-check all the math statements in this text:\n{body}",
    "Verify each of these math statements:\n{body}",
]

ALL_WRAPPERS_VI = [
    "Kiểm tra xem tất cả các mệnh đề toán học sau có đều đúng không (`result = True/False`):\n{body}",
    "Đoạn text sau có chứa toàn bộ các khẳng định toán học đúng không?\n{body}",
    "Dùng SymPy kiểm chứng toàn bộ các phát biểu toán dưới đây (`result = True` chỉ khi tất cả đều đúng):\n{body}",
]

ALL_WRAPPERS_EN = [
    "Check whether all mathematical claims in the following text are true (`result = True/False`):\n{body}",
    "Are all the math statements in this passage correct?\n{body}",
    "Use SymPy to verify that every claim below holds (`result = True` only if all hold):\n{body}",
]

SINGLE_WRAPPERS_VI = [
    "Dùng SymPy kiểm tra mệnh đề sau đúng hay sai:\n{body}",
    "Khẳng định sau đúng hay sai?\n{body}",
    "Verify mệnh đề toán sau:\n{body}",
    "{body} — đúng hay sai?",
]

SINGLE_WRAPPERS_EN = [
    "Use SymPy to check if this math statement is true or false:\n{body}",
    "Is the following mathematical statement true or false?\n{body}",
    "Verify this math claim:\n{body}",
    "Check whether this is true: {body}",
]


def _format_body(claims: list[str], lang: str, rng: random.Random) -> str:
    if len(claims) == 1:
        return claims[0]
    fmt = rng.choice(["lines", "bullets", "numbered", "paragraph"])
    if fmt == "lines":
        return "\n".join(claims)
    if fmt == "bullets":
        return "\n".join(f"- {c}" for c in claims)
    if fmt == "numbered":
        return "\n".join(f"{i}. {c}" for i, c in enumerate(claims, 1))
    # Natural prose paragraph embedding multiple claims
    if lang == "vi":
        joiners = [". Ngoài ra, ", "; đồng thời ", ". Bên cạnh đó, ", ", và "]
        intro = rng.choice(["Trong bài học hôm nay, ta có các nhận xét: ", "Xét đoạn ghi chú sau: ", ""])
    else:
        joiners = [". Moreover, ", "; furthermore, ", ". In addition, ", ", and "]
        intro = rng.choice(["In today's notes, we claim that ", "Consider the following note: ", ""])
    out = intro + claims[0]
    for c in claims[1:]:
        out += rng.choice(joiners) + c
    return out + "."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/v4_multiclaim_verify.jsonl"))
    parser.add_argument("--target-count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=202699)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument(
        "--dedup-against",
        type=Path,
        nargs="*",
        default=[
            Path("data/train_v3.jsonl"),
            Path("data/val_v3.jsonl"),
            Path("data/benchmark_v3.jsonl"),
            Path("data/v4_hard_prog.jsonl"),
        ],
    )
    args = parser.parse_args()

    rng = random.Random(args.seed)
    seen_d: set[str] = set()
    for p in args.dedup_against:
        if p.exists():
            for r in load_jsonl(p):
                seen_d.add(dedup_hash(r))

    accepted: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    t0 = time.time()
    rid = 0
    attempts = 0
    max_attempts = args.target_count * 6

    while len(accepted) < args.target_count and attempts < max_attempts:
        attempts += 1
        lang = rng.choice(["vi", "en"])
        # 55% multi-claim list [True, False, ...], 20% multi-claim all-hold bool, 25% single-claim bool
        u = rng.random()
        if u < 0.55:
            mode = "list"
            k = rng.choice([2, 2, 3, 3, 4])
        elif u < 0.75:
            mode = "all"
            k = rng.choice([2, 3])
        else:
            mode = "single"
            k = 1

        if mode == "all":
            # Balance 50% all-True, 50% at least one False
            all_true = rng.choice([True, False])
            if all_true:
                truths = [True] * k
            else:
                truths = [True] * k
                truths[rng.randrange(k)] = False
                if k >= 3 and rng.random() < 0.4:
                    truths[rng.randrange(k)] = False
        else:
            truths = [rng.choice([True, False]) for _ in range(k)]

        claim_texts: list[str] = []
        claim_exprs: list[str] = []
        topics: list[str] = []
        for tr in truths:
            txt, expr, _, top = _pick_claim(rng, lang, tr)
            claim_texts.append(txt)
            claim_exprs.append(expr)
            topics.append(top)

        body = _format_body(claim_texts, lang, rng)

        lines = ["import sympy as sp"]
        for i, expr in enumerate(claim_exprs, 1):
            lines.append(f"c{i} = {expr}")

        if mode == "list":
            res_list = ", ".join(f"bool(c{i})" for i in range(1, k + 1))
            lines.append(f"result = [{res_list}]")
            exp_repr = str(truths)
            eval_mode = "exact"
            task_type = "sympy_verify_solution"
            tpl = rng.choice(LIST_WRAPPERS_VI if lang == "vi" else LIST_WRAPPERS_EN)
            pstyle = "open_ended" if ("sympy" not in tpl.lower()) else "headerless"
        elif mode == "all":
            res_and = " and ".join(f"bool(c{i})" for i in range(1, k + 1))
            lines.append(f"result = bool({res_and})")
            exp_repr = str(all(truths))
            eval_mode = "bool_eq"
            task_type = "sympy_verify_solution"
            tpl = rng.choice(ALL_WRAPPERS_VI if lang == "vi" else ALL_WRAPPERS_EN)
            pstyle = "open_ended" if ("sympy" not in tpl.lower()) else "headerless"
        else:
            lines.append("result = bool(c1)")
            exp_repr = str(truths[0])
            eval_mode = "bool_eq"
            task_type = "sympy_prove_identity"
            tpl = rng.choice(SINGLE_WRAPPERS_VI if lang == "vi" else SINGLE_WRAPPERS_EN)
            pstyle = "open_ended" if ("sympy" not in tpl.lower()) else "headerless"

        code = "\n".join(lines)
        prompt = tpl.format(body=body)

        row = {
            "lang": lang,
            "task_type": task_type,
            "category": "number_theory",
            "difficulty": "medium" if k <= 2 else "hard",
            "level": "k12_high",
            "topic": topics[0],
            "subtopic": f"multiclaim_text_verify_{mode}",
            "skill": "verify_and_audit" if task_type == "sympy_verify_solution" else "prove_or_counterexample",
            "complexity": "L2_multistep" if k <= 2 else "L3_constrained",
            "notation_style": "mixed_chat_informal",
            "prompt_style": pstyle,
            "problem": body,
            "text_solution": body,
            "prompt": prompt,
            "sympy_code": code,
            "target": code,
            "expected_repr": exp_repr,
            "eval_mode": eval_mode,
            "eval_method": "mechanical",
            "preserve_prompt": True,
        }

        dh = dedup_hash(row)
        if dh in seen_d:
            stats["dup"] += 1
            continue

        vres = verify_sympy_code(
            code,
            expected_repr=exp_repr,
            eval_mode=eval_mode,
            timeout_s=args.timeout,
            require_sympy_verify=True,
            forbid_caret=True,
        )
        if vres["verdict"] != "PASS":
            stats[f"fail_{vres['verdict_reason']}"] += 1
            continue

        rid += 1
        row["id"] = f"v4_multiclaim_{rid:05d}"
        row["problem_group_id"] = f"grp_v4_multiclaim_{rid:05d}"
        seen_d.add(dh)
        accepted.append(row)
        stats[f"ok_{mode}"] += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in accepted:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Wrote {len(accepted)} verified multi-claim rows to {args.out} in {time.time() - t0:.1f}s")
    print("Stats:", dict(stats))
    print("By lang:", dict(Counter(r["lang"] for r in accepted)))
    print("By task:", dict(Counter(r["task_type"] for r in accepted)))
    print("By style:", dict(Counter(r["prompt_style"] for r in accepted)))


if __name__ == "__main__":
    main()
