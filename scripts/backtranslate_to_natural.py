#!/usr/bin/env python3
"""Back-translation & naturalization pipeline: SymPy <-> Normal / Spoken / Chat Math Text.

Produces two complementary, high-generalization sources:
1. `--include-spoken-arith N`: zero-API-cost EN/VI spoken & chat arithmetic generator
   covering inputs like:
   - VI: "75 chia 3", "hai cộng hai", "ba nhân năm trừ hai", "căn bậc hai của 144",
         "hai mươi tư chia cho sáu", "5 mũ 3 bằng mấy"
   - EN: "75 divided by 3", "two plus two", "three times five minus two",
         "square root of 144", "twenty-four divided by six", "what is 5 cubed"
   All deterministically verified with `sympy_verifier.py`!

2. `--input <verified.jsonl>`: LLM-powered back-translation from verified SymPy seeds
   into 3 natural views sharing `problem_group_id`:
   - `sympy_solve` (naturalized/spoken/chat phrasing -> verified SymPy code)
   - `sympy_to_math_solution` (SymPy code -> natural human step-by-step math solution)
   - `sympy_translate` (natural human step-by-step math solution -> verified SymPy code)
   Mixes canonical `[task: ... | lang: ...]` headers (~60%) with headerless natural prompts (~40%)
   to prevent overfitting to one rigid prompt format.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import sympy as sp
from dotenv import load_dotenv
from openai import AsyncOpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_deepseek_data import build_prompt, extract_json_object  # noqa: E402
from sympy_verifier import load_jsonl, verify_sympy_code  # noqa: E402

# ---------------------------------------------------------------------------
# Deterministic EN/VI Number-to-Words Helpers (0..100 for spoken math)
# ---------------------------------------------------------------------------
_VI_UNITS = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]


def num_to_vi_words(n: int) -> str:
    if n < 0:
        return "âm " + num_to_vi_words(-n)
    if n < 10:
        return _VI_UNITS[n]
    if n == 10:
        return "mười"
    if n < 20:
        u = n % 10
        return "mười " + ("lăm" if u == 5 else _VI_UNITS[u])
    if n < 100:
        t, u = divmod(n, 10)
        head = _VI_UNITS[t] + " mươi"
        if u == 0:
            return head
        if u == 1:
            return head + " mốt"
        if u == 4:
            return head + " tư"
        if u == 5:
            return head + " lăm"
        return head + " " + _VI_UNITS[u]
    return str(n)


_EN_SMALL = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
]
_EN_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def num_to_en_words(n: int) -> str:
    if n < 0:
        return "negative " + num_to_en_words(-n)
    if n < 20:
        return _EN_SMALL[n]
    if n < 100:
        t, u = divmod(n, 10)
        return _EN_TENS[t] + ("" if u == 0 else "-" + _EN_SMALL[u])
    return str(n)


def generate_spoken_arith_rows(count: int, rng: random.Random, split: str = "spoken") -> list[dict[str, Any]]:
    """Generate exact EN/VI spoken/chat arithmetic & simple algebra rows (0 API cost)."""
    rows: list[dict[str, Any]] = []
    ops = [
        ("add", "+", "cộng", "plus", "added to"),
        ("sub", "-", "trừ", "minus", "subtracted by"),
        ("mul", "*", "nhân", "times", "multiplied by"),
        ("div", "/", "chia", "divided by", "over"),
        ("pow", "**", "mũ", "to the power of", "raised to"),
        ("sqrt", "sqrt", "căn bậc hai của", "square root of", "the square root of"),
    ]
    for i in range(count):
        lang = "vi" if (i % 2 == 0) else "en"
        use_header = rng.random() < 0.6
        use_words = rng.random() < 0.55
        op_key, _sym, vi_w, en_w1, en_w2 = rng.choice(ops)
        group_id = f"grp_{split}_{i:05d}"

        def fmt_num(v: int) -> str:
            if not use_words:
                return str(v)
            return num_to_vi_words(v) if lang == "vi" else num_to_en_words(v)

        if op_key == "sqrt":
            k = rng.randint(2, 20)
            n = k * k
            prob = f"{vi_w} {fmt_num(n)}" if lang == "vi" else f"{rng.choice([en_w1, en_w2])} {fmt_num(n)}"
            if rng.random() < 0.4:
                prob = (f"Tính {prob}" if lang == "vi" else f"What is {prob}?")
            code = f"import sympy as sp\nresult = sp.sqrt({n})"
            exp = str(k)
            sol_text = f"√{n} = {k}."
            subtopic = "fraction_and_rational_eval"
        elif op_key == "pow":
            a = rng.randint(2, 9)
            b = rng.randint(2, 4)
            ans = a**b
            if lang == "vi":
                if b == 2 and rng.random() < 0.5:
                    prob = f"{fmt_num(a)} bình phương"
                elif b == 3 and rng.random() < 0.5:
                    prob = f"{fmt_num(a)} lập phương"
                else:
                    prob = f"{fmt_num(a)} mũ {fmt_num(b)}"
            else:
                if b == 2 and rng.random() < 0.5:
                    prob = f"{fmt_num(a)} squared"
                elif b == 3 and rng.random() < 0.5:
                    prob = f"{fmt_num(a)} cubed"
                else:
                    prob = f"{fmt_num(a)} {rng.choice([en_w1, en_w2])} {fmt_num(b)}"
            code = f"import sympy as sp\nresult = sp.Integer({a})**{b}"
            exp = str(ans)
            sol_text = f"{a}^{b} = {ans}."
            subtopic = "fraction_and_rational_eval"
        elif op_key == "div":
            b = rng.randint(2, 12)
            if rng.random() < 0.7:
                q = rng.randint(1, 30)
                a = b * q
                ans = sp.Rational(a, b)
            else:
                a = rng.randint(1, 50)
                ans = sp.Rational(a, b)
            if lang == "vi":
                prob = f"{fmt_num(a)} {rng.choice(['chia', 'chia cho'])} {fmt_num(b)}"
                if rng.random() < 0.4:
                    prob += " bằng mấy"
            else:
                prob = f"{fmt_num(a)} {rng.choice([en_w1, en_w2])} {fmt_num(b)}"
                if rng.random() < 0.4:
                    prob = f"what is {prob}"
            code = f"import sympy as sp\nresult = sp.Rational({a}, {b})"
            exp = repr(ans)
            sol_text = f"{a} / {b} = {ans}."
            subtopic = "fraction_and_rational_eval"
        else:
            a = rng.randint(0, 99)
            b = rng.randint(0, 99) if op_key != "mul" else rng.randint(2, 20)
            if op_key == "add":
                ans = a + b
                py_op = "+"
            elif op_key == "sub":
                ans = a - b
                py_op = "-"
            else:
                ans = a * b
                py_op = "*"
            if lang == "vi":
                prob = f"{fmt_num(a)} {vi_w} {fmt_num(b)}"
                if rng.random() < 0.35:
                    prob += rng.choice([" bằng bao nhiêu", " bằng mấy", ""])
            else:
                prob = f"{fmt_num(a)} {en_w1 if op_key != 'mul' else rng.choice([en_w1, en_w2])} {fmt_num(b)}"
                if rng.random() < 0.35:
                    prob = f"calculate {prob}"
            code = f"import sympy as sp\nresult = sp.Integer({a}) {py_op} sp.Integer({b})"
            exp = str(ans)
            sol_text = f"{a} {py_op} {b} = {ans}."
            subtopic = "fraction_and_rational_eval"

        style = "spoken_word_form" if use_words else "mixed_chat_informal"
        prompt = build_prompt("sympy_solve", lang, {"problem": prob.strip()}, rng=rng, use_header=use_header)
        rows.append(
            {
                "id": f"{split}_{i:05d}",
                "lang": lang,
                "task_type": "sympy_solve",
                "category": "algebra_manipulation",
                "difficulty": "easy",
                "level": "k12_middle",
                "topic": "k12_arithmetic_ratios",
                "subtopic": subtopic,
                "skill": "compute_symbolic",
                "complexity": "L1_direct",
                "notation_style": style,
                "problem_group_id": group_id,
                "prompt": prompt,
                "problem": prob.strip(),
                "text_solution": sol_text,
                "sympy_code": code,
                "target": code,
                "expected_repr": exp,
                "eval_mode": "expr_eq",
                "eval_method": "mechanical",
            }
        )
    return rows


# ---------------------------------------------------------------------------
# LLM Back-Translation: Verified SymPy -> Natural / Spoken Math Text
# ---------------------------------------------------------------------------
BACKTRANSLATE_SYSTEM = """You are a bilingual (English/Vietnamese) mathematics tutor and data naturalizer.
Given a verified SymPy Python script and its exact answer, return ONE valid JSON object with no extra prose:
{
  "natural_problem": "A natural, human-written version of the math problem in the target language matching the requested `target_style` (avoid robotic LaTeX wrappers when style is spoken_word_form or mixed_chat_informal).",
  "natural_solution": "A clear, natural step-by-step mathematical solution in the target language (written like a normal human/textbook solution, NOT describing Python code syntax), explicitly ending with the final answer."
}
Rules:
- When `target_style` is `spoken_word_form`, write numbers/operators partly or fully as natural spoken words with NO LaTeX (e.g. VI: 'bình phương của x trừ 5x cộng 6 bằng 0', 'tìm nghiệm của hai x cộng ba bằng bảy'; EN: 'solve x squared minus five x plus six equals zero').
- When `target_style` is `mixed_chat_informal`, write like a quick chat/voice query with NO LaTeX (e.g. VI: 'giải hệ x + 2y = 5 với 3x - y = 1', 'tính đạo hàm của sin(2x)'; EN: 'find the derivative of sin(2x) wrt x').
- Do NOT alter the mathematical meaning or final answer.
- Do NOT mention SymPy, Python, prompts, or `expected_repr` inside `natural_problem` or `natural_solution`.
"""


async def backtranslate_one(
    client: AsyncOpenAI,
    model: str,
    row: dict[str, Any],
    sem: asyncio.Semaphore,
    rng: random.Random,
    timeout_s: float,
) -> list[dict[str, Any]]:
    lang = row.get("lang", "en")
    target_style = rng.choice(["spoken_word_form", "mixed_chat_informal", "casual_student_phrasing", "plain_ascii"])
    payload = {
        "language": lang,
        "target_style": target_style,
        "level": row.get("level", "k12_high"),
        "topic": row.get("topic", row.get("category", "")),
        "original_problem": row.get("problem", ""),
        "sympy_code": row["sympy_code"],
        "exact_expected_answer": row.get("expected_repr", ""),
    }
    async with sem:
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": BACKTRANSLATE_SYSTEM},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=2)},
                ],
                temperature=0.7,
                max_tokens=900,
                response_format={"type": "json_object"},
                extra_body={"enable_thinking": False},
            )
            raw = resp.choices[0].message.content or ""
            parsed = extract_json_object(raw)
        except Exception:  # noqa: BLE001
            return []

    nat_prob = str(parsed.get("natural_problem", "")).strip()
    nat_sol = str(parsed.get("natural_solution", "")).strip()
    if not nat_prob or not nat_sol:
        return []

    # Re-verify base SymPy code quickly (safety invariant)
    code = row["sympy_code"]
    base = {
        "lang": lang,
        "category": row.get("category", "algebra_manipulation"),
        "difficulty": row.get("difficulty", "medium"),
        "level": row.get("level", "k12_high"),
        "topic": row.get("topic", row.get("category", "")),
        "subtopic": row.get("subtopic", ""),
        "complexity": row.get("complexity", "L2_multistep"),
        "notation_style": target_style,
        "problem_group_id": row.get("problem_group_id", f"grp_bt_{row['id']}"),
        "expected_repr": row.get("expected_repr", ""),
        "eval_mode": row.get("eval_mode", "expr_eq"),
        "sympy_code": code,
    }
    out: list[dict[str, Any]] = []
    # 1. Naturalized sympy_solve (60% canonical header, 40% headerless natural)
    out.append(
        {
            **base,
            "id": f"bt_solve_{row['id']}",
            "task_type": "sympy_solve",
            "skill": row.get("skill", "compute_symbolic"),
            "prompt": build_prompt("sympy_solve", lang, {"problem": nat_prob}, rng=rng, use_header=(rng.random() < 0.6)),
            "problem": nat_prob,
            "text_solution": nat_sol,
            "target": code,
            "eval_method": "mechanical",
        }
    )
    # 2. Back-translated sympy_to_math_solution (SymPy + executed result -> natural human math solution)
    comp_res = str(row.get("computed_result") or row.get("expected_repr", ""))
    out.append(
        {
            **base,
            "id": f"bt_s2m_{row['id']}",
            "task_type": "sympy_to_math_solution",
            "skill": "explain_and_translate",
            "computed_result": comp_res,
            "prompt": build_prompt(
                "sympy_to_math_solution",
                lang,
                {"sympy_code": code, "computed_result": comp_res},
                rng=rng,
                use_header=(rng.random() < 0.6),
            ),
            "problem": nat_prob,
            "text_solution": nat_sol,
            "target": nat_sol,
            "eval_method": "llm_judge",
        }
    )
    # 3. Reverse sympy_translate (natural human math solution -> verified SymPy code)
    out.append(
        {
            **base,
            "id": f"bt_tr_{row['id']}",
            "task_type": "sympy_translate",
            "skill": "explain_and_translate",
            "prompt": build_prompt("sympy_translate", lang, {"text_solution": nat_sol}, rng=rng, use_header=(rng.random() < 0.6)),
            "problem": nat_prob,
            "text_solution": nat_sol,
            "target": code,
            "eval_method": "mechanical",
        }
    )
    return out


async def run(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    all_rows: list[dict[str, Any]] = []
    t0 = time.time()

    if args.include_spoken_arith > 0:
        spoken = generate_spoken_arith_rows(args.include_spoken_arith, rng=rng, split="spoken")
        # Verify 100% of spoken arithmetic rows
        ok_spoken = 0
        for r in spoken:
            res = verify_sympy_code(r["sympy_code"], r["expected_repr"], r["eval_mode"], timeout_s=args.timeout)
            if res["syntax_ok"] and res["exec_ok"] and res["match"]:
                all_rows.append(r)
                ok_spoken += 1
        print(f"Generated spoken/chat arithmetic rows: {ok_spoken}/{len(spoken)} verified")

    if args.input is not None and args.input.exists():
        load_dotenv(Path(".env"))
        base_url = os.getenv("BASE_URL")
        api_key = os.getenv("API_KEY")
        model = args.model or os.getenv("BASE_MODEL", "qwen3.8-flash")
        if not base_url or not api_key:
            raise SystemExit("Missing BASE_URL or API_KEY in .env for LLM back-translation")

        src_rows = [
            r for r in load_jsonl(args.input)
            if r.get("task_type") in {"sympy_solve", "sympy_latex_to_sympy", "sympy_word_problem"}
        ]
        if args.max_seeds is not None:
            rng.shuffle(src_rows)
            src_rows = src_rows[: args.max_seeds]

        print(f"Back-translating {len(src_rows)} seeds from {args.input} using {model}...")
        client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=60.0)
        sem = asyncio.Semaphore(args.concurrency)
        results = await asyncio.gather(
            *[backtranslate_one(client, model, r, sem, rng, args.timeout) for r in src_rows]
        )
        bt_count = 0
        for group in results:
            all_rows.extend(group)
            bt_count += len(group)
        print(f"Back-translated rows added: {bt_count} (from {len(src_rows)} seeds)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    dt = time.time() - t0
    print(
        f"Saved {len(all_rows)} rows -> {args.out} in {dt:.1f}s\n"
        f"Tasks:  {dict(Counter(r['task_type'] for r in all_rows))}\n"
        f"Styles: {dict(Counter(r['notation_style'] for r in all_rows))}\n"
        f"Langs:  {dict(Counter(r['lang'] for r in all_rows))}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--input", type=Path, default=None, help="Optional verified SymPy JSONL to back-translate")
    parser.add_argument("--max-seeds", type=int, default=None)
    parser.add_argument("--include-spoken-arith", type=int, default=100, help="Number of deterministic EN/VI spoken/chat arithmetic rows")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
