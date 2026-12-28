#!/usr/bin/env python3
"""Build v4 SymPy-only datasets (L1 -> L5_extreme, 12 N-templates per task) & hard/open benchmark.

Outputs:
- `data/train_v4_sympy.jsonl`: 100% SymPy-only mechanical tasks, L1 -> L5_extreme,
  re-rendered across 12 EN + 12 VI templates (40% structured / 30% headerless / 30% open-ended).
- `data/val_v4_sympy.jsonl`: matching SymPy-only validation split (zero leakage).
- `data/benchmark_v4_hard_open.jsonl`: held-out L4/L5_extreme + open-ended/bare EN & VI
  benchmark (including 12 bare spoken/conversational sanity prompts), strictly disjoint
  from train_v4, val_v4, and benchmark_v3.
- `results/v4_dataset_report.json`: full coverage, length, and zero-leakage audit.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import SYMPY_ONLY_TASKS, build_prompt, sample_diverse_prompt  # noqa: E402
from sympy_verifier import dedup_hash, load_jsonl, problem_hash, verify_sympy_code  # noqa: E402

SYMPY_SET = set(SYMPY_ONLY_TASKS)


def is_collapsed_verify_step(row: dict[str, Any]) -> bool:
    if row.get("task_type") != "sympy_verify_step":
        return False
    code = row.get("sympy_code") or row.get("target") or ""
    assigned = set(re.findall(r"\bresult\s*=\s*(\d+)\b", code))
    if str(row.get("expected_repr", "")) == "0" and assigned.issubset({"0", "1"}):
        return True
    return False


def bare_spoken_sanity_rows() -> list[dict[str, Any]]:
    """12 bare/conversational EN + VI sanity prompts with ZERO task header or SymPy mention."""
    raw = [
        ("en", "75 divided by 3", "import sympy as sp\nresult = sp.Rational(75, 3)", "25", "expr_eq"),
        ("en", "what is the square root of 144", "import sympy as sp\nresult = sp.sqrt(144)", "12", "expr_eq"),
        ("en", "Solve x^2 - 5x + 6 < 0", "import sympy as sp\nx = sp.Symbol('x', real=True)\nresult = sp.solveset(x**2 - 5*x + 6 < 0, x, sp.S.Reals)", "Interval.open(2, 3)", "set_eq"),
        ("en", "Find the derivative of sin(3x)*exp(2x) with respect to x", "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.diff(sp.sin(3*x)*sp.exp(2*x), x)", "2*exp(2*x)*sin(3*x) + 3*exp(2*x)*cos(3*x)", "expr_eq"),
        ("en", "Solve the system: x + 2y = 5 and 3x - y = 1", "import sympy as sp\nx, y = sp.symbols('x y')\nresult = sp.solve([sp.Eq(x + 2*y, 5), sp.Eq(3*x - y, 1)], [x, y])", "{x: 1, y: 2}", "dict_eq"),
        ("en", "Integrate x*exp(-x) from 0 to infinity", "import sympy as sp\nx = sp.Symbol('x', real=True, positive=True)\nresult = sp.integrate(x*sp.exp(-x), (x, 0, sp.oo))", "1", "expr_eq"),
        ("vi", "75 chia 3 bằng mấy", "import sympy as sp\nresult = sp.Rational(75, 3)", "25", "expr_eq"),
        ("vi", "hai cộng hai nhân ba bằng bao nhiêu", "import sympy as sp\nresult = sp.Integer(2) + sp.Integer(2)*sp.Integer(3)", "8", "expr_eq"),
        ("vi", "Giải bất phương trình x^2 - 5x + 6 < 0", "import sympy as sp\nx = sp.Symbol('x', real=True)\nresult = sp.solveset(x**2 - 5*x + 6 < 0, x, sp.S.Reals)", "Interval.open(2, 3)", "set_eq"),
        ("vi", "Giải hệ phương trình: x + 2*y = 5 và 3*x - y = 1.", "import sympy as sp\nx, y = sp.symbols('x y')\nresult = sp.solve([sp.Eq(x + 2*y, 5), sp.Eq(3*x - y, 1)], [x, y])", "{x: 1, y: 2}", "dict_eq"),
        ("vi", "Tính đạo hàm của x^3 - 4*x^2 + 7*x - 1 tại x = 2", "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.diff(x**3 - 4*x**2 + 7*x - 1, x).subs(x, 2)", "3", "expr_eq"),
        ("vi", "Tính tích phân từ 0 đến 1 của 3*x^2 + 2*x dx", "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.integrate(3*x**2 + 2*x, (x, 0, 1))", "2", "expr_eq"),
    ]
    out: list[dict[str, Any]] = []
    for i, (lang, prob, code, exp, mode) in enumerate(raw, start=1):
        out.append({
            "id": f"v4_bare_sanity_{i:02d}",
            "lang": lang,
            "task_type": "sympy_solve",
            "category": "algebra_manipulation",
            "difficulty": "easy",
            "level": "k12_middle",
            "topic": "k12_arithmetic_ratios",
            "subtopic": "bare_conversational_sanity",
            "skill": "compute_symbolic",
            "complexity": "L1_direct",
            "notation_style": "spoken_word_form",
            "prompt_style": "open_ended",
            "problem_group_id": f"grp_v4_bare_sanity_{i:02d}",
            "problem": prob,
            "prompt": prob,
            "sympy_code": code,
            "target": code,
            "expected_repr": exp,
            "eval_mode": mode,
            "eval_method": "mechanical",
            "preserve_prompt": True,
        })
    # Add 2 explicit multi-claim natural-text number-theory sanity checks (VI & EN)
    mc_raw = [
        (
            "vi",
            "dùng sympy để verify các mệnh đề toán trong đoạn text sau đây:\n75 chia 25 bằng 3\n2025 mũ 5 có số tận cùng là 5",
            "import sympy as sp\nc1 = sp.simplify(sp.Rational(75, 25) - 3) == 0\nc2 = sp.simplify(sp.Mod(sp.Integer(2025)**5, 10) - 5) == 0\nresult = [bool(c1), bool(c2)]",
            "[True, True]",
        ),
        (
            "en",
            "Use SymPy to verify each math claim in the following text:\n96 divided by 12 equals 8\n7^100 ends in 3\n97 is a prime number",
            "import sympy as sp\nc1 = sp.simplify(sp.Rational(96, 12) - 8) == 0\nc2 = sp.simplify(sp.Integer(pow(7, 100, 10)) - 3) == 0\nc3 = bool(sp.isprime(97))\nresult = [bool(c1), bool(c2), bool(c3)]",
            "[True, False, True]",
        ),
    ]
    for j, (lang, prompt, code, exp) in enumerate(mc_raw, start=1):
        out.append({
            "id": f"v4_multiclaim_sanity_{j:02d}",
            "lang": lang,
            "task_type": "sympy_verify_solution",
            "category": "number_theory",
            "difficulty": "medium",
            "level": "k12_high",
            "topic": "uni_number_theory_discrete",
            "subtopic": "multiclaim_text_verify_list",
            "skill": "verify_and_audit",
            "complexity": "L2_multistep",
            "notation_style": "mixed_chat_informal",
            "prompt_style": "open_ended",
            "problem_group_id": f"grp_v4_multiclaim_sanity_{j:02d}",
            "problem": prompt,
            "text_solution": prompt,
            "prompt": prompt,
            "sympy_code": code,
            "target": code,
            "expected_repr": exp,
            "eval_mode": "exact",
            "eval_method": "mechanical",
            "preserve_prompt": True,
        })
    return out


def _clean_row(row: dict[str, Any]) -> dict[str, Any] | None:
    tt = row.get("task_type", "")
    if tt not in SYMPY_SET:
        return None
    if is_collapsed_verify_step(row):
        return None
    code = (row.get("target") or row.get("sympy_code") or "").strip()
    if not code or "import sympy" not in code or "result" not in code:
        return None
    if str(row.get("expected_repr", "")).strip() in {"None", "nan", "zoo"}:
        return None
    out = dict(row)
    out["sympy_code"] = code
    out["target"] = code
    out["eval_method"] = "mechanical"
    return out


def _render_row_prompt(
    row: dict[str, Any],
    rng: random.Random,
    structured_prob: float,
    headerless_prob: float,
) -> dict[str, Any]:
    out = dict(row)
    if out.get("preserve_prompt") and out.get("prompt"):
        out.setdefault("prompt_style", "open_ended")
        return out
    prompt_txt, pstyle = sample_diverse_prompt(
        out["task_type"],
        out.get("lang", "en"),
        out,
        rng=rng,
        structured_prob=structured_prob,
        headerless_prob=headerless_prob,
    )
    out["prompt"] = prompt_txt
    out["prompt_style"] = pstyle
    return out


def _fits_token_budget(row: dict[str, Any], tokenizer: Any, max_in: int, max_tgt: int) -> bool:
    if tokenizer is None:
        return True
    in_len = len(tokenizer(row["prompt"], add_special_tokens=True)["input_ids"])
    tgt_len = len(tokenizer(row["target"], add_special_tokens=False)["input_ids"]) + 1
    return in_len <= max_in and tgt_len <= max_tgt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-train", type=Path, default=Path("data/train_v3.jsonl"))
    parser.add_argument("--v3-val", type=Path, default=Path("data/val_v3.jsonl"))
    parser.add_argument("--v3-bench", type=Path, default=Path("data/benchmark_v3.jsonl"))
    parser.add_argument(
        "--extra-hard",
        type=Path,
        nargs="*",
        default=[
            Path("data/v4_hard_prog.jsonl"),
            Path("data/v4_llm_l5_extreme.jsonl"),
            Path("data/v4_llm_l4_weak_tasks.jsonl"),
            Path("data/v4_multiclaim_verify.jsonl"),
        ],
    )
    parser.add_argument("--out-train", type=Path, default=Path("data/train_v4_sympy.jsonl"))
    parser.add_argument("--out-val", type=Path, default=Path("data/val_v4_sympy.jsonl"))
    parser.add_argument("--out-bench", type=Path, default=Path("data/benchmark_v4_hard_open.jsonl"))
    parser.add_argument("--out-report", type=Path, default=Path("results/v4_dataset_report.json"))
    parser.add_argument("--tokenizer-model", type=str, default="checkpoints/t5_gemma2_270m_270m_sympy_distill_15ea4744")
    parser.add_argument("--max-input-len", type=int, default=512)
    parser.add_argument("--max-target-len", type=int, default=384)
    parser.add_argument("--hard-bench-count", type=int, default=180)
    parser.add_argument("--hard-val-ratio", type=float, default=0.07)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify-bench", action="store_true", default=True)
    args = parser.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)

    tokenizer = None
    if Path(args.tokenizer_model).exists():
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_model)

    # 1. Collect v3 benchmark hashes as immutable leakage barrier
    bench3_rows = load_jsonl(args.v3_bench) if args.v3_bench.exists() else []
    bench3_d = {dedup_hash(r) for r in bench3_rows}
    bench3_p = {problem_hash(r) for r in bench3_rows}
    bench3_g = {str(r["problem_group_id"]) for r in bench3_rows if r.get("problem_group_id")}

    # 2. Load & filter v3 val (SymPy-only)
    val_rows: list[dict[str, Any]] = []
    val_d: set[str] = set()
    val_p: set[str] = set()
    val_g: set[str] = set()
    stats: Counter[str] = Counter()

    for raw in load_jsonl(args.v3_val):
        row = _clean_row(raw)
        if row is None:
            stats["v3_val_dropped_non_sympy"] += 1
            continue
        row = _render_row_prompt(row, rng, structured_prob=0.40, headerless_prob=0.30)
        if not _fits_token_budget(row, tokenizer, args.max_input_len, args.max_target_len):
            stats["v3_val_dropped_len"] += 1
            continue
        dh, ph = dedup_hash(row), problem_hash(row)
        if dh in bench3_d or ph in bench3_p or dh in val_d:
            stats["v3_val_dropped_dup"] += 1
            continue
        val_rows.append(row)
        val_d.add(dh)
        val_p.add(ph)
        if row.get("problem_group_id"):
            val_g.add(str(row["problem_group_id"]))

    # 3. Load & filter v3 train (SymPy-only)
    train_rows: list[dict[str, Any]] = []
    train_d: set[str] = set()
    train_p: set[str] = set()

    for raw in load_jsonl(args.v3_train):
        row = _clean_row(raw)
        if row is None:
            stats["v3_train_dropped_non_sympy"] += 1
            continue
        row = _render_row_prompt(row, rng, structured_prob=0.40, headerless_prob=0.30)
        if not _fits_token_budget(row, tokenizer, args.max_input_len, args.max_target_len):
            stats["v3_train_dropped_len"] += 1
            continue
        dh, ph = dedup_hash(row), problem_hash(row)
        gid = str(row.get("problem_group_id", ""))
        if dh in bench3_d or ph in bench3_p or (gid and gid in bench3_g):
            stats["v3_train_dropped_bench3_leak"] += 1
            continue
        if dh in val_d or ph in val_p or (gid and gid in val_g):
            stats["v3_train_dropped_val_leak"] += 1
            continue
        if dh in train_d:
            stats["v3_train_dropped_dup"] += 1
            continue
        train_rows.append(row)
        train_d.add(dh)
        train_p.add(ph)

    # 4. Load new L4/L5 hard data, group by problem_group_id, split cleanly into bench_v4 / val_v4 / train_v4
    extra_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    extra_seen_d: set[str] = set()
    for path in args.extra_hard:
        if not path.exists():
            print(f"[Info] Optional hard file not found, skipping: {path}")
            continue
        for idx, raw in enumerate(load_jsonl(path)):
            row = _clean_row(raw)
            if row is None:
                stats["extra_dropped_non_sympy"] += 1
                continue
            dh, ph = dedup_hash(row), problem_hash(row)
            if dh in bench3_d or ph in bench3_p or dh in val_d or ph in val_p or dh in train_d or dh in extra_seen_d:
                stats["extra_dropped_dup"] += 1
                continue
            gid = f"{path.stem}::{row.get('problem_group_id') or idx}"
            row["problem_group_id"] = gid
            extra_groups[gid].append(row)
            extra_seen_d.add(dh)
            stats[f"extra_loaded_{path.stem}"] += 1

    group_keys = sorted(extra_groups.keys())
    rng.shuffle(group_keys)

    bench4_rows: list[dict[str, Any]] = bare_spoken_sanity_rows()
    bench4_d = {dedup_hash(r) for r in bench4_rows}
    bench4_p = {problem_hash(r) for r in bench4_rows}

    total_extra = sum(len(v) for v in extra_groups.values())
    val_hard_target = int(round(total_extra * args.hard_val_ratio))
    bench_hard_added = 0
    val_hard_added = 0

    for gk in group_keys:
        grp = extra_groups[gk]
        if bench_hard_added < args.hard_bench_count:
            # Render hard benchmark mostly open-ended (70%) + headerless (30%)
            for r in grp:
                rr = _render_row_prompt(r, rng, structured_prob=0.0, headerless_prob=0.30)
                if not _fits_token_budget(rr, tokenizer, args.max_input_len, args.max_target_len):
                    stats["extra_dropped_len"] += 1
                    continue
                dh, ph = dedup_hash(rr), problem_hash(rr)
                if dh in bench4_d or ph in bench4_p:
                    continue
                bench4_rows.append(rr)
                bench4_d.add(dh)
                bench4_p.add(ph)
                bench_hard_added += 1
        elif val_hard_added < val_hard_target:
            for r in grp:
                rr = _render_row_prompt(r, rng, structured_prob=0.40, headerless_prob=0.30)
                if not _fits_token_budget(rr, tokenizer, args.max_input_len, args.max_target_len):
                    stats["extra_dropped_len"] += 1
                    continue
                dh, ph = dedup_hash(rr), problem_hash(rr)
                if dh in bench4_d or ph in bench4_p or dh in val_d:
                    continue
                val_rows.append(rr)
                val_d.add(dh)
                val_p.add(ph)
                val_hard_added += 1
        else:
            for r in grp:
                rr = _render_row_prompt(r, rng, structured_prob=0.40, headerless_prob=0.30)
                if not _fits_token_budget(rr, tokenizer, args.max_input_len, args.max_target_len):
                    stats["extra_dropped_len"] += 1
                    continue
                dh, ph = dedup_hash(rr), problem_hash(rr)
                if dh in bench4_d or ph in bench4_p or dh in val_d or ph in val_p or dh in train_d:
                    continue
                train_rows.append(rr)
                train_d.add(dh)
                train_p.add(ph)
                stats["extra_added_train"] += 1

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    # 5. Verify all benchmark_v4_hard_open rows execute & pass cleanly
    if args.verify_bench:
        verified_bench4: list[dict[str, Any]] = []
        for r in bench4_rows:
            req_sp = r["task_type"] in {"sympy_verify_solution", "sympy_prove_identity", "sympy_verify_step"}
            res = verify_sympy_code(
                r["target"],
                expected_repr=r.get("expected_repr"),
                eval_mode=r.get("eval_mode", "expr_eq"),
                timeout_s=6.0,
                require_sympy_verify=req_sp,
                forbid_caret=True,
            )
            if res["verdict"] == "PASS":
                verified_bench4.append(r)
            else:
                stats["bench4_dropped_verify_fail"] += 1
        bench4_rows = verified_bench4

    # 6. Write outputs
    for p, rows in [
        (args.out_train, train_rows),
        (args.out_val, val_rows),
        (args.out_bench, bench4_rows),
    ]:
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 7. Final strict leakage audit
    tr_d = {dedup_hash(r) for r in train_rows}
    tr_p = {problem_hash(r) for r in train_rows}
    va_d = {dedup_hash(r) for r in val_rows}
    va_p = {problem_hash(r) for r in val_rows}
    b4_d = {dedup_hash(r) for r in bench4_rows}
    b4_p = {problem_hash(r) for r in bench4_rows}

    leakage = {
        "train_vs_val_dedup": len(tr_d & va_d),
        "train_vs_val_prob": len(tr_p & va_p),
        "train_vs_bench3_dedup": len(tr_d & bench3_d),
        "train_vs_bench3_prob": len(tr_p & bench3_p),
        "train_vs_bench4_dedup": len(tr_d & b4_d),
        "train_vs_bench4_prob": len(tr_p & b4_p),
        "val_vs_bench4_dedup": len(va_d & b4_d),
    }

    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "count": len(rows),
            "by_task": dict(Counter(r.get("task_type") for r in rows)),
            "by_complexity": dict(Counter(r.get("complexity") for r in rows)),
            "by_difficulty": dict(Counter(r.get("difficulty") for r in rows)),
            "by_lang": dict(Counter(r.get("lang") for r in rows)),
            "by_prompt_style": dict(Counter(r.get("prompt_style") for r in rows)),
        }

    report = {
        "elapsed_s": round(time.time() - t0, 2),
        "stats": dict(stats),
        "leakage": leakage,
        "train_v4_sympy": summarize(train_rows),
        "val_v4_sympy": summarize(val_rows),
        "benchmark_v4_hard_open": summarize(bench4_rows),
    }
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== v4 SymPy-Only Dataset Built ===")
    print(f"train_v4_sympy:         {len(train_rows):,} rows -> {args.out_train}")
    print(f"val_v4_sympy:           {len(val_rows):,} rows -> {args.out_val}")
    print(f"benchmark_v4_hard_open: {len(bench4_rows):,} rows -> {args.out_bench}")
    print("Leakage check:", leakage)
    print("Train complexity:", report["train_v4_sympy"]["by_complexity"])
    print("Train tasks:     ", report["train_v4_sympy"]["by_task"])
    print("Train styles:    ", report["train_v4_sympy"]["by_prompt_style"])


if __name__ == "__main__":
    main()
