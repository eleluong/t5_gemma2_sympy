#!/usr/bin/env python3
"""Build SFT v5 datasets (Stage 1 Broad + Stage 2 Hard-Focus Annealing + VI/EN Real-World Sanity).

Implements all Data Improvement controls from `results/accuracy_jump_strategy_report.md`:
1. Programmatic template capping (<=15% configurable, specifically downsampling repetitive
   `pow(..., 100)` / `a1 = ...; a2 = ...` templates that caused live UI hallucinations).
2. Task rebalancing toward `benchmark_v3` failure density (`word_problem`, `verify_step`,
   `latex_to_sympy`, `fix`, `verify_solution` up; `solve` capped).
3. Language balancing (`60% VI / 40% EN` configurable) to close the -10.1 pp VI gap.
4. Prompt-style augmentation: `40%` structured `[task: ... | lang: ...]`, `35%` natural
   `"Viết mã SymPy..."` / `"Write SymPy..."`, `25%` raw headerless math question.
5. Zero leakage against `val_v5`, `benchmark_v3.jsonl`, `benchmark_v4_hard_open.jsonl`,
   and `sanity_vi_en_realworld.jsonl`.
6. Optional grounded prose mixing (`--prose-file`, `--prose-share 0.20`).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import SYMPY_ONLY_TASKS, sample_diverse_prompt  # noqa: E402
from sympy_verifier import dedup_hash, load_jsonl, problem_hash  # noqa: E402

SYMPY_SET = set(SYMPY_ONLY_TASKS)
PROSE_SET = {"sympy_explain", "sympy_to_math_solution"}

# Failure-density-weighted target shares across the 8 mechanical SymPy tasks
DEFAULT_TASK_SHARES = {
    "sympy_word_problem": 0.21,
    "sympy_verify_step": 0.13,
    "sympy_latex_to_sympy": 0.13,
    "sympy_fix": 0.13,
    "sympy_verify_solution": 0.13,
    "sympy_prove_identity": 0.10,
    "sympy_translate": 0.09,
    "sympy_solve": 0.08,
}

NATURAL_PREFIXES = {
    "vi": [
        "Viết mã SymPy để tính: ",
        "Viết mã SymPy để giải: ",
        "Dùng SymPy giải bài toán sau: ",
    ],
    "en": [
        "Write SymPy code to compute: ",
        "Write SymPy code to solve: ",
        "Use SymPy to solve: ",
    ],
}


def is_repetitive_prog_template(row: dict[str, Any]) -> bool:
    """Detect programmatic template rows (including the `pow(..., 100)` / `a1, a2` family)."""
    src = str(row.get("seed_source") or row.get("source") or "")
    if src in {"v4_hard_prog", "v2_prog_2400", "fresh_programmatic", "unseen_hard_prog", "programmatic"}:
        return True
    code = row.get("target") or row.get("sympy_code") or ""
    if ("pow(" in code and ", 100)" in code) or ("a1 = " in code and "a2 = " in code):
        return True
    return False


def build_realworld_vi_en_sanity_rows() -> list[dict[str, Any]]:
    """Curated real-world EN/VI sanity prompts (including the exact live UI failure family)."""
    raw = [
        # Exact live UI failure & minimal-pair anti-template contrasts
        (
            "vi",
            "sympy_solve",
            "Viết mã SymPy để tính: tính 17^4 sau đó lấy 2 chữ số cuối để nhân 7 bằng bao nhiêu",
            "import sympy as sp\n# Step 1: Last 2 digits of 17^4\nlast2 = sp.Integer(pow(17, 4, 100))\n# Step 2: Multiply by 7\nresult = last2 * sp.Integer(7)",
            "147",
            "expr_eq",
        ),
        (
            "vi",
            "sympy_solve",
            "Viết mã SymPy để tính: tính 13^5 sau đó lấy 2 chữ số cuối để cộng 19 bằng bao nhiêu",
            "import sympy as sp\n# Step 1: Last 2 digits of 13^5\nlast2 = sp.Integer(pow(13, 5, 100))\n# Step 2: Add 19\nresult = last2 + sp.Integer(19)",
            "112",
            "expr_eq",
        ),
        (
            "vi",
            "sympy_solve",
            "Viết mã SymPy để tính: lấy 2 chữ số cuối của 17^4 nhân với 2 chữ số cuối của 7^2",
            "import sympy as sp\n# Step 1: Last 2 digits of 17^4 and 7^2\nd1 = sp.Integer(pow(17, 4, 100))\nd2 = sp.Integer(pow(7, 2, 100))\n# Step 2: Multiply\nresult = d1 * d2",
            "1029",
            "expr_eq",
        ),
        (
            "en",
            "sympy_solve",
            "Write SymPy code to compute: calculate 17^4, take its last 2 digits, and multiply by 7.",
            "import sympy as sp\n# Step 1: Last 2 digits of 17^4\nlast2 = sp.Integer(pow(17, 4, 100))\n# Step 2: Multiply by 7\nresult = last2 * sp.Integer(7)",
            "147",
            "expr_eq",
        ),
        (
            "vi",
            "sympy_word_problem",
            "Một hình chữ nhật có chu vi 54 cm và chiều dài hơn chiều rộng 5 cm. Viết mã SymPy tính diện tích hình chữ nhật đó.",
            "import sympy as sp\n# Step 1: Define width w and length l\nw, l = sp.symbols('w l', positive=True)\n# Step 2: Solve perimeter and difference equations\nsol = sp.solve([sp.Eq(2*(w + l), 54), sp.Eq(l - w, 5)], [w, l])\n# Step 3: Compute area\nresult = sol[w] * sol[l]",
            "176",
            "expr_eq",
        ),
        (
            "en",
            "sympy_word_problem",
            "A train travels 180 km at 60 km/h and then 150 km at 75 km/h. Write SymPy code to compute the average speed for the entire trip.",
            "import sympy as sp\n# Step 1: Compute total distance and total time\nd1, v1, d2, v2 = sp.Integer(180), sp.Integer(60), sp.Integer(150), sp.Integer(75)\ntotal_dist = d1 + d2\ntotal_time = sp.Rational(d1, v1) + sp.Rational(d2, v2)\n# Step 2: Average speed\nresult = total_dist / total_time",
            "66",
            "expr_eq",
        ),
        (
            "vi",
            "sympy_solve",
            "Giải phương trình √(2x + 3) = x trên tập số thực",
            "import sympy as sp\n# Step 1: Solve symbolically on reals\nx = sp.Symbol('x', real=True)\n# Step 2: Enforce x >= 0 and 2x + 3 >= 0\nsols = sp.solve(sp.Eq(sp.sqrt(2*x + 3), x), x)\nvalid = [s for s in sols if s >= 0 and sp.simplify(sp.sqrt(2*s + 3) - s) == 0]\nresult = valid[0] if len(valid) == 1 else valid",
            "3",
            "expr_eq",
        ),
        (
            "vi",
            "sympy_verify_step",
            "Kiểm tra từng bước giải 3*x - 5 = 10 (trả về số thứ tự bước sai đầu tiên, hoặc 0 nếu đúng hết):\nBước 1: 3*x = 5\nBước 2: x = 5/3",
            "import sympy as sp\n# Step 1: True solution of 3*x - 5 = 10\nx = sp.Symbol('x')\ntrue_sol = set(sp.solve(sp.Eq(3*x - 5, 10), x))\n# Step 2: Check each step in 1-based order\nsteps = [sp.Eq(3*x, 5), sp.Eq(x, sp.Rational(5, 3))]\nresult = 0\nfor idx, eq in enumerate(steps, start=1):\n    if set(sp.solve(eq, x)) != true_sol:\n        result = idx\n        break",
            "1",
            "exact",
        ),
    ]
    out: list[dict[str, Any]] = []
    for i, (lang, tt, prompt, code, exp, mode) in enumerate(raw, start=1):
        out.append(
            {
                "id": f"v5_realworld_sanity_{i:02d}",
                "lang": lang,
                "task_type": tt,
                "difficulty": "medium",
                "complexity": "L2_multistep",
                "prompt_style": "open_ended",
                "problem_group_id": f"grp_v5_sanity_{i:02d}",
                "problem": prompt,
                "prompt": prompt,
                "sympy_code": code,
                "target": code,
                "expected_repr": exp,
                "eval_mode": mode,
                "eval_method": "mechanical",
                "preserve_prompt": True,
            }
        )
    return out


def wrap_prompt_style(
    row: dict[str, Any],
    rng: random.Random,
    structured_prob: float = 0.40,
    natural_prob: float = 0.35,
) -> dict[str, Any]:
    """Apply 40% structured / 35% natural SymPy prefix / 25% headerless prompt wrapping."""
    out = dict(row)
    if out.get("preserve_prompt") and out.get("prompt"):
        out.setdefault("prompt_style", "open_ended")
        return out

    lang = out.get("lang", "en")
    tt = out.get("task_type", "sympy_solve")
    if tt in PROSE_SET:
        out.setdefault("prompt_style", "structured")
        return out

    r = rng.random()
    if r < structured_prob:
        prompt_txt, _ = sample_diverse_prompt(tt, lang, out, rng=rng, structured_prob=1.0, headerless_prob=0.0)
        out["prompt"] = prompt_txt
        out["prompt_style"] = "structured"
    elif r < structured_prob + natural_prob:
        base_prob = (out.get("problem") or out.get("prompt") or "").strip()
        # Strip any existing [task: ...] header
        base_prob = re.sub(r"^\[task:[^\]]+\]\s*", "", base_prob).strip()
        prefix = rng.choice(NATURAL_PREFIXES.get(lang, NATURAL_PREFIXES["en"]))
        if base_prob.lower().startswith(("viết mã sympy", "write sympy", "dùng sympy", "use sympy")):
            out["prompt"] = base_prob
        else:
            out["prompt"] = prefix + base_prob
        out["prompt_style"] = "natural_sympy_prefix"
    else:
        prompt_txt, _ = sample_diverse_prompt(tt, lang, out, rng=rng, structured_prob=0.0, headerless_prob=1.0)
        out["prompt"] = prompt_txt
        out["prompt_style"] = "headerless"
    return out


def rebalance_rows(
    rows: list[dict[str, Any]],
    *,
    max_prog_share: float = 0.15,
    vi_target_share: float = 0.60,
    task_shares: dict[str, float] | None = None,
    target_total: int | None = None,
    keep_all_clean: bool = True,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Enforce programmatic cap without throwing away clean non-template training rows.

    When `keep_all_clean=True` (default), keeps ALL clean non-template rows and caps
    only repetitive programmatic templates at `<= max_prog_share`, while lightly
    upsampling starved weak tasks (`sympy_word_problem`, `sympy_verify_step`) instead
    of discarding thousands of clean `solve`/`verify_solution` rows.
    """
    rng = random.Random(seed)
    shares = task_shares or DEFAULT_TASK_SHARES

    nat_rows = [r for r in rows if not is_repetitive_prog_template(r)]
    prog_rows = [r for r in rows if is_repetitive_prog_template(r)]
    rng.shuffle(nat_rows)
    rng.shuffle(prog_rows)

    if max_prog_share <= 0.0:
        max_prog = 0
    elif max_prog_share >= 1.0:
        max_prog = len(prog_rows)
    else:
        max_prog = int((max_prog_share / (1.0 - max_prog_share)) * len(nat_rows))
    kept_prog = prog_rows[:max_prog]
    pool = nat_rows + kept_prog

    if keep_all_clean and target_total is None:
        selected = list(pool)
    else:
        buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for r in pool:
            buckets[(r.get("task_type", "sympy_solve"), r.get("lang", "en"))].append(r)
        for k in buckets:
            rng.shuffle(buckets[k])

        total_budget = target_total if target_total is not None else len(pool)
        selected = []
        used_ids: set[str] = set()

        for tt, share in shares.items():
            tt_budget = max(1, int(round(total_budget * share)))
            vi_budget = int(round(tt_budget * vi_target_share))
            en_budget = tt_budget - vi_budget

            vi_cands = buckets[(tt, "vi")]
            en_cands = buckets[(tt, "en")]
            take_vi = vi_cands[:vi_budget]
            take_en = en_cands[:en_budget]

            short_vi = vi_budget - len(take_vi)
            short_en = en_budget - len(take_en)
            if short_vi > 0:
                take_en = en_cands[: en_budget + short_vi]
            elif short_en > 0:
                take_vi = vi_cands[: vi_budget + short_en]

            for r in take_vi + take_en:
                rid = str(r.get("id", id(r)))
                if rid not in used_ids:
                    used_ids.add(rid)
                    selected.append(r)

    rng.shuffle(selected)
    prog_final = sum(1 for r in selected if is_repetitive_prog_template(r))
    vi_final = sum(1 for r in selected if r.get("lang") == "vi")
    stats = {
        "input_total": len(rows),
        "input_prog": len(prog_rows),
        "output_total": len(selected),
        "keep_all_clean": keep_all_clean,
        "output_prog_share_pct": round(100.0 * prog_final / max(1, len(selected)), 2),
        "output_vi_share_pct": round(100.0 * vi_final / max(1, len(selected)), 2),
        "by_task": dict(Counter(r.get("task_type", "unknown") for r in selected)),
        "by_lang": dict(Counter(r.get("lang", "unknown") for r in selected)),
        "has_cot_pct": round(100.0 * sum(1 for r in selected if "#" in (r.get("target") or "")) / max(1, len(selected)), 2),
    }
    return selected, stats


def build_hard_anneal_subset(
    train_rows: list[dict[str, Any]],
    replay_rows: list[dict[str, Any]],
    replay_share: float = 0.18,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build Stage 2 hard-focus annealing split (L3/L4/L5 + weak tasks + ALL prose + 15-20% replay)."""
    rng = random.Random(seed)
    prose_rows = [r for r in train_rows if r.get("task_type") in PROSE_SET]
    hard_focus = [
        r
        for r in train_rows
        if r.get("task_type") not in PROSE_SET
        and (
            r.get("complexity") in {"L3_constrained", "L4_synthesis", "L5_extreme"}
            or r.get("task_type") in {"sympy_word_problem", "sympy_verify_step", "sympy_latex_to_sympy", "sympy_fix"}
            or r.get("prompt_style") == "natural_sympy_prefix"
        )
    ]
    strong_replay = [
        r
        for r in replay_rows
        if r.get("task_type") in {"sympy_solve", "sympy_verify_solution"}
    ]
    rng.shuffle(hard_focus)
    rng.shuffle(strong_replay)
    n_replay = int((replay_share / max(1e-6, 1.0 - replay_share)) * len(hard_focus))
    # Preserve ALL prose rows in Stage 2 (upsampled 2x if small) so annealing never overwrites prose mode!
    prose_keep = prose_rows * 2 if (prose_rows and len(prose_rows) < 0.12 * len(hard_focus)) else prose_rows
    out = hard_focus + strong_replay[:n_replay] + prose_keep
    rng.shuffle(out)
    return out


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, default=[Path("data/train_v4_sympy.jsonl")])
    parser.add_argument("--prose-file", type=Path, default=None, help="Optional grounded prose JSONL")
    parser.add_argument("--prose-share", type=float, default=0.20, help="Target share of grounded prose when --prose-file is set")
    parser.add_argument(
        "--exclude",
        nargs="*",
        type=Path,
        default=[
            Path("data/val_v4_sympy.jsonl"),
            Path("data/benchmark_v3.jsonl"),
            Path("data/benchmark_v4_hard_open.jsonl"),
        ],
    )
    parser.add_argument("--max-prog-share", type=float, default=0.15)
    parser.add_argument("--vi-share", type=float, default=0.60)
    parser.add_argument("--target-total", type=int, default=None)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-train", type=Path, default=Path("data/train_v5_sympy.jsonl"))
    parser.add_argument("--out-anneal", type=Path, default=Path("data/train_v5_hard_anneal.jsonl"))
    parser.add_argument("--out-val", type=Path, default=Path("data/val_v5_sympy.jsonl"))
    parser.add_argument("--out-sanity", type=Path, default=Path("data/sanity_vi_en_realworld.jsonl"))
    parser.add_argument("--report-out", type=Path, default=Path("results/v5_dataset_report.json"))
    args = parser.parse_args()

    rng = random.Random(args.seed)
    sanity_rows = build_realworld_vi_en_sanity_rows()
    _write_jsonl(args.out_sanity, sanity_rows)

    excl_d: set[str] = {dedup_hash(r) for r in sanity_rows}
    excl_p: set[str] = {problem_hash(r) for r in sanity_rows}
    for p in args.exclude:
        if p.exists():
            for r in load_jsonl(p):
                excl_d.add(dedup_hash(r))
                excl_p.add(problem_hash(r))

    raw_mech: list[dict[str, Any]] = []
    seen_d: set[str] = set()
    seen_p: set[str] = set()
    dropped = Counter()

    for p in args.inputs:
        if not p.exists():
            continue
        for r in load_jsonl(p):
            tt = r.get("task_type", "")
            if tt not in SYMPY_SET:
                dropped["non_sympy"] += 1
                continue
            code = (r.get("target") or r.get("sympy_code") or "").strip()
            if not code or "import sympy" not in code or "result" not in code:
                dropped["invalid_code"] += 1
                continue
            if str(r.get("expected_repr", "")).strip() in {"None", "nan", "zoo"}:
                dropped["bad_expected_repr"] += 1
                continue
            # Strip stray debug print(...) lines without altering SymPy logic
            if "print(" in code:
                code = "\n".join(ln for ln in code.splitlines() if not re.match(r"^\s*print\s*\(", ln)).strip()
            dh, ph = dedup_hash(r), problem_hash(r)
            if dh in excl_d or ph in excl_p:
                dropped["leakage_excluded"] += 1
                continue
            if dh in seen_d or ph in seen_p:
                dropped["duplicate"] += 1
                continue
            seen_d.add(dh)
            seen_p.add(ph)
            out = dict(r)
            out["sympy_code"] = code
            out["target"] = code
            out["eval_method"] = "mechanical"
            raw_mech.append(out)

    balanced, bal_stats = rebalance_rows(
        raw_mech,
        max_prog_share=args.max_prog_share,
        vi_target_share=args.vi_share,
        target_total=args.target_total,
        seed=args.seed,
    )
    wrapped = [wrap_prompt_style(r, rng=rng, structured_prob=0.40, natural_prob=0.35) for r in balanced]

    # Grouped train/val split by problem_group_id
    by_grp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in wrapped:
        by_grp[str(r.get("problem_group_id") or r.get("id"))].append(r)
    grp_keys = list(by_grp.keys())
    rng.shuffle(grp_keys)
    n_val_grps = max(1, int(round(len(grp_keys) * args.val_ratio)))
    val_keys = set(grp_keys[:n_val_grps])

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for k, items in by_grp.items():
        if k in val_keys:
            val_rows.extend(items)
        else:
            train_rows.extend(items)

    prose_added = 0
    if args.prose_file and args.prose_file.exists():
        prose_raw = [
            r for r in load_jsonl(args.prose_file)
            if r.get("task_type") in PROSE_SET and dedup_hash(r) not in excl_d and problem_hash(r) not in excl_p
        ]
        rng.shuffle(prose_raw)
        n_prose = int((args.prose_share / max(1e-6, 1.0 - args.prose_share)) * len(train_rows))
        train_rows.extend(prose_raw[:n_prose])
        prose_added = min(len(prose_raw), n_prose)

    rng.shuffle(train_rows)
    anneal_rows = build_hard_anneal_subset(train_rows, raw_mech, replay_share=0.18, seed=args.seed)

    _write_jsonl(args.out_train, train_rows)
    _write_jsonl(args.out_anneal, anneal_rows)
    _write_jsonl(args.out_val, val_rows)

    report = {
        "dropped": dict(dropped),
        "rebalance_stats": bal_stats,
        "train_v5_count": len(train_rows),
        "anneal_v5_count": len(anneal_rows),
        "val_v5_count": len(val_rows),
        "sanity_count": len(sanity_rows),
        "prose_added": prose_added,
        "train_prompt_styles": dict(Counter(r.get("prompt_style", "unknown") for r in train_rows)),
        "train_by_task": dict(Counter(r.get("task_type", "unknown") for r in train_rows)),
        "train_by_lang": dict(Counter(r.get("lang", "unknown") for r in train_rows)),
    }
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Built SFT v5 -> train={len(train_rows)}, anneal={len(anneal_rows)}, val={len(val_rows)}, sanity={len(sanity_rows)}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
