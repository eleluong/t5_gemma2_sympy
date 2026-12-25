#!/usr/bin/env python3
"""Zero-API-cost upgrader: converts v2 JSONL splits into tool-grounded v3 prompts.

For each row:
1. For `sympy_explain` and `sympy_to_math_solution`:
   - Executes `sympy_code` in the sandboxed verifier to get the exact `result_repr`.
   - Rebuilds `prompt` with `Computed result:` / `Kết quả tính được:` so the model
     verbalizes a verified answer instead of trying to compute algebra in its weights.
2. For `sympy_verify_step`:
   - Optionally filters out collapsed/hardcoded targets (`--drop-collapsed-verify-step`)
     that just do `if ok: result = 0 else: result = 1`.
3. Optionally enforces tokenizer length bounds (`--max-input-len 768`, `--max-target-len 512`).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import build_prompt  # noqa: E402
from sympy_verifier import load_jsonl, verify_sympy_code  # noqa: E402


def is_collapsed_verify_step(row: dict[str, Any]) -> bool:
    """Detect degenerate verify_step targets that only ever emit {0, 1}."""
    if row.get("task_type") != "sympy_verify_step":
        return False
    code = row.get("sympy_code", "")
    assigned_ints = set(re.findall(r"\bresult\s*=\s*(\d+)\b", code))
    # If expected step is 0 and code only ever branches to 0 or 1, it teaches binary collapse
    if str(row.get("expected_repr", "")) == "0" and assigned_ints.issubset({"0", "1"}):
        return True
    return False


def upgrade_file(
    inp: Path,
    out: Path,
    timeout_s: float,
    drop_collapsed: bool,
    reformat_all: bool,
    header_prob: float,
    paraphrase_prob: float,
    tokenizer: Any | None,
    max_input_len: int,
    max_target_len: int,
    seed: int,
) -> dict[str, int]:
    rng = random.Random(seed)
    rows = load_jsonl(inp)
    stats: Counter[str] = Counter()
    kept: list[dict[str, Any]] = []

    for row in rows:
        stats["read"] += 1
        tt = row.get("task_type", "")

        if drop_collapsed and is_collapsed_verify_step(row):
            stats["dropped_collapsed_verify_step"] += 1
            continue

        if tt in {"sympy_explain", "sympy_to_math_solution"}:
            code = row.get("sympy_code", "")
            comp_res = row.get("computed_result")
            if not comp_res:
                res = verify_sympy_code(code, expected_repr=None, eval_mode="exact", timeout_s=timeout_s)
                if not (res["syntax_ok"] and res["exec_ok"] and res["result_repr"] is not None):
                    stats["dropped_exec_fail"] += 1
                    continue
                comp_res = str(res["result_repr"])
                row["computed_result"] = comp_res
            stats["upgraded_tool_grounded"] += 1

        if reformat_all or tt in {"sympy_explain", "sympy_to_math_solution"}:
            use_header = rng.random() < header_prob
            use_para = rng.random() < paraphrase_prob
            row["prompt"] = build_prompt(
                tt,
                row.get("lang", "en"),
                row,
                rng=rng if use_para else None,
                use_header=use_header,
            )
            stats["reformatted"] += 1

        if tokenizer is not None:
            in_len = len(tokenizer(row["prompt"], add_special_tokens=True)["input_ids"])
            tgt = row.get("target") or row.get("sympy_code", "")
            tgt_len = len(tokenizer(tgt, add_special_tokens=False)["input_ids"]) + 1
            if in_len > max_input_len:
                stats["dropped_prompt_too_long"] += 1
                continue
            if tgt_len > max_target_len:
                stats["dropped_target_too_long"] += 1
                continue

        kept.append(row)
        stats["written"] += 1

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return dict(stats)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--outputs", type=Path, nargs="+", required=True)
    parser.add_argument("--timeout", type=float, default=3.0)
    parser.add_argument("--drop-collapsed-verify-step", action="store_true")
    parser.add_argument("--reformat-all", action="store_true", help="Re-render ALL tasks using unified clean scripts/prompts.py")
    parser.add_argument("--header-prob", type=float, default=0.6, help="Fraction of rows keeping `[task: ... | lang: ...]` header")
    parser.add_argument("--paraphrase-prob", type=float, default=0.6, help="Fraction of rows sampling natural prompt paraphrases")
    parser.add_argument("--check-token-len", action="store_true")
    parser.add_argument("--tokenizer-model", type=str, default="checkpoints/t5_gemma2_270m_270m_sympy")
    parser.add_argument("--max-input-len", type=int, default=768)
    parser.add_argument("--max-target-len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if len(args.inputs) != len(args.outputs):
        raise SystemExit("--inputs and --outputs must have the same number of paths")

    tokenizer = None
    if args.check_token_len:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_model)

    t0 = time.time()
    for inp, out in zip(args.inputs, args.outputs):
        st = upgrade_file(
            inp=inp,
            out=out,
            timeout_s=args.timeout,
            drop_collapsed=args.drop_collapsed_verify_step,
            reformat_all=args.reformat_all,
            header_prob=args.header_prob,
            paraphrase_prob=args.paraphrase_prob,
            tokenizer=tokenizer,
            max_input_len=args.max_input_len,
            max_target_len=args.max_target_len,
            seed=args.seed,
        )
        print(f"{inp} -> {out} | {st}")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
