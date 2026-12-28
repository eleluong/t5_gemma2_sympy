#!/usr/bin/env python3
"""Harvest real model failures from a trained checkpoint to build traceback-conditioned `sympy_fix` data.

Why:
- Synthetic 1-token programmatic bugs (`wrong_deriv_order`, `sign_flip`) do not match real
  270M model crashes (`NameError`, `SyntaxError`, `TypeError`, undefined variables, self-referencing
  equations).
- Running the current checkpoint over training tasks and pairing every genuinely broken prediction
  `(problem, model_broken_code, actual_sympy_error)` with the verified gold `sympy_code` produces
  high-value, in-distribution self-repair training pairs.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_deepseek_data import build_prompt  # noqa: E402
from sympy_verifier import load_jsonl, strip_markdown_fences, verify_sympy_code  # noqa: E402


def select_device(pref: str) -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--input", type=Path, required=True, help="Verified training JSONL (e.g. data/train_v3_base.jsonl)")
    parser.add_argument("--out", type=Path, required=True, help="Output JSONL of harvested sympy_fix pairs")
    parser.add_argument("--limit", type=int, default=1500, help="Max source rows to probe")
    parser.add_argument("--max-input-len", type=int, default=768)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=3.0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", type=str, default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    device = select_device(args.device)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]

    src_rows = [
        r for r in load_jsonl(args.input)
        if r.get("eval_method", "mechanical") == "mechanical"
        and r.get("task_type") in {"sympy_solve", "sympy_word_problem", "sympy_latex_to_sympy", "sympy_translate"}
        and r.get("problem")
        and r.get("sympy_code")
    ]
    rng.shuffle(src_rows)
    src_rows = src_rows[: args.limit]

    print(f"Loading {args.model} on {device} ({dtype}) | probing {len(src_rows)} rows for self-failures...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, dtype=dtype).to(device)
    for _n, _m in model.named_modules():
        if _n.split(".")[-1] in ("vision_tower", "multi_modal_projector", "vision_model"):
            _m.to("cpu")
    model.eval()

    harvested: list[dict[str, Any]] = []
    err_buckets: Counter[str] = Counter()
    t0 = time.time()

    for idx, row in enumerate(src_rows, start=1):
        inputs = tokenizer(
            row["prompt"],
            return_tensors="pt",
            truncation=True,
            max_length=args.max_input_len,
        ).to(device)
        with torch.no_grad():
            out_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        pred = strip_markdown_fences(tokenizer.decode(out_ids[0], skip_special_tokens=True).strip())
        if not pred or pred.strip() == row["sympy_code"].strip():
            continue

        res = verify_sympy_code(
            pred,
            expected_repr=row.get("expected_repr"),
            eval_mode=row.get("eval_mode", "expr_eq"),
            timeout_s=args.timeout,
        )
        if res["syntax_ok"] and res["exec_ok"] and res["match"] and not res["caret_error"]:
            continue  # Model already succeeded — not a repair pair

        err_msg = str(res["error"] or "wrong_result")[:180]
        err_tag = err_msg.split(":", 1)[0].strip()
        err_buckets[err_tag] += 1

        lang = row.get("lang", "en")
        prob_text = row["problem"]
        # 70% traceback-conditioned (when runtime/syntax error), 30% clean blind fix
        if (not res["exec_ok"] or not res["syntax_ok"]) and rng.random() < 0.7:
            prob_with_err = (
                f"{prob_text}\n(Lỗi chạy thử: {err_msg})"
                if lang == "vi"
                else f"{prob_text}\n(Runtime error: {err_msg})"
            )
        else:
            prob_with_err = prob_text

        fix_prompt = build_prompt(
            "sympy_fix",
            lang,
            {"problem": prob_with_err, "buggy_code": pred},
            use_header=(rng.random() < 0.7),
        )
        harvested.append(
            {
                "id": f"harv_fix_{row['id']}",
                "lang": lang,
                "task_type": "sympy_fix",
                "category": row.get("category", "algebra_manipulation"),
                "difficulty": row.get("difficulty", "medium"),
                "level": row.get("level", "k12_high"),
                "topic": row.get("topic", row.get("category", "")),
                "subtopic": row.get("subtopic", ""),
                "skill": "debug_sympy_code",
                "complexity": row.get("complexity", "L2_multistep"),
                "notation_style": row.get("notation_style", "clean_latex"),
                "problem_group_id": row.get("problem_group_id", f"grp_harv_{row['id']}"),
                "prompt": fix_prompt,
                "problem": prob_with_err,
                "buggy_code": pred,
                "bug_type": f"harvested_{err_tag.lower()}",
                "runtime_error": err_msg,
                "text_solution": row.get("text_solution", ""),
                "sympy_code": row["sympy_code"],
                "target": row["sympy_code"],
                "expected_repr": row.get("expected_repr", ""),
                "eval_mode": row.get("eval_mode", "expr_eq"),
                "eval_method": "mechanical",
            }
        )

        if idx % 50 == 0 or idx == len(src_rows):
            print(f"  [{idx}/{len(src_rows)}] harvested={len(harvested)} | elapsed={time.time() - t0:.1f}s | top={err_buckets.most_common(5)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in harvested:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nSaved {len(harvested)} harvested self-repair pairs -> {args.out} in {time.time() - t0:.1f}s")
    print(f"Error buckets: {dict(err_buckets.most_common(12))}")


if __name__ == "__main__":
    main()
