#!/usr/bin/env python3
"""Run greedy/sampled HuggingFace inference for T5Gemma 2 on a JSONL task file.

Writes predictions JSONL compatible with `scripts/eval_multitask.py`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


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
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--out-preds", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-input-len", type=int, default=768)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", type=str, default="bf16")
    args = parser.parse_args()

    device = select_device(args.device)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]

    print(f"Loading {args.model} on {device} ({dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, dtype=dtype).to(device)
    for _n, _m in model.named_modules():
        if _n.split(".")[-1] in ("vision_tower", "multi_modal_projector", "vision_model"):
            _m.to("cpu")
    model.eval()

    rows = load_jsonl(args.tasks)
    if args.limit is not None:
        rows = rows[: args.limit]

    args.out_preds.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with args.out_preds.open("w", encoding="utf-8") as fh:
        for i, row in enumerate(rows, start=1):
            inputs = tokenizer(
                row["prompt"],
                return_tensors="pt",
                truncation=True,
                max_length=args.max_input_len,
            ).to(device)
            with torch.no_grad():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                )
            pred = tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()
            rec = {
                "id": row["id"],
                "lang": row.get("lang", "en"),
                "task_type": row.get("task_type", "sympy_translate"),
                "category": row.get("category", "unknown"),
                "difficulty": row.get("difficulty", "unknown"),
                "prediction": pred,
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if i % 10 == 0 or i == len(rows):
                print(f"  [{i}/{len(rows)}] elapsed={time.time() - t0:.1f}s")

    print(f"Wrote {len(rows)} predictions to {args.out_preds}")


if __name__ == "__main__":
    main()
