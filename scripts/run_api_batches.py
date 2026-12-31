#!/usr/bin/env python3
"""Checkpointed, resumable batch runner for the 3 API-only SFT v5 / Phase-0 stages.

Stages:
1. `verify-seeds`:   Stage-1 Blind-Solver dual-verification on `data/phase0_unseen_seeds.jsonl`
                     -> `data/phase0_unseen_seeds_verified.jsonl` (+ rejected file)
2. `cot-upgrade`:    Add verified `# Step ...` CoT comments to verified unseen seeds
                     -> `data/v5_cot_upgraded.jsonl`
3. `grounded-prose`: Generate SymPy-grounded EN/VI prose (`sympy_explain`, `sympy_to_math_solution`)
                     -> `data/v5_grounded_prose.jsonl`

After EVERY batch (`--batch-size`, default 200):
- Checkpoints accepted & rejected rows + `state.json` to `data/api_batches/<stage>/`
  so re-running resumes cleanly from the next unfinished batch.
- Samples `2%` of the batch (at least 4 rows) and appends a human-readable quality review
  entry to `results/api_batch_review_2pct.md`, then continues automatically.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import AsyncOpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_sft_v5_data import (  # noqa: E402
    generate_grounded_prose_async,
    upgrade_cot_async,
)
from judge_dpo_candidates import verify_seeds_blind_async  # noqa: E402
from sympy_verifier import load_jsonl  # noqa: E402


def _append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _load_state(state_path: Path) -> dict[str, Any]:
    if state_path.exists():
        return json.loads(state_path.read_text(encoding="utf-8"))
    return {"completed_batches": 0, "total_processed": 0, "total_kept": 0, "total_rejected": 0}


def _save_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def _append_review_samples(
    review_md: Path,
    stage: str,
    batch_idx: int,
    total_batches: int,
    batch_in: int,
    kept: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
    elapsed_s: float,
    sample_frac: float = 0.02,
    seed: int = 42,
) -> None:
    review_md.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed + batch_idx * 101)
    k_sample = max(4, int(math.ceil(batch_in * sample_frac))) if kept else 0
    sampled = rng.sample(kept, min(k_sample, len(kept))) if kept else []
    rej_sample = rng.sample(rejected, min(2, len(rejected))) if rejected else []

    lines: list[str] = []
    if not review_md.exists():
        lines.append("# API Batch Runner — 2% Per-Batch Quality Review Log\n")

    keep_pct = 100.0 * len(kept) / max(1, batch_in)
    lines.append(
        f"\n## `{stage}` — Batch {batch_idx}/{total_batches} "
        f"(in={batch_in}, kept={len(kept)} [{keep_pct:.1f}%], rejected={len(rejected)}, {elapsed_s:.1f}s)\n"
    )
    lines.append(f"Sampled **{len(sampled)} kept** (~{100 * sample_frac:.0f}%) + **{len(rej_sample)} rejected** for audit:\n")

    for i, r in enumerate(sampled, 1):
        rid = r.get("id", f"row_{i}")
        tt = r.get("task_type", "?")
        lg = r.get("lang", "?")
        exp = str(r.get("expected_repr", ""))[:70]
        lines.append(f"### Kept {i}: `{rid}` · `{tt}` · `{lg}` · expected=`{exp}`\n")
        lines.append("**Prompt:**\n```text\n" + str(r.get("prompt", "")).strip()[:500] + "\n```\n")
        tgt = str(r.get("target") or r.get("sympy_code") or "").strip()
        lang_fence = "markdown" if stage == "grounded-prose" else "python"
        lines.append(f"**Output:**\n```{lang_fence}\n" + tgt[:700] + "\n```\n")

    for i, r in enumerate(rej_sample, 1):
        rid = r.get("id", f"rej_{i}")
        reason = r.get("stage1_dual_verify", {}).get("blind_reason") or r.get("stage1_dual_verify", {}).get("issues") or "rejected"
        lines.append(f"- **Rejected sample {i}:** `{rid}` (`{r.get('task_type')}`, `{r.get('lang')}`) — `{str(reason)[:120]}`")

    lines.append("\n---\n")
    with review_md.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


async def run_stage(
    stage: str,
    input_path: Path,
    out_path: Path,
    rejected_path: Path | None,
    ckpt_dir: Path,
    review_md: Path,
    *,
    batch_size: int = 200,
    concurrency: int = 12,
    sample_frac: float = 0.02,
    timeout_s: float = 4.0,
) -> dict[str, Any]:
    load_dotenv(Path(".env"))
    api_key = (os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
    base_url = (os.getenv("BASE_URL") or "").strip()
    model = (os.getenv("BASE_MODEL") or "qwen3.8-flash").strip()
    if not api_key:
        raise RuntimeError("API_KEY is missing in .env")

    rows = load_jsonl(input_path)
    total_batches = max(1, math.ceil(len(rows) / batch_size))

    stage_dir = ckpt_dir / stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    state_path = stage_dir / "state.json"
    ckpt_kept = stage_dir / "checkpoint_kept.jsonl"
    ckpt_rej = stage_dir / "checkpoint_rejected.jsonl"
    cache_path = stage_dir / "blind_cache.jsonl"

    state = _load_state(state_path)
    start_batch = int(state["completed_batches"])

    print(
        f"\n=== Stage `{stage}` | total={len(rows)} | batch_size={batch_size} | "
        f"batches={total_batches} | resuming_from={start_batch} | model={model} ===",
        flush=True,
    )

    client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=90.0) if base_url else AsyncOpenAI(api_key=api_key, timeout=90.0)

    for b_idx in range(start_batch, total_batches):
        t0 = time.time()
        chunk = rows[b_idx * batch_size : (b_idx + 1) * batch_size]
        kept: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []

        if stage == "verify-seeds":
            kept, rejected, _ = await verify_seeds_blind_async(
                chunk,
                model_override=model,
                api_key=api_key,
                base_url=base_url,
                concurrency=concurrency,
                timeout_s=timeout_s,
                cache_path=cache_path,
            )
        elif stage == "cot-upgrade":
            kept, stats = await upgrade_cot_async(
                chunk,
                client=client,
                model=model,
                concurrency=concurrency,
                timeout_s=timeout_s,
            )
            kept_ids = {r.get("id") for r in kept}
            rejected = [r for r in chunk if r.get("id") not in kept_ids]
        elif stage == "grounded-prose":
            kept, stats = await generate_grounded_prose_async(
                chunk,
                client=client,
                model=model,
                concurrency=concurrency,
                timeout_s=timeout_s,
            )
            kept_ids = {r.get("problem_group_id", "").replace("grp_prose_", "") for r in kept}
            rejected = [r for r in chunk if str(r.get("id")) not in kept_ids]
        else:
            raise ValueError(f"Unknown stage: {stage}")

        elapsed = time.time() - t0
        _append_jsonl(ckpt_kept, kept)
        if rejected:
            _append_jsonl(ckpt_rej, rejected)

        state["completed_batches"] = b_idx + 1
        state["total_processed"] = min(len(rows), (b_idx + 1) * batch_size)
        state["total_kept"] = int(state["total_kept"]) + len(kept)
        state["total_rejected"] = int(state["total_rejected"]) + len(rejected)
        _save_state(state_path, state)

        _append_review_samples(
            review_md,
            stage=stage,
            batch_idx=b_idx + 1,
            total_batches=total_batches,
            batch_in=len(chunk),
            kept=kept,
            rejected=rejected,
            elapsed_s=elapsed,
            sample_frac=sample_frac,
        )

        print(
            f"[{stage}] batch {b_idx + 1}/{total_batches} DONE in {elapsed:.1f}s | "
            f"kept={len(kept)}/{len(chunk)} ({100.0 * len(kept) / max(1, len(chunk)):.1f}%) | "
            f"cum_kept={state['total_kept']} | 2% review logged -> {review_md}",
            flush=True,
        )

    # Copy finalized checkpoint to target output paths
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if ckpt_kept.exists():
        out_path.write_text(ckpt_kept.read_text(encoding="utf-8"), encoding="utf-8")
    else:
        out_path.write_text("", encoding="utf-8")
    if rejected_path is not None and ckpt_rej.exists():
        rejected_path.parent.mkdir(parents=True, exist_ok=True)
        rejected_path.write_text(ckpt_rej.read_text(encoding="utf-8"), encoding="utf-8")

    print(f"=== Stage `{stage}` COMPLETE -> {out_path} (kept={state['total_kept']}, rejected={state['total_rejected']}) ===", flush=True)
    return state


async def main_async(args: argparse.Namespace) -> None:
    ckpt_dir = Path("data/api_batches")
    review_md = args.review_md
    summary: dict[str, Any] = {}

    if args.stage in ("verify-seeds", "all"):
        summary["verify-seeds"] = await run_stage(
            "verify-seeds",
            input_path=args.seeds_in,
            out_path=args.seeds_verified_out,
            rejected_path=args.seeds_rejected_out,
            ckpt_dir=ckpt_dir,
            review_md=review_md,
            batch_size=args.batch_size,
            concurrency=args.concurrency,
            sample_frac=args.sample_frac,
        )

    verified_src = args.seeds_verified_out if args.seeds_verified_out.exists() else args.seeds_in

    if args.stage in ("cot-upgrade", "all"):
        summary["cot-upgrade"] = await run_stage(
            "cot-upgrade",
            input_path=verified_src,
            out_path=args.cot_out,
            rejected_path=None,
            ckpt_dir=ckpt_dir,
            review_md=review_md,
            batch_size=args.batch_size,
            concurrency=args.concurrency,
            sample_frac=args.sample_frac,
        )

    if args.stage in ("grounded-prose", "all"):
        summary["grounded-prose"] = await run_stage(
            "grounded-prose",
            input_path=verified_src,
            out_path=args.prose_out,
            rejected_path=None,
            ckpt_dir=ckpt_dir,
            review_md=review_md,
            batch_size=args.batch_size,
            concurrency=args.concurrency,
            sample_frac=args.sample_frac,
        )

    Path("results/api_batches_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nALL REQUESTED STAGES FINISHED:", json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["verify-seeds", "cot-upgrade", "grounded-prose", "all"], default="all")
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--sample-frac", type=float, default=0.02)
    parser.add_argument("--seeds-in", type=Path, default=Path("data/phase0_unseen_seeds.jsonl"))
    parser.add_argument("--seeds-verified-out", type=Path, default=Path("data/phase0_unseen_seeds_verified.jsonl"))
    parser.add_argument("--seeds-rejected-out", type=Path, default=Path("data/phase0_unseen_seeds_rejected.jsonl"))
    parser.add_argument("--cot-out", type=Path, default=Path("data/v5_cot_upgraded.jsonl"))
    parser.add_argument("--prose-out", type=Path, default=Path("data/v5_grounded_prose.jsonl"))
    parser.add_argument("--review-md", type=Path, default=Path("results/api_batch_review_2pct.md"))
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
