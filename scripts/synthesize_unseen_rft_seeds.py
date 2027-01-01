#!/usr/bin/env python3
"""Checkpointed Dual-Verified All-8-Task Unseen RFT Seed Synthesizer.

Synthesizes diverse EN/VI (60% VI / 40% EN) unseen mechanical SymPy seeds across all
8 mechanical tasks (weighted toward `benchmark_v3` failure density), strictly gated by:
  1. Author LLM -> SymPy sandbox execution (`expected_repr_author`, anti-shortcut + counterfactual)
  2. Independent Blind Solver (sees ONLY prompt) -> SymPy execution (`expected_repr_blind`)
  3. Admission ONLY when `well_posed == True` AND `author == blind` symbolically
  4. Zero leakage vs `train_v4_sympy`, `val_v4_sympy`, `val_v5_sympy`, `benchmark_v3`,
     `benchmark_v4_hard_open`, `sanity_vi_en_realworld`, and `phase0_unseen_seeds_verified`.

Checkpoints every 200-attempt batch to `data/api_batches/rft-unseen-8task/` and logs
2% review samples to `results/api_batch_review_2pct.md`.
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
from judge_dpo_candidates import BLIND_SOLVER_SYSTEM, _extract_json  # noqa: E402
from sympy_verifier import (  # noqa: E402
    dedup_hash,
    load_jsonl,
    problem_hash,
    strip_markdown_fences,
    verify_sympy_code,
)

TASK_WEIGHTS = [
    ("sympy_word_problem", 0.22),
    ("sympy_verify_step", 0.16),
    ("sympy_latex_to_sympy", 0.14),
    ("sympy_verify_solution", 0.14),
    ("sympy_prove_identity", 0.12),
    ("sympy_translate", 0.12),
    ("sympy_solve", 0.10),
]

TOPICS = [
    "algebra_polynomials_vieta",
    "equations_inequalities_domain",
    "calculus_derivatives_extrema",
    "integrals_area_volume",
    "ordinary_differential_equations",
    "linear_algebra_matrices_eigen",
    "number_theory_primes_modular",
    "combinatorics_probability",
    "sequences_series_limits",
    "trigonometry_identities",
    "analytic_geometry_2d_3d",
    "exponential_logarithm",
]

AUTHOR_8TASK_SYSTEM = (
    "You are an expert bilingual (EN/VI) math problem author and SymPy programmer. "
    "Create ONE original, well-posed, non-trivial math problem for the requested `task_type` and its "
    "self-contained SymPy solution with 2-3 concise `# Step ...` comments.\n"
    "Task rules:\n"
    "- `sympy_word_problem`: realistic multi-step word problem -> exact `result` (`expr_eq`/`set_eq`).\n"
    "- `sympy_verify_step`: 3-or-4-step student solution; return 1-based index of FIRST wrong step, or `0` if all valid (`exact`, MUST use a 1-based SymPy loop, NEVER hardcode).\n"
    "- `sympy_latex_to_sympy`: LaTeX/Unicode expression/equation to compute symbolically (`expr_eq`/`set_eq`).\n"
    "- `sympy_verify_solution`: problem + claimed student solution; return `True` if valid else `False` (`bool_eq`, MUST verify symbolically via SymPy, NEVER tautology/hardcode).\n"
    "- `sympy_prove_identity`: algebraic/trig/calculus identity claim; return `True` or `False` (`bool_eq`, verify symbolically).\n"
    "- `sympy_translate` / `sympy_solve`: natural-language math question -> symbolic SymPy computation (`expr_eq`/`set_eq`/`dict_eq`).\n"
    "Return ONLY valid JSON: {\"prompt\": str, \"sympy_code\": str, \"eval_mode\": \"expr_eq\"|\"set_eq\"|\"dict_eq\"|\"bool_eq\"|\"exact\"}."
)


def _append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _load_exclusions(paths: list[Path]) -> tuple[set[str], set[str]]:
    ds, ps = set(), set()
    for p in paths:
        if not p.exists():
            continue
        for r in load_jsonl(p):
            n = r if r.get("sympy_code") else {**r, "sympy_code": r.get("target", "")}
            ds.add(dedup_hash(n))
            ps.add(problem_hash(n))
    return ds, ps


async def _call_json(
    client: AsyncOpenAI,
    model: str,
    sys_msg: str,
    user_msg: str,
    sem: asyncio.Semaphore,
    temperature: float,
) -> dict[str, Any]:
    for attempt in range(3):
        try:
            async with sem:
                resp = await client.chat.completions.create(
                    model=model,
                    temperature=temperature,
                    max_tokens=700,
                    messages=[
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": user_msg},
                    ],
                    extra_body={"enable_thinking": False},
                )
            return _extract_json(resp.choices[0].message.content or "")
        except Exception:  # noqa: BLE001
            if attempt < 2:
                await asyncio.sleep(1.0 * (attempt + 1))
    return {}


async def _synth_one(
    idx: int,
    task_type: str,
    lang: str,
    topic: str,
    client: AsyncOpenAI,
    model: str,
    sem: asyncio.Semaphore,
    timeout_s: float = 4.0,
) -> dict[str, Any] | None:
    lang_name = "Vietnamese (vi)" if lang == "vi" else "English (en)"
    user_msg = (
        f"Task type: {task_type}\nLanguage: {lang_name}\nTopic: {topic}\n"
        f"Variation #{idx}: Create a fresh L2/L3/L4 problem (natural textbook/exam phrasing; avoid trivial templates)."
    )
    authored = await _call_json(client, model, AUTHOR_8TASK_SYSTEM, user_msg, sem, temperature=0.85)
    prompt = str(authored.get("prompt") or "").strip()
    code = strip_markdown_fences(str(authored.get("sympy_code") or "")).strip()
    if len(prompt) < 25 or "import sympy" not in code or "result" not in code:
        return None

    eval_mode = str(authored.get("eval_mode") or "expr_eq")
    if task_type in {"sympy_verify_solution", "sympy_prove_identity"}:
        eval_mode = "bool_eq"
    elif task_type == "sympy_verify_step":
        eval_mode = "exact"
    elif eval_mode not in {"expr_eq", "set_eq", "dict_eq", "exact"}:
        eval_mode = "expr_eq"

    req_sp = task_type in {"sympy_verify_solution", "sympy_prove_identity", "sympy_verify_step", "sympy_word_problem"}

    ares = verify_sympy_code(
        code,
        expected_repr=None,
        eval_mode=eval_mode,
        timeout_s=timeout_s,
        require_sympy_verify=req_sp,
        check_counterfactual=(eval_mode == "bool_eq"),
        forbid_caret=True,
    )
    if not ares["exec_ok"] or not ares.get("verify_anti_shortcut_ok", True):
        return None
    exp_repr = ares.get("result_repr")
    if exp_repr in {None, "None", "nan", "zoo", ""}:
        return None

    blind = await _call_json(
        client,
        model,
        BLIND_SOLVER_SYSTEM,
        f"Task type: {task_type}\n\nPrompt:\n{prompt}",
        sem,
        temperature=0.0,
    )
    if not bool(blind.get("well_posed", False)):
        return None
    blind_code = strip_markdown_fences(str(blind.get("sympy_code") or "")).strip()
    if not blind_code:
        return None

    bres = verify_sympy_code(
        blind_code,
        expected_repr=exp_repr,
        eval_mode=eval_mode,
        timeout_s=timeout_s,
        require_sympy_verify=req_sp,
        check_counterfactual=(eval_mode == "bool_eq"),
        forbid_caret=True,
    )
    if bres.get("verdict") != "PASS":
        return None

    return {
        "id": f"rft_v6_synth_{idx:05d}",
        "lang": lang,
        "task_type": task_type,
        "category": topic,
        "difficulty": "hard",
        "level": "k12_high",
        "topic": topic,
        "complexity": "L3_constrained",
        "problem_group_id": f"grp_rft_v6_synth_{idx:05d}",
        "problem": prompt,
        "prompt": prompt,
        "sympy_code": code,
        "target": code,
        "expected_repr": exp_repr,
        "eval_mode": eval_mode,
        "eval_method": "mechanical",
        "seed_source": "rft_v6_synth_dual_verified",
        "seed_tier": "llm_dual_verified",
    }


async def run_async(args: argparse.Namespace) -> None:
    load_dotenv(Path(".env"))
    api_key = (os.getenv("API_KEY") or "").strip()
    base_url = (os.getenv("BASE_URL") or "").strip()
    model = (os.getenv("BASE_MODEL") or "qwen3.8-flash").strip()
    client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=90.0) if base_url else AsyncOpenAI(api_key=api_key, timeout=90.0)
    sem = asyncio.Semaphore(args.concurrency)

    excl_d, excl_p = _load_exclusions([
        Path("data/train_v4_sympy.jsonl"),
        Path("data/val_v4_sympy.jsonl"),
        Path("data/val_v5_sympy.jsonl"),
        Path("data/benchmark_v3.jsonl"),
        Path("data/benchmark_v4_hard_open.jsonl"),
        Path("data/sanity_vi_en_realworld.jsonl"),
        Path("data/phase0_unseen_seeds_verified.jsonl"),
    ])

    stage_dir = Path("data/api_batches/rft-unseen-8task")
    stage_dir.mkdir(parents=True, exist_ok=True)
    state_p = stage_dir / "state.json"
    ckpt_kept = stage_dir / "checkpoint_kept.jsonl"
    state = json.loads(state_p.read_text()) if state_p.exists() else {"completed_batches": 0, "total_kept": 0}

    seen_d, seen_p = set(excl_d), set(excl_p)
    if ckpt_kept.exists():
        for r in load_jsonl(ckpt_kept):
            seen_d.add(dedup_hash(r))
            seen_p.add(problem_hash(r))

    rng = random.Random(args.seed)
    tasks_list = [t for t, _ in TASK_WEIGHTS]
    weights_list = [w for _, w in TASK_WEIGHTS]
    specs = [
        (i, rng.choices(tasks_list, weights=weights_list, k=1)[0], "vi" if rng.random() < 0.60 else "en", rng.choice(TOPICS))
        for i in range(1, args.attempts + 1)
    ]
    total_batches = max(1, math.ceil(len(specs) / args.batch_size))
    print(f"=== `rft-unseen-8task` | attempts={len(specs)} | batches={total_batches} | resuming={state['completed_batches']} ===", flush=True)

    for b in range(int(state["completed_batches"]), total_batches):
        t0 = time.time()
        chunk = specs[b * args.batch_size : (b + 1) * args.batch_size]
        raw = await asyncio.gather(*[_synth_one(i, tt, lg, tp, client, model, sem) for (i, tt, lg, tp) in chunk])
        kept = []
        for r in raw:
            if r is None:
                continue
            dh, ph = dedup_hash(r), problem_hash(r)
            if dh in seen_d or ph in seen_p:
                continue
            seen_d.add(dh)
            seen_p.add(ph)
            kept.append(r)

        elapsed = time.time() - t0
        _append_jsonl(ckpt_kept, kept)
        state["completed_batches"] = b + 1
        state["total_kept"] = int(state["total_kept"]) + len(kept)
        state_p.write_text(json.dumps(state, indent=2), encoding="utf-8")

        # 2% review log
        rrng = random.Random(args.seed + b * 17)
        ks = max(4, int(math.ceil(len(chunk) * args.sample_frac))) if kept else 0
        sampled = rrng.sample(kept, min(ks, len(kept))) if kept else []
        lines = [f"\n## `rft-unseen-8task` — Batch {b + 1}/{total_batches} (dual_verified={len(kept)}/{len(chunk)} [{100*len(kept)/max(1,len(chunk)):.1f}%], {elapsed:.1f}s)\n"]
        for k_i, r in enumerate(sampled, 1):
            lines.append(f"### Kept {k_i}: `{r['id']}` · `{r['task_type']}` · `{r['lang']}` · expected=`{str(r['expected_repr'])[:60]}`\n```text\n{r['prompt'][:400]}\n```\n```python\n{r['target'][:500]}\n```\n")
        lines.append("\n---\n")
        with args.review_md.open("a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")

        print(f"[rft-unseen-8task] batch {b + 1}/{total_batches} DONE in {elapsed:.1f}s | dual_verified={len(kept)}/{len(chunk)} | cum={state['total_kept']}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(ckpt_kept.read_text(encoding="utf-8") if ckpt_kept.exists() else "", encoding="utf-8")
    print(f"=== COMPLETE -> {args.out} ({state['total_kept']} dual-verified unseen seeds) ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempts", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--sample-frac", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=7777)
    parser.add_argument("--out", type=Path, default=Path("data/rft_v6_synth_8task_verified.jsonl"))
    parser.add_argument("--review-md", type=Path, default=Path("results/api_batch_review_2pct.md"))
    args = parser.parse_args()
    asyncio.run(run_async(args))


if __name__ == "__main__":
    main()
