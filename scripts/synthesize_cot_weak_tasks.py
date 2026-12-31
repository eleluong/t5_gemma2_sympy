#!/usr/bin/env python3
"""Dual-Verified CoT Synthesis & Upgrade for Weak Tasks (`word_problem`, `verify_step`, etc.).

Two checkpointed, resumable modes (200-row batches + 2% review logging to
`results/api_batch_review_2pct.md`, `enable_thinking: False`):

1. `upgrade-v4-weak`:
   Extracts all `sympy_word_problem`, `sympy_verify_step`, `sympy_latex_to_sympy`,
   and `sympy_prove_identity` rows from `data/train_v4_sympy.jsonl` that lack `#`
   CoT comments, upgrades them with concise 2-4 line `# Step ...` planning comments,
   and re-verifies every row through `sympy_verifier.py` (anti-shortcut + counterfactual).

2. `synth-weak-cot`:
   Synthesizes brand-new, diverse, real-world EN/VI (60% VI / 40% EN)
   `sympy_word_problem` (60%) and `sympy_verify_step` (40%) rows with `# Step ...`
   CoT comments, gated by:
     - Author generation -> SymPy sandbox execution (`expected_repr_author`)
     - Independent Blind Solver (sees ONLY prompt) -> SymPy execution (`expected_repr_blind`)
     - Admission ONLY when `well_posed == True` AND `author ≡ blind` symbolically
     - Zero leakage vs `benchmark_v3`, `benchmark_v4_hard_open`, `val_v4`, `val_v5`, `sanity`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import AsyncOpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_sft_v5_data import upgrade_cot_async  # noqa: E402
from judge_dpo_candidates import BLIND_SOLVER_SYSTEM, _extract_json  # noqa: E402
from sympy_verifier import (  # noqa: E402
    dedup_hash,
    load_jsonl,
    problem_hash,
    strip_markdown_fences,
    verify_sympy_code,
)

WORD_PROBLEM_TOPICS = [
    "motion_distance_rate_time",
    "work_pipes_combined_rates",
    "mixture_concentration_percent",
    "finance_compound_interest_profit",
    "geometry_area_perimeter_volume",
    "age_and_ratio_systems",
    "number_theory_digits_modular",
    "combinatorics_probability_counting",
    "optimization_calculus_max_min",
    "sequences_arithmetic_geometric",
    "physics_kinematics_projectile",
    "inequality_domain_constraints",
]

VERIFY_STEP_TOPICS = [
    "linear_and_rational_equations",
    "quadratic_and_radical_equations",
    "inequalities_and_sign_flips",
    "logarithm_and_exponential_steps",
    "derivative_chain_product_rule",
    "definite_integral_and_antiderivative",
    "trigonometric_simplification",
    "system_of_equations_elimination",
    "polynomial_factoring_expansion",
    "matrix_determinant_and_inverse",
]

PROMPT_STYLES = ["natural_vi_thcs", "natural_vi_thpt", "casual_chat", "clean_textbook"]

AUTHOR_WORD_SYSTEM = (
    "You are an expert bilingual (EN/VI) math problem author and SymPy programmer. "
    "Create ONE original, well-posed, multi-step math word problem (not a trivial 1-step arithmetic question) "
    "and its self-contained SymPy solution with 2 to 4 concise `# Step ...` planning comments.\n"
    "Rules:\n"
    "1. Return ONLY a valid JSON object: {\"prompt\": str, \"sympy_code\": str, \"eval_mode\": \"expr_eq\"|\"set_eq\"|\"dict_eq\"|\"exact\"}.\n"
    "2. `sympy_code` MUST start with `import sympy as sp`, include 2-4 concise English `# Step ...` comments, "
    "use exact `sp.Rational`/`sp.Integer` (no `^`, no print()), filter domain constraints safely (no unsafe `sols[0]` without checking), "
    "and assign the final answer to `result`.\n"
    "3. The problem must have a unique, unambiguous exact answer."
)

AUTHOR_VERIFY_STEP_SYSTEM = (
    "You are an expert bilingual (EN/VI) math educator and SymPy programmer. "
    "Create ONE original step-by-step student solution verification problem (`sympy_verify_step`) with 3 or 4 numbered steps.\n"
    "Rules:\n"
    "1. Either ALL steps are valid (answer = `0`), OR step `k` (1 <= k <= num_steps) has a clear mathematical error (answer = `k`).\n"
    "2. The prompt must ask to return the 1-based index of the FIRST wrong step, or `0` if all steps are valid.\n"
    "3. `sympy_code` MUST start with `import sympy as sp`, include 2-4 concise `# Step ...` comments, "
    "actually verify each step symbolically using SymPy in a 1-based loop (`for idx, ... in enumerate(..., start=1)`), "
    "and assign the integer `0` or `k` to `result` (NEVER hardcode `result = k` or `step1_ok = True`).\n"
    "4. Return ONLY a valid JSON object: {\"prompt\": str, \"sympy_code\": str, \"expected_step_index\": int}."
)


def _append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _append_review(
    review_md: Path,
    stage: str,
    batch_idx: int,
    total_batches: int,
    batch_in: int,
    kept: list[dict[str, Any]],
    elapsed_s: float,
    sample_frac: float = 0.02,
    seed: int = 42,
) -> None:
    review_md.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed + batch_idx * 131)
    k = max(4, int(math.ceil(batch_in * sample_frac))) if kept else 0
    sampled = rng.sample(kept, min(k, len(kept))) if kept else []
    keep_pct = 100.0 * len(kept) / max(1, batch_in)
    lines = [
        f"\n## `{stage}` — Batch {batch_idx}/{total_batches} "
        f"(in={batch_in}, kept={len(kept)} [{keep_pct:.1f}%], {elapsed_s:.1f}s)\n",
        f"Sampled **{len(sampled)} kept** (~{100 * sample_frac:.0f}%) for audit:\n",
    ]
    for i, r in enumerate(sampled, 1):
        lines.append(
            f"### Kept {i}: `{r.get('id')}` · `{r.get('task_type')}` · `{r.get('lang')}` · expected=`{str(r.get('expected_repr', ''))[:60]}`\n"
        )
        lines.append("**Prompt:**\n```text\n" + str(r.get("prompt", "")).strip()[:450] + "\n```\n")
        lines.append("**Output:**\n```python\n" + str(r.get("target") or r.get("sympy_code") or "").strip()[:650] + "\n```\n")
    lines.append("\n---\n")
    with review_md.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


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
    temperature: float = 0.7,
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


async def _synth_one_dual_verified(
    idx: int,
    task_type: str,
    lang: str,
    topic: str,
    style: str,
    target_err_step: int,
    client: AsyncOpenAI,
    model: str,
    sem: asyncio.Semaphore,
    timeout_s: float = 4.0,
) -> dict[str, Any] | None:
    lang_name = "Vietnamese (vi)" if lang == "vi" else "English (en)"
    if task_type == "sympy_word_problem":
        user_msg = (
            f"Language: {lang_name}\nTopic: {topic}\nStyle: {style}\n"
            f"Seed variation #{idx}: Write an original multi-step word problem (L2/L3/L4 difficulty) "
            f"and its `# Step ...` commented SymPy solution. Avoid repetitive modulo-100 templates."
        )
        authored = await _call_json(client, model, AUTHOR_WORD_SYSTEM, user_msg, sem, temperature=0.85)
        eval_mode = str(authored.get("eval_mode") or "expr_eq")
        if eval_mode not in {"expr_eq", "set_eq", "dict_eq", "exact"}:
            eval_mode = "expr_eq"
    else:
        err_desc = "ALL steps valid (answer = 0)" if target_err_step == 0 else f"Step {target_err_step} has the FIRST mathematical error (answer = {target_err_step})"
        user_msg = (
            f"Language: {lang_name}\nTopic: {topic}\nStyle: {style}\n"
            f"Target outcome: {err_desc}\n"
            f"Seed variation #{idx}: Write an original 3-or-4-step student solution verification problem "
            f"and its `# Step ...` commented SymPy verifier."
        )
        authored = await _call_json(client, model, AUTHOR_VERIFY_STEP_SYSTEM, user_msg, sem, temperature=0.85)
        eval_mode = "exact"

    prompt = str(authored.get("prompt") or "").strip()
    code = strip_markdown_fences(str(authored.get("sympy_code") or "")).strip()
    if len(prompt) < 25 or "import sympy" not in code or "result" not in code or "#" not in code:
        return None

    # Gate 1: Execute author code in sandbox
    ares = verify_sympy_code(
        code,
        expected_repr=None,
        eval_mode=eval_mode,
        timeout_s=timeout_s,
        require_sympy_verify=True,
        forbid_caret=True,
    )
    if not ares["exec_ok"] or not ares.get("verify_anti_shortcut_ok", True):
        return None
    exp_repr = ares.get("result_repr")
    if exp_repr in {None, "None", "nan", "zoo", ""}:
        return None
    if task_type == "sympy_verify_step" and str(exp_repr).strip() not in {"0", "1", "2", "3", "4"}:
        return None

    # Gate 2: Independent Blind Solver (sees ONLY prompt)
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
        require_sympy_verify=True,
        forbid_caret=True,
    )
    if bres.get("verdict") != "PASS":
        return None

    return {
        "id": f"v5_synth_{task_type.replace('sympy_', '')}_{idx:05d}",
        "lang": lang,
        "task_type": task_type,
        "category": topic,
        "difficulty": "hard" if task_type == "sympy_word_problem" else "medium",
        "level": "k12_high",
        "topic": topic,
        "complexity": "L3_constrained" if task_type == "sympy_verify_step" else "L4_synthesis",
        "notation_style": style,
        "prompt_style": "open_ended",
        "problem_group_id": f"grp_v5_synth_{idx:05d}",
        "problem": prompt,
        "prompt": prompt,
        "sympy_code": code,
        "target": code,
        "expected_repr": exp_repr,
        "eval_mode": eval_mode,
        "eval_method": "mechanical",
        "seed_source": "v5_synth_dual_verified_cot",
        "seed_tier": "llm_dual_verified",
        "has_cot_comments": True,
    }


async def run_upgrade_v4_weak(args: argparse.Namespace) -> dict[str, Any]:
    load_dotenv(Path(".env"))
    api_key = (os.getenv("API_KEY") or "").strip()
    base_url = (os.getenv("BASE_URL") or "").strip()
    model = (os.getenv("BASE_MODEL") or "qwen3.8-flash").strip()
    client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=90.0) if base_url else AsyncOpenAI(api_key=api_key, timeout=90.0)

    weak_tasks = {"sympy_word_problem", "sympy_verify_step", "sympy_latex_to_sympy", "sympy_prove_identity"}
    src_rows = [
        r for r in load_jsonl(args.v4_in)
        if r.get("task_type") in weak_tasks and "#" not in (r.get("target") or r.get("sympy_code") or "")
    ]
    total_batches = max(1, math.ceil(len(src_rows) / args.batch_size))
    stage_dir = Path("data/api_batches/upgrade-v4-weak")
    stage_dir.mkdir(parents=True, exist_ok=True)
    state_p = stage_dir / "state.json"
    ckpt_kept = stage_dir / "checkpoint_kept.jsonl"
    state = json.loads(state_p.read_text()) if state_p.exists() else {"completed_batches": 0, "total_kept": 0}

    print(f"\n=== Stage `upgrade-v4-weak` | total={len(src_rows)} | batches={total_batches} | resuming={state['completed_batches']} ===", flush=True)
    for b in range(int(state["completed_batches"]), total_batches):
        t0 = time.time()
        chunk = src_rows[b * args.batch_size : (b + 1) * args.batch_size]
        kept, _ = await upgrade_cot_async(chunk, client=client, model=model, concurrency=args.concurrency)
        elapsed = time.time() - t0
        _append_jsonl(ckpt_kept, kept)
        state["completed_batches"] = b + 1
        state["total_kept"] = int(state["total_kept"]) + len(kept)
        state_p.write_text(json.dumps(state, indent=2), encoding="utf-8")
        _append_review(args.review_md, "upgrade-v4-weak", b + 1, total_batches, len(chunk), kept, elapsed, sample_frac=args.sample_frac)
        print(f"[upgrade-v4-weak] batch {b + 1}/{total_batches} DONE in {elapsed:.1f}s | kept={len(kept)}/{len(chunk)} | cum={state['total_kept']}", flush=True)

    args.v4_cot_out.parent.mkdir(parents=True, exist_ok=True)
    args.v4_cot_out.write_text(ckpt_kept.read_text(encoding="utf-8") if ckpt_kept.exists() else "", encoding="utf-8")
    return state


async def run_synth_weak_cot(args: argparse.Namespace) -> dict[str, Any]:
    load_dotenv(Path(".env"))
    api_key = (os.getenv("API_KEY") or "").strip()
    base_url = (os.getenv("BASE_URL") or "").strip()
    model = (os.getenv("BASE_MODEL") or "qwen3.8-flash").strip()
    client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=90.0) if base_url else AsyncOpenAI(api_key=api_key, timeout=90.0)
    sem = asyncio.Semaphore(args.concurrency)

    excl_d, excl_p = _load_exclusions([
        Path("data/benchmark_v3.jsonl"),
        Path("data/benchmark_v4_hard_open.jsonl"),
        Path("data/val_v4_sympy.jsonl"),
        Path("data/val_v5_sympy.jsonl"),
        Path("data/sanity_vi_en_realworld.jsonl"),
    ])

    stage_dir = Path("data/api_batches/synth-weak-cot")
    stage_dir.mkdir(parents=True, exist_ok=True)
    state_p = stage_dir / "state.json"
    ckpt_kept = stage_dir / "checkpoint_kept.jsonl"
    state = json.loads(state_p.read_text()) if state_p.exists() else {"completed_batches": 0, "total_kept": 0}

    seen_d = set(excl_d)
    seen_p = set(excl_p)
    if ckpt_kept.exists():
        for r in load_jsonl(ckpt_kept):
            seen_d.add(dedup_hash(r))
            seen_p.add(problem_hash(r))

    total_attempts = args.synth_attempts
    total_batches = max(1, math.ceil(total_attempts / args.batch_size))
    rng = random.Random(args.seed)
    # Pre-plan deterministic specs for all attempts so resuming is exact
    specs: list[tuple[int, str, str, str, str, int]] = []
    for i in range(1, total_attempts + 1):
        tt = "sympy_word_problem" if rng.random() < 0.60 else "sympy_verify_step"
        lang = "vi" if rng.random() < 0.60 else "en"
        topic = rng.choice(WORD_PROBLEM_TOPICS if tt == "sympy_word_problem" else VERIFY_STEP_TOPICS)
        style = rng.choice(PROMPT_STYLES)
        err_step = rng.choice([0, 1, 2, 3])
        specs.append((i, tt, lang, topic, style, err_step))

    print(f"\n=== Stage `synth-weak-cot` | attempts={total_attempts} | batches={total_batches} | resuming={state['completed_batches']} ===", flush=True)
    for b in range(int(state["completed_batches"]), total_batches):
        t0 = time.time()
        chunk_specs = specs[b * args.batch_size : (b + 1) * args.batch_size]
        raw_out = await asyncio.gather(*[
            _synth_one_dual_verified(i, tt, lang, topic, style, es, client, model, sem)
            for (i, tt, lang, topic, style, es) in chunk_specs
        ])
        kept: list[dict[str, Any]] = []
        for r in raw_out:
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
        _append_review(args.review_md, "synth-weak-cot", b + 1, total_batches, len(chunk_specs), kept, elapsed, sample_frac=args.sample_frac)
        print(
            f"[synth-weak-cot] batch {b + 1}/{total_batches} DONE in {elapsed:.1f}s | "
            f"dual_verified={len(kept)}/{len(chunk_specs)} ({100.0 * len(kept) / max(1, len(chunk_specs)):.1f}%) | "
            f"cum={state['total_kept']}",
            flush=True,
        )

    args.synth_out.parent.mkdir(parents=True, exist_ok=True)
    args.synth_out.write_text(ckpt_kept.read_text(encoding="utf-8") if ckpt_kept.exists() else "", encoding="utf-8")
    return state


async def main_async(args: argparse.Namespace) -> None:
    summary: dict[str, Any] = {}
    if args.mode in ("upgrade-v4-weak", "all"):
        summary["upgrade-v4-weak"] = await run_upgrade_v4_weak(args)
    if args.mode in ("synth-weak-cot", "all"):
        summary["synth-weak-cot"] = await run_synth_weak_cot(args)
    Path("results/cot_synth_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nALL COT SYNTHESIS STAGES DONE:", json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["upgrade-v4-weak", "synth-weak-cot", "all"], default="all")
    parser.add_argument("--v4-in", type=Path, default=Path("data/train_v4_sympy.jsonl"))
    parser.add_argument("--v4-cot-out", type=Path, default=Path("data/v5_v4weak_cot_upgraded.jsonl"))
    parser.add_argument("--synth-out", type=Path, default=Path("data/v5_synth_weak_cot.jsonl"))
    parser.add_argument("--synth-attempts", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--sample-frac", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--review-md", type=Path, default=Path("results/api_batch_review_2pct.md"))
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
