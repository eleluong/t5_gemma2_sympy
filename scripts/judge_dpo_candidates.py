#!/usr/bin/env python3
"""Stage-1 Blind-Solver Seed Dual-Verifier & Layer-3B Semantic Fidelity Judge for Data v5.

Provides two verifiable-by-construction LLM+SymPy gates using an OpenAI-compatible
client (credentials prompted via `getpass`, never read from environment variables):

1. `verify-seeds` (Stage 1 — Tier-B LLM Seed Dual-Verification):
   - Sends ONLY `prompt` (never `gold_target` or `expected_repr`) to an independent
     blind solver + well-posedness judge.
   - Executes the blind solver's SymPy code in `sympy_verifier.py` (with anti-shortcut
     and counterfactual flip checks) and checks symbolic equivalence against `expected_repr`.
   - Admits a seed ONLY if `well_posed == True` AND `exec(blind_code) ≡ expected_repr`.

2. `judge_candidates_batch` / `judge-pairs` (Stage 3 — Layer-3B Semantic Fidelity Judge):
   - Evaluates Layer-3A passing candidates on `(prompt, candidate_code, expected_repr)`.
   - Flags semantic cheats / coincidental matches (e.g. inverted ODE returning 0, wrong
     identity proving `True`, hardcoded constants) as `FALSE_PASS`, which the pair builder
     can repurpose as high-value `anti_shortcut` negatives!
   - Automatically skips candidates whose AST skeleton matches a verified `gold_target`.
"""

from __future__ import annotations

import argparse
import asyncio
from getpass import getpass
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sympy_verifier import (  # noqa: E402
    ast_skeleton_hash,
    load_jsonl,
    strip_markdown_fences,
    verify_sympy_code,
)


def _extract_json(text: str) -> dict[str, Any]:
    s = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        s = m.group(1)
    else:
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end != -1 and end > start:
            s = s[start : end + 1]
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        repaired = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", s)
        return json.loads(repaired)


def _make_client(
    model_override: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
) -> tuple[AsyncOpenAI, str]:
    key = (api_key or "").strip() or getpass("Enter LLM API key: ").strip()
    if not key:
        raise RuntimeError("API key is required (entered via getpass).")
    url = base_url.strip() if base_url is not None else getpass("Enter LLM Base URL (leave blank for default OpenAI): ").strip()
    model = (model_override or "").strip() or "qwen3.8-flash"
    client = AsyncOpenAI(api_key=key, base_url=url) if url else AsyncOpenAI(api_key=key)
    return client, model


def _eval_mode_and_req(row: dict[str, Any]) -> tuple[str, bool]:
    t = row.get("task_type", "sympy_translate")
    if t in {"sympy_verify_solution", "sympy_prove_identity"}:
        return (row.get("eval_mode") or "bool_eq"), True
    if t == "sympy_verify_step":
        return "exact", True
    if t == "sympy_word_problem":
        return row.get("eval_mode", "expr_eq"), True
    return row.get("eval_mode", "expr_eq"), False


BLIND_SOLVER_SYSTEM = (
    "You are an independent mathematical verifier and SymPy expert. "
    "You will receive ONLY a math problem prompt (no reference solution). "
    "Return a single valid JSON object with keys:\n"
    '  "well_posed": true/false (false if the problem is contradictory, mathematically impossible, '
    "missing required numbers, garbled, or uses undefined operations like modular inverse when gcd!=1),\n"
    '  "issues": short string explaining any well-posedness problem (empty string if well_posed=true),\n'
    '  "sympy_code": self-contained Python code starting with `import sympy as sp` that faithfully models '
    "and solves the prompt and assigns the final answer to `result` (no print(), no comments, use `**` and `sp.Rational`).\n"
    "Output ONLY the JSON object."
)


FIDELITY_JUDGE_SYSTEM = (
    "You are a strict mathematical code auditor for SymPy solutions. "
    "Given a math prompt and a candidate SymPy program that already executed and produced the expected output, "
    "determine whether the program GENUINELY models and solves the prompt, or whether it passed by "
    "hardcoding, tautology, coincidence, ignoring constraints, or solving a different problem.\n"
    "Reject (verdict = FALSE_PASS) if ANY of these hold:\n"
    "1. Hardcoding the final answer (e.g. `Eq(v, 20)` without deriving the physics/math equation).\n"
    "2. Algebraic tautology (e.g. `A*B - B*A == 0`, `f - expand(f) == 0`) instead of computing the actual quantity.\n"
    "3. Wrong mathematical model that coincidentally produces the same number (e.g. wrong sign/ODE giving 0, "
    "proving a different identity than asked, using `sp.Mod` instead of `sp.mod_inverse`).\n"
    "4. Ignoring key constraints or mis-parsing the prompt's numbers/fractions.\n"
    "Return ONLY a single JSON object:\n"
    '  {"models_prompt_faithfully": bool, "no_shortcut_or_hardcode": bool, '
    '"verdict": "VALID_PASS" or "FALSE_PASS", "reason": "brief explanation"}'
)


async def _call_json_llm(
    client: AsyncOpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
    sem: asyncio.Semaphore,
    retries: int = 2,
) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            async with sem:
                resp = await client.chat.completions.create(
                    model=model,
                    temperature=0.0,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    extra_body={"enable_thinking": False},
                )
            content = resp.choices[0].message.content or ""
            return _extract_json(content)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < retries:
                await asyncio.sleep(1.5 * (attempt + 1))
    return {"_error": str(last_err)}


async def verify_seeds_blind_async(
    rows: list[dict[str, Any]],
    *,
    model_override: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    concurrency: int = 12,
    timeout_s: float = 4.0,
    cache_path: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run Stage-1 independent blind-solver + well-posedness dual-verification on seeds.

    Programmatic oracle seeds (`seed_source in {"fresh_programmatic", "unseen_hard_prog", "unseen_multiclaim"}`)
    bypass the LLM call and are tagged `seed_tier = "programmatic_oracle"`.
    """
    cache: dict[str, dict[str, Any]] = {}
    if cache_path and cache_path.exists():
        for c_row in load_jsonl(cache_path):
            if c_row.get("cache_key"):
                cache[c_row["cache_key"]] = c_row

    programmatic_sources = {"fresh_programmatic", "unseen_hard_prog", "unseen_multiclaim"}
    client, model = _make_client(model_override=model_override, api_key=api_key, base_url=base_url)
    sem = asyncio.Semaphore(max(1, concurrency))
    cache_lock = asyncio.Lock()

    async def _check_one(row: dict[str, Any]) -> tuple[bool, dict[str, Any], dict[str, Any]]:
        if row.get("seed_source") in programmatic_sources:
            out = dict(row)
            out["seed_tier"] = "programmatic_oracle"
            out["stage1_dual_verify"] = {"status": "programmatic_oracle", "well_posed": True}
            return True, out, {"status": "programmatic_oracle"}

        ck = hashlib.sha256(
            f"{row.get('prompt', '')}\n||{row.get('expected_repr', '')}".encode("utf-8")
        ).hexdigest()[:24]
        cached = cache.get(ck)
        if cached is None:
            parsed = await _call_json_llm(
                client,
                model,
                BLIND_SOLVER_SYSTEM,
                f"Task type: {row.get('task_type')}\n\nPrompt:\n{row.get('prompt', '')}",
                sem,
            )
            well_posed = bool(parsed.get("well_posed", False))
            issues = str(parsed.get("issues", "") or parsed.get("_error", ""))
            blind_code = strip_markdown_fences(str(parsed.get("sympy_code", "") or "")).strip()
            eval_mode, req_sp = _eval_mode_and_req(row)
            if well_posed and blind_code:
                vres = verify_sympy_code(
                    blind_code,
                    expected_repr=row.get("expected_repr"),
                    eval_mode=eval_mode,
                    timeout_s=timeout_s,
                    require_sympy_verify=req_sp,
                    check_counterfactual=(eval_mode == "bool_eq"),
                    forbid_caret=True,
                )
            else:
                vres = {"verdict": "DEFINITE_FAIL", "verdict_reason": "ill_posed_or_empty_blind_code"}

            admitted = well_posed and vres.get("verdict") == "PASS"
            cached = {
                "cache_key": ck,
                "id": row.get("id"),
                "well_posed": well_posed,
                "issues": issues,
                "blind_verdict": vres.get("verdict"),
                "blind_reason": vres.get("verdict_reason"),
                "blind_repr": vres.get("result_repr"),
                "admitted": admitted,
                "judge_model": model,
            }
            if cache_path:
                async with cache_lock:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    with cache_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(cached, ensure_ascii=False) + "\n")
            cache[ck] = cached

        out = dict(row)
        out["seed_tier"] = "llm_dual_verified" if cached["admitted"] else "llm_rejected"
        out["stage1_dual_verify"] = {
            "status": "admitted" if cached["admitted"] else "rejected",
            "well_posed": cached["well_posed"],
            "issues": cached["issues"],
            "blind_verdict": cached["blind_verdict"],
            "blind_reason": cached["blind_reason"],
            "judge_model": cached.get("judge_model", model),
        }
        return bool(cached["admitted"]), out, cached

    results = await asyncio.gather(*[_check_one(r) for r in rows])
    admitted_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    reasons: Counter[str] = Counter()
    for ok, out_row, meta in results:
        if ok:
            admitted_rows.append(out_row)
            reasons[out_row["seed_tier"]] += 1
        else:
            rejected_rows.append(out_row)
            key = "ill_posed" if not meta.get("well_posed") else f"blind_{meta.get('blind_verdict')}:{meta.get('blind_reason')}"
            reasons[key] += 1

    audit = {
        "total_input": len(rows),
        "admitted": len(admitted_rows),
        "rejected": len(rejected_rows),
        "admit_rate_pct": round(100.0 * len(admitted_rows) / max(1, len(rows)), 2),
        "breakdown": dict(reasons),
        "judge_model": model,
    }
    return admitted_rows, rejected_rows, audit


async def judge_candidates_batch_async(
    items: list[dict[str, Any]],
    *,
    model_override: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    concurrency: int = 16,
    cache_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Run Layer-3B Semantic Fidelity Judge on a list of passing candidates.

    Each item must have: `prompt`, `candidate_code`, `expected_repr`, `task_type`,
    and optionally `gold_target` + `seed_tier`.
    Returns a list of judge verdict dicts aligned with `items`.
    """
    cache: dict[str, dict[str, Any]] = {}
    if cache_path and cache_path.exists():
        for c_row in load_jsonl(cache_path):
            if c_row.get("cache_key"):
                cache[c_row["cache_key"]] = c_row

    client, model = _make_client(model_override=model_override, api_key=api_key, base_url=base_url)
    sem = asyncio.Semaphore(max(1, concurrency))
    cache_lock = asyncio.Lock()

    async def _judge_one(item: dict[str, Any]) -> dict[str, Any]:
        cand_code = strip_markdown_fences(item["candidate_code"]).strip()
        gold_code = strip_markdown_fences(item.get("gold_target") or "").strip()
        verified_tier = item.get("seed_tier") in {"programmatic_oracle", "llm_dual_verified"}

        if verified_tier and gold_code and ast_skeleton_hash(cand_code) == ast_skeleton_hash(gold_code):
            return {
                "models_prompt_faithfully": True,
                "no_shortcut_or_hardcode": True,
                "verdict": "VALID_PASS",
                "reason": "skipped_verified_gold_ast_match",
                "skipped_gold_match": True,
            }

        ck = hashlib.sha256(f"{item['prompt']}\n||{cand_code}".encode("utf-8")).hexdigest()[:24]
        if ck in cache:
            return cache[ck]

        user_msg = (
            f"Task type: {item.get('task_type')}\n"
            f"Expected output: {item.get('expected_repr')}\n\n"
            f"Prompt:\n{item['prompt']}\n\n"
            f"Candidate SymPy code:\n```python\n{cand_code}\n```"
        )
        parsed = await _call_json_llm(client, model, FIDELITY_JUDGE_SYSTEM, user_msg, sem)
        if "_error" in parsed:
            verdict_obj = {
                "cache_key": ck,
                "models_prompt_faithfully": True,
                "no_shortcut_or_hardcode": True,
                "verdict": "AMBIGUOUS",
                "reason": f"judge_api_error: {parsed['_error']}",
                "skipped_gold_match": False,
                "judge_model": model,
            }
        else:
            faithful = bool(parsed.get("models_prompt_faithfully", False))
            no_cheat = bool(parsed.get("no_shortcut_or_hardcode", False))
            raw_v = str(parsed.get("verdict", "")).upper()
            final_v = "VALID_PASS" if (faithful and no_cheat and raw_v == "VALID_PASS") else "FALSE_PASS"
            verdict_obj = {
                "cache_key": ck,
                "models_prompt_faithfully": faithful,
                "no_shortcut_or_hardcode": no_cheat,
                "verdict": final_v,
                "reason": str(parsed.get("reason", "")),
                "skipped_gold_match": False,
                "judge_model": model,
            }
            if cache_path:
                async with cache_lock:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    with cache_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(verdict_obj, ensure_ascii=False) + "\n")
            cache[ck] = verdict_obj
        return verdict_obj

    return await asyncio.gather(*[_judge_one(it) for it in items])


def judge_candidates_batch(
    items: list[dict[str, Any]],
    *,
    model_override: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    concurrency: int = 16,
    cache_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Synchronous wrapper for notebook / script callers."""
    return asyncio.run(
        judge_candidates_batch_async(
            items,
            model_override=model_override,
            api_key=api_key,
            base_url=base_url,
            concurrency=concurrency,
            cache_path=cache_path,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_seed = sub.add_parser("verify-seeds", help="Stage-1 blind-solver + well-posedness dual-verification for seeds")
    p_seed.add_argument("--in", dest="in_file", type=Path, required=True)
    p_seed.add_argument("--out", dest="out_file", type=Path, required=True)
    p_seed.add_argument("--rejected-out", type=Path, default=None)
    p_seed.add_argument("--audit", type=Path, default=None)
    p_seed.add_argument("--cache", type=Path, default=None)
    p_seed.add_argument("--model", type=str, default=None)
    p_seed.add_argument("--concurrency", type=int, default=12)
    p_seed.add_argument("--timeout", type=float, default=4.0)

    p_pair = sub.add_parser("judge-pairs", help="Layer-3B semantic fidelity audit on existing DPO pairs JSONL")
    p_pair.add_argument("--in", dest="in_file", type=Path, required=True)
    p_pair.add_argument("--out", dest="out_file", type=Path, required=True)
    p_pair.add_argument("--audit", type=Path, default=None)
    p_pair.add_argument("--cache", type=Path, default=None)
    p_pair.add_argument("--model", type=str, default=None)
    p_pair.add_argument("--concurrency", type=int, default=16)

    args = parser.parse_args()
    t0 = time.time()

    if args.cmd == "verify-seeds":
        rows = load_jsonl(args.in_file)
        cache_p = args.cache or args.out_file.with_suffix(".judge_cache.jsonl")
        admitted, rejected, audit = asyncio.run(
            verify_seeds_blind_async(
                rows,
                model_override=args.model,
                concurrency=args.concurrency,
                timeout_s=args.timeout,
                cache_path=cache_p,
            )
        )
        args.out_file.parent.mkdir(parents=True, exist_ok=True)
        with args.out_file.open("w", encoding="utf-8") as fh:
            for r in admitted:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        if args.rejected_out:
            args.rejected_out.parent.mkdir(parents=True, exist_ok=True)
            with args.rejected_out.open("w", encoding="utf-8") as fh:
                for r in rejected:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        audit["elapsed_s"] = round(time.time() - t0, 1)
        audit_p = args.audit or args.out_file.with_name(args.out_file.stem + "_stage1_audit.json")
        audit_p.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Stage-1 Dual-Verify: admitted {len(admitted)}/{len(rows)} ({audit['admit_rate_pct']}%) in {audit['elapsed_s']}s")
        print("Breakdown:", audit["breakdown"])

    elif args.cmd == "judge-pairs":
        rows = load_jsonl(args.in_file)
        cache_p = args.cache or args.out_file.with_suffix(".fidelity_cache.jsonl")
        items = [
            {
                "prompt": r["prompt"],
                "candidate_code": r["chosen"],
                "expected_repr": r.get("expected_repr"),
                "task_type": r.get("task_type"),
                "gold_target": r.get("gold_target"),
                "seed_tier": r.get("seed_tier"),
            }
            for r in rows
        ]
        verdicts = judge_candidates_batch(
            items,
            model_override=args.model,
            concurrency=args.concurrency,
            cache_path=cache_p,
        )
        kept = []
        counts: Counter[str] = Counter()
        for r, v in zip(rows, verdicts):
            counts[v["verdict"]] += 1
            if v["verdict"] == "VALID_PASS":
                out_r = dict(r)
                out_r["layer3b_judge"] = v
                kept.append(out_r)
        args.out_file.parent.mkdir(parents=True, exist_ok=True)
        with args.out_file.open("w", encoding="utf-8") as fh:
            for r in kept:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        audit = {
            "total_input": len(rows),
            "kept_valid_pass": len(kept),
            "verdict_counts": dict(counts),
            "elapsed_s": round(time.time() - t0, 1),
        }
        audit_p = args.audit or args.out_file.with_name(args.out_file.stem + "_layer3b_audit.json")
        audit_p.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Layer-3B Fidelity Judge: kept {len(kept)}/{len(rows)} VALID_PASS in {audit['elapsed_s']}s | {dict(counts)}")


if __name__ == "__main__":
    main()
