#!/usr/bin/env python3
"""Unit tests for the Accuracy-Jump pipeline (Phase 0, SFT v5, RFT/DPO v6, Repair/BoN)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from adaptive_rollout_mining import filter_round2_seeds, merge_round_rollouts  # noqa: E402
from build_posttrain_datasets import (  # noqa: E402
    build_arm_a_dpo_pairs,
    build_arm_b_rft_dataset,
    select_best_passing_candidate,
)
from build_sft_v5_dataset import (  # noqa: E402
    build_realworld_vi_en_sanity_rows,
    is_repetitive_prog_template,
    rebalance_rows,
)
from eval_repair_bon import select_exec_filtered_bon  # noqa: E402
from eval_unseen_ceiling import estimate_pass_at_k, prepare_unseen_seeds  # noqa: E402
from generate_sft_v5_data import generate_minimal_pairs  # noqa: E402
from sympy_verifier import verify_sympy_code  # noqa: E402


class TestAccuracyJumpPipeline(unittest.TestCase):
    def test_pass_at_k_estimator(self) -> None:
        self.assertAlmostEqual(estimate_pass_at_k(16, 0, 1), 0.0)
        self.assertAlmostEqual(estimate_pass_at_k(16, 16, 1), 1.0)
        self.assertAlmostEqual(estimate_pass_at_k(16, 1, 16), 1.0)
        self.assertAlmostEqual(estimate_pass_at_k(16, 4, 1), 0.25)
        self.assertGreater(estimate_pass_at_k(16, 4, 8), 0.9)

    def test_phase0_filters_seen_sources(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "seeds.jsonl"
            rows = [
                {"id": "s1", "prompt": "Solve x+1=2", "problem": "Solve x+1=2", "target": "import sympy as sp\nresult = 1", "task_type": "sympy_solve", "lang": "vi", "seed_source": "train_v4_hard"},
                {"id": "s2", "prompt": "Integrate sin(x) dx", "problem": "Integrate sin(x) dx", "target": "import sympy as sp\nx = sp.Symbol('x')\nresult = sp.integrate(sp.sin(x), x)", "task_type": "sympy_solve", "lang": "vi", "seed_source": "llm_unseen"},
                {"id": "s3", "prompt": "Find the area of a rectangle 3x4", "problem": "Find the area of a rectangle 3x4", "target": "import sympy as sp\nresult = sp.Integer(3) * sp.Integer(4)", "task_type": "sympy_word_problem", "lang": "en", "seed_source": "llm_unseen"},
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            sel, summary = prepare_unseen_seeds([p], [], target_count=10, max_prog_share=0.10)
            self.assertEqual(len(sel), 2)
            self.assertEqual(summary["dropped"]["seen_source_filtered"], 1)
            self.assertTrue(all(r["seed_source"] != "train_v4_hard" for r in sel))

    def test_minimal_pairs_execute_and_have_cot(self) -> None:
        rows = generate_minimal_pairs(count=12, seed=7, vi_ratio=0.60)
        self.assertEqual(len(rows), 12)
        for r in rows:
            self.assertIn("#", r["target"])
            res = verify_sympy_code(r["target"], expected_repr=r["expected_repr"], eval_mode=r["eval_mode"])
            self.assertEqual(res["verdict"], "PASS", f"Failed row {r['id']}: {res}")

    def test_realworld_sanity_rows_pass_verifier(self) -> None:
        rows = build_realworld_vi_en_sanity_rows()
        self.assertGreaterEqual(len(rows), 8)
        for r in rows:
            res = verify_sympy_code(r["target"], expected_repr=r["expected_repr"], eval_mode=r["eval_mode"])
            self.assertEqual(res["verdict"], "PASS", f"Sanity row {r['id']} failed: {res}")

    def test_template_detector_and_rebalance_cap(self) -> None:
        prog = {"id": "p", "task_type": "sympy_solve", "lang": "vi", "target": "import sympy as sp\na1 = sp.Integer(pow(17, 4, 100))\na2 = sp.Integer(pow(7, 2, 100))\nresult = a1 * a2"}
        nat = {"id": "n", "task_type": "sympy_solve", "lang": "vi", "target": "import sympy as sp\n# Step 1\nresult = sp.Integer(147)"}
        self.assertTrue(is_repetitive_prog_template(prog))
        self.assertFalse(is_repetitive_prog_template(nat))

        pool = [dict(prog, id=f"p{i}") for i in range(40)] + [dict(nat, id=f"n{i}") for i in range(20)]
        _, stats = rebalance_rows(pool, max_prog_share=0.15, vi_target_share=0.60, seed=42)
        self.assertLessEqual(stats["output_prog_share_pct"], 16.0)

    def test_rft_selector_never_prefers_shortest_shortcut(self) -> None:
        cands = [
            {"text": "import sympy as sp\nresult = 147", "verify": {"verdict": "PASS", "verify_anti_shortcut_ok": False, "counterfactual_sensitive": True}},
            {"text": "import sympy as sp\n# Step 1: mod 100\nlast2 = sp.Integer(pow(17, 4, 100))\nresult = last2 * 7", "verify": {"verdict": "PASS", "verify_anti_shortcut_ok": True, "counterfactual_sensitive": True}},
        ]
        best = select_best_passing_candidate(cands, median_len=90.0)
        self.assertIn("pow(17, 4, 100)", best["text"])

    def test_arm_a_dpo_and_arm_b_rft_builders(self) -> None:
        seeds = {
            "q1": {
                "id": "q1",
                "prompt": "Compute 2+3",
                "task_type": "sympy_word_problem",
                "lang": "vi",
                "expected_repr": "5",
                "eval_mode": "expr_eq",
                "seed_tier": "llm_dual_verified",
                "target": "import sympy as sp\nresult = sp.Integer(2) + sp.Integer(3)",
            }
        }
        scored = {
            "q1": [
                {"text": "import sympy as sp\nresult = sp.Integer(2) + sp.Integer(3)", "is_greedy": False, "verify": {"verdict": "PASS", "syntax_ok": True, "exec_ok": True, "verify_anti_shortcut_ok": True}},
                {"text": "import sympy as sp\nresult = sp.Integer(2) * sp.Integer(3)", "is_greedy": True, "verify": {"verdict": "DEFINITE_FAIL", "syntax_ok": True, "exec_ok": True, "verify_anti_shortcut_ok": True}},
            ]
        }
        pairs, dpo_audit = build_arm_a_dpo_pairs(seeds, scored, max_task_share=1.0)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["rejected_category"], "math_wrong")
        self.assertEqual(dpo_audit["total_pairs"], 1)

        rft_rows, rft_audit = build_arm_b_rft_dataset(seeds, scored, replay_pool=[])
        self.assertEqual(len(rft_rows), 1)
        self.assertEqual(rft_rows[0]["rft_source"], "on_policy_pass")
        self.assertEqual(rft_audit["total_rows"], 1)

    def test_exec_filtered_bon_majority_vote(self) -> None:
        cands = [
            {"prediction": "import sympy as sp\nresult = [][0]", "is_greedy": True},  # IndexError
            {"prediction": "import sympy as sp\nresult = sp.Integer(10)", "is_greedy": False},
            {"prediction": "import sympy as sp\nresult = sp.Integer(5) + sp.Integer(5)", "is_greedy": False},
            {"prediction": "import sympy as sp\nresult = sp.Integer(99)", "is_greedy": False},
        ]
        sel = select_exec_filtered_bon(cands, eval_mode="expr_eq")
        self.assertEqual(sel["valid_count"], 3)
        self.assertEqual(sel["vote_count"], 2)
        self.assertIn("10", sel["prediction"])


    def test_adaptive_rollout_filter_and_merge(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            seeds_p = td_p / "seeds.jsonl"
            r1_p = td_p / "r1.jsonl"
            r2_seeds_p = td_p / "r2_seeds.jsonl"
            r2_p = td_p / "r2.jsonl"
            merged_p = td_p / "merged.jsonl"

            seeds = [
                {"id": "easy1", "prompt": "2+2", "task_type": "sympy_solve", "lang": "en", "expected_repr": "4", "eval_mode": "expr_eq"},
                {"id": "hard1", "prompt": "3*5", "task_type": "sympy_solve", "lang": "vi", "expected_repr": "15", "eval_mode": "expr_eq"},
            ]
            seeds_p.write_text("\n".join(json.dumps(s) for s in seeds), encoding="utf-8")
            r1 = [
                {"id": "easy1", "sample_idx": 0, "is_greedy": True, "prediction": "import sympy as sp\nresult = sp.Integer(4)"},
                {"id": "easy1", "sample_idx": 1, "is_greedy": False, "prediction": "import sympy as sp\nresult = sp.Integer(5)"},
                {"id": "hard1", "sample_idx": 0, "is_greedy": True, "prediction": "import sympy as sp\nresult = sp.Integer(99)"},
                {"id": "hard1", "sample_idx": 1, "is_greedy": False, "prediction": "import sympy as sp\nresult = sp.Integer(98)"},
            ]
            r1_p.write_text("\n".join(json.dumps(x) for x in r1), encoding="utf-8")

            fstats = filter_round2_seeds(seeds_p, r1_p, r2_seeds_p, workers=1)
            self.assertEqual(fstats["round2_seeds"], 1)
            self.assertAlmostEqual(fstats["skipped_round2_pct"], 50.0)

            r2 = [
                {"id": "hard1", "sample_idx": 0, "is_greedy": False, "prediction": "import sympy as sp\nresult = sp.Integer(15)"},
            ]
            r2_p.write_text("\n".join(json.dumps(x) for x in r2), encoding="utf-8")
            mstats = merge_round_rollouts(r1_p, r2_p, merged_p, k1=2)
            self.assertEqual(mstats["merged_rows"], 5)
            merged_rows = [json.loads(l) for l in merged_p.read_text().splitlines() if l.strip()]
            self.assertEqual(merged_rows[-1]["sample_idx"], 2)
            self.assertFalse(merged_rows[-1]["is_greedy"])


    def test_verifier_cold_start_no_timeout_and_set_eq_interval(self) -> None:
        # Cold-start worker must finish importing SymPy before timeout_s starts ticking
        res1 = verify_sympy_code(
            "import sympy as sp\nresult = sp.Integer(pow(17, 4, 100)) * sp.Integer(7)",
            expected_repr="147",
            eval_mode="expr_eq",
            timeout_s=1.5,
        )
        self.assertEqual(res1["verdict"], "PASS", f"Unexpected cold-start failure: {res1}")

        # set_eq must recognize Relational And(x > 2, x < 3) == Interval.open(2, 3)
        res2 = verify_sympy_code(
            "import sympy as sp\nx = sp.Symbol('x', real=True)\nresult = sp.And(x > 2, x < 3)",
            expected_repr="Interval.open(2, 3)",
            eval_mode="set_eq",
            timeout_s=3.0,
        )
        self.assertEqual(res2["verdict"], "PASS", f"set_eq failed on Relational vs Interval: {res2}")


if __name__ == "__main__":
    unittest.main()
