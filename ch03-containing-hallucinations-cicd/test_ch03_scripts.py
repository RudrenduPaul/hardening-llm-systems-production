"""Regression and smoke tests for Chapter 3 companion code (ch03_scripts.py).

Compatible with both `pytest` and `python -m unittest`.
"""

from __future__ import annotations

import builtins
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock
from pathlib import Path

import ch03_scripts as ch03


def _make_suite(n: int) -> list[dict]:
    return [
        {
            "question": f"Q{i}",
            "answer": f"Grounded answer {i}",
            "context": [f"Grounded answer {i} policy context"],
        }
        for i in range(n)
    ]


class TestChapter3Suite(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Fail-closed guardrails (TE Global Cluster #3)
    # ------------------------------------------------------------------

    def test_gate_fails_closed_without_scorer(self) -> None:
        with self.assertRaisesRegex(ValueError, "fail-closed"):
            ch03.HallucinationCIGate()

    def test_shadow_harness_fails_closed_without_callables(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing required callables"):
            ch03.ShadowTrafficHarness()

    def test_evaluate_prompt_version_fails_closed_without_callbacks(self) -> None:
        examples = [{"query": "Q?", "context": ["ctx"]}]
        with self.assertRaisesRegex(ValueError, "completion_fn is required"):
            ch03.evaluate_prompt_version("System prompt", examples)

    def test_claim_pipeline_fails_closed_without_nli_fn_or_dependency(self) -> None:
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "sentence_transformers":
                raise ImportError("mocked missing package")
            return real_import(name, *args, **kwargs)

        builtins.__import__ = fake_import
        try:
            pipe = ch03.ClaimDecompositionPipeline()
            with self.assertRaisesRegex(RuntimeError, "fail-closed"):
                pipe.decompose(
                    "Bereavement discounts apply retroactively.",
                    ["Bereavement discount policy text."],
                )
        finally:
            builtins.__import__ = real_import

    # ------------------------------------------------------------------
    # 2. Statistical accuracy (TE Global Cluster #2, Sections 3.6 & 3.7.1)
    # ------------------------------------------------------------------

    def test_wilson_upper_bound_minimum_n_and_cutoffs(self) -> None:
        self.assertGreater(ch03.wilson_upper_bound(0, 51), 0.05)
        self.assertLessEqual(ch03.wilson_upper_bound(0, 52), 0.05)

        self.assertLessEqual(ch03.wilson_upper_bound(0, 100), 0.05)
        self.assertLessEqual(ch03.wilson_upper_bound(1, 100), 0.05)
        self.assertGreater(ch03.wilson_upper_bound(2, 100), 0.05)

    def test_canary_window_sizing_matches_chapter_numbers(self) -> None:
        res_3pp = ch03.canary_window_sizing(
            0.05, 0.03, total_qph=5000, canary_fraction=0.02
        )
        self.assertEqual(res_3pp["n_required"], 1059)
        self.assertAlmostEqual(res_3pp["window_hours"], 10.59, places=2)

        res_1pp_from_5 = ch03.canary_window_sizing(
            0.05, 0.01, total_qph=5000, canary_fraction=0.02
        )
        self.assertEqual(res_1pp_from_5["n_required"], 8158)

        res_1pp_from_2 = ch03.canary_window_sizing(
            0.02, 0.01, total_qph=1000, canary_fraction=0.05
        )
        self.assertEqual(res_1pp_from_2["n_required"], 3826)
        self.assertAlmostEqual(res_1pp_from_2["window_hours"], 76.52, places=2)

    # ------------------------------------------------------------------
    # 3. Unified HallucinationCIGate behavior (Listings 3.2 & 3.7)
    # ------------------------------------------------------------------

    def test_gate_passes_at_one_failure_in_100_and_fails_at_two(self) -> None:
        suite = _make_suite(100)
        with tempfile.TemporaryDirectory() as tmpdir:
            report_file = Path(tmpdir) / "gate_report.json"

            cfg = ch03.GateConfig(
                threshold=0.05,
                max_reruns=0,
                rerun_pass_count=1,
                report_path=str(report_file),
            )
            gate_pass = ch03.HallucinationCIGate(
                config=cfg,
                scorer=lambda q, a, c: (0.9 if q == "Q0" else 0.1, "mock reason"),
                exit_on_fail=False,
            )
            res_pass = gate_pass.run(suite, write_report=True)
            self.assertTrue(res_pass.passed)
            self.assertEqual(res_pass.flagged_count, 1)
            self.assertTrue(report_file.exists())

            gate_fail = ch03.HallucinationCIGate(
                config=cfg,
                scorer=lambda q, a, c: (
                    0.9 if q in {"Q0", "Q1"} else 0.1,
                    "bad claim",
                ),
                exit_on_fail=False,
            )
            res_fail = gate_fail.run(suite, write_report=False)
            self.assertFalse(res_fail.passed)
            self.assertEqual(res_fail.flagged_count, 2)
            self.assertEqual(len(res_fail.top_failures), 2)

    def test_gate_best_of_three_flaky_warning(self) -> None:
        suite = _make_suite(100)
        calls = {"count": 0}

        def flaky_scorer(q: str, a: str, c: list[str]) -> tuple[float, str]:
            pass_idx = calls["count"] // 100
            calls["count"] += 1
            if pass_idx == 0 and q in {"Q0", "Q1", "Q2"}:
                return 0.95, "transient judge spike"
            return 0.05, "clean"

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = ch03.GateConfig(
                threshold=0.05,
                max_reruns=2,
                rerun_pass_count=2,
                report_path=str(Path(tmpdir) / "report.json"),
            )
            gate = ch03.HallucinationCIGate(
                config=cfg, scorer=flaky_scorer, exit_on_fail=False
            )
            result = gate.run(suite)
            self.assertTrue(result.passed)
            self.assertEqual(result.attempts, 3)
            self.assertEqual(result.passes, 2)
            self.assertTrue(result.flaky_warning)

    def test_gate_baseline_drift_alert_without_loosening_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            baseline_file = Path(tmpdir) / ".hallucination_baseline.json"
            cfg = ch03.GateConfig(
                threshold=0.05,
                baseline_drift_threshold=0.02,
                baseline_file=str(baseline_file),
                max_reruns=0,
                rerun_pass_count=1,
                report_path="",
            )
            gate = ch03.HallucinationCIGate(
                config=cfg,
                scorer=lambda q, a, c: 0.9 if int(q[1:]) < 4 else 0.1,
                exit_on_fail=False,
            )
            gate.save_baseline(0.01)
            res = gate.run(_make_suite(100))
            self.assertIsNotNone(res.drift_alert)
            self.assertIn("do not loosen acceptance threshold", res.drift_alert or "")
            self.assertEqual(gate.config.threshold, 0.05)

    def test_chapter2_scorer_uses_chapter2_verdict(self) -> None:
        def score(question, answer, context):
            faithful = 0.7 if question == "bad" else 0.9
            return types.SimpleNamespace(
                mock=False,
                passed=faithful >= 0.8,
                deepeval_score=0.0,
                ragas_faithfulness=faithful,
            )

        fake = types.ModuleType("ch02_scripts")
        fake.CombinedHallucinationScorer = lambda: types.SimpleNamespace(score=score)
        with mock.patch.dict(sys.modules, {"ch02_scripts": fake}):
            with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "test-placeholder"}):
                scorer = ch03.chapter2_risk_scorer()
        self.assertEqual(scorer("bad", "a", [])[0], 1.0)
        self.assertEqual(scorer("good", "a", [])[0], 0.0)

    def test_chapter2_risk_adapter_and_pinned_snapshot(self) -> None:
        cfg = ch03.GateConfig()
        self.assertEqual(cfg.model, "gpt-4o-mini-2024-07-18")
        self.assertEqual(cfg.judge_model, "gpt-4o-mini-2024-07-18")

        wrapped = ch03.risk_to_flagged_adapter(
            lambda q, a, c: 0.72, item_risk_threshold=0.50
        )
        risk, rationale = wrapped("q", "a", ["ctx"])
        self.assertAlmostEqual(risk, 0.72, places=4)
        self.assertIn("0.72", rationale)

    # ------------------------------------------------------------------
    # 4. Air Canada NLI vs lexical overlap regression test (Listing 3.5)
    # ------------------------------------------------------------------

    def test_air_canada_contradiction_defeats_overlap_but_caught_by_nli(self) -> None:
        policy = [
            "Bereavement discounts must be requested before travel and cannot be "
            "applied retroactively after travel."
        ]
        false_claim = "Bereavement discounts can be applied retroactively."

        overlap = ch03.lexical_overlap_score(false_claim, policy)
        self.assertAlmostEqual(overlap, 5 / 6, places=2)
        self.assertGreaterEqual(overlap, 0.40)

        def mock_nli(premise: str, hypothesis: str) -> str:
            if (
                "cannot be applied retroactively" in premise.lower()
                and "can be applied retroactively" in hypothesis.lower()
            ):
                return "CONTRADICTION"
            return "ENTAILMENT"

        pipeline = ch03.ClaimDecompositionPipeline(nli_fn=mock_nli)
        result = pipeline.decompose(false_claim, context=policy)
        self.assertEqual(result.n_claims, 1)
        self.assertEqual(result.claims[0].label, "CONTRADICTION")
        self.assertFalse(result.claims[0].supported)
        self.assertEqual(result.contradiction_count, 1)
        self.assertEqual(result.support_rate, 0.0)

    # ------------------------------------------------------------------
    # 5. Self-consistency, prompt versioning, shadow harness & CLI/YAML
    # ------------------------------------------------------------------

    def test_self_consistency_checker_and_prompt_versioning(self) -> None:
        answers = iter(["Paris.", "paris", "Paris!", "Lyon", "Paris"])
        checker = ch03.SelfConsistencyChecker(n_samples=5, min_agreement=0.6)
        self.assertEqual(checker.model, ch03.DEFAULT_MODEL_SNAPSHOT)
        res = checker.check("Capital of France?", completion_fn=lambda *_: next(answers))
        self.assertTrue(res.consistent)
        self.assertAlmostEqual(res.agreement_rate, 0.8, places=4)

        out = ch03.evaluate_prompt_version(
            ch03.PROMPT_AFTER,
            [{"query": "Q", "vars": {"policy_text": "30 days"}, "context": ["30 days"]}],
            completion_fn=lambda *_: "30 days",
            scorer=lambda *_: 0.05,
        )
        self.assertEqual(out["threshold"], 0.05)
        self.assertTrue(out["passed_point_rate"])
        self.assertEqual(len(out["prompt_hash"]), 12)

    def test_shadow_harness_promote_hold_block_contract(self) -> None:
        logs = [{"query": f"Q{i}", "context": ["valid policy text"]} for i in range(10)]

        rep_promote = ch03.ShadowTrafficHarness(
            production_fn=lambda q, c: "bad",
            candidate_fn=lambda q, c: "good",
            scorer_fn=lambda q, a, c: 0.90 if a == "good" else 0.80,
        ).run(logs)
        self.assertEqual(rep_promote.recommendation_code, "promote")

        rep_block = ch03.ShadowTrafficHarness(
            production_fn=lambda q, c: "good",
            candidate_fn=lambda q, c: "bad",
            scorer_fn=lambda q, a, c: 0.90 if a == "good" else 0.70,
        ).run(logs)
        self.assertEqual(rep_block.recommendation_code, "block")

        rep_hold = ch03.ShadowTrafficHarness(
            production_fn=lambda q, c: "a",
            candidate_fn=lambda q, c: "b",
            scorer_fn=lambda q, a, c: 0.805 if a == "b" else 0.800,
        ).run(logs)
        self.assertEqual(rep_hold.recommendation_code, "hold")

    def test_invalid_scores_count_as_hallucinated(self) -> None:
        gate = ch03.HallucinationCIGate(
            scorer=lambda *_: float("nan"), exit_on_fail=False
        )
        self.assertEqual(gate.check(_make_suite(60)).flagged_count, 60)

    def test_listing_3_2_constructor_and_exit_code(self) -> None:
        gate = ch03.HallucinationCIGate(
            threshold=0.05, concurrency=4, scorer=lambda *_: 0.9
        )
        with self.assertRaises(SystemExit) as caught:
            gate.check(_make_suite(60))
        self.assertEqual(caught.exception.code, 1)

    def test_shipped_sample_suite_passes_in_demo_mode(self) -> None:
        suite = ch03._load_suite(
            str(Path(__file__).parent / "tests/hallucination/test_suite.json")
        )
        gate = ch03.HallucinationCIGate(allow_mock=True, exit_on_fail=False)
        self.assertTrue(gate.run(suite).passed)

    def test_cli_gate_and_yaml_invariants(self) -> None:
        yaml_text = Path(__file__).with_name("hallucination-gate.yml").read_text(encoding="utf-8")
        self.assertIn('HALLUCINATION_MAX_RATE: "0.05"', yaml_text)
        self.assertNotIn("HALLUCINATION_THRESHOLD", yaml_text)
        self.assertNotIn("\n    paths:\n", yaml_text)
        self.assertIn("OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}", yaml_text)
        self.assertIn("run: |", yaml_text)
        self.assertIn("actions/upload-artifact@v7", yaml_text)
        self.assertIn("requirements.txt", yaml_text)
        for line in yaml_text.splitlines():
            self.assertFalse(
                line.endswith("\\ "),
                f"Trailing space after backslash breaks shell continuation: {line!r}",
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            suite_file = Path(tmpdir) / "suite.json"
            suite_file.write_text(json.dumps(_make_suite(60)), encoding="utf-8")
            exit_code = ch03.main(
                [
                    "--gate",
                    "--max-rate",
                    "0.05",
                    "--suite",
                    str(suite_file),
                    "--report-path",
                    str(Path(tmpdir) / "cli_report.json"),
                    "--allow-mock",
                ]
            )
            self.assertEqual(exit_code, 0)


if __name__ == "__main__":
    unittest.main()


def test_unrelated_passage_is_not_sent_to_nli():
    """An off-topic passage must not be able to contradict a supported claim."""
    from ch03_scripts import ClaimDecompositionPipeline

    seen = []

    def nli(premise, hypothesis):
        seen.append(premise)
        return "CONTRADICTION" if "Seat" in premise else "ENTAILMENT"

    result = ClaimDecompositionPipeline(nli_fn=nli).decompose(
        "Bereavement discounts must be requested before travel.",
        [
            "Seat selection is free at check-in.",
            "Bereavement discounts must be requested before travel.",
        ],
    )
    assert result.claims[0].label == "ENTAILMENT"
    assert len(seen) == 1
