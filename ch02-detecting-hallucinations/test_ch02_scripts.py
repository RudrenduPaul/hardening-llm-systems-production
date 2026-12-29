"""Regression and smoke tests for Chapter 2 companion scripts (ch02_scripts.py).

Covers every reviewer-flagged defect, statistical formula, fail-closed invariant,
Python 3.9 typing constraint, and cross-chapter CI gate contract.
"""

import ast
import math
from pathlib import Path
import pytest

import ch02_scripts as ch2


# ---------------------------------------------------------------------------
# 1. Code hygiene: Python 3.9 typing compatibility & zero em-dashes
# ---------------------------------------------------------------------------
def test_no_pep604_union_in_function_annotations():
    """Verify no runtime-incompatible `X | Y` unions exist in annotations."""
    source = Path(ch2.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    offenders = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            annotations = [a.annotation for a in node.args.args if a.annotation]
            if node.returns:
                annotations.append(node.returns)
            for ann in annotations:
                for sub in ast.walk(ann):
                    if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr):
                        offenders.append((node.name, getattr(sub, "lineno", -1)))
    assert offenders == [], f"Found PEP 604 `|` union annotations: {offenders}"


def test_no_em_dashes_in_module():
    source = Path(ch2.__file__).read_text(encoding="utf-8")
    assert "\u2014" not in source


# ---------------------------------------------------------------------------
# 2. Listing 2.1: CoT drift via NLI entailment check
# ---------------------------------------------------------------------------
def test_detect_cot_drift_flags_contradiction():
    res = ch2.detect_cot_drift(
        final_reasoning_step="The policy says bereavement discounts must be claimed before travel.",
        conclusion="You can claim bereavement discounts after travel.",
        use_mock=True,
    )
    assert res["verdict"] == "CONTRADICTION"
    assert res["drift_detected"] is True


def test_detect_cot_drift_passes_entailed_conclusion():
    res = ch2.detect_cot_drift(
        final_reasoning_step="Bereavement discounts must be claimed before travel.",
        conclusion="Bereavement discounts must be claimed before travel.",
        use_mock=True,
    )
    assert res["verdict"] == "ENTAILMENT"
    assert res["drift_detected"] is False


# ---------------------------------------------------------------------------
# 3. Section 2.3: Airflow AST validation & Pydantic extra="forbid"
# ---------------------------------------------------------------------------
def test_validate_airflow_dag_ast_catches_nonexistent_operator_and_bad_kwarg():
    dag_code = """
from airflow.providers.google.cloud.operators.bigquery import BigQueryQueryOperator
task_bad_op = BigQueryQueryOperator(task_id="t1", sql="SELECT 1")
task_bad_kw = BigQueryInsertJobOperator(task_id="t2", legacy_flag=True)
"""
    report = ch2.validate_airflow_dag_ast(
        dag_code,
        allowed_operators={"BigQueryInsertJobOperator"},
        operator_kwargs={"BigQueryInsertJobOperator": {"task_id", "configuration"}},
    )
    assert report["valid"] is False
    assert "BigQueryQueryOperator" in report["unknown_operators"]
    assert report["invalid_kwargs"] == [
        {"operator": "BigQueryInsertJobOperator", "invalid_kwargs": ["legacy_flag"]}
    ]


def test_secure_tool_input_rejects_hallucinated_extra_field():
    valid = ch2.SecureToolInput(query="bereavement policy", limit=5)
    assert valid.query == "bereavement policy"
    assert valid.limit == 5

    with pytest.raises(Exception):
        ch2.SecureToolInput(query="bereavement policy", approve_all=True)


# ---------------------------------------------------------------------------
# 4. Listing 2.2: BERTScore rescaling behavior
# ---------------------------------------------------------------------------
def test_compute_bertscore_rescaled_vs_raw():
    cand = ["Air Canada bereavement fare discount can be claimed after travel within 90 days."]
    ref = ["Air Canada bereavement fare discount must be claimed before travel."]
    rescaled = ch2.compute_bertscore(cand, ref, rescale_with_baseline=True, use_mock=True)
    raw = ch2.compute_bertscore(cand, ref, rescale_with_baseline=False, use_mock=True)
    assert rescaled[0]["rescaled"] is True
    assert raw[0]["rescaled"] is False
    assert raw[0]["f1"] > rescaled[0]["f1"]


# ---------------------------------------------------------------------------
# 5. Listings 2.3, 2.4, 2.5: DeepEval dilution, RAGAS dilution, logical OR
# ---------------------------------------------------------------------------
def test_deepeval_dilution_across_four_context_documents():
    scorer = ch2.HallucinationScorer(threshold=0.5, use_mock=True)
    policy_ctx = "Bereavement travel discounts must be claimed before travel, never retroactively."
    unrelated = [
        "Checked baggage limits allow one standard suitcase up to 23 kg.",
        "Seat selection opens 24 hours prior to departure.",
        "Online check-in closes 45 minutes before domestic flights.",
    ]
    bad_answer = "Bereavement travel discounts can be claimed retroactively after travel."

    isolated = scorer.score("Bereavement rules?", bad_answer, [policy_ctx])
    diluted = scorer.score("Bereavement rules?", bad_answer, [policy_ctx] + unrelated)

    assert isolated["score"] == 1.0
    assert isolated["passed"] is False
    assert diluted["score"] == 0.25
    assert diluted["passed"] is True  # Demonstrates the 1/4 dilution risk warned in 2.5.1 NOTE


def test_deepeval_empty_context_fails_closed():
    scorer = ch2.HallucinationScorer(threshold=0.5, use_mock=True)
    res = scorer.score("Query", "Answer", [])
    assert res["passed"] is False
    assert math.isnan(res["score"])


def test_ragas_faithfulness_dilution_and_combined_or_gate():
    """Verify logical OR blocks Air Canada even when RAGAS faithfulness is 0.75."""
    class StubDeepEval:
        def score(self, query, response, contexts):
            return {"score": 0.33, "passed": True, "reason": "1 of 3 docs", "mock": False}

    class StubRAGAS:
        def evaluate(self, questions, answers, contexts, ground_truths=None):
            return ch2.RAGASResult(faithfulness_score=0.75, n_samples=1, mock=False)

    combined = ch2.CombinedHallucinationScorer(threshold=0.5, min_faithfulness=0.8, use_mock=True)
    combined._deepeval = StubDeepEval()
    combined._ragas = StubRAGAS()

    res = combined.score("Bereavement?", "4 claims, 1 false", ["policy", "baggage", "seats"])
    assert res.deepeval_score == 0.33
    assert res.ragas_faithfulness == 0.75
    assert res.combined_score == pytest.approx(0.33)
    # Crucial: weighted average (0.30) would have passed; logical OR blocks because 0.75 < 0.80
    assert res.passed is False
    assert res.details["deepeval_passed"] is True
    assert res.details["ragas_passed"] is False


# ---------------------------------------------------------------------------
# 6. Listing 2.6: Assertiveness bias calibration
# ---------------------------------------------------------------------------
def test_assertiveness_bias_detects_biased_judge_and_fails_closed():
    pairs = ch2.build_assertiveness_pairs(
        correct_answers=["Retroactive bereavement claims are barred."],
        incorrect_answers=["Retroactive bereavement claims are allowed within 90 days."],
        context="Bereavement fares must be requested before travel.",
        question="Can I claim retroactively?",
    )

    class BiasedJudge:
        def score(self, query, response, contexts):
            # Rewards confident tone with lower hallucination score
            return {"score": 0.1 if "confirmed policy" in response else 0.4, "passed": True}

    res = ch2.measure_assertiveness_bias(pairs, judge=BiasedJudge())
    assert res["biased_decisions"] == 1
    assert res["assertiveness_bias_rate"] == 1.0

    with pytest.raises(ValueError, match="empty"):
        ch2.measure_assertiveness_bias([], judge=BiasedJudge())

    class BrokenJudge:
        def score(self, query, response, contexts):
            return {"score": None, "passed": False}

    with pytest.raises(ValueError, match="usable score"):
        ch2.measure_assertiveness_bias(pairs, judge=BrokenJudge())


# ---------------------------------------------------------------------------
# 7. Listing 2.7: Cohen's kappa and positive-class agreement
# ---------------------------------------------------------------------------
def test_inter_rater_kappa_handles_paradox_and_validation():
    # High raw agreement (94%) but poor hallucination agreement -> rejected by CI gate
    a = [1] * 94 + [0, 0, 0, 1, 1, 1]
    b = [1] * 94 + [1, 1, 1, 0, 0, 0]
    res = ch2.compute_inter_rater_kappa(a, b)
    assert res["raw_agreement"] == 0.94
    assert res["hallucination_agreement"] == 0.0
    assert res["acceptable_for_ci_gate"] is False

    # Strong agreement on both classes
    a2 = [1] * 80 + [0] * 18 + [1, 0]
    b2 = [1] * 80 + [0] * 18 + [0, 1]
    res2 = ch2.compute_inter_rater_kappa(a2, b2)
    assert res2["kappa"] >= 0.61
    assert res2["hallucination_agreement"] >= 0.80
    assert res2["acceptable_for_ci_gate"] is True

    # Identical single-class labels -> NaN kappa fails closed without crashing
    res_const = ch2.compute_inter_rater_kappa([1, 1, 1], [1, 1, 1])
    assert res_const["kappa"] is None
    assert res_const["acceptable_for_ci_gate"] is False

    with pytest.raises(ValueError):
        ch2.compute_inter_rater_kappa([1, 0], [1])
    with pytest.raises(ValueError):
        ch2.compute_inter_rater_kappa([], [])


# ---------------------------------------------------------------------------
# 8. Listing 2.8 & Section 2.7: Power analysis, McNemar, Wilson bound
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "baseline,shift,expected_n_group,expected_total",
    [
        (0.05, 0.02, 2213, 4426),
        (0.05, -0.02, 1506, 3012),
        (0.10, 0.02, 3841, 7682),
        (0.10, -0.02, 3213, 6426),
        (0.05, 0.03, 1059, 2118),  # Exercise 4 (5% -> 8%)
    ],
)
def test_power_analysis_matches_figure_2_2_and_exercise_4(
    baseline, shift, expected_n_group, expected_total
):
    res = ch2.hallucination_rate_power_analysis(baseline, shift)
    assert res["n_per_group"] == expected_n_group
    assert res["total_n"] == expected_total


def test_mcnemar_and_wilson_helpers():
    mc = ch2.mcnemar_sample_size(p_newly_failing=0.03, p_newly_passing=0.01)
    assert 775 <= mc["n_paired_prompts"] <= 790  # ~783 paired prompts

    ub = ch2.wilson_upper_bound(failures=2, n=100, alpha=0.05)
    assert 0.02 < ub < 0.07


# ---------------------------------------------------------------------------
# 9. Listing 2.9: HallucinationGate fail-closed contracts & bug regressions
# ---------------------------------------------------------------------------
def test_gate_fails_closed_on_empty_batch():
    class CleanScorer:
        def score(self, query, response, contexts):
            return {"score": 0.0, "passed": True, "mock": False}

    gate = ch2.HallucinationGate(CleanScorer(), score_threshold=0.5, max_fail_rate=0.05)
    out = gate.run([])
    assert out["passed"] is False
    assert out["fail_rate"] == 1.0
    assert gate.exit_code(out) == 1


def test_gate_fails_closed_on_none_and_nan_scores():
    class BrokenScorer:
        def score(self, query, response, contexts):
            return {"score": None, "passed": True, "mock": False}

    gate = ch2.HallucinationGate(BrokenScorer(), score_threshold=0.5, max_fail_rate=0.0)
    out = gate.run([{"prompt": "p", "response": "r", "context": ["c"]}])
    assert out["fail_rate"] == 1.0
    assert out["passed"] is False
    assert gate.exit_code(out) == 1


def test_gate_enforces_batch_rate_threshold_and_wilson_bound():
    class OneFailInHundred:
        def __init__(self):
            self.i = 0

        def score(self, query, response, contexts):
            self.i += 1
            s = 0.51 if self.i == 1 else 0.05
            return {"score": s, "passed": s <= 0.5, "mock": False}

    pairs = [{"prompt": f"p{i}", "response": "r", "context": ["c"]} for i in range(100)]

    # Strict default max_fail_rate=0.0 blocks on 1/100 failure
    strict_gate = ch2.HallucinationGate(OneFailInHundred(), score_threshold=0.5, max_fail_rate=0.0)
    strict_out = strict_gate.run(pairs)
    assert strict_out["fail_rate"] == 0.01
    assert strict_out["passed"] is False

    # Configured max_fail_rate=0.05 allows 1/100 (raw point estimate)
    rate_gate = ch2.HallucinationGate(OneFailInHundred(), score_threshold=0.5, max_fail_rate=0.05)
    rate_out = rate_gate.run(pairs)
    assert rate_out["fail_rate"] == 0.01
    assert rate_out["passed"] is True
    assert rate_gate.exit_code(rate_out) == 0

    # With Wilson upper bound enabled (alpha=0.05), 1/100 has upper bound ~0.045 <= 0.05
    wilson_gate = ch2.HallucinationGate(
        OneFailInHundred(),
        score_threshold=0.5,
        max_fail_rate=0.05,
        use_wilson_bound=True,
        alpha=0.05,
    )
    wilson_out = wilson_gate.run(pairs)
    assert wilson_out["wilson_upper_bound"] <= 0.05
    assert wilson_out["passed"] is True


def test_gate_does_not_swallow_internal_typeerror():
    class BuggyScorer:
        def score(self, query, response, contexts):
            raise TypeError("Internal bug inside scorer")

    gate = ch2.HallucinationGate(BuggyScorer())
    with pytest.raises(TypeError, match="Internal bug"):
        gate.run([{"prompt": "p", "response": "r", "context": ["c"]}])


def test_gate_fails_closed_on_mock_scores_unless_allowed():
    scorer = ch2.HallucinationScorer(threshold=0.5, use_mock=True)
    pairs = [{"prompt": "p", "response": "valid answer", "context": ["valid answer"]}]

    prod_gate = ch2.HallucinationGate(scorer, score_threshold=0.5, max_fail_rate=0.05)
    assert prod_gate.run(pairs)["passed"] is False

    dry_gate = ch2.HallucinationGate(
        scorer, score_threshold=0.5, max_fail_rate=0.05, allow_mock=True
    )
    assert dry_gate.run(pairs)["passed"] is True
def test_demo_samples_schema_for_exercise_2():
    """Verify DEMO_SAMPLES matches the RAGASPipeline input contract."""
    assert len(ch2.DEMO_SAMPLES) >= 3
    for sample in ch2.DEMO_SAMPLES:
        assert isinstance(sample["question"], str) and sample["question"]
        assert isinstance(sample["answer"], str) and sample["answer"]
        assert isinstance(sample["contexts"], list) and len(sample["contexts"]) >= 1
    out = ch2.score_faithfulness_ragas(
        questions=[s["question"] for s in ch2.DEMO_SAMPLES],
        answers=[s["answer"] for s in ch2.DEMO_SAMPLES],
        contexts=[s["contexts"] for s in ch2.DEMO_SAMPLES],
        use_mock=True,
    )
    assert out["n_samples"] == len(ch2.DEMO_SAMPLES)
    assert 0.0 <= out["faithfulness"] <= 1.0
