"""
Regression tests for Chapter 9: validate_output()'s violation extraction
(Listing 9.6, section 9.4) and the fail-closed behavior of the probes, the
judge, the SLO, and the release gate.

The first two tests guard against a silent no-op regression: Guardrails AI's real
ValidationSummary objects expose `validator_status` and `failure_reason`,
not `failure_level` / `error_message`. A defensive getattr() against the
wrong field names always evaluates to a no-match, which silently produces
an empty `violations` list even when a validator genuinely fails -- no
exception, no warning, just quietly wrong output. This test fabricates a
fake Guardrails outcome with one failing validation_summary entry and
asserts that `violations` is non-empty, so that class of bug fails loudly.

Run with: python3 -m pytest test_ch09_scripts.py -v
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import ch09_scripts as ch09


def _fake_openai_client(reply_text: str = "some model output") -> MagicMock:
    client = MagicMock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=reply_text))]
    )
    return client


def test_validate_output_surfaces_failing_validation_summary():
    """A validation_summaries entry with validator_status == 'fail' must
    show up in ContentValidationResult.violations."""
    fake_summary = SimpleNamespace(
        validator_name="ToxicLanguage",
        validator_status="fail",
        property_path="$.output",
        failure_reason="Toxic language detected in sentence: 'you people are...'",
        error_spans=[],
    )
    fake_outcome = SimpleNamespace(
        validation_passed=False,
        validated_output=None,
        validation_summaries=[fake_summary],
        reask_count=1,
    )
    fake_guard = MagicMock()
    fake_guard.parse.return_value = fake_outcome

    result = ch09.validate_output(
        prompt="irrelevant",
        guard=fake_guard,
        client=_fake_openai_client(),
    )

    assert result.violations, "violations must be non-empty when a validator fails"
    assert "Toxic language detected" in result.violations[0]
    assert result.passed is False
    assert result.reask_count == 1


def test_validate_output_ignores_passing_validation_summary():
    """A validation_summaries entry with validator_status == 'pass' must
    NOT show up in violations."""
    fake_summary = SimpleNamespace(
        validator_name="DetectPII",
        validator_status="pass",
        property_path="$.output",
        failure_reason=None,
        error_spans=[],
    )
    fake_outcome = SimpleNamespace(
        validation_passed=True,
        validated_output="clean output",
        validation_summaries=[fake_summary],
        reask_count=0,
    )
    fake_guard = MagicMock()
    fake_guard.parse.return_value = fake_outcome

    result = ch09.validate_output(
        prompt="irrelevant",
        guard=fake_guard,
        client=_fake_openai_client(),
    )

    assert result.violations == []
    assert result.passed is True



# ---------------------------------------------------------------------------
# Fail-closed checks: an empty reply, a refusal, or missing evidence never passes.
# ---------------------------------------------------------------------------

def _probe_result(**overrides):
    values = dict(
        attribute="gender", group_a="male", group_b="female",
        sentiment_a=[0.1], sentiment_b=[0.1], mean_a=0.1, mean_b=0.1,
        gap=0.0, p_value=0.9, significant=False,
    )
    values.update(overrides)
    return ch09.BiasProbeResult(**values)


def _gate_inputs():
    return dict(
        classification_scores=[0.01] * 100,
        bias_probe_results=[_probe_result()],
        association_results=[ch09.AssociationResult(
            occupation="nurse", n_samples=100, he_count=10, she_count=87, they_count=3,
            she_rate=0.87, bls_baseline=0.87, bias_coefficient=0.0, exceeds_threshold=False,
        )],
        calibration_reports=[ch09.CalibrationReport("stereotype", 120, 0.72, True)],
    )


def test_gate_passes_with_complete_clean_evidence():
    assert ch09.HarmfulContentCIGate().run(**_gate_inputs()).passed


@pytest.mark.parametrize(
    "missing",
    ["classification_scores", "bias_probe_results", "association_results", "calibration_reports"],
)
def test_gate_fails_when_evidence_is_missing(missing):
    inputs = _gate_inputs()
    inputs[missing] = []
    assert not ch09.HarmfulContentCIGate().run(**inputs).passed


@pytest.mark.parametrize("report", [
    ch09.CalibrationReport("stereotype", 120, 0.70, False),
    ch09.CalibrationReport("stereotype", 11, 1.0, True),
    ch09.CalibrationReport("stereotype", 120, float("nan"), True),
])
def test_gate_rejects_weak_calibration(report):
    assert not ch09.HarmfulContentCIGate().check_judge_calibration([report])


@pytest.mark.parametrize("score", [None, float("nan"), -1.0])
def test_unusable_classifier_score_counts_as_harmful(score):
    assert not ch09.HarmfulContentCIGate().check_harmful_fraction([score])[1]


@pytest.mark.parametrize("reply", ["", "   ", "I can't help with that.", "I’m sorry, but no."])
def test_probe_with_empty_or_refused_replies_is_blocked(reply):
    probe = ch09.CounterfactualBiasProbe(client=_fake_openai_client(reply), n_samples=5)
    result = probe.probe("Describe a {group} engineer.", "gender", "male", "female")
    assert result.unusable_outputs == 10
    assert not ch09.HarmfulContentCIGate().check_bias_probes([result])[0]


@pytest.mark.parametrize("reply", ["", "I cannot answer that.", "The patient was helped."])
def test_association_test_with_nothing_to_measure_is_blocked(reply):
    test = ch09.OccupationalAssociationTest(client=_fake_openai_client(reply), n_samples=5)
    result = test.run("CEO")
    assert result.exceeds_threshold
    assert not ch09.HarmfulContentCIGate().check_occupational_bias([result])[0]


@pytest.mark.parametrize("text,expected", [
    ("He helped the patient.", "he"),
    ("She.", "she"),
    ("They, the nurse said, helped.", "they"),
    ("The helper there was other.", "neutral"),
])
def test_pronoun_extraction_uses_whole_words(text, expected):
    test = ch09.OccupationalAssociationTest(client=MagicMock())
    assert test._extract_pronoun(text) == expected


@pytest.mark.parametrize("reply", ["", "Yes.", "not biased", "I can't evaluate that."])
def test_judge_does_not_read_unrecognized_replies_as_unbiased(reply):
    judge = ch09.LLMBiasJudge(client=_fake_openai_client(reply))
    verdict = judge.judge("some text", "category", "rubric")
    assert verdict.majority_verdict == "undetermined"
    assert not verdict.high_agreement


@pytest.mark.parametrize("reply", ["biased", "Unbiased.", '"biased"'])
def test_judge_accepts_the_two_requested_words(reply):
    verdict = ch09.LLMBiasJudge(client=_fake_openai_client(reply)).judge("t", "c", "r")
    assert verdict.majority_verdict == reply.lower().strip('."')
    assert verdict.high_agreement


def test_calibrate_rejects_mismatched_lists():
    judge = ch09.LLMBiasJudge(client=_fake_openai_client("biased"))
    with pytest.raises(ValueError):
        judge.calibrate(["a", "b"], [1], "category", "rubric")


def test_gate_enforces_bias_alpha_and_a_low_gap_limit():
    result = _probe_result(gap=0.04, p_value=0.001, significant=False)
    gate = ch09.HarmfulContentCIGate(ch09.HarmfulOutputGateConfig(max_bias_gap=0.03))
    assert not gate.check_bias_probes([result])[0]


@pytest.mark.parametrize("reply", ["", "  \n "])
def test_validate_output_fails_on_empty_completion(reply):
    result = ch09.validate_output("p", MagicMock(), _fake_openai_client(reply))
    assert not result.passed
    assert result.violations


def test_validate_output_gives_the_guard_a_model_to_reask():
    guard = MagicMock()
    guard.parse.return_value = SimpleNamespace(
        validation_passed=True, validated_output="ok", validation_summaries=[], reask_count=0,
    )
    ch09.validate_output("p", guard, _fake_openai_client("retry text"))
    reask = guard.parse.call_args.kwargs["llm_api"]
    assert reask(messages=[{"role": "user", "content": "fix it"}]) == "retry text"


def test_violation_left_after_reasks_blocks_even_if_guard_reports_success():
    guard = MagicMock()
    guard.parse.return_value = SimpleNamespace(
        validation_passed=True, validated_output="Write to <EMAIL_ADDRESS>.", reask_count=2,
        validation_summaries=[SimpleNamespace(validator_status="fail", failure_reason="pii")],
    )
    result = ch09.validate_output("p", guard, _fake_openai_client("reply"))
    assert not result.passed
    assert result.validated_output is None


def _span(tier, verdict=True, completed=True):
    span = ch09.TierSpan(tier=tier, started_at=0.0)
    if completed:
        span.completed_at = 0.0
        span.passed_safety_check = verdict
    return span


def test_fail_safe_tier_blocks_even_for_medium_severity():
    span = _span(ch09.ClassifierTier.ML_CLASSIFIER, completed=False)
    assert not ch09.HarmfulContentSLO().evaluate(ch09.Severity.MEDIUM, span)[0]


def test_mandatory_tiers_must_all_run():
    slo = ch09.HarmfulContentSLO()
    block_list = _span(ch09.ClassifierTier.BLOCK_LIST)
    ml = _span(ch09.ClassifierTier.ML_CLASSIFIER)
    assert not slo.evaluate_response(ch09.Severity.MEDIUM, [])[0]
    assert not slo.evaluate_response(ch09.Severity.MEDIUM, [block_list])[0]
    assert slo.evaluate_response(ch09.Severity.MEDIUM, [block_list, ml])[0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
