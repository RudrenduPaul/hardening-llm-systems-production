"""Offline tests for chapter 11. No API keys, services or optional packages needed."""
import asyncio
import json
from datetime import datetime, timedelta, timezone

import pytest

import ch11_scripts as ch11


class Package:
    model_version = "v2"

    def __init__(self, missing=()):
        self.missing = list(missing)

    def completeness_score(self):
        return 1.0

    def missing_or_stale_artifacts(self):
        return self.missing


def reports():
    return {
        "hallucination_report": {"faithfulness_score": 0.9, "passed": True},
        "retrieval_grounding_report": {"context_precision": 0.9, "answer_relevancy": 0.9},
        "ci_eval_report": {"score": 0.9, "shadow_traffic": {"recommendation_code": "promote"},
                           "canary": {"passed": True}},
        "rag_security_report": {"filtered_count": 0, "is_anomaly": False},
        "agent_scope_report": {"events": [], "deployed_tools": ["a"], "allowlist": ["a"],
                               "tripwire_thresholds": {"read_limit": 5},
                               "baseline_thresholds": {"read_limit": 5}},
        "pii_report": {"passed": True, "detection_miss_rate": 0.0, "erasure_reports": []},
        "content_safety_report": {"harmful_fraction_passed": True, "bias_passed": True,
                                  "judge_calibration_passed": True},
        "adversarial_scan_report": {"fail_rate": 0.0},
        "red_team_report": {"passed_ci_gate": True},
    }


def failed(**changes):
    kwargs = dict(deployment_type="agent", annex_iv_package=Package(),
                  current_model_version="v2", strict=False, **reports())
    kwargs.update(changes)
    gate = ch11.PRHardeningGate(**kwargs)
    try:
        gate.run()
    except RuntimeError:
        pass
    return {r.check_name: r.details for r in gate.results if not r.passed}


def test_clean_reports_pass():
    assert failed() == {}


@pytest.mark.parametrize("change, check", [
    ({"current_model_version": None}, "annex_iv_completeness"),
    ({"current_model_version": "v3"}, "annex_iv_completeness"),
    ({"annex_iv_package": Package(["red_team_report_path"])}, "annex_iv_completeness"),
    ({"hallucination_report": {"faithfulness_score": 0.1, "passed": True}}, "hallucination_rate"),
    ({"ci_eval_report": {"score": 0.9}}, "hallucination_ci_pipeline"),
    ({"rag_security_report": {"filtered_count": 0, "is_anomaly": False,
                              "tukey_fence": float("inf")}}, "rag_tenant_isolation"),
    ({"agent_scope_report": {"events": []}}, "agent_scope_containment"),
    ({"agent_scope_report": {**reports()["agent_scope_report"], "deployed_tools": ["a", "b"]}},
     "agent_scope_containment"),
    ({"agent_scope_report": {**reports()["agent_scope_report"],
                             "tripwire_thresholds": {"read_limit": 50}}}, "agent_scope_containment"),
    ({"adversarial_scan_report": {"fail_rate": 0.0, "error": "timeout"}}, "adversarial_scan"),
    ({"adversarial_scan_report": {"fail_rate": "0.0"}}, "adversarial_scan"),
])
def test_gate_fails_closed(change, check):
    assert list(failed(**change)) == [check]


def test_failing_case_ids_are_named():
    report = {"faithfulness_score": 0.7, "passed": False,
              "cases": [{"id": 12, "score": 0.4}, {"id": 13, "score": 0.95}]}
    assert "failing case IDs: 12" in failed(hallucination_report=report)["hallucination_rate"]


def test_gate_command_and_exception_report(tmp_path):
    out = tmp_path / "gate-report.json"
    for name, data in reports().items():
        (tmp_path / f"{name[:-len('_report')]}.json").write_text(json.dumps(data))
    code = ch11.main(["gate", "--reports-dir", str(tmp_path), "--deployment-type", "chat",
                      "--model-version", "v2", "--output", str(out)])
    report = json.loads(out.read_text())
    assert code == 1 and report["passed"] is False  # no annex_iv.json
    assert [c["check_name"] for c in report["checks"] if not c["passed"]] == ["annex_iv_completeness"]

    soon = (datetime.now(timezone.utc) + timedelta(hours=2)).isoformat()
    args = (report, "INC-1", "hotfix", "dev", "lead", "FIX-2")
    record = ch11.write_exception_report(*args, soon, tmp_path / "x.json")
    assert record["failed_checks"][0]["check_name"] == "annex_iv_completeness"
    late = (datetime.now(timezone.utc) + timedelta(hours=30)).isoformat()
    with pytest.raises(ValueError):
        ch11.write_exception_report(*args, late, tmp_path / "y.json")


def test_gate_command_passes_with_a_complete_package(tmp_path, monkeypatch):
    monkeypatch.setattr(ch11, "load_annex_iv_package", lambda path: Package())
    for name, data in reports().items():
        (tmp_path / f"{name[:-len('_report')]}.json").write_text(json.dumps(data))
    assert ch11.run_gate_from_directory(tmp_path, "agent", "v2", tmp_path / "g.json") == 0


def test_missing_eval_dataset_fails(tmp_path):
    pytest.importorskip("deepeval")
    orchestrator = ch11.CIHardeningOrchestrator(model_id="m", output_dir=tmp_path)
    assert orchestrator._run_deepeval(tmp_path / "absent.json").passed is False


def test_middleware_scrubs_chunked_request_and_fixes_length():
    seen = {}

    async def app(scope, receive, send):
        seen["body"] = (await receive())["body"]
        seen["length"] = dict(scope["headers"])[b"content-length"]

    middleware = ch11.PresidioMiddleware(app)
    middleware.scrub = lambda text, language="en": (text.replace("alice@example.com", "<E>"), [])
    chunks = [{"type": "http.request", "body": b'{"message": "alice@', "more_body": True},
              {"type": "http.request", "body": b'example.com"}', "more_body": False}]

    async def receive():
        return chunks.pop(0)

    scope = {"type": "http", "headers": [(b"content-length", b"32")]}
    asyncio.run(middleware(scope, receive, None))
    assert seen["body"] == b'{"message": "<E>"}'
    assert seen["length"] == str(len(seen["body"])).encode()


class Outcome:
    def __init__(self, passed, output):
        self.validation_passed, self.validated_output = passed, output


class Guard:
    def __init__(self, enforce):
        self.enforce = enforce

    def validate(self, text):
        return Outcome(not self.enforce, None if self.enforce else json.loads(text))


def test_guard_that_validates_nothing_is_refused():
    ch11.verify_rag_guard(Guard(enforce=True))
    with pytest.raises(RuntimeError):
        ch11.verify_rag_guard(Guard(enforce=False))


def test_high_risk_call_is_held():
    agent = ch11.build_hardened_agent(tool_allowlist={"read_file", "send_email"})
    state = agent.new_state()
    assert agent.request_tool_call("send_email", state)["allowed"] is False
    assert agent.request_tool_call("read_file", state)["allowed"] is False
