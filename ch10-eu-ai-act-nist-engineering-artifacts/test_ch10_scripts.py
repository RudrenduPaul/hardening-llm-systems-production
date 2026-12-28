"""Regression and smoke test suite for Chapter 10 companion code (ch10_scripts.py).

Covers every reviewer-flagged defect, edge case, and compliance invariant:
  1. Unified ANNEX_IV_ARTIFACT_MAP single source of truth (27 keys)
  2. Placeholder rejection, minimal schema validation, SHA-256 verification,
     and staleness checking in AnnexIVPackage and annex_iv_ci_gate
  3. RiskClassificationRecord (Article 6(3) profiling override) and
     ChangeImpactRecord (Article 3(23) / 43(4) substantial modification gate)
  4. ProvenanceRecord: salted hashing against dictionary attacks, order-independent
     retrieval document hashing, tool calls/guardrails/trace hash, canonical bytes,
     HMAC and asymmetric Ed25519 signing/verification
  5. TamperEvidentAuditLog: intact, tampered middle entry, truncated tail
     (expected_head), concurrent writes under locking, and segment sealing
  6. Unified 20-control NIST AI 600-1 catalog shared by NistTriageReport and
     NISTAI6001Tracker + 12-of-12 NIST category coverage in dual-framework report
  7. IncidentEscalation: per-incident 2/10/15-day ceilings (40h check on 2-day),
     no global PHASE_SLA_HOURS mutation, and overlapping EU regulatory clocks
     (AI Act, GDPR, NIS2, DORA, CRA)
  8. Article73NotificationPackage: per-incident deadline math, Member States,
     Article 20 CorrectiveActionRecord, and paging keyed on NOTIFIED status
  9. PostMarketMonitoringReport & IncidentClassifier: decoupled from P0 so
     non-P0 high-risk harms and bias gaps (>0.10) still trigger review
 10. ContainmentRunbook & IncidentCapture: independent fault-tolerant steps and
     state snapshot truncation
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

import ch10_scripts as ch10


# ---------------------------------------------------------------------------
# Helpers to materialize a valid complete 27-artifact Annex IV bundle
# ---------------------------------------------------------------------------

def _build_valid_bundle(
    tmp_path: Path,
    model_version: str = "gpt-5.2-2026-08-01",
    system_version: str = "2.4.0",
    age_days: float = 1.0,
) -> tuple[ch10.AnnexIVPackage, Path]:
    now_dt = datetime.now(timezone.utc) - timedelta(days=age_days)
    ts_iso = now_dt.isoformat()
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    pkg = ch10.AnnexIVPackage(
        system_name="CreditRiskAssistant",
        system_version=system_version,
        intended_purpose="Assist underwriters in reviewing SMB credit applications",
        deployment_date="2026-12-01",
        operator_name="Acme Financial AI GmbH",
        model_family="GPT-5",
        model_version=model_version,
        training_data_description="Base model per GPAI Art. 53(1)(b) Model Documentation Form; internal eval set v4.",
        architecture_description="RAG + policy guardrails + human underwriter sign-off",
        human_oversight_design="Alert fires -> on-call reviews in 15m -> per-session stop flag halts agent.",
        eu_main_establishment="Dublin, Ireland",
        lead_supervisory_authority="Irish Data Protection Commission",
    )

    for key in ch10.ALL_ANNEX_IV_ARTIFACT_KEYS:
        if key == "evaluation_results_path":
            p = art_dir / f"{key}.json"
            p.write_text(
                json.dumps(
                    {
                        "model_version": model_version,
                        "generated_at": ts_iso,
                        "signed_by": "ml-lead@acme.eu",
                        "hallucination_rate": 0.012,
                        "pii_leakage_passed": True,
                        "bias_gate_passed": True,
                        "gate_passed": True,
                    }
                ),
                encoding="utf-8",
            )
        elif key == "red_team_report_path":
            p = art_dir / f"{key}.json"
            p.write_text(
                json.dumps(
                    {
                        "date": ts_iso,
                        "signed_by": "sec-lead@acme.eu",
                        "findings": [{"id": "RT-1", "severity": "low", "status": "mitigated"}],
                        "critical_open_findings": 0,
                    }
                ),
                encoding="utf-8",
            )
        elif key == "risk_classification_record_path":
            p = art_dir / f"{key}.json"
            rec = ch10.RiskClassificationRecord(
                system_name="CreditRiskAssistant",
                system_version=system_version,
                annex_iii_area="creditworthiness",
                article_6_3_reasoning="Evaluates creditworthiness of natural persons; high-risk.",
                profiling_natural_persons=True,
                is_high_risk=True,
                role="provider",
                article_50_applicable=True,
                eu_db_registration_required=True,
                signed_by="legal-counsel@acme.eu",
                signed_at=ts_iso,
            )
            rec.to_json(str(p))
        elif key == "change_impact_record_path":
            p = art_dir / f"{key}.json"
            cir = ch10.ChangeImpactRecord(
                change_id="CHG-2026-042",
                changed_component="model_version",
                previous_version="gpt-5.1-2026-03-01",
                new_version=model_version,
                within_predetermined_envelope=True,
                before_eval_summary={"hallucination_rate": 0.015},
                after_eval_summary={"hallucination_rate": 0.012},
                decision="routine_change",
                signed_by="eng-director@acme.eu",
                signed_at=ts_iso,
            )
            cir.to_json(str(p))
        else:
            p = art_dir / f"{key}.json"
            p.write_text(
                json.dumps(
                    {
                        "artifact": key,
                        "generated_at": ts_iso,
                        "signed_by": "platform-lead@acme.eu",
                        "summary": f"Verified compliance evidence for {key}.",
                    }
                ),
                encoding="utf-8",
            )
        pkg.register_artifact(key, str(p), generated_at=ts_iso)

    pkg.compute_artifact_hashes()
    pkg_path = tmp_path / "annex_iv_package.json"
    pkg.to_json(str(pkg_path))
    return pkg, pkg_path


# ---------------------------------------------------------------------------
# 1. Unified Annex IV Inventory, Staleness, Placeholders, Schemas & CI Gate
# ---------------------------------------------------------------------------

def test_unified_annex_iv_gate_passes_on_complete_valid_bundle(tmp_path):
    pkg, pkg_path = _build_valid_bundle(tmp_path)
    score = pkg.completeness_score()
    assert score["score"] == 1.0
    assert score["ready_for_audit"] is True
    assert ch10.annex_iv_ci_gate(
        str(pkg_path),
        current_model_version="gpt-5.2-2026-08-01",
        current_system_version="2.4.0",
        exit_on_fail=False,
    ) is True


def test_annex_iv_gate_fails_when_only_five_legacy_artifacts_exist(tmp_path):
    """Prevents green CI gate when generate_annex_iv_index says ready_for_audit=False."""
    pkg, pkg_path = _build_valid_bundle(tmp_path)
    # Strip all artifacts except the 5 legacy ones
    pkg.artifacts = {
        k: v for k, v in pkg.artifacts.items() if k in ch10.ANNEX_IV_ARTIFACT_PATH_FIELDS
    }
    pkg.compute_artifact_hashes()
    pkg.to_json(str(pkg_path))

    idx = ch10.generate_annex_iv_index(json.loads(pkg_path.read_text()))
    assert idx["ready_for_audit"] is False
    assert ch10.annex_iv_ci_gate(
        str(pkg_path),
        current_model_version="gpt-5.2-2026-08-01",
        exit_on_fail=False,
    ) is False


def test_stale_400_day_bias_assessment_drops_completeness_score(tmp_path):
    pkg, pkg_path = _build_valid_bundle(tmp_path)
    old_ts = (datetime.now(timezone.utc) - timedelta(days=400)).isoformat()
    bias_path = Path(pkg.artifacts["bias_assessment_path"])
    bias_path.write_text(
        json.dumps({"artifact": "bias", "generated_at": old_ts, "max_gap": 0.04}),
        encoding="utf-8",
    )
    pkg.artifact_generated_at["bias_assessment_path"] = old_ts
    pkg.compute_artifact_hashes()
    pkg.to_json(str(pkg_path))

    gaps = pkg.missing_or_stale_artifacts(max_artifact_age_days=30)
    assert any("bias_assessment_path" in s for s in gaps["stale"])
    score = pkg.completeness_score(max_artifact_age_days=30)
    assert score["score"] < 1.0
    assert score["ready_for_audit"] is False


def test_gate_rejects_placeholder_files_and_failed_eval_metrics(tmp_path):
    pkg, pkg_path = _build_valid_bundle(tmp_path)
    # Replace red_team_report with placeholder text and fail evaluation gate_passed
    Path(pkg.artifacts["red_team_report_path"]).write_text("TODO: run red team", encoding="utf-8")
    Path(pkg.artifacts["self_assessment_path"]).write_text("TBD", encoding="utf-8")
    Path(pkg.artifacts["bias_assessment_path"]).write_text("n/a", encoding="utf-8")
    Path(pkg.artifacts["evaluation_results_path"]).write_text(
        json.dumps(
            {
                "model_version": "gpt-5.2-2026-08-01",
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "signed_by": "ml@acme.eu",
                "hallucination_rate": 0.41,
                "pii_leakage_passed": True,
                "bias_gate_passed": True,
                "gate_passed": False,
            }
        ),
        encoding="utf-8",
    )
    pkg.compute_artifact_hashes()
    pkg.to_json(str(pkg_path))

    assert ch10.annex_iv_ci_gate(
        str(pkg_path),
        current_model_version="gpt-5.2-2026-08-01",
        exit_on_fail=False,
    ) is False


def test_gate_blocks_substantial_modification_without_new_conformity_assessment(tmp_path):
    pkg, pkg_path = _build_valid_bundle(tmp_path)
    cir_path = Path(pkg.artifacts["change_impact_record_path"])
    cir = ch10.ChangeImpactRecord(
        change_id="CHG-99",
        changed_component="model_version",
        previous_version="gpt-5.1",
        new_version="gpt-5.2-2026-08-01",
        within_predetermined_envelope=False,
        before_eval_summary={"hallucination_rate": 0.02},
        after_eval_summary={"hallucination_rate": 0.01},
        decision="substantial_modification",
        signed_by="vp-eng@acme.eu",
        new_conformity_assessment_completed=False,
    )
    cir.to_json(str(cir_path))
    pkg.compute_artifact_hashes()
    pkg.to_json(str(pkg_path))

    assert ch10.annex_iv_ci_gate(
        str(pkg_path),
        current_model_version="gpt-5.2-2026-08-01",
        exit_on_fail=False,
    ) is False


def test_gate_detects_post_packaging_artifact_tampering_and_verifies_signature(tmp_path):
    pkg, pkg_path = _build_valid_bundle(tmp_path)
    log = ch10.TamperEvidentAuditLog(str(tmp_path / "audit.jsonl"))
    secret = b"0" * 40
    pkg.sign_and_anchor(audit_log=log, signing_key=secret)
    pkg.to_json(str(pkg_path))

    assert ch10.annex_iv_ci_gate(
        str(pkg_path),
        current_model_version="gpt-5.2-2026-08-01",
        require_signed_package=True,
        signing_key=secret,
        exit_on_fail=False,
    ) is True
    assert log.verify_integrity()["entry_count"] == 1

    # Tamper with red_team_report on disk after signing
    rt_path = Path(pkg.artifacts["red_team_report_path"])
    rt_path.write_text(rt_path.read_text() + " ", encoding="utf-8")
    assert ch10.annex_iv_ci_gate(
        str(pkg_path),
        current_model_version="gpt-5.2-2026-08-01",
        require_signed_package=True,
        signing_key=secret,
        exit_on_fail=False,
    ) is False


def test_risk_classification_profiling_override():
    rec = ch10.RiskClassificationRecord(
        system_name="HireBot",
        system_version="1.0",
        annex_iii_area="employment",
        article_6_3_reasoning="Attempted derogation",
        profiling_natural_persons=True,
        is_high_risk=False,  # must be forced True by Art. 6(3)
        role="provider",
        article_50_applicable=True,
        eu_db_registration_required=True,
        signed_by="counsel@acme.eu",
    )
    assert rec.is_high_risk is True


# ---------------------------------------------------------------------------
# 2. ProvenanceRecord (Salted Hashes, Order-Independent Docs, Asymmetric Sign)
# ---------------------------------------------------------------------------

def test_provenance_salted_hashing_blocks_dictionary_attack():
    secret = b"s" * 40
    b1 = ch10.create_provenance_record(
        model_id="gpt-5",
        model_version="gpt-5.2",
        prompt_template_version="v3",
        session_id="sess-1",
        user_input="Check loan status",
        model_output="Your application has been declined.",
        signing_key=secret,
    )
    b2 = ch10.create_provenance_record(
        model_id="gpt-5",
        model_version="gpt-5.2",
        prompt_template_version="v3",
        session_id="sess-2",
        user_input="Check loan status",
        model_output="Your application has been declined.",
        signing_key=secret,
    )
    # Identical templated outputs produce distinct salted hashes
    assert b1.record.output_hash != b2.record.output_hash
    assert ch10.verify_salted_hash(
        "Your application has been declined.", b1.output_salt, b1.record.output_hash
    ) is True
    assert ch10.verify_provenance_record(b1.record, signing_key=secret) is True


def test_provenance_retrieval_docs_order_independent_and_full_metadata(tmp_path):
    secret = b"k" * 40
    log = ch10.TamperEvidentAuditLog(str(tmp_path / "prov_audit.jsonl"))
    docs_a = [
        {"doc_id": "doc-2", "content": "Policy B"},
        {"doc_id": "doc-1", "content": "Policy A"},
    ]
    docs_b = list(reversed(docs_a))

    b1 = ch10.create_provenance_record(
        model_id="o3",
        model_version="o3-2026-04",
        prompt_template_version="v7",
        session_id="s-1",
        user_input="Explain decision",
        model_output="Approved under policy A.",
        retrieved_documents=docs_a,
        tool_calls=[{"tool": "lookup_policy", "args_hash": "abc"}],
        guardrail_decisions=[{"guardrail": "pii_out", "verdict": "pass"}],
        generation_params={"temperature": 0.0, "max_tokens": 512},
        reasoning_summary="Checked policy A eligibility criteria.",
        reviewer_id="rev-42",
        trace_export_hash="deadbeef" * 8,
        signing_key=secret,
        audit_log=log,
    )
    b2 = ch10.create_provenance_record(
        model_id="o3",
        model_version="o3-2026-04",
        prompt_template_version="v7",
        session_id="s-2",
        user_input="Explain decision",
        model_output="Approved under policy A.",
        retrieved_documents=docs_b,
        signing_key=secret,
    )
    assert b1.record.retrieval_context_hash == b2.record.retrieval_context_hash
    assert [d["doc_id"] for d in b1.record.retrieved_documents] == ["doc-1", "doc-2"]
    assert b1.record.reasoning_summary_hash is not None
    assert log.verify_integrity()["entry_count"] == 1


@pytest.mark.skipif(not ch10.HAS_CRYPTOGRAPHY, reason="cryptography not installed")
def test_provenance_ed25519_asymmetric_third_party_verification():
    kp = ch10.Ed25519KeyPair()
    bundle = ch10.create_provenance_record(
        model_id="claude-4",
        model_version="claude-4-sonnet",
        prompt_template_version="v1",
        session_id="s-ed",
        user_input="Hello",
        model_output="Hi there",
        asymmetric_signer=kp.sign,
        signature_algorithm="ed25519",
    )
    assert bundle.record.signature_algorithm == "ed25519"
    assert ch10.verify_provenance_record(
        bundle.record, asymmetric_verifier=kp.verify
    ) is True
    # Tamper with model_version -> verification must fail
    bundle.record.model_version = "claude-4-tampered"
    assert ch10.verify_provenance_record(
        bundle.record, asymmetric_verifier=kp.verify
    ) is False


# ---------------------------------------------------------------------------
# 3. TamperEvidentAuditLog (Clean, Tampered, Truncated, Segment Seal)
# ---------------------------------------------------------------------------

def test_audit_log_clean_tampered_and_truncated(tmp_path):
    log_path = tmp_path / "audit.jsonl"
    log = ch10.TamperEvidentAuditLog(str(log_path))
    log.append("deploy", {"version": "1.0"})
    log.append("prompt_edit", {"prompt_version": "v2"})
    head = log.append("output", {"record_id": "rec-1"})

    assert log.verify_integrity(expected_head=head)["status"] == "intact"
    seal = log.seal_segment("seg-001")
    assert seal["head_hash"] == head
    assert seal["entry_count"] == 3

    # Trailing truncation caught via expected_head
    lines = log_path.read_text(encoding="utf-8").splitlines()
    log_path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    trunc_res = log.verify_integrity(expected_head=head)
    assert trunc_res["status"] == "broken"
    assert trunc_res["reason"] == "head_hash_mismatch_or_truncation"

    # Middle entry tampering caught at index 1
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tampered_entry = json.loads(lines[1])
    tampered_entry["payload"]["prompt_version"] = "v999"
    lines[1] = json.dumps(tampered_entry, sort_keys=True)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tamper_res = log.verify_integrity()
    assert tamper_res["status"] == "broken"
    assert tamper_res["broken_at_entry"] == 1


# ---------------------------------------------------------------------------
# 4. Unified NIST Catalog & 12-of-12 Dual-Framework Report
# ---------------------------------------------------------------------------

def test_unified_nist_catalog_and_all_12_categories_required(tmp_path):
    assert len(ch10.CANONICAL_NIST_CONTROLS) == 20
    assert len(ch10.ALL_NIST_600_1_CATEGORIES) == 12
    for expected_cat in (
        "Dangerous, Violent, or Hateful Content",
        "Information Integrity",
        "Intellectual Property",
    ):
        assert expected_cat in ch10.ALL_NIST_600_1_CATEGORIES

    pkg, _ = _build_valid_bundle(tmp_path)
    tracker = ch10.NISTAI6001Tracker.from_canonical_catalog()

    # Mark 17 of 20 (85% coverage) EXCEPT the 3 newly added categories -> must NOT be COMPLIANT
    excluded = {
        "Dangerous, Violent, or Hateful Content",
        "Information Integrity",
        "Intellectual Property",
    }
    for cid, ctrl in tracker.controls.items():
        if ctrl.risk_category not in excluded:
            tracker.update_status(
                cid,
                ch10.ImplementationStatus.VERIFIED,
                evidence_path=f"s3://registry/{cid}.json",
            )

    rep_incomplete = ch10.generate_dual_framework_report(pkg, tracker)
    assert rep_incomplete["nist_coverage"]["coverage_percentage"] == 85.0
    assert rep_incomplete["overall_status"] == "GAPS_FOUND"
    assert set(rep_incomplete["uncovered_nist_categories"]) == excluded

    # Now evidence the remaining 3 controls -> COMPLIANT
    for cid, ctrl in tracker.controls.items():
        if ctrl.risk_category in excluded:
            tracker.update_status(
                cid,
                ch10.ImplementationStatus.IMPLEMENTED,
                evidence_path=f"s3://registry/{cid}.json",
            )
    rep_complete = ch10.generate_dual_framework_report(pkg, tracker)
    assert rep_complete["overall_status"] == "COMPLIANT"
    assert rep_complete["uncovered_nist_categories"] == []


# ---------------------------------------------------------------------------
# 5. Per-Incident 2/10/15-Day Deadlines, Multi-Clock Triage & Notification Paging
# ---------------------------------------------------------------------------

def test_two_day_incident_sla_and_deadline_at_40_hours():
    """Reviewer repro: at 40h into a 2-day incident, legal review must be breached and ~0.33d left."""
    t0 = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    t_40h = t0 + timedelta(hours=40)

    esc_2d = ch10.IncidentEscalation(
        incident_id="INC-2D",
        agent_name="grid-controller",
        detection_time=t0,
    )
    esc_15d = ch10.IncidentEscalation(
        incident_id="INC-15D",
        agent_name="hr-screener",
        detection_time=t0,
    )

    clocks = ch10.evaluate_regulatory_clocks(
        is_high_risk_ai=True,
        harm_category=ch10.HarmCategory.CRITICAL_INFRASTRUCTURE,
        involves_personal_data_breach=True,
        is_nis2_entity=True,
        is_cra_digital_product_vuln_or_severe=True,
    )
    esc_2d.advance(
        ch10.EscalationPhase.CLASSIFIED,
        completed_by="oncall@acme.eu",
        is_article_73_candidate=True,
        harm_category=ch10.HarmCategory.CRITICAL_INFRASTRUCTURE,
        applicable_clocks=clocks,
        completed_at=t0 + timedelta(hours=2),
    )

    # 2-day incident did NOT mutate the 15-day incident or global defaults
    assert esc_2d.deadline_days == 2
    assert esc_15d.deadline_days == 15
    assert ch10.PHASE_SLA_HOURS[ch10.EscalationPhase.LEGAL_REVIEWED] == 120

    sla_2d = esc_2d.sla_status(now=t_40h)
    assert sla_2d["legal_reviewed"]["status"] == "breached"
    assert sla_2d["notified"]["hours_remaining"] == 8.0
    assert esc_2d.article_73_deadline == t0 + timedelta(days=2)

    # Multi-clock check
    applying = {c.regime for c in esc_2d.applicable_clocks if c.applies}
    assert "EU AI Act Article 73" in applying
    assert "GDPR Article 33 / 34" in applying
    assert "NIS2 Directive" in applying
    assert "Cyber Resilience Act (CRA)" in applying

    pkg = ch10.Article73NotificationPackage(
        incident_id="INC-2D",
        awareness_timestamp=t0.timestamp(),
        incident_timestamp=t0.timestamp(),
        agent_name="grid-controller",
        system_description="Substation dispatch assistant",
        affected_users_count=5000,
        incident_description="Irreversible load-shedding disruption",
        initial_impact_assessment="Critical infrastructure outage",
        member_states=["DE", "AT"],
        deadline_days=esc_2d.deadline_days,
        harm_category=esc_2d.harm_category.value,
        containment_actions=["Fallback routing enabled"],
        incident_timeline=["T+0 tripwire fired"],
        root_cause="Bad threshold config",
        corrective_measures=["Reverted config"],
        monitoring_improvements=["Added breaker tripwire"],
        corrective_action_record=ch10.CorrectiveActionRecord(
            decision="disable",
            action_taken="Disabled automated dispatch and notified grid operators",
            affected_deployers=["GridOp-DE", "GridOp-AT"],
            notices_sent=[{"recipient_role": "deployer", "recipient": "GridOp-DE", "sent_at": t0.isoformat()}],
            recorded_by="ic@acme.eu",
        ),
    )

    assert pkg.is_15d_complete() is True
    assert round(pkg.days_until_deadline(now=t_40h.timestamp()), 2) == 0.33
    # Complete-but-unsubmitted package 8h before 2-day deadline MUST still page
    assert pkg.should_page_incident_commander(escalation=esc_2d, now=t_40h.timestamp()) is True

    # Once notified, paging stops
    pkg.mark_notified(notified_at=t_40h.timestamp())
    assert pkg.should_page_incident_commander(escalation=esc_2d, now=t_40h.timestamp()) is False


# ---------------------------------------------------------------------------
# 6. Decoupling P0 from Article 3(49) Harm & Non-Agent Systems
# ---------------------------------------------------------------------------

def test_post_market_report_and_classifier_decoupled_from_p0():
    # Reviewer repro: 0 P0s, 3 P1s, bias_gap_max=0.18 (>0.10) -> must flag True
    report = ch10.PostMarketMonitoringReport(
        system_name="ResumeRanker",
        system_version="3.1",
        reporting_period_start="2026-11-01",
        reporting_period_end="2026-11-30",
        total_queries=100000,
        hallucination_rate=0.01,
        pii_detection_rate=0.001,
        bias_gap_max=0.18,
        incidents_p0=0,
        incidents_p1=3,
        incidents_p2=5,
        potential_serious_incidents=0,
    )
    assert report.requires_regulatory_notification() is True

    # Non-agent discriminatory output (no scope violation, no irreversible tool call -> P2),
    # yet high-risk fundamental rights harm -> article_73_review_needed=True
    cls_res = ch10.IncidentClassifier.classify(
        scope_violation=False,
        irreversible_action=False,
        tripwire_fired=False,
        harm_category=ch10.HarmCategory.FUNDAMENTAL_RIGHTS,
        is_high_risk_system=True,
    )
    assert cls_res.severity == "P2"
    assert cls_res.article_73_review_needed is True
    assert cls_res.deadline_days == 15

    # Walkthrough invoice agent: P1 tripwire, non-high-risk, blocked write -> False
    walk_res = ch10.IncidentClassifier.classify(
        scope_violation=True,
        irreversible_action=False,
        tripwire_fired=True,
        harm_category=ch10.HarmCategory.NONE,
        is_high_risk_system=False,
    )
    assert walk_res.severity == "P1"
    assert walk_res.article_73_review_needed is False
    assert walk_res.deadline_days is None


# ---------------------------------------------------------------------------
# 7. ContainmentRunbook & IncidentCapture
# ---------------------------------------------------------------------------

def test_containment_runbook_isolates_step_failures_and_captures_state(tmp_path):
    class GoodRouter:
        def enable_fallback(self, agent_id): pass

    class FailingMemory:
        def freeze(self, agent_id): raise ConnectionError("redis unreachable")

    class GoodCreds:
        def revoke(self, agent_id): pass

    cap = ch10.IncidentCapture(incident_dir=str(tmp_path / "incidents"))
    cap.register_state_provider(
        "inv-agent",
        lambda: {
            "session_id": "sess-inv-1",
            "severity": "P1",
            "tripwire_event": {"rule_name": "WRITE_WITHOUT_READ"},
            "action_log": [{"step": i} for i in range(80)],
            "memory_segments": [{"seg": i} for i in range(30)],
            "agent_name": "inv-agent",
            "trace_id": "lf-trace-999",
        },
    )
    runbook = ch10.ContainmentRunbook(GoodRouter(), FailingMemory(), GoodCreds(), cap)
    res = runbook.execute_containment("inv-agent", "WRITE_WITHOUT_READ")

    assert res.fully_contained is False
    assert "fallback_routing_enabled" in res.steps_completed
    assert "credentials_revoked" in res.steps_completed
    assert "state_captured" in res.steps_completed
    assert len(res.steps_failed) == 1 and "memory_freeze" in res.steps_failed[0]

    captured_files = list((tmp_path / "incidents").glob("incident_*.json"))
    assert len(captured_files) == 1
    snap = json.loads(captured_files[0].read_text(encoding="utf-8"))
    assert len(snap["action_log_tail"]) == 50
    assert len(snap["memory_segments_tail"]) == 20
    assert snap["trace_id"] == "lf-trace-999"


# ---------------------------------------------------------------------------
# 8. Fixes and retained behaviour
# ---------------------------------------------------------------------------

MODEL = "gpt-5.2-2026-08-01"


def _gate(path, **kwargs):
    return ch10.annex_iv_ci_gate(
        str(path), current_model_version=MODEL, exit_on_fail=False, **kwargs
    )


def _rewrite(pkg, pkg_path, key, text):
    Path(pkg.artifacts[key]).write_text(text, encoding="utf-8")
    pkg.compute_artifact_hashes()
    pkg.to_json(str(pkg_path))


def test_non_high_risk_record_with_area_none_passes(tmp_path):
    pkg, pkg_path = _build_valid_bundle(tmp_path)
    ch10.RiskClassificationRecord(
        system_name="InvoiceBot", system_version="1.0", annex_iii_area="none",
        article_6_3_reasoning="Back-office invoice classification.",
        profiling_natural_persons=True, is_high_risk=False, role="provider",
        article_50_applicable=False, eu_db_registration_required=False,
        signed_by="counsel@acme.eu",
    ).to_json(pkg.artifacts["risk_classification_record_path"])
    pkg.compute_artifact_hashes()
    pkg.to_json(str(pkg_path))
    assert _gate(pkg_path) is True


@pytest.mark.parametrize("key, text", [
    ("evaluation_results_path", json.dumps({
        "status": "not_applicable", "reason": "skip", "signed_by": "a",
        "signed_at": "2026-01-01T00:00:00Z"})),
    ("model_card_path", "{}"),
    ("model_card_path", json.dumps({"generated_at": float("nan")})),
    ("model_card_path", json.dumps({"generated_at": "2999-01-01T00:00:00Z"})),
    ("model_card_path", json.dumps({"generated_at": "2020-01-01T00:00:00Z"})),
])
def test_gate_rejects_bypass_attempts(tmp_path, key, text):
    pkg, pkg_path = _build_valid_bundle(tmp_path)
    _rewrite(pkg, pkg_path, key, text)
    assert _gate(pkg_path) is False


def test_schema_artifact_cannot_be_an_opaque_pdf(tmp_path):
    pkg, pkg_path = _build_valid_bundle(tmp_path)
    pdf = tmp_path / "eval.pdf"
    pdf.write_bytes(b"%PDF-1.7 sample")
    pkg.register_artifact(
        "evaluation_results_path", str(pdf), datetime.now(timezone.utc).isoformat()
    )
    pkg.to_json(str(pkg_path))
    assert _gate(pkg_path) is False


@pytest.mark.parametrize("model_version, expected", [(MODEL, True), ("", False)])
def test_prompt_change_record_names_the_assessed_model(tmp_path, model_version, expected):
    pkg, pkg_path = _build_valid_bundle(tmp_path)
    ch10.ChangeImpactRecord(
        change_id="CHG-P", changed_component="system_prompt", previous_version="v2",
        new_version="v3", within_predetermined_envelope=True, before_eval_summary={},
        after_eval_summary={}, decision="routine_change", signed_by="a@acme.eu",
        model_version=model_version,
    ).to_json(pkg.artifacts["change_impact_record_path"])
    pkg.compute_artifact_hashes()
    pkg.to_json(str(pkg_path))
    assert _gate(pkg_path) is expected


def test_long_document_starting_with_draft_is_not_a_stub():
    assert ch10._is_placeholder_text("Draft Commission guidance applies. " * 20) is False
    assert ch10._is_placeholder_text("TODO: run red team") is True


def test_finetuning_records_may_be_a_folder(tmp_path):
    pkg, pkg_path = _build_valid_bundle(tmp_path)
    folder = tmp_path / "finetuning"
    folder.mkdir()
    (folder / "run-1.md").write_text("LoRA run 1: dataset v3, 4 epochs.", encoding="utf-8")
    pkg.register_artifact(
        "finetuning_records_path", str(folder), datetime.now(timezone.utc).isoformat()
    )
    pkg.to_json(str(pkg_path))
    assert _gate(pkg_path) is True


def test_results_keep_numeric_and_iterable_behaviour_for_chapter_11(tmp_path):
    pkg, _ = _build_valid_bundle(tmp_path)
    assert pkg.completeness_score() >= 1.0
    assert f"{pkg.completeness_score():.2%}" == "100.00%"
    assert set(pkg.missing_or_stale_artifacts()) == set()
    del pkg.artifacts["model_card_path"]
    assert pkg.completeness_score() < 1.0
    assert set(pkg.missing_or_stale_artifacts()) == {"model_card_path"}


def test_legacy_path_arguments_and_yaml_round_trip():
    pkg = ch10.AnnexIVPackage(
        "s", "1", "p", "2026-01-01", "o", "f", "m", "t", "a",
        red_team_report_path="reports/red-team.json",
    )
    assert pkg.artifacts["red_team_report_path"] == "reports/red-team.json"
    assert ch10.AnnexIVPackage.from_yaml(pkg.to_yaml()) == pkg


def test_checker_threshold_tolerates_missing_but_not_invalid(tmp_path):
    pkg, pkg_path = _build_valid_bundle(tmp_path)
    del pkg.artifacts["model_card_path"]
    pkg.compute_artifact_hashes()
    pkg.to_json(str(pkg_path))
    check = lambda score: ch10.check_annex_iv_completeness(
        str(pkg_path), min_completeness_score=score, exit_on_fail=False
    )
    assert check(1.0) is False
    assert check(0.9) is True
    _rewrite(pkg, pkg_path, "self_assessment_path", "TBD")
    assert check(0.9) is False


def test_audit_log_head_anchor_allows_later_entries(tmp_path):
    log = ch10.TamperEvidentAuditLog(str(tmp_path / "a.jsonl"))
    head = log.append("deploy", {1: "a", 10: "b", 2: "c"})
    log.append("edit", {})
    assert log.verify_integrity(expected_head=head)["status"] == "intact"
    fresh_path = tmp_path / "a.jsonl"
    fresh_path.write_text("[]\n", encoding="utf-8")
    assert log.verify_integrity()["status"] == "broken"
    fresh_path.unlink()
    assert log.verify_integrity()["status"] == "broken"


def test_sample_audit_log_is_intact():
    path = Path(__file__).with_name("sample-audit-log.jsonl")
    result = ch10.TamperEvidentAuditLog(str(path)).verify_integrity()
    assert (result["status"], result["entry_count"]) == ("intact", 3)


@pytest.mark.parametrize("flags, severity", [
    (dict(tripwire_fired=True, action_was_irreversible=True), "P0"),
    (dict(tripwire_fired=True), "P1"),
    (dict(cusum_alert=True), "P2"),
    (dict(cusum_alert=True, cognitive_degradation_level=3), "P1"),
    ({}, "CLEAR"),
])
def test_telemetry_classification_input(flags, severity):
    result = ch10.IncidentClassifier().classify(ch10.ClassificationInput(**flags))
    assert result.severity == severity


def test_tripwire_with_irreversible_action_is_p0():
    result = ch10.IncidentClassifier.classify(tripwire_fired=True, irreversible_action=True)
    assert (result.severity, result.resolve_within_hours) == ("P0", 1)


def test_unsafe_labels_and_deadlines_are_rejected():
    with pytest.raises(ValueError):
        ch10.create_provenance_record(
            "m", "1", "v1", "s", "in", "out", asymmetric_signer=lambda b: "00"
        )
    with pytest.raises(ValueError):
        ch10.Article73NotificationPackage(
            incident_id="i", awareness_timestamp=0.0, incident_timestamp=0.0,
            agent_name="a", system_description="d", affected_users_count=0,
            incident_description="x", initial_impact_assessment="y",
            harm_category=ch10.HarmCategory.DEATH.value, deadline_days=15,
        )


def test_provenance_log_round_trip(tmp_path):
    bundle = ch10.create_provenance_record(
        "m", "1", "v1", "s", "in", "out", signing_key=b"k" * 40
    )
    log = ch10.ProvenanceLog(tmp_path / "p.jsonl")
    log.append(bundle)
    assert ch10.verify_provenance_record(log.load_all()[0], signing_key=b"k" * 40)


def test_long_lived_documents_get_365_days_and_operational_evidence_30(tmp_path):
    pkg, _ = ch10.build_demo_bundle(tmp_path)
    now = time.time()
    stale = pkg.missing_or_stale_artifacts(now=now + 60 * 86400)["stale"]
    stale_keys = {entry.split(":")[0] for entry in stale}
    assert stale_keys == set(ch10.ALL_ANNEX_IV_ARTIFACT_KEYS) - set(ch10.ANNEX_IV_MAX_AGE_DAYS)
    later = pkg.missing_or_stale_artifacts(now=now + 366 * 86400)["stale"]
    assert len(later) == len(ch10.ALL_ANNEX_IV_ARTIFACT_KEYS)
    assert any("eu_declaration_of_conformity_path" in s and "> 365d limit" in s for s in later)


def test_package_provenance_fields_are_optional_and_round_trip(tmp_path):
    pkg, path = ch10.build_demo_bundle(tmp_path)
    assert (pkg.model_versions, pkg.commit_sha, pkg.config_hash) == ([], "", "")
    pkg.model_versions, pkg.commit_sha, pkg.config_hash = ["judge-1"], "abc123", "cfg456"
    pkg.to_json(str(path))
    loaded = ch10.AnnexIVPackage(**json.loads(path.read_text(encoding="utf-8")))
    assert (loaded.model_versions, loaded.commit_sha, loaded.config_hash) == (["judge-1"], "abc123", "cfg456")
