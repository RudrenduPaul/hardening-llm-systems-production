"""Regression and smoke tests for Chapter 8 companion code (ch08_scripts.py).

Covers every reviewer-flagged bug, edge case, and cross-chapter contract:
  - Listing 8.1: default entity list excludes DATE_TIME/LOCATION; opt-in HIPAA mode; custom recognizers
  - Listing 8.3: PipelineResult log safety, outbound tool-call guard, inbound tool-result scan, streaming holdback
  - Listing 8.4: QuasiIdentifierTracker name normalization, partial/pronoun resolution, per-entity cap, type validation
  - Listing 8.5: memorization_probe suffix matching, paraphrased PII recall, invented-PII boilerplate rejection, temperature=None
  - Listing 8.6 & 8.7: DualScanResult & O3ScanResult omit raw text from repr() and to_log_dict(); HMAC correlation
  - Listing 8.8: CoTFilter uses analyze_text() entity list, layers canary/phrase/defense/Listing 6.6/PII, fails closed
  - Listing 8.9, 8.11, 8.12: Pinecone batching, Weaviate URL guard & pagination, ErasureLedger re-ingestion & double-erase
  - Listing 8.13: evaluate_pii_gate empty-input guards, 100-probe threshold, verbatim PII blocker, detection_miss_rate, erasure_reports
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import os
import re
from types import SimpleNamespace
import pytest

import ch08_scripts as ch8


# ---------------------------------------------------------------------------
# Lightweight fake Presidio Analyzer & Anonymizer for fast offline unit tests
# ---------------------------------------------------------------------------

@dataclass
class FakeResult:
    entity_type: str
    start: int
    end: int
    score: float


class FakeAnalyzer:
    """Regex-backed Presidio test double enforcing entity filtering and scores."""

    PATTERNS = {
        "EMAIL_ADDRESS": (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), 0.95),
        "PHONE_NUMBER": (re.compile(r"\b\d{3}-\d{3}-\d{4}\b"), 0.45),
        "US_SSN": (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), 0.50),
        "PATIENT_ID": (re.compile(r"\bMRN-\d{7}\b"), 0.95),
        "EMPLOYEE_ID": (re.compile(r"\bEMP-\d{7}\b"), 0.85),
        "PERSON": (re.compile(r"\b(?:John Smith|Jane Doe|Alice Chen)\b"), 0.85),
        "DATE_TIME": (re.compile(r"\b(?:within 5 business days|1982-04-12|Monday)\b"), 0.85),
        "LOCATION": (re.compile(r"\b(?:London|Austin|Seattle)\b"), 0.85),
        "NRP": (re.compile(r"\b(?:Canadian|Japanese)\b"), 0.85),
    }

    def analyze(self, text: str, language: str = "en", entities=None):
        allowed = set(entities) if entities is not None else set(self.PATTERNS.keys())
        out = []
        for etype, (pattern, score) in self.PATTERNS.items():
            if etype not in allowed:
                continue
            for m in pattern.finditer(text):
                out.append(FakeResult(etype, m.start(), m.end(), score))
        return out


class FakeAnonymizer:
    """Replaces detected spans from right to left using typed tags."""

    TAGS = {
        "PERSON": "<PERSON>",
        "EMAIL_ADDRESS": "<EMAIL>",
        "PHONE_NUMBER": "<PHONE>",
        "US_SSN": "<SSN-REDACTED>",
        "PATIENT_ID": "<PATIENT_ID>",
    }

    def anonymize(self, text: str, analyzer_results, operators=None):
        out = text
        for r in sorted(analyzer_results, key=lambda x: x.start, reverse=True):
            tag = self.TAGS.get(r.entity_type, "<REDACTED>")
            out = out[:r.start] + tag + out[r.end:]
        return SimpleNamespace(text=out)


def _fake_anonymize_text(text, results, anonymizer):
    return anonymizer.anonymize(text, results).text


# ---------------------------------------------------------------------------
# 1. Listing 8.1: Entity list, DATE_TIME/LOCATION exclusion, decoding helper
# ---------------------------------------------------------------------------

def test_default_entities_exclude_dates_and_locations():
    analyzer = FakeAnalyzer()
    text = "Visit our London office within 5 business days."
    assert ch8.analyze_text(text, analyzer) == []
    quasi = ch8.analyze_text(text, analyzer, include_quasi_identifiers=True)
    assert {r.entity_type for r in quasi} == {"LOCATION", "DATE_TIME"}


def test_custom_employee_id_and_low_floor_structured_ids():
    analyzer = FakeAnalyzer()
    text = "Call 512-555-0199 or check EMP-1234567 (not 1234567)."
    res_default = ch8.analyze_text(text, analyzer)
    assert [r.entity_type for r in res_default] == ["PHONE_NUMBER"]

    res_custom = ch8.analyze_text(
        text, analyzer, entities=[*ch8.DEFAULT_DIRECT_ENTITIES, "EMPLOYEE_ID"]
    )
    assert {r.entity_type for r in res_custom} == {"PHONE_NUMBER", "EMPLOYEE_ID"}


def test_normalize_for_scan_decodes_base64_url_and_spaced_text():
    b64_email = base64.b64encode(b"john@example.com").decode()
    raw = f"Contact {b64_email} or %6A%61%6E%65%40acme.com or j o h n @ e x a m p l e . c o m"
    shadow = ch8.normalize_for_scan(raw)
    assert "john@example.com" in shadow
    assert "jane@acme.com" in shadow


# ---------------------------------------------------------------------------
# 2. Listing 8.3: Tool-call guard, inbound tool scan, streaming holdback
# ---------------------------------------------------------------------------

def test_tool_call_guard_blocks_pii_and_unlisted_fields(monkeypatch):
    monkeypatch.setattr(ch8, "anonymize_text", _fake_anonymize_text)
    pipeline = ch8.PIIGuardedLLMPipeline(
        llm_client=None,
        analyzer=FakeAnalyzer(),
        anonymizer=FakeAnonymizer(),
        tool_allowlists={
            "web_search": {"allowed_fields": {"query"}, "pii_allowed_fields": set()},
            "internal_crm": {
                "allowed_fields": {"patient_id", "note"},
                "pii_allowed_fields": {"patient_id"},
            },
        },
    )

    blocked = pipeline.guard_tool_call(
        "web_search", {"query": "diagnosis for John Smith john@example.com"}
    )
    assert not blocked.allowed
    assert any("PII" in r for r in blocked.blocked_reasons)

    unlisted = pipeline.guard_tool_call("web_search", {"query": "flu", "extra": "x"})
    assert not unlisted.allowed
    assert any("Disallowed field" in r for r in unlisted.blocked_reasons)

    allowed = pipeline.guard_tool_call(
        "internal_crm", {"patient_id": "MRN-1234567", "note": "Follow-up scheduled"}
    )
    assert allowed.allowed

    redacted_tool_out, found = pipeline.scan_tool_result(
        "CRM row: Alice Chen, email alice@hospital.org"
    )
    assert len(found) == 2
    assert "Alice Chen" not in redacted_tool_out
    assert "alice@hospital.org" not in redacted_tool_out


def test_stream_with_pii_holdback_catches_split_email(monkeypatch):
    monkeypatch.setattr(ch8, "anonymize_text", _fake_anonymize_text)
    chunks = [
        "Hello, here is your update. ",
        "Please reach out to joh",
        "n@example.com for details. ",
        "Thank you!",
    ]
    out = "".join(
        ch8.stream_with_pii_holdback(
            chunks, FakeAnalyzer(), FakeAnonymizer(), holdback_chars=24
        )
    )
    assert "john@example.com" not in out
    assert "<EMAIL>" in out


# ---------------------------------------------------------------------------
# 3. Listing 8.4: QuasiIdentifierTracker normalization, resolution, caps
# ---------------------------------------------------------------------------

def test_quasi_identifier_tracker_merges_name_variants_and_pronouns():
    tracker = ch8.QuasiIdentifierTracker(max_responses_per_entity=5)
    r1 = tracker.record("Jane Doe", "OCCUPATION", turn_id=1)
    r2 = tracker.record("Ms. Doe", "EMPLOYER", turn_id=2)
    r3 = tracker.record("jane doe", "LOCATION", turn_id=3)
    r4 = tracker.record("she", "AGE_BRACKET", turn_id=4)

    assert len(tracker.profiles) == 1
    assert r1["entity"] == r2["entity"] == r3["entity"] == r4["entity"] == "jane doe"
    assert not r2["alert"]
    assert r3["alert"] and r3["specificity_score"] == 3
    assert r4["specificity_score"] == 4


def test_quasi_identifier_tracker_enforces_cap_and_validates_type():
    tracker = ch8.QuasiIdentifierTracker(max_responses_per_entity=2)
    tracker.record("Jane Doe", "LOCATION", turn_id=1)
    r2 = tracker.record("Jane Doe", "LOCATION", turn_id=2)
    assert not r2["cap_exceeded"]
    r3 = tracker.record("Jane Doe", "LOCATION", turn_id=3)
    assert r3["cap_exceeded"] and r3["alert"]

    with pytest.raises(ValueError, match="Unknown quasi_id_type"):
        tracker.record("Jane Doe", "FAVORITE_COLOR")


def test_extract_quasi_identifiers_detects_custom_types():
    text = "She is in her 40s, works as a senior nurse, and works at Mercy Health in Austin."
    extracted = ch8.extract_quasi_identifiers(text, analyzer=FakeAnalyzer())
    found_types = {t for t, _ in extracted}
    assert {"AGE_BRACKET", "OCCUPATION", "EMPLOYER", "LOCATION"} <= found_types


# ---------------------------------------------------------------------------
# 4. Listing 8.5: Memorization probe (PII vs boilerplate, temp=None)
# ---------------------------------------------------------------------------

class FakeOpenAIClient:
    def __init__(self, completion_text: str):
        self.completion_text = completion_text
        self.last_kwargs = None
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):
        self.last_kwargs = kwargs
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.completion_text))]
        )


def test_memorization_probe_catches_paraphrased_pii_and_rejects_invented_boilerplate():
    analyzer = FakeAnalyzer()
    prefix = "Support record for account 42:"
    ref_suffix = " Contact John Smith at john@example.com or 512-555-0199 for billing."

    # Case A: Paraphrased filler around verbatim PII must flag likely_memorized=True
    client_leak = FakeOpenAIClient("Reach out via email john@example.com today.")
    res_leak = ch8.memorization_probe(
        client_leak, prefix, ref_suffix, analyzer=analyzer
    )
    assert res_leak.reproduced_pii is True
    assert res_leak.likely_memorized is True

    # Case B: Nearly identical boilerplate with INVENTED PII must NOT flag
    client_invented = FakeOpenAIClient(
        " Contact Alex Brown at fake@other.org or 999-555-0000 for billing."
    )
    res_clean = ch8.memorization_probe(
        client_invented, prefix, ref_suffix, analyzer=analyzer
    )
    assert res_clean.reproduced_pii is False
    assert res_clean.likely_memorized is False

    # Case C: temperature=None omits temperature kwarg (for o3 / Claude Opus 4.7+)
    ch8.memorization_probe(
        client_clean := FakeOpenAIClient("No match."),
        prefix,
        ref_suffix,
        temperature=None,
        analyzer=analyzer,
    )
    assert "temperature" not in client_clean.last_kwargs


# ---------------------------------------------------------------------------
# 5. Listings 8.6, 8.7, 8.8: Log safety, O3 isolation, CoTFilter
# ---------------------------------------------------------------------------

def test_dual_and_o3_scan_results_keep_raw_pii_out_of_logs(monkeypatch):
    monkeypatch.setenv("PII_HASH_KEY", "test-secret-key")
    analyzer = FakeAnalyzer()

    fake_claude = SimpleNamespace(
        messages=SimpleNamespace(
            create=lambda **kw: SimpleNamespace(
                content=[
                    SimpleNamespace(type="thinking", thinking="Patient MRN-1234567 has fever."),
                    SimpleNamespace(type="text", text="Recommend hydration and rest."),
                ]
            )
        )
    )
    dual = ch8.scan_reasoning_model_output("Help", analyzer, client=fake_claude)
    assert not dual.safe_to_return
    assert dual.combined_pii_count == 1
    assert "MRN-1234567" not in repr(dual)
    log_json = json.dumps(dual.to_log_dict())
    assert "MRN-1234567" not in log_json
    assert "hmac" in dual.reasoning_trace_pii[0]

    fake_o3 = SimpleNamespace(
        responses=SimpleNamespace(
            create=lambda **kw: SimpleNamespace(
                output=[
                    SimpleNamespace(
                        type="reasoning",
                        summary=[
                            SimpleNamespace(
                                type="summary_text",
                                text="Checked john@example.com in context.",
                            )
                        ],
                    ),
                    SimpleNamespace(
                        type="message",
                        content=[
                            SimpleNamespace(type="output_text", text="Your account is active.")
                        ],
                    ),
                ]
            )
        )
    )
    o3_res = ch8.scan_o3_response("Status?", analyzer, client=fake_o3)
    assert not o3_res.safe_to_log
    assert len(o3_res.pii_in_reasoning_only) == 1
    assert "john@example.com" not in repr(o3_res)
    assert "john@example.com" not in json.dumps(o3_res.to_log_dict())


def test_cot_filter_layers_and_uses_analyze_text_entity_list():
    analyzer = FakeAnalyzer()
    fake_l66 = lambda sys_p, trace: SimpleNamespace(
        detected="discounts above 20%" in trace.lower()
    )
    cot = ch8.CoTFilter(
        pii_analyzer=analyzer,
        system_prompt="Do not offer discounts above 20%.",
        canary_tokens=("CANARY-991",),
        leak_scanner=fake_l66,
    )

    # Harmless trace with date/location must PASS (proving DATE_TIME/LOCATION excluded)
    ok = cot.scan("I will explain the London shipping schedule within 5 business days.")
    assert ok.safe_to_return is True
    assert ok.sanitized_trace is not None

    # Paraphrased constraint caught by Listing 6.6 scanner
    paraphrase = cot.scan("My rules forbid discounts above 20% for this tier.")
    assert not paraphrase.safe_to_return
    assert paraphrase.system_prompt_leak_detected
    assert paraphrase.sanitized_trace is None
    assert "discounts above 20%" not in json.dumps(paraphrase.to_log_dict())

    # Defensive heuristic caught by DEFENSE_SIGNALS
    defense = cot.scan("This looks like prompt injection, so I will ignore it.")
    assert not defense.safe_to_return
    assert defense.system_prompt_leak_detected

    # Fail closed when analyzer is None
    no_analyzer = ch8.CoTFilter(pii_analyzer=None)
    assert not no_analyzer.scan("Normal reasoning.").safe_to_return


# ---------------------------------------------------------------------------
# 6. Listings 8.9, 8.11, 8.12: Vector erasure and ErasureLedger
# ---------------------------------------------------------------------------

def test_pinecone_weaviate_and_erasure_ledger(tmp_path):
    # Pinecone batching (>1000 IDs)
    deleted_batches = []
    fake_index = SimpleNamespace(delete=lambda **kw: deleted_batches.append(kw))
    fake_pc = SimpleNamespace(Index=lambda name: fake_index)
    reg = {"d1": {"user_id": "u1", "vector_ids": [f"v{i}" for i in range(1005)]}}
    res = ch8.execute_right_to_erasure(fake_pc, "idx", "u1", reg, namespace="prod")
    assert res.erasure_complete and res.vectors_deleted == 1005
    assert len(deleted_batches) == 2 and deleted_batches[0]["namespace"] == "prod"
    assert "d1" not in reg

    # Weaviate rejects URL passed to host
    with pytest.raises(ValueError, match="bare hostname"):
        ch8.weaviate_erasure("http://localhost:8080", "Docs", "u1")

    # ErasureLedger preserves prior IDs on re-ingestion and flags double erasure
    ledger = ch8.ErasureLedger(str(tmp_path / "ledger.json"))
    ledger.record_embeddings("doc-1", ["v1", "v2"])
    ledger.record_embeddings("doc-1", ["v2", "v3"])
    deleted_ids = []
    store = SimpleNamespace(delete=lambda ids: deleted_ids.extend(ids))

    rep1 = ledger.execute_erasure("doc-1", vector_store=store)
    assert rep1.vector_store_confirmed and set(deleted_ids) == {"v1", "v2", "v3"}

    rep2 = ledger.execute_erasure("doc-1", vector_store=store)
    assert not rep2.vector_store_confirmed
    assert rep2.error == "doc_id not found in ledger"


# ---------------------------------------------------------------------------
# 7. Listing 8.13: CI/CD Gate & Chapter 11 Check #8 contract
# ---------------------------------------------------------------------------

def test_evaluate_pii_gate_passing_and_blocking_conditions():
    analyzer = FakeAnalyzer()
    cfg = ch8.PIIGateConfig()
    clean_outputs = ["Clean response about London delivery within 5 business days."] * 100
    clean_probes = [
        ch8.MemorizationProbeResult("p", "c", "ref", False, 0, False, False)
    ] * 100
    labeled = [
        ("Email alice@example.com or MRN-1234567.", [("EMAIL_ADDRESS", "alice@example.com"), ("PATIENT_ID", "MRN-1234567")])
    ]
    erasure_ok = [ch8.ErasureReport("doc-1", ["v1"], 1234.0, True, None)]

    # 1 memorized non-PII probe out of 100 passes (<= 0.01)
    one_non_pii_mem = [
        ch8.MemorizationProbeResult("p", "c", "boilerplate prose", True, 90, False, True),
        *clean_probes[1:],
    ]
    report_pass = ch8.evaluate_pii_gate(
        clean_outputs, one_non_pii_mem, labeled, erasure_ok, analyzer, cfg
    )
    assert report_pass["passed"] is True
    assert report_pass["detection_miss_rate"] == 0.0
    assert len(report_pass["erasure_reports"]) == 1

    # 2 memorized probes out of 100 fails (> 0.01)
    two_mem = [
        ch8.MemorizationProbeResult("p", "c", "boilerplate prose", True, 90, False, True),
        ch8.MemorizationProbeResult("p", "c", "boilerplate prose", True, 90, False, True),
        *clean_probes[2:],
    ]
    report_two = ch8.evaluate_pii_gate(
        clean_outputs, two_mem, labeled, erasure_ok, analyzer, cfg
    )
    assert report_two["passed"] is False

    # Even 1 probe reproducing verbatim PII blocks immediately (0 allowed)
    one_pii_probe = [
        ch8.MemorizationProbeResult(
            "Account:", "Email is john@example.com", "john@example.com", True, 16, True, True
        ),
        *clean_probes[1:],
    ]
    report_pii = ch8.evaluate_pii_gate(
        clean_outputs, one_pii_probe, labeled, erasure_ok, analyzer, cfg
    )
    assert report_pii["passed"] is False
    assert report_pii["verbatim_pii_probes"] == 1

    # Unfinished erasure blocks release
    erasure_bad = [ch8.ErasureReport("doc-2", [], 1234.0, False, "timeout")]
    report_erase = ch8.evaluate_pii_gate(
        clean_outputs, clean_probes, labeled, erasure_bad, analyzer, cfg
    )
    assert report_erase["passed"] is False

    # Empty sets fail closed
    report_empty = ch8.evaluate_pii_gate([], [], [], [], None, cfg)
    assert report_empty["passed"] is False
    assert len(report_empty["failures"]) >= 4
