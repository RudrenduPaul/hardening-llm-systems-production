# Chapter 10: EU AI Act and NIST Engineering Artifacts, Incident Response, and Regulatory Notification

Generate the Annex IV technical documentation required by the EU AI Act for high-risk AI systems, map controls to the NIST AI RMF, and produce a machine-readable compliance artifact that feeds into audit workflows and model registry entries.

## Main chapter code

| File | Description |
|------|-------------|
| [`ch10_notebook.ipynb`](ch10_notebook.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RudrenduPaul/hardening-llm-systems-production/blob/main/ch10-eu-ai-act-nist-engineering-artifacts/ch10_notebook.ipynb) | Interactive notebook: generate Annex IV document, map NIST controls, export compliance package |
| [`ch10_scripts.py`](ch10_scripts.py) | `AnnexIVPackage`, `NISTAI6001Tracker`, `ProvenanceRecord`/`create_provenance_record`, `TamperEvidentAuditLog`, `generate_dual_framework_report` |
| [`sample-audit-log.jsonl`](sample-audit-log.jsonl) | Three-entry hash-chained log for the section 10.10 integrity exercise |

## What this chapter builds

- **AnnexIVPackage** (Listing 10.1): assembles the six engineering-facing Annex IV sections into a structured package; `completeness_score()` checks both field population and that referenced artifact files exist on disk
- **check_annex_iv_completeness()** (Listing 10.2): CI/CD gate that `sys.exit(1)`s a merge or deploy when required fields are missing or referenced artifacts aren't on disk
- **create_provenance_record()** / **ProvenanceRecord** (Listing 10.3): HMAC-SHA256-signed record linking a model output to its model version, prompt template version, and input/output hashes; `verify_provenance_record()` re-derives the signature to detect tampering
- **TamperEvidentAuditLog** (Listing 10.4): append-only, chained-hash audit log; `verify_integrity()` returns `{"status": "broken", "broken_at_entry": N}` pointing at the first tampered entry
- **NistTriageReport** (Listing 10.4b): prioritizes the 20 NIST AI 600-1 actions from section 10.5.1 by cluster; `gap_summary()` is the sprint backlog
- **NISTAI6001Tracker** (Listing 10.5): tracks per-control implementation status and evidence paths; `gap_report()` returns a coverage percentage plus the list of open gaps
- **generate_dual_framework_report()** (Listing 10.6): merges Annex IV completeness and NIST coverage into one report with an `overall_status` field (80% NIST coverage threshold)
- **IncidentEscalation** (Listing 10.7): tracks the standard 15-day EU AI Act Article 73 notification timeline (for the 2-day and 10-day windows, adjust `PHASE_SLA_HOURS`); emits `sla_status()` for monitoring dashboards showing breached, warning, and complete phases
- **Article73NotificationPackage** (Listing 10.8): serializes the 72h and 15-day documentation packages with `is_72h_complete()` and `is_15d_complete()` completeness flags; `days_until_deadline()` drives daily alerting
- **PostMarketMonitoringReport** (Listing 10.9): monthly EU AI Act post-market monitoring report; `requires_regulatory_notification()` flags any P0 incident for legal review
- **ContainmentRunbook** (Listing 10.10): executes Steps 1–4 of the containment playbook (fallback routing, memory freeze, credential revocation, state snapshot) with independent `try/except` per step; produces a `fully_contained` flag without aborting on partial failure
- **IncidentCapture** (Listing 10.11): automated P0/P1 state capture tool; packages session logs, tripwire event, action log tail, and memory snapshot into a single JSON artifact using only the Python standard library
- **annex_iv_ci_gate()** (Listing 10.12): merge-blocking CI/CD signal #10; checks Annex IV package completeness, model-version match, and artifact freshness
- **IncidentClassifier** (described in section 10.8.2; not yet assigned a listing number in the manuscript): classifies incidents as P0/P1/P2 using chapter 7 telemetry fields (`tripwire_fired`, `cusum_alert`, `cognitive_degradation_level`); starts the Article 73 clock on P0; returns `ClassificationResult` with rationale and SLA target

## Prerequisites

```bash
pip install pyyaml
```

> **No API key required**: this chapter uses only dataclasses, YAML, and cryptographic stdlib modules.

`create_provenance_record()` and `verify_provenance_record()` read `PROVENANCE_SIGNING_KEY` (at least 32 characters) when no `signing_key` argument is passed, and raise if it is unset. The demo and notebook pass a throwaway key explicitly.

## Key concepts

| Concept | Description |
|---------|-------------|
| Annex IV | EU AI Act technical documentation requirement for high-risk AI systems (Article 11) |
| NIST AI RMF | Four-function framework: Govern, Map, Measure, Manage, which maps to concrete engineering controls |
| Provenance log | Immutable, signed record of model versions, prompt changes, and configuration updates |

## Running locally

```bash
cd ch10-eu-ai-act-nist-engineering-artifacts
jupyter notebook ch10_notebook.ipynb
```
