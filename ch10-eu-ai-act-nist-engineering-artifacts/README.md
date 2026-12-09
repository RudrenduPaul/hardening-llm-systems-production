# Chapter 10: EU AI Act and NIST Engineering Artifacts, Incident Response, and Regulatory Notification

Generate the Annex IV technical documentation required by the EU AI Act for high-risk AI systems, map controls to the NIST AI RMF, and produce a machine-readable compliance artifact that feeds into audit workflows and model registry entries.

## Main chapter code

| File | Description |
|------|-------------|
| [`ch10_notebook.ipynb`](ch10_notebook.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RudrenduPaul/hardening-llm-systems-production/blob/main/ch10-eu-ai-act-nist-engineering-artifacts/ch10_notebook.ipynb) | Interactive notebook: generate Annex IV document, map NIST controls, export compliance package |
| [`ch10_scripts.py`](ch10_scripts.py) | `AnnexIVPackage`, `NISTAI6001Tracker`, `ProvenanceRecord`/`create_provenance_record`, `TamperEvidentAuditLog`, `generate_dual_framework_report` |
| [`sample-audit-log.jsonl`](sample-audit-log.jsonl) | Three-entry hash-chained log for the section 10.10 integrity exercise |

## What this chapter builds

- **AnnexIVPackage** (Listing 10.1): assembles the book's six-section Annex IV grouping into a structured package; `completeness_score()` checks both field population and that the five referenced artifact files exist on disk and are not empty. The grouping is not Annex IV numbering: sections 1 to 3 serve points 1 to 3, section 4 serves point 5, section 5 serves point 6, and section 6 has no single point
- **check_annex_iv_completeness()** (Listing 10.2): CI/CD gate that `sys.exit(1)`s a merge or deploy when required fields are missing, referenced artifacts aren't on disk, or the completeness score is below the threshold
- **create_provenance_record()** / **ProvenanceRecord** (Listing 10.3): HMAC-SHA256-signed record linking a model output to its model version, prompt template version, and input/output hashes; `verify_provenance_record()` re-derives the signature to detect tampering
- **TamperEvidentAuditLog** (Listing 10.4): append-only, chained-hash audit log; `verify_integrity()` returns `{"status": "broken", "broken_at_entry": N}` pointing at the first tampered entry. Pass a head hash you stored elsewhere as `expected_head` to detect trailing-entry deletion or a rebuilt chain from a fresh process
- **NistTriageReport** (Listing 10.4b): holds your selection of actions informed by NIST AI 600-1 (section 10.5.1); `gap_summary()` is the sprint backlog, ranked by priority and then complexity
- **NISTAI6001Tracker** (Listing 10.5): tracks per-control implementation status and evidence paths; `gap_report()` returns a coverage percentage plus the list of open gaps
- **generate_dual_framework_report()** (Listing 10.6): merges Annex IV completeness and NIST coverage into one report with an `overall_status` field (80% NIST coverage threshold, counting only controls with an evidence path, and at least one such control for every cross-referenced category)
- **IncidentEscalation** (Listing 10.7): tracks the standard 15-day EU AI Act Article 73 notification timeline (for the 2-day and 10-day windows, adjust `PHASE_SLA_HOURS`; the default 120-hour legal review target is later than the 2-day limit); emits `sla_status()` for monitoring dashboards showing breached (including completed late), warning, ok, and complete phases
- **Article73NotificationPackage** (Listing 10.8): serializes the internal 72-hour and 15-day documentation packages (Article 73 sets no 72-hour deadline) with `is_72h_complete()` and `is_15d_complete()` completeness flags; `days_until_deadline()` drives daily alerting for the 15-day limit only
- **PostMarketMonitoringReport** (Listing 10.9): monthly EU AI Act post-market monitoring report; `requires_regulatory_notification()` flags any P0 incident for legal review
- **ContainmentRunbook** (Listing 10.10): executes the four automated runbook steps of section 10.8.1, separate from the on-call procedure in section 10.8.3 (fallback routing, memory freeze, credential revocation, state snapshot) with independent `try/except` per step; produces a `fully_contained` flag without aborting on partial failure
- **IncidentCapture** (Listing 10.11): automated P0/P1 state capture tool; packages the tripwire event, action log tail, and memory snapshot into a single JSON artifact using only the standard library; call `register_state_provider()` before using it as the runbook's state capture
- **annex_iv_ci_gate()** (Listing 10.12): merge-blocking CI/CD signal #10; checks Annex IV package completeness, model-version match (and system version when `current_system_version` is given), and artifact freshness; each artifact needs a recorded generation time (`artifact_generated_at`, or `generated_at` inside a JSON artifact)
- **IncidentClassifier** (described in section 10.8.2; not yet assigned a listing number in the manuscript): classifies incidents as P0/P1/P2 using chapter 7 telemetry fields (`tripwire_fired`, `cusum_alert`, `cognitive_degradation_level`); flags P0 for Article 73 legal review (it does not decide whether the Act applies); returns `ClassificationResult` with rationale and SLA target

## Prerequisites

```bash
pip install 'pyyaml>=6.0.1,<7.0'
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
