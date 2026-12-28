# Chapter 10: EU AI Act and NIST Engineering Artifacts, Incident Response, and Regulatory Notification

Generate the Annex IV technical documentation required by the EU AI Act for high-risk AI systems, map controls to the NIST AI RMF, and produce a machine-readable compliance artifact that feeds into audit workflows and model registry entries.

## Main chapter code

| File | Description |
|------|-------------|
| [`ch10_notebook.ipynb`](ch10_notebook.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RudrenduPaul/hardening-llm-systems-production/blob/main/ch10-eu-ai-act-nist-engineering-artifacts/ch10_notebook.ipynb) | Executed walkthrough of Listings 10.1 to 10.14 |
| [`ch10_scripts.py`](ch10_scripts.py) | Code behind Listings 10.1 to 10.14; run it directly for an offline demo |
| [`test_ch10_scripts.py`](test_ch10_scripts.py) | pytest regression suite |
| [`sample-audit-log.jsonl`](sample-audit-log.jsonl) | Three-entry hash-chained log for the section 10.10 integrity exercise |

## What this chapter builds

- **ANNEX_IV_ARTIFACT_MAP** and **generate_annex_iv_index()** (Listing 10.1): one inventory of 27 required artifacts in six sections, shared by the package, the checker, and the CI gate. The index reports missing, stale, and invalid files. `RiskClassificationRecord` and `ChangeImpactRecord` write the signed classification and change-impact records
- **AnnexIVPackage** (Listing 10.2): paths, SHA-256 digests, and metadata for the package; `completeness_score()` returns a score, `ready_for_audit`, and the gaps; `sign_and_anchor()` signs the package
- **check_annex_iv_completeness()** (Listing 10.3): standalone checker over the saved package JSON. Invalid content fails at any threshold
- **create_provenance_record()** (Listing 10.4): signed record with salted input and output hashes, sorted document IDs, tool calls, and guardrail decisions. Returns a `ProvenanceBundle` (record plus salts). HMAC by default, Ed25519 or an external KMS/HSM signer optionally
- **TamperEvidentAuditLog** (Listing 10.5): hash-chained log with `verify_integrity(expected_head=...)` and `seal_segment()`. Use a single writer or a sequencer service
- **NistTriageReport** (Listing 10.6) and **NISTAI6001Tracker** (Listing 10.7): both load `CANONICAL_NIST_CONTROLS`, one catalog of 20 controls covering the 12 NIST AI 600-1 risk categories. A control counts only with an evidence path
- **generate_dual_framework_report()** (Listing 10.8): `COMPLIANT` requires a complete Annex IV package, at least 80% control coverage, and all 12 categories covered. An engineering threshold, not a legal determination
- **IncidentEscalation** (Listing 10.9): per-incident 2, 10, or 15 day budgets; `evaluate_regulatory_clocks()` lists overlapping EU reporting clocks
- **Article73NotificationPackage** (Listing 10.10): 72-hour (internal target) and final completeness checks, `CorrectiveActionRecord` for Article 20, and paging until the notification is sent
- **PostMarketMonitoringReport** (Listing 10.11): flags legal review on a potential serious incident or a bias gap above 0.10
- **ContainmentRunbook** (Listing 10.12) with **IncidentClassifier**: four independent containment steps, and two-axis classification (operational P0 to P2, Article 3(49) harm)
- **IncidentCapture** (Listing 10.13): standard-library state snapshot; register a state provider before using it as the runbook's step 4
- **annex_iv_ci_gate()** (Listing 10.14): merge-blocking signal #10. Pass `current_model_version` from the deploy manifest or model registry

## Rules the gate applies

- Every key needs a file and a recorded generation time (`artifact_generated_at`, or `generated_at`, `signed_at`, `date`, or `captured_at` in a JSON file). The oldest recorded time or modification time counts, and the default limit is 30 days for operational evidence such as tests, logs, and metrics.
- Five long-lived documents take 365 days instead (`ANNEX_IV_MAX_AGE_DAYS`): the intended-use policy, risk classification record, third-party audit report, self-assessment, and EU declaration of conformity. Re-issue them after a substantial modification whatever their age. Both limits are engineering defaults from the book, not a legal requirement.
- `AnnexIVPackage` has optional `model_versions`, `commit_sha`, and `config_hash` fields for the chapter 11 gate.
- A signed, dated not-applicable JSON statement (`status`, `reason`, `signed_by`, `signed_at`) is accepted for keys without a schema.
- `evaluation_results_path`, `red_team_report_path`, `risk_classification_record_path`, and `change_impact_record_path` must be JSON objects matching their schemas.
- A change-impact record for a prompt, tool, or intended-use change names the assessed model in `model_version`.

## Prerequisites

Python 3.10 or later. The core code uses the standard library.

```bash
pip install 'pyyaml>=6.0.1,<7.0' 'cryptography>=42.0'   # optional: YAML export, Ed25519
pip install pytest
pytest test_ch10_scripts.py
```

> **No API key required.** `create_provenance_record()`, `sign_and_anchor()`, and signature checks read `PROVENANCE_SIGNING_KEY` (at least 32 characters) when no key is passed, and raise `ValueError` if it is unset or a placeholder. The demo and notebook generate a throwaway key.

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
