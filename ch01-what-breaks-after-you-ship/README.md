# Chapter 1: What Breaks After You Ship

Build the **HardeningReport** self-diagnostic scorecard: a 25-question framework that surfaces hardening gaps before they become production incidents.

## Main chapter code

| File | Description |
|------|-------------|
| [`ch01_notebook.ipynb`](ch01_notebook.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RudrenduPaul/hardening-llm-systems-production/blob/main/ch01-what-breaks-after-you-ship/ch01_notebook.ipynb) | Interactive notebook: run the scorecard, visualize vector scores, export to JSON |
| [`ch01_scripts.py`](ch01_scripts.py) | Full implementations of Listings 1.1 to 1.4, plus a command-line interface |
| [`test_ch01_scripts.py`](test_ch01_scripts.py) | 15 offline tests: `python -m pytest test_ch01_scripts.py` |
| [`requirements_ch01.txt`](requirements_ch01.txt) | Dependencies for this chapter only |

## What this chapter builds

- **HardeningReport**: 25-question scorecard across 5 hardening vectors (Hallucination containment, Adversarial hardening, Agentic safety, Data leakage prevention, Compliance readiness: section 1.7)
- **Exposure tiers**: Critical exposure (0-10) / Partial hardening (11-18) / Defensible posture (19-25), the 3-tier scoring from section 1.7.2
- **Prioritized remediation plan**: sorted by vector score, not by vector order
- **JSON export**: machine-readable output for governance dashboards and JIRA ticket generators
- **Score tracking over time**: simulate scorecard runs before launch, after model updates, after incidents
- **scan_llm_stack**: queries NIST NVD API v2 for known CVEs by library name and returns a list of `CVEFinding` sorted with KEV-flagged items first; run `python ch01_scripts.py --scan <requirements file>` (needs `requests`)
- **scan_pip_audit_report**: cross-references a `pip-audit --format json` report against CISA KEV; run `python ch01_scripts.py --audit-report <report.json>` (needs `requests`)
- **tag_incident**: TF-IDF cosine-similarity tagger that maps a production incident description to one of four GenAI failure archetypes
- **classify_incident**: keyword-count classifier identifying which of four GenAI risk properties (non-determinism, open-ended output, emergent behavior, instruction-following) drove a given incident
- **generate_exposure_map**: generates the post-deployment exposure map for a team, flagging coverage gaps, governance gaps, and a compliance single point of failure; run `python ch01_scripts.py --exposure-map rag --ml-engineer Ana --pii` (prints JSON; exit 1 if anything is uncovered)
- **HardeningReadinessReport**: versioned JSON readiness report built directly from a completed `HardeningReport`'s own scores and exposure tier (Listing 1.4, section 1.7.4); saved to dated filenames for CI comparison and Annex IV audit trails; run `python ch01_scripts.py --readiness-report <deployment-id> --answers <answers.json> --output-dir <dir>` (exit 1 on a CRITICAL tier, 2 if no report was saved; `--output-dir` defaults to `reports`)

## Prerequisites

- Python 3.10 or later (the repository's `requirements.txt` targets 3.10 to 3.12)
- The scorecard, exposure map, and readiness report use the standard library only
- `--scan` and `--audit-report` need `requests`; `pip-audit` writes the report: `pip install -r requirements_ch01.txt`
- Optional: the incident tagger needs `pip install "scikit-learn>=1.5.0,<2.0"`; the notebook chart needs `pip install "matplotlib>=3.9.0,<4.0"`

## Key concepts

| Concept | Description |
|---------|-------------|
| Hardening vectors | Five risk domains: Hallucination containment, Adversarial hardening, Agentic safety, Data leakage prevention, Compliance readiness |
| Exposure tier | Aggregate 0-25 score bucketed into three tiers: Critical exposure, Partial hardening, Defensible posture |
| Remediation priority | Re-order gaps by vector score (lowest first) before assigning sprints |

## Scanning dependencies

Two checks, both comparing against CISA's Known Exploited Vulnerabilities (KEV) catalog:

```bash
# By library name (NVD keyword search, so matches can include other products)
python ch01_scripts.py --scan ../requirements.txt

# By installed version (PyPI advisories through pip-audit)
rm -f pip-audit.json
pip-audit -r ../requirements.txt --format json -o pip-audit.json
python ch01_scripts.py --audit-report pip-audit.json
```

A package name that is also an everyday word, such as `requests`, matches many unrelated products, so a `--scan` of the root `requirements.txt` reports KEV entries that do not apply to these libraries. Use `--audit-report` to decide what to patch.

Both exit 0 with no KEV match, 1 with a KEV match, and 2 if the check did not complete (including a report in which `pip-audit` skipped a package). `--scan` reads package names only and warns about `-r`, `-e`, and URL lines, which you need to scan separately. Set `NVD_API_KEY` to raise the NVD limit from 5 to 50 requests per 30 seconds; without it, scanning the root `requirements.txt` takes several minutes.

`pip-audit` itself exits 1 when it finds any advisory. In CI, let that step continue so `--audit-report` can decide, and delete the old report first so a stale file is never read.

## Running locally

```bash
cd ch01-what-breaks-after-you-ship
jupyter notebook ch01_notebook.ipynb
```

The answers file for `--readiness-report` maps question IDs to booleans, for example `{"HC1": true, "HC2": false}`, or vector names to lists of five booleans, for example `{"agentic_safety": [true, true, false, false, true]}`. A file written by `--export` also works. Unanswered questions count as gaps.
