# Chapter 8: PII, Memorization, and Right-to-Erasure

Build a PII-guarded LLM pipeline using Presidio (originally from Microsoft), a memorization probe that detects training data regurgitation, a dual-output scanner for reasoning-model chain-of-thought leakage, and a GDPR/CCPA right-to-erasure pipeline for vector stores, then wire PII and memorization thresholds into a release-blocking CI gate.

## Main chapter code

| File | Description |
|------|-------------|
| [`ch08_notebook.ipynb`](ch08_notebook.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RudrenduPaul/hardening-llm-systems-production/blob/main/ch08-pii-memorization-right-to-erasure/ch08_notebook.ipynb) | Interactive notebook: scan and redact PII, run the memorization probe, run the dual-output reasoning-trace scanners, exercise the erasure ledger, run the CI gate |
| [`ch08_scripts.py`](ch08_scripts.py) | `build_analyzer` / `analyze_text` (Listing 8.1), `build_anonymizer` / `anonymize_text` (Listing 8.2), `PIIGuardedLLMPipeline` (Listing 8.3), `QuasiIdentifierTracker` (Listing 8.4), `memorization_probe` (Listing 8.5), `scan_reasoning_model_output` (Listing 8.6), `scan_o3_response` (Listing 8.7), `CoTFilter` (Listing 8.8), `execute_right_to_erasure` (Listing 8.9), `pgvector_erasure` / `weaviate_erasure` (Listings 8.10 and 8.11), `ErasureLedger` (Listing 8.12), `PIIGateConfig` / `evaluate_pii_gate` (Listing 8.13) |
| [`test_ch08_scripts.py`](test_ch08_scripts.py) | Offline tests with stub analyzers and clients; no spaCy model, API key or running store needed |

## What this chapter builds

- **`build_analyzer` / `analyze_text`** (Listing 8.1): Presidio `AnalyzerEngine` with a custom `PATIENT_ID` pattern recognizer (`MRN-\d{7}`) and optional `extra_recognizers`. `analyze_text()` checks direct identifiers by default; dates and locations are added with `include_quasi_identifiers=True`, and `entities=` replaces the list. Phone numbers, US SSNs, ITINs, passport, driver license and bank account numbers, and IP addresses use a 0.4 score floor; everything else uses 0.7. `normalize_for_scan()` builds a shadow copy that exposes encoded or spaced-out values
- **`build_anonymizer` / `anonymize_text`** (Listing 8.2): per-entity-type `OperatorConfig` mapping: typed replacement, or an HMAC-SHA256 pseudonym for `PATIENT_ID` when `PII_HASH_KEY` is set (`<PATIENT_ID>` when it is not)
- **`PIIGuardedLLMPipeline`** (Listing 8.3): input redaction and output scanning (`run()`), an outbound tool-argument guard (`guard_tool_call()`), an inbound tool-result scan (`scan_tool_result()`), plus `stream_with_pii_holdback()` for streamed replies
- **`QuasiIdentifierTracker`** (Listing 8.4): merges name variants, counts distinct quasi-identifier types per person (alert at 3) and caps replies per person (5 by default); `extract_quasi_identifiers()` adds pattern extractors for age bracket, occupation and employer
- **`memorization_probe`** (Listing 8.5): greedy decoding (temperature=0, or `temperature=None` to omit it) against a held-out `reference_suffix`; flags reproduced PII, or a whole-suffix or 80-character match when the suffix holds no PII
- **`scan_reasoning_model_output`** (Listing 8.6): scans the Claude `thinking` block and the final answer; findings hold type, offsets and score, never the value
- **`scan_o3_response`** (Listing 8.7): the same for OpenAI o3/o4-mini reasoning summaries through the Responses API; `safe_to_log` needs a summary and no PII on either surface
- **`CoTFilter`** (Listing 8.8): canary tokens, a phrase pre-filter, listing 6.6's `scan_cot_for_leakage()` against the system prompt, and Presidio; returns the trace only when it is safe
- **`execute_right_to_erasure`** (Listing 8.9): user-scoped Pinecone vector deletion against a `document_registry`, in batches of 1,000. It does not delete source documents; pass `namespace` if your vectors are in one. A user with no registry entries, or a document with no recorded vector IDs, is reported as not complete
- **`pgvector_erasure` / `weaviate_erasure`** (Listings 8.10 and 8.11): `DELETE ... WHERE user_id` for pgvector, and filtered `delete_many` for Weaviate, repeated until the count is zero (pass `client=` for an authenticated production client). Zero matches is reported as not complete
- **`ErasureLedger`** (Listing 8.12): JSON-persisted `doc_id -> embedding_ids` ledger implementing the two-phase erasure protocol; re-ingestion adds to the earlier IDs; `execute_erasure()` returns an `ErasureReport`
- **`PIIGateConfig` / `evaluate_pii_gate`** (Listing 8.13): CI/CD gate over the PII rate, memorization rate (any probe that repeats PII verbatim blocks the release), Presidio detection miss rate on a labeled set, and erasure completion; returns the `pii_report` that chapter 11 reads; fails when test outputs, probe results or labeled cases are empty; the command line exits with code 1 on failure

## Prerequisites

```bash
pip install presidio-analyzer==2.2.354 presidio-anonymizer==2.2.354 \
            "openai>=1.66.0,<2.0" "anthropic>=0.77.0,<1.0" pinecone-client==4.1.0 \
            psycopg2-binary==2.9.13 weaviate-client==4.23.0
python -m spacy download en_core_web_lg    # required for Presidio NER
```

> **No API keys required for most demos.** `build_analyzer()` / `build_anonymizer()` degrade to `None` and log a warning if `presidio-analyzer` / `presidio-anonymizer` aren't installed. Without them the controls fail closed: `PIIGuardedLLMPipeline.run()` raises, the scanners and `CoTFilter` report unsafe, and `evaluate_pii_gate` fails. `PIIGuardedLLMPipeline` / `memorization_probe` accept any injected client, so the notebook exercises them with a stub client. `scan_reasoning_model_output()` and `scan_o3_response()` build a live `anthropic.Anthropic()` / `openai.OpenAI()` client unless you pass `client=`; the notebook passes fake clients, so no `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` is needed to execute it. `pgvector_erasure()` and `weaviate_erasure()` need a running store to do anything, so the notebook only shows their call shape.

## Key concepts

| Concept | Description |
|---------|-------------|
| Memorization rate | Fraction of probes flagged `likely_memorized`: held-out PII reproduced or, when the suffix holds none, the whole suffix or a run of `min_match_chars` (default 80) characters reproduced |
| Quasi-identifier combination | 3+ distinct quasi-identifier types (location, date, employer, occupation, age bracket, etc.) observed about the same named entity within a session |
| PII rate | Fraction of test outputs where `analyze_text()` returns at least one entity at or above its score floor (0.7, or 0.4 for the structured identifiers listed above) (production SLO is typically <2%, `PIIGateConfig.max_pii_rate`) |

## Running locally

```bash
cd ch08-pii-memorization-right-to-erasure
python ch08_scripts.py --demo   # gate demo on synthetic data, always exits 0
python ch08_scripts.py          # no eval data of its own: the gate fails, exit code 1
python -m pytest ch08_scripts.py test_ch08_scripts.py -v
jupyter notebook ch08_notebook.ipynb
```
