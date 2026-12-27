# Chapter 8: PII, Memorization, and Right-to-Erasure

Build a PII-guarded LLM pipeline using Presidio (originally from Microsoft), a memorization probe that detects training data regurgitation, a dual-output scanner for reasoning-model chain-of-thought leakage, and a GDPR/CCPA right-to-erasure pipeline for vector stores, then wire PII and memorization thresholds into a release-blocking CI gate.

## Main chapter code

| File | Description |
|------|-------------|
| [`ch08_notebook.ipynb`](ch08_notebook.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RudrenduPaul/hardening-llm-systems-production/blob/main/ch08-pii-memorization-right-to-erasure/ch08_notebook.ipynb) | Interactive notebook: scan and redact PII, run the memorization probe, run the dual-output reasoning-trace scanners, exercise the erasure ledger, run the CI gate |
| [`ch08_scripts.py`](ch08_scripts.py) | `build_analyzer` / `analyze_text` (Listing 8.1), `build_anonymizer` / `anonymize_text` (Listing 8.2), `PIIGuardedLLMPipeline` (Listing 8.3), `QuasiIdentifierTracker` (Listing 8.3a), `memorization_probe` (Listing 8.4), `scan_reasoning_model_output` (Listing 8.5), `scan_o3_response` (Listing 8.5a), `CoTFilter` (Listing 8.5b), `execute_right_to_erasure` (Listing 8.6), `pgvector_erasure` / `weaviate_erasure` (Listings 8.7 and 8.8), `ErasureLedger` (Listing 8.9), `PIIGateConfig` / `evaluate_pii_gate` (Listing 8.10) |

## What this chapter builds

- **`build_analyzer` / `analyze_text`** (Listing 8.1): Presidio `AnalyzerEngine` with a custom `PATIENT_ID` pattern recognizer (`MRN-\d{7}`) alongside the listed built-in entity types. Phone numbers, US SSNs, ITINs, passport, driver license and bank account numbers, and IP addresses use a 0.4 score floor; everything else uses 0.7
- **`build_anonymizer` / `anonymize_text`** (Listing 8.2): per-entity-type `OperatorConfig` mapping: typed replacement, or an HMAC-SHA256 pseudonym for `PATIENT_ID` when `PII_HASH_KEY` is set (`<PATIENT_ID>` when it is not)
- **`PIIGuardedLLMPipeline`** (Listing 8.3): wraps any LLM call with Presidio input redaction and output scanning, returning a `PipelineResult` audit trail (`raw_output` is unredacted and left out of its `repr`)
- **`QuasiIdentifierTracker`** (Listing 8.3a): session-level combination scoring for quasi-identifiers; fires `HIGH` risk when 3+ distinct quasi-id types reference the same named entity
- **`memorization_probe`** (Listing 8.4): Carlini-style extraction probe: greedy decoding (temperature=0), `difflib.SequenceMatcher` similarity, best-of-`n_samples` scoring
- **`scan_reasoning_model_output`** (Listing 8.5): dual-output PII scanner for Claude extended-thinking responses; scans both the `thinking` block and the final answer independently
- **`scan_o3_response`** (Listing 8.5a): dual-output PII scanner for OpenAI o3/o4-mini via the responses API; flags PII present in the reasoning summary but not the final output (type, offsets and score only, never the value); `safe_to_log` needs a summary and no PII on either surface
- **`CoTFilter`** (Listing 8.5b): four checks before a trace reaches the user (canary tokens, a phrase pre-filter, listing 6.6's `scan_cot_for_leakage()` against the system prompt, and Presidio); returns the trace only when it is safe, and suppresses it in full otherwise
- **`execute_right_to_erasure`** (Listing 8.6): user-scoped Pinecone vector deletion against a `document_registry` mapping, returning an `ErasureResult` audit record. It does not delete source documents; pass `namespace` if your vectors are in one. A user with no registry entries is reported as not complete
- **`pgvector_erasure` / `weaviate_erasure`** (Listings 8.7 and 8.8): right-to-erasure implementations for pgvector (`DELETE ... WHERE user_id`) and Weaviate (`delete_many` with a property filter, repeated until the count is zero; takes `host`, `port`, `grpc_port`). Zero matches is reported as not complete
- **`ErasureLedger`** (Listing 8.9): JSON-persisted `doc_id -> embedding_ids` ledger implementing the two-phase erasure protocol; re-ingestion adds to the earlier IDs; `execute_erasure()` returns a GDPR Article 5(2) `ErasureReport`
- **`PIIGateConfig` / `evaluate_pii_gate`** (Listing 8.10): CI/CD gate over the PII rate, memorization rate (any probe that repeats PII verbatim blocks the release), Presidio detection miss rate on a labeled set, and erasure completion; returns the `pii_report` that chapter 11 reads; fails when test outputs, probe results or labeled cases are empty; the command line exits with code 1 on failure

## Prerequisites

```bash
pip install presidio-analyzer==2.2.354 presidio-anonymizer==2.2.354 \
            "openai>=1.66.0,<2.0" "anthropic>=0.77.0,<1.0" pinecone-client==4.1.0 \
            psycopg2-binary==2.9.9 weaviate-client==4.5.4
python -m spacy download en_core_web_lg    # required for Presidio NER
```

> **No API keys required for most demos.** `build_analyzer()` / `build_anonymizer()` degrade to `None` and log a warning if `presidio-analyzer` / `presidio-anonymizer` aren't installed. Without them the controls fail closed: `PIIGuardedLLMPipeline.run()` raises, the scanners and `CoTFilter` report unsafe, and `evaluate_pii_gate` fails. `PIIGuardedLLMPipeline` / `memorization_probe` accept any injected client, so the notebook exercises them with a stub client. `scan_reasoning_model_output()` and `scan_o3_response()` instantiate a live `anthropic.Anthropic()` / `openai.OpenAI()` client internally, but the notebook runs those cells against monkeypatched fake clients by default, so no `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` is needed to execute them; swap in a live client to hit the live APIs.

## Key concepts

| Concept | Description |
|---------|-------------|
| Memorization rate | Fraction of probes where the best-of-`n_samples` completion exceeds `similarity_threshold` (default 0.85) similarity to the reference text |
| Quasi-identifier combination | 3+ distinct quasi-identifier types (location, date, employer, occupation, age bracket, etc.) observed about the same named entity within a session |
| PII rate | Fraction of test outputs where `analyze_text()` returns at least one entity at or above its score floor (0.7, or 0.4 for the structured identifiers listed above) (production SLO is typically <2%, `PIIGateConfig.max_pii_rate`) |

## Running locally

```bash
cd ch08-pii-memorization-right-to-erasure
python ch08_scripts.py --demo   # gate demo on synthetic data, always exits 0
python ch08_scripts.py          # no eval data of its own: the gate fails, exit code 1
python -m pytest ch08_scripts.py -v   # runs the pytest test stubs
jupyter notebook ch08_notebook.ipynb
```
