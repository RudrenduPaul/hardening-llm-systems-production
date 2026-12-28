# Chapter 5: RAG and Retrieval Security (The Largest New Attack Surface)

Secure a Retrieval-Augmented Generation pipeline against namespace collision, cross-tenant data leakage, and adversarial poisoning: using per-tenant namespacing, embedding anomaly detection, and CUSUM statistical monitoring of retrieval patterns.

## Main chapter code

| File | Description |
|------|-------------|
| [`ch05_notebook.ipynb`](ch05_notebook.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RudrenduPaul/hardening-llm-systems-production/blob/main/ch05-rag-retrieval-security/ch05_notebook.ipynb) | Interactive notebook: namespace enforcement, embedding anomaly detection, CUSUM monitoring |
| [`ch05_scripts.py`](ch05_scripts.py) | `TenantScopedPineconeClient`, `EmbeddingAnomalyDetector`, `DefenseInDepthRetrievalPipeline`, `CUSUMRetrievalAnomalyDetector`, `CUSUMRetrievalMonitor`, `SanitizingDocumentLoader`, `InjectionPatternDetector` (Haystack) |
| [`ch05_retrieval_security_tests.py`](ch05_retrieval_security_tests.py) | Retrieval security test suite |
| [`ch05_retrieval_baseline.json`](ch05_retrieval_baseline.json) | Release baseline for the score distribution gate (synthetic sample values) |

## Chapter cross-reference

| Chapter | Code in `ch05_scripts.py` | Tests in `ch05_retrieval_security_tests.py` |
|---|---|---|
| Listing 5.1, section 5.3.2 | `TenantScopedPineconeClient`, `query_tenant_documents` | `test_tenant_scoped_client_*`, `test_namespace_differs_across_tenants` |
| Listing 5.2, section 5.3.3 | `PGVECTOR_RLS_SETUP_SQL`, `get_pgvector_connection`, `similarity_search_pgvector` | `test_pgvector_rls_blocks_cross_tenant_rows_without_where_clause` |
| Listing 5.3, section 5.4.2 | `EmbeddingAnomalyDetector` | `test_*embedding*`, `test_uncalibrated_detector_*` |
| Section 5.4.3 | `CUSUMRetrievalAnomalyDetector` | `test_cusum_*` |
| Listing 5.4, section 5.5.2 | `DefenseInDepthRetrievalPipeline`, `secure_retrieve`, `classify_query_intent` | `test_*pipeline*`, `test_injection_queries_are_blocked`, `test_secure_retrieve_*` |
| Sections 5.6.2 and 5.6.4 | `validate_followup_query`, `agentic_retrieve_with_loop_defense` | `test_agentic_*` |
| Listing 5.5, section 5.7.2 | `SanitizingDocumentLoader` (quarantines flagged documents by default) | `test_sanitizing_loader_*` |
| Listing 5.6, section 5.7.3 | `InjectionPatternDetector`, `build_sanitizing_haystack_pipeline` | `test_haystack_*` |
| Listing 5.7, section 5.8.2 | `CUSUMRetrievalMonitor` | `test_cusum_retrieval_monitor_alerts_and_writes_jsonl` |
| Listing 5.8, section 5.9 | `check_score_distribution` | the whole module, `test_score_distribution_*` |

## Prerequisites

```bash
pip install -c ../constraints.txt numpy matplotlib pytest langchain-core beautifulsoup4 haystack-ai trafilatura
```

> **No live Pinecone required**: all notebook demos use an in-memory stub client. For live execution, export `PINECONE_API_KEY` and `OPENAI_API_KEY` in your shell.

## Key concepts

| Concept | Description |
|---------|-------------|
| Tenant namespace | Cryptographically derived index partition; namespace leakage is detectable, not just policy-blocked |
| CUSUM | Cumulative sum control chart for sequential anomaly detection on score time series |

## Score distribution gate

The suite cannot produce your retrieval scores. For each canonical query, save the top-1 document and its cosine similarity as a JSON list:

```json
[{"query_id": "q01", "top1_doc_id": "tenant-a:doc-01", "top1_score": 0.78}]
```

The gate fails on a changed top-1 document, a per-query score move above 0.05, or a mean shift above `2 * baseline_std / sqrt(n)`. The values in `ch05_retrieval_baseline.json` are synthetic: replace them with your own. Then run:

```bash
RETRIEVAL_SCORES_PATH=scores.json RETRIEVAL_GATE_REQUIRED=1 pytest ch05_retrieval_security_tests.py -v
```

Without `RETRIEVAL_SCORES_PATH` the test is reported as skipped. With `RETRIEVAL_GATE_REQUIRED=1` a missing path fails the run.

## PR gate report

`run_rag_security_suite(pipeline, benign_cases, attack_cases, canaries)` in `ch05_scripts.py` counts what chapter 11's gate reads. Pass the result to `adapt_ch05_rag_security_report()` and save it as `rag_security.json`.

## pgvector setup

`PGVECTOR_RLS_SETUP_SQL` forces row-level security and creates the `rag_app` group role. Grant `rag_app` to your application's login. Superusers and `BYPASSRLS` roles still skip the policies.

To run the live isolation test, point it at a disposable database (it inserts rows):

```bash
PGVECTOR_APP_DSN="postgresql://<login-granted-rag_app>@<host>/<db>" pytest ch05_retrieval_security_tests.py -k pgvector -v
```

## Versions

Some listings in the chapter name older pins (`openai==1.30.0`, `langchain-core==0.2.10`). For this folder, install from the repository's `requirements.txt` and `constraints.txt`.

## Running locally

```bash
cd ch05-rag-retrieval-security
jupyter notebook ch05_notebook.ipynb
```
