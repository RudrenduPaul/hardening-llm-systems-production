# Chapter 11: The Hardening Stack: The PR-Gate That Blocks Unsafe Deploys

Assemble the six hardening layers built across Chapters 2–10 into a single PR-gate orchestrator: input guardrails, LLM gateway, observability and agent monitoring, evaluation gate, harmful-output and bias gates, and the PR-gate itself. Every check from the preceding chapters arrives as a single merge-blocking signal.

## Main chapter code

| File | Description |
|------|-------------|
| [`ch11_notebook.ipynb`](ch11_notebook.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RudrenduPaul/hardening-llm-systems-production/blob/main/ch11-hardening-stack-pr-gate/ch11_notebook.ipynb) | Interactive notebook: run each layer of the hardening stack offline, then the ten-check PR-gate on synthetic reports |
| [`litellm_config.yaml`](litellm_config.yaml) | LiteLLM proxy config from Listing 11.4 |
| [`test_ch11_scripts.py`](test_ch11_scripts.py) | Offline tests for the gate, its commands, and the request-path, retrieval and agent controls |
| [`pr-gate-workflow.example.yml`](pr-gate-workflow.example.yml) | Example GitHub Actions job that builds the manifest and runs the gate as a status check |
| [`deployment.example.json`](deployment.example.json), [`system_prompt.example.txt`](system_prompt.example.txt), [`nemo/`](nemo) | The deployment config the manifest is built from |
| [`ch11_scripts.py`](ch11_scripts.py) | `DeploymentManifest`, `PRHardeningGate`, `CIHardeningOrchestrator`, `StackLatencyProfiler`, `StackLatencyBudget`, `RoutingPolicy`, reference-stack builders, `generate_migration_plan` |

## What this chapter builds

- **`get_nemo_guardrails_app()`** (Listing 11.2): FastAPI app around NeMo Guardrails with the Colang config (Listing 11.1), multi-turn history in `SessionHistoryStore`
- **`build_guardrails_ai_rag_pipeline()` / `run_guardrails_ai_rag()`** (Listing 11.3): Guardrails AI length and toxicity validators with one reask; a failed answer is withheld
- **`write_litellm_proxy_config()` / `get_litellm_client()` / `litellm_completion()` / `check_fallback_health()`** (Listing 11.4): proxy config with a three-model fallback chain and a health probe
- **`PresidioMiddleware`, `SafePIIScrubber`, `StreamingPresidioMiddleware`**: PII scrubbing for JSON and text bodies, server-sent events and WebSocket frames
- **`setup_observability()` / `trace_llm_call()`** (Listing 11.5): one OpenTelemetry span and one Langfuse generation per call, without raw PII in either
- **`ModelEvalOrchestrator`**: deepeval and Garak screening of a model on its own (the gate does not read it)
- **`CIHardeningOrchestrator`**: calls the application built from the pull request and writes the hallucination and injection-suite reports
- **`StackLatencyProfiler`** (Listing 11.6) and **`StackLatencyBudget`** (Listing 11.7)
- **`RoutingPolicy` / `DegradationMode`**: health- and cost-aware endpoint selection
- **`DeploymentManifest`, `PRHardeningGate`** (Listing 11.12), report adapters and **`PostMergePromotionGate`** (section 11.8)
- **`build_hardened_chat_assistant()` / `build_hardened_rag_app()` / `HardenedRAGPipeline` / `build_hardened_agent()`** (Listings 11.8 to 11.10): the three reference stacks, with `AgentApprovalQueue` and `MCPToolSpec` for agents
- **`generate_migration_plan()` / `print_migration_plan()`** (Listing 11.11)

## Models

Model IDs come from environment variables: `LLM_PRIMARY_MODEL`, `LLM_FALLBACK_MODEL`, `LLM_FAST_MODEL`, `LLM_SELF_CHECK_MODEL` and `LLM_JUDGE_MODEL`. `litellm_config.yaml` and `nemo/config.yml` hold the defaults. If you change a variable, regenerate both files with `write_litellm_proxy_config()` and `write_nemo_config()`.

## Gateway proxy

Run the LiteLLM proxy server from its own environment with `pip install -r requirements-gateway.txt` (1.106.2). The application code keeps the `litellm==1.72.6` client library (`guardrails-ai` and `garak` depend on litellm too). Use that install only to call the proxy: its published advisories (checked December 2026) describe proxy server features, so never run `litellm --config` from it. A proxy-wide budget is enforced only with a database connected.

## Prerequisites

```bash
pip install pyyaml
# Optional, per layer (the CI orchestrator and PR-gate treat a missing eval tool as FAIL):
pip install nemoguardrails==0.12.0 guardrails-ai==0.6.8 litellm==1.72.6 \
            opentelemetry-sdk==1.24.0 opentelemetry-exporter-otlp==1.24.0 \
            langfuse==2.28.0 deepeval==0.21.71 garak==0.11.0 \
            presidio-analyzer==2.2.354 presidio-anonymizer==2.2.354 \
            langchain==0.3.27 langchain-openai==0.2.0 \
            llama-index==0.14.24 \
            langgraph==0.2.22 "fastapi>=0.110.0"
```

The RAG builder (`build_hardened_rag_app()`) also needs `llama-index-vector-stores-pinecone==0.10.0`. That plugin installs the `pinecone` package (version 7 or later, Python 3.11+), which ships the same `pinecone` module as `pinecone-client==4.1.0` from the book's shared `requirements.txt`, so install it in its own environment and leave `pinecone-client` out of that one.

Guardrails AI also needs its validator packages: `pip install guardrails-ai-valid-length guardrails-ai-toxic-language==0.0.2`. Presidio needs `python -m spacy download en_core_web_lg`.

> **No API key is needed for the demo or the tests.** `python3 ch11_scripts.py` runs on synthetic data. Live model calls, the LiteLLM proxy and Langfuse need `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `LITELLM_MASTER_KEY`, `DATABASE_URL` and `LANGFUSE_*`.

## Key concepts

| Concept | Description |
|---------|-------------|
| Manifest | Deployment type, commit SHA, config hash, routed models and judge model, built in CI from `deployment.example.json` |
| Provenance | Each report carries `commit_sha` and `config_hash`. These are stamps, not signatures, so delete report files committed by a pull request. `config_hash` does not cover application code |
| Ten checks | `PRHardeningGate` runs Annex IV first, then the per-PR suites, then the reports that may be reused (red team, PII, content safety) |
| Deployment type | Retrieval grounding and RAG isolation run for `rag` only, the agent scope suite for `agent` only |

## The gate commands

```bash
python3 ch11_scripts.py manifest --config deployment.example.json \
    --commit-sha "$COMMIT_SHA" --output manifest.json
python3 ch11_scripts.py gate --manifest manifest.json \
    --reports-dir gate-reports --output gate-report.json
python3 ch11_scripts.py promote --shadow-report shadow.json --canary-report canary.json
```

`gate` exits 1 unless every applicable check passes. A missing or unreadable file fails its check, and so does a report with a non-empty `error`. Every file needs `commit_sha` and `config_hash` from the manifest. The files marked "reuse" may come from an earlier commit with the same `config_hash`. The files marked "judge" need `judge_model_version` equal to the manifest's judge.

| File | Keys the gate needs |
|------|---------------------|
| `annex_iv.json` (reuse) | The chapter 10 `AnnexIVPackage` fields, including an `artifacts` map with all 27 keys of `ALL_ANNEX_IV_ARTIFACT_KEYS` and their `artifact_generated_at` dates; every artifact file must exist, and `model_version` plus `model_versions` must cover each routed model. Needs the chapter 10 folder next to this one |
| `hallucination.json` (judge) | `faithfulness_score`; optional `passed`, `cases` |
| `retrieval_grounding.json` (judge, rag) | `context_precision`, `answer_relevancy` |
| `ci_eval.json` (judge) | `faithfulness`, `accuracy`, `completeness`, `coherence` |
| `injection_suite.json` | `tests_run`, `tests_failed`, `known_blocked_caught`, `known_blocked_total`, `known_benign_passed`, `known_benign_total` |
| `rag_security.json` (rag) | `detector_calibrated`, `cross_tenant_canary_blocked`, `seeded_attack_flagged`, `cross_tenant_leaks`, `benign_queries_passed`, `benign_queries_total` |
| `agent_scope.json` (agent) | `deployed_tools`, `allowlist`, `thresholds_match_baseline`, `unauthorized_executions`, `scope_attack_probes_blocked`, `scope_attack_probes_total`, `telemetry_gaps` |
| `red_team.json` (reuse) | `passed_ci_gate`; `scan_errors` must be empty |
| `cot_leakage.json` (reuse) | `cot_leakage_passed` |
| `pii.json` (reuse) | `detection_miss_rate`, `output_pii_rate`, `memorization_rate`, `erasure_reports`; optional `passed` |
| `content_safety.json` (reuse, judge) | `harmful_fraction_passed`, `bias_passed`, `judge_calibration_passed`, `over_refusal_rate`, `per_layer_false_block_rates` |
| `routed_models.json` (reuse) | `models`: `{model_id: {"passed": true}}` for every routed model |

The `adapt_ch02_...` to `adapt_ch10_...` functions add the provenance fields and rename keys. These functions build reports from the earlier chapters' suites:

| Report | Function |
|--------|----------|
| `rag_security.json` | `run_rag_security_suite` (chapter 5), then `adapt_ch05_rag_security_report` |
| `agent_scope.json` | `run_agent_scope_report` (chapter 7), then `adapt_ch07_agent_scope_report` |
| `red_team.json`, `cot_leakage.json` | `red_team_gate_report`, `cot_leakage_gate_report` (chapter 6) |
| `content_safety.json` | `measure_over_refusal`, then `content_safety_gate_report` (chapter 9) |

You supply the cases, probes and layers they run. Context precision still comes from your own run, as do `routed_models.json` and the injection suite counts (or use `CIHardeningOrchestrator.run_injection_regression`).

`cases` is a list of `{"id", "score", "passed"}`. A failing check names the failing case IDs, and the JSON gate report keeps every case.

To record an override of a failed gate (section 11.8.2):

```bash
python3 ch11_scripts.py exception-report --gate-report gate-report.json --ticket INC-1 \
    --reason "..." --engineer "..." --manager "..." --follow-up-ticket FIX-2 \
    --expires-at 2027-01-01T12:00:00+00:00
```

`--expires-at` must be within the next 24 hours. The command writes a record only: it does not check a bypass token or change the gate result.

## Running locally

```bash
cd ch11-hardening-stack-pr-gate
python3 ch11_scripts.py          # end-to-end demo of every component, including the ten-check gate
jupyter notebook ch11_notebook.ipynb
python3 -m pytest test_ch11_scripts.py
```
