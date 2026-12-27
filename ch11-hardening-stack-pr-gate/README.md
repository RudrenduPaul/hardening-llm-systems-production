# Chapter 11: The Hardening Stack: The PR-Gate That Blocks Unsafe Deploys

Assemble the six hardening layers built across Chapters 2–10 into a single PR-gate orchestrator: input guardrails, LLM gateway, observability and agent monitoring, evaluation gate, harmful-output and bias gates, and the PR-gate itself. Every check from the preceding chapters arrives as a single merge-blocking signal.

## Main chapter code

| File | Description |
|------|-------------|
| [`ch11_notebook.ipynb`](ch11_notebook.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RudrenduPaul/hardening-llm-systems-production/blob/main/ch11-hardening-stack-pr-gate/ch11_notebook.ipynb) | Interactive notebook: run each layer of the hardening stack against a demo system, then the full ten-check PR-gate |
| [`litellm_config.yaml`](litellm_config.yaml) | LiteLLM proxy config from Listing 11.4 |
| [`test_ch11_scripts.py`](test_ch11_scripts.py) | Offline tests for the gate, the gate command, the override record, and the request-path controls |
| [`pr-gate-workflow.example.yml`](pr-gate-workflow.example.yml) | Example GitHub Actions job that runs the gate command as a status check |
| [`ch11_scripts.py`](ch11_scripts.py) | `PRHardeningGate`, `CIHardeningOrchestrator`, `StackLatencyProfiler`, `StackLatencyBudget`, `RoutingPolicy`, reference-stack builders, `generate_migration_plan` |

## What this chapter builds

- **`get_nemo_guardrails_app()`** (Listing 11.2): FastAPI app wrapping NeMo Guardrails with the Colang config (Listing 11.1) for jailbreak and off-topic rails
- **`build_guardrails_ai_rag_pipeline()` / `run_guardrails_ai_rag()`** (Listing 11.3): Guardrails AI validator pipeline that enforces a JSON schema and re-asks on toxic or malformed RAG output
- **`write_litellm_proxy_config()` / `get_litellm_client()` / `litellm_completion()`** (Listing 11.4): LiteLLM proxy config and client with latency-based routing and fallback across three models
- **`PresidioMiddleware`**: ASGI middleware that scrubs PII from request and response bodies using Presidio (originally from Microsoft) before they reach the LLM or the client
- **`setup_observability()` / `trace_llm_call()`** (Listing 11.5): OpenTelemetry span + Langfuse generation wiring for every LLM call
- **`CIHardeningOrchestrator`**: runs the deepeval suite and a Garak adversarial probe run, writes a combined `ci-hardening-report.json`
- **`StackLatencyProfiler`** (Listing 11.6): per-layer P50/P99 latency measurement across the six request-path layers
- **`StackLatencyBudget`** (Listing 11.7): allocates a total P99 budget across layers and reports `ok` / `warning` / `over_budget` status per layer (section 11.6.1)
- **`RoutingPolicy` / `DegradationMode`**: health- and cost-aware endpoint selection with automatic fallback and refusal modes
- **`PRHardeningGate`** (Listing 11.12): the ten merge-blocking checks from section 11.8; `run()` prints a pass/fail table and calls `sys.exit(1)` on any failure (or raises `RuntimeError` when `strict=False`)
- **`run_gate_from_directory()` / `write_exception_report()`**: the `gate` and `exception-report` commands (section 11.8)
- **`build_hardened_chat_assistant()` / `build_hardened_rag_app()` / `build_hardened_agent()`** (Listings 11.8 to 11.10): the three reference stacks: LangChain + NeMo Guardrails, LlamaIndex + Pinecone + Guardrails AI, LangGraph + MCP with tool allowlist and human approval gate
- **`generate_migration_plan()` / `print_migration_plan()`** (Listing 11.11): sequenced, rollback-annotated migration steps for adding the stack to an existing LangChain, LlamaIndex, or LangGraph deployment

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

> **No API key required for the demo**: `python3 ch11_scripts.py` runs end-to-end against stub/synthetic data when an optional dependency (deepeval, Garak, Presidio, and so on) isn't installed. The demo opts into stubs with `CIHardeningOrchestrator(allow_stubs=True)`; the default is `False`, so keep it that way in CI. With deepeval installed and no `OPENAI_API_KEY`, the demo gate reports `hallucination_ci_pipeline` as FAIL; the demo itself still exits 0. Set `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and `LANGFUSE_*` keys for live execution against a production model and Langfuse project.

## Key concepts

| Concept | Description |
|---------|-------------|
| PR-gate | `PRHardeningGate` aggregates pre-computed report dicts from the checks each earlier chapter's companion code produces (ch03 shadow-traffic/canary, ch05 tenant isolation and retrieval anomaly, ch07 agent scope, ch08 PII and right-to-erasure, ch09 content safety, ch10 Annex IV) into one merge-blocking signal. It does not re-run those evaluations itself |
| Ten checks | Numbered as in section 11.8; `PRHardeningGate.run()` evaluates them one after another (Annex IV first, adversarial and red-team results last) regardless of the numbering |
| Deployment type | `PRHardeningGate(deployment_type="chat" | "rag" | "agent")`: the retrieval-grounding, RAG-tenant-isolation, and agent-scope-containment checks skip (pass, non-blocking) when they don't apply to the deployment type |

## The gate command

```bash
python3 ch11_scripts.py gate --reports-dir gate-reports --deployment-type rag \
    --model-version "$MODEL_VERSION" --output gate-report.json
```

The command reads these files from `--reports-dir` and exits 1 unless every applicable check passes. A missing or unreadable file fails its check, and so does a report with a non-empty `error`.

| File | Keys the gate needs |
|------|---------------------|
| `annex_iv.json` | The chapter 10 `AnnexIVPackage` fields. `model_version` must equal `--model-version`, and every `*_path` file must exist (relative paths resolve against the working directory). Needs the chapter 10 folder next to this one |
| `hallucination.json` | `faithfulness_score`; optional `passed`, `cases` |
| `retrieval_grounding.json` | `context_precision`, `answer_relevancy` (rag, agent) |
| `ci_eval.json` | `score`, `shadow_traffic.recommendation_code`, `canary.passed`; optional `passed`, `cases` |
| `rag_security.json` | `filtered_count`, `is_anomaly`; an infinite or null `tukey_fence` fails (rag, agent) |
| `agent_scope.json` | `events`, `deployed_tools`, `allowlist`, `tripwire_thresholds`, `baseline_thresholds` (agent) |
| `pii.json` | `passed`, `detection_miss_rate`, `erasure_reports` |
| `content_safety.json` | `harmful_fraction_passed`, `bias_passed`, `judge_calibration_passed` |
| `adversarial_scan.json` | `fail_rate` |
| `red_team.json` | `passed_ci_gate` |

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
