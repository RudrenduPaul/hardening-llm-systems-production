# Chapter 4: Prompt Injection Defense-in-Depth When the Model Cannot Refuse

Build a multi-layer defense-in-depth architecture against prompt injection, covering input scanning, role separation, tool validation, output filtering, and a privilege-scoped LLM client that limits what any single prompt can authorize.

## Main chapter code

| File | Description |
|------|-------------|
| [`ch04_notebook.ipynb`](ch04_notebook.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RudrenduPaul/hardening-llm-systems-production/blob/main/ch04-prompt-injection-defense/ch04_notebook.ipynb) | Interactive notebook: test each defense layer individually and as a full pipeline |
| [`ch04_scripts.py`](ch04_scripts.py) | `MCPToolDefinition`, `merge_tool_catalogs`, `embedding_detector`, `PermissionSet`, `ScopeToken`, `PrivilegeScopedLLMClient`, `OutputExfiltrationFilter`, `BlastRadiusLimiter`, `CapabilityToken`, `CapabilityRuntime`, `PromptInjectionDetector`, `SwappableLayer2Detector`, `InjectionDefensePipeline` |
| [`ch04_injection_tests.py`](ch04_injection_tests.py) | Listing 4.10: CI regression suite for prompt injection defenses. Covers the validator, catalog merge, scope token, exfiltration filter, limiter, capability runtime, detector, pipeline, and prompt-hash gate |
| [`ch04_layer2_alternatives.py`](ch04_layer2_alternatives.py) | Swappable layer 2 for Listing 4.8: `make_hf_layer2` wraps a Hugging Face classifier such as Llama Prompt Guard 2 (gated model; accept its licence first). LLM Guard's repository was archived in July 2026, so treat it as a pinned example. |
| [`ch04_prompt_hash_gate.py`](ch04_prompt_hash_gate.py) | Listing 4.9: Prompt-hash gate for DSPy/AdalFlow prompts (standalone SHA-256 check for CI) |

## What this chapter builds

- **`MCPToolDefinition` + `merge_tool_catalogs`**: Pydantic schema validator for MCP tool definitions, plus a catalog merge with a server allowlist, `server__tool` namespacing and description hash pins (Listing 4.1)
- **`embedding_detector`**: semantic-similarity injection check (sentence-transformers + scikit-learn) that catches paraphrased attacks a keyword filter misses (Listing 4.2)
- **`PermissionSet`**: statically declared, verified permission set (`allowed_reads`/`allowed_writes`/`allowed_network_calls`) with `CUSTOMER_SUPPORT_PERMISSIONS` and `FINANCIAL_REPORTING_PERMISSIONS` demonstration instances (Listing 4.3)
- **`ScopeToken` + `PrivilegeScopedLLMClient`**: OAuth-style scope tokens; strips any tool whose required scope isn't granted before the request reaches the model (Listing 4.4)
- **`OutputExfiltrationFilter`**: post-generation scan for URLs (blocked unless they match your full-URL allowlist), base64 blobs, credentials, PII, and a system prompt canary (Listing 4.5)
- **`BlastRadiusLimiter`**: rate limiting and confirmation gates for high-impact tool actions (Listing 4.6). Confirmation callbacks receive the action details, and an `audit_sink` receives every allow and deny
- **`CapabilityToken` + `CapabilityRuntime`**: simplified CaMeL-inspired capability tokens issued and validated by a trusted runtime the model never sees (Listing 4.7)
- **`PromptInjectionDetector`**: two-layer detection pipeline: regex heuristics plus an optional LLM Guard scanner (Listing 4.8).
- **`InjectionDefensePipeline`**: composable chain: validate tools → detect injection → check scope token → apply blast-radius limits → filter output
- **pytest gate**: `ch04_injection_tests.py` covers blocked and allowed scenarios across every component above

## Prerequisites

```bash
pip install "pydantic>=2.7.0,<3.0" "pytest>=8.2.0,<9.0"
```

Optional, for the two components that use them. Both fail closed when the package is missing; pass `fail_closed=False` only for offline layer-1 runs:

```bash
pip install "llm-guard>=0.3.15,<0.4"   # PromptInjectionDetector layer 2 (Python 3.12 or lower; repository archived July 2026)
pip install "sentence-transformers>=2.6.0,<6.0" "scikit-learn>=1.5.0,<2.0"   # embedding_detector (section 4.5.2)
```

> **No API key required**: all defense components validate structure and patterns; no LLM calls needed.

## Key concepts

| Concept | Description |
|---------|-------------|
| Defense-in-depth | Multiple independent layers; one bypass does not compromise the full chain |
| Privilege scope | Each request carries a capability token; tool grants are bounded by that token |
| Indirect injection | Attacker-controlled content in retrieved documents that redirects model behavior |

## Running locally

```bash
cd ch04-prompt-injection-defense
jupyter notebook ch04_notebook.ipynb
```
