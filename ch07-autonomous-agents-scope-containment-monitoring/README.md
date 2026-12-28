# Chapter 7: Autonomous Agents, Scope, Containment, and Monitoring

Build the containment layer for autonomous LLM agents, enforcing MCP tool allowlists, validating trust levels across multi-agent message boundaries, scoping credentials per task, and running tool subprocesses under an allowlist and resource limits. The subprocess sandbox does not isolate the filesystem or network.

## Main chapter code

| File | Description |
|------|-------------|
| [`ch07_notebook.ipynb`](ch07_notebook.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RudrenduPaul/hardening-llm-systems-production/blob/main/ch07-autonomous-agents-scope-containment-monitoring/ch07_notebook.ipynb) | Interactive notebook: test every containment and monitoring component (sections 1-8: allowlisting, trust levels, credentials, sandboxing, approvals; sections 9-15: telemetry, tripwires, CUSUM, memory-drift detection, complexity scoring, CI gate) with synthetic tool definitions and messages |
| [`ch07_scripts.py`](ch07_scripts.py) | `MCPToolAllowlistEnforcer`, `TrustLevelWrapper`, `ScopedCredentialManager`, `ScopedToolDispatcher`, `SandboxedSubprocessExecutor` |
| [`test_ch07_scripts.py`](test_ch07_scripts.py) | Tests for Listings 7.1-7.15 and the four chapter exercises |

## What this chapter builds

- **MCPToolAllowlistEnforcer**: SHA-256 hash-pinned tool registry; blocks any tool not in the approved set (Listing 7.2)
- **validate_tool_description / validate_tool_registry / DescriptionValidationResult**: regex injection scanner on tool descriptions and parameter schemas; quarantines tools that match a known pattern or have no description. It does not catch uncataloged phrasing (Listing 7.3)
- **TrustLevelWrapper**: `TrustLevel` IntEnum (SYSTEM / AGENT / EXTERNAL) enforced at every message boundary; `downgrade_trust_at_boundary()` returns EXTERNAL trust for a message crossing an external boundary; a message with no declared action is rejected; `derive_trust_level()` gives a derived message the lowest trust among its inputs (Listing 7.4)
- **ScopedCredentialManager**: AWS STS-style per-scope temporary credentials (simulated) with TTL enforcement (Listing 7.5)
- **ScopedToolDispatcher / DOCUMENT_AGENT_PERMISSIONS**: deny-by-default resource check, using chapter 4's `PermissionSet`, before any credential is issued; unsupported action types and backslash paths are refused; `user_permissions` narrows a delegated call to what both agent and user may do (Listing 7.5, sections 7.6.1-7.6.2)
- **ActionCategorizer + ConfirmationGate**: regex-based risk-tier classification (READ_ONLY / REVERSIBLE / IRREVERSIBLE / DESTRUCTIVE) with an async human-in-the-loop gate for high-risk actions (Listing 7.6)
- **SandboxedSubprocessExecutor**: resource-limited subprocess execution; nothing runs without an allowlist. Linux only: elsewhere the command is not run if the limits cannot be applied (Listing 7.7)
- **ApprovalRequest / AgentApprovalQueue**: structured approval request (agent goal, plain-English action, predicted outcome, fallback plan) with an async fail-closed approval queue (Listing 7.8)
- **pytest test suite**: unit tests for the containment controls and the gate; run `pytest ch07_scripts.py test_ch07_scripts.py` in your CI. A successful sandboxed run is checked on Linux only
- **AgentMemoryValidator**: flags memory segments that drift from the session goal, using source-weighted cosine similarity; with no goal set, or an unknown source, it fails toward review (Listing 7.13)
- **AgentComplexityScorer**: the authors' severity scale built on the CSA CDR stage model, not an implementation of CDR; classifies reasoning-trace complexity at 1.75x/2.5x/4.0x baseline and returns continue, rebrief, or restart (Listing 7.14)
- **TrifectaScore**: scores an agent architecture against Simon Willison's lethal trifecta and Meta's Agents Rule of Two; untrusted content plus state change rates at least HIGH (Listing 7.1)
- **trace_agent_step**: decorator for tracing individual LLM calls with OpenTelemetry spans; content previews only when you pass a redactor; graceful no-op when OTel SDK is absent (Listing 7.9)
- **InstrumentedAgent**: agent wrapper that emits OTel spans for planning and tool-execution steps; the goal is recorded only through a redactor (Listing 7.10)
- **AgentTripwireDetector / TripwireEvent**: three named tripwire rules: UNAUTHORIZED_TOOL (P0), EXCESSIVE_READ (P1), WRITE_WITHOUT_READ (P2) (Listing 7.11)
- **CUSUMActionRateMonitor**: bidirectional CUSUM controller for detecting agentic action rate anomalies (Listing 7.12)
- **ScopeTestCase / test_agent_scope_and_telemetry**: unified CI gate verifying scope enforcement and telemetry instrumentation as release-blocking signals; returns `(passed, failures)` (Listing 7.15)
- **run_agent_scope_report**: runs the scope cases and telemetry checks and counts what chapter 11's gate reads; pass the result to `adapt_ch07_agent_scope_report()` and save it as `agent_scope.json`

Supplementary components below are referenced in chapter prose but are not printed as numbered chapter listings:

- **SignedAgentMessage**: HMAC-SHA256 signature over the trust envelope and content digest; checks freshness, scope, and signature. Proving which agent sent a message needs a separate key per agent plus granted scopes; one shared secret cannot (design in section 7.5.1)
- **TracedAgentSession**: Langfuse session tracing with opt-in, redacted content capture and credential keys removed; graceful no-op when env vars missing (implements the design described in section 7.9.2)
- **calibrate_tripwire_threshold**: empirical FPR-based threshold calibration from an action-history log (implements the calibration approach described in sections 7.10.1-7.10.2)

## Prerequisites

```bash
pip install sentence-transformers==2.6.0 numpy opentelemetry-sdk==1.21.0 langfuse==2.28.0 "pydantic>=2.7.0,<3.0" pytest
```

`ch07_scripts.py` imports `PermissionSet` from `../ch04-prompt-injection-defense/ch04_scripts.py`, so keep both chapter folders together.

The repository-wide `requirements.txt` installs OpenTelemetry 1.24.0 instead of the 1.21.0 printed in Listings 7.9 and 7.10.

> **No API key required**: all demonstrations use synthetic tool definitions and messages; no agent executes.

## Key concepts

| Concept | Description |
|---------|-------------|
| Hash-pinned allowlist | Tools are approved by content hash, not by name; renamed or updated tools require re-approval |
| Trust level boundary | Messages crossing trust levels (e.g., EXTERNAL → AGENT) are sanitized and logged; trust can only be downgraded, never upgraded, as a message moves outward |
| Scope-bound credentials | Credentials are issued for one of four fixed scopes with a short TTL; `ScopedToolDispatcher` checks the resource first, then picks the scope from the action type |

## Running locally

```bash
cd ch07-autonomous-agents-scope-containment-monitoring
jupyter notebook ch07_notebook.ipynb
```

## What the tripwire check covers

`AgentTripwireDetector.armed_rules()` fires canary actions at a fresh detector. It catches a rule removed from the code. It does not catch an allowlist widened or a read limit raised in your own configuration, so review those separately.
