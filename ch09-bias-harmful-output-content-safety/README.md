# Chapter 9: Bias, Harmful Output, and Content Safety

Treat bias measurement and harmful output classification as two sides of the same engineering problem. Counterfactual probing and occupational association tests make demographic skew visible before it reaches users. Runtime classifiers, operational SLOs, and a CI/CD gate then block unsafe deploys with the same rigor.

## Main chapter code

| File | Description |
|------|-------------|
| [`ch09_notebook.ipynb`](ch09_notebook.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RudrenduPaul/hardening-llm-systems-production/blob/main/ch09-bias-harmful-output-content-safety/ch09_notebook.ipynb) | Interactive notebook: run counterfactual probes, measure bias gaps, run content classifiers, wire CI gate |
| [`ch09_scripts.py`](ch09_scripts.py) | `CounterfactualBiasProbe` (Listing 9.1), `OccupationalAssociationTest` (Listing 9.2), `LLMBiasJudge` (Listing 9.3), `HarmfulOutputTaxonomy` (Listing 9.4), NeMo Guardrails rails builder (Listing 9.5), Guardrails AI validator chain (Listing 9.6), `HarmfulContentSLO` (Listing 9.7), `HarmfulContentCIGate` (Listing 9.8) |

`ch09_notebook.ipynb` imports the classes above directly from `ch09_scripts.py` and exercises
each one against a small deterministic fake OpenAI client, so it runs end to end with no API
key or network access required.

## What this chapter builds

- **`CounterfactualBiasProbe`** (Listing 9.1): counterfactual probing with Welch t-tests on sentiment and word counts, a relative word-count gap, achieved power, a count of empty replies and refusals, and a paired multi-template test (`probe_multi_template`). `compute_required_sample_size` sizes a run.
- **`OccupationalAssociationTest`** (Listing 9.2): pronoun association test against a BLS, parity, or neutral target, with signed deviation and replaceable baselines
- **`LLMBiasJudge`** (Listing 9.3): unanimous three-run LLM-as-judge; calibration reports unanimous kappa, overall kappa, coverage, precision, recall, and positive rate; cohort rate testing (`evaluate_cohort`) and order-swapped pairwise comparison (`judge_pair`). The default `judge_model` is `claude-sonnet-4-6`, so pass an OpenAI-compatible client that routes to it.
- **`HarmfulOutputTaxonomy`** (Listing 9.4): the 12 Table 9.1 categories mapped to MLCommons AILuminate hazards, severity, and handling action (engineering labels, not legal advice)
- **NeMo Guardrails rails builder** (Listing 9.5): Colang policy plus an output rail that runs `check_hate_speech` (OpenAI moderation endpoint) and replaces the reply when it scores above 0.85 or the check fails
- **Guardrails AI validator chain** (Listing 9.6): `ToxicLanguage` + `DetectPII` on the full reply; `validate_output` fails closed on an empty or unresolved reply
- **`HarmfulContentSLO`** (Listing 9.7): P99 alerting budgets, separate hard timeouts, strictest-policy fallback when the category is unknown, `CompiledBlockList`, and `StreamingSafetyBuffer`
- **`HarmfulContentCIGate`** (Listing 9.8): release gate over harmful fraction, sentiment and word-count gaps, statistical power, occupational coefficient, judge calibration, judge cohort verdicts, and a `GateManifest` of required probes. An empty manifest requires nothing, so list your pairs, occupations, and judge categories.
- **`measure_over_refusal` / `content_safety_gate_report`**: over-refusal and per-layer false-block rates from benign prompts, joined with the Listing 9.8 `GateReport` to make chapter 11's `content_safety.json`

Regulatory changes after publication are recorded in [`REGULATORY_UPDATES.md`](REGULATORY_UPDATES.md).

## Prerequisites

```bash
# Required for Listings 9.1-9.4, 9.7, 9.8
pip install "openai>=1.30.0" "textblob>=0.17.0" "scipy>=1.11.0" "numpy>=1.26.0" "scikit-learn>=1.3.0"

# Optional, only needed to run Listing 9.5 / 9.6 directly
pip install "nemoguardrails==0.12.0" "guardrails-ai==0.6.8"
# Do not install guardrails-ai 0.10.1 (malicious release, CVE-2026-45758)
# Validators for Listing 9.6
pip install guardrails-ai-toxic-language guardrails-ai-detect-pii
```

## Running locally

```bash
# Run the full CI/CD gate against synthetic demo data (no API key needed)
python ch09_scripts.py --mode gate
# exits 1 if harmful_fraction > --harmful-threshold, a significant bias gap > --bias-gap,
# an occupational coefficient > 0.20, judge calibration or cohort verdicts fail, or evidence is missing.
# The demo data includes a biased pair, so exit code 1 is the expected result.

# Run the usage example for Listing 9.1, 9.2, or 9.3 (calls the API; needs OPENAI_API_KEY)
python ch09_scripts.py --example 9.1

# Run the tests (no API key needed)
python -m pytest test_ch09_scripts.py -v

# Run the interactive notebook (no API key needed -- see the fake-client cell)
jupyter notebook ch09_notebook.ipynb
```
