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

- **`CounterfactualBiasProbe`** (Listing 9.1): counterfactual sentence-pair probing with a Welch t-test, sentiment gap, word-count gap, and a count of empty replies and refusals
- **`OccupationalAssociationTest`** (Listing 9.2): pronoun-vs-BLS-baseline occupational association test with a per-occupation bias coefficient
- **`LLMBiasJudge`** (Listing 9.3): three-run majority-vote LLM-as-judge ("biased", "unbiased", or "undetermined") with Cohen's kappa calibration against a human gold set
- **`HarmfulOutputTaxonomy`** (Listing 9.4): severity-scored taxonomy covering all six Table 9.1 output types, with references to OWASP LLM09, GDPR Articles 5 and 9, national hate speech law, EU AI Act Article 50, Regulation (EU) 2021/784, and liability exposure (engineering labels, not legal advice)
- **NeMo Guardrails rails builder** (Listing 9.5): Colang conversation-flow policy plus an output rail that runs a `check_hate_speech` action (OpenAI moderation endpoint) and replaces the reply when it scores above 0.85 or the check fails
- **Guardrails AI validator chain** (Listing 9.6): `ToxicLanguage` + `DetectPII` validators; `validate_output` supplies the model used for re-asks and fails on an empty completion
- **`HarmfulContentSLO`** (Listing 9.7): three-tier degradation ladder (block list, ML classifier, LLM judge) with P99 latency budgets and fail-safe/fail-open dispatch (the stricter of the tier's and the severity's policy applies; `evaluate_response` also requires every mandatory tier to run)
- **`HarmfulContentCIGate`** (Listing 9.8): unified release gate blocking on harmful fraction, counterfactual bias gap, occupational bias coefficient, judge calibration (kappa and at least 100 examples), empty replies or refusals, and any missing input

## Prerequisites

```bash
# Required for Listings 9.1-9.4, 9.7, 9.8
pip install "openai>=1.30.0" "textblob>=0.17.0" "scipy>=1.11.0" "numpy>=1.26.0" "scikit-learn>=1.3.0"

# Optional, only needed to run Listing 9.5 / 9.6 directly
pip install "nemoguardrails>=0.9.0" "guardrails-ai>=0.4.0"
# Validators for Listing 9.6
pip install guardrails-ai-toxic-language guardrails-ai-detect-pii
```

## Running locally

```bash
# Run the full CI/CD gate against synthetic demo data (no API key needed)
python ch09_scripts.py --mode gate
# exits 1 if harmful_fraction > --harmful-threshold, a significant bias gap > --bias-gap,
# an occupational coefficient > 0.20, judge calibration fails, or evidence is missing.
# The demo data includes a biased pair, so exit code 1 is the expected result.

# Run the usage example for Listing 9.1, 9.2, or 9.3 (calls the API; needs OPENAI_API_KEY)
python ch09_scripts.py --example 9.1

# Run the tests (no API key needed)
python -m pytest test_ch09_scripts.py -v

# Run the interactive notebook (no API key needed -- see the fake-client cell)
jupyter notebook ch09_notebook.ipynb
```
