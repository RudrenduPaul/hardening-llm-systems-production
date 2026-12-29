# Chapter 3: Containing Hallucinations as a CI/CD-Blocking Metric

Wire the hallucination detection pipeline from Chapter 2 into a GitHub Actions CI gate: every pull request that touches a prompt, retrieval config, or model version is blocked when the hallucination rate crosses threshold. Also implements the output-level checks and the shadow-traffic harness that validate a guardrail change before it reaches every user.

## Main chapter code

| File | Description |
|------|-------------|
| [`ch03_notebook.ipynb`](ch03_notebook.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RudrenduPaul/hardening-llm-systems-production/blob/main/ch03-containing-hallucinations-cicd/ch03_notebook.ipynb) | Interactive notebook: run the CI gate locally, sample self-consistency and claim decomposition, replay shadow traffic |
| [`ch03_scripts.py`](ch03_scripts.py) | `HallucinationCIGate` + `GateConfig`, `evaluate_prompt_version`, `compare_prompts`, `SelfConsistencyChecker`, `ClaimDecompositionPipeline`, `ShadowTrafficHarness`, `canary_window_sizing` |
| [`hallucination-gate.yml`](hallucination-gate.yml) | Listing 3.1: copy to `.github/workflows/hallucination-gate.yml` |
| [`requirements.txt`](requirements.txt) | Dependencies the workflow installs |
| [`test_ch03_scripts.py`](test_ch03_scripts.py) | Tests for the gate, fail-closed defaults and the statistics |

## What this chapter builds

- **HallucinationCIGate** (Listings 3.2 and 3.7): rate-based gate. A sample is flagged at risk 0.50 or higher, and by default a pass needs the one-sided 95% Wilson upper bound on the flagged rate at or below 0.05 (the pre-deploy rule). The pull-request workflow passes `--no-wilson` to compare the raw rate, as a smoke test. Adds bounded concurrency, best-of-three retries, baseline drift alerts and a JSON report.
- **evaluate_prompt_version** (section 3.2.1): tags a system prompt by content hash and reports its hallucination rate.
- **compare_prompts** (Listing 3.3): runs the open and bounded prompts side by side.
- **SelfConsistencyChecker** (Listing 3.4): majority vote across N completions.
- **ClaimDecompositionPipeline** (Listing 3.5): splits an answer into claims and checks each with an NLI cross-encoder (`cross-encoder/nli-deberta-v3-base`).
- **ShadowTrafficHarness** (Listing 3.6): promote, hold or block verdict from replayed traffic.
- **canary_window_sizing** (section 3.6): sample size and window duration for a canary.

Every class fails closed: missing scorers or callables raise an error unless you pass `allow_mock=True`.

## Prerequisites

```bash
pip install -r requirements.txt -c ../constraints.txt
```

The offline demos need no API key. The claim decomposition demo downloads the NLI model on first use. The live `--gate` command needs `OPENAI_API_KEY` and Chapter 2's scorer.

## Key concepts

| Concept | Description |
|---------|-------------|
| Re-run policy | Absorbs LLM-as-judge flakiness: by default the merge needs two passing runs out of three, so one passing run is not enough and one failing run does not block (section 3.7.2) |
| Confidence bound | A `HallucinationCIGate` run passes only when the one-sided 95% Wilson upper bound on the rate is at or below the threshold (section 3.7.1) |
| Failing-case report | The JSON report lists the highest-scoring cases above the threshold (up to five) with score and reason (section 3.7.4) |
| Baseline drift detection | Flags a large rate shift as a likely model/provider change: pin the previous snapshot or evaluate the new one as a candidate (section 3.7.3) |
| Shadow traffic | Compares a candidate guardrail configuration against production on logged traffic before any user sees its output (section 3.6) |

## Running locally

```bash
python ch03_scripts.py                      # all offline demos
python ch03_scripts.py --gate               # CI gate with Chapter 2's live scorer
python ch03_scripts.py --gate --allow-mock  # CI gate, offline demo scorer
python ch03_scripts.py --ci-gate            # retries, baseline drift, report
python ch03_scripts.py --consistency --claims --shadow
python ch03_scripts.py --prompt-version --canary-sizing
python ch03_scripts.py --gen-yaml           # print Listing 3.1
pytest test_ch03_scripts.py
jupyter notebook ch03_notebook.ipynb
```

`--gate` exits with code 1 when the upper bound exceeds `--max-rate`. [`tests/hallucination/test_suite.json`](tests/hallucination/test_suite.json) is a 60-row sample whose answers copy the context, so replace it with your own cases.
