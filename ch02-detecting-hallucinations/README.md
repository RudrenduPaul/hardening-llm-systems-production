# Chapter 2: Detecting Hallucinations Before Your Users Do

Build a production hallucination detection pipeline that combines deepeval's `HallucinationMetric` and RAGAS faithfulness scoring into a unified scorer that blocks when either metric fails, with statistical power planning.

## Main chapter code

| File | Description |
|------|-------------|
| [`ch02_notebook.ipynb`](ch02_notebook.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RudrenduPaul/hardening-llm-systems-production/blob/main/ch02-detecting-hallucinations/ch02_notebook.ipynb) | Interactive notebook: run hallucination metrics, visualize score distributions, compute kappa |
| [`ch02_scripts.py`](ch02_scripts.py) | `HallucinationScorer`, `HallucinationMetric`, `RAGASPipeline`, `CombinedHallucinationScorer`, `HallucinationGate`, the Airflow DAG pre-check, `SecureToolInput`, and the sample size and bound helpers |
| [`test_ch02_scripts.py`](test_ch02_scripts.py) | Offline tests: `python -m pytest test_ch02_scripts.py` |
| [`requirements_ch02.txt`](requirements_ch02.txt) | Chapter 2 dependencies only |

## What this chapter builds

- **HallucinationScorer**: thin wrapper around deepeval with normalized interface (`HallucinationMetric` adapts it for batch use)
- **RAGASPipeline**: sentence-level claim decomposition and entailment checking
- **CombinedHallucinationScorer**: blocks when either metric breaches its own limit (no averaging)
- **HallucinationGate**: batch CI gate that fails closed, including on mock scores unless `allow_mock=True`
- **Pre-execution checks**: static AST check for generated Airflow DAGs and a tool schema that forbids extra fields
- **Inter-rater reliability**: Cohen's kappa validates metric agreement before deploying
- **Statistical power analysis**: sample size for two independent groups or paired prompts, and a Wilson upper bound for a fixed ceiling
- **Score distribution visualization**: histograms for production dashboards

## Prerequisites

```bash
pip install -r ../requirements.txt
# or only this chapter, with the tested versions (Python 3.10+; omit -c on 3.9)
pip install -r requirements_ch02.txt -c ../constraints.txt
# optional: live BERTScore (Listing 2.2) and the ROUGE snippet in section 2.4
pip install "bert-score>=0.3.13,<0.4" "torch>=2.0.0,<3.0" "rouge-score>=0.1.2,<0.2"
```

> **No API key required for the notebook demo**: when a package or `OPENAI_API_KEY` is unavailable, the examples fall back to mock scorers, whose results are not model evaluations. The mocks use a small word-overlap heuristic. With both present, the scoring cells call the OpenAI API and incur cost.

## Key concepts

| Concept | Description |
|---------|-------------|
| Faithfulness | Does the output contain only claims supported by the retrieved context? |
| Answer relevancy | Does the output address the user's question? |
| Cohen's kappa | Agreement statistic for validating that two metrics agree beyond chance |
| Power analysis | How many scored responses you need to detect a 2-percentage-point change in hallucination rate, for example 5% to 7% |

## Running locally

```bash
cd ch02-detecting-hallucinations
jupyter notebook ch02_notebook.ipynb
```
