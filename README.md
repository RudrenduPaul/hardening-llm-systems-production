<div align="center">

# Hardening LLM Systems in Production

### Your LLM app works in the demo. This is the code that keeps it standing in production.

[![Manning Publications](https://img.shields.io/badge/MANNING%20PUBLICATIONS-D50000?style=for-the-badge)](https://www.manning.com)
[![Companion Code](https://img.shields.io/badge/COMPANION%20CODE-11%20CHAPTERS-7C3AED?style=for-the-badge&labelColor=4C1D95&logo=jupyter&logoColor=white)](#table-of-contents)
[![Python 3.10 and 3.11](https://img.shields.io/badge/PYTHON-3.10%20%7C%203.11-0A66FF?style=for-the-badge&labelColor=0B3D91&logo=python&logoColor=white)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/LICENSE-MIT-00B37E?style=for-the-badge&labelColor=065F46)](LICENSE)

[![Hallucinations](https://img.shields.io/badge/Hallucinations-E6007A?style=flat-square)](ch02-detecting-hallucinations/)
[![Prompt Injection](https://img.shields.io/badge/Prompt%20Injection-FF5A1F?style=flat-square)](ch04-prompt-injection-defense/)
[![RAG Security](https://img.shields.io/badge/RAG%20Security-0891B2?style=flat-square)](ch05-rag-retrieval-security/)
[![Red Teaming](https://img.shields.io/badge/Red%20Teaming-BE123C?style=flat-square)](ch06-red-teaming/)
[![Agent Containment](https://img.shields.io/badge/Agent%20Containment-6D28D9?style=flat-square)](ch07-autonomous-agents-scope-containment-monitoring/)
[![PII and Erasure](https://img.shields.io/badge/PII%20and%20Erasure-047857?style=flat-square)](ch08-pii-memorization-right-to-erasure/)
[![EU AI Act and NIST](https://img.shields.io/badge/EU%20AI%20Act%20and%20NIST-1D4ED8?style=flat-square)](ch10-eu-ai-act-nist-engineering-artifacts/)

</div>

**Stop hallucinations, block prompt injection, lock down retrieval, contain agents, and produce EU AI Act evidence.** Every chapter ships a runnable notebook and script you can adapt to your own stack, and most run fully offline without API keys.

| | |
|---|---|
| **Book** | *Hardening LLM Systems in Production: An Engineer's Playbook for Hallucinations, Prompt Injection, RAG Security, Agent Containment, and EU AI Act Compliance* |
| **Author** | Rudrendu Paul · [ORCID](https://orcid.org/0009-0008-0141-4690) · [LinkedIn](https://www.linkedin.com/in/rudrendupaul/) |
| **Co‑author** | Sourav Nandy · [LinkedIn](https://www.linkedin.com/in/souravnandy/) · [GitHub](https://github.com/Sourav-Nandy-ai) |
| **Publisher** | Manning Publications (forthcoming) |

Clone the companion code repository:

```bash
git clone https://github.com/RudrenduPaul/hardening-llm-systems-production.git
cd hardening-llm-systems-production
```

---

## Prerequisites

- Python 3.10 or 3.11 recommended (`python --version  # requires 3.10+, tested on 3.11`)
- `pip install -r requirements.txt -c constraints.txt`
- `python -m spacy download en_core_web_lg` (needed for Presidio NER in Chapter 8)

Tested versions of every dependency are locked in `constraints.txt`.

---

## Table of contents

| Chapter | Notebook | Main topic |
|---------|----------|------------|
| [Ch 1: What Breaks After You Ship](ch01-what-breaks-after-you-ship/) | [ch01_notebook.ipynb](ch01-what-breaks-after-you-ship/ch01_notebook.ipynb) | Self-diagnostic hardening scorecard + threat model vocabulary |
| [Ch 2: Detecting Hallucinations](ch02-detecting-hallucinations/) | [ch02_notebook.ipynb](ch02-detecting-hallucinations/ch02_notebook.ipynb) | deepeval + RAGAS hallucination detection pipeline |
| [Ch 3: Containing Hallucinations via CI/CD](ch03-containing-hallucinations-cicd/) | [ch03_notebook.ipynb](ch03-containing-hallucinations-cicd/ch03_notebook.ipynb) | CI/CD hallucination gate with GitHub Actions |
| [Ch 4: Prompt Injection Defense](ch04-prompt-injection-defense/) | [ch04_notebook.ipynb](ch04-prompt-injection-defense/ch04_notebook.ipynb) | Defense-in-depth injection architecture |
| [Ch 5: RAG and Retrieval Security](ch05-rag-retrieval-security/) | [ch05_notebook.ipynb](ch05-rag-retrieval-security/ch05_notebook.ipynb) | Per-tenant RAG authorization + retrieval anomaly detection |
| [Ch 6: Red-Teaming: Automated Validation](ch06-red-teaming/) | [ch06_notebook.ipynb](ch06-red-teaming/ch06_notebook.ipynb) | Garak + PyRIT + Promptfoo CI scanning + reasoning-model trace testing |
| [Ch 7: Autonomous Agents: Scope, Containment, Monitoring](ch07-autonomous-agents-scope-containment-monitoring/) | [ch07_notebook.ipynb](ch07-autonomous-agents-scope-containment-monitoring/ch07_notebook.ipynb) | MCP allowlists, sandboxed execution, tripwires, memory-poisoning defenses |
| [Ch 8: PII, Memorization, and Right-to-Erasure](ch08-pii-memorization-right-to-erasure/) | [ch08_notebook.ipynb](ch08-pii-memorization-right-to-erasure/ch08_notebook.ipynb) | Presidio PII pipeline + memorization extraction defense + right-to-erasure |
| [Ch 9: Bias, Harmful Output, and Content Safety](ch09-bias-harmful-output-content-safety/) | [ch09_notebook.ipynb](ch09-bias-harmful-output-content-safety/ch09_notebook.ipynb) | Runtime content classification + counterfactual bias detection |
| [Ch 10: EU AI Act and NIST: Engineering Artifacts](ch10-eu-ai-act-nist-engineering-artifacts/) | [ch10_notebook.ipynb](ch10-eu-ai-act-nist-engineering-artifacts/ch10_notebook.ipynb) | Annex IV documentation generator + 15-day incident-response pipeline |
| [Ch 11: The Hardening Stack: PR-Gate](ch11-hardening-stack-pr-gate/) | [ch11_notebook.ipynb](ch11-hardening-stack-pr-gate/ch11_notebook.ipynb) | Seven-layer hardening stack + Garak/PyRIT/Promptfoo CI scanning |

---

## Repository structure

Each chapter directory contains two files plus a `README.md`:

```
hardening-llm-systems-production/
├── requirements.txt
├── .env.example
├── execute_notebooks.py
├── notebook_prep.py
├── ch01-what-breaks-after-you-ship/
│   ├── README.md
│   ├── ch01_notebook.ipynb
│   └── ch01_scripts.py
├── ch02-detecting-hallucinations/
├── ch03-containing-hallucinations-cicd/
├── ch04-prompt-injection-defense/
├── ch05-rag-retrieval-security/
├── ch06-red-teaming/
├── ch07-autonomous-agents-scope-containment-monitoring/
├── ch08-pii-memorization-right-to-erasure/
├── ch09-bias-harmful-output-content-safety/
├── ch10-eu-ai-act-nist-engineering-artifacts/
└── ch11-hardening-stack-pr-gate/
```

---

## Local setup

```bash
# Create a virtual environment
python -m venv .venv
source .venv/bin/activate   # macOS/Linux
.venv\Scripts\activate      # Windows

# Install dependencies
pip install -r requirements.txt -c constraints.txt

# Download spaCy NER model (required for Presidio in Ch 8)
python -m spacy download en_core_web_lg

# Configure API keys
cp .env.example .env
# Edit .env with your credentials
```

---

## Running and re-running notebooks

All notebooks include demo data and mock modes. Most chapters run fully offline without API keys.

```bash
# Run all notebooks and save outputs
python3 execute_notebooks.py

# Run a specific chapter
python3 execute_notebooks.py ch01 ch04 ch10
```

Outputs are saved in-place to the `.ipynb` files. GitHub renders cell outputs directly in the browser.

---

## Environment variables

Copy `.env.example` to `.env` and fill in your credentials. See the file for a complete key list by chapter. Never commit your `.env` file; it's excluded via `.gitignore`.

The most commonly needed keys:

| Key | Chapters | Required? |
|-----|----------|-----------|
| `OPENAI_API_KEY` | 2, 3, 6, 9, 11 | Optional: mock mode used if absent |
| `ANTHROPIC_API_KEY` | 9 | Optional: mock mode used if absent |
| `PINECONE_API_KEY` | 5 | Optional: stub client used if absent |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | 7, 11 | Optional: in-memory mode if absent |

---

## Citation

Paul, R., & Nandy, S. (2026). *Hardening LLM Systems in Production*. Manning Publications.

---

## License

Code in this repository is licensed under the **MIT License**.
Book content (the manuscript) is copyright Rudrendu Paul, all rights reserved.
