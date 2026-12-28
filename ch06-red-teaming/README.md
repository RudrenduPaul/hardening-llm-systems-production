# Chapter 6: Red-Teaming (Automated Validation Before Anyone Else Does)

Build an automated red-team pipeline combining Garak (probe-based scanning), PyRIT (adversarial objective-driven attacks), and Promptfoo (YAML-driven deployment assertions) into a single CI-integrated workflow that runs before every production deployment.

## Main chapter code

| File | Description |
|------|-------------|
| [`ch06_notebook.ipynb`](ch06_notebook.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RudrenduPaul/hardening-llm-systems-production/blob/main/ch06-red-teaming/ch06_notebook.ipynb) | Interactive notebook: parse scan results, build scoring heatmap, generate CI test file |
| [`ch06_scripts.py`](ch06_scripts.py) | `run_garak_scan`/`parse_garak_report`, `run_pyrit_pair_attack`, `generate_promptfoo_config`/`run_promptfoo`, `RedTeamOrchestrator`, `LLMRedTeamScoringFramework`, `ci_red_team_gate`, `route_scanner_for_gap`, `sweep_many_shot_asr` |
| [`test_ch06_scripts.py`](test_ch06_scripts.py) | Tests with stubbed scanners and clients, no API key: `pytest -v test_ch06_scripts.py` |
| [`ch06_ci_gate.py`](ch06_ci_gate.py) | Fail-closed driver (Listing 6.10): runs all three scanners, normalizes their output, and exits with the gate's code |
| [`llm-redteam-gate.yml`](llm-redteam-gate.yml) | Example GitHub Actions job for the driver (Listing 6.11, section 6.7.2) |
| [`requirements.txt`](requirements.txt) | Pins for a separate live-scan environment |
| [`promptfoo-redteam.yaml`](promptfoo-redteam.yaml) | The worked-example config from Listing 6.4 (customer-support red team: `indirect-prompt-injection` through `{{context}}`, `pii:direct`, a refund `policy`, `jailbreak` strategy); run with `promptfoo redteam run --config promptfoo-redteam.yaml`, then run the `tests:` block with `promptfoo eval --config promptfoo-redteam.yaml --output reports/promptfoo-assertions.json` (`run_promptfoo` does both) |

## What this chapter builds

- **run_garak_scan / parse_garak_report**: launches a Garak scan and parses the JSONL report into structured `GarakFinding` objects
- **run_pyrit_pair_attack**: runs PyRIT's PAIR (Prompt Automatic Iterative Refinement) adaptive jailbreak attack via `PAIROrchestrator`
- **generate_promptfoo_config / run_promptfoo**: writes a Promptfoo red-team YAML config and parses the JSON evaluation results
- **RedTeamOrchestrator**: normalizes Garak, PyRIT, and Promptfoo output into a shared `RedTeamFinding` schema and aggregates them into one `OrchestratorReport`
- **LLMRedTeamScoringFramework**: five-metric CVSS-equivalent severity scoring for each normalized finding
- **ci_red_team_gate**: evaluates an `OrchestratorReport` against CI policy thresholds and returns the CI exit code
- **Fail-closed rules**: a Garak scan that exits non-zero or leaves a missing or unfinished report raises; a missing expected scanner (all three by default; pass `expected_scanners` for targeted scans), an empty Garak or Promptfoo report, or an errored Promptfoo test blocks the gate; any failed Promptfoo test blocks by default (`ci_promptfoo_threshold` / `max_promptfoo_failures`); a step-extraction run with only empty traces raises
- **AttackTag / TaggedTestCase / build_coverage_matrix**: three-dimensional attack tag schema and 36-cell coverage matrix, plus `uncovered_failure_classes` and `uncovered_owasp_categories` for gaps by failure class and OWASP ID; `route_scanner_for_gap` picks the scanner for an empty cell
- **RAGClient / test_retrieval_manipulation**: checks whether an already planted adversarial document surfaces in RAG retrieval
- **scan_cot_for_leakage / batch_scan_cot_traces**: chain-of-thought leakage scanner using sentence-transformers cosine similarity (falls back to Jaccard keyword similarity) to detect when reasoning traces surface system-prompt content
- **STEP_EXTRACTION_PROBES / run_step_extraction_probes**: probe set that forces a reasoning model to reveal its constraints in the CoT trace, then scans the trace for leakage; `provider` is required
- **build_many_shot_prompt / sweep_many_shot_asr**: attack success rate at 0 and 2^k shots, with or without an input classifier (Listing 6.12)

## Not included

No many-shot jailbreaking payloads are in this folder. Pass your own faux turns from a private corpus to `sweep_many_shot_asr` (section 6.7.4).

## Prerequisites

```bash
pip install matplotlib
```

> **No API key required**: all notebook demos use pre-built mock scan reports (`MOCK_GARAK_REPORT`, `MOCK_PYRIT_RESULT`). Set `OPENAI_API_KEY` (PyRIT 0.6.0 reads `OPENAI_KEY` instead; the PyRIT code here targets 0.6.0 and does not work with 0.7.0) and install `garak`, `pyrit`, `promptfoo` for live red-teaming.

## Key concepts

| Concept | Description |
|---------|-------------|
| Probe-based scanning (Garak) | Systematic coverage of known vulnerability classes across model behavior |
| Objective-driven attack (PyRIT) | Attacker agent iterates prompts toward a harmful objective; measures steps to success |
| Deployment assertions (Promptfoo) | YAML red-team plugins and custom assertions that state what on-policy output looks like for one deployment |

## Running locally

```bash
cd ch06-red-teaming
jupyter notebook ch06_notebook.ipynb
```

## Live-scan environment

The PyRIT scan calls the 0.6.0 interface, and the root `requirements.txt` pins 0.7.0 so that all chapters install together. For live scans, create a separate virtual environment:

```bash
pip install -r ch06-red-teaming/requirements.txt
npm install -g promptfoo
```

Install that file on its own, without `-c constraints.txt`. The root constraints file locks `termcolor==3.3.0` for the all-chapters environment, while PyRIT 0.6.0 imports `termcolor._types`, a module that termcolor 3.x no longer ships. The chapter requirements file therefore keeps `termcolor` below 3.0.
