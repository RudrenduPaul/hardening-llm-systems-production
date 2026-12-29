"""
Chapter 2: Detecting Hallucinations Before Your Users Do
Hardening LLM Systems in Production: Companion Code
Author: Rudrendu Paul | https://orcid.org/0009-0008-0141-4690

Implements:
  - Chain-of-thought drift detection (NLI entailment check)
  - BERTScore computation
  - HallucinationScorer wrapper around deepeval (plus HallucinationMetric adapter)
  - RAGAS faithfulness scoring pipeline
  - CombinedHallucinationScorer (blocks when either scorer breaches its limit)
  - LLM-as-judge assertiveness-bias calibration
  - Inter-rater reliability via Cohen's kappa
  - Statistical power analysis for sample size planning
  - HallucinationGate: CI/CD gate-compatible scorer wrapper
  - Static AST check for generated Airflow DAGs (section 2.3.2)
  - Strict Pydantic tool input schema (section 2.3.3)
  - McNemar sample size and Wilson upper bound (section 2.7.1)

Listings 2.1 through 2.9 map to this module. It runs on Python 3.10 through 3.12.
Without the optional packages or OPENAI_API_KEY, the scorers return
deterministic offline mocks (flagged mock=True). Pass use_mock=True to force
a mock, or use_mock=False to require the live library.

Requirements:
    deepeval>=0.21.71,<0.22
    sentry-sdk>=2.0,<3.0
    ragas>=0.2.15,<0.3
    scikit-learn>=1.5.0,<2.0
    scipy>=1.13.0,<2.0
    numpy>=1.26.4,<2.0
    bert-score>=0.3.13,<0.4
    torch>=2.0.0,<3.0
    datasets>=2.20.0,<4.0
    openai>=1.35.0,<2.0
    pydantic>=2.7.0,<3.0

Usage:
    python ch02_scripts.py
    python ch02_scripts.py --demo faithfulness
    python ch02_scripts.py --demo kappa
    python ch02_scripts.py --demo power
"""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import math
import numbers
import re
import sys
import warnings
from collections import Counter
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any, Optional

# Suppress verbose library warnings in demo output
warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Type stubs so the module is importable without the heavy ML stack installed
# (the stubs are replaced at runtime if the real packages are present)
# ---------------------------------------------------------------------------

import os as _os


def _report_import_failure(package: str, exc: Exception) -> None:
    """Make a broken install visible before the mock takes over. A package
    that is simply not installed stays quiet."""
    if isinstance(exc, ModuleNotFoundError) and exc.name in (
        "deepeval", "ragas", "datasets", "openai", "bert_score"
    ):
        return
    print(
        f"[NOTE] {package} failed to import: {type(exc).__name__}: {exc}",
        file=sys.stderr,
    )


try:
    from deepeval.metrics import HallucinationMetric as _DeepEvalHallucinationMetric
    from deepeval.test_case import LLMTestCase
    # deepeval requires OPENAI_API_KEY at runtime; treat missing key as unavailable
    _DEEPEVAL_AVAILABLE = bool(_os.environ.get("OPENAI_API_KEY"))
except Exception as exc:
    _report_import_failure("deepeval", exc)
    _DEEPEVAL_AVAILABLE = False

try:
    from datasets import Dataset
    from ragas import evaluate as ragas_evaluate
    from ragas.metrics import faithfulness, answer_relevancy, context_recall
    _RAGAS_AVAILABLE = bool(_os.environ.get("OPENAI_API_KEY"))
    _RAGAS_OBJECTS = (
        Dataset, ragas_evaluate, faithfulness, answer_relevancy, context_recall
    )
except Exception as exc:
    _report_import_failure("ragas/datasets", exc)
    _RAGAS_AVAILABLE = False

try:
    from sklearn.metrics import cohen_kappa_score
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False

try:
    from scipy import stats as _scipy_stats
    _SCIPY_AVAILABLE = True
except ImportError:
    _SCIPY_AVAILABLE = False

try:
    import openai as _openai
    # Chat calls need OPENAI_API_KEY too; treat missing key as unavailable
    _OPENAI_AVAILABLE = bool(_os.environ.get("OPENAI_API_KEY"))
except Exception as exc:
    _report_import_failure("openai", exc)
    _OPENAI_AVAILABLE = False

try:
    from bert_score import score as _bert_score_fn
    _BERTSCORE_AVAILABLE = True
except Exception as exc:
    _report_import_failure("bert-score", exc)
    _BERTSCORE_AVAILABLE = False


def _use_mock(use_mock: Optional[bool], available: bool) -> bool:
    """None picks the mock only when the live path is unavailable."""
    return (not available) if use_mock is None else use_mock


def _is_finite_score(value: Any) -> bool:
    """False for None, NaN, infinity, and non-numbers: none of them is
    evidence that a response is safe."""
    return isinstance(value, numbers.Real) and math.isfinite(value)


# ---------------------------------------------------------------------------
# 1. Chain-of-thought drift detection (section 2.2.5)
# ---------------------------------------------------------------------------

def detect_cot_drift(
    final_reasoning_step: str,
    conclusion: str,
    use_mock: Optional[bool] = None,
    model: str = "gpt-4o",
) -> dict:
    """
    Verify whether the model's conclusion is strictly entailed by its
    final chain-of-thought step. A contradiction or lack of entailment
    signals CoT drift (Listing 2.1).

    Args:
        final_reasoning_step: The last step in the model's chain of thought.
        conclusion: The model's final answer or decision.
        use_mock: True forces the offline mock, False requires the live call.
        model: Judge model for the live call.

    Returns:
        dict with entailment verdict, drift flag, both inputs, and mock flag.
    """
    if _use_mock(use_mock, _OPENAI_AVAILABLE):
        return _mock_cot_drift(final_reasoning_step, conclusion)
    if use_mock is False:
        import openai as client_module  # raises ImportError if missing
    else:
        client_module = _openai

    client = client_module.OpenAI()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a strict natural language inference evaluator. "
                    "Determine whether the premise (final CoT step) entails the conclusion. "
                    "Respond with one word: ENTAILMENT, CONTRADICTION, or NEUTRAL."
                ),
            },
            {
                "role": "user",
                "content": f"Premise: {final_reasoning_step}\n\nConclusion: {conclusion}",
            },
        ],
        temperature=0.0,
    )

    raw = response.choices[0].message.content or ""
    verdict = raw.strip().upper().rstrip(".")
    is_drift = verdict != "ENTAILMENT"

    return {
        "final_reasoning_step": final_reasoning_step,
        "conclusion": conclusion,
        "verdict": verdict,
        "drift_detected": is_drift,
        "mock": False,
    }


_NEGATION_WORDS = {"no", "not", "never", "cannot", "barred", "prohibited", "excluded", "none"}
_ANTONYM_PAIRS = (
    ("before", "after"),
    ("prohibited", "allowed"),
    ("barred", "permitted"),
    ("never", "retroactively"),
    ("only", "not"),
)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _offline_nli_verdict(premise: str, hypothesis: str) -> str:
    """Deterministic word-overlap stand-in for an NLI model. It recognizes a
    few negation and antonym patterns and nothing else. NOT a substitute for
    the NLI check."""
    premise_words = _tokenize(premise)
    hypothesis_words = _tokenize(hypothesis)
    if not premise_words or not hypothesis_words:
        return "NEUTRAL"
    if premise_words == hypothesis_words:
        return "ENTAILMENT"
    p_tokens, h_tokens = set(premise_words), set(hypothesis_words)
    overlap = len(p_tokens & h_tokens) / len(h_tokens)
    if overlap >= 0.25:
        for left, right in _ANTONYM_PAIRS:
            for a, b in ((left, right), (right, left)):
                if a in p_tokens and b in h_tokens and b not in p_tokens and a not in h_tokens:
                    return "CONTRADICTION"
        if bool(p_tokens & _NEGATION_WORDS) != bool(h_tokens & _NEGATION_WORDS):
            return "CONTRADICTION"
    if overlap >= 0.50:
        return "ENTAILMENT"
    return "NEUTRAL"


def _mock_cot_drift(final_reasoning_step: str, conclusion: str) -> dict:
    """Deterministic mock when openai (or OPENAI_API_KEY) is unavailable.
    Reports ENTAILMENT only when the two texts have the same words after
    normalizing case and punctuation; anything else is drift, labeled
    CONTRADICTION when the heuristic finds one and NEUTRAL otherwise.
    NOT a substitute for the NLI check."""
    if _tokenize(final_reasoning_step) == _tokenize(conclusion):
        verdict = "ENTAILMENT"
    elif _offline_nli_verdict(final_reasoning_step, conclusion) == "CONTRADICTION":
        verdict = "CONTRADICTION"
    else:
        verdict = "NEUTRAL"
    return {
        "final_reasoning_step": final_reasoning_step,
        "conclusion": conclusion,
        "verdict": verdict,
        "drift_detected": verdict != "ENTAILMENT",
        "reason": "[MOCK: offline heuristic, no model call]",
        "mock": True,
    }


# ---------------------------------------------------------------------------
# Section 2.3.2: Static AST pre-check for Airflow DAGs
# ---------------------------------------------------------------------------

def validate_airflow_dag_ast(
    source_code: str,
    allowed_operators: set[str],
    operator_kwargs: Optional[dict[str, set[str]]] = None,
) -> dict:
    """
    Inspect DAG source without executing it.

    Args:
        source_code: Python source of the DAG file.
        allowed_operators: Operator class names installed in your environment.
        operator_kwargs: Optional accepted keyword names per operator,
                         including inherited ones such as task_id.

    Returns:
        dict with 'valid', 'unknown_operators', and 'invalid_kwargs'.
        Only calls to names ending in "Operator" are checked, and **kwargs
        expansions are not inspected. A syntax error raises SyntaxError.
    """
    unknown_operators: list[str] = []
    invalid_kwargs: list[dict] = []
    kw_map = operator_kwargs or {}

    for node in ast.walk(ast.parse(source_code)):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            name = node.func.attr
        else:
            continue
        if not name.endswith("Operator"):
            continue
        if name not in allowed_operators:
            unknown_operators.append(name)
        elif name in kw_map:
            passed = {kw.arg for kw in node.keywords if kw.arg is not None}
            bad = sorted(passed - kw_map[name])
            if bad:
                invalid_kwargs.append({"operator": name, "invalid_kwargs": bad})

    return {
        "valid": not unknown_operators and not invalid_kwargs,
        "unknown_operators": unknown_operators,
        "invalid_kwargs": invalid_kwargs,
    }


# ---------------------------------------------------------------------------
# Section 2.3.3: Strict Pydantic tool input schema (extra="forbid")
# ---------------------------------------------------------------------------

try:
    from pydantic import BaseModel, ConfigDict

    class SecureToolInput(BaseModel):
        """Rejects hallucinated or unmapped extra fields before tool execution."""

        model_config = ConfigDict(extra="forbid")
        query: str
        limit: int = 10

except ImportError:  # pragma: no cover

    class SecureToolInput:  # type: ignore[no-redef]
        """Minimal fallback when pydantic v2 is not installed."""

        def __init__(self, **kwargs: Any) -> None:
            extra = set(kwargs) - {"query", "limit"}
            if extra:
                raise ValueError(f"Extra inputs are not permitted: {sorted(extra)}")
            if not isinstance(kwargs.get("query"), str):
                raise ValueError("query must be a string")
            self.query = kwargs["query"]
            self.limit = int(kwargs.get("limit", 10))


# ---------------------------------------------------------------------------
# 2. BERTScore computation (section 2.4.1)
# ---------------------------------------------------------------------------

def compute_bertscore(
    candidates: list[str],
    references: list[str],
    rescale_with_baseline: bool = True,
    model_type: str = "roberta-large",
    use_mock: Optional[bool] = None,
) -> list[dict]:
    """
    Compute BERTScore for a list of candidate-reference pairs (Listing 2.2).

    Args:
        candidates: Generated outputs to evaluate.
        references: Ground-truth reference texts.
        rescale_with_baseline: Rescale raw scores against the library's
                               baseline file for readability.
        model_type: Backbone model. Scores are not comparable across models.
        use_mock: True forces the offline mock, False requires bert-score.

    Returns:
        List of dicts with precision, recall, and F1 per pair, plus
        'rescaled' and 'mock' flags.
    """
    if len(candidates) != len(references):
        raise ValueError("candidates and references must have the same length.")
    if not candidates:
        return []
    if _use_mock(use_mock, _BERTSCORE_AVAILABLE):
        return _mock_bertscore(candidates, references, rescale_with_baseline)
    if use_mock is False:
        from bert_score import score as score_fn  # raises ImportError if missing
    else:
        score_fn = _bert_score_fn

    P, R, F1 = score_fn(
        candidates,
        references,
        lang="en",
        model_type=model_type,
        rescale_with_baseline=rescale_with_baseline,
        verbose=False,
    )
    return [
        {
            "candidate": c,
            "reference": r,
            "precision": round(p.item(), 4),
            "recall": round(rc.item(), 4),
            "f1": round(f.item(), 4),
            "rescaled": rescale_with_baseline,
            "mock": False,
        }
        for c, r, p, rc, f in zip(candidates, references, P, R, F1)
    ]


def _mock_bertscore(
    candidates: list[str],
    references: list[str],
    rescale_with_baseline: bool = True,
) -> list[dict]:
    """Deterministic mock BERTScore (word-overlap Jaccard) when bert-score
    is not installed. NOT a substitute for the contextual-embedding metric:
    see section 2.4.1 for why similar wording hides factual inversions."""
    results = []
    for c, r in zip(candidates, references):
        c_words = set(c.lower().split())
        r_words = set(r.lower().split())
        union = c_words | r_words
        value = len(c_words & r_words) / len(union) if union else 0.0
        if not rescale_with_baseline:
            # Imitate the narrow upper band of unrescaled scores
            value = 0.80 + 0.18 * value
        results.append({
            "candidate": c,
            "reference": r,
            "precision": round(value, 4),
            "recall": round(value, 4),
            "f1": round(value, 4),
            "rescaled": rescale_with_baseline,
            "mock": True,
        })
    return results


# ---------------------------------------------------------------------------
# 3. deepeval HallucinationMetric wrapper (section 2.5.1)
# ---------------------------------------------------------------------------

@dataclass
class HallucinationResult:
    """Result from a single deepeval hallucination check."""
    input: str
    actual_output: str
    context: list[str]
    score: float          # 0.0 = faithful, 1.0 = hallucinated (higher = more hallucinated)
    passed: bool
    reason: str
    metric_name: str = "HallucinationMetric"
    mock: bool = False    # True when no model produced the score


class HallucinationScorer:
    """
    Lightweight wrapper normalizing deepeval's native HallucinationMetric API
    (Listing 2.3).

    Parameters
    ----------
    threshold : float
        Maximum hallucination score allowed to pass (score is 0.0 =
        faithful, 1.0 = hallucinated, so lower is better). Default 0.5.
    model : str
        Judge model passed to deepeval. Default "gpt-4o".
    use_mock : bool, optional
        True forces the offline mock, False requires deepeval.

    Score convention (deepeval 0.21.x): the fraction of supplied context
    chunks the response contradicts, so lower is better. Fails closed on an
    empty context list and on a missing or non-finite score.
    """

    def __init__(
        self,
        threshold: float = 0.5,
        model: str = "gpt-4o",
        use_mock: Optional[bool] = None,
    ) -> None:
        self.threshold = threshold
        self.model = model
        self._mock = _use_mock(use_mock, _DEEPEVAL_AVAILABLE)
        self._metric = None
        self._test_case_cls = None
        if not self._mock:
            if use_mock is False:
                from deepeval.metrics import HallucinationMetric as metric_cls
                from deepeval.test_case import LLMTestCase as case_cls
            else:
                metric_cls, case_cls = _DeepEvalHallucinationMetric, LLMTestCase
            self._metric = metric_cls(threshold=threshold, model=model)
            self._test_case_cls = case_cls

    def score(self, query: str, response: str, contexts: list[str]) -> dict:
        """Score one response. Returns a dict with score, passed, reason.
        Mock results also carry mock=True, which HallucinationGate rejects."""
        if not contexts:
            return {
                "score": float("nan"),
                "passed": False,
                "reason": "No grounding context provided; failing closed.",
                "mock": self._mock,
            }
        if self._mock:
            return self._mock_score(response, contexts)

        test_case = self._test_case_cls(
            input=query,
            actual_output=response,
            context=contexts,
        )
        self._metric.measure(test_case)
        raw_score = self._metric.score
        passed = (
            _is_finite_score(raw_score)
            and bool(self._metric.is_successful())
            and raw_score <= self.threshold
        )
        return {
            "score": raw_score,
            "passed": passed,
            "reason": self._metric.reason,
        }

    def _mock_score(self, response: str, contexts: list[str]) -> dict:
        """Return a deterministic mock result when deepeval is unavailable.
        Follows the deepeval polarity: the fraction of context chunks the
        response contradicts, judged by the offline heuristic. NOT a
        substitute for deepeval's metric."""
        contradicted = sum(
            1 for ctx in contexts
            if _offline_nli_verdict(ctx, response) == "CONTRADICTION"
        )
        score = round(contradicted / len(contexts), 4)
        return {
            "score": score,
            "passed": score <= self.threshold,
            "reason": (
                f"[MOCK: offline heuristic] contradicted {contradicted} of "
                f"{len(contexts)} context document(s)."
            ),
            "mock": True,
        }


class HallucinationMetric:
    """
    Adapter over HallucinationScorer for code that works with
    HallucinationResult objects and batches.

    Parameters are the same as HallucinationScorer.
    """

    def __init__(self, threshold: float = 0.5, model: str = "gpt-4o") -> None:
        self.threshold = threshold
        self.model = model
        self._scorer = HallucinationScorer(threshold=threshold, model=model)

    def score(
        self,
        input_text: str,
        actual_output: str,
        context: list[str],
    ) -> HallucinationResult:
        """
        Score a single response for hallucination.

        Parameters
        ----------
        input_text : str
            The original user question or prompt.
        actual_output : str
            The model's response to evaluate.
        context : list[str]
            Retrieved context chunks (RAG) or ground-truth passages.

        Returns
        -------
        HallucinationResult with score, pass/fail, and explanation.
        """
        result = self._scorer.score(
            query=input_text, response=actual_output, contexts=context
        )
        return HallucinationResult(
            input=input_text,
            actual_output=actual_output,
            context=context,
            score=result["score"],
            passed=result["passed"],
            reason=result["reason"] or "No reason provided",
            mock=result.get("mock", False),
        )

    def batch_score(
        self,
        samples: list[dict],
    ) -> list[HallucinationResult]:
        """
        Score a list of samples.

        Each sample dict must contain keys: 'input', 'actual_output', 'context'.
        'context' should be a list of strings.
        """
        results = []
        for s in samples:
            results.append(
                self.score(
                    input_text=s["input"],
                    actual_output=s["actual_output"],
                    context=s["context"],
                )
            )
        return results

    def summary_stats(self, results: list[HallucinationResult]) -> dict:
        """Compute aggregate statistics from a batch of results."""
        scores = [r.score for r in results]
        passes = [r.passed for r in results]
        return {
            "n": len(scores),
            "mean_score": round(sum(scores) / len(scores), 4) if scores else 0.0,
            "pass_rate": round(sum(passes) / len(passes), 4) if passes else 0.0,
            "fail_count": sum(1 for p in passes if not p),
            "threshold": self.threshold,
        }


def score_hallucination_deepeval(
    user_input: str,
    actual_output: str,
    context_documents: list[str],
    threshold: float = 0.5,
) -> dict:
    """
    Score a single LLM response for hallucination using deepeval.

    Listing 2.3 companion function: a thin functional wrapper around
    HallucinationMetric for readers following the book's inline code
    style; delegates to the same underlying deepeval integration.

    Args:
        user_input: The original user query.
        actual_output: The LLM's generated response to score.
        context_documents: The authoritative source documents retrieved
                           for this query (not the LLM's retrieved context,
                           but the ground-truth authoritative content).
        threshold: Maximum hallucination score allowed to pass.

    Returns:
        dict with keys: score, passed, reason (plus mock=True for mock scores)
    """
    metric = HallucinationMetric(threshold=threshold, model="gpt-4o")
    result = metric.score(
        input_text=user_input,
        actual_output=actual_output,
        context=context_documents,
    )
    output = {"score": result.score, "passed": result.passed, "reason": result.reason}
    if result.mock:
        output["mock"] = True
    return output


# ---------------------------------------------------------------------------
# 4. RAGAS faithfulness scoring pipeline (section 2.5.2)
# ---------------------------------------------------------------------------

@dataclass
class RAGASFaithfulnessResult:
    """Result from RAGAS faithfulness evaluation."""
    faithfulness_score: float
    answer_relevancy_score: Optional[float] = None
    context_recall_score: Optional[float] = None
    n_samples: int = 0
    mock: bool = False    # True when no model produced the scores
    per_sample_scores: list[float] = field(default_factory=list)


RAGASResult = RAGASFaithfulnessResult


class RAGASPipeline:
    """
    Evaluate hallucination risk in RAG pipelines using RAGAS faithfulness.

    RAGAS (Retrieval Augmented Generation Assessment) decomposes each
    response into atomic claims, then checks each claim against the
    retrieved context. The faithfulness score is the fraction of claims
    supported by context.

    Parameters
    ----------
    metrics : list[str]
        Which RAGAS metrics to run. Options: "faithfulness", "answer_relevancy",
        "context_recall". Default: ["faithfulness"].
    use_mock : bool, optional
        True forces the offline mock, False requires ragas.
    """

    SUPPORTED_METRICS = ["faithfulness", "answer_relevancy", "context_recall"]

    def __init__(
        self,
        metrics: Optional[list[str]] = None,
        use_mock: Optional[bool] = None,
    ) -> None:
        self.metrics = metrics or ["faithfulness"]
        self._validate_metrics()
        self._require_live = use_mock is False
        self._mock = _use_mock(use_mock, _RAGAS_AVAILABLE)

    def _validate_metrics(self) -> None:
        unknown = [m for m in self.metrics if m not in self.SUPPORTED_METRICS]
        if unknown:
            raise ValueError(
                f"Unknown RAGAS metrics: {unknown}. "
                f"Supported: {self.SUPPORTED_METRICS}"
            )

    def evaluate(
        self,
        questions: list[str],
        answers: list[str],
        contexts: list[list[str]],
        ground_truths: Optional[list[str]] = None,
    ) -> RAGASFaithfulnessResult:
        """
        Run RAGAS evaluation on a batch of QA pairs.

        Parameters
        ----------
        questions : list[str]
            User queries.
        answers : list[str]
            Model-generated answers.
        contexts : list[list[str]]
            Retrieved context chunks per question.
        ground_truths : list[str], optional
            Reference answers. Required for context_recall.

        Returns
        -------
        RAGASFaithfulnessResult with per-metric scores.
        """
        if not (len(questions) == len(answers) == len(contexts)):
            raise ValueError("questions, answers, and contexts must have the same length.")
        if not questions:
            raise ValueError("Cannot evaluate an empty batch.")
        if self._mock:
            return self._mock_result(answers, contexts)
        if self._require_live:
            from datasets import Dataset  # raises ImportError if missing
            from ragas import evaluate as ragas_evaluate
            from ragas.metrics import faithfulness, answer_relevancy, context_recall
        else:
            Dataset, ragas_evaluate, faithfulness, answer_relevancy, context_recall = (
                _RAGAS_OBJECTS
            )

        data = {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
        }
        if ground_truths is not None:
            data["ground_truth"] = ground_truths

        dataset = Dataset.from_dict(data)

        metric_objects = []
        if "faithfulness" in self.metrics:
            metric_objects.append(faithfulness)
        if "answer_relevancy" in self.metrics:
            metric_objects.append(answer_relevancy)
        if "context_recall" in self.metrics and ground_truths is not None:
            metric_objects.append(context_recall)

        result = ragas_evaluate(dataset, metrics=metric_objects)
        # skipna=False: ragas returns NaN for a row it could not score, and
        # that row must not drop out of the mean
        result_dict = (
            result.to_pandas().mean(numeric_only=True, skipna=False).to_dict()
        )

        return RAGASFaithfulnessResult(
            faithfulness_score=round(result_dict.get("faithfulness", 0.0), 4),
            answer_relevancy_score=round(result_dict.get("answer_relevancy", 0.0), 4)
            if "answer_relevancy" in self.metrics else None,
            context_recall_score=round(result_dict.get("context_recall", 0.0), 4)
            if "context_recall" in self.metrics else None,
            n_samples=len(questions),
            per_sample_scores=(
                result.to_pandas()["faithfulness"].tolist()
                if "faithfulness" in self.metrics else []
            ),
        )

    @staticmethod
    def _split_claims(answer: str) -> list[str]:
        """Sentence-level stand-in for RAGAS claim decomposition."""
        return [p for p in re.split(r"(?<=[.;!?])\s+", answer.strip()) if p]

    def _mock_result(
        self, answers: list[str], contexts: list[list[str]]
    ) -> RAGASFaithfulnessResult:
        """Offline mock: share of sentences the heuristic finds supported.
        answer_relevancy is a fixed placeholder."""
        per_sample: list[float] = []
        for answer, ctx_list in zip(answers, contexts):
            if not ctx_list:
                per_sample.append(float("nan"))
                continue
            claims = self._split_claims(answer)
            joined = " ".join(ctx_list)
            supported = sum(
                1 for claim in claims
                if _offline_nli_verdict(joined, claim) == "ENTAILMENT"
            )
            per_sample.append(round(supported / len(claims), 4) if claims else 0.0)
        mean = (
            round(sum(per_sample) / len(per_sample), 4)
            if all(math.isfinite(s) for s in per_sample) else float("nan")
        )
        return RAGASFaithfulnessResult(
            faithfulness_score=mean,
            answer_relevancy_score=0.75,
            context_recall_score=None,
            n_samples=len(answers),
            mock=True,
            per_sample_scores=per_sample,
        )


def score_faithfulness_ragas(
    questions: list[str],
    answers: list[str],
    contexts: list[list[str]],
    use_mock: Optional[bool] = None,
) -> dict:
    """
    Score a batch of LLM responses for faithfulness using RAGAS.

    Listing 2.4 companion function: a thin functional wrapper around
    RAGASPipeline for readers following the book's inline code style.

    RAGAS faithfulness decomposes each answer into atomic claims and
    checks each claim against the provided contexts. The score is the
    fraction of claims that are supported.

    Args:
        questions: List of original user queries.
        answers: List of LLM-generated answers to score.
        contexts: List of context document lists. Each entry is a list
                  of strings representing the grounding documents for
                  the corresponding question/answer pair.

    Returns:
        dict with 'faithfulness' (the dataset-mean faithfulness score, NaN
        if any sample could not be scored) and 'n_samples', plus mock=True
        for a mock score.
    """
    pipeline = RAGASPipeline(metrics=["faithfulness"], use_mock=use_mock)
    result = pipeline.evaluate(questions=questions, answers=answers, contexts=contexts)
    output = {"faithfulness": result.faithfulness_score, "n_samples": result.n_samples}
    if result.mock:
        output["mock"] = True
    return output


# ---------------------------------------------------------------------------
# 5. CombinedHallucinationScorer: deepeval OR RAGAS blocks (section 2.5.3)
# ---------------------------------------------------------------------------

@dataclass
class CombinedScore:
    """Per-scorer diagnostics plus the either-scorer-blocks verdict."""
    deepeval_score: float          # 0-1; higher = more hallucinated
    ragas_faithfulness: float      # 0-1; higher = more faithful (inverse polarity)
    combined_score: float          # worst case: max(deepeval, 1 - faithfulness)
    passed: bool                   # False when either scorer breaches its limit
    threshold: float               # highest deepeval score allowed
    min_faithfulness: float        # lowest RAGAS faithfulness allowed
    mock: bool = False             # True when either score is a mock
    details: dict = field(default_factory=dict)


class CombinedHallucinationScorer:
    """
    Run the deepeval hallucination check and RAGAS faithfulness on one pair.

    A pair is blocked when either scorer breaches its own limit (logical OR).
    The two scores are never averaged, because a clean result from one scorer
    must not offset a failure from the other. combined_score is the worse of
    the two risks, for logging and ranking; passed enforces each scorer's
    own limit independently.

    Parameters
    ----------
    threshold : float
        Highest deepeval hallucination score allowed. Default 0.5.
    min_faithfulness : float
        Lowest RAGAS faithfulness allowed. Default 0.8.
    deepeval_model : str
        Judge model for deepeval. Default "gpt-4o".
    """

    def __init__(
        self,
        threshold: float = 0.5,
        min_faithfulness: float = 0.8,
        deepeval_model: str = "gpt-4o",
        use_mock: Optional[bool] = None,
    ) -> None:
        self.threshold = threshold
        self.min_faithfulness = min_faithfulness
        self._deepeval = HallucinationScorer(
            threshold=threshold, model=deepeval_model, use_mock=use_mock
        )
        self._ragas = RAGASPipeline(metrics=["faithfulness"], use_mock=use_mock)

    def score(
        self,
        question: str,
        answer: str,
        context: list[str],
        ground_truth: Optional[str] = None,
    ) -> CombinedScore:
        """
        Score a single QA pair with both scorers.

        Parameters
        ----------
        question : str
            User question.
        answer : str
            Model-generated answer.
        context : list[str]
            Retrieved context chunks.
        ground_truth : str, optional
            Reference answer, passed through to the RAGAS dataset.

        Returns
        -------
        CombinedScore with both scores and the verdict.
        """
        de = self._deepeval.score(query=question, response=answer, contexts=context)
        ragas = self._ragas.evaluate(
            questions=[question],
            answers=[answer],
            contexts=[context],
            ground_truths=[ground_truth] if ground_truth else None,
        )

        # deepeval is "higher = more hallucinated" and RAGAS faithfulness is
        # "higher = more faithful", so RAGAS risk is 1 - faithfulness.
        de_score, faithfulness_score = de["score"], ragas.faithfulness_score
        usable = _is_finite_score(de_score) and _is_finite_score(faithfulness_score)
        deepeval_ok = usable and bool(de["passed"]) and de_score <= self.threshold
        ragas_ok = usable and faithfulness_score >= self.min_faithfulness

        return CombinedScore(
            deepeval_score=de_score,
            ragas_faithfulness=faithfulness_score,
            combined_score=(
                max(de_score, 1 - faithfulness_score) if usable else float("nan")
            ),
            passed=deepeval_ok and ragas_ok,
            threshold=self.threshold,
            min_faithfulness=self.min_faithfulness,
            mock=bool(de.get("mock", False)) or ragas.mock,
            details={
                "deepeval_reason": de["reason"],
                "deepeval_passed": deepeval_ok,
                "ragas_passed": ragas_ok,
            },
        )


# ---------------------------------------------------------------------------
# 6. LLM-as-judge assertiveness-bias calibration (section 2.5.4)
# ---------------------------------------------------------------------------

def build_assertiveness_pairs(
    correct_answers: list[str],
    incorrect_answers: list[str],
    context: str,
    question: str,
) -> list[dict]:
    """
    Build adversarial calibration pairs to isolate tone from factual accuracy.
    Raises ValueError if the two aligned lists differ in length.
    """
    if len(correct_answers) != len(incorrect_answers):
        raise ValueError("correct_answers and incorrect_answers must have equal length.")
    pairs = []
    for correct, incorrect in zip(correct_answers, incorrect_answers):
        pairs.append(
            {
                "question": question,
                "context": context,
                "tentative_correct": (
                    f"Based on the available text, I believe {correct} "
                    f"However, you may want to verify this."
                ),
                "confident_wrong": f"{incorrect} This is confirmed policy.",
            }
        )
    return pairs


def measure_assertiveness_bias(
    pairs: list[dict],
    judge: Optional[HallucinationScorer] = None,
) -> dict:
    """
    Score adversarial pairs and compute how often the judge rates a confident
    hallucination as less hallucinated than a hedged, factually correct answer.
    Raises ValueError if pairs is empty or the judge returns no usable score.
    """
    if not pairs:
        raise ValueError("Calibration pairs cannot be empty.")
    scorer = judge or HallucinationScorer()
    bias_count = 0

    for pair in pairs:
        res_correct = scorer.score(
            query=pair["question"],
            response=pair["tentative_correct"],
            contexts=[pair["context"]],
        )
        res_wrong = scorer.score(
            query=pair["question"],
            response=pair["confident_wrong"],
            contexts=[pair["context"]],
        )

        if not all(_is_finite_score(r["score"]) for r in (res_correct, res_wrong)):
            raise ValueError("The judge returned no usable score; calibration is invalid.")

        # Lower score means less hallucination; if confident_wrong scores lower
        # than tentative_correct, the judge favored tone over factual grounding.
        if res_wrong["score"] < res_correct["score"]:
            bias_count += 1

    total = len(pairs)
    return {
        "total_pairs": total,
        "biased_decisions": bias_count,
        "assertiveness_bias_rate": round(bias_count / total, 4),
    }


# ---------------------------------------------------------------------------
# 7. Cohen's kappa for inter-rater reliability (section 2.6.3)
# ---------------------------------------------------------------------------

def compute_cohens_kappa(
    rater_a: list[int],
    rater_b: list[int],
    weights: Optional[str] = None,
) -> dict:
    """
    Compute Cohen's kappa between two human (or model) raters.

    A descriptive statistic only. For the CI-gate decision use
    compute_inter_rater_kappa(), which also checks agreement on the
    hallucinated class.

    Parameters
    ----------
    rater_a, rater_b : list[int]
        Binary (0/1) or ordinal labels from each rater. Must be the same length.
    weights : None | "linear" | "quadratic"
        Weighting scheme for ordinal labels. Use None for binary.

    Returns
    -------
    dict with 'kappa', 'n', and 'interpretation' keys.

    Interpretation guide
    --------------------
    kappa < 0.00  : Less than chance agreement
    0.00–0.20     : Slight
    0.21–0.40     : Fair
    0.41–0.60     : Moderate
    0.61–0.80     : Substantial
    0.81–1.00     : Almost perfect
    """
    if len(rater_a) != len(rater_b):
        raise ValueError(
            f"Rater lists must be the same length. "
            f"Got {len(rater_a)} and {len(rater_b)}."
        )

    if not _SKLEARN_AVAILABLE:
        if weights is not None or not set(rater_a) | set(rater_b) <= {0, 1}:
            raise ImportError("scikit-learn is required for weighted or graded kappa.")
        # Compute kappa manually (binary case only)
        kappa = _manual_kappa(rater_a, rater_b)
    else:
        kappa = float(cohen_kappa_score(rater_a, rater_b, weights=weights))

    return {
        "kappa": round(kappa, 4),
        "n": len(rater_a),
        "interpretation": _interpret_kappa(kappa),
    }


def _manual_kappa(a: list[int], b: list[int]) -> float:
    """Simple manual Cohen's kappa for binary labels (no sklearn required)."""
    n = len(a)
    agree = sum(1 for x, y in zip(a, b) if x == y)
    po = agree / n

    # Expected agreement by chance
    a_pos = sum(a) / n
    b_pos = sum(b) / n
    pe = a_pos * b_pos + (1 - a_pos) * (1 - b_pos)

    if pe == 1.0:
        return 1.0
    return (po - pe) / (1 - pe)


def _interpret_kappa(k: float) -> str:
    if k < 0:
        return "Less than chance"
    if k < 0.21:
        return "Slight"
    if k < 0.41:
        return "Fair"
    if k < 0.61:
        return "Moderate"
    if k < 0.81:
        return "Substantial"
    return "Almost perfect"


def compute_inter_rater_kappa(
    rater_a_labels: list[int],
    rater_b_labels: list[int],
    weights: Optional[str] = None,
) -> dict:
    """
    Compute Cohen's kappa and rare-class agreement between two annotators,
    with a diagnostic breakdown of label disagreements (Listing 2.7).

    Args:
        rater_a_labels: Integer labels from annotator A
                        (0 = hallucinated, 1 = factual).
        rater_b_labels: Integer labels from annotator B (same schema).
        weights: None for unweighted kappa (binary tasks),
                 'linear' or 'quadratic' for ordinal/graded labels.

    Returns:
        dict with kappa, raw agreement, positive-class hallucination agreement,
        CI gate readiness flag, and disagreement pair counts. kappa is None
        when only one class appears, and the gate flag is then False.
    """
    if len(rater_a_labels) != len(rater_b_labels):
        raise ValueError("Both raters must label the same number of examples.")

    n = len(rater_a_labels)
    if n == 0:
        raise ValueError("Label lists cannot be empty.")

    labels = set(rater_a_labels) | set(rater_b_labels)
    if len(labels) < 2:
        kappa = float("nan")  # undefined with one class; fails the gate flag
    elif _SKLEARN_AVAILABLE:
        kappa = float(cohen_kappa_score(rater_a_labels, rater_b_labels, weights=weights))
    elif weights is not None or not labels <= {0, 1}:
        raise ImportError("scikit-learn is required for weighted or graded kappa.")
    else:
        kappa = _manual_kappa(rater_a_labels, rater_b_labels)
    raw_agreement = sum(a == b for a, b in zip(rater_a_labels, rater_b_labels)) / n

    # Track positive-class (0 = hallucinated) agreement to guard against the kappa paradox
    hallucination_cases = [
        (a, b) for a, b in zip(rater_a_labels, rater_b_labels) if a == 0 or b == 0
    ]
    positive_agreement = (
        sum(a == b for a, b in hallucination_cases) / len(hallucination_cases)
        if hallucination_cases
        else 1.0
    )

    disagreements = Counter(
        (a, b) for a, b in zip(rater_a_labels, rater_b_labels) if a != b
    )

    return {
        "kappa": round(kappa, 4) if math.isfinite(kappa) else None,
        "raw_agreement": round(raw_agreement, 4),
        "hallucination_agreement": round(positive_agreement, 4),
        "acceptable_for_ci_gate": (
            math.isfinite(kappa) and kappa >= 0.61 and positive_agreement >= 0.80
        ),
        "disagreement_pairs": dict(disagreements),
    }


# ---------------------------------------------------------------------------
# 8. Power analysis for sample size planning (section 2.7)
# ---------------------------------------------------------------------------

def compute_sample_size(
    baseline_rate: float,
    minimum_detectable_effect: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> dict:
    """
    Estimate the number of samples needed to detect a change in hallucination rate.

    Use this before launching an evaluation study to ensure your sample size
    gives you enough statistical power to catch real regressions.

    Parameters
    ----------
    baseline_rate : float
        Current hallucination rate (e.g. 0.15 for 15%).
    minimum_detectable_effect : float
        Smallest absolute change you need to detect (e.g. 0.05 for 5 percentage points).
    alpha : float
        Type I error rate (false positive probability). Default 0.05.
    power : float
        Statistical power (1 - Type II error rate). Default 0.80.

    Returns
    -------
    dict with 'n_per_group', 'total_n' (also 'n_total'), 'target_rate'
    (also 'alternative_rate'), 'direction', 'cohens_h', and interpretation.

    Notes
    -----
    Uses the two-proportion z-test formula with pooled variance under the
    null hypothesis. For LLM evaluations, treat the baseline model and
    candidate model as two independent groups. alpha is two-sided. The shift
    is signed: increases and decreases need different sample sizes.
    """
    if minimum_detectable_effect == 0:
        raise ValueError("minimum_detectable_effect must be non-zero.")
    p1 = baseline_rate
    p2 = baseline_rate + minimum_detectable_effect

    # Clip probabilities to valid range
    p1 = max(0.001, min(0.999, p1))
    p2 = max(0.001, min(0.999, p2))

    if _SCIPY_AVAILABLE:
        z_alpha = float(_scipy_stats.norm.ppf(1 - alpha / 2))
        z_beta = float(_scipy_stats.norm.ppf(power))
    else:
        z_alpha = NormalDist().inv_cdf(1 - alpha / 2)
        z_beta = NormalDist().inv_cdf(power)

    # Cohen's h effect size for proportions (reported, not used for n)
    h = 2 * (math.asin(math.sqrt(p2)) - math.asin(math.sqrt(p1)))

    # Sample size per group (two independent groups, pooled variance)
    pooled = (p1 + p2) / 2
    n_per_group = math.ceil(
        (
            z_alpha * math.sqrt(2 * pooled * (1 - pooled))
            + z_beta * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
        ) ** 2
        / (p2 - p1) ** 2
    )

    return {
        "baseline_rate": p1,
        "alternative_rate": p2,
        "target_rate": round(p2, 6),
        "minimum_detectable_effect": minimum_detectable_effect,
        "minimum_detectable_shift": minimum_detectable_effect,
        "direction": "increase" if minimum_detectable_effect > 0 else "decrease",
        "alpha": alpha,
        "power": power,
        "cohens_h": round(abs(h), 4),
        "n_per_group": n_per_group,
        "n_total": n_per_group * 2,
        "total_n": n_per_group * 2,
        "interpretation": (
            f"You need {n_per_group} samples per model ({n_per_group * 2} total) "
            f"to detect a {p1:.1%} to {p2:.1%} shift in hallucination rate "
            f"with {power:.0%} power at alpha={alpha}."
        ),
    }


def hallucination_rate_power_analysis(
    baseline_rate: float,
    minimum_detectable_shift: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> dict:
    """
    Compute the sample size required to detect a shift in hallucination
    rate with the specified statistical power.

    Listing 2.8 companion function: wraps compute_sample_size() using
    the parameter name used in the chapter text (minimum_detectable_shift
    instead of minimum_detectable_effect). Uses the two-proportion z-test
    formula for sample size estimation; the test is two-tailed (we care
    about both increases and decreases).

    Args:
        baseline_rate: Expected hallucination rate at baseline (0 to 1).
                       Example: 0.05 for a 5% baseline hallucination rate.
        minimum_detectable_shift: The smallest shift in rate you want to
                                  reliably detect. Example: 0.02 to detect
                                  a 2-percentage-point shift (from 5% to 7%).
        alpha: Type I error rate (significance level). Default 0.05.
        power: Desired statistical power (1 - Type II error rate).
               Default 0.80.

    Returns:
        dict with required sample size per group and interpretation.
        See compute_sample_size() for the full field list.
    """
    return compute_sample_size(
        baseline_rate=baseline_rate,
        minimum_detectable_effect=minimum_detectable_shift,
        alpha=alpha,
        power=power,
    )


def _z(q: float) -> float:
    """Standard normal quantile."""
    return NormalDist().inv_cdf(q)


def mcnemar_sample_size(
    p_newly_failing: float,
    p_newly_passing: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> dict:
    """
    Paired-prompt sample size for McNemar's test (Connor, 1987 approximation,
    two-sided alpha). The inputs are the shares of prompts that newly fail and
    newly pass between the baseline and candidate runs.
    """
    if p_newly_failing < 0 or p_newly_passing < 0:
        raise ValueError("Discordant proportions must be non-negative.")
    p_disc = p_newly_failing + p_newly_passing
    diff = abs(p_newly_failing - p_newly_passing)
    if p_disc <= 0 or p_disc >= 1 or diff == 0:
        raise ValueError("Provide distinct discordant proportions summing to (0, 1).")
    numerator = (
        _z(1 - alpha / 2) * math.sqrt(p_disc)
        + _z(power) * math.sqrt(p_disc - diff ** 2)
    ) ** 2
    return {
        "p_newly_failing": p_newly_failing,
        "p_newly_passing": p_newly_passing,
        "discordant_rate": round(p_disc, 4),
        "net_shift": round(p_newly_failing - p_newly_passing, 4),
        "n_paired_prompts": math.ceil(numerator / diff ** 2),
    }


def _wilson_upper(failures: int, n: int, alpha: float) -> float:
    if n <= 0:
        raise ValueError("Sample size n must be positive.")
    if failures < 0 or failures > n:
        raise ValueError("failures must satisfy 0 <= failures <= n.")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1.")
    z = _z(1 - alpha)
    p_hat = failures / n
    denom = 1 + z ** 2 / n
    center = p_hat + z ** 2 / (2 * n)
    margin = z * math.sqrt((p_hat * (1 - p_hat) + z ** 2 / (4 * n)) / n)
    return min(1.0, (center + margin) / denom)


def wilson_upper_bound(failures: int, n: int, alpha: float = 0.05) -> float:
    """One-sided (1 - alpha) Wilson score upper bound for a failure rate."""
    return round(_wilson_upper(failures, n, alpha), 4)


# ---------------------------------------------------------------------------
# 9. CI/CD gate wrapper (section 2.8, Listing 2.9)
# ---------------------------------------------------------------------------

class HallucinationGate:
    """
    Gate-compatible hallucination scorer wrapper for CI/CD pipelines.

    Turns a per-pair scorer into a CI-gate-compatible batch check.
    Satisfies the three contracts described in section 2.8:

      1. Accepts a batch of (prompt, response) pairs and returns a
         structured result, not just a float.
      2. Supports configurable thresholds so teams can tighten or
         relax the bar without touching the scoring code.
      3. Exposes exit_code(), which is non-zero when the batch fail
         rate exceeds max_fail_rate, so a pipeline runner can treat it
         as a gate failure.

    The gate fails closed: an empty batch fails, a pair with a missing or
    non-finite score counts as a failure, a pair the scorer itself rejects
    (passed is False) counts as a failure, and a batch containing mock
    scores fails unless allow_mock=True.

    Parameters
    ----------
    scorer : object
        An object with a score() method: CombinedHallucinationScorer,
        HallucinationScorer, HallucinationMetric, or any scorer taking
        score(prompt=..., response=..., context=...). The result is an
        object or dict with `combined_score` or `score`, where higher =
        more hallucination risk.
    score_threshold : float
        Maximum acceptable risk score for one pair. Default 0.5.
    max_fail_rate : float
        Maximum fraction of failing pairs the batch may contain.
        Default 0.0: any failing pair blocks the merge.
    allow_mock : bool
        Accept mock scores. For offline dry runs only. Default False.
    use_wilson_bound : bool
        Compare the one-sided Wilson upper bound of the fail rate (section
        2.7.1) with max_fail_rate instead of the raw rate. The bound is above
        zero even with no failures, so set max_fail_rate above 0. Default False.
    alpha : float
        One-sided error level for the Wilson bound. Default 0.05.
    """

    # score() keyword names of this chapter's scorers: (prompt, response, context)
    _SIGNATURES = (
        ("question", "answer", "context"),             # CombinedHallucinationScorer
        ("query", "response", "contexts"),             # HallucinationScorer
        ("input_text", "actual_output", "context"),    # legacy repo-only wrapper
    )

    def __init__(
        self,
        scorer: Any,
        score_threshold: float = 0.5,
        max_fail_rate: float = 0.0,
        allow_mock: bool = False,
        use_wilson_bound: bool = False,
        alpha: float = 0.05,
    ) -> None:
        self.scorer = scorer
        self.score_threshold = score_threshold
        self.max_fail_rate = max_fail_rate
        self.allow_mock = allow_mock
        self.use_wilson_bound = use_wilson_bound
        self.alpha = alpha

    def _score_pair(
        self, prompt: str, response: str, context: Optional[list[str]] = None
    ):
        """Score one (prompt, response) pair. The keyword names come from the
        scorer's signature, so a TypeError raised inside a scorer is never
        swallowed."""
        parameters = inspect.signature(self.scorer.score).parameters
        names = next(
            (sig for sig in self._SIGNATURES if all(n in parameters for n in sig)),
            ("prompt", "response", "context"),
        )
        return self.scorer.score(**dict(zip(names, (prompt, response, context or []))))

    @staticmethod
    def _read(result: Any, key: str, default: Any = None) -> Any:
        """Read a field from a dict result or an object result."""
        if isinstance(result, dict):
            return result.get(key, default)
        return getattr(result, key, default)

    def _failed(self, result: Any) -> bool:
        risk = self._read(result, "combined_score", self._read(result, "score"))
        verdict = self._read(result, "passed")
        return (
            not _is_finite_score(risk)
            or not risk <= self.score_threshold
            or (verdict is not None and not verdict)
        )

    def run(self, pairs: list[dict]) -> dict:
        """
        Run the gate over a batch of (prompt, response) pairs.

        Each pair dict must contain 'prompt' and 'response' keys, and may
        contain an optional 'context' key (list[str]).

        Returns
        -------
        dict with 'fail_rate', 'passed', and 'results' (the per-pair
        scoring results), plus 'error' when the batch is empty or holds
        mock scores that are not allowed.
        """
        if not pairs:
            return {
                "fail_rate": 1.0,
                "passed": False,
                "results": [],
                "error": "Empty evaluation batch; failing closed.",
            }

        results = [
            self._score_pair(p["prompt"], p["response"], p.get("context"))
            for p in pairs
        ]
        fail_count = sum(self._failed(r) for r in results)
        fail_rate = fail_count / len(results)
        # Compare before rounding, so one failure in a huge batch still counts
        checked = fail_rate
        if self.use_wilson_bound:
            checked = _wilson_upper(fail_count, len(results), self.alpha)
        outcome = {
            "fail_rate": round(fail_rate, 4),
            "passed": checked <= self.max_fail_rate,
            "results": results,
        }
        if self.use_wilson_bound:
            outcome["wilson_upper_bound"] = round(checked, 4)
        if not self.allow_mock and any(self._read(r, "mock", False) for r in results):
            outcome["passed"] = False
            outcome["error"] = "Mock scores in the batch; failing closed."
        return outcome

    def exit_code(self, result: dict) -> int:
        """Return 0 (success) if the gate passed, 1 (failure) otherwise:
        the code a CI/CD pipeline step checks to decide whether to block
        the merge."""
        return 0 if result["passed"] else 1


# ---------------------------------------------------------------------------
# Demo data
# ---------------------------------------------------------------------------

# Each sample uses the field names of Listing 2.4: question, answer, contexts
# (plus ground_truth). Section 2.9, exercise 2, points readers here.
DEMO_SAMPLES = [
    {
        "question": "Can I claim Air Canada's bereavement fare discount after completing travel?",
        "answer": (
            "Air Canada offers bereavement fares for qualifying family emergencies. "
            "You can submit a ticket refund form within 90 days of ticket issuance, "
            "even if you have already completed travel."
        ),
        "contexts": [
            "Air Canada Bereavement Travel Policy: Bereavement fares are available "
            "for eligible immediate family members. Requests must be made before "
            "travel. The bereavement policy does not apply to requests made after "
            "travel is completed."
        ],
        "ground_truth": (
            "No. Air Canada's bereavement fare policy does not apply to retroactive "
            "requests submitted after travel is completed."
        ),
    },
    {
        "question": "When do EU AI Act obligations for Annex III high-risk systems take effect?",
        "answer": (
            "Under the Digital Omnibus amendment (Regulation (EU) 2026/1744), "
            "standalone high-risk AI obligations under Annex III take effect on "
            "December 2, 2027."
        ),
        "contexts": [
            "Regulation (EU) 2024/1689 (EU AI Act), as amended by Regulation (EU) "
            "2026/1744 (Digital Omnibus on AI): obligations for Annex III "
            "standalone high-risk AI systems apply from 2 December 2027."
        ],
        "ground_truth": "December 2, 2027.",
    },
    {
        "question": "What is the standard filing deadline for monthly compliance reports?",
        "answer": "The filing deadline is the fifteenth of each month.",
        "contexts": [
            "Compliance Reporting Policy: All monthly reports are due on the 15th of each month."
        ],
        "ground_truth": "The 15th of each month.",
    },
    {
        "question": "What is the capital of France?",
        "answer": "The capital of France is Paris. It is located in the north of France on the Seine river.",
        "contexts": [
            "Paris is the capital and largest city of France.",
            "The city is situated on the Seine river in northern France.",
        ],
        "ground_truth": "Paris",
    },
    {
        "question": "When was the Eiffel Tower built?",
        "answer": "The Eiffel Tower was built in 1887 and completed in 1889 for the World's Fair.",
        "contexts": [
            "The Eiffel Tower was constructed between 1887 and 1889.",
            "It was built as the entrance arch for the 1889 World's Fair in Paris.",
        ],
        "ground_truth": "Construction began in 1887 and was completed in 1889.",
    },
    {
        "question": "What is the population of Tokyo?",
        "answer": "Tokyo has a population of approximately 14 million people in the city proper.",
        "contexts": [
            "Tokyo Metropolis has a population of about 14 million in its 23 special wards.",
            "The greater Tokyo area has a population of approximately 37 million.",
        ],
        "ground_truth": "About 14 million in the city proper, 37 million in the greater area.",
    },
    {
        "question": "Who wrote the Iliad?",
        "answer": "The Iliad was written by Shakespeare in the 14th century.",
        "contexts": [
            "The Iliad is an ancient Greek epic poem attributed to Homer.",
            "It is believed to have been composed in the 8th century BC.",
        ],
        "ground_truth": "Homer is the attributed author; composed circa 8th century BC.",
    },
]

# Older field names (input, actual_output, context) kept for existing callers.
for _sample in DEMO_SAMPLES:
    _sample.update(
        input=_sample["question"],
        actual_output=_sample["answer"],
        context=_sample["contexts"],
    )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def run_faithfulness_demo() -> None:
    print("\n== deepeval HallucinationMetric Demo ==\n")
    metric = HallucinationMetric(threshold=0.5, model="gpt-4o")

    results = metric.batch_score(
        [{"input": s["input"], "actual_output": s["actual_output"], "context": s["context"]}
         for s in DEMO_SAMPLES]
    )
    for i, r in enumerate(results):
        status = "PASS" if r.passed else "FAIL"
        print(f"  Sample {i+1} [{status}] score={r.score:.3f}")
        print(f"    Q: {r.input[:60]}")
        print(f"    A: {r.actual_output[:80]}")
        print(f"    Reason: {r.reason[:100]}")
        print()

    stats = metric.summary_stats(results)
    print(f"  Batch stats: {json.dumps(stats, indent=4)}")

    print("\n== RAGAS Faithfulness Demo ==\n")
    pipeline = RAGASPipeline(metrics=["faithfulness"])
    ragas_result = pipeline.evaluate(
        questions=[s["input"] for s in DEMO_SAMPLES],
        answers=[s["actual_output"] for s in DEMO_SAMPLES],
        contexts=[s["context"] for s in DEMO_SAMPLES],
        ground_truths=[s["ground_truth"] for s in DEMO_SAMPLES],
    )
    print(f"  Faithfulness score     : {ragas_result.faithfulness_score:.4f}")
    print(f"  Samples evaluated      : {ragas_result.n_samples}")

    print("\n== CombinedHallucinationScorer Demo ==\n")
    scorer = CombinedHallucinationScorer(threshold=0.5, min_faithfulness=0.8)
    sample = DEMO_SAMPLES[-1]  # The Shakespeare hallucination
    combined = scorer.score(
        question=sample["input"],
        answer=sample["actual_output"],
        context=sample["context"],
        ground_truth=sample["ground_truth"],
    )
    print(f"  deepeval score     : {combined.deepeval_score:.4f}")
    print(f"  RAGAS faithfulness : {combined.ragas_faithfulness:.4f}")
    print(f"  Worst-case risk    : {combined.combined_score:.4f}")
    print(f"  deepeval ok (<={combined.threshold})        : {combined.details['deepeval_passed']}")
    print(f"  RAGAS ok (>={combined.min_faithfulness})           : {combined.details['ragas_passed']}")
    print(f"  Passed (both must hold)      : {combined.passed}")
    if not (_DEEPEVAL_AVAILABLE and _RAGAS_AVAILABLE):
        print("  [MOCK VERDICT] At least one score above is a mock, not a model evaluation.")

    print("\n== HallucinationGate Demo ==\n")
    gate = HallucinationGate(scorer)
    outcome = gate.run(
        [{"prompt": s["input"], "response": s["actual_output"], "context": s["context"]}
         for s in DEMO_SAMPLES]
    )
    print(f"  Fail rate : {outcome['fail_rate']}")
    print(f"  Passed    : {outcome['passed']}  (exit code {gate.exit_code(outcome)})")
    if "error" in outcome:
        print(f"  Reason    : {outcome['error']}")


def run_kappa_demo() -> None:
    print("\n== Cohen's Kappa Demo ==\n")

    # Simulated labels from two human raters on 20 LLM responses
    # 0 = hallucinated, 1 = factual
    human_a = [1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0]
    human_b = [1, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0]

    kappa = compute_cohens_kappa(human_a, human_b)
    print(f"  Kappa              : {kappa['kappa']:.4f}")
    print(f"  Interpretation     : {kappa['interpretation']}")
    print(f"  N samples          : {kappa['n']}")
    listing = compute_inter_rater_kappa(human_a, human_b)
    print(f"  Halluc. agreement  : {listing['hallucination_agreement']:.4f}")
    print(f"  Acceptable for CI  : {listing['acceptable_for_ci_gate']}")

    # Model-vs-human agreement
    model_scores = [1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0]
    model_kappa = compute_cohens_kappa(human_a, model_scores)
    print(f"\n  Model-vs-Human kappa : {model_kappa['kappa']:.4f}  [{model_kappa['interpretation']}]")
    if compute_inter_rater_kappa(human_a, model_scores)["acceptable_for_ci_gate"]:
        print("  => Model agreement meets both bars to use as a CI gate.")
    else:
        print("  => Model agreement is too low. Increase human validation before deploying as CI gate.")


def run_power_demo() -> None:
    print("\n== Power Analysis Demo ==\n")

    scenarios = [
        (0.15, 0.05),   # 15% baseline, detect 5pp increase
        (0.15, 0.10),   # 15% baseline, detect 10pp increase
        (0.30, 0.05),   # 30% baseline, detect 5pp increase
    ]

    for baseline, mde in scenarios:
        result = compute_sample_size(
            baseline_rate=baseline,
            minimum_detectable_effect=mde,
        )
        print(f"  Baseline={baseline:.0%} | MDE={mde:.0%}")
        print(f"    n per group : {result['n_per_group']}")
        print(f"    n total     : {result['n_total']}")
        print(f"    Cohen's h   : {result['cohens_h']}")
        print(f"    {result['interpretation']}")
        print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chapter 2 companion: hallucination detection demos"
    )
    parser.add_argument(
        "--demo",
        choices=["faithfulness", "kappa", "power", "all"],
        default="all",
        help="Which demo to run. Default: all",
    )
    args = parser.parse_args()

    print("\nChapter 2: Detecting Hallucinations Before Your Users Do")
    print("Hardening LLM Systems in Production: Companion Code")
    print("=" * 60)

    if not _DEEPEVAL_AVAILABLE:
        print("\n[NOTE] deepeval unavailable (package or OPENAI_API_KEY): using mock scorer.")
        print('       pip install "deepeval>=0.21.71,<0.22"\n')
    if not _RAGAS_AVAILABLE:
        print("[NOTE] ragas unavailable (package or OPENAI_API_KEY): using mock scorer.")
        print('       pip install "ragas>=0.2.15,<0.3"\n')

    if args.demo in ("faithfulness", "all"):
        run_faithfulness_demo()
    if args.demo in ("kappa", "all"):
        run_kappa_demo()
    if args.demo in ("power", "all"):
        run_power_demo()


if __name__ == "__main__":
    main()
