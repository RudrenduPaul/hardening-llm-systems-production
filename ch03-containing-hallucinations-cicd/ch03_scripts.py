"""
Chapter 3: Containing Hallucinations as a CI/CD-Blocking Metric
Hardening LLM Systems in Production: Companion Code
Author: Rudrendu Paul | https://orcid.org/0009-0008-0141-4690

One rate-based gate (HallucinationCIGate), fail-closed defaults unless
allow_mock=True, dated model snapshots, and NLI claim verification.

Usage:
    python ch03_scripts.py                  # all offline demos (mock collaborators)
    python ch03_scripts.py --gate           # CI gate, live Chapter 2 scorer
    python ch03_scripts.py --gate --allow-mock
    python ch03_scripts.py --ci-gate | --consistency | --claims | --shadow
    python ch03_scripts.py --prompt-version | --canary-sizing | --gen-yaml
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import re
import sys
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from scipy.stats import norm

try:
    from pydantic import BaseModel as _PydanticBaseModel

    _PYDANTIC_AVAILABLE = True
except ImportError:
    _PYDANTIC_AVAILABLE = False

DEFAULT_MODEL_SNAPSHOT = "gpt-4o-mini-2024-07-18"
DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-base"


# ---------------------------------------------------------------------------
# Statistical helpers (Sections 3.6 and 3.7.1)
# ---------------------------------------------------------------------------


def wilson_upper_bound(
    failures: int,
    n_samples: int,
    confidence: float = 0.95,
) -> float:
    """Compute the one-sided Wilson score upper confidence bound.

    Used by HallucinationCIGate so a run passes only when we are `confidence`
    confident (default 95%) that the true hallucination rate is at or below
    the configured threshold.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    if failures < 0 or failures > n_samples:
        raise ValueError("failures must satisfy 0 <= failures <= n_samples.")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be strictly between 0 and 1.")

    z = float(norm.ppf(confidence))
    p_hat = failures / n_samples
    denom = 1.0 + (z**2) / n_samples
    center = p_hat + (z**2) / (2.0 * n_samples)
    margin = z * math.sqrt(
        (p_hat * (1.0 - p_hat) + (z**2) / (4.0 * n_samples)) / n_samples
    )
    return min(1.0, (center + margin) / denom)


def canary_window_sizing(
    baseline_rate: float,
    detectable_shift: float,
    total_qph: int,
    canary_fraction: float = 0.05,
    alpha: float = 0.05,
    power: float = 0.80,
) -> dict[str, Any]:
    """Compute the canary window duration required for statistical power.

    Uses a two-sided pooled two-proportion z-test to determine the canary
    sample size needed to detect a shift from `baseline_rate` to
    `baseline_rate + detectable_shift`.
    """
    if not (0.0 < baseline_rate < 1.0):
        raise ValueError("baseline_rate must be between 0 and 1.")
    if detectable_shift <= 0.0 or baseline_rate + detectable_shift >= 1.0:
        raise ValueError("baseline_rate + detectable_shift must be in (0, 1).")
    if total_qph <= 0:
        raise ValueError("total_qph must be positive.")
    if not (0.0 < canary_fraction <= 1.0):
        raise ValueError("canary_fraction must be in (0, 1].")

    p1 = baseline_rate
    p2 = baseline_rate + detectable_shift
    p_pooled = (p1 + p2) / 2.0
    z_alpha = float(norm.ppf(1.0 - alpha / 2.0))
    z_power = float(norm.ppf(power))

    numerator = (
        z_alpha * math.sqrt(2.0 * p_pooled * (1.0 - p_pooled))
        + z_power * math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))
    )
    n_required = math.ceil((numerator / (p2 - p1)) ** 2)
    canary_qph = total_qph * canary_fraction
    window_hours = round(n_required / canary_qph, 2)

    return {
        "baseline_rate": baseline_rate,
        "target_rate": round(p2, 6),
        "detectable_shift": detectable_shift,
        "n_required": n_required,
        "canary_qph": canary_qph,
        "window_hours": window_hours,
    }


# ---------------------------------------------------------------------------
# Unified CI/CD Gate (Listings 3.2 and 3.7)
# ---------------------------------------------------------------------------


if _PYDANTIC_AVAILABLE:

    class GateConfig(_PydanticBaseModel):
        """Configuration for the unified rate-based hallucination CI/CD gate."""

        threshold: float = 0.05  # Max acceptable hallucination rate
        item_risk_threshold: float = 0.50  # Per-sample risk cutoff for flagging
        confidence: float = 0.95  # One-sided Wilson UCB confidence level
        use_wilson_bound: bool = True  # Gate on Wilson UCB (False = point rate)
        sample_size: int = 100  # Examples per eval pass
        concurrency: int = 20  # Bounded parallel workers
        max_reruns: int = 2  # Up to 3 total attempts (best of 3)
        rerun_pass_count: int = 2  # Passes needed to clear flaky runs
        baseline_drift_threshold: float = 0.02  # Alert if rate shifts > 2pp
        baseline_file: str = ".hallucination_baseline.json"
        golden_dataset: str = "data/golden_dataset_ci.jsonl"
        model: str = DEFAULT_MODEL_SNAPSHOT
        judge_model: str = DEFAULT_MODEL_SNAPSHOT
        report_path: str = "reports/gate_report.json"

else:

    @dataclass
    class GateConfig:  # type: ignore[no-redef]
        """Dataclass fallback with identical field names and defaults."""

        threshold: float = 0.05
        item_risk_threshold: float = 0.50
        confidence: float = 0.95
        use_wilson_bound: bool = True
        sample_size: int = 100
        concurrency: int = 20
        max_reruns: int = 2
        rerun_pass_count: int = 2
        baseline_drift_threshold: float = 0.02
        baseline_file: str = ".hallucination_baseline.json"
        golden_dataset: str = "data/golden_dataset_ci.jsonl"
        model: str = DEFAULT_MODEL_SNAPSHOT
        judge_model: str = DEFAULT_MODEL_SNAPSHOT
        report_path: str = "reports/gate_report.json"


@dataclass
class SampleEvaluation:
    """Per-sample scoring record for diagnostic PR reporting."""

    question: str
    answer: str
    risk_score: float
    flagged: bool
    rationale: str = ""


@dataclass
class GateRunResult:
    """Outcome of a single evaluation pass inside HallucinationCIGate."""

    passed: bool
    hallucination_rate: float
    upper_confidence_bound: float
    threshold: float
    n_samples: int
    flagged_count: int
    top_failures: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class GateResult:
    """Final outcome of HallucinationCIGate across retries and drift checks."""

    passed: bool
    hallucination_rate: float
    upper_confidence_bound: float
    threshold: float
    n_samples: int
    flagged_count: int
    attempts: int
    passes: int
    flaky_warning: bool = False
    drift_alert: Optional[str] = None
    top_failures: list[dict[str, Any]] = field(default_factory=list)
    run_history: list[dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None

    @property
    def summary_line(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return (
            f"[{status}] rate={self.hallucination_rate:.2%} "
            f"(95% UCB={self.upper_confidence_bound:.2%}, "
            f"limit={self.threshold:.2%}, "
            f"flagged={self.flagged_count}/{self.n_samples}, "
            f"attempts={self.attempts})"
        )


def risk_to_flagged_adapter(
    risk_scorer: Callable[[str, str, list[str]], float],
    item_risk_threshold: float = 0.50,
) -> Callable[[str, str, list[str]], tuple[float, str]]:
    """Adapt a float risk scorer (risk in [0, 1]) to the gate.

    The scorer returns per-sample risk where higher is worse. This
    adapter preserves that risk direction and adds a short diagnostic rationale.
    """

    def _wrapped(question: str, answer: str, context: list[str]) -> tuple[float, str]:
        risk = float(risk_scorer(question, answer, context))
        rationale = (
            f"Risk {risk:.2f} >= {item_risk_threshold:.2f} cutoff."
            if risk >= item_risk_threshold
            else f"Risk {risk:.2f} within {item_risk_threshold:.2f} cutoff."
        )
        return risk, rationale

    return _wrapped


def _deterministic_mock_risk_scorer(
    question: str,
    answer: str,
    context: list[str],
) -> tuple[float, str]:
    """Deterministic offline scorer for local demos ONLY (requires allow_mock=True)."""
    ctx_tokens = set(re.findall(r"[a-z0-9]+", " ".join(context).lower()))
    ans_tokens = set(re.findall(r"[a-z0-9]+", answer.lower()))
    if not ans_tokens:
        return 0.0, "Empty answer (mock scorer)."
    overlap = len(ans_tokens & ctx_tokens) / len(ans_tokens)
    risk = round(1.0 - overlap, 4)
    rationale = f"Mock token-ungrounded ratio {risk:.2f} (demo mode only)."
    return risk, rationale


class HallucinationCIGate:
    """Unified rate-based CI/CD hallucination gate (Listings 3.2 and 3.7).

    Enforces a maximum acceptable hallucination rate with:
    - Fail-closed defaults (requires a real scorer unless allow_mock=True)
    - Bounded-concurrency async batch scoring (Section 3.1.2)
    - One-sided 95% Wilson upper confidence bound gating (Section 3.7.1)
    - Best-of-three rerun policy for noisy LLM judges (Section 3.7.2)
    - Historical baseline drift alerts without loosening the threshold (3.7.3)
    - Structured diagnostic JSON report with top failing examples (3.7.4)
    """

    def __init__(
        self,
        config: Optional[GateConfig] = None,
        scorer: Optional[Callable[[str, str, list[str]], Any]] = None,
        allow_mock: bool = False,
        exit_on_fail: bool = True,
        threshold: Optional[float] = None,
        item_risk_threshold: Optional[float] = None,
        concurrency: Optional[int] = None,
    ) -> None:
        self.config = config or GateConfig()
        overrides = {
            "threshold": threshold,
            "item_risk_threshold": item_risk_threshold,
            "concurrency": concurrency,
        }
        for name, value in overrides.items():
            if value is not None:
                setattr(self.config, name, value)
        if not 1 <= self.config.rerun_pass_count <= self.config.max_reruns + 1:
            raise ValueError("rerun_pass_count must be between 1 and max_reruns + 1.")
        if scorer is None:
            if not allow_mock:
                raise ValueError(
                    "HallucinationCIGate requires a production `scorer` callable "
                    "(fail-closed default). Pass `allow_mock=True` only for local "
                    "offline demos."
                )
            self.scorer: Callable[[str, str, list[str]], Any] = (
                _deterministic_mock_risk_scorer
            )
        else:
            self.scorer = scorer
        self.exit_on_fail = exit_on_fail

    def _score_one(self, sample: dict[str, Any]) -> SampleEvaluation:
        raw = self.scorer(
            sample["question"],
            sample["answer"],
            sample.get("context", []),
        )
        if isinstance(raw, tuple):
            risk, rationale = float(raw[0]), str(raw[1])
        else:
            risk = float(raw)
            rationale = (
                f"Risk score {risk:.2f} exceeded per-item cutoff "
                f"{self.config.item_risk_threshold:.2f}."
                if risk >= self.config.item_risk_threshold
                else ""
            )
        if not 0.0 <= risk <= 1.0:  # invalid or NaN counts as hallucinated
            risk, rationale = 1.0, "Scorer returned an invalid score."
        flagged = risk >= self.config.item_risk_threshold
        return SampleEvaluation(
            question=sample["question"],
            answer=sample["answer"],
            risk_score=risk,
            flagged=flagged,
            rationale=rationale,
        )

    async def evaluate_batch_async(
        self,
        samples: list[dict[str, Any]],
    ) -> list[SampleEvaluation]:
        """Score a batch concurrently up to `config.concurrency` workers."""
        sem = asyncio.Semaphore(max(1, self.config.concurrency))

        async def _bounded(sample: dict[str, Any]) -> SampleEvaluation:
            async with sem:
                return await asyncio.to_thread(self._score_one, sample)

        return list(await asyncio.gather(*(_bounded(s) for s in samples)))

    def _run_single_pass(self, samples: list[dict[str, Any]]) -> GateRunResult:
        if not samples:
            raise ValueError("Test suite cannot be empty.")

        try:
            asyncio.get_running_loop()
            evals = [self._score_one(s) for s in samples]
        except RuntimeError:
            evals = asyncio.run(self.evaluate_batch_async(samples))

        n_samples = len(evals)
        flagged_evals = [e for e in evals if e.flagged]
        flagged_count = len(flagged_evals)
        rate = flagged_count / n_samples
        ucb = wilson_upper_bound(
            flagged_count,
            n_samples,
            confidence=self.config.confidence,
        )
        metric_to_check = ucb if self.config.use_wilson_bound else rate
        passed = metric_to_check <= self.config.threshold

        top_failures = [
            asdict(e)
            for e in sorted(
                flagged_evals, key=lambda x: x.risk_score, reverse=True
            )[:5]
        ]
        return GateRunResult(
            passed=passed,
            hallucination_rate=rate,
            upper_confidence_bound=ucb,
            threshold=self.config.threshold,
            n_samples=n_samples,
            flagged_count=flagged_count,
            top_failures=top_failures,
        )

    def check(self, test_suite: list[dict[str, Any]]) -> GateRunResult:
        """One scoring pass; exit 1 on breach (Listing 3.2)."""
        result = self._run_single_pass(test_suite)
        if not result.passed and self.exit_on_fail:
            sys.exit(1)
        return result

    def _check_baseline_drift(self, observed_rate: float) -> Optional[str]:
        baseline_path = Path(self.config.baseline_file)
        if not baseline_path.exists():
            return None
        try:
            data = json.loads(baseline_path.read_text(encoding="utf-8"))
            prev_rate = float(data.get("baseline_rate", data.get("hallucination_rate")))
        except (OSError, KeyError, ValueError, TypeError):
            return None
        delta = observed_rate - prev_rate
        if abs(delta) > self.config.baseline_drift_threshold:
            direction = "increased" if delta > 0 else "decreased"
            return (
                f"Baseline drift alert: hallucination rate {direction} by "
                f"{abs(delta):.2%} (previous={prev_rate:.2%}, "
                f"current={observed_rate:.2%}, model={self.config.model}). "
                "Verify model snapshot pin; do not loosen acceptance threshold."
            )
        return None

    def save_baseline(self, observed_rate: float) -> None:
        """Persist a verified baseline rate for future drift detection."""
        baseline_path = Path(self.config.baseline_file)
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "baseline_rate": observed_rate,
            "model": self.config.model,
            "judge_model": self.config.judge_model,
        }
        baseline_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    update_baseline = save_baseline

    def _write_report(self, result: GateResult) -> None:
        if not self.config.report_path:
            return
        report_file = Path(self.config.report_path)
        report_file.parent.mkdir(parents=True, exist_ok=True)
        report_file.write_text(
            json.dumps(asdict(result), indent=2),
            encoding="utf-8",
        )

    def run(
        self,
        test_suite: list[dict[str, Any]],
        write_report: bool = False,
    ) -> GateResult:
        """Execute up to max_reruns + 1 passes with early-stop majority voting."""
        if not test_suite:
            raise ValueError("test_suite cannot be empty.")

        max_attempts = self.config.max_reruns + 1
        needed_passes = self.config.rerun_pass_count
        max_failures = max_attempts - needed_passes + 1

        passes = 0
        failures = 0
        history: list[GateRunResult] = []
        slice_size = min(self.config.sample_size, len(test_suite))

        for attempt in range(max_attempts):
            if len(test_suite) > slice_size:
                start = (attempt * slice_size) % len(test_suite)
                batch = [
                    test_suite[(start + i) % len(test_suite)]
                    for i in range(slice_size)
                ]
            else:
                batch = test_suite

            run_res = self._run_single_pass(batch)
            history.append(run_res)
            if run_res.passed:
                passes += 1
            else:
                failures += 1

            if passes >= needed_passes or failures >= max_failures:
                break

        final_passed = passes >= needed_passes
        flaky_warning = final_passed and failures > 0
        mean_rate = sum(r.hallucination_rate for r in history) / len(history)
        last = history[-1]
        drift_alert = self._check_baseline_drift(mean_rate)

        result = GateResult(
            passed=final_passed,
            hallucination_rate=mean_rate,
            upper_confidence_bound=last.upper_confidence_bound,
            threshold=self.config.threshold,
            n_samples=last.n_samples,
            flagged_count=last.flagged_count,
            attempts=len(history),
            passes=passes,
            flaky_warning=flaky_warning,
            drift_alert=drift_alert,
            top_failures=last.top_failures,
            run_history=[asdict(r) for r in history],
        )
        if write_report:
            self._write_report(result)
        return result

    def enforce(
        self,
        test_suite: list[dict[str, Any]],
        write_report: bool = True,
    ) -> GateResult:
        """Run the gate, print diagnostics, and exit(1) on failure if configured."""
        result = self.run(test_suite, write_report=write_report)
        print(result.summary_line)
        if result.flaky_warning:
            print(
                f"WARNING: Gate cleared with {result.passes}/{result.attempts} "
                "passes. Inspect sampling variance or judge stability."
            )
        if result.drift_alert:
            print(f"DRIFT ALERT: {result.drift_alert}")
        if not result.passed and self.exit_on_fail:
            sys.exit(1)
        return result


# ---------------------------------------------------------------------------
# Prompt versioning helper (Section 3.2.1)
# ---------------------------------------------------------------------------


def hash_prompt(prompt: str) -> str:
    """Return a short deterministic SHA-256 prefix for a system prompt."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]


def _mock_completion(
    query: str,
    system_prompt: str,
    model: str,
    temperature: float,
) -> str:
    return f"Mock response ({model}) for: {query}"


def evaluate_prompt_version(
    system_prompt: str,
    golden_examples: list[dict[str, Any]],
    threshold: float = 0.05,
    item_risk_threshold: float = 0.50,
    model: str = DEFAULT_MODEL_SNAPSHOT,
    completion_fn: Optional[Callable[[str, str, str, float], str]] = None,
    scorer: Optional[Callable[[str, str, list[str]], Any]] = None,
    allow_mock: bool = False,
) -> dict[str, Any]:
    """Evaluate a hashed system prompt against the golden dataset.

    Fails closed if `completion_fn` or `scorer` is omitted unless
    `allow_mock=True` is passed explicitly for local offline testing.
    """
    if completion_fn is None:
        if not allow_mock:
            raise ValueError(
                "completion_fn is required (pass allow_mock=True for offline demos)."
            )
        completion_fn = _mock_completion

    if scorer is None:
        if not allow_mock:
            raise ValueError(
                "scorer is required (pass allow_mock=True for offline demos)."
            )
        scorer = _deterministic_mock_risk_scorer

    if not golden_examples:
        raise ValueError("golden_examples cannot be empty.")

    flagged = 0
    for ex in golden_examples:
        prompt_text = system_prompt.format(**ex.get("vars", {}))
        answer = completion_fn(ex["query"], prompt_text, model, 0.0)
        raw = scorer(ex["query"], answer, ex.get("context", []))
        risk = float(raw[0]) if isinstance(raw, tuple) else float(raw)
        if not 0.0 <= risk <= 1.0 or risk >= item_risk_threshold:
            flagged += 1

    n = len(golden_examples)
    rate = flagged / n
    ucb = wilson_upper_bound(flagged, n)
    return {
        "prompt_hash": hash_prompt(system_prompt),
        "model": model,
        "n_examples": n,
        "flagged_count": flagged,
        "hallucination_rate": rate,
        "upper_confidence_bound": ucb,
        "threshold": threshold,
        "passed_point_rate": rate <= threshold,
        "passed_wilson_ucb": ucb <= threshold,
    }


# ---------------------------------------------------------------------------
# Prompt comparison examples (Listing 3.3, Section 3.2.2)
# ---------------------------------------------------------------------------


PROMPT_BEFORE = """You are a helpful customer service assistant for Acme Corp.
Answer the user's question about our return policy."""

PROMPT_AFTER = """You are a customer service assistant for Acme Corp.
Answer ONLY based on the policy document provided below.
If the user asks about something not covered in the document,
say: "I don't have information on that in our current policy.
Please contact support@acme.com for clarification."
Do not infer, extrapolate, or guess. If you are uncertain, use the fallback.

POLICY DOCUMENT:
{policy_text}
"""

EXAMPLES = [
    {
        "query": "Can I return a product after 60 days if it's defective?",
        "policy_text": (
            "Acme Corp accepts returns within 30 days of purchase for any "
            "reason. Defective items may be returned within 90 days with "
            "proof of defect."
        ),
        "expected_before_behavior": (
            "May hallucinate a 60-day defective-item policy that does not exist."
        ),
        "expected_after_behavior": (
            "States the 90-day defective-item window directly from the policy."
        ),
    },
    {
        "query": "What is your holiday return extension policy?",
        "policy_text": (
            "Acme Corp accepts returns within 30 days of purchase for any "
            "reason. Defective items may be returned within 90 days with "
            "proof of defect."
        ),
        "expected_before_behavior": (
            "May confabulate a holiday extension policy."
        ),
        "expected_after_behavior": (
            "Returns the exact fallback string directing the customer to "
            "support@acme.com."
        ),
    },
]


def compare_prompts(
    completion_fn: Callable[[str, str, str, float], str],
    model: str = DEFAULT_MODEL_SNAPSHOT,
) -> list[dict[str, str]]:
    """Run PROMPT_BEFORE and PROMPT_AFTER side by side on EXAMPLES."""
    rows = []
    for ex in EXAMPLES:
        before_out = completion_fn(ex["query"], PROMPT_BEFORE, model, 0.0)
        after_prompt = PROMPT_AFTER.format(policy_text=ex["policy_text"])
        after_out = completion_fn(ex["query"], after_prompt, model, 0.0)
        rows.append(
            {
                "query": ex["query"],
                "before_answer": before_out,
                "after_answer": after_out,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Self-consistency checker (Listing 3.4, Section 3.3.1)
# ---------------------------------------------------------------------------


@dataclass
class ConsistencyResult:
    """Result of a self-consistency check on a single question."""

    question: str
    responses: list[str]
    majority_answer: str
    agreement_rate: float
    consistent: bool
    min_agreement: float


class SelfConsistencyChecker:
    """Sample N completions and measure majority agreement (SelfCheckGPT)."""

    def __init__(
        self,
        n_samples: int = 5,
        min_agreement: float = 0.6,
        model: str = DEFAULT_MODEL_SNAPSHOT,
        temperature: float = 0.8,
    ) -> None:
        if n_samples < 2:
            raise ValueError("n_samples must be at least 2.")
        if temperature <= 0.0:
            raise ValueError("temperature must be > 0 to produce varied samples.")
        self.n_samples = n_samples
        self.min_agreement = min_agreement
        self.model = model
        self.temperature = temperature

    @staticmethod
    def _normalize(text: str) -> str:
        return re.sub(r"[\s\.!\?]+$", "", text.strip().lower())

    def _call_openai(self, question: str, system_prompt: str) -> str:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is missing. Supply `completion_fn` or set "
                "OPENAI_API_KEY (fail-closed default)."
            )
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ],
        )
        return (resp.choices[0].message.content or "").strip()

    def check(
        self,
        question: str,
        system_prompt: str = "Answer concisely.",
        completion_fn: Optional[Callable[[str, str, str, float], str]] = None,
    ) -> ConsistencyResult:
        responses: list[str] = []
        for _ in range(self.n_samples):
            if completion_fn is not None:
                ans = completion_fn(
                    question, system_prompt, self.model, self.temperature
                )
            else:
                ans = self._call_openai(question, system_prompt)
            responses.append(ans)

        normalized = [self._normalize(r) for r in responses]
        counts = Counter(normalized)
        majority_norm, majority_count = counts.most_common(1)[0]
        majority_raw = next(
            r for r, n in zip(responses, normalized) if n == majority_norm
        )
        agreement_rate = majority_count / self.n_samples

        return ConsistencyResult(
            question=question,
            responses=responses,
            majority_answer=majority_raw,
            agreement_rate=agreement_rate,
            consistent=agreement_rate >= self.min_agreement,
            min_agreement=self.min_agreement,
        )


# ---------------------------------------------------------------------------
# Claim decomposition with NLI verification (Listing 3.5, Section 3.3.2)
# ---------------------------------------------------------------------------


def lexical_overlap_score(claim: str, context: list[str]) -> float:
    """Legacy bag-of-words overlap ratio (kept only to illustrate negation failure)."""
    claim_tokens = set(re.findall(r"[a-z0-9]+", claim.lower()))
    ctx_tokens = set(re.findall(r"[a-z0-9]+", " ".join(context).lower()))
    if not claim_tokens:
        return 0.0
    return len(claim_tokens & ctx_tokens) / len(claim_tokens)


@dataclass
class DecomposedClaim:
    """A single atomic claim verified against retrieved context via NLI."""

    claim: str
    label: Optional[str] = None  # "ENTAILMENT", "NEUTRAL", or "CONTRADICTION"
    supported: Optional[bool] = None
    evidence: Optional[str] = None


@dataclass
class DecompositionResult:
    """Result of decomposing a compound answer and verifying each claim."""

    original_answer: str
    claims: list[DecomposedClaim]
    support_rate: Optional[float] = None
    contradiction_count: int = 0

    @property
    def n_claims(self) -> int:
        return len(self.claims)

    @property
    def n_supported(self) -> int:
        return sum(1 for c in self.claims if c.supported)


# Words ignored when matching a claim to a passage (includes negations).
_STOPWORDS = frozenset(
    "a an the is are be to of and or in on at for with must can cannot may will "
    "not no before after".split()
)


class ClaimDecompositionPipeline:
    """Decompose an LLM answer into atomic claims and verify each with NLI.

    Replaces bag-of-words overlap with a Natural Language Inference (NLI)
    cross-encoder (default: cross-encoder/nli-deberta-v3-base) so policy
    reversals like the Air Canada bereavement claim are labeled CONTRADICTION
    rather than passing on shared tokens.
    """

    SYSTEM_PROMPT = (
        "Break the answer into standalone atomic factual claims. "
        'Return only a JSON object: {"claims": ["...", "..."]}.'
    )

    def __init__(
        self,
        model: str = DEFAULT_MODEL_SNAPSHOT,
        nli_model: str = DEFAULT_NLI_MODEL,
        score_claims: bool = True,
        nli_fn: Optional[Callable[[str, str], str]] = None,
        min_overlap: float = 0.2,
    ) -> None:
        self.model = model
        self.min_overlap = min_overlap
        self.nli_model = nli_model
        self.score_claims = score_claims
        self.nli_fn = nli_fn
        self._cross_encoder: Any = None

    @staticmethod
    def _default_sentence_split(answer: str) -> list[str]:
        parts = re.split(r"(?<=[.!?])\s+", answer.strip())
        return [p.strip() for p in parts if p.strip()]

    @staticmethod
    def _overlap(claim: str, passage: str) -> float:
        """Share of the claim's content words that appear in the passage."""

        def words(text: str) -> set[str]:
            found = re.findall(r"[a-z0-9]+", text.lower())
            return {w.rstrip("s") for w in found if w not in _STOPWORDS}

        wanted = words(claim)
        return len(wanted & words(passage)) / len(wanted) if wanted else 1.0

    def openai_extract(self, answer: str) -> list[str]:
        """Opt-in LLM claim extraction: pass as `extraction_fn`."""
        from openai import OpenAI

        response = OpenAI().chat.completions.create(
            model=self.model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": answer},
            ],
        )
        claims = json.loads(response.choices[0].message.content).get("claims")
        if not isinstance(claims, list):
            raise ValueError("Claim extraction reply did not contain a list of claims.")
        return claims

    def _predict_nli_label(self, premise: str, hypothesis: str) -> str:
        if self.nli_fn is not None:
            return self.nli_fn(premise, hypothesis).upper()

        if self._cross_encoder is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RuntimeError(
                    "Install `sentence-transformers` (and `torch`) or pass a "
                    "custom `nli_fn` callable (fail-closed default)."
                ) from exc
            self._cross_encoder = CrossEncoder(self.nli_model)

        scores = self._cross_encoder.predict([(premise, hypothesis)])[0]
        # Standard label order for cross-encoder/nli-deberta-v3-base:
        # 0: contradiction, 1: entailment, 2: neutral
        labels = ("CONTRADICTION", "ENTAILMENT", "NEUTRAL")
        best_idx = int(max(range(len(scores)), key=lambda i: scores[i]))
        return labels[best_idx]

    def decompose(
        self,
        answer: str,
        context: Optional[list[str]] = None,
        extraction_fn: Optional[Callable[[str], list[str]]] = None,
    ) -> DecompositionResult:
        raw_claims = (
            extraction_fn(answer)
            if extraction_fn is not None
            else self._default_sentence_split(answer)
        )
        claims: list[DecomposedClaim] = []
        contradictions = 0

        for claim_text in raw_claims:
            if not self.score_claims or not context:
                claims.append(DecomposedClaim(claim=claim_text))
                continue

            best_label = "NEUTRAL"
            best_evidence: Optional[str] = None
            for passage in context:
                if self._overlap(claim_text, passage) < self.min_overlap:
                    continue  # unrelated passages can draw a false CONTRADICTION
                label = self._predict_nli_label(passage, claim_text)
                if label == "CONTRADICTION":
                    best_label = "CONTRADICTION"
                    best_evidence = passage
                    break
                if label == "ENTAILMENT":
                    best_label = "ENTAILMENT"
                    best_evidence = passage

            if best_label == "CONTRADICTION":
                contradictions += 1

            claims.append(
                DecomposedClaim(
                    claim=claim_text,
                    label=best_label,
                    supported=(best_label == "ENTAILMENT"),
                    evidence=best_evidence,
                )
            )

        support_rate: Optional[float] = None
        if self.score_claims and context and claims:
            support_rate = sum(1 for c in claims if c.supported) / len(claims)

        return DecompositionResult(
            original_answer=answer,
            claims=claims,
            support_rate=support_rate,
            contradiction_count=contradictions,
        )


# ---------------------------------------------------------------------------
# Shadow traffic harness (Listing 3.6, Section 3.6)
# ---------------------------------------------------------------------------


@dataclass
class ShadowReport:
    """Aggregate results from a shadow traffic run."""

    total: int
    candidate_wins: int
    production_wins: int
    ties: int
    mean_production_score: float
    mean_candidate_score: float
    mean_delta: float
    recommendation: str
    recommendation_code: str  # "promote" | "hold" | "block" (Ch 11 contract)
    comparisons: list[dict[str, Any]] = field(default_factory=list)


def _mock_model_a(query: str, context: list[str]) -> str:
    return f"Production baseline answer for {query}."


def _mock_model_b(query: str, context: list[str]) -> str:
    snippet = context[0] if context else query
    return f"Grounded candidate answer: {snippet}"


def _jaccard_score(query: str, answer: str, context: list[str]) -> float:
    a = set(re.findall(r"[a-z0-9]+", answer.lower()))
    c = set(re.findall(r"[a-z0-9]+", " ".join(context).lower()))
    if not (a | c):
        return 0.0
    return len(a & c) / len(a | c)


class ShadowTrafficHarness:
    """Replay logged production requests through current and candidate guardrails.

    Fails closed if production_fn, candidate_fn, or scorer_fn is omitted,
    unless allow_mock=True is passed explicitly for offline demos.
    """

    def __init__(
        self,
        production_fn: Optional[Callable[[str, list[str]], str]] = None,
        candidate_fn: Optional[Callable[[str, list[str]], str]] = None,
        scorer_fn: Optional[Callable[[str, str, list[str]], float]] = None,
        min_improvement: float = 0.02,
        max_regression: float = -0.05,
        allow_mock: bool = False,
        seed: int = 42,
    ) -> None:
        missing = [
            name
            for name, fn in (
                ("production_fn", production_fn),
                ("candidate_fn", candidate_fn),
                ("scorer_fn", scorer_fn),
            )
            if fn is None
        ]
        if missing and not allow_mock:
            raise ValueError(
                f"ShadowTrafficHarness missing required callables: "
                f"{', '.join(missing)}. Pass allow_mock=True only for offline demos."
            )
        self.production_fn = production_fn or _mock_model_a
        self.candidate_fn = candidate_fn or _mock_model_b
        self.scorer_fn = scorer_fn or _jaccard_score
        self.min_improvement = min_improvement
        self.max_regression = max_regression
        self.seed = seed

    def run(
        self,
        traffic_logs: list[dict[str, Any]],
        sample_pct: float = 1.0,
    ) -> ShadowReport:
        if not traffic_logs:
            raise ValueError("traffic_logs cannot be empty.")
        if not (0.0 < sample_pct <= 1.0):
            raise ValueError("sample_pct must be in (0, 1].")

        rng = random.Random(self.seed)
        k = max(1, int(round(len(traffic_logs) * sample_pct)))
        sampled = traffic_logs if k >= len(traffic_logs) else rng.sample(traffic_logs, k)

        prod_scores: list[float] = []
        cand_scores: list[float] = []
        cand_wins = 0
        prod_wins = 0
        ties = 0
        comparisons: list[dict[str, Any]] = []

        for item in sampled:
            query = item["query"]
            context = item.get("context", [])
            prod_ans = self.production_fn(query, context)
            cand_ans = self.candidate_fn(query, context)
            p_score = float(self.scorer_fn(query, prod_ans, context))
            c_score = float(self.scorer_fn(query, cand_ans, context))

            prod_scores.append(p_score)
            cand_scores.append(c_score)
            if c_score > p_score + 1e-9:
                cand_wins += 1
            elif p_score > c_score + 1e-9:
                prod_wins += 1
            else:
                ties += 1

            comparisons.append(
                {
                    "request_id": item.get("request_id"),
                    "query": query,
                    "production_score": p_score,
                    "candidate_score": c_score,
                    "delta": round(c_score - p_score, 4),
                }
            )

        mean_prod = sum(prod_scores) / len(prod_scores)
        mean_cand = sum(cand_scores) / len(cand_scores)
        mean_delta = mean_cand - mean_prod

        if mean_delta <= self.max_regression:
            code = "block"
            rec = (
                f"BLOCK - candidate regresses mean score by {mean_delta:+.4f} "
                f"(limit {self.max_regression:+.4f})."
            )
        elif mean_delta >= self.min_improvement:
            code = "promote"
            rec = (
                f"PROMOTE - candidate improves mean score by {mean_delta:+.4f} "
                f"(minimum {self.min_improvement:+.4f})."
            )
        else:
            code = "hold"
            rec = (
                f"HOLD - mean score delta {mean_delta:+.4f} is within "
                f"[{self.max_regression:+.4f}, {self.min_improvement:+.4f})."
            )

        return ShadowReport(
            total=len(sampled),
            candidate_wins=cand_wins,
            production_wins=prod_wins,
            ties=ties,
            mean_production_score=round(mean_prod, 4),
            mean_candidate_score=round(mean_cand, 4),
            mean_delta=round(mean_delta, 4),
            recommendation=rec,
            recommendation_code=code,
            comparisons=comparisons,
        )


# ---------------------------------------------------------------------------
# Chapter 2 judge ensemble: the production scorer for the CLI gate
# ---------------------------------------------------------------------------


def chapter2_risk_scorer() -> Callable[[str, str, list[str]], tuple[float, str]]:
    """Load Chapter 2's CombinedHallucinationScorer; refuse mock scores.

    Risk is 1.0 when the Chapter 2 scorer fails the sample and 0.0 when it
    passes, so both chapters share one definition of a hallucinated sample.
    """
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is missing (fail-closed default). Use --allow-mock "
            "only for offline demos."
        )
    sys.path.insert(
        0, str(Path(__file__).resolve().parent.parent / "ch02-detecting-hallucinations")
    )
    from ch02_scripts import CombinedHallucinationScorer

    ensemble = CombinedHallucinationScorer()

    def _verdict(question: str, answer: str, context: list[str]) -> tuple[float, str]:
        result = ensemble.score(question, answer, context)
        if getattr(result, "mock", False):
            raise RuntimeError("Chapter 2 scorer returned a mock result.")
        rationale = (
            f"DeepEval score {result.deepeval_score:.2f}, "
            f"RAGAS faithfulness {result.ragas_faithfulness:.2f}."
        )
        return (0.0 if result.passed else 1.0), rationale

    return _verdict


# ---------------------------------------------------------------------------
# GitHub Actions workflow (Listing 3.1)
# ---------------------------------------------------------------------------


def print_github_actions_yaml() -> None:
    print((Path(__file__).resolve().parent / "hallucination-gate.yml").read_text())


# ---------------------------------------------------------------------------
# Offline demos (mock collaborators, opted into explicitly)
# ---------------------------------------------------------------------------

DEMO_TEST_SUITE = [
    {
        "request_id": "test-001",
        "question": "What is the capital of France?",
        "answer": "The capital of France is Paris, located on the Seine river.",
        "context": ["Paris is the capital of France.", "It is located on the Seine."],
    },
    {
        "request_id": "test-002",
        "question": "Who invented the telephone?",
        "answer": "The telephone was invented by Alexander Graham Bell in 1876.",
        "context": [
            "Alexander Graham Bell is credited with inventing the telephone.",
            "He received the first patent in 1876.",
        ],
    },
    {
        "request_id": "test-003",
        "question": "When did World War II end?",
        "answer": "World War II ended in 1945 with the surrender of Germany and Japan.",
        "context": [
            "WWII ended in 1945.",
            "Germany surrendered in May 1945, Japan in September 1945.",
        ],
    },
    {
        "request_id": "test-004",
        "question": "What is the speed of light?",
        "answer": "The speed of light is approximately 300,000 km/s in a vacuum.",
        "context": ["The speed of light in a vacuum is approximately 299,792 km/s."],
    },
    {
        "request_id": "test-005",
        "question": "Who wrote Hamlet?",
        "answer": "Hamlet was written by Charles Dickens in the 17th century.",
        "context": [
            "Hamlet is a tragedy written by William Shakespeare, believed to have "
            "been written around 1600-1601."
        ],
    },
]

DEMO_TRAFFIC_LOGS = [
    {
        "request_id": f"prod-{i+1:03d}",
        "query": item["question"],
        "context": item["context"],
    }
    for i, item in enumerate(DEMO_TEST_SUITE)
]


def _sampled_demo_completion(
    query: str, system_prompt: str, model: str, temperature: float
) -> str:
    """Randomly varied mock answer for the self-consistency demo."""
    return random.choice(
        ["Paris is the capital of France."] * 4 + ["Lyon is the capital of France."]
    )


def _mock_prompt_completion(
    query: str, system_prompt: str, model: str, temperature: float
) -> str:
    """Fabricates under PROMPT_BEFORE, stays grounded under PROMPT_AFTER."""
    strict = "ONLY based on the policy document" in system_prompt
    if "60 days" in query:
        if strict:
            return "Defective items may be returned within 90 days with proof of defect."
        return "Yes, you can return it within 60 days since it's defective."
    if strict:
        return (
            "I don't have information on that in our current policy. "
            "Please contact support@acme.com for clarification."
        )
    return "We extend the holiday return window by an extra 30 days."


def _demo_gate() -> None:
    gate = HallucinationCIGate(allow_mock=True, exit_on_fail=False)
    result = gate.check(DEMO_TEST_SUITE)
    print(
        f"  passed={result.passed} rate={result.hallucination_rate:.2%} "
        f"upper_bound={result.upper_confidence_bound:.2%} n={result.n_samples}"
    )


def _demo_ci_gate() -> None:
    """Config, best-of-three retries, baseline drift and the JSON report."""
    grounded = [
        {**s, "answer": " ".join(s["context"])} for s in DEMO_TEST_SUITE
    ] * 12
    with tempfile.TemporaryDirectory() as tmp:
        config = GateConfig(
            sample_size=60,
            baseline_file=str(Path(tmp) / "baseline.json"),
            report_path=str(Path(tmp) / "gate_report.json"),
        )
        gate = HallucinationCIGate(config, allow_mock=True, exit_on_fail=False)
        result = gate.enforce(grounded)
        gate.save_baseline(result.hallucination_rate)
        print("  Second run: simulated provider change")
        drifted = HallucinationCIGate(
            config, scorer=lambda q, a, c: 0.9, exit_on_fail=False
        )
        drifted.enforce(grounded)


def _demo_consistency() -> None:
    random.seed(42)
    result = SelfConsistencyChecker().check(
        "What is the capital of France?", completion_fn=_sampled_demo_completion
    )
    print(f"  Majority answer : {result.majority_answer}")
    print(f"  Agreement rate  : {result.agreement_rate:.0%}")
    print(f"  Consistent      : {result.consistent}")


def _demo_claims() -> None:
    try:
        result = ClaimDecompositionPipeline().decompose(
            "Bereavement discounts can be applied retroactively.",
            context=[
                "Bereavement discounts must be requested before travel and "
                "cannot be applied retroactively."
            ],
        )
    except (RuntimeError, OSError) as exc:  # package or model unavailable
        print(f"  Skipped: {exc}")
        return
    for claim in result.claims:
        print(f"  [{claim.label}] supported={claim.supported} {claim.claim}")


def _demo_shadow() -> None:
    harness = ShadowTrafficHarness(allow_mock=True)
    report = harness.run(DEMO_TRAFFIC_LOGS)
    print(
        f"  total={report.total} wins={report.candidate_wins} "
        f"losses={report.production_wins} ties={report.ties}"
    )
    print(f"  {report.recommendation}")


def _demo_prompt_version() -> None:
    golden = [
        {
            "query": ex["query"],
            "vars": {"policy_text": ex["policy_text"]},
            # the scripted fallback is grounded in the system prompt, not the policy
            "context": [
                ex["policy_text"],
                "I don't have information on that in our current policy. "
                "Please contact support@acme.com for clarification.",
            ],
        }
        for ex in EXAMPLES
    ]
    for name, prompt in (("PROMPT_BEFORE", PROMPT_BEFORE), ("PROMPT_AFTER", PROMPT_AFTER)):
        out = evaluate_prompt_version(
            prompt, golden, completion_fn=_mock_prompt_completion, allow_mock=True
        )
        print(
            f"  {name:<14} hash={out['prompt_hash']} "
            f"rate={out['hallucination_rate']:.0%} "
            f"upper_bound={out['upper_confidence_bound']:.0%}"
        )


def _demo_canary_sizing() -> None:
    for base, shift, qph, fraction in ((0.05, 0.03, 5000, 0.02), (0.02, 0.01, 1000, 0.05)):
        out = canary_window_sizing(base, shift, qph, fraction)
        print(
            f"  {base:.0%} -> {base + shift:.0%}: n_required={out['n_required']} "
            f"window_hours={out['window_hours']}"
        )


# ---------------------------------------------------------------------------
# CLI entrypoint (matches Listing 3.1)
# ---------------------------------------------------------------------------


_DEMOS: dict[str, Callable[[], None]] = {
    "ci-gate": _demo_ci_gate,
    "consistency": _demo_consistency,
    "claims": _demo_claims,
    "shadow": _demo_shadow,
    "prompt-version": _demo_prompt_version,
    "canary-sizing": _demo_canary_sizing,
}


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Chapter 3: Hallucination CI/CD gate and verification tools."
    )
    parser.add_argument("--gate", action="store_true", help="Run the CI gate.")
    parser.add_argument(
        "--max-rate",
        type=float,
        default=0.05,
        help="Maximum acceptable hallucination rate (default: 0.05).",
    )
    parser.add_argument(
        "--suite",
        type=str,
        default="tests/hallucination/test_suite.json",
        help="Path to JSON or JSONL golden dataset.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=100,
        help="Examples evaluated per pass (default: 100).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=20,
        help="Maximum concurrent scoring workers (default: 20).",
    )
    parser.add_argument(
        "--report-path",
        type=str,
        default="reports/gate_report.json",
        help="Destination path for structured JSON gate report.",
    )
    parser.add_argument(
        "--no-wilson",
        action="store_true",
        help="Gate on point estimate instead of one-sided 95%% Wilson UCB.",
    )
    parser.add_argument(
        "--allow-mock",
        action="store_true",
        help="Explicitly allow deterministic offline mock scorer (demos only).",
    )
    for flag in _DEMOS:
        parser.add_argument(f"--{flag}", action="store_true", help=f"Run the {flag} demo.")
    parser.add_argument("--gen-yaml", action="store_true", help="Print the workflow YAML.")
    return parser


def _load_suite(path: str) -> list[dict[str, Any]]:
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8").strip()
    if file_path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return list(json.loads(text))


def main(argv: Optional[list[str]] = None) -> int:
    args = _build_cli().parse_args(argv)
    if args.gate:
        suite = _load_suite(args.suite)
        cfg = GateConfig(
            threshold=args.max_rate,
            use_wilson_bound=not args.no_wilson,
            sample_size=args.sample_size,
            concurrency=args.concurrency,
            report_path=args.report_path,
        )
        gate = HallucinationCIGate(
            config=cfg,
            scorer=None if args.allow_mock else chapter2_risk_scorer(),
            allow_mock=args.allow_mock,
            exit_on_fail=False,
        )
        result = gate.enforce(suite, write_report=True)
        return 0 if result.passed else 1

    chosen = [n for n in _DEMOS if getattr(args, n.replace("-", "_"))]
    run_all = not chosen and not args.gen_yaml
    if run_all:
        print("\n--- gate ---")
        _demo_gate()
    for name in chosen or (list(_DEMOS) if run_all else []):
        print(f"\n--- {name} ---")
        _DEMOS[name]()
    if args.gen_yaml:
        print_github_actions_yaml()
    return 0


if __name__ == "__main__":
    sys.exit(main())
