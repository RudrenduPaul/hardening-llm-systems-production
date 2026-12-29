"""
ch04_layer2_alternatives.py: swappable layer 2 for the Chapter 4 injection detector.

LLM Guard's repository was archived in July 2026, so layer 2 of Listing 4.8 is a pinned
example. This module keeps the same InjectionDetectionResult contract and lets you plug in
any layer 2 function, including a maintained Hugging Face classifier.

Optional requirement for make_hf_layer2: transformers and torch.
The default model, meta-llama/Llama-Prompt-Guard-2-86M, is gated: accept its licence on
Hugging Face and log in before first use. Check the licence terms for your use.
If the model or transformers is not available, layer 2 flags the input (fail closed)
with the trigger "layer2-classifier-not-available". Pass fail_closed=False only for
offline layer-1 runs.
"""
from __future__ import annotations

from typing import Callable, Optional

from ch04_scripts import InjectionDetectionResult, SwappableLayer2Detector

__all__ = ["SwappableLayer2Detector", "make_hf_layer2"]

Layer2 = Callable[[str], InjectionDetectionResult]

DEFAULT_MODEL = "meta-llama/Llama-Prompt-Guard-2-86M"
POSITIVE_LABELS = {"malicious", "injection", "jailbreak", "label_1"}


def make_hf_layer2(
    model_id: str = DEFAULT_MODEL,
    threshold: float = 0.5,
    pipeline_factory: Optional[Callable[[], Callable]] = None,
    fail_closed: bool = True,
) -> Layer2:
    """Returns a layer 2 function that wraps a Hugging Face text-classification model."""
    state: dict = {"classifier": None}

    def layer2(text: str) -> InjectionDetectionResult:
        try:
            if state["classifier"] is None:
                if pipeline_factory is not None:
                    state["classifier"] = pipeline_factory()
                else:
                    from transformers import pipeline

                    state["classifier"] = pipeline("text-classification", model=model_id)
            top = state["classifier"](text, truncation=True)[0]
        except (ImportError, OSError):
            return InjectionDetectionResult(
                is_injection=fail_closed,
                confidence=1.0 if fail_closed else 0.0,
                triggers=["layer2-classifier-not-available"],
                sanitized=text,
            )
        score = float(top["score"])
        injection_score = score if str(top["label"]).lower() in POSITIVE_LABELS else 1.0 - score
        flagged = injection_score >= threshold
        return InjectionDetectionResult(
            is_injection=flagged,
            confidence=injection_score,
            triggers=[f"hf-classifier:{model_id}"] if flagged else [],
            sanitized=text,
        )

    return layer2
