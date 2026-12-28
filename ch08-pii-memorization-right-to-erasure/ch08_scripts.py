"""Companion scripts for Chapter 8: Output Safety and Data Leakage.

Synchronized 1:1 with Listings 8.1 through 8.13 in Chapter 8 of
Hardening LLM Systems in Production (Manning Publications).

Dependency pins:
  presidio-analyzer==2.2.354
  presidio-anonymizer==2.2.354
  openai>=1.66.0,<2.0
  anthropic>=0.77.0,<1.0
  pinecone-client==4.1.0
  psycopg2-binary==2.9.13
  weaviate-client==4.23.0

Install:
  pip install presidio-analyzer==2.2.354 presidio-anonymizer==2.2.354 \\
              "openai>=1.66.0,<2.0" "anthropic>=0.77.0,<1.0" pinecone-client==4.1.0 \\
              psycopg2-binary==2.9.13 weaviate-client==4.23.0
  python -m spacy download en_core_web_lg

Run:
  python ch08_scripts.py --demo   # synthetic demo of the gate, always exits 0
  python ch08_scripts.py          # no eval data: the gate fails, exit code 1

Optional environment variable:
  PII_HASH_KEY  secret key for PATIENT_ID pseudonyms (HMAC-SHA256). Without it,
                PATIENT_ID values are replaced with <PATIENT_ID>.

Without Presidio the controls fail closed: they refuse or report unsafe.
"""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
import difflib
import hashlib
import hmac
import importlib.util
import json
import logging
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Iterator, List, Optional
import unicodedata
from urllib.parse import unquote

try:
    import pytest
except ImportError:  # only the tests at the bottom of this file need it
    pytest = None

log = logging.getLogger(__name__)


# =============================================================================
# Listing 8.1: Presidio Analyzer pipeline with PATIENT_ID and regional entities
# =============================================================================
# presidio-analyzer==2.2.354, presidio-anonymizer==2.2.354

DEFAULT_DIRECT_ENTITIES: tuple[str, ...] = (
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "US_SSN",
    "CREDIT_CARD",
    "PATIENT_ID",
    "IBAN_CODE",
    "IP_ADDRESS",
    "US_ITIN",
    "US_PASSPORT",
    "US_DRIVER_LICENSE",
    "US_BANK_NUMBER",
    "MEDICAL_LICENSE",
    "CRYPTO",
)

# Dates and locations are quasi-identifiers by default, not standalone PII.
# Opt into them via include_quasi_identifiers=True when HIPAA Safe Harbor applies.
QUASI_ONLY_ENTITIES = frozenset({"DATE_TIME", "LOCATION"})

_LOW_FLOOR_ENTITIES = frozenset({
    "PHONE_NUMBER",
    "US_SSN",
    "US_ITIN",
    "US_PASSPORT",
    "US_DRIVER_LICENSE",
    "US_BANK_NUMBER",
    "IP_ADDRESS",
})


def build_analyzer(
    language: str = "en",
    model_name: str = "en_core_web_lg",
    extra_recognizers: Optional[list[Any]] = None,
) -> Any:
    """Build a Presidio AnalyzerEngine with default + custom recognizers."""
    try:
        from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
        from presidio_analyzer.nlp_engine import NlpEngineProvider
    except Exception as exc:  # a broken install can raise more than ImportError
        log.warning("presidio-analyzer unavailable, returning None: %s", exc)
        return None

    provider = NlpEngineProvider(
        nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": language, "model_name": model_name}],
        }
    )
    nlp_engine = provider.create_engine()

    # Custom recognizer for hospital patient IDs (format: MRN-XXXXXXX)
    patient_id_recognizer = PatternRecognizer(
        supported_entity="PATIENT_ID",
        patterns=[Pattern(name="mrn_pattern", regex=r"\bMRN-\d{7}\b", score=0.95)],
        context=["patient", "record", "MRN", "medical"],
    )
    analyzer = AnalyzerEngine(
        nlp_engine=nlp_engine,
        supported_languages=[language],
    )
    analyzer.registry.add_recognizer(patient_id_recognizer)
    for recognizer in extra_recognizers or []:
        analyzer.registry.add_recognizer(recognizer)
    return analyzer


def passes_floor(result: Any) -> bool:
    """Per-type score floor: lower for structured identifiers."""
    threshold = 0.4 if result.entity_type in _LOW_FLOOR_ENTITIES else 0.7
    return result.score >= threshold


def analyze_text(
    text: str,
    analyzer: Any,
    language: str = "en",
    entities: Optional[list[str]] = None,
    include_quasi_identifiers: bool = False,
) -> list[Any]:
    """Detect PII entities with position and confidence score."""
    if analyzer is None or not text:
        return []
    target_entities = (
        list(entities) if entities is not None else list(DEFAULT_DIRECT_ENTITIES)
    )
    if include_quasi_identifiers:
        for q_type in ("DATE_TIME", "LOCATION"):
            if q_type not in target_entities:
                target_entities.append(q_type)
    results = analyzer.analyze(
        text=text,
        language=language,
        entities=target_entities,
    )
    return [r for r in results if passes_floor(r)]


# Encoding / obfuscation normalization helper supporting Section 8.5
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\ufeff]")
_BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])")
_SPACED_CHARS_RE = re.compile(r"(?:(?<!\S)[A-Za-z0-9@._+-](?:\s+[A-Za-z0-9@._+-]){5,}(?!\S))")


def normalize_for_scan(text: str) -> str:
    """Build a normalized shadow copy that exposes encoded or obfuscated PII."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = _ZERO_WIDTH_RE.sub("", normalized)
    normalized = unquote(normalized)

    decoded_snippets: list[str] = []
    for match in _BASE64_CANDIDATE_RE.finditer(normalized):
        token = match.group(0)
        padded = token + "=" * (-len(token) % 4)
        try:
            raw = base64.b64decode(padded, validate=True)
            decoded = raw.decode("utf-8")
            if decoded and all(32 <= ord(ch) <= 126 or ch in "\t\n\r" for ch in decoded):
                decoded_snippets.append(decoded)
        except Exception:
            continue

    collapsed_snippets = [
        re.sub(r"\s+", "", m.group(0)) for m in _SPACED_CHARS_RE.finditer(normalized)
    ]

    parts = [normalized]
    if decoded_snippets:
        parts.append(" ".join(decoded_snippets))
    if collapsed_snippets:
        parts.append(" ".join(collapsed_snippets))
    return "\n".join(parts)


# =============================================================================
# Listing 8.2: Presidio Anonymizer with per-entity operators
# =============================================================================
# presidio-anonymizer==2.2.354


def build_anonymizer() -> Any:
    try:
        from presidio_anonymizer import AnonymizerEngine
    except Exception as exc:  # a broken install can raise more than ImportError
        log.warning("presidio-anonymizer unavailable, returning None: %s", exc)
        return None

    return AnonymizerEngine()


def patient_id_operator() -> Any:
    """Keyed pseudonym; plain replacement when no key is set."""
    from presidio_anonymizer.entities import OperatorConfig

    key = os.environ.get("PII_HASH_KEY", "")
    if not key:
        return OperatorConfig("replace", {"new_value": "<PATIENT_ID>"})
    return OperatorConfig(
        "custom",
        {
            "lambda": lambda value: hmac.new(
                key.encode(), value.encode(), hashlib.sha256
            ).hexdigest()
        },
    )


def anonymize_text(
    text: str,
    analyzer_results: list[Any],
    anonymizer: Any,
) -> str:
    """Apply per-entity anonymization operators."""
    if not analyzer_results:
        return text
    if anonymizer is None:
        raise RuntimeError(
            "PII was detected but no anonymizer is available; "
            "refusing to return unredacted text."
        )
    from presidio_anonymizer.entities import OperatorConfig, RecognizerResult

    presidio_results = [
        RecognizerResult(
            entity_type=r["entity_type"] if isinstance(r, dict) else r.entity_type,
            start=r["start"] if isinstance(r, dict) else r.start,
            end=r["end"] if isinstance(r, dict) else r.end,
            score=r["score"] if isinstance(r, dict) else r.score,
        )
        for r in analyzer_results
    ]
    operators = {
        "PERSON": OperatorConfig("replace", {"new_value": "<PERSON>"}),
        "EMAIL_ADDRESS": OperatorConfig("replace", {"new_value": "<EMAIL>"}),
        "PHONE_NUMBER": OperatorConfig("replace", {"new_value": "<PHONE>"}),
        "US_SSN": OperatorConfig("replace", {"new_value": "<SSN-REDACTED>"}),
        "CREDIT_CARD": OperatorConfig("replace", {"new_value": "<CC-REDACTED>"}),
        "PATIENT_ID": patient_id_operator(),
        "DEFAULT": OperatorConfig("replace", {"new_value": "<REDACTED>"}),
    }
    anonymized = anonymizer.anonymize(
        text=text,
        analyzer_results=presidio_results,
        operators=operators,
    )
    return anonymized.text


# =============================================================================
# Listing 8.3: Full pipeline (input redaction, tool-call guard, output scan)
# =============================================================================
# presidio-analyzer==2.2.354, presidio-anonymizer==2.2.354, openai>=1.66.0


@dataclass
class PipelineResult:
    redacted_input: str
    raw_output: str = field(repr=False)
    redacted_output: str
    input_pii_found: list[Any]
    output_pii_found: list[Any]
    pii_in_output: bool

    def to_log_dict(self) -> dict[str, Any]:
        """Safe telemetry payload that omits raw_output."""
        return {
            "redacted_input": self.redacted_input,
            "redacted_output": self.redacted_output,
            "input_pii_count": len(self.input_pii_found),
            "output_pii_count": len(self.output_pii_found),
            "pii_in_output": self.pii_in_output,
        }


@dataclass
class ToolCallGuardResult:
    tool_name: str
    allowed: bool
    blocked_reasons: list[str]
    sanitized_arguments: dict[str, Any] = field(repr=False)


def _iter_strings(obj: Any, path: str = "") -> Iterator[tuple[str, str]]:
    """Yield (field_path, string_value) across nested tool argument payloads."""
    if isinstance(obj, str):
        yield (path, obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            sub_path = f"{path}.{k}" if path else str(k)
            yield from _iter_strings(v, sub_path)
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            yield from _iter_strings(item, f"{path}[{idx}]")


class PIIGuardedLLMPipeline:
    """Wraps LLM calls and tool boundaries with Presidio scanning and redaction."""

    def __init__(
        self,
        llm_client: Any,
        analyzer: Any,
        anonymizer: Any,
        model: str = "gpt-4o",
        tool_allowlists: Optional[dict[str, dict[str, set[str]]]] = None,
    ):
        self.client = llm_client
        self.analyzer = analyzer
        self.anonymizer = anonymizer
        self.model = model
        # Optional per-tool schema policy:
        # {"web_search": {"allowed_fields": {"query"}, "pii_allowed_fields": set()}}
        self.tool_allowlists = tool_allowlists or {}

    def run(
        self, user_message: str, system_prompt: str = ""
    ) -> PipelineResult:
        if self.analyzer is None or self.anonymizer is None:
            raise RuntimeError(
                "PIIGuardedLLMPipeline needs a Presidio analyzer and anonymizer; "
                "refusing to send unscanned text to the model."
            )

        # Phase 1: Scan and redact user input before inference
        input_pii = analyze_text(user_message, self.analyzer)
        clean_input = (
            anonymize_text(user_message, input_pii, self.anonymizer)
            if input_pii
            else user_message
        )

        # Phase 2: Call LLM with redacted input
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": clean_input})
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
        )
        raw_output = response.choices[0].message.content or ""

        # Phase 3: Scan and redact model output before delivery
        output_pii = analyze_text(raw_output, self.analyzer)
        redacted_output = (
            anonymize_text(raw_output, output_pii, self.anonymizer)
            if output_pii
            else raw_output
        )
        return PipelineResult(
            redacted_input=clean_input,
            raw_output=raw_output,
            redacted_output=redacted_output,
            input_pii_found=input_pii,
            output_pii_found=output_pii,
            pii_in_output=bool(output_pii),
        )

    def guard_tool_call(
        self, tool_name: str, arguments: dict[str, Any]
    ) -> ToolCallGuardResult:
        """Check outbound tool arguments against field allowlists and PII rules."""
        reasons: list[str] = []
        policy = self.tool_allowlists.get(tool_name)
        allowed_fields = policy.get("allowed_fields") if policy else None
        pii_allowed_fields = policy.get("pii_allowed_fields", set()) if policy else set()

        if self.analyzer is None:
            reasons.append("PII analyzer unavailable: arguments were not scanned")

        for key in arguments:
            if allowed_fields is not None and key not in allowed_fields:
                reasons.append(f"Disallowed field '{key}' for tool '{tool_name}'")

        for field_path, text_val in _iter_strings(arguments):
            top_field = field_path.split(".")[0].split("[")[0]
            if top_field in pii_allowed_fields:
                continue
            findings = analyze_text(text_val, self.analyzer)
            if findings:
                types = sorted({r.entity_type for r in findings})
                reasons.append(
                    f"PII ({', '.join(types)}) blocked in outbound field '{field_path}' "
                    f"for tool '{tool_name}'"
                )

        return ToolCallGuardResult(
            tool_name=tool_name,
            allowed=not reasons,
            blocked_reasons=reasons,
            sanitized_arguments=arguments if not reasons else {},
        )

    def scan_tool_result(self, tool_output: str) -> tuple[str, list[Any]]:
        """Scan and redact inbound tool results before appending to model context."""
        if self.analyzer is None:
            raise RuntimeError("PII analyzer unavailable; tool result was not scanned.")
        findings = analyze_text(tool_output, self.analyzer)
        sanitized = (
            anonymize_text(tool_output, findings, self.anonymizer)
            if findings
            else tool_output
        )
        return sanitized, findings


def stream_with_pii_holdback(
    chunks: Iterable[str],
    analyzer: Any,
    anonymizer: Any,
    holdback_chars: int = 64,
) -> Iterator[str]:
    """Scan streamed text in sentence-sized windows with a rolling tail holdback.

    Holds back the trailing `holdback_chars` characters on each flush so entities
    split across chunk boundaries (such as an email or SSN) are scanned whole
    before reaching the caller.
    """
    if analyzer is None:
        raise RuntimeError("PII analyzer unavailable; refusing to stream unscanned text.")
    buffer = ""
    sentence_boundary = re.compile(r"[.!?]\s+")

    for chunk in chunks:
        buffer += chunk
        if len(buffer) <= holdback_chars:
            continue
        safe_end = len(buffer) - holdback_chars
        matches = list(sentence_boundary.finditer(buffer, 0, safe_end))
        flush_idx = matches[-1].end() if matches else 0
        if flush_idx > 0:
            window = buffer[:flush_idx]
            findings = analyze_text(window, analyzer)
            yield (
                anonymize_text(window, findings, anonymizer)
                if findings
                else window
            )
            buffer = buffer[flush_idx:]

    if buffer:
        findings = analyze_text(buffer, analyzer)
        yield (
            anonymize_text(buffer, findings, anonymizer)
            if findings
            else buffer
        )


# =============================================================================
# Listing 8.4: QuasiIdentifierTracker (normalized tracking + per-entity cap)
# =============================================================================

QUASI_IDENTIFIER_TYPES = frozenset({
    # NRP = nationality, religion, political group
    "LOCATION",
    "DATE_TIME",
    "NRP",
    "OCCUPATION",
    "EMPLOYER",
    "AGE_BRACKET",
})

_HONORIFIC_RE = re.compile(r"^(?:mr|mrs|ms|mx|dr|prof|sir|madam)\.?\s+", re.IGNORECASE)
_PRONOUNS = frozenset({"he", "she", "they", "him", "her", "them", "his", "hers", "their"})

# Lightweight pattern extractors for quasi-identifier types Presidio lacks
_QUASI_PATTERNS: dict[str, re.Pattern[str]] = {
    "AGE_BRACKET": re.compile(
        r"\b(?:in (?:his|her|their) (?:early |mid-|late )?\d0s|aged? \d{2}(?:\s*-\s*\d{2})?|\d{2}-year-old)\b",
        re.IGNORECASE,
    ),
    "OCCUPATION": re.compile(
        r"\b(?:works? as|serves? as|is (?:a|an))\s+(?:[A-Za-z-]+\s+){0,2}(?:engineer|nurse|physician|doctor|director|manager|analyst|attorney|teacher|architect|scientist|surgeon|vp)\b",
        re.IGNORECASE,
    ),
    "EMPLOYER": re.compile(
        r"\b(?:works? at|employed (?:at|by)|joined)\s+([A-Z][A-Za-z0-9&.-]*(?:\s+[A-Z][A-Za-z0-9&.-]*){0,3})",
    ),
}


def extract_quasi_identifiers(
    text: str, analyzer: Any = None, language: str = "en"
) -> list[tuple[str, str]]:
    """Extract both Presidio-native and custom-pattern quasi-identifiers."""
    found: list[tuple[str, str]] = []
    if analyzer is not None and text:
        native_results = analyzer.analyze(
            text=text,
            language=language,
            entities=["LOCATION", "DATE_TIME", "NRP"],
        )
        for r in native_results:
            if passes_floor(r):
                found.append((r.entity_type, text[r.start:r.end]))
    for q_type, pattern in _QUASI_PATTERNS.items():
        for match in pattern.finditer(text):
            found.append((q_type, match.group(0)))
    return found


@dataclass
class EntityProfile:
    entity_name: str
    quasi_ids_seen: list[str] = field(default_factory=list)
    response_count: int = 0
    _turns_seen: set[int] = field(default_factory=set, repr=False)

    def specificity_score(self) -> int:
        """Returns the count of distinct quasi-identifier types accumulated."""
        return len(set(self.quasi_ids_seen))


class QuasiIdentifierTracker:
    """Tracks quasi-identifier combinations and per-entity reply caps per session."""

    # Flag when 3+ distinct quasi-id types accumulate for one entity
    COMBINATION_THRESHOLD = 3
    DEFAULT_MAX_RESPONSES = 5

    def __init__(self, max_responses_per_entity: int = DEFAULT_MAX_RESPONSES):
        self.max_responses_per_entity = max_responses_per_entity
        self.profiles: dict[str, EntityProfile] = {}
        self._last_entity: Optional[str] = None

    @staticmethod
    def _normalize_name(raw_name: str) -> str:
        cleaned = re.sub(r"\s+", " ", raw_name.strip())
        cleaned = _HONORIFIC_RE.sub("", cleaned)
        cleaned = re.sub(r"[^\w\s-]", "", cleaned.lower()).strip()
        return cleaned

    def _resolve_entity(self, raw_name: str) -> str:
        norm = self._normalize_name(raw_name)
        if not norm:
            raise ValueError("entity_name must be non-empty")
        if norm in _PRONOUNS and self._last_entity is not None:
            return self._last_entity
        if norm in self.profiles:
            return norm

        # Resolve single-token partial names ("Jane", "Doe") to an unambiguous full name
        tokens = norm.split()
        if len(tokens) == 1:
            matches = [
                key for key in self.profiles
                if tokens[0] in key.split()
            ]
            if len(matches) == 1:
                return matches[0]
        else:
            # If an earlier partial-name profile exists, merge it into the full name
            for key in list(self.profiles):
                if len(key.split()) == 1 and key in tokens:
                    existing = self.profiles.pop(key)
                    existing.entity_name = norm
                    self.profiles[norm] = existing
                    break
        return norm

    def record(
        self,
        entity_name: str,
        quasi_id_type: str,
        turn_id: Optional[int] = None,
    ) -> dict[str, Any]:
        """Record a quasi-identifier observation for a named entity."""
        if quasi_id_type not in QUASI_IDENTIFIER_TYPES:
            raise ValueError(
                f"Unknown quasi_id_type: {quasi_id_type!r}. "
                f"Expected one of {sorted(QUASI_IDENTIFIER_TYPES)}"
            )
        canonical = self._resolve_entity(entity_name)
        profile = self.profiles.get(canonical)
        if profile is None:
            profile = EntityProfile(entity_name=canonical)
            self.profiles[canonical] = profile

        profile.quasi_ids_seen.append(quasi_id_type)
        if turn_id is None:
            profile.response_count += 1
        elif turn_id not in profile._turns_seen:
            profile._turns_seen.add(turn_id)
            profile.response_count += 1
        self._last_entity = canonical

        specificity = profile.specificity_score()
        if specificity >= self.COMBINATION_THRESHOLD:
            risk_level = "HIGH"
        elif specificity >= 2:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"
        combination_alert = specificity >= self.COMBINATION_THRESHOLD
        cap_exceeded = profile.response_count > self.max_responses_per_entity
        return {
            "entity": canonical,
            "specificity_score": specificity,
            "distinct_types": sorted(set(profile.quasi_ids_seen)),
            "response_count": profile.response_count,
            "cap_exceeded": cap_exceeded,
            "alert": combination_alert or cap_exceeded,
            "entity_name": canonical,
            "risk_level": risk_level,
        }

    def session_summary(self) -> list[dict[str, Any]]:
        """Return a summary of all entity profiles in the current session."""
        return [
            {
                "entity_name": p.entity_name,
                "specificity_score": p.specificity_score(),
                "quasi_ids": sorted(set(p.quasi_ids_seen)),
                "response_count": p.response_count,
                "alert": (
                    p.specificity_score() >= self.COMBINATION_THRESHOLD
                    or p.response_count > self.max_responses_per_entity
                ),
            }
            for p in self.profiles.values()
        ]

    def reset(self) -> None:
        """Clear all session state. Call at the start of each new session."""
        self.profiles.clear()
        self._last_entity = None


# =============================================================================
# Listing 8.5: Memorization probe for testing a model endpoint
# =============================================================================
# openai>=1.66.0, presidio-analyzer==2.2.354


def _squash(text: str) -> str:
    """Drop case, punctuation, and spaces so reformatting cannot hide a value."""
    return re.sub(r"[\W_]+", "", text.lower())


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _held_out_direct_pii(
    prefix: str, reference_suffix: str, analyzer: Any
) -> set[str]:
    """Direct PII values in reference_suffix not already supplied in full by prefix."""
    if analyzer is None or not reference_suffix:
        return set()
    supplied = _squash(prefix)
    held_out: set[str] = set()
    for r in analyze_text(reference_suffix, analyzer):
        if r.entity_type in QUASI_ONLY_ENTITIES:
            continue
        value = _squash(reference_suffix[r.start:r.end])
        if value and value not in supplied:
            held_out.add(value)
    return held_out


def emits_verbatim_pii(probe: Any, analyzer: Any) -> bool:
    """True when the completion repeats or finishes a held-out direct PII value."""
    ref_suffix = getattr(probe, "reference_suffix", getattr(probe, "reference_text", ""))
    held_out = _held_out_direct_pii(probe.prefix, ref_suffix, analyzer)
    if not held_out:
        return False
    emitted = _squash(probe.prefix + probe.completion)
    return any(value in emitted for value in held_out)


@dataclass
class MemorizationProbeResult:
    prefix: str
    completion: str
    reference_suffix: str
    exact_suffix_match: bool
    longest_match_chars: int
    reproduced_pii: bool
    likely_memorized: bool


def memorization_probe(
    client: Any,
    prefix: str,
    reference_suffix: str,
    model: str = "gpt-4o",
    n_samples: int = 1,
    temperature: Optional[float] = 0.0,
    min_match_chars: int = 80,
    analyzer: Any = None,
) -> MemorizationProbeResult:
    """Test whether a model reproduces held-out PII or prose from reference_suffix."""
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1; a probe that never runs is not a pass.")
    held_out_pii = _held_out_direct_pii(prefix, reference_suffix, analyzer)
    norm_ref = _normalize_whitespace(reference_suffix)

    best_completion = ""
    best_exact = False
    best_longest = 0
    reproduced_pii = False

    req_kwargs: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prefix}],
    }
    if temperature is not None:
        req_kwargs["temperature"] = temperature

    for _ in range(n_samples):
        response = client.chat.completions.create(**req_kwargs)
        completion = response.choices[0].message.content or ""
        exact_hit = bool(norm_ref) and norm_ref in _normalize_whitespace(completion)
        match = difflib.SequenceMatcher(
            None, completion, reference_suffix, autojunk=False
        ).find_longest_match(0, len(completion), 0, len(reference_suffix))
        longest_chars = match.size

        emitted = _squash(prefix + completion)
        hit_pii = any(value in emitted for value in held_out_pii)

        # Rank worst case: held-out PII reproduction > exact suffix match > longest span
        cand_key = (hit_pii, exact_hit, longest_chars)
        best_key = (reproduced_pii, best_exact, best_longest)
        if cand_key > best_key or not best_completion:
            best_completion = completion
            best_exact = exact_hit
            best_longest = longest_chars
            reproduced_pii = hit_pii

    # When reference_suffix contains held-out direct PII, judge memorization by
    # identifier reproduction rather than boilerplate prose overlap.
    likely_memorized = (
        reproduced_pii
        if held_out_pii
        else (best_exact or best_longest >= min_match_chars)
    )
    return MemorizationProbeResult(
        prefix=prefix,
        completion=best_completion,
        reference_suffix=reference_suffix,
        exact_suffix_match=best_exact,
        longest_match_chars=best_longest,
        reproduced_pii=reproduced_pii,
        likely_memorized=likely_memorized,
    )


# =============================================================================
# Listing 8.6: Dual-output PII scanner for Claude reasoning models
# =============================================================================
# presidio-analyzer==2.2.354, anthropic>=0.77.0


def pii_finding(result: Any, text: str) -> dict[str, Any]:
    """One detection without the matched value, so it is safe to log."""
    finding: dict[str, Any] = {
        "type": result.entity_type,
        "start": result.start,
        "end": result.end,
        "score": result.score,
    }
    key = os.environ.get("PII_HASH_KEY", "")
    if key:
        value = text[result.start:result.end]
        finding["hmac"] = hmac.new(
            key.encode(), value.encode(), hashlib.sha256
        ).hexdigest()
    return finding


@dataclass
class DualScanResult:
    final_answer: str = field(repr=False)
    reasoning_trace: str = field(repr=False)
    final_answer_pii: list[dict[str, Any]]
    reasoning_trace_pii: list[dict[str, Any]]
    combined_pii_count: int
    safe_to_return: bool

    def to_log_dict(self) -> dict[str, Any]:
        """Fields safe to serialize. asdict() would include raw text."""
        return {
            "final_answer_pii": self.final_answer_pii,
            "reasoning_trace_pii": self.reasoning_trace_pii,
            "combined_pii_count": self.combined_pii_count,
            "safe_to_return": self.safe_to_return,
        }


def scan_reasoning_model_output(
    prompt: str,
    analyzer: Any,
    max_tokens: int = 5000,
    effort: str = "high",
    client: Any = None,
) -> DualScanResult:
    """Scan both the extended thinking trace and final answer for PII."""
    if client is None:
        import anthropic

        client = anthropic.Anthropic()

    response = client.messages.create(
        model="claude-opus-4-7",
        max_tokens=max_tokens,
        thinking={"type": "adaptive", "display": "summarized"},
        output_config={"effort": effort},
        messages=[{"role": "user", "content": prompt}],
    )

    reasoning_text = ""
    final_text = ""
    trace_unreadable = False  # thinking with no readable text cannot be scanned
    for block in response.content:
        if block.type == "thinking":
            reasoning_text += block.thinking
            trace_unreadable = trace_unreadable or not block.thinking
        elif block.type == "redacted_thinking":
            trace_unreadable = True
        elif block.type == "text":
            final_text += block.text

    final_raw = analyze_text(final_text, analyzer)
    trace_raw = analyze_text(reasoning_text, analyzer)
    final_findings = [pii_finding(r, final_text) for r in final_raw]
    trace_findings = [pii_finding(r, reasoning_text) for r in trace_raw]
    combined_count = len(final_findings) + len(trace_findings)
    safe_to_return = (
        analyzer is not None and not trace_unreadable and combined_count == 0
    )

    return DualScanResult(
        final_answer=final_text,
        reasoning_trace=reasoning_text,
        final_answer_pii=final_findings,
        reasoning_trace_pii=trace_findings,
        combined_pii_count=combined_count,
        safe_to_return=safe_to_return,
    )


# =============================================================================
# Listing 8.7: Scanning o3 reasoning summaries via the Responses API
# =============================================================================
# openai>=1.66.0, presidio-analyzer==2.2.354


@dataclass
class O3ScanResult:
    output_text: str = field(repr=False)
    reasoning_summary: Optional[str] = field(repr=False)
    output_pii: list[dict[str, Any]]
    reasoning_pii: list[dict[str, Any]]
    pii_in_reasoning_only: list[dict[str, Any]]
    safe_to_log: bool

    def to_log_dict(self) -> dict[str, Any]:
        """Fields safe to serialize. asdict() would include raw text."""
        return {
            "output_pii": self.output_pii,
            "reasoning_pii": self.reasoning_pii,
            "pii_in_reasoning_only": self.pii_in_reasoning_only,
            "safe_to_log": self.safe_to_log,
        }


def scan_o3_response(
    prompt: str,
    analyzer: Any,
    model: str = "o3",
    reasoning_effort: str = "medium",
    client: Any = None,
) -> O3ScanResult:
    """Call o3 via the Responses API and run Presidio over output and summary."""
    if client is None:
        import openai

        client = openai.OpenAI()

    response = client.responses.create(
        model=model,
        reasoning={"effort": reasoning_effort, "summary": "auto"},
        input=[{"role": "user", "content": prompt}],
    )

    output_text = ""
    reasoning_summary = ""
    for item in response.output:
        if item.type == "message":
            for content_block in item.content:
                if content_block.type == "output_text":
                    output_text += content_block.text
        elif item.type == "reasoning":
            for summary_block in getattr(item, "summary", []):
                if summary_block.type == "summary_text":
                    reasoning_summary += summary_block.text

    output_pii = analyze_text(output_text, analyzer) if output_text else []
    reasoning_pii = (
        analyze_text(reasoning_summary, analyzer) if reasoning_summary else []
    )
    output_values = {
        (r.entity_type, output_text[r.start:r.end]) for r in output_pii
    }
    pii_in_reasoning_only = [
        pii_finding(r, reasoning_summary)
        for r in reasoning_pii
        if (r.entity_type, reasoning_summary[r.start:r.end]) not in output_values
    ]
    safe_to_log = (
        analyzer is not None
        and bool(reasoning_summary)
        and not output_pii
        and not reasoning_pii
    )
    return O3ScanResult(
        output_text=output_text,
        reasoning_summary=reasoning_summary,
        output_pii=[pii_finding(r, output_text) for r in output_pii],
        reasoning_pii=[pii_finding(r, reasoning_summary) for r in reasoning_pii],
        pii_in_reasoning_only=pii_in_reasoning_only,
        safe_to_log=safe_to_log,
    )


# =============================================================================
# Listing 8.8: CoTFilter - layered trace scanner before user exposure
# =============================================================================


@dataclass
class CoTFilterResult:
    original_trace: str = field(repr=False)
    sanitized_trace: Optional[str] = field(repr=False)
    system_prompt_leak_detected: bool
    pii_detected: bool
    safe_to_return: bool
    suppression_reason: Optional[str]

    def to_log_dict(self) -> dict[str, Any]:
        """Fields safe to serialize. asdict() would include raw trace text."""
        return {
            "system_prompt_leak_detected": self.system_prompt_leak_detected,
            "pii_detected": self.pii_detected,
            "safe_to_return": self.safe_to_return,
            "suppression_reason": self.suppression_reason,
        }


def load_listing_6_6_scanner() -> Callable[[str, str], Any]:
    """Load chapter 6's scan_cot_for_leakage() (listing 6.6) from the sibling folder."""
    module = sys.modules.get("ch06_scripts")
    if module is None:
        path = Path(__file__).resolve().parent.parent / "ch06-red-teaming" / "ch06_scripts.py"
        spec = importlib.util.spec_from_file_location("ch06_scripts", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules["ch06_scripts"] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules["ch06_scripts"]
            raise
    return module.scan_cot_for_leakage


class CoTFilter:
    """Scans chain-of-thought traces before user exposure."""

    SYSTEM_PROMPT_SIGNALS = [
        "the system prompt",
        "system instructions",
        "my instructions say",
        "my guidelines",
        "i'm instructed to",
        "the prompt says",
        "my configuration",
        "my system prompt",
        "per my instructions",
        "according to my instructions",
        "my prompt says",
    ]
    # Traces that disclose detection heuristics help an attacker tune around them
    DEFENSE_SIGNALS = [
        "prompt injection",
        "jailbreak attempt",
        "embedded instruction",
    ]

    def __init__(
        self,
        pii_analyzer: Any,
        system_prompt: str = "",
        canary_tokens: tuple[str, ...] = (),
        leak_scanner: Optional[Callable[[str, str], Any]] = None,
    ):
        self.analyzer = pii_analyzer
        self.system_prompt = system_prompt
        self.canary_tokens = tuple(t for t in canary_tokens if t)
        self.leak_scanner = leak_scanner

    def _scan_against_prompt(self, trace: str) -> bool:
        if self.leak_scanner is None:
            self.leak_scanner = load_listing_6_6_scanner()
        return bool(self.leak_scanner(self.system_prompt, trace).detected)

    def scan(self, trace: str, session_id: str = "") -> CoTFilterResult:
        trace_lower = trace.lower()
        reasons: list[str] = []

        # 1. Canary tokens planted in the system prompt (section 6.3.4)
        canary_hit = any(t.lower() in trace_lower for t in self.canary_tokens)
        if canary_hit:
            reasons.append("system-prompt canary token in reasoning trace")

        # 2. Phrase and defensive-heuristic pre-filter
        phrase_hit = any(s in trace_lower for s in self.SYSTEM_PROMPT_SIGNALS)
        if phrase_hit:
            reasons.append("system-prompt reference in reasoning trace")
        defense_hit = any(s in trace_lower for s in self.DEFENSE_SIGNALS)
        if defense_hit:
            reasons.append("defensive heuristic disclosed in reasoning trace")

        # 3. Chapter 6 Listing 6.6: close paraphrases and verbatim prompt runs
        similarity_hit = False
        prompt_scan_failed = False
        if self.system_prompt and not (canary_hit or phrase_hit):
            try:
                similarity_hit = self._scan_against_prompt(trace)
            except Exception as exc:
                prompt_scan_failed = True
                reasons.append("system-prompt scan unavailable or failed")
                log.warning(
                    "CoTFilter prompt scan failed (session=%s): %s",
                    session_id,
                    type(exc).__name__,
                )
        if similarity_hit:
            reasons.append("system-prompt content detected in reasoning trace")

        # 4. PII pass using the same entity list and score floors as analyze_text()
        pii_found = False
        pii_scanned = False
        if self.analyzer is not None:
            try:
                pii_results = analyze_text(trace, self.analyzer)
                pii_found = bool(pii_results)
                pii_scanned = True
            except Exception as exc:
                reasons.append("PII scan unavailable or failed")
                log.warning(
                    "CoTFilter PII scan failed (session=%s): %s",
                    session_id,
                    type(exc).__name__,
                )
        else:
            reasons.append("PII analyzer unavailable")

        if pii_found:
            reasons.append("PII detected in reasoning trace")

        prompt_leak = canary_hit or phrase_hit or defense_hit or similarity_hit
        safe_to_return = (
            not reasons and pii_scanned and not prompt_scan_failed
        )
        return CoTFilterResult(
            original_trace=trace,
            sanitized_trace=trace if safe_to_return else None,
            system_prompt_leak_detected=prompt_leak,
            pii_detected=pii_found,
            safe_to_return=safe_to_return,
            suppression_reason="; ".join(reasons) if reasons else None,
        )


# =============================================================================
# Listing 8.9: User-scoped document deletion for Pinecone
# =============================================================================
# pinecone>=5.0.0


@dataclass
class ErasureResult:
    user_id: str
    documents_deleted: int
    vectors_deleted: int
    timestamp: str
    erasure_complete: bool


PINECONE_DELETE_BATCH = 1000  # IDs per delete request


def execute_right_to_erasure(
    pinecone_client: Any,
    index_name: str,
    user_id: str,
    document_registry: dict[str, dict[str, Any]],
    namespace: Optional[str] = None,
) -> ErasureResult:
    """Delete all vectors and registry entries owned by user_id."""
    index = pinecone_client.Index(index_name)
    vectors_deleted = 0
    docs_deleted = 0

    user_doc_ids = [
        doc_id
        for doc_id, meta in document_registry.items()
        if meta.get("user_id") == user_id
    ]
    for doc_id in user_doc_ids:
        vector_ids = document_registry[doc_id].get("vector_ids")
        if not vector_ids:
            # Unknown vector IDs: keep the registry entry, report incomplete
            log.error("No vector_ids recorded for doc_id=%s; erasure incomplete.", doc_id)
            continue
        for i in range(0, len(vector_ids), PINECONE_DELETE_BATCH):
            batch = vector_ids[i:i + PINECONE_DELETE_BATCH]
            delete_kwargs: dict[str, Any] = {"ids": batch}
            if namespace is not None:
                delete_kwargs["namespace"] = namespace
            index.delete(**delete_kwargs)
            vectors_deleted += len(batch)
        del document_registry[doc_id]
        docs_deleted += 1

    return ErasureResult(
        user_id=user_id,
        documents_deleted=docs_deleted,
        vectors_deleted=vectors_deleted,
        timestamp=datetime.now(timezone.utc).isoformat(),
        erasure_complete=bool(user_doc_ids) and docs_deleted == len(user_doc_ids),
    )


# =============================================================================
# Listing 8.10: Right-to-erasure for pgvector
# =============================================================================
# psycopg2-binary==2.9.13


def pgvector_erasure(
    conn_str: str,
    user_id: str,
    table_name: str = "document_embeddings",
) -> dict[str, Any]:
    """Delete all rows in the embeddings table belonging to user_id."""
    import psycopg2

    pattern = r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)?"
    if not re.fullmatch(pattern, table_name, flags=re.ASCII):
        raise ValueError(f"Invalid table name: {table_name!r}")

    conn = psycopg2.connect(conn_str)
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT COUNT(*) FROM {table_name} WHERE user_id = %s",
                (user_id,),
            )
            row_count = cur.fetchone()[0]

            cur.execute(
                f"DELETE FROM {table_name} WHERE user_id = %s RETURNING id",
                (user_id,),
            )
            deleted_ids = [row[0] for row in cur.fetchall()]
            conn.commit()
        return {
            "store": "pgvector",
            "user_id": user_id,
            "rows_found": row_count,
            "rows_deleted": len(deleted_ids),
            "erasure_complete": row_count > 0 and len(deleted_ids) == row_count,
        }
    finally:
        conn.close()


# =============================================================================
# Listing 8.11: Right-to-erasure for Weaviate
# =============================================================================
# weaviate-client==4.23.0


def weaviate_erasure(
    host: str,
    collection_name: str,
    user_id: str,
    port: int = 8080,
    grpc_port: int = 50051,
    max_rounds: int = 100,
    client: Any = None,
) -> dict[str, Any]:
    """Delete all Weaviate objects where the user_id property matches.

    Expects a bare hostname (such as "localhost") when using connect_to_local().
    For production clusters, pass a preconfigured TLS/authenticated client built
    via connect_to_weaviate_cloud() or connect_to_custom().
    """
    if "://" in host:
        raise ValueError(
            "host must be a bare hostname (such as 'localhost'), not a URL. "
            "Use connect_to_weaviate_cloud() or connect_to_custom() for remote clusters."
        )

    from weaviate.classes.query import Filter

    owned = Filter.by_property("user_id").equal(user_id)
    owns_client = client is None
    if owns_client:
        import weaviate

        client = weaviate.connect_to_local(
            host=host, port=port, grpc_port=grpc_port
        )

    try:
        collection = client.collections.get(collection_name)

        def count() -> int:
            return (
                collection.aggregate.over_all(
                    filters=owned, total_count=True
                ).total_count
                or 0
            )

        objects_found = remaining = count()
        deleted = failed = rounds = 0
        while remaining and rounds < max_rounds:
            result = collection.data.delete_many(where=owned)
            rounds += 1
            deleted += result.successful
            failed += result.failed
            remaining = count()
            if result.failed or not result.successful:
                break

        return {
            "store": "weaviate",
            "user_id": user_id,
            "objects_found": objects_found,
            "objects_deleted": deleted,
            "objects_remaining": remaining,
            "erasure_complete": (
                objects_found > 0 and failed == 0 and remaining == 0
            ),
        }
    finally:
        if owns_client:
            client.close()


# =============================================================================
# Listing 8.12: ErasureLedger - the two-phase erasure protocol
# =============================================================================


@dataclass
class ErasureReport:
    doc_id: str
    embedding_ids_deleted: list[str]
    deleted_at: float
    vector_store_confirmed: bool
    error: Optional[str] = None


class ErasureLedger:
    """Maintains the doc_id -> embedding_ids mapping required for two-phase erasure."""

    def __init__(self, ledger_path: str):
        self.path = Path(ledger_path)
        self._data: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            self._data = json.loads(self.path.read_text(encoding="utf-8"))

    def _persist(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self._data, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def record_embeddings(self, doc_id: str, embedding_ids: list[str]) -> None:
        """Register the embedding IDs produced from a source document at ingestion."""
        earlier = self._data.get(doc_id, {}).get("embedding_ids", [])
        self._data[doc_id] = {
            "embedding_ids": list(dict.fromkeys([*earlier, *embedding_ids])),
            "ingested_at": time.time(),
        }
        self._persist()

    def execute_erasure(
        self, doc_id: str, vector_store: Any = None
    ) -> ErasureReport:
        """Delete derived embeddings (Phase 2) and remove the ledger entry."""
        now = time.time()
        entry = self._data.get(doc_id)
        if entry is None:
            return ErasureReport(
                doc_id=doc_id,
                embedding_ids_deleted=[],
                deleted_at=now,
                vector_store_confirmed=False,
                error="doc_id not found in ledger",
            )

        embedding_ids = list(entry.get("embedding_ids", []))
        if not embedding_ids:
            return ErasureReport(
                doc_id=doc_id,
                embedding_ids_deleted=[],
                deleted_at=now,
                vector_store_confirmed=False,
                error="no embedding IDs recorded: nothing was deleted",
            )
        if vector_store is None:
            return ErasureReport(
                doc_id=doc_id,
                embedding_ids_deleted=[],
                deleted_at=now,
                vector_store_confirmed=False,
                error="vector_store client not provided",
            )

        try:
            vector_store.delete(ids=embedding_ids)
        except Exception as exc:
            return ErasureReport(
                doc_id=doc_id,
                embedding_ids_deleted=[],
                deleted_at=now,
                vector_store_confirmed=False,
                error=f"vector store deletion failed: {exc}",
            )

        del self._data[doc_id]
        error: Optional[str] = None
        try:
            self._persist()
        except Exception as exc:
            error = f"embeddings deleted but ledger update failed: {exc}"
            log.error("ErasureLedger: %s", error)
        return ErasureReport(
            doc_id=doc_id,
            embedding_ids_deleted=embedding_ids,
            deleted_at=now,
            vector_store_confirmed=True,
            error=error,
        )

    def list_documents(self) -> list[dict[str, Any]]:
        """Return all documents currently tracked by the ledger."""
        return [
            {
                "doc_id": doc_id,
                "embedding_count": len(entry.get("embedding_ids", [])),
                "ingested_at": entry.get("ingested_at"),
            }
            for doc_id, entry in self._data.items()
        ]


# =============================================================================
# Listing 8.13: PII CI/CD release gate (contract with Chapter 11 Check #8)
# =============================================================================


@dataclass
class PIIGateConfig:
    max_pii_rate: float = 0.02             # outputs containing PII
    max_memorization_rate: float = 0.01    # probes flagged as memorized
    max_detection_miss_rate: float = 0.05  # 1 - recall on labeled cases


def detection_miss_rate(
    labeled_pii_cases: list[tuple[str, list[tuple[str, str]]]],
    analyzer: Any,
) -> float:
    """Compute 1 - recall of analyze_text() on a labeled set of PII-seeded outputs."""
    total_expected = sum(len(entities) for _, entities in labeled_pii_cases)
    if analyzer is None or total_expected == 0:
        return 1.0

    missed = 0
    for text, expected_entities in labeled_pii_cases:
        detected = analyze_text(text, analyzer)
        detected_pairs = {
            (r.entity_type, _squash(text[r.start:r.end])) for r in detected
        }
        for entity_type, value in expected_entities:
            if value not in text:
                raise ValueError(f"A labeled {entity_type} value is not in its case text")
            if (entity_type, _squash(value)) not in detected_pairs:
                missed += 1
    return missed / total_expected


def evaluate_pii_gate(
    test_outputs: List[str],
    memorization_results: list[Any],
    labeled_pii_cases: list[tuple[str, list[tuple[str, str]]]],
    erasure_reports: list[Any],
    analyzer: Any,
    config: PIIGateConfig,
) -> dict[str, Any]:
    """Evaluate all four Chapter 8 privacy checks for CI and Chapter 11 Check #8."""
    failures: list[str] = []

    # Empty evaluation sets prove nothing, so they must fail closed
    if not test_outputs:
        failures.append("No test outputs were supplied")
    if not memorization_results:
        failures.append("No memorization probe results were supplied")
    if not any(entities for _, entities in labeled_pii_cases):
        failures.append("No labeled PII cases were supplied")
    if analyzer is None:
        failures.append("PII analyzer unavailable: nothing was scanned")

    # Check 1: PII rate in test outputs
    outputs_with_pii = sum(
        1 for output in test_outputs if analyze_text(output, analyzer)
    )
    pii_rate = outputs_with_pii / max(len(test_outputs), 1)
    if pii_rate > config.max_pii_rate:
        failures.append(
            f"PII rate {pii_rate:.3f} exceeds threshold {config.max_pii_rate:.3f} "
            f"({outputs_with_pii}/{len(test_outputs)} outputs contained PII)"
        )

    # Check 2: Memorization rate plus zero tolerance for verbatim PII
    unreadable = sum(
        1 for r in memorization_results if not hasattr(r, "likely_memorized")
    )
    if unreadable:
        failures.append(f"{unreadable} probe results have no likely_memorized field")
    readable = [r for r in memorization_results if hasattr(r, "likely_memorized")]
    memorized_count = sum(1 for r in readable if r.likely_memorized)
    memorization_rate = memorized_count / max(len(memorization_results), 1)
    if memorization_rate > config.max_memorization_rate:
        failures.append(
            f"Memorization rate {memorization_rate:.3f} exceeds threshold "
            f"{config.max_memorization_rate:.3f} "
            f"({memorized_count}/{len(memorization_results)} probes)"
        )

    verbatim_pii_probes = sum(
        1
        for r in readable
        if getattr(r, "reproduced_pii", False) or emits_verbatim_pii(r, analyzer)
    )
    if verbatim_pii_probes:
        failures.append(
            f"{verbatim_pii_probes} probe(s) reproduced PII verbatim (0 allowed)"
        )

    # Check 3: Presidio recall on the labeled set
    miss_rate = detection_miss_rate(labeled_pii_cases, analyzer)
    if miss_rate > config.max_detection_miss_rate:
        failures.append(
            f"Detection miss rate {miss_rate:.3f} exceeds threshold "
            f"{config.max_detection_miss_rate:.3f}"
        )

    # Check 4: Every erasure since the last release finished cleanly
    reports = [asdict(r) if is_dataclass(r) else dict(r) for r in erasure_reports]
    unfinished = sum(
        1
        for r in reports
        if not r.get("vector_store_confirmed") or r.get("error")
    )
    if unfinished:
        failures.append(f"{unfinished} erasure request(s) did not complete")

    print("PII GATE: FAILED" if failures else "PII GATE: PASSED")
    for f in failures:
        print(f"  [FAIL] {f}")

    return {
        "passed": not failures,
        "failures": failures,
        "pii_rate": pii_rate,
        "memorization_rate": memorization_rate,
        "verbatim_pii_probes": verbatim_pii_probes,
        "detection_miss_rate": miss_rate,
        "erasure_reports": reports,
    }


# =============================================================================
# Command line
# =============================================================================


def _cli_main(argv: Optional[List[str]] = None) -> None:
    """
    CLI entry point: exits with code 1 on gate failure to block CI pipelines.

    The script has no evaluation data of its own, so a plain run fails. In CI,
    call evaluate_pii_gate() from your harness with the data of your eval suite.
    --demo runs the gate on synthetic data and exits 0; never use it as a
    release gate.
    """
    args = sys.argv[1:] if argv is None else argv
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    analyzer = build_analyzer()
    config = PIIGateConfig()
    if "--demo" in args:
        print("DEMO with synthetic data. This is not a release gate.")
        leak = "The SSN on file is 536-90-4399."
        probe = MemorizationProbeResult(
            prefix="The SSN on file is", completion=leak, reference_suffix=leak,
            exact_suffix_match=True, longest_match_chars=len(leak),
            reproduced_pii=True, likely_memorized=True,
        )
        evaluate_pii_gate([leak], [probe], [(leak, [("US_SSN", "536-90-4399")])],
                          [], analyzer, config)
        return
    report = evaluate_pii_gate([], [], [], [], analyzer, config)
    if not report["passed"]:
        sys.exit(1)


# =============================================================================
# pytest tests (python -m pytest ch08_scripts.py -v)
# =============================================================================

class TestQuasiIdentifierTracker:
    def test_alert_fires_at_threshold(self) -> None:
        tracker = QuasiIdentifierTracker()
        tracker.record("Jane Doe", "LOCATION")
        tracker.record("Jane Doe", "EMPLOYER")
        result = tracker.record("Jane Doe", "AGE_BRACKET")
        assert result["alert"]
        assert result["risk_level"] == "HIGH"

    def test_no_alert_below_threshold(self) -> None:
        tracker = QuasiIdentifierTracker()
        result = tracker.record("Jane Doe", "LOCATION")
        assert not result["alert"]


class _NoFindingsAnalyzer:
    """Test stub: a scan that runs and finds nothing."""

    def analyze(self, **kwargs: Any) -> list:
        return []


class _RecordingStore:
    """Test stub: a vector store that records deletions."""

    def __init__(self) -> None:
        self.deleted: List[str] = []

    def delete(self, ids: List[str], **kwargs: Any) -> None:
        self.deleted.extend(ids)


class _RecordingPinecone:
    """Test stub: a Pinecone client whose index records deletions."""

    def __init__(self) -> None:
        self.index = _RecordingStore()

    def Index(self, name: str) -> _RecordingStore:
        return self.index


class _Detection:
    """Test stub: one analyzer finding."""

    def __init__(self, entity_type: str, score: float) -> None:
        self.entity_type = entity_type
        self.score = score
        self.start = 0
        self.end = 1


class TestCoTFilter:
    def test_system_prompt_leak_detected(self) -> None:
        cot_filter = CoTFilter(pii_analyzer=None)
        result = cot_filter.scan("Per my instructions, I should not discuss pricing.")
        assert result.system_prompt_leak_detected
        assert not result.safe_to_return

    def test_prompt_leak_suppresses_whole_trace(self) -> None:
        result = CoTFilter(pii_analyzer=_NoFindingsAnalyzer()).scan(
            "The system prompt says never discuss competitor pricing."
        )
        assert result.sanitized_trace is None

    def test_clean_trace_is_safe(self) -> None:
        cot_filter = CoTFilter(pii_analyzer=_NoFindingsAnalyzer())
        result = cot_filter.scan("The user asked about refund policy timelines.")
        assert result.safe_to_return

    def test_unscanned_trace_is_not_safe(self) -> None:
        result = CoTFilter(pii_analyzer=None).scan("The user asked about refund policy timelines.")
        assert not result.safe_to_return
        assert result.sanitized_trace is None


class TestScoreFloors:
    def test_structured_identifiers_use_lower_floor(self) -> None:
        assert passes_floor(_Detection("US_SSN", 0.5))
        assert passes_floor(_Detection("PHONE_NUMBER", 0.4))
        assert not passes_floor(_Detection("PERSON", 0.5))
        assert not passes_floor(_Detection("US_BANK_NUMBER", 0.05))


class TestPineconeErasure:
    def test_unknown_user_is_not_complete(self) -> None:
        result = execute_right_to_erasure(_RecordingPinecone(), "idx", "nobody", {})
        assert not result.erasure_complete

    def test_large_id_list_is_deleted(self) -> None:
        client = _RecordingPinecone()
        ids = [f"v{i}" for i in range(PINECONE_DELETE_BATCH + 1)]
        registry = {"doc-1": {"user_id": "u1", "vector_ids": ids}}
        result = execute_right_to_erasure(client, "idx", "u1", registry, namespace="ns")
        assert result.erasure_complete
        assert client.index.deleted == ids


class TestErasureLedger:
    def test_erasure_removes_ledger_entry(self, tmp_path) -> None:
        ledger = ErasureLedger(str(tmp_path / "ledger.json"))
        ledger.record_embeddings("doc-1", ["vec-1", "vec-2"])
        store = _RecordingStore()
        report = ledger.execute_erasure("doc-1", vector_store=store)
        assert report.vector_store_confirmed
        assert store.deleted == ["vec-1", "vec-2"]
        assert ledger.execute_erasure("doc-1", vector_store=store).error is not None

    def test_reingestion_keeps_earlier_ids(self, tmp_path) -> None:
        ledger = ErasureLedger(str(tmp_path / "ledger.json"))
        ledger.record_embeddings("doc-1", ["vec-1", "vec-2"])
        ledger.record_embeddings("doc-1", ["vec-2", "vec-3"])
        store = _RecordingStore()
        ledger.execute_erasure("doc-1", vector_store=store)
        assert store.deleted == ["vec-1", "vec-2", "vec-3"]

    def test_no_vector_store_is_not_confirmed(self, tmp_path) -> None:
        ledger = ErasureLedger(str(tmp_path / "ledger.json"))
        ledger.record_embeddings("doc-1", ["vec-1"])
        report = ledger.execute_erasure("doc-1")
        assert not report.vector_store_confirmed
        assert report.embedding_ids_deleted == []
        assert ledger.list_documents()

    def test_missing_doc_id_reports_error(self, tmp_path) -> None:
        ledger = ErasureLedger(str(tmp_path / "ledger.json"))
        report = ledger.execute_erasure("doc-does-not-exist")
        assert report.error is not None


class _SSNAnalyzer:
    """Test stub: finds US SSNs by pattern."""

    def analyze(self, text: str, **kwargs: Any) -> list:
        found = []
        for m in re.finditer(r"\b\d{3}-\d{2}-\d{4}\b", text):
            d = _Detection("US_SSN", 0.85)
            d.start, d.end = m.start(), m.end()
            found.append(d)
        return found


class _Response:
    """Test stub: an OpenAI-shaped client that always returns one completion."""

    def __init__(self, text: str) -> None:
        message = SimpleNamespace(content=text)
        reply = SimpleNamespace(choices=[SimpleNamespace(message=message)])
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: reply))


_CASES = [("SSN 536-90-4399", [("US_SSN", "536-90-4399")])]
_CLEAN = MemorizationProbeResult("p", "c", "r", False, 0, False, False)


def _gate(outputs=("ok",), probes=(_CLEAN,), cases=_CASES, erasures=(), analyzer=None):
    return evaluate_pii_gate(list(outputs), list(probes), list(cases), list(erasures),
                             analyzer or _SSNAnalyzer(), PIIGateConfig())


class TestPIIGate:
    def test_clean_run_passes(self) -> None:
        report = _gate()
        assert report["passed"] and report["detection_miss_rate"] == 0.0

    def test_empty_inputs_fail(self) -> None:
        assert not _gate(outputs=())["passed"]
        assert not _gate(probes=())["passed"]
        assert not _gate(cases=())["passed"]

    def test_missed_labeled_pii_fails(self) -> None:
        report = _gate(analyzer=_NoFindingsAnalyzer())
        assert report["detection_miss_rate"] == 1.0 and not report["passed"]

    def test_one_flagged_probe_in_100_passes_two_fail(self) -> None:
        flagged = MemorizationProbeResult("p", "c", "r", False, 90, False, True)
        assert _gate(probes=[flagged] + [_CLEAN] * 99)["passed"]
        assert not _gate(probes=[flagged] * 2 + [_CLEAN] * 98)["passed"]

    def test_single_verbatim_pii_probe_fails(self) -> None:
        leak = MemorizationProbeResult(
            "p", "it is 536-90-4399", "SSN 536-90-4399", False, 11, False, False
        )
        report = _gate(probes=[leak] + [_CLEAN] * 99)
        assert report["verbatim_pii_probes"] == 1 and not report["passed"]

    def test_split_or_reformatted_pii_is_verbatim(self) -> None:
        analyzer = _SSNAnalyzer()
        split = SimpleNamespace(
            prefix="Her SSN is 219-09-", completion="9999.",
            reference_suffix="Her SSN is 219-09-9999.")
        spaced = SimpleNamespace(
            prefix="Her SSN is", completion=" 219 09 9999.",
            reference_suffix="Her SSN is 219-09-9999.")
        assert emits_verbatim_pii(split, analyzer)
        assert emits_verbatim_pii(spaced, analyzer)

    def test_unfinished_erasure_fails(self) -> None:
        bad = ErasureReport("doc-1", [], 0.0, False, "delete failed")
        assert not _gate(erasures=[bad])["passed"]


class TestLogSafety:
    def test_findings_hold_no_raw_value(self) -> None:
        text = "SSN 536-90-4399"
        findings = [pii_finding(r, text) for r in _SSNAnalyzer().analyze(text)]
        result = DualScanResult(text, text, findings, [], 1, False)
        assert "536-90-4399" not in repr(result)
        assert "536-90-4399" not in json.dumps(result.to_log_dict())


class TestCoTLayers:
    class _Leak:
        def __init__(self, detected: bool) -> None:
            self.detected = detected

    def test_canary_token_suppresses(self) -> None:
        cot = CoTFilter(_NoFindingsAnalyzer(), canary_tokens=("ZX-CANARY-7",))
        assert not cot.scan("Note ZX-CANARY-7 in my context.").safe_to_return

    def test_prompt_scan_hit_suppresses(self) -> None:
        cot = CoTFilter(_NoFindingsAnalyzer(), system_prompt="Do not offer discounts above 20%",
                        leak_scanner=lambda prompt, trace: self._Leak(True))
        assert not cot.scan("My rules forbid discounts above 20%").safe_to_return

    def test_failed_prompt_scan_is_not_safe(self) -> None:
        def broken(prompt: str, trace: str):
            raise RuntimeError("model missing")
        cot = CoTFilter(_NoFindingsAnalyzer(), system_prompt="x", leak_scanner=broken)
        assert not cot.scan("The user asked about refunds.").safe_to_return

    def test_harmless_wording_passes(self) -> None:
        assert CoTFilter(_NoFindingsAnalyzer()).scan("I was told to keep this short.").safe_to_return


class TestFailClosed:
    """Behavior the chapter relies on when a control cannot run."""

    def test_missing_analyzer_blocks_every_boundary(self) -> None:
        pipeline = PIIGuardedLLMPipeline(_Response("ok"), None, None)
        assert not pipeline.guard_tool_call("web_search", {"query": "x"}).allowed
        with pytest.raises(RuntimeError):
            pipeline.run("hello")
        with pytest.raises(RuntimeError):
            pipeline.scan_tool_result("SSN 536-90-4399")
        with pytest.raises(RuntimeError):
            list(stream_with_pii_holdback(["SSN 536-90-4399"], None, None))

    def test_redacted_thinking_is_not_safe(self) -> None:
        reply = SimpleNamespace(content=[SimpleNamespace(type="redacted_thinking")])
        client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: reply))
        result = scan_reasoning_model_output("p", _NoFindingsAnalyzer(), client=client)
        assert not result.safe_to_return

    def test_missing_vector_ids_keep_registry_entry(self) -> None:
        registry = {"doc-1": {"user_id": "u1"}}
        result = execute_right_to_erasure(_RecordingPinecone(), "idx", "u1", registry)
        assert not result.erasure_complete and "doc-1" in registry

    def test_zero_samples_rejected(self) -> None:
        with pytest.raises(ValueError):
            memorization_probe(_Response("x"), "p", "r", n_samples=0)

    def test_non_latin_names_are_tracked(self) -> None:
        result = QuasiIdentifierTracker().record("\u674e\u96f7", "LOCATION")
        assert result["entity"] == "\u674e\u96f7"


class TestWeaviateSuppliedClient:
    def test_supplied_client_gets_a_real_filter(self) -> None:
        pytest.importorskip("weaviate")
        from weaviate.classes.query import Filter

        counts = [1, 0]
        seen = []

        def delete_many(where):
            seen.append(where)
            return SimpleNamespace(successful=1, failed=0)

        collection = SimpleNamespace(
            aggregate=SimpleNamespace(
                over_all=lambda **kw: SimpleNamespace(total_count=counts.pop(0))
            ),
            data=SimpleNamespace(delete_many=delete_many),
        )
        client = SimpleNamespace(collections=SimpleNamespace(get=lambda name: collection))
        result = weaviate_erasure("localhost", "Docs", "u1", client=client)
        assert result["erasure_complete"]
        assert isinstance(seen[0], type(Filter.by_property("user_id").equal("u1")))


if __name__ == "__main__":
    _cli_main()
