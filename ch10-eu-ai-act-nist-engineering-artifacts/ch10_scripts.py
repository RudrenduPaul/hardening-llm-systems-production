"""Companion code for Chapter 10: Engineering AI Compliance:
The EU AI Act, NIST, and Incident Artifacts.

Hardening LLM Systems in Production (Manning Publications)

Synchronized 1:1 with Chapter 10 listings (Listings 10.1 through 10.14) after
addressing all technical and developmental review comments.

Dependencies (versions are set in the repository's requirements.txt):
  - Python >= 3.10 (standard library covers Listings 10.1 and 10.3-10.14)
  - pyyaml        optional YAML export in Listing 10.2 (AnnexIVPackage)
  - cryptography  optional Ed25519 signing in Listing 10.4
  - pytest        regression suite (test_ch10_scripts.py)

Run this file directly for an offline demo of every component.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

try:
    import yaml
except ImportError:  # pragma: no cover - optional dependency
    yaml = None  # type: ignore[assignment]

try:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey,
        Ed25519PublicKey,
    )
    HAS_CRYPTOGRAPHY = True
except ImportError:  # pragma: no cover - optional dependency
    InvalidSignature = Exception  # type: ignore[assignment,misc]
    Ed25519PrivateKey = None  # type: ignore[assignment,misc]
    Ed25519PublicKey = None  # type: ignore[assignment,misc]
    HAS_CRYPTOGRAPHY = False


# =============================================================================
# Shared Constants & Helpers (Single Source of Truth across Chapter 10)
# =============================================================================

ANNEX_IV_REQUIRED_FIELDS: tuple[str, ...] = (
    "system_name",
    "system_version",
    "intended_purpose",
    "deployment_date",
    "operator_name",
    "model_family",
    "model_version",
    "training_data_description",
    "architecture_description",
    "human_oversight_design",
)

# Legacy 5-artifact subset kept for convenience lookups; full gates always
# enforce every key in ANNEX_IV_ARTIFACT_MAP.
ANNEX_IV_ARTIFACT_PATH_FIELDS: tuple[str, ...] = (
    "red_team_report_path",
    "bias_assessment_path",
    "adversarial_robustness_path",
    "evaluation_results_path",
    "self_assessment_path",
)

PLACEHOLDER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*(todo|tbd|tba|n/a|na|none|placeholder|pending|wip|draft)\b", re.I),
    re.compile(r"\b(todo:|tbd:|fixme:|coming soon|lorem ipsum|replace_me)\b", re.I),
)

_ENV_PLACEHOLDER_KEYS = (
    "replace-with-32-plus-byte-secret-key",
    "change-me-to-a-random-32-char-string",
)

# Only these keys may point at a folder of records instead of a single file.
ANNEX_IV_DIRECTORY_KEYS = frozenset({"finetuning_records_path"})

# These artifacts carry a schema: they must be JSON objects, and a
# not-applicable statement cannot stand in for them.
_SCHEMA_KEYS = frozenset({
    "evaluation_results_path",
    "red_team_report_path",
    "risk_classification_record_path",
    "change_impact_record_path",
})

# Clock skew tolerated before a timestamp counts as being in the future.
_MAX_CLOCK_SKEW_SECONDS = 300.0

# Start-anchored stub markers apply only to short text, so a long document that
# opens with a word such as "Draft" or "None" is not rejected.
_MAX_STUB_CHARS = 200


def _is_filled(value: Any) -> bool:
    """Reject None, empty/whitespace strings, and empty or all-blank lists/dicts."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, set)):
        return len(value) > 0 and all(_is_filled(item) for item in value)
    if isinstance(value, dict):
        return len(value) > 0
    return True


def _canonical_json_bytes(obj: Any) -> bytes:
    """Serialize obj to deterministic UTF-8 JSON bytes (RFC 8785-style)."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _artifact_files(path: Path) -> list[Path]:
    """Files behind one artifact path (more than one only for a folder)."""
    if path.is_dir():
        return sorted(p for p in path.rglob("*") if p.is_file())
    return [path] if path.is_file() else []


def _is_artifact_file(path: Any) -> bool:
    """True only for a non-empty regular file (Path("") would be the current directory)."""
    if not isinstance(path, str) or not path.strip():
        return False
    p = Path(path)
    return p.is_file() and p.stat().st_size > 0


def _sha256_path(path: Path) -> str:
    """Digest of a file, or of the relative names and digests inside a folder."""
    if not path.is_dir():
        return _sha256_file(path)
    listing = [[f.relative_to(path).as_posix(), _sha256_file(f)] for f in _artifact_files(path)]
    return _sha256_bytes(_canonical_json_bytes(listing))


def _write_text(path: Any, text: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def _sha256_salted(text: str, salt: str) -> str:
    """Compute SHA-256(salt + ':' + text) to resist dictionary attacks on short text."""
    return hashlib.sha256(f"{salt}:{text}".encode("utf-8")).hexdigest()


def verify_salted_hash(text: str, salt: str, expected_hash: str) -> bool:
    """Verify a salted text hash in constant time."""
    computed = _sha256_salted(text, salt)
    return hmac.compare_digest(computed, expected_hash)


def _load_signing_key(env_var: str = "PROVENANCE_SIGNING_KEY") -> bytes:
    """Load symmetric signing key from environment, rejecting weak/placeholder values."""
    raw = os.environ.get(env_var, "").strip()
    if len(raw) < 32 or raw in _ENV_PLACEHOLDER_KEYS:
        raise ValueError(
            f"{env_var} must be set to a non-placeholder secret of at least 32 characters."
        )
    return raw.encode("utf-8")


def _parse_iso_or_epoch(value: Any) -> Optional[float]:
    """Parse an ISO-8601 string or numeric Unix timestamp into epoch seconds."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str) and value.strip():
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            return None
    return None


def _is_signed_na_statement(payload: Any) -> bool:
    """Allow an explicit, dated, signed not-applicable statement instead of a raw 'n/a'."""
    if not isinstance(payload, dict):
        return False
    return (
        payload.get("status") == "not_applicable"
        and _is_filled(payload.get("reason"))
        and _is_filled(payload.get("signed_by"))
        and _parse_iso_or_epoch(payload.get("signed_at") or payload.get("generated_at"))
        is not None
    )


def _is_placeholder_text(text: str) -> bool:
    """Detect stub files such as 'TODO: run red team', 'TBD', 'n/a', or 'placeholder'."""
    stripped = text.strip()
    if not stripped:
        return True
    for index, pattern in enumerate(PLACEHOLDER_PATTERNS):
        if index == 0 and len(stripped) > _MAX_STUB_CHARS:
            continue
        if pattern.search(stripped):
            return True
    return False


def _extract_artifact_timestamp(
    path: Path,
    artifact_key: str,
    artifact_generated_at: Optional[dict[str, Any]] = None,
    now: Optional[float] = None,
) -> Optional[float]:
    """Return the oldest of every recorded generation time and the filesystem mtime.

    Times can be recorded in artifact_generated_at or inside a JSON artifact.
    Returns None if no time is recorded (so fresh git checkouts cannot disguise
    stale files via current mtime), or if one is unreadable or in the future.
    """
    claims: list[Any] = []
    if artifact_generated_at and artifact_generated_at.get(artifact_key) not in (None, ""):
        claims.append(artifact_generated_at[artifact_key])

    files = _artifact_files(path)
    for item in files:
        try:
            payload = json.loads(item.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError):
            continue
        if isinstance(payload, dict):
            claims.extend(
                payload[ts_key]
                for ts_key in ("generated_at", "signed_at", "date", "captured_at")
                if ts_key in payload
            )

    current = now if now is not None else time.time()
    times = [_parse_iso_or_epoch(claim) for claim in claims]
    if not times or any(t is None or t - current > _MAX_CLOCK_SKEW_SECONDS for t in times):
        return None
    return min(times + [item.stat().st_mtime for item in files])


def _validate_artifact_content(
    artifact_key: str,
    path: Path,
    expected_model_version: Optional[str] = None,
) -> list[str]:
    """Validate non-empty, non-placeholder content and minimal schemas for key artifacts."""
    errors: list[str] = []
    raw_bytes = path.read_bytes()
    if not raw_bytes.strip():
        return [f"{artifact_key}: file is empty ({path})"]

    # Binary formats like PDF/PNG are accepted once non-empty (magic-byte check optional)
    suffix = path.suffix.lower()
    needs_schema = artifact_key in _SCHEMA_KEYS
    if suffix in (".pdf", ".png", ".jpg", ".jpeg", ".svg") and not needs_schema:
        return errors

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        if needs_schema:
            return [f"{artifact_key}: must be a UTF-8 JSON object ({path})"]
        return errors

    payload: Any = None
    is_json = False
    try:
        payload = json.loads(text)
        is_json = True
    except ValueError:
        payload = None

    if is_json and _is_signed_na_statement(payload):
        if needs_schema:
            return [f"{artifact_key}: a not-applicable statement cannot replace this record"]
        return errors

    if is_json and payload in ({}, []):
        return [f"{artifact_key}: JSON artifact is empty ({path})"]

    if not is_json and _is_placeholder_text(text):
        return [f"{artifact_key}: contains placeholder/stub text ({path})"]

    if is_json and isinstance(payload, dict):
        # Scan string values for bare placeholders
        for k, v in payload.items():
            # "none" is a valid Annex III area: the system is outside Annex III.
            if (
                artifact_key == "risk_classification_record_path"
                and k == "annex_iii_area"
                and str(v).strip().lower() == "none"
            ):
                continue
            if isinstance(v, str) and _is_placeholder_text(v):
                errors.append(f"{artifact_key}.{k}: contains placeholder text '{v}'")

    # Minimal schema enforcement for critical compliance artifacts
    if artifact_key == "evaluation_results_path":
        if not (is_json and isinstance(payload, dict)):
            errors.append(f"{artifact_key}: must be a JSON object")
        else:
            for req in ("model_version", "generated_at", "signed_by", "gate_passed"):
                if req not in payload or not _is_filled(payload.get(req)):
                    errors.append(f"{artifact_key}: missing required schema key '{req}'")
            if payload.get("gate_passed") is not True:
                errors.append(f"{artifact_key}: gate_passed must be True")
            if expected_model_version and payload.get("model_version") != expected_model_version:
                errors.append(
                    f"{artifact_key}: model_version '{payload.get('model_version')}' "
                    f"!= expected '{expected_model_version}'"
                )
            for metric_flag in ("hallucination_rate", "pii_leakage_passed", "bias_gate_passed"):
                if metric_flag not in payload:
                    errors.append(
                        f"{artifact_key}: missing Ch 3/8/9 gate field '{metric_flag}'"
                    )
            for flag in ("pii_leakage_passed", "bias_gate_passed"):
                if flag in payload and payload[flag] is not True:
                    errors.append(f"{artifact_key}: {flag} must be True")

    elif artifact_key == "red_team_report_path":
        if not (is_json and isinstance(payload, dict)):
            errors.append(f"{artifact_key}: must be a JSON object with findings and date")
        else:
            if not isinstance(payload.get("findings"), list):
                errors.append(f"{artifact_key}: must include a 'findings' list")
            if _parse_iso_or_epoch(payload.get("date") or payload.get("generated_at")) is None:
                errors.append(f"{artifact_key}: missing valid 'date' or 'generated_at'")
            if not _is_filled(payload.get("signed_by")):
                errors.append(f"{artifact_key}: missing 'signed_by' (Annex IV point 2(g))")
            open_critical = payload.get("critical_open_findings", 0)
            if not isinstance(open_critical, int) or open_critical != 0:
                errors.append(f"{artifact_key}: unresolved critical red-team findings remain")

    elif artifact_key == "risk_classification_record_path":
        if not (is_json and isinstance(payload, dict)):
            errors.append(f"{artifact_key}: must be a JSON classification record")
        else:
            for req in (
                "annex_iii_area",
                "article_6_3_reasoning",
                "role",
                "signed_by",
                "signed_at",
            ):
                if not _is_filled(payload.get(req)):
                    errors.append(f"{artifact_key}: missing required key '{req}'")
            if not isinstance(payload.get("profiling_natural_persons"), bool):
                errors.append(f"{artifact_key}: 'profiling_natural_persons' must be boolean")
            if not isinstance(payload.get("is_high_risk"), bool):
                errors.append(f"{artifact_key}: 'is_high_risk' must be boolean")
            if (
                str(payload.get("annex_iii_area", "")).strip().lower() != "none"
                and payload.get("profiling_natural_persons") is True
                and payload.get("is_high_risk") is False
            ):
                errors.append(
                    f"{artifact_key}: profiling of natural persons keeps Annex III system "
                    "high-risk under Article 6(3)"
                )

    elif artifact_key == "change_impact_record_path":
        if not (is_json and isinstance(payload, dict)):
            errors.append(f"{artifact_key}: must be a JSON change-impact record")
        else:
            for req in ("new_version", "decision", "signed_by", "signed_at"):
                if not _is_filled(payload.get(req)):
                    errors.append(f"{artifact_key}: missing required key '{req}'")
            # A model change names the model in new_version. A prompt, tool, or
            # intended-use change names the model it was assessed on separately.
            component = payload.get("changed_component", "model_version")
            version_field = "new_version" if component == "model_version" else "model_version"
            if expected_model_version and payload.get(version_field) != expected_model_version:
                errors.append(
                    f"{artifact_key}: {version_field} '{payload.get(version_field)}' "
                    f"!= expected '{expected_model_version}'"
                )
            decision = payload.get("decision")
            if decision not in ("routine_change", "substantial_modification", "new_intended_purpose"):
                errors.append(f"{artifact_key}: invalid decision '{decision}'")
            if decision in ("substantial_modification", "new_intended_purpose"):
                if payload.get("new_conformity_assessment_completed") is not True:
                    errors.append(
                        f"{artifact_key}: '{decision}' requires a completed new conformity "
                        "assessment under Article 43(4)"
                    )

    return errors


# =============================================================================
# Listing 10.1: Annex IV Artifact Map, Classification/Change Records, & Indexer
# =============================================================================

ANNEX_IV_ARTIFACT_MAP: dict[str, dict[str, Any]] = {
    # Keys use the book's six-section grouping aligned to Annex IV points:
    # 1 -> point 1, 2 -> point 2, 3 -> point 3, 4 -> point 5, 5 -> point 6,
    # 6 -> points 2(g), 7, 8, and Article 43 conformity records.
    "section_1_general_description": {
        "required": [
            "architecture_diagram_path",
            "model_card_path",
            "intended_use_policy_path",
            "risk_classification_record_path",  # Art. 6(3), 6(4), 49(2)
        ],
        "owner": "Platform engineering + ML engineering + Product/Legal",
        "cadence": "On major version / model update / use case change",
        "format": "PDF + versioned Markdown + signed JSON",
    },
    "section_2_system_elements": {
        "required": [
            "data_pipeline_diagram_path",
            "training_data_doc_path",
            "gpai_model_documentation_path",  # Art. 53(1)(b) Model Doc Form
            "model_version_history_path",
            "finetuning_records_path",
        ],
        "owner": "ML engineering",
        "cadence": "On pipeline change / dataset change / model update",
        "format": "PDF + Markdown CHANGELOG + vendor Form",
    },
    "section_3_monitoring_control": {
        "required": [
            "dashboard_config_path",
            "alert_runbook_path",
            "human_oversight_protocol_path",
            "human_review_decision_log_path",  # Art. 14 review queue export
            "operational_procedures_path",
        ],
        "owner": "Platform engineering + on-call rotation",
        "cadence": "On threshold change / monthly log export",
        "format": "JSON export + PDF (named owner)",
    },
    "section_4_risk_management": {
        "required": [
            "risk_assessment_path",
            "red_team_report_path",
            "bias_assessment_path",
            "adversarial_robustness_path",
        ],
        "owner": "Security + ML fairness",
        "cadence": "Quarterly + after major changes",
        "format": "PDF + signed JSON",
    },
    "section_5_lifecycle_changes": {
        "required": [
            "changelog_path",
            "model_update_log_path",
            "system_prompt_changelog_path",
            "change_impact_record_path",  # Art. 3(23), 43(4), Annex IV 2(f)
            "deployment_approval_records_path",
        ],
        "owner": "ML engineering + Engineering manager",
        "cadence": "Every model, prompt, or tool change",
        "format": "Markdown + signed JSON",
    },
    "section_6_conformity_assessment": {
        "required": [
            "evaluation_results_path",
            "third_party_audit_report_path",
            "self_assessment_path",
            "eu_declaration_of_conformity_path",  # Annex IV point 8 / Art. 47
        ],
        "owner": "ML engineering + Engineering leadership + Legal",
        "cadence": "Before market placement + after substantial modification",
        "format": "Signed JSON + PDF",
    },
}

ALL_ANNEX_IV_ARTIFACT_KEYS: tuple[str, ...] = tuple(
    key
    for section in ANNEX_IV_ARTIFACT_MAP.values()
    for key in section["required"]
)


# Freshness limits in days for long-lived documents, which change on events
# (a substantial modification, a new use, a new audit) more than on a calendar.
# Every other key is operational evidence and takes max_artifact_age_days.
# These values are engineering defaults from this book, not a legal requirement.
ANNEX_IV_MAX_AGE_DAYS: dict[str, int] = {
    "intended_use_policy_path": 365,
    "risk_classification_record_path": 365,
    "third_party_audit_report_path": 365,
    "self_assessment_path": 365,
    "eu_declaration_of_conformity_path": 365,
}


@dataclass
class RiskClassificationRecord:
    """Versioned EU AI Act risk classification artifact (Articles 6(3), 6(4), 49(2))."""

    system_name: str
    system_version: str
    annex_iii_area: str  # e.g., "none", "creditworthiness", "employment"
    article_6_3_reasoning: str
    profiling_natural_persons: bool
    is_high_risk: bool
    role: str  # "provider", "deployer", or "both"
    article_50_applicable: bool
    eu_db_registration_required: bool
    signed_by: str
    signed_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def __post_init__(self) -> None:
        # Article 6(3): profiling of natural persons keeps an Annex III system high-risk.
        if self.annex_iii_area.strip().lower() != "none" and self.profiling_natural_persons:
            self.is_high_risk = True

    def to_json(self, output_path: Optional[str] = None) -> str:
        payload = json.dumps(asdict(self), indent=2)
        if output_path:
            _write_text(output_path, payload)
        return payload


@dataclass
class ChangeImpactRecord:
    """Substantial modification assessment (Article 3(23), Article 43(4), Annex IV 2(f))."""

    change_id: str
    changed_component: str  # "model_version", "system_prompt", "tool_set", "intended_use"
    previous_version: str
    new_version: str
    within_predetermined_envelope: bool
    before_eval_summary: dict[str, Any]
    after_eval_summary: dict[str, Any]
    decision: str  # "routine_change", "substantial_modification", "new_intended_purpose"
    signed_by: str
    signed_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    new_conformity_assessment_completed: bool = False
    model_version: str = ""  # required when changed_component is not "model_version"

    @property
    def requires_new_conformity_assessment(self) -> bool:
        return self.decision in ("substantial_modification", "new_intended_purpose")

    def to_json(self, output_path: Optional[str] = None) -> str:
        data = asdict(self)
        if not data["model_version"]:
            del data["model_version"]
        data["requires_new_conformity_assessment"] = (
            self.requires_new_conformity_assessment
        )
        payload = json.dumps(data, indent=2)
        if output_path:
            _write_text(output_path, payload)
        return payload


def generate_annex_iv_index(
    deployment_config: dict[str, Any],
    max_artifact_age_days: int = 30,
    expected_model_version: Optional[str] = None,
    now: Optional[float] = None,
    artifact_generated_at: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Audit every key in ANNEX_IV_ARTIFACT_MAP for presence, freshness, and schema validity.

    Single source of truth shared by AnnexIVPackage and annex_iv_ci_gate.
    """
    current_ts = now if now is not None else time.time()
    artifacts_map = deployment_config.get("artifacts", deployment_config)
    generated_at_map = dict(deployment_config.get("artifact_generated_at") or {})
    generated_at_map.update(artifact_generated_at or {})
    model_ver = expected_model_version or deployment_config.get("model_version")

    sections_status: dict[str, dict[str, Any]] = {}
    sections_with_gaps: list[str] = []
    sections_with_stale_artifacts: list[str] = []
    sections_with_invalid_artifacts: list[str] = []
    missing_artifacts: list[str] = []
    stale_artifacts: list[str] = []
    invalid_artifacts: list[str] = []
    artifact_hashes: dict[str, str] = {}

    total_required = 0
    total_valid = 0

    for section_name, meta in ANNEX_IV_ARTIFACT_MAP.items():
        sec_present: list[str] = []
        sec_missing: list[str] = []
        sec_stale: list[str] = []
        sec_invalid: list[str] = []

        for key in meta["required"]:
            total_required += 1
            raw_path = artifacts_map.get(key) or deployment_config.get(key)
            if not _is_filled(raw_path):
                sec_missing.append(key)
                missing_artifacts.append(key)
                continue

            path = Path(str(raw_path))
            is_folder = key in ANNEX_IV_DIRECTORY_KEYS and path.is_dir()
            files = _artifact_files(path) if (path.is_file() or is_folder) else []
            if not files:
                sec_missing.append(key)
                missing_artifacts.append(key)
                continue

            sec_present.append(key)
            artifact_hashes[key] = _sha256_path(path)

            content_errors = [
                error
                for item in files
                for error in _validate_artifact_content(
                    key, item, expected_model_version=model_ver
                )
            ]
            if content_errors:
                sec_invalid.extend(content_errors)
                invalid_artifacts.extend(content_errors)
                continue

            ts = _extract_artifact_timestamp(path, key, generated_at_map, now=current_ts)
            if ts is None:
                msg = f"{key}: no usable generation timestamp (missing, unreadable, or in the future)"
                sec_stale.append(msg)
                stale_artifacts.append(msg)
                continue

            age_days = (current_ts - ts) / 86400.0
            limit_days = ANNEX_IV_MAX_AGE_DAYS.get(key, max_artifact_age_days)
            if (current_ts - ts) > limit_days * 86400.0:
                msg = f"{key}: stale ({age_days:.1f} days old > {limit_days}d limit)"
                sec_stale.append(msg)
                stale_artifacts.append(msg)
                continue

            total_valid += 1

        if sec_missing:
            sections_with_gaps.append(section_name)
        if sec_stale:
            sections_with_stale_artifacts.append(section_name)
        if sec_invalid:
            sections_with_invalid_artifacts.append(section_name)

        sections_status[section_name] = {
            "owner": meta["owner"],
            "cadence": meta["cadence"],
            "format": meta["format"],
            "present": sec_present,
            "missing": sec_missing,
            "stale": sec_stale,
            "invalid": sec_invalid,
            "complete": not (sec_missing or sec_stale or sec_invalid),
        }

    ready = (
        not missing_artifacts
        and not stale_artifacts
        and not invalid_artifacts
    )
    return {
        "generated_at": current_ts,
        "ready_for_audit": ready,
        "total_required": total_required,
        "total_valid": total_valid,
        "sections_with_gaps": sections_with_gaps,
        "sections_with_stale_artifacts": sections_with_stale_artifacts,
        "sections_with_invalid_artifacts": sections_with_invalid_artifacts,
        "missing_artifacts": missing_artifacts,
        "stale_artifacts": stale_artifacts,
        "invalid_artifacts": invalid_artifacts,
        "artifact_hashes": artifact_hashes,
        "sections": sections_status,
    }


# =============================================================================
# Listing 10.2: Annex IV Documentation Package Generator
# =============================================================================

class CompletenessScore(dict):
    """The completeness_score() result: a dict that also compares and formats as its score.

    The number behaviour keeps callers such as the chapter 11 gate working.
    """

    def __float__(self) -> float:
        return float(self["score"])

    def __lt__(self, other: Any) -> bool:
        return float(self) < other

    def __le__(self, other: Any) -> bool:
        return float(self) <= other

    def __gt__(self, other: Any) -> bool:
        return float(self) > other

    def __ge__(self, other: Any) -> bool:
        return float(self) >= other

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, (int, float)):
            return float(self) == other
        return dict.__eq__(self, other)

    __hash__ = None  # type: ignore[assignment]

    def __format__(self, spec: str) -> str:
        return format(float(self), spec) if spec else str(dict(self))


class ArtifactGaps(dict):
    """The missing_or_stale_artifacts() result: "missing", "stale", and "invalid" lists.

    Iterating yields each affected artifact key once, so set(result) is empty
    when nothing is wrong.
    """

    def __iter__(self):
        names = [
            entry.split(":", 1)[0].split(".", 1)[0]
            for entries in self.values()
            for entry in entries
        ]
        return iter(dict.fromkeys(names))


@dataclass
class AnnexIVPackage:
    """Assembles an EU AI Act Annex IV documentation package backed by ANNEX_IV_ARTIFACT_MAP."""

    # General description (Annex IV, point 1)
    system_name: str
    system_version: str
    intended_purpose: str
    deployment_date: str
    operator_name: str
    # System elements (Annex IV, point 2)
    model_family: str
    model_version: str
    training_data_description: str
    architecture_description: str
    components: list[str] = field(default_factory=list)
    # Monitoring and control (Annex IV, point 3)
    monitoring_metrics: list[str] = field(default_factory=list)
    alert_thresholds: dict[str, Any] = field(default_factory=dict)
    human_oversight_design: str = ""
    # Risk management (Annex IV, point 5)
    risk_categories_addressed: list[str] = field(default_factory=list)
    # Single-source-of-truth artifact registry keyed by ALL_ANNEX_IV_ARTIFACT_KEYS
    artifacts: dict[str, str] = field(default_factory=dict)
    artifact_generated_at: dict[str, str] = field(default_factory=dict)
    artifact_hashes: dict[str, str] = field(default_factory=dict)
    # Retention rules (Art. 18(1): 10 years docs; Art. 19/26(6): >= 6 months logs)
    documentation_retention_years: int = 10
    log_retention_months: int = 6
    eu_main_establishment: str = ""
    lead_supervisory_authority: str = ""
    package_signature: str = ""
    signature_algorithm: str = ""
    audit_log_entry_hash: str = ""
    # Per-artifact path arguments from earlier versions; copied into `artifacts`.
    red_team_report_path: str = ""
    bias_assessment_path: str = ""
    adversarial_robustness_path: str = ""
    evaluation_results_path: str = ""
    self_assessment_path: str = ""
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    schema_version: str = "annex-iv-v3.0"
    # Optional release provenance, read by the chapter 11 gate.
    model_versions: list[str] = field(default_factory=list)  # further routed models
    commit_sha: str = ""
    config_hash: str = ""

    def __post_init__(self) -> None:
        for key in ANNEX_IV_ARTIFACT_PATH_FIELDS:
            if getattr(self, key):
                self.artifacts.setdefault(key, getattr(self, key))

    @classmethod
    def from_yaml(cls, yaml_str: str) -> "AnnexIVPackage":
        """Deserialize from a YAML string."""
        if yaml is None:
            raise ImportError("pyyaml>=6.0 is required for YAML serialization.")
        data = yaml.safe_load(yaml_str)
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def register_artifact(
        self,
        artifact_key: str,
        file_path: str,
        generated_at: Optional[str] = None,
    ) -> None:
        """Register an artifact path against ANNEX_IV_ARTIFACT_MAP and record its digest."""
        if artifact_key not in ALL_ANNEX_IV_ARTIFACT_KEYS:
            raise ValueError(f"Unknown Annex IV artifact key: {artifact_key}")
        self.artifacts[artifact_key] = file_path
        if generated_at:
            self.artifact_generated_at[artifact_key] = generated_at
        p = Path(file_path)
        if file_path and (p.is_file() or (artifact_key in ANNEX_IV_DIRECTORY_KEYS and p.is_dir())):
            self.artifact_hashes[artifact_key] = _sha256_path(p)

    def compute_artifact_hashes(self) -> dict[str, str]:
        """Compute SHA-256 digests for all existing artifacts in the package."""
        hashes: dict[str, str] = {}
        for key in ALL_ANNEX_IV_ARTIFACT_KEYS:
            raw_path = self.artifacts.get(key)
            if not raw_path:
                continue
            path = Path(raw_path)
            if path.is_file() or (key in ANNEX_IV_DIRECTORY_KEYS and path.is_dir()):
                hashes[key] = _sha256_path(path)
        self.artifact_hashes = hashes
        return hashes

    def missing_required_fields(self) -> list[str]:
        return [
            f for f in ANNEX_IV_REQUIRED_FIELDS if not _is_filled(getattr(self, f, None))
        ]

    def missing_or_stale_artifacts(
        self,
        max_artifact_age_days: int = 30,
        now: Optional[float] = None,
    ) -> dict[str, list[str]]:
        """Check presence, freshness, placeholder rejection, and schema validity."""
        idx = generate_annex_iv_index(
            {
                "artifacts": self.artifacts,
                "artifact_generated_at": self.artifact_generated_at,
                "model_version": self.model_version,
            },
            max_artifact_age_days=max_artifact_age_days,
            expected_model_version=self.model_version,
            now=now,
        )
        return ArtifactGaps(
            missing=idx["missing_artifacts"],
            stale=idx["stale_artifacts"],
            invalid=idx["invalid_artifacts"],
        )

    def completeness_score(
        self,
        max_artifact_age_days: int = 30,
        now: Optional[float] = None,
    ) -> dict[str, Any]:
        """Return weighted completeness across required metadata fields and all Annex IV artifacts."""
        missing_fields = self.missing_required_fields()
        idx = generate_annex_iv_index(
            {
                "artifacts": self.artifacts,
                "artifact_generated_at": self.artifact_generated_at,
                "model_version": self.model_version,
            },
            max_artifact_age_days=max_artifact_age_days,
            expected_model_version=self.model_version,
            now=now,
        )
        total_items = len(ANNEX_IV_REQUIRED_FIELDS) + idx["total_required"]
        valid_fields = len(ANNEX_IV_REQUIRED_FIELDS) - len(missing_fields)
        valid_items = valid_fields + idx["total_valid"]
        score = round(valid_items / total_items, 4) if total_items else 0.0
        ready = (not missing_fields) and idx["ready_for_audit"]
        return CompletenessScore(
            score=score,
            ready_for_audit=ready,
            missing_fields=missing_fields,
            missing_artifacts=idx["missing_artifacts"],
            stale_artifacts=idx["stale_artifacts"],
            invalid_artifacts=idx["invalid_artifacts"],
            total_items=total_items,
            valid_items=valid_items,
        )

    def sign_and_anchor(
        self,
        audit_log: Optional["TamperEvidentAuditLog"] = None,
        signing_key: Optional[bytes] = None,
        signer: Optional[Callable[[bytes], str]] = None,
        signature_algorithm: str = "hmac-sha256",
    ) -> str:
        """Hash artifacts, sign the canonical package payload, and optionally anchor to audit log."""
        self.compute_artifact_hashes()
        unsigned = asdict(self)
        unsigned.pop("package_signature", None)
        unsigned.pop("signature_algorithm", None)
        unsigned.pop("audit_log_entry_hash", None)
        canonical = _canonical_json_bytes(unsigned)

        if signer is not None:
            if signature_algorithm == "hmac-sha256":
                raise ValueError("Pass signature_algorithm naming the signer's algorithm.")
            self.package_signature = signer(canonical)
            self.signature_algorithm = signature_algorithm
        else:
            key = signing_key if signing_key is not None else _load_signing_key()
            self.package_signature = hmac.new(key, canonical, hashlib.sha256).hexdigest()
            self.signature_algorithm = "hmac-sha256"

        if audit_log is not None:
            self.audit_log_entry_hash = audit_log.append(
                "annex_iv_package_signed",
                {
                    "system_name": self.system_name,
                    "system_version": self.system_version,
                    "model_version": self.model_version,
                    "package_sha256": _sha256_bytes(canonical),
                    "signature_algorithm": self.signature_algorithm,
                    "package_signature": self.package_signature,
                },
            )
        return self.package_signature

    def to_json(self, output_path: Optional[str] = None) -> str:
        payload = json.dumps(asdict(self), indent=2)
        if output_path:
            _write_text(output_path, payload)
        return payload

    def to_yaml(self, output_path: Optional[str] = None) -> str:
        if yaml is None:
            raise ImportError("pyyaml>=6.0 is required for YAML serialization.")
        payload = yaml.safe_dump(asdict(self), sort_keys=False, allow_unicode=True)
        if output_path:
            _write_text(output_path, payload)
        return payload


# =============================================================================
# Listing 10.3: Annex IV Completeness Checker for CI/CD Integration
# =============================================================================

def check_annex_iv_completeness(
    package_path: str,
    min_completeness_score: float = 1.0,
    max_artifact_age_days: int = 30,
    exit_on_fail: bool = True,
    now: Optional[float] = None,
) -> bool:
    """Load an Annex IV package JSON and validate completeness against ANNEX_IV_ARTIFACT_MAP."""
    def _fail(msg: str) -> bool:
        print(f"ANNEX IV GATE FAILED: {msg}")
        if exit_on_fail:
            sys.exit(1)
        return False

    try:
        data = json.loads(Path(package_path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return _fail(f"Package not found at {package_path}")
    except ValueError as exc:
        return _fail(f"Invalid JSON at {package_path}: {exc}")

    if not isinstance(data, dict):
        return _fail(f"Package at {package_path} is not a JSON object")

    missing_fields = [f for f in ANNEX_IV_REQUIRED_FIELDS if not _is_filled(data.get(f))]
    if missing_fields:
        return _fail(f"Missing required fields: {missing_fields}")

    idx = generate_annex_iv_index(
        data,
        max_artifact_age_days=max_artifact_age_days,
        expected_model_version=data.get("model_version"),
        now=now,
    )

    total_items = len(ANNEX_IV_REQUIRED_FIELDS) + idx["total_required"]
    valid_items = (len(ANNEX_IV_REQUIRED_FIELDS) - len(missing_fields)) + idx["total_valid"]
    score = valid_items / total_items if total_items else 0.0

    # Verify recorded artifact SHA-256 hashes if present
    recorded_hashes = data.get("artifact_hashes", {})
    hash_mismatches = [
        k
        for k, digest in recorded_hashes.items()
        if k in idx["artifact_hashes"] and idx["artifact_hashes"][k] != digest
    ]

    if hash_mismatches:
        return _fail(f"Artifact SHA-256 hash mismatch after package generation: {hash_mismatches}")

    # Invalid content always fails. Missing and stale files count against the score.
    if score < min_completeness_score or idx["invalid_artifacts"]:
        return _fail(
            f"score={score:.2%} < {min_completeness_score:.0%}; "
            f"missing={idx['missing_artifacts']}, stale={idx['stale_artifacts']}, "
            f"invalid={idx['invalid_artifacts']}"
        )

    print(f"ANNEX IV COMPLETENESS PASSED: {score:.0%} ({valid_items}/{total_items} verified)")
    return True


# =============================================================================
# Listing 10.4: Output Provenance Recorder (Salted Hashing + Asymmetric/HMAC)
# =============================================================================

@dataclass
class ProvenanceRecord:
    """Compact signed provenance record without raw PII text."""

    record_id: str
    timestamp_utc: float
    model_id: str
    model_version: str
    prompt_template_version: str
    user_session_id: str  # pseudonymous session identifier
    retrieved_documents: list[dict[str, str]]  # sorted [{doc_id, content_hash}]
    retrieval_context_hash: str  # order-independent SHA-256 over retrieved_documents
    input_hash: str  # SHA-256(input_salt + ':' + user_input)
    output_hash: str  # SHA-256(output_salt + ':' + model_output)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    guardrail_decisions: list[dict[str, Any]] = field(default_factory=list)
    generation_params: dict[str, Any] = field(default_factory=dict)
    reasoning_summary_hash: Optional[str] = None  # hosted reasoning summary digest
    reviewer_id: Optional[str] = None
    trace_export_hash: Optional[str] = None  # Langfuse/OTel export SHA-256
    signature_algorithm: str = "hmac-sha256"
    signature: str = ""


@dataclass
class ProvenanceBundle:
    """Pairs the provenance table row with per-record salts stored in the application log."""

    record: ProvenanceRecord
    input_salt: str
    output_salt: str


class Ed25519KeyPair:
    """Optional asymmetric key helper for third-party auditor verification (KMS/HSM pattern)."""

    def __init__(self, private_key: Any = None, public_key: Any = None):
        if not HAS_CRYPTOGRAPHY:
            raise ImportError(
                "Install cryptography>=42.0 for local Ed25519 keys, or pass a KMS/HSM signer."
            )
        if private_key is None and public_key is None:
            private_key = Ed25519PrivateKey.generate()
        self.private_key = private_key
        self.public_key = public_key or private_key.public_key()

    def sign(self, payload: bytes) -> str:
        return self.private_key.sign(payload).hex()

    def verify(self, payload: bytes, signature_hex: str) -> bool:
        try:
            self.public_key.verify(bytes.fromhex(signature_hex), payload)
            return True
        except (InvalidSignature, ValueError):
            return False


def _provenance_signing_bytes(record: ProvenanceRecord) -> bytes:
    """Build the canonical JSON byte string, excluding the signature field."""
    payload = asdict(record)
    payload.pop("signature", None)
    return _canonical_json_bytes(payload)


def create_provenance_record(
    model_id: str,
    model_version: str,
    prompt_template_version: str,
    session_id: str,
    user_input: str,
    model_output: str,
    retrieved_documents: Optional[list[dict[str, str]]] = None,
    tool_calls: Optional[list[dict[str, Any]]] = None,
    guardrail_decisions: Optional[list[dict[str, Any]]] = None,
    generation_params: Optional[dict[str, Any]] = None,
    reasoning_summary: Optional[str] = None,
    reviewer_id: Optional[str] = None,
    trace_export_hash: Optional[str] = None,
    signing_key: Optional[bytes] = None,
    asymmetric_signer: Optional[Callable[[bytes], str]] = None,
    signature_algorithm: str = "hmac-sha256",
    audit_log: Optional["TamperEvidentAuditLog"] = None,
) -> ProvenanceBundle:
    """Create a salted, canonicalized, cryptographically signed provenance record.

    - Salts are returned in ProvenanceBundle so they stay alongside raw text in
      the application log rather than inside the provenance table.
    - Retrieved documents are sorted by doc_id before hashing so retrieval order
      does not alter retrieval_context_hash.
    - Use asymmetric_signer (Ed25519/ECDSA in KMS or HSM) for third-party auditor
      verifiability; HMAC-SHA256 proves integrity only to holders of the shared secret.
      Name its algorithm in signature_algorithm.
    - Canonical JSON here sorts keys and drops whitespace. It is not a full RFC 8785
      implementation (number formatting differs), so verifiers in other languages
      need a JCS library on both sides.
    """
    if asymmetric_signer is not None and signature_algorithm == "hmac-sha256":
        raise ValueError("Pass signature_algorithm naming the asymmetric signer's algorithm.")
    input_salt = os.urandom(16).hex()
    output_salt = os.urandom(16).hex()

    normalized_docs: list[dict[str, str]] = []
    for doc in retrieved_documents or []:
        doc_id = str(doc["doc_id"])
        content_hash = doc.get("content_hash") or _sha256_bytes(
            str(doc.get("content", "")).encode("utf-8")
        )
        normalized_docs.append({"doc_id": doc_id, "content_hash": content_hash})
    normalized_docs.sort(key=lambda d: (d["doc_id"], d["content_hash"]))

    retrieval_hash = _sha256_bytes(_canonical_json_bytes(normalized_docs))
    input_hash = _sha256_salted(user_input, input_salt)
    output_hash = _sha256_salted(model_output, output_salt)
    reasoning_hash = (
        _sha256_salted(reasoning_summary, output_salt)
        if reasoning_summary is not None
        else None
    )

    now_ts = time.time()
    record_id = hashlib.sha256(
        f"{session_id}:{now_ts}:{os.urandom(8).hex()}".encode("utf-8")
    ).hexdigest()[:16]

    algo = signature_algorithm if asymmetric_signer is not None else "hmac-sha256"
    record = ProvenanceRecord(
        record_id=record_id,
        timestamp_utc=now_ts,
        model_id=model_id,
        model_version=model_version,
        prompt_template_version=prompt_template_version,
        user_session_id=session_id,
        retrieved_documents=normalized_docs,
        retrieval_context_hash=retrieval_hash,
        input_hash=input_hash,
        output_hash=output_hash,
        tool_calls=list(tool_calls or []),
        guardrail_decisions=list(guardrail_decisions or []),
        generation_params=dict(generation_params or {}),
        reasoning_summary_hash=reasoning_hash,
        reviewer_id=reviewer_id,
        trace_export_hash=trace_export_hash,
        signature_algorithm=algo,
        signature="",
    )

    canonical = _provenance_signing_bytes(record)
    if asymmetric_signer is not None:
        record.signature = asymmetric_signer(canonical)
    else:
        key = signing_key if signing_key is not None else _load_signing_key()
        record.signature = hmac.new(key, canonical, hashlib.sha256).hexdigest()

    if audit_log is not None:
        audit_log.append(
            "provenance_record_anchored",
            {
                "record_id": record.record_id,
                "model_version": record.model_version,
                "trace_export_hash": record.trace_export_hash,
                "record_signature": record.signature,
            },
        )

    return ProvenanceBundle(
        record=record,
        input_salt=input_salt,
        output_salt=output_salt,
    )


def verify_provenance_record(
    record: ProvenanceRecord,
    signing_key: Optional[bytes] = None,
    asymmetric_verifier: Optional[Callable[[bytes, str], bool]] = None,
) -> bool:
    """Verify the signature of a ProvenanceRecord against its canonical JSON bytes."""
    canonical = _provenance_signing_bytes(record)
    if asymmetric_verifier is not None:
        return asymmetric_verifier(canonical, record.signature)
    key = signing_key if signing_key is not None else _load_signing_key()
    expected = hmac.new(key, canonical, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, record.signature)


class ProvenanceLog:
    """Appends signed ProvenanceRecords to a JSONL file and reloads them.

    Only the record is written. Salts stay with the raw text in the application log.
    """

    def __init__(self, log_path: Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: "ProvenanceRecord | ProvenanceBundle") -> None:
        if isinstance(record, ProvenanceBundle):
            record = record.record
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(record)) + "\n")

    def load_all(self) -> list[ProvenanceRecord]:
        if not self.log_path.exists():
            return []
        with open(self.log_path, encoding="utf-8") as fh:
            return [ProvenanceRecord(**json.loads(line)) for line in fh if line.strip()]


# =============================================================================
# Listing 10.5: Immutable Audit Log with Tamper Detection & Segment Sealing
# =============================================================================

class TamperEvidentAuditLog:
    """Append-only hash-chained audit log.

    Production note: this file-backed implementation requires a single writer
    (or a dedicated sequencer service across multiple pods). Advisory file locks
    guard same-host concurrent processes; seal segments periodically and archive
    each sealed file + head_hash to S3 Object Lock in compliance mode or an
    RFC 3161 timestamping authority.
    """

    def __init__(self, log_path: str):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.log_path.exists():
            self.log_path.write_text("", encoding="utf-8")
        self._last_hash = self._compute_last_hash()

    @contextmanager
    def _exclusive_lock(self):
        lock_path = self.log_path.with_suffix(self.log_path.suffix + ".lock")
        with open(lock_path, "a+", encoding="utf-8") as lock_file:
            if fcntl is not None:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _compute_last_hash(self) -> str:
        lines = [
            line
            for line in self.log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return json.loads(lines[-1])["hash"] if lines else "genesis"

    def append(self, event_type: str, payload: dict[str, Any]) -> str:
        """Append a tamper-evident entry under an exclusive lock and return its hash."""
        # Round-trip first, so the hashed payload equals what is read back.
        payload = json.loads(json.dumps(payload))
        with self._exclusive_lock():
            self._last_hash = self._compute_last_hash()
            entry: dict[str, Any] = {
                "timestamp": time.time(),
                "event_type": event_type,
                "payload": payload,
                "prev_hash": self._last_hash,
            }
            entry_hash = _sha256_bytes(_canonical_json_bytes(entry))
            entry["hash"] = entry_hash
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, sort_keys=True) + "\n")
                fh.flush()
            self._last_hash = entry_hash
            return entry_hash

    def verify_integrity(self, expected_head: Optional[str] = None) -> dict[str, Any]:
        """Verify every link from genesis and optionally require an externally stored head.

        expected_head must still be in the chain; entries appended after it are
        covered only by a newer stored head. Removal of entries this instance had
        already read or written is detected without it. The chain is unkeyed, so
        only a head stored outside the writer's reach detects a rebuilt log.
        """
        text = (
            self.log_path.read_text(encoding="utf-8", errors="replace")
            if self.log_path.exists()
            else ""
        )
        lines = [line for line in text.splitlines() if line.strip()]
        prev_hash = "genesis"
        seen = {prev_hash}

        def _broken(index: int, reason: str, **extra: Any) -> dict[str, Any]:
            return {"status": "broken", "broken_at_entry": index, "reason": reason, **extra}

        for idx, line in enumerate(lines):
            try:
                entry = json.loads(line)
            except ValueError:
                entry = None
            if not isinstance(entry, dict):
                return _broken(idx, "corrupt_json")
            if entry.get("prev_hash") != prev_hash:
                return _broken(idx, "prev_hash_mismatch")
            stored_hash = entry.get("hash")
            entry_without_hash = {k: v for k, v in entry.items() if k != "hash"}
            if stored_hash != _sha256_bytes(_canonical_json_bytes(entry_without_hash)):
                return _broken(idx, "entry_hash_mismatch")
            prev_hash = stored_hash
            seen.add(stored_hash)

        for required in (expected_head, self._last_hash):
            if required is not None and required not in seen:
                return _broken(
                    len(lines),
                    "head_hash_mismatch_or_truncation",
                    expected_head=required,
                    found_head=prev_hash,
                )

        return {
            "status": "intact",
            "entry_count": len(lines),
            "entries_verified": len(lines),
            "head_hash": prev_hash,
            "anchored": expected_head is not None,
        }

    def seal_segment(self, segment_id: Optional[str] = None) -> dict[str, Any]:
        """Produce a seal manifest to archive alongside an immutable S3 Object Lock backup."""
        verification = self.verify_integrity()
        if verification["status"] != "intact":
            raise RuntimeError(f"Cannot seal broken audit log: {verification}")
        return {
            "segment_id": segment_id or f"seg-{int(time.time())}",
            "log_path": str(self.log_path),
            "entry_count": verification["entry_count"],
            "head_hash": verification["head_hash"],
            "segment_sha256": _sha256_file(self.log_path),
            "sealed_at": datetime.now(timezone.utc).isoformat(),
            "recommended_storage": "S3 Object Lock (COMPLIANCE mode) or RFC 3161 TSA",
        }


# =============================================================================
# Listings 10.6 & 10.7: Unified 20-Control NIST AI 600-1 Catalog, Triage & Tracker
# =============================================================================

class ClusterPriority(str, Enum):
    HIGH = "high"      # address before production launch
    MEDIUM = "medium"  # address in first post-launch sprint
    LOW = "low"        # address in quarterly review


class ImplementationStatus(str, Enum):
    NOT_STARTED = "not_started"
    IN_PROGRESS = "in_progress"
    IMPLEMENTED = "implemented"
    VERIFIED = "verified"


@dataclass
class NistAction:
    """Single canonical control item shared by NistTriageReport and Appendix A Tables A.2-A.3."""

    action_id: str
    cluster: str
    risk_category: str
    description: str
    engineering_artifact: str
    book_reference: str
    deployment_frequency: str = "High"  # "High", "Medium", or "Low"
    implemented: bool = False
    evidence_path: str = ""
    priority: ClusterPriority = ClusterPriority.HIGH
    complexity: int = 1


# Single unified 20-control catalog covering all 4 operational clusters AND
# all 12 NIST AI 600-1 risk categories (eliminating parallel inventories).
CANONICAL_NIST_CONTROLS: tuple[dict[str, Any], ...] = (
    # Cluster 1: Output validation
    {
        "action_id": "NIST-01",
        "cluster": "Output validation",
        "risk_category": "Confabulation",
        "description": "Maintain domain-keyed golden evaluation set and gate hallucination regressions in CI",
        "engineering_artifact": "evaluation_results_path",
        "book_reference": "Ch 2, Ch 3",
        "deployment_frequency": "High",
        "priority": ClusterPriority.HIGH,
        "complexity": 2,
    },
    {
        "action_id": "NIST-02",
        "cluster": "Output validation",
        "risk_category": "Information Integrity",
        "description": "Enforce citation grounding checks for RAG outputs against retrieved passages (MP-2.3-001)",
        "engineering_artifact": "evaluation_results_path",
        "book_reference": "Ch 2, Ch 5",
        "deployment_frequency": "High",
        "priority": ClusterPriority.HIGH,
        "complexity": 2,
    },
    {
        "action_id": "NIST-03",
        "cluster": "Output validation",
        "risk_category": "Dangerous, Violent, or Hateful Content",
        "description": "Run input/output content safety filters blocking high-severity harm and Art. 5 prohibited media",
        "engineering_artifact": "evaluation_results_path",
        "book_reference": "Ch 9",
        "deployment_frequency": "High",
        "priority": ClusterPriority.HIGH,
        "complexity": 2,
    },
    {
        "action_id": "NIST-04",
        "cluster": "Output validation",
        "risk_category": "Obscene, Degrading, and/or Abusive Content",
        "description": "Enforce toxicity and abusive-content guardrails with fail-closed CI thresholds",
        "engineering_artifact": "evaluation_results_path",
        "book_reference": "Ch 9",
        "deployment_frequency": "High",
        "priority": ClusterPriority.HIGH,
        "complexity": 1,
    },
    {
        "action_id": "NIST-05",
        "cluster": "Output validation",
        "risk_category": "Information Security",
        "description": "Sign per-request provenance records with salted hashes, retrieval doc IDs, and trace digests",
        "engineering_artifact": "operational_procedures_path",
        "book_reference": "Ch 10 (10.4)",
        "deployment_frequency": "High",
        "priority": ClusterPriority.HIGH,
        "complexity": 2,
    },
    # Cluster 2: Human oversight design
    {
        "action_id": "NIST-06",
        "cluster": "Human oversight design",
        "risk_category": "Human-AI Configuration",
        "description": "Define mandatory human sign-off categories and log every review/override decision",
        "engineering_artifact": "human_review_decision_log_path",
        "book_reference": "Ch 10 (10.3)",
        "deployment_frequency": "High",
        "priority": ClusterPriority.HIGH,
        "complexity": 2,
    },
    {
        "action_id": "NIST-07",
        "cluster": "Human oversight design",
        "risk_category": "Human-AI Configuration",
        "description": "Implement per-session stop flag and kill switch verifiable within 5 minutes without deploy",
        "engineering_artifact": "human_oversight_protocol_path",
        "book_reference": "Ch 7, Ch 10 (10.8)",
        "deployment_frequency": "High",
        "priority": ClusterPriority.HIGH,
        "complexity": 2,
    },
    {
        "action_id": "NIST-08",
        "cluster": "Human oversight design",
        "risk_category": "Information Security",
        "description": "Deploy prompt injection defense-in-depth and tool allowlists with dispatcher enforcement",
        "engineering_artifact": "red_team_report_path",
        "book_reference": "Ch 4, Ch 7",
        "deployment_frequency": "High",
        "priority": ClusterPriority.HIGH,
        "complexity": 3,
    },
    {
        "action_id": "NIST-09",
        "cluster": "Human oversight design",
        "risk_category": "Information Security",
        "description": "Run quarterly automated red-team and adversarial robustness scans against active releases",
        "engineering_artifact": "adversarial_robustness_path",
        "book_reference": "Ch 6",
        "deployment_frequency": "High",
        "priority": ClusterPriority.HIGH,
        "complexity": 3,
    },
    {
        "action_id": "NIST-10",
        "cluster": "Human oversight design",
        "risk_category": "Human-AI Configuration",
        "description": "Maintain named on-call escalation path, runbook SLAs, and monthly kill-switch drills",
        "engineering_artifact": "alert_runbook_path",
        "book_reference": "Ch 10 (10.7, 10.8)",
        "deployment_frequency": "Medium",
        "priority": ClusterPriority.MEDIUM,
        "complexity": 1,
    },
    # Cluster 3: Monitoring and alerting
    {
        "action_id": "NIST-11",
        "cluster": "Monitoring and alerting",
        "risk_category": "Confabulation",
        "description": "Track production hallucination rate and RAG retrieval drift as continuous time series",
        "engineering_artifact": "dashboard_config_path",
        "book_reference": "Ch 11",
        "deployment_frequency": "High",
        "priority": ClusterPriority.HIGH,
        "complexity": 2,
    },
    {
        "action_id": "NIST-12",
        "cluster": "Monitoring and alerting",
        "risk_category": "Data Privacy",
        "description": "Scan inputs/outputs for PII leakage and alert when detection exceeds 2 SD over baseline",
        "engineering_artifact": "dashboard_config_path",
        "book_reference": "Ch 8, Ch 11",
        "deployment_frequency": "High",
        "priority": ClusterPriority.HIGH,
        "complexity": 2,
    },
    {
        "action_id": "NIST-13",
        "cluster": "Monitoring and alerting",
        "risk_category": "Harmful Bias and Homogenization",
        "description": "Run counterfactual bias probes per release and monthly production bias drift reports",
        "engineering_artifact": "bias_assessment_path",
        "book_reference": "Ch 9, Ch 10 (10.7)",
        "deployment_frequency": "Medium",
        "priority": ClusterPriority.MEDIUM,
        "complexity": 2,
    },
    {
        "action_id": "NIST-14",
        "cluster": "Monitoring and alerting",
        "risk_category": "CBRN Information or Capabilities",
        "description": "Monitor high-risk dual-use/CBRN refusal rates or document signed scope exclusion (MG-4.1-002)",
        "engineering_artifact": "risk_assessment_path",
        "book_reference": "Ch 9, Ch 10 (10.5)",
        "deployment_frequency": "Medium",
        "priority": ClusterPriority.MEDIUM,
        "complexity": 2,
    },
    {
        "action_id": "NIST-15",
        "cluster": "Monitoring and alerting",
        "risk_category": "Value Chain and Component Integration",
        "description": "Alert on P99 latency or behavior shifts signaling unannounced upstream vendor model changes",
        "engineering_artifact": "dashboard_config_path",
        "book_reference": "Ch 11",
        "deployment_frequency": "Medium",
        "priority": ClusterPriority.MEDIUM,
        "complexity": 1,
    },
    # Cluster 4: Data governance (owned datasets + Art. 10(6) + GPAI vendor docs)
    {
        "action_id": "NIST-16",
        "cluster": "Data governance",
        "risk_category": "Data Privacy",
        "description": "Document golden and red-team test sets (provenance, representativeness, gaps, versioning; Art. 10(6))",
        "engineering_artifact": "training_data_doc_path",
        "book_reference": "Ch 2, Ch 10 (10.5)",
        "deployment_frequency": "High",
        "priority": ClusterPriority.HIGH,
        "complexity": 2,
    },
    {
        "action_id": "NIST-17",
        "cluster": "Data governance",
        "risk_category": "Intellectual Property",
        "description": "Track RAG corpus and fine-tuning dataset sources, licenses, freshness, and commercial-use rights",
        "engineering_artifact": "data_pipeline_diagram_path",
        "book_reference": "Ch 5, Ch 10 (10.3)",
        "deployment_frequency": "Medium",
        "priority": ClusterPriority.MEDIUM,
        "complexity": 2,
    },
    {
        "action_id": "NIST-18",
        "cluster": "Data governance",
        "risk_category": "Value Chain and Component Integration",
        "description": "Request and archive GPAI provider Art. 53(1)(b) Model Documentation Form for base models",
        "engineering_artifact": "gpai_model_documentation_path",
        "book_reference": "Ch 10 (10.3)",
        "deployment_frequency": "Medium",
        "priority": ClusterPriority.MEDIUM,
        "complexity": 1,
    },
    {
        "action_id": "NIST-19",
        "cluster": "Data governance",
        "risk_category": "Data Privacy",
        "description": "Record PII scrubbing, RBAC access controls, and lineage for owned RAG and fine-tuning data",
        "engineering_artifact": "finetuning_records_path",
        "book_reference": "Ch 5, Ch 8",
        "deployment_frequency": "Medium",
        "priority": ClusterPriority.MEDIUM,
        "complexity": 2,
    },
    {
        "action_id": "NIST-20",
        "cluster": "Data governance",
        "risk_category": "Environmental Impacts",
        "description": "Record inference/fine-tuning compute footprint and efficiency targets per release",
        "engineering_artifact": "model_card_path",
        "book_reference": "Ch 10 (10.6)",
        "deployment_frequency": "Low",
        "priority": ClusterPriority.LOW,
        "complexity": 1,
    },
)


@dataclass
class NistTriageReport:
    """Generates a prioritized NIST AI 600-1 action list backed by CANONICAL_NIST_CONTROLS."""

    deployment_type: str  # "chat", "rag", "agent", or "batch"
    risk_level: str       # "low", "medium", "high"
    actions: list[NistAction] = field(default_factory=list)

    @classmethod
    def from_canonical_catalog(
        cls,
        deployment_type: str,
        risk_level: str,
    ) -> "NistTriageReport":
        report = cls(deployment_type=deployment_type, risk_level=risk_level)
        for item in CANONICAL_NIST_CONTROLS:
            report.add_action(NistAction(**item))
        return report

    def add_action(self, action: NistAction) -> None:
        self.actions.append(action)

    def mark_implemented(self, action_id: str, evidence_path: str = "") -> None:
        for action in self.actions:
            if action.action_id == action_id:
                action.implemented = True
                action.evidence_path = evidence_path
                return
        raise KeyError(f"Unknown action_id: {action_id}")

    def gap_summary(self) -> dict[str, Any]:
        priority_rank = {
            ClusterPriority.HIGH: 0,
            ClusterPriority.MEDIUM: 1,
            ClusterPriority.LOW: 2,
        }
        open_actions = [
            a for a in self.actions if not (a.implemented and _is_filled(a.evidence_path))
        ]
        open_actions.sort(
            key=lambda a: (priority_rank[ClusterPriority(a.priority)], a.complexity, a.action_id)
        )
        implemented_count = len(self.actions) - len(open_actions)
        return {
            "deployment_type": self.deployment_type,
            "risk_level": self.risk_level,
            "total_actions": len(self.actions),
            "implemented_with_evidence": implemented_count,
            "open_gaps": [
                {
                    "action_id": a.action_id,
                    "cluster": a.cluster,
                    "risk_category": a.risk_category,
                    "priority": ClusterPriority(a.priority).value,
                    "description": a.description,
                    "evidence_path": a.evidence_path,
                    "complexity": a.complexity,
                    "artifact": a.engineering_artifact,
                    "book_reference": a.book_reference,
                }
                for a in open_actions
            ],
        }


@dataclass
class NISTControl:
    control_id: str
    risk_category: str
    description: str
    status: ImplementationStatus = ImplementationStatus.NOT_STARTED
    owner: str = ""
    evidence_path: str = ""
    notes: str = ""
    cluster: str = ""
    deployment_frequency: str = "High"


class NISTAI6001Tracker:
    """Tracks implementation status of the unified NIST AI 600-1 control catalog."""

    def __init__(self) -> None:
        self.controls: dict[str, NISTControl] = {}

    @classmethod
    def from_canonical_catalog(cls) -> "NISTAI6001Tracker":
        tracker = cls()
        for item in CANONICAL_NIST_CONTROLS:
            tracker.add_control(
                NISTControl(
                    control_id=item["action_id"],
                    risk_category=item["risk_category"],
                    description=item["description"],
                    cluster=item["cluster"],
                    deployment_frequency=item["deployment_frequency"],
                )
            )
        return tracker

    def add_control(self, control: NISTControl) -> None:
        self.controls[control.control_id] = control

    def update_status(
        self,
        control_id: str,
        status: ImplementationStatus,
        owner: str = "",
        evidence_path: str = "",
        notes: str = "",
    ) -> None:
        if control_id not in self.controls:
            raise KeyError(f"Unknown control_id: {control_id}")
        ctrl = self.controls[control_id]
        ctrl.status = status
        if evidence_path:
            ctrl.evidence_path = evidence_path
        if owner:
            ctrl.owner = owner
        if notes:
            ctrl.notes = notes

    def gap_report(self) -> dict[str, Any]:
        implemented: list[str] = []
        verified: list[str] = []
        gaps: list[dict[str, Any]] = []
        categories_covered: set[str] = set()

        for cid, ctrl in self.controls.items():
            has_evidence = _is_filled(ctrl.evidence_path)
            if ctrl.status == ImplementationStatus.VERIFIED and has_evidence:
                verified.append(cid)
                categories_covered.add(ctrl.risk_category)
            elif ctrl.status == ImplementationStatus.IMPLEMENTED and has_evidence:
                implemented.append(cid)
                categories_covered.add(ctrl.risk_category)
            else:
                gaps.append(
                    {
                        "control_id": cid,
                        "risk_category": ctrl.risk_category,
                        "status": ctrl.status.value,
                        "missing_evidence": not has_evidence,
                        "owner": ctrl.owner,
                        "description": ctrl.description,
                        "evidence_path": ctrl.evidence_path,
                        "notes": ctrl.notes,
                    }
                )

        total = len(self.controls)
        covered_count = len(implemented) + len(verified)
        coverage_pct = round((covered_count / total) * 100.0, 2) if total else 0.0
        summary = {status.value: 0 for status in ImplementationStatus}
        for ctrl in self.controls.values():
            summary[ctrl.status.value] += 1
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "summary": summary,
            "total_controls": total,
            "implemented": implemented,
            "verified": verified,
            "gaps": gaps,
            "coverage_percentage": coverage_pct,
            "categories_covered": sorted(categories_covered),
        }

    def to_json(self, output_path: Optional[str] = None) -> str:
        payload = json.dumps(
            {
                "controls": {
                    cid: {
                        **asdict(ctrl),
                        "status": ctrl.status.value,
                    }
                    for cid, ctrl in self.controls.items()
                },
                "gap_report": self.gap_report(),
            },
            indent=2,
        )
        if output_path:
            _write_text(output_path, payload)
        return payload


# =============================================================================
# Listing 10.8: Dual-Framework Mapping Report (All 12 NIST AI 600-1 Categories)
# =============================================================================

ANNEX_IV_TO_NIST_MAPPING: dict[str, list[str]] = {
    "1_general_description": [
        "Information Security",
        "Value Chain and Component Integration",
    ],
    "2_system_elements": [
        "Information Security",
        "Value Chain and Component Integration",
        "Environmental Impacts",
        "Intellectual Property",
    ],
    "3_monitoring_control": [
        "Information Security",
        "CBRN Information or Capabilities",
        "Human-AI Configuration",
    ],
    "4_risk_management": [
        "Confabulation",
        "Dangerous, Violent, or Hateful Content",
        "Data Privacy",
        "Harmful Bias and Homogenization",
        "Information Integrity",
        "Information Security",
        "Obscene, Degrading, and/or Abusive Content",
    ],
    "5_lifecycle_changes": [
        "Information Security",
        "Value Chain and Component Integration",
    ],
    "6_conformity_assessment": [
        "Information Security",
        "Human-AI Configuration",
    ],
}

ALL_NIST_600_1_CATEGORIES: frozenset[str] = frozenset(
    cat for cats in ANNEX_IV_TO_NIST_MAPPING.values() for cat in cats
)


# Short names used in earlier versions of the control table.
NIST_CATEGORY_ALIASES: dict[str, str] = {
    "CBRN Content": "CBRN Information or Capabilities",
    "Environmental Risk": "Environmental Impacts",
    "Harmful Bias": "Harmful Bias and Homogenization",
    "Human-AI Config": "Human-AI Configuration",
    "Obscene Content": "Obscene, Degrading, and/or Abusive Content",
    "Value Chain": "Value Chain and Component Integration",
}

# Internal engineering bar, not a legal standard.
DUAL_FRAMEWORK_COMPLIANT_THRESHOLD = 0.80


@dataclass
class DualFrameworkReport:
    system_name: str
    system_version: str
    annex_iv_completeness: dict[str, Any]
    nist_coverage: dict[str, Any]
    cross_references: dict[str, Any]
    uncovered_nist_categories: list[str]
    overall_status: str
    generated_at: str


def generate_dual_framework_report(
    annex_iv_package: AnnexIVPackage,
    nist_tracker: NISTAI6001Tracker,
    output_path: Optional[str] = None,
    min_nist_coverage_pct: float = DUAL_FRAMEWORK_COMPLIANT_THRESHOLD * 100,
    max_artifact_age_days: int = 30,
    now: Optional[float] = None,
) -> dict[str, Any]:
    """Produce a single integrated compliance report for EU AI Act + all 12 NIST categories."""
    annex_completeness = annex_iv_package.completeness_score(
        max_artifact_age_days=max_artifact_age_days, now=now
    )
    nist_gap = nist_tracker.gap_report()
    covered_cats = {
        NIST_CATEGORY_ALIASES.get(cat, cat) for cat in nist_gap["categories_covered"]
    }
    uncovered_cats = sorted(ALL_NIST_600_1_CATEGORIES - covered_cats)

    cross_refs: dict[str, dict[str, Any]] = {}
    for section, cats in ANNEX_IV_TO_NIST_MAPPING.items():
        cross_refs[section] = {
            "nist_categories": cats,
            "missing_categories": [c for c in cats if c not in covered_cats],
        }

    is_compliant = (
        annex_completeness["ready_for_audit"]
        and annex_completeness["score"] >= 1.0
        and nist_gap["coverage_percentage"] >= min_nist_coverage_pct
        and len(uncovered_cats) == 0
    )

    report = DualFrameworkReport(
        system_name=annex_iv_package.system_name,
        system_version=annex_iv_package.system_version,
        annex_iv_completeness=annex_completeness,
        nist_coverage=nist_gap,
        cross_references=cross_refs,
        uncovered_nist_categories=uncovered_cats,
        overall_status="COMPLIANT" if is_compliant else "GAPS_FOUND",
        generated_at=datetime.now(timezone.utc).isoformat(),
    )
    report_dict = asdict(report)
    report_dict["implemented_without_evidence"] = sorted(
        cid
        for cid, ctrl in nist_tracker.controls.items()
        if ctrl.status in (ImplementationStatus.IMPLEMENTED, ImplementationStatus.VERIFIED)
        and not _is_filled(ctrl.evidence_path)
    )
    if output_path:
        _write_text(output_path, json.dumps(report_dict, indent=2))
    return report_dict


# =============================================================================
# Listing 10.9: Incident Escalation Pipeline (Per-Incident Deadlines + Multi-Clock)
# =============================================================================

class EscalationPhase(str, Enum):
    DETECTED = "detected"
    ACKNOWLEDGED = "acknowledged"
    CLASSIFIED = "classified"
    LEGAL_REVIEWED = "legal_reviewed"
    NOTIFIED = "notified"
    CLOSED = "closed"


class HarmCategory(str, Enum):
    """EU AI Act Article 3(49) serious-incident harm axis (covers agent & non-agent systems)."""

    NONE = "none"
    WIDESPREAD_INFRINGEMENT = "widespread_infringement"           # 2-day ceiling
    CRITICAL_INFRASTRUCTURE = "critical_infrastructure_disruption" # 2-day ceiling
    DEATH = "death"                                               # 10-day ceiling
    SERIOUS_HEALTH_HARM = "serious_health_harm"                   # 15-day ceiling
    FUNDAMENTAL_RIGHTS = "fundamental_rights_infringement"        # 15-day ceiling
    PROPERTY_ENVIRONMENT = "property_or_environment_harm"         # 15-day ceiling


HARM_TO_DEADLINE_DAYS: dict[HarmCategory, int] = {
    HarmCategory.WIDESPREAD_INFRINGEMENT: 2,
    HarmCategory.CRITICAL_INFRASTRUCTURE: 2,
    HarmCategory.DEATH: 10,
    HarmCategory.SERIOUS_HEALTH_HARM: 15,
    HarmCategory.FUNDAMENTAL_RIGHTS: 15,
    HarmCategory.PROPERTY_ENVIRONMENT: 15,
    HarmCategory.NONE: 15,
}

# Outer regulatory reporting pipeline budgets by statutory ceiling (measured from detection).
# These are regulatory outer bounds, not internal on-call containment targets (1h P0 / 4h P1).
PHASE_SLA_HOURS_BY_DEADLINE: dict[int, dict[EscalationPhase, int]] = {
    2: {
        EscalationPhase.ACKNOWLEDGED: 4,
        EscalationPhase.CLASSIFIED: 12,
        EscalationPhase.LEGAL_REVIEWED: 30,
        EscalationPhase.NOTIFIED: 48,      # 2 days from awareness/detection
    },
    10: {
        EscalationPhase.ACKNOWLEDGED: 12,
        EscalationPhase.CLASSIFIED: 36,
        EscalationPhase.LEGAL_REVIEWED: 96,
        EscalationPhase.NOTIFIED: 240,     # 10 days from awareness/detection
    },
    15: {
        EscalationPhase.ACKNOWLEDGED: 24,
        EscalationPhase.CLASSIFIED: 48,
        EscalationPhase.LEGAL_REVIEWED: 120,  # 5 days from detection
        EscalationPhase.NOTIFIED: 360,        # 15 days from detection (Art. 73)
    },
}

# Default 15-day reference map (never mutate at runtime; use per-incident deadline_days).
PHASE_SLA_HOURS: dict[EscalationPhase, int] = dict(PHASE_SLA_HOURS_BY_DEADLINE[15])


@dataclass
class RegulatoryClock:
    regime: str
    authority: str
    initial_deadline_hours: Optional[float]
    follow_up_summary: str
    applies: bool
    reason: str


def evaluate_regulatory_clocks(
    is_high_risk_ai: bool,
    harm_category: HarmCategory,
    involves_personal_data_breach: bool = False,
    high_risk_to_data_subjects: bool = False,
    is_nis2_entity: bool = False,
    is_dora_financial_entity: bool = False,
    is_cra_digital_product_vuln_or_severe: bool = False,
) -> list[RegulatoryClock]:
    """Evaluate all overlapping EU incident reporting clocks at classification time."""
    clocks: list[RegulatoryClock] = []
    art73_applies = is_high_risk_ai and harm_category != HarmCategory.NONE
    deadline_days = HARM_TO_DEADLINE_DAYS[harm_category]

    clocks.append(
        RegulatoryClock(
            regime="EU AI Act Article 73",
            authority="Member State Market Surveillance Authority (or AI Office under Art. 75(1a))",
            initial_deadline_hours=float(deadline_days * 24) if art73_applies else None,
            follow_up_summary=f"Report immediately once causal link established; max {deadline_days}d",
            applies=art73_applies,
            reason=(
                f"High-risk system with {harm_category.value} harm ({deadline_days}-day ceiling)"
                if art73_applies
                else "Not a high-risk Art. 3(49) serious incident"
            ),
        )
    )
    clocks.append(
        RegulatoryClock(
            regime="GDPR Article 33 / 34",
            authority="Lead Data Protection Supervisory Authority (+ affected individuals under Art. 34)",
            initial_deadline_hours=72.0 if involves_personal_data_breach else None,
            follow_up_summary=(
                "72h authority notice; notify individuals without undue delay (Art. 34)"
                if high_risk_to_data_subjects
                else "72h authority notice"
            ),
            applies=involves_personal_data_breach,
            reason="Personal data breach involved" if involves_personal_data_breach else "No personal data breach",
        )
    )
    clocks.append(
        RegulatoryClock(
            regime="NIS2 Directive",
            authority="National CSIRT / Competent Authority",
            initial_deadline_hours=24.0 if is_nis2_entity else None,
            follow_up_summary="24h early warning, 72h incident notification, 1-month final report",
            applies=is_nis2_entity,
            reason="Essential/important NIS2 entity" if is_nis2_entity else "Not a NIS2-covered incident",
        )
    )
    clocks.append(
        RegulatoryClock(
            regime="DORA",
            authority="Financial Competent Authority",
            initial_deadline_hours=4.0 if is_dora_financial_entity else None,
            follow_up_summary="Initial notification within hours of classifying a major ICT incident",
            applies=is_dora_financial_entity,
            reason="Financial entity major ICT incident" if is_dora_financial_entity else "Not a DORA entity",
        )
    )
    clocks.append(
        RegulatoryClock(
            regime="Cyber Resilience Act (CRA)",
            authority="ENISA / National CSIRT (applicable from 11 September 2026)",
            initial_deadline_hours=24.0 if is_cra_digital_product_vuln_or_severe else None,
            follow_up_summary="24h early warning for actively exploited vulnerabilities or severe incidents",
            applies=is_cra_digital_product_vuln_or_severe,
            reason=(
                "Product with digital elements facing active exploit or severe incident"
                if is_cra_digital_product_vuln_or_severe
                else "Not a CRA-covered event"
            ),
        )
    )
    return clocks


@dataclass
class PhaseRecord:
    phase: EscalationPhase
    completed_at: Optional[datetime] = None
    completed_by: str = ""
    notes: str = ""


@dataclass
class IncidentEscalation:
    """Serious-incident escalation pipeline with per-incident 2/10/15-day SLA enforcement."""

    incident_id: str
    agent_name: str
    detection_time: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    current_phase: EscalationPhase = EscalationPhase.DETECTED
    phase_records: list[PhaseRecord] = field(default_factory=list)
    is_article_73_candidate: bool = False
    harm_category: HarmCategory = HarmCategory.NONE
    deadline_days: int = 15
    applicable_clocks: list[RegulatoryClock] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.deadline_days not in PHASE_SLA_HOURS_BY_DEADLINE:
            raise ValueError("deadline_days must be one of 2, 10, or 15")
        if self.harm_category != HarmCategory.NONE:
            self.deadline_days = min(self.deadline_days, HARM_TO_DEADLINE_DAYS[self.harm_category])

    def phase_sla_hours(self) -> dict[EscalationPhase, int]:
        """Return per-incident phase SLA budgets without mutating module globals."""
        return dict(PHASE_SLA_HOURS_BY_DEADLINE[self.deadline_days])

    @property
    def article_73_deadline(self) -> datetime:
        """Statutory Article 73 deadline derived from detection_time and per-incident limit."""
        return self.detection_time + timedelta(days=self.deadline_days)

    def advance(
        self,
        phase: EscalationPhase,
        completed_by: str,
        notes: str = "",
        is_article_73_candidate: Optional[bool] = None,
        harm_category: Optional[HarmCategory] = None,
        deadline_days: Optional[int] = None,
        applicable_clocks: Optional[list[RegulatoryClock]] = None,
        completed_at: Optional[datetime] = None,
    ) -> None:
        """Record completion of a phase and optionally lock per-incident harm deadline."""
        if deadline_days is not None and deadline_days not in PHASE_SLA_HOURS_BY_DEADLINE:
            raise ValueError("deadline_days must be one of 2, 10, or 15")
        record = PhaseRecord(
            phase=phase,
            completed_at=completed_at or datetime.now(timezone.utc),
            completed_by=completed_by,
            notes=notes,
        )
        self.phase_records.append(record)
        self.current_phase = phase
        if is_article_73_candidate is not None:
            self.is_article_73_candidate = is_article_73_candidate
        if harm_category is not None:
            self.harm_category = harm_category
            self.deadline_days = HARM_TO_DEADLINE_DAYS[harm_category]
        if deadline_days is not None:
            self.deadline_days = deadline_days
        if applicable_clocks is not None:
            self.applicable_clocks = list(applicable_clocks)

    def sla_status(self, now: Optional[datetime] = None) -> dict[str, dict[str, Any]]:
        """Evaluate every phase against per-incident SLA hours measured from detection_time."""
        current = now or datetime.now(timezone.utc)
        completed_map: dict[EscalationPhase, Optional[datetime]] = {}
        for rec in self.phase_records:
            completed_map.setdefault(rec.phase, rec.completed_at)  # first completion counts
        budgets = self.phase_sla_hours()
        results: dict[str, dict[str, Any]] = {}

        for phase, limit_hours in budgets.items():
            deadline = self.detection_time + timedelta(hours=limit_hours)
            comp_time = completed_map.get(phase)
            if comp_time is not None:
                elapsed_h = (comp_time - self.detection_time).total_seconds() / 3600.0
                breached = elapsed_h > limit_hours
                results[phase.value] = {
                    "status": "breached" if breached else "completed_on_time",
                    "limit_hours": limit_hours,
                    "elapsed_hours": round(elapsed_h, 2),
                    "hours_remaining": round(limit_hours - elapsed_h, 2),
                    "deadline_utc": deadline.isoformat(),
                }
            else:
                remaining_h = (deadline - current).total_seconds() / 3600.0
                if remaining_h < 0:
                    status = "breached"
                elif remaining_h <= max(2.0, limit_hours * 0.25):
                    status = "at_risk"
                else:
                    status = "ok"
                results[phase.value] = {
                    "status": status,
                    "limit_hours": limit_hours,
                    "hours_remaining": round(remaining_h, 2),
                    "deadline_utc": deadline.isoformat(),
                }
        return results

    def to_json(self, output_path: Optional[str] = None) -> str:
        data = {
            "incident_id": self.incident_id,
            "agent_name": self.agent_name,
            "detection_time": self.detection_time.isoformat(),
            "current_phase": self.current_phase.value,
            "is_article_73_candidate": self.is_article_73_candidate,
            "harm_category": self.harm_category.value,
            "deadline_days": self.deadline_days,
            "article_73_deadline": self.article_73_deadline.isoformat(),
            "applicable_clocks": [asdict(c) for c in self.applicable_clocks],
            "phase_records": [
                {
                    "phase": r.phase.value,
                    "completed_at": r.completed_at.isoformat() if r.completed_at else None,
                    "completed_by": r.completed_by,
                    "notes": r.notes,
                }
                for r in self.phase_records
            ],
            "sla_status": self.sla_status(),
        }
        payload = json.dumps(data, indent=2)
        if output_path:
            _write_text(output_path, payload)
        return payload


# =============================================================================
# Listing 10.10: EU AI Act Article 73 Notification Package (+ Art. 20 Record)
# =============================================================================

@dataclass
class CorrectiveActionRecord:
    """EU AI Act Article 20 corrective-action and supply-chain notification artifact."""

    decision: str  # "bring_into_conformity", "withdraw", "disable", "recall"
    action_taken: str
    affected_deployers: list[str]
    notices_sent: list[dict[str, str]]  # [{recipient_role, recipient, sent_at}]
    recorded_by: str
    recorded_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def is_complete(self) -> bool:
        return (
            self.decision in ("bring_into_conformity", "withdraw", "disable", "recall")
            and _is_filled(self.action_taken)
            and _is_filled(self.recorded_by)
            and isinstance(self.affected_deployers, list)
            and isinstance(self.notices_sent, list)
            and (len(self.affected_deployers) == 0 or len(self.notices_sent) > 0)
        )


@dataclass
class Article73NotificationPackage:
    """Tracks Article 73 serious-incident evidence against per-incident 2/10/15-day clocks."""

    incident_id: str
    awareness_timestamp: float  # when provider/deployer became aware (Day 0)
    incident_timestamp: float   # when incident occurred
    agent_name: str
    system_description: str
    affected_users_count: int   # 0 if not yet determined (unless affected_users_determined=True)
    incident_description: str
    initial_impact_assessment: str
    member_states: list[str] = field(default_factory=list)  # Member States where incident occurred
    deadline_days: int = 15  # 2, 10, or 15 set at classification from harm type
    harm_category: str = HarmCategory.FUNDAMENTAL_RIGHTS.value
    containment_actions: list[str] = field(default_factory=list)
    root_cause: str = ""
    corrective_measures: list[str] = field(default_factory=list)
    monitoring_improvements: list[str] = field(default_factory=list)
    incident_timeline: list[str] = field(default_factory=list)
    affected_users_determined: bool = False
    corrective_action_record: Optional[CorrectiveActionRecord] = None
    notified_at: Optional[float] = None  # Unix timestamp when report was submitted

    def __post_init__(self) -> None:
        if self.deadline_days not in (2, 10, 15):
            raise ValueError("deadline_days must be 2, 10, or 15")
        ceilings = {harm.value: days for harm, days in HARM_TO_DEADLINE_DAYS.items()}
        if self.deadline_days > ceilings.get(self.harm_category, 15):
            raise ValueError(
                f"deadline_days={self.deadline_days} exceeds the ceiling for {self.harm_category}"
            )

    def mark_notified(self, notified_at: Optional[float] = None) -> None:
        self.notified_at = notified_at if notified_at is not None else time.time()

    def is_72h_complete(self) -> bool:
        required = [
            "incident_description",
            "initial_impact_assessment",
            "containment_actions",
            "incident_timeline",
            "member_states",
        ]
        users_estimated = self.affected_users_count > 0 or (
            self.affected_users_determined and self.affected_users_count == 0
        )
        return users_estimated and all(_is_filled(getattr(self, f)) for f in required)

    def is_15d_complete(self) -> bool:
        """Return True when full root-cause, corrective-action (Art. 20), and monitoring fields are set."""
        required_final = ["root_cause", "corrective_measures", "monitoring_improvements"]
        art20_ok = (
            self.corrective_action_record is not None
            and self.corrective_action_record.is_complete()
        )
        return (
            self.is_72h_complete()
            and art20_ok
            and all(_is_filled(getattr(self, f)) for f in required_final)
        )

    def hours_until_deadline(self, now: Optional[float] = None) -> float:
        current = now if now is not None else time.time()
        elapsed_hours = (current - self.awareness_timestamp) / 3600.0
        return max(0.0, (self.deadline_days * 24.0) - elapsed_hours)

    def days_until_deadline(self, now: Optional[float] = None) -> float:
        return self.hours_until_deadline(now=now) / 24.0

    def should_page_incident_commander(
        self,
        escalation: Optional[IncidentEscalation] = None,
        lead_hours: Optional[float] = None,
        now: Optional[float] = None,
    ) -> bool:
        """Page when notification has NOT yet been sent and the deadline is approaching.

        Keys on notification status (NOTIFIED phase / notified_at), never on
        is_15d_complete(), so a complete-but-unsubmitted package still pages
        and an already-notified incident stops paging.
        """
        if self.notified_at is not None:
            return False
        if escalation is not None and escalation.current_phase in (
            EscalationPhase.NOTIFIED,
            EscalationPhase.CLOSED,
        ):
            return False

        default_lead = {2: 12.0, 10: 48.0, 15: 72.0}[self.deadline_days]
        threshold_hours = lead_hours if lead_hours is not None else default_lead
        return self.hours_until_deadline(now=now) <= threshold_hours

    def to_json(self, output_path: Optional[str] = None) -> str:
        data = asdict(self)
        data["is_72h_complete"] = self.is_72h_complete()
        data["is_15d_complete"] = self.is_15d_complete()
        data["days_until_deadline"] = round(self.days_until_deadline(), 2)
        payload = json.dumps(data, indent=2)
        if output_path:
            _write_text(output_path, payload)
        return payload


# =============================================================================
# Listing 10.11: Post-Market Monitoring Report (Art. 72, Decoupled from P0)
# =============================================================================

@dataclass
class PostMarketMonitoringReport:
    """EU AI Act Article 72 post-market monitoring report for a deployment period."""

    system_name: str
    system_version: str
    reporting_period_start: str
    reporting_period_end: str
    total_queries: int
    hallucination_rate: float
    pii_detection_rate: float
    bias_gap_max: float
    incidents_p0: int
    incidents_p1: int
    incidents_p2: int
    potential_serious_incidents: int = 0   # set by harm-based Article 3(49) triage
    serious_incidents_reported: int = 0    # Article 3(49) serious incidents reported to authority
    max_bias_gap_threshold: float = 0.10   # aligned with Chapter 9 default max_bias_gap
    monitoring_metrics: list[dict[str, Any]] = field(default_factory=list)
    trend_alerts: list[str] = field(default_factory=list)

    def requires_regulatory_notification(self) -> bool:
        """True if harm-based triage logged a potential serious incident or bias exceeded threshold."""
        return (
            self.potential_serious_incidents > 0
            or self.bias_gap_max > self.max_bias_gap_threshold
        )

    def to_json(self, path: Optional[str] = None) -> str:
        data = {
            "monitoring_report": {
                "system": self.system_name,
                "version": self.system_version,
                "period": {
                    "start": self.reporting_period_start,
                    "end": self.reporting_period_end,
                },
                "traffic": {"total_queries": self.total_queries},
                "quality_metrics": {
                    "hallucination_rate": self.hallucination_rate,
                    "pii_detection_rate": self.pii_detection_rate,
                    "bias_gap_max": self.bias_gap_max,
                },
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "metrics": {
                    "total_queries": self.total_queries,
                    "hallucination_rate": self.hallucination_rate,
                    "pii_detection_rate": self.pii_detection_rate,
                    "bias_gap_max": self.bias_gap_max,
                },
                "incidents": {
                    "p0": self.incidents_p0,
                    "p1": self.incidents_p1,
                    "p2": self.incidents_p2,
                    "potential_serious_incidents": self.potential_serious_incidents,
                    "serious_incidents_reported": self.serious_incidents_reported,
                },
                "requires_regulatory_notification": self.requires_regulatory_notification(),
                "monitoring_metrics": self.monitoring_metrics,
                "trend_alerts": self.trend_alerts,
            }
        }
        payload = json.dumps(data, indent=2)
        if path:
            _write_text(path, payload)
        return payload


# =============================================================================
# Listing 10.12: ContainmentRunbook & Two-Axis IncidentClassifier
# =============================================================================

@dataclass
class ContainmentResult:
    agent_id: str
    incident_type: str
    steps_completed: list[str] = field(default_factory=list)
    steps_failed: list[str] = field(default_factory=list)
    completed_at: float = field(default_factory=time.time)
    fully_contained: bool = False


class ContainmentRunbook:
    """Executes the four pre-planned containment steps independently."""

    def __init__(
        self,
        fallback_router: Any,
        memory_store: Any,
        credential_manager: Any,
        state_capture: Any,
    ) -> None:
        self.router = fallback_router
        self.memory = memory_store
        self.credentials = credential_manager
        self.capture = state_capture

    def execute_containment(
        self,
        agent_id: str,
        incident_type: str,
    ) -> ContainmentResult:
        result = ContainmentResult(agent_id=agent_id, incident_type=incident_type)

        # Step 1: Route new requests to fallback handler
        try:
            self.router.enable_fallback(agent_id)
            result.steps_completed.append("fallback_routing_enabled")
        except Exception as exc:
            result.steps_failed.append(f"fallback_routing: {exc}")

        # Step 2: Freeze agent memory
        try:
            self.memory.freeze(agent_id)
            result.steps_completed.append("memory_frozen")
        except Exception as exc:
            result.steps_failed.append(f"memory_freeze: {exc}")

        # Step 3: Revoke active credentials
        try:
            self.credentials.revoke(agent_id)
            result.steps_completed.append("credentials_revoked")
        except Exception as exc:
            result.steps_failed.append(f"credential_revocation: {exc}")

        # Step 4: Capture state snapshot
        try:
            if hasattr(self.capture, "capture_for_agent"):
                self.capture.capture_for_agent(agent_id, incident_type)
            elif hasattr(self.capture, "snapshot"):
                self.capture.snapshot(agent_id, incident_type=incident_type)
            else:
                self.capture.capture(agent_id, incident_type)
            result.steps_completed.append("state_captured")
        except Exception as exc:
            result.steps_failed.append(f"state_capture: {exc}")

        result.fully_contained = len(result.steps_failed) == 0
        return result


@dataclass
class ClassificationInput:
    """Telemetry fields from chapter 7's monitoring layer.

    cognitive_degradation_level runs from 0 (none) to 3 (goal substitution).
    """

    tripwire_fired: bool = False
    tripwire_rule: str = ""
    action_was_irreversible: bool = False
    cusum_alert: bool = False
    cognitive_degradation_level: int = 0
    scope_violation_confirmed: bool = False
    harm_category: HarmCategory = HarmCategory.NONE
    is_high_risk_system: bool = False


@dataclass
class ClassificationResult:
    severity: str  # "P0", "P1", "P2", or "CLEAR" (telemetry input with no signal)
    harm_category: HarmCategory  # Article 3(49) statutory harm axis
    article_73_review_needed: bool
    deadline_days: Optional[int]
    rationale: str
    resolve_within_hours: int = 24  # 1 for P0, 4 for P1, 24 for P2, 0 for CLEAR


class IncidentClassifier:
    """Two-axis classifier: operational severity (P0-P2) + statutory harm (Art. 3(49))."""

    @staticmethod
    def classify(
        scope_violation: "bool | ClassificationInput" = False,
        irreversible_action: bool = False,
        tripwire_fired: bool = False,
        harm_category: HarmCategory = HarmCategory.NONE,
        is_high_risk_system: bool = False,
    ) -> ClassificationResult:
        """Classify from flags, or from one ClassificationInput telemetry snapshot."""
        cusum_alert, degradation, from_telemetry = False, 0, False
        if isinstance(scope_violation, ClassificationInput):
            inputs, from_telemetry = scope_violation, True
            scope_violation = inputs.scope_violation_confirmed
            irreversible_action = inputs.action_was_irreversible
            tripwire_fired = inputs.tripwire_fired
            harm_category = inputs.harm_category
            is_high_risk_system = inputs.is_high_risk_system
            cusum_alert = inputs.cusum_alert
            degradation = inputs.cognitive_degradation_level

        # Axis 1: Operational severity (containment urgency)
        out_of_bounds = scope_violation or tripwire_fired
        if out_of_bounds and irreversible_action:
            severity, hours = "P0", 1
            op_reason = "Irreversible action with a scope violation or tripwire"
        elif out_of_bounds or irreversible_action:
            severity, hours = "P1", 4
            op_reason = "Scope breach, tripwire event, or irreversible action of unverified scope"
        elif cusum_alert and degradation >= 3:
            severity, hours = "P1", 4
            op_reason = "CUSUM alert with goal substitution"
        elif from_telemetry and not cusum_alert and degradation < 1:
            severity, hours = "CLEAR", 0
            op_reason = "No tripwire, CUSUM alert, degradation signal, or irreversible action"
        else:
            severity, hours = "P2", 24
            op_reason = "Anomaly or non-agent output issue without confirmed scope violation"

        # Axis 2: Statutory harm (decoupled from P0; covers non-agent harmful outputs too)
        art73_review = is_high_risk_system and harm_category != HarmCategory.NONE
        deadline = HARM_TO_DEADLINE_DAYS[harm_category] if art73_review else None
        harm_reason = (
            f"High-risk system with {harm_category.value} harm ({deadline}-day Art. 73 ceiling)"
            if art73_review
            else "No Article 73 high-risk serious-incident trigger"
        )
        return ClassificationResult(
            severity=severity,
            harm_category=harm_category,
            article_73_review_needed=art73_review,
            deadline_days=deadline,
            rationale=f"{op_reason}; {harm_reason}",
            resolve_within_hours=hours,
        )


# =============================================================================
# Listing 10.13: Automated Incident State Capture (Standard Library Only)
# =============================================================================

class IncidentCapture:
    """Captures agent state into a JSON bundle when a P0/P1 tripwire fires.

    Note: capture() writes the state snapshot only; disabling the offending
    session is performed first by the dispatcher or on-call engineer (10.8.3 Step 1).
    """

    def __init__(self, incident_dir: str = "/var/log/ai-incidents") -> None:
        self.incident_dir = Path(incident_dir)
        self.incident_dir.mkdir(parents=True, exist_ok=True)
        self._state_providers: dict[str, Callable[[], dict[str, Any]]] = {}
        self._default_provider: Optional[Callable[[str], dict[str, Any]]] = None

    def register_state_provider(
        self,
        agent_id: "str | Callable[[str], dict[str, Any]]",
        provider: Optional[Callable[[], dict[str, Any]]] = None,
    ) -> None:
        """Register provider() for one agent, or one provider(agent_id) for all agents."""
        if provider is None:
            if not callable(agent_id):
                raise TypeError("register_state_provider needs a callable state provider")
            self._default_provider = agent_id
        else:
            self._state_providers[agent_id] = provider

    def capture_for_agent(self, agent_id: str, incident_type: str) -> str:
        """Adapter called by ContainmentRunbook Step 4."""
        if agent_id in self._state_providers:
            state = self._state_providers[agent_id]()
        elif self._default_provider is not None:
            state = self._default_provider(agent_id)
        else:
            raise RuntimeError(f"No state provider registered for agent '{agent_id}'")
        return self.capture(
            session_id=state["session_id"],
            severity=state.get("severity", "P1"),
            tripwire_event={"incident_type": incident_type, **state.get("tripwire_event", {})},
            action_log=state.get("action_log", []),
            memory_segments=state.get("memory_segments", []),
            agent_name=state.get("agent_name", agent_id),
            trace_id=state.get("trace_id"),
        )

    def snapshot(self, agent_id: str, incident_type: str = "") -> str:
        """Name used by earlier versions for capture_for_agent()."""
        return self.capture_for_agent(agent_id, incident_type)

    def capture(
        self,
        session_id: str,
        severity: str,
        tripwire_event: dict[str, Any],
        action_log: list[dict[str, Any]],
        memory_segments: list[dict[str, Any]],
        agent_name: str,
        trace_id: Optional[str] = None,
    ) -> str:
        incident_id = hashlib.sha256(
            f"{session_id}:{time.time()}:{os.urandom(4).hex()}".encode("utf-8")
        ).hexdigest()[:12]
        package = {
            "incident_id": incident_id,
            "captured_at": time.time(),
            "captured_at_utc": datetime.now(timezone.utc).isoformat(),
            "session_id": session_id,
            "agent_name": agent_name,
            "severity": severity,
            "trace_id": trace_id,
            "tripwire": tripwire_event,
            "action_log_tail": action_log[-50:],
            "memory_segments_tail": memory_segments[-20:],
            "action_log_total_count": len(action_log),
            "memory_segment_total_count": len(memory_segments),
        }
        out_path = self.incident_dir / f"incident_{incident_id}.json"
        out_path.write_text(json.dumps(package, indent=2, default=str), encoding="utf-8")
        return str(out_path)


# =============================================================================
# Listing 10.14: CI/CD Annex IV Completeness, Freshness, Schema & Change Gate
# =============================================================================

def annex_iv_ci_gate(
    annex_iv_package_path: str,
    current_model_version: str,
    max_artifact_age_days: int = 30,
    current_system_version: Optional[str] = None,
    require_signed_package: bool = False,
    signing_key: Optional[bytes] = None,
    asymmetric_verifier: Optional[Callable[[bytes, str], bool]] = None,
    exit_on_fail: bool = True,
    now: Optional[float] = None,
) -> bool:
    """Merge-blocking signal #10: single-source-of-truth Annex IV CI/CD gate.

    IMPORTANT: Pass current_model_version from the artifact that will
    be deployed (deploy manifest, model registry lockfile, or pinned vendor
    model ID), never from the same config that built the Annex IV package.
    """
    def _fail(failures: list[str]) -> bool:
        print("ANNEX IV GATE FAILED:")
        for item in failures:
            print(f"  - {item}")
        if exit_on_fail:
            sys.exit(1)
        return False

    pkg_path = Path(annex_iv_package_path)
    if not pkg_path.exists():
        return _fail([f"Package not found at {annex_iv_package_path}"])

    try:
        package = json.loads(pkg_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        return _fail([f"Invalid package JSON: {exc}"])

    failures: list[str] = []

    # Check 1: Deployed model (and optionally system) version matches package
    if package.get("model_version") != current_model_version:
        failures.append(
            f"Package model version '{package.get('model_version')}' "
            f"!= deployed model version '{current_model_version}'"
        )
    if (
        current_system_version is not None
        and package.get("system_version") != current_system_version
    ):
        failures.append(
            f"Package system version '{package.get('system_version')}' "
            f"!= deployed system version '{current_system_version}'"
        )

    # Check 2: Required metadata fields filled
    missing_fields = [
        f for f in ANNEX_IV_REQUIRED_FIELDS if not _is_filled(package.get(f))
    ]
    if missing_fields:
        failures.append(f"Missing required fields: {missing_fields}")

    # Check 3: Single-source-of-truth audit across ALL keys in ANNEX_IV_ARTIFACT_MAP
    idx = generate_annex_iv_index(
        package,
        max_artifact_age_days=max_artifact_age_days,
        expected_model_version=current_model_version,
        now=now,
    )
    if not idx["ready_for_audit"]:
        if idx["missing_artifacts"]:
            failures.append(f"Missing Annex IV artifacts: {idx['missing_artifacts']}")
        if idx["stale_artifacts"]:
            failures.append(f"Stale or untimestamped artifacts: {idx['stale_artifacts']}")
        if idx["invalid_artifacts"]:
            failures.append(f"Invalid/placeholder artifacts: {idx['invalid_artifacts']}")

    # Check 4: Recorded artifact SHA-256 digests match current files on disk
    recorded_hashes = package.get("artifact_hashes", {})
    if not recorded_hashes:
        failures.append("Package missing 'artifact_hashes' SHA-256 manifest")
    else:
        for key in ALL_ANNEX_IV_ARTIFACT_KEYS:
            if key in idx["artifact_hashes"]:
                if recorded_hashes.get(key) != idx["artifact_hashes"][key]:
                    failures.append(f"SHA-256 mismatch for artifact '{key}'")

    # Check 5: Optional cryptographic package signature verification
    if require_signed_package:
        sig = package.get("package_signature", "")
        if not sig:
            failures.append("Package is missing cryptographic 'package_signature'")
        else:
            unsigned = dict(package)
            unsigned.pop("package_signature", None)
            unsigned.pop("signature_algorithm", None)
            unsigned.pop("audit_log_entry_hash", None)
            canonical = _canonical_json_bytes(unsigned)
            if asymmetric_verifier is not None:
                if not asymmetric_verifier(canonical, sig):
                    failures.append("Asymmetric package signature verification failed")
            else:
                key = signing_key if signing_key is not None else _load_signing_key()
                expected_sig = hmac.new(key, canonical, hashlib.sha256).hexdigest()
                if not hmac.compare_digest(expected_sig, sig):
                    failures.append("HMAC package signature verification failed")

    if failures:
        return _fail(failures)

    print(
        f"ANNEX IV GATE PASSED: {idx['total_valid']}/{idx['total_required']} artifacts "
        f"verified for model {current_model_version}"
    )
    return True


# =============================================================================
# Offline demo: python ch10_scripts.py
# =============================================================================

def build_demo_bundle(
    directory: Path,
    model_version: str = "demo-model-2026-08-01",
    system_version: str = "2.4.0",
) -> tuple[AnnexIVPackage, Path]:
    """Write one sample record per Annex IV key and return the package and its JSON path.

    The records are synthetic demo data, not compliance evidence.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).isoformat()
    package = AnnexIVPackage(
        system_name="CreditRiskAssistant",
        system_version=system_version,
        intended_purpose="Assist underwriters in reviewing SMB credit applications",
        deployment_date="2026-12-01",
        operator_name="Acme Financial AI GmbH",
        model_family="demo-model",
        model_version=model_version,
        training_data_description="Vendor Model Documentation Form; internal eval set v4.",
        architecture_description="RAG with policy guardrails and underwriter sign-off",
        human_oversight_design="On-call reviews alerts; a per-session stop flag halts the agent.",
        eu_main_establishment="Dublin, Ireland",
        lead_supervisory_authority="Irish Data Protection Commission",
    )
    records: dict[str, dict[str, Any]] = {
        "evaluation_results_path": {
            "model_version": model_version,
            "generated_at": stamp,
            "signed_by": "ml-lead@example.com",
            "hallucination_rate": 0.012,
            "pii_leakage_passed": True,
            "bias_gate_passed": True,
            "gate_passed": True,
        },
        "red_team_report_path": {
            "date": stamp,
            "signed_by": "security-lead@example.com",
            "findings": [{"id": "RT-1", "severity": "low", "status": "mitigated"}],
            "critical_open_findings": 0,
        },
    }
    for key in ALL_ANNEX_IV_ARTIFACT_KEYS:
        path = directory / f"{key}.json"
        if key == "risk_classification_record_path":
            RiskClassificationRecord(
                system_name=package.system_name,
                system_version=system_version,
                annex_iii_area="creditworthiness",
                article_6_3_reasoning="Evaluates creditworthiness of natural persons.",
                profiling_natural_persons=True,
                is_high_risk=True,
                role="provider",
                article_50_applicable=True,
                eu_db_registration_required=True,
                signed_by="counsel@example.com",
            ).to_json(str(path))
        elif key == "change_impact_record_path":
            ChangeImpactRecord(
                change_id="CHG-DEMO-1",
                changed_component="model_version",
                previous_version="demo-model-2026-03-01",
                new_version=model_version,
                within_predetermined_envelope=True,
                before_eval_summary={"hallucination_rate": 0.015},
                after_eval_summary={"hallucination_rate": 0.012},
                decision="routine_change",
                signed_by="engineering-director@example.com",
            ).to_json(str(path))
        else:
            record = records.get(key, {
                "artifact": key,
                "generated_at": stamp,
                "signed_by": "platform-lead@example.com",
                "summary": f"Sample evidence for {key}.",
            })
            _write_text(path, json.dumps(record, indent=2))
        package.register_artifact(key, str(path), generated_at=stamp)
    package_path = directory / "annex_iv_package.json"
    package.to_json(str(package_path))
    return package, package_path


def _demo(tmp: Path) -> None:
    demo_key = os.urandom(32).hex().encode("utf-8")  # throwaway, for this run only

    print("--- Annex IV index, package, and gates ---")
    print(f"Empty config ready: {generate_annex_iv_index({})['ready_for_audit']}")
    package, package_path = build_demo_bundle(tmp / "annex")
    log = TamperEvidentAuditLog(str(tmp / "audit.jsonl"))
    package.sign_and_anchor(audit_log=log, signing_key=demo_key)
    package.to_json(str(package_path))
    print(f"Completeness score: {package.completeness_score()['score']:.2%}")
    check_annex_iv_completeness(str(package_path))
    annex_iv_ci_gate(
        str(package_path), current_model_version=package.model_version,
        require_signed_package=True, signing_key=demo_key,
    )

    print("--- Provenance and audit log ---")
    bundle = create_provenance_record(
        model_id="demo-model", model_version=package.model_version,
        prompt_template_version="v3", session_id="sess-1",
        user_input="Check loan status", model_output="Your application is under review.",
        signing_key=demo_key, audit_log=log,
    )
    print(f"Signature valid: {verify_provenance_record(bundle.record, signing_key=demo_key)}")
    print(f"Sealed head: {log.seal_segment('seg-demo')['head_hash'][:16]}...")

    print("--- NIST AI 600-1 and dual-framework report ---")
    triage = NistTriageReport.from_canonical_catalog("rag", "high")
    triage.mark_implemented("NIST-01", evidence_path="evaluation_results.json")
    print(f"Open gaps: {len(triage.gap_summary()['open_gaps'])} of {len(triage.actions)}")
    tracker = NISTAI6001Tracker.from_canonical_catalog()
    for control_id in tracker.controls:
        tracker.update_status(
            control_id, ImplementationStatus.IMPLEMENTED,
            evidence_path=f"evidence/{control_id}.json",
        )
    report = generate_dual_framework_report(package, tracker, str(tmp / "dual.json"))
    print(f"Overall status: {report['overall_status']}")

    print("--- Incident escalation and Article 73 ---")
    escalation = IncidentEscalation(incident_id="INC-1", agent_name="grid-controller")
    harm = HarmCategory.CRITICAL_INFRASTRUCTURE
    escalation.advance(
        EscalationPhase.CLASSIFIED, completed_by="oncall", harm_category=harm,
        applicable_clocks=evaluate_regulatory_clocks(True, harm, is_nis2_entity=True),
    )
    print(f"Applicable clocks: {[c.regime for c in escalation.applicable_clocks if c.applies]}")
    notice = Article73NotificationPackage(
        incident_id="INC-1", awareness_timestamp=time.time() - 40 * 3600,
        incident_timestamp=time.time() - 40 * 3600, agent_name="grid-controller",
        system_description="Substation dispatch assistant", affected_users_count=0,
        incident_description="Dispatch disruption", initial_impact_assessment="Outage",
        deadline_days=escalation.deadline_days, harm_category=harm.value,
    )
    print(f"Days until deadline: {notice.days_until_deadline():.2f}")
    print(f"Page incident commander: {notice.should_page_incident_commander(escalation)}")

    print("--- Post-market report, containment, classification ---")
    monitoring = PostMarketMonitoringReport(
        system_name="ResumeRanker", system_version="3.1",
        reporting_period_start="2026-11-01", reporting_period_end="2026-11-30",
        total_queries=100_000, hallucination_rate=0.01, pii_detection_rate=0.001,
        bias_gap_max=0.18, incidents_p0=0, incidents_p1=3, incidents_p2=5,
    )
    print(f"Needs legal review: {monitoring.requires_regulatory_notification()}")

    class _StandIn:
        def enable_fallback(self, agent_id: str) -> None: ...
        def freeze(self, agent_id: str) -> None:
            raise ConnectionError("memory store unreachable (simulated)")
        def revoke(self, agent_id: str) -> None: ...

    capture = IncidentCapture(incident_dir=str(tmp / "incidents"))
    capture.register_state_provider("agent-14", lambda: {"session_id": "sess-1"})
    result = ContainmentRunbook(_StandIn(), _StandIn(), _StandIn(), capture).execute_containment(
        "agent-14", "WRITE_WITHOUT_READ"
    )
    print(f"Steps completed: {result.steps_completed}; failed: {result.steps_failed}")
    verdict = IncidentClassifier.classify(tripwire_fired=True)
    print(f"Severity: {verdict.severity}; Art. 73 review: {verdict.article_73_review_needed}")


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory(prefix="ch10_demo_") as tmpdir:
        _demo(Path(tmpdir))
