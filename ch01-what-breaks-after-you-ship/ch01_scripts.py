"""Companion reference implementations for Chapter 1: What breaks after you ship.

Hardening LLM Systems in Production (Manning Publications)
Author: Rudrendu Paul | https://orcid.org/0009-0008-0141-4690
Repository path: ch01-what-breaks-after-you-ship/ch01_scripts.py

Holds the full implementations behind Listings 1.1 through 1.4, plus repo-only
extras (incident tagger, risk-property classifier, demo scorecards).

Dependencies (see requirements_ch01.txt):
  - Python >= 3.10, < 3.13 (standard library covers Listings 1.2, 1.3, 1.4)
  - requests >= 2.33.0, < 3.0  (--scan and --audit-report)
  - pip-audit >= 2.7.0         (writes the report that --audit-report reads)
  - scikit-learn >= 1.5.0      (optional, incident tagger only)

Usage:
    python ch01_scripts.py                              demo scorecard
    python ch01_scripts.py --demo best --export report.json
    python ch01_scripts.py --interactive                25 questions, full remediation plan
    python ch01_scripts.py --scorecard                  25 questions, exit 1 on CRITICAL
    python ch01_scripts.py --scan ../requirements.txt
    python ch01_scripts.py --audit-report pip-audit.json
    python ch01_scripts.py --exposure-map rag --ml-engineer Ana --pii
    python ch01_scripts.py --readiness-report my-bot --answers answers.json --output-dir reports

Exit status: 0 success, 1 finding (KEV hit, exposure-map finding, or CRITICAL
tier), 2 the check did not complete.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import json
import logging
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Literal, Optional

try:
    import requests

    _REQUESTS_AVAILABLE = True
except ImportError:  # pragma: no cover - tested via monkeypatch
    requests = None  # type: ignore[assignment]
    _REQUESTS_AVAILABLE = False

logger = logging.getLogger(__name__)


# =============================================================================
# Listing 1.1: Scan your LLM stack for known CVEs (Section 1.2.2)
# =============================================================================
# Requirements: requests>=2.33.0,<3.0
# Python >=3.10,<3.13
# NIST NVD API v2 allows 5 requests per 30 seconds without an API key
# and 50 requests per rolling 30-second window with a free NIST API key.

NVD_BASE = "https://services.nvd.nist.gov/rest/json/cves/2.0"
CISA_KEV_URL = (
    "https://www.cisa.gov/sites/default/files/feeds/"
    "known_exploited_vulnerabilities.json"
)
NVD_LIMIT_NO_KEY = 5
NVD_LIMIT_WITH_KEY = 50
NVD_WINDOW_SECONDS = 30.0
_NVD_PAGE_SIZE = 2000

_REQ_NAME_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)")


@dataclass
class CVEFinding:
    """Single vulnerability record cross-referenced against CISA KEV."""

    library: str
    cve_id: str
    is_kev: bool
    description: str
    cvss_score: float | None
    severity: str
    published: str


def _extract_cvss(metrics: dict[str, Any]) -> tuple[float | None, str]:
    """Return (baseScore, baseSeverity) preferring CVSS v3.1, v3.0, v4.0, then v2."""
    for key in ("cvssMetricV31", "cvssMetricV30", "cvssMetricV40"):
        entries = metrics.get(key)
        if entries:
            data = entries[0].get("cvssData", {})
            score = data.get("baseScore")
            severity = data.get("baseSeverity") or entries[0].get("baseSeverity") or "UNKNOWN"
            return (float(score) if score is not None else None, str(severity))
    v2_entries = metrics.get("cvssMetricV2")
    if v2_entries:
        data = v2_entries[0].get("cvssData", {})
        score = data.get("baseScore")
        severity = v2_entries[0].get("baseSeverity") or "UNKNOWN"
        return (float(score) if score is not None else None, str(severity))
    return (None, "UNKNOWN")


class _UpstreamError(RuntimeError):
    """An error whose message is built here, so it is safe to print."""


def _http_get_json(
    http_client: Any,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 20.0,
    max_retries: int = 3,
    sleep_fn: Callable[[float], None] = time.sleep,
    before_request: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """GET JSON with bounded retry; raises after the last attempt.

    Only the exception type is reported for transport errors, because some
    request errors echo header values such as the NVD API key.
    """
    reason = "no attempt made"
    for attempt in range(max_retries):
        if before_request:
            before_request()
        try:
            resp = http_client.get(
                url,
                params=params,
                headers=headers,
                timeout=timeout,
            )
            status = getattr(resp, "status_code", 200)
            if status >= 400:
                raise _UpstreamError(f"HTTP {status}")
            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, dict):
                raise _UpstreamError("unexpected non-object JSON payload")
            return payload
        except Exception as exc:
            reason = str(exc) if isinstance(exc, _UpstreamError) else type(exc).__name__
            if attempt + 1 < max_retries:
                backoff = min(2.0 ** attempt, 8.0)
                logger.warning(
                    "Request to %s failed (attempt %d/%d): %s; retrying in %.1fs",
                    url,
                    attempt + 1,
                    max_retries,
                    reason,
                    backoff,
                )
                sleep_fn(backoff)
    raise RuntimeError(
        f"Upstream request to {url} failed after {max_retries} attempts: {reason}"
    ) from None


def fetch_kev_catalog(
    *,
    session: Any | None = None,
    timeout: float = 20.0,
    max_retries: int = 3,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> set[str]:
    """Fetch CISA's Known Exploited Vulnerabilities (KEV) CVE ID set.

    Fails closed if requests is unavailable or the feed cannot be retrieved.
    """
    if not _REQUESTS_AVAILABLE and session is None:
        raise ImportError("The 'requests' library is required to fetch the CISA KEV catalog.")
    http_client = session if session is not None else requests
    data = _http_get_json(
        http_client,
        CISA_KEV_URL,
        timeout=timeout,
        max_retries=max_retries,
        sleep_fn=sleep_fn,
    )
    vulns = data.get("vulnerabilities")
    if not isinstance(vulns, list):
        raise RuntimeError("Malformed CISA KEV feed: missing 'vulnerabilities' list.")
    return {
        str(entry["cveID"]).strip().upper()
        for entry in vulns
        if isinstance(entry, dict) and entry.get("cveID")
    }


def parse_requirements(requirements_path: str | Path) -> list[str]:
    """Extract normalized package names from a requirements.txt file.

    Ignores blank lines, comments, and pip option flags. Warns about lines that
    pull in packages this scan cannot name (-r, -e, URLs). Fails closed if the
    file does not exist or yields zero package names.
    """
    path = Path(requirements_path)
    if not path.is_file():
        raise FileNotFoundError(f"Requirements file not found: {path}")

    packages: list[str] = []
    seen: set[str] = set()
    for number, raw_line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = re.sub(r"(^|\s)#.*", "", raw_line).strip()
        if not line:
            continue
        unscanned = line.startswith(("-r", "--requirement", "-e", "--editable", "git+",
                                     "http://", "https://", ".", "/"))
        match = None if unscanned else _REQ_NAME_RE.match(line)
        if not match:
            if unscanned or not line.startswith("-"):
                logger.warning("%s line %d is NOT scanned: check it separately.",
                               path.name, number)
            continue
        pkg = match.group(1).lower()
        if pkg not in seen:
            seen.add(pkg)
            packages.append(pkg)

    if not packages:
        raise ValueError(f"No package names found in {path}")
    return packages


def _sort_findings(findings: list[CVEFinding]) -> list[CVEFinding]:
    """Sort findings with KEV hits first, then highest CVSS score, then CVE ID."""
    return sorted(
        findings,
        key=lambda f: (
            not f.is_kev,
            -(f.cvss_score if f.cvss_score is not None else -1.0),
            f.cve_id,
        ),
    )


def scan_llm_stack(
    libraries: list[str],
    api_key: str | None = None,
    *,
    session: Any | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    max_retries: int = 3,
    timeout: float = 20.0,
) -> list[CVEFinding]:
    """Query NVD for each library, cross-reference the CISA KEV catalog, and
    return findings with is_kev=True sorted ahead of everything else.

    Fails closed when 'requests' is missing, libraries is empty, or any
    upstream CISA/NVD request fails after retries.
    """
    if not _REQUESTS_AVAILABLE and session is None:
        raise ImportError("The 'requests' library is required for scan_llm_stack().")
    cleaned_libs = [lib.strip() for lib in libraries if lib and lib.strip()]
    if not cleaned_libs:
        raise ValueError("libraries must contain at least one non-empty library name.")

    http_client = session if session is not None else requests
    kev_ids = fetch_kev_catalog(
        session=http_client,
        timeout=timeout,
        max_retries=max_retries,
        sleep_fn=sleep_fn,
    )

    headers = {"apiKey": api_key} if api_key else {}
    window_limit = NVD_LIMIT_WITH_KEY if api_key else NVD_LIMIT_NO_KEY
    nvd_calls = 0
    findings: list[CVEFinding] = []

    def throttle() -> None:
        # Counts every NVD request, retries included.
        nonlocal nvd_calls
        if nvd_calls > 0 and nvd_calls % window_limit == 0:
            logger.warning(
                "Reached NVD window limit (%d calls); pausing %.0fs before next request.",
                window_limit,
                NVD_WINDOW_SECONDS,
            )
            sleep_fn(NVD_WINDOW_SECONDS)
        nvd_calls += 1

    for lib in cleaned_libs:
        start_index = 0
        while True:
            payload = _http_get_json(
                http_client,
                NVD_BASE,
                params={
                    "keywordSearch": lib,
                    "startIndex": start_index,
                    "resultsPerPage": _NVD_PAGE_SIZE,
                },
                headers=headers,
                timeout=timeout,
                max_retries=max_retries,
                sleep_fn=sleep_fn,
                before_request=throttle,
            )

            vulns = payload.get("vulnerabilities")
            if not isinstance(vulns, list):
                raise RuntimeError("Malformed NVD response: missing 'vulnerabilities' list.")
            for item in vulns:
                cve = item.get("cve", {})
                cve_id = str(cve.get("id", "")).strip().upper()
                if not cve_id:
                    continue
                descriptions = cve.get("descriptions", [])
                en_desc = next(
                    (d.get("value", "") for d in descriptions if d.get("lang") == "en"),
                    descriptions[0].get("value", "") if descriptions else "",
                )
                score, severity = _extract_cvss(cve.get("metrics", {}))
                findings.append(
                    CVEFinding(
                        library=lib,
                        cve_id=cve_id,
                        is_kev=cve_id in kev_ids,
                        description=str(en_desc),
                        cvss_score=score,
                        severity=severity,
                        published=str(cve.get("published", "")),
                    )
                )

            total_results = int(payload.get("totalResults", len(vulns)))
            start_index += len(vulns)
            if start_index >= total_results:
                break
            if not vulns:
                raise RuntimeError(f"NVD returned an incomplete result set for '{lib}'.")

    return _sort_findings(findings)


def _load_pip_audit_dependencies(report_path: str | Path) -> list[dict[str, Any]]:
    path = Path(report_path)
    if not path.is_file():
        raise FileNotFoundError(f"pip-audit JSON report not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict) or not isinstance(raw.get("dependencies"), list):
        raise ValueError("Invalid pip-audit JSON format: missing 'dependencies' list.")
    if not raw["dependencies"]:
        raise ValueError("pip-audit report lists no dependencies: nothing was audited.")
    return raw["dependencies"]


def skipped_dependencies(report_path: str | Path) -> list[str]:
    """Names pip-audit could not audit (entries carrying a skip_reason)."""
    return [
        str(dep.get("name", "?"))
        for dep in _load_pip_audit_dependencies(report_path)
        if dep.get("skip_reason")
    ]


def scan_pip_audit_report(
    report_path: str | Path,
    *,
    kev_ids: set[str] | None = None,
    session: Any | None = None,
) -> list[CVEFinding]:
    """Cross-reference a `pip-audit --format json` report against CISA KEV.

    Matches exact package versions and checks GHSA/PYSEC aliases alongside CVE
    IDs. Fails closed if the report is missing or malformed. Dependencies that
    pip-audit skipped are listed by skipped_dependencies().
    """
    dependencies = _load_pip_audit_dependencies(report_path)
    active_kev = kev_ids if kev_ids is not None else fetch_kev_catalog(session=session)
    findings: list[CVEFinding] = []
    seen: set[tuple[str, str]] = set()

    for dep in dependencies:
        pkg_name = str(dep.get("name", "")).strip()
        pkg_version = str(dep.get("version", "")).strip()
        label = f"{pkg_name}=={pkg_version}" if pkg_version else pkg_name
        for vuln in dep.get("vulns", []):
            primary_id = str(vuln.get("id", "")).strip().upper()
            if (label, primary_id) in seen:  # pip-audit can repeat an advisory
                continue
            seen.add((label, primary_id))
            aliases = [str(a).strip().upper() for a in vuln.get("aliases", []) if a]
            all_ids = [primary_id, *aliases]
            cve_ids = [cid for cid in all_ids if cid.startswith("CVE-")]
            kev_matches = [cid for cid in all_ids if cid in active_kev]
            is_kev = bool(kev_matches)
            findings.append(
                CVEFinding(
                    library=label,
                    cve_id=(kev_matches or cve_ids or [primary_id])[0],
                    is_kev=is_kev,
                    description=str(vuln.get("description", "")),
                    cvss_score=None,
                    severity="KEV" if is_kev else "ADVISORY",
                    published="",
                )
            )

    return _sort_findings(findings)


# =============================================================================
# Listing 1.2: Generate a post-deployment exposure map (Section 1.6.2)
# =============================================================================
# Requirements: dataclasses (stdlib), typing (stdlib)
# Python >=3.10,<3.13

DeploymentType = Literal["chat", "rag", "agent", "api"]
CoverageStatus = Literal["covered", "gap", "single-point-of-failure", "governance-gap"]

VALID_DEPLOYMENT_TYPES: tuple[DeploymentType, ...] = ("chat", "rag", "agent", "api")

VECTOR_DESCRIPTIONS: dict[str, str] = {
    "hallucination_containment": "Factuality evaluation, golden dataset, CI gate",
    "adversarial_hardening": "Red-teaming, privilege separation, output filtering",
    "agentic_safety": "Execution-layer scope, minimal privilege, tripwires",
    "data_leakage_prevention": "PII detection, vector store auth, right-to-erasure",
    "compliance_readiness": "Annex IV artifacts, NIST AI RMF mapping, audit trail",
}


@dataclass
class TeamRoles:
    """Team members assigned to each hardening vector.

    An unfilled role on a vector that is in scope for the deployment produces
    a coverage gap. Note: compliance_lead maps to the Compliance Officer role.
    """

    ml_engineer: Optional[str] = None
    security_engineer: Optional[str] = None
    data_engineer: Optional[str] = None
    platform_engineer: Optional[str] = None
    compliance_lead: Optional[str] = None


@dataclass
class VectorOwnership:
    """Ownership and coverage status for one in-scope hardening vector."""

    vector_key: str
    description: str
    owner: Optional[str]
    status: CoverageStatus
    note: str = ""


@dataclass
class ExposureMap:
    """Structured pre-launch ownership audit across all in-scope vectors."""

    deployment_type: DeploymentType
    pii_in_context: bool
    vectors: list[VectorOwnership]
    out_of_scope_vectors: list[str] = field(default_factory=list)

    @property
    def has_findings(self) -> bool:
        return any(v.status != "covered" for v in self.vectors)

    def _count(self, status: str) -> int:
        return sum(1 for v in self.vectors if v.status == status)

    def single_point_of_failure_count(self) -> int:
        return self._count("single-point-of-failure")

    def gap_count(self) -> int:
        return self._count("gap")

    def governance_gap_count(self) -> int:
        return self._count("governance-gap")

    def summary(self) -> str:
        """Human-readable table of the map."""
        tags = {"covered": "[OK  ]", "gap": "[GAP ]",
                "single-point-of-failure": "[SPOF]", "governance-gap": "[GOV ]"}
        lines = ["=" * 64,
                 f"  EXPOSURE MAP: deployment type {self.deployment_type}",
                 "=" * 64]
        for v in self.vectors:
            lines.append(f"  {tags[v.status]} {v.vector_key:<30}  owner: {v.owner or 'UNASSIGNED'}")
            if v.note:
                lines.append(f"           -> {v.note}")
        for key in self.out_of_scope_vectors:
            lines.append(f"  [N/A ] {key:<30}  out of scope")
        lines.append("-" * 64)
        lines.append(f"  SPOFs: {self.single_point_of_failure_count()} | "
                     f"Gaps: {self.gap_count()} | "
                     f"Governance gaps: {self.governance_gap_count()}")
        lines.append("=" * 64)
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "deployment_type": self.deployment_type,
            "pii_in_context": self.pii_in_context,
            "has_findings": self.has_findings,
            "vectors": [asdict(v) for v in self.vectors],
            "out_of_scope_vectors": list(self.out_of_scope_vectors),
        }


def _norm_owner(value: Optional[str]) -> Optional[str]:
    cleaned = (value or "").strip()
    return cleaned if cleaned else None


def generate_exposure_map(
    deployment_type: DeploymentType,
    roles: TeamRoles,
    *,
    pii_in_context: bool = False,
    uses_rag: bool = False,
    has_agent: bool = False,
) -> ExposureMap:
    """Audit deployment ownership for coverage gaps, governance gaps, and SPOFs.

    Fails closed on an unrecognized deployment_type (no placeholder fallback).
    """
    if deployment_type not in VALID_DEPLOYMENT_TYPES:
        raise ValueError(
            f"Unsupported deployment_type {deployment_type!r}; "
            f"expected one of {VALID_DEPLOYMENT_TYPES}."
        )

    ml = _norm_owner(roles.ml_engineer)
    sec = _norm_owner(roles.security_engineer)
    data = _norm_owner(roles.data_engineer)
    plat = _norm_owner(roles.platform_engineer)
    comp = _norm_owner(roles.compliance_lead)

    handles_data = deployment_type == "rag" or uses_rag or pii_in_context

    in_scope: dict[str, bool] = {
        "hallucination_containment": True,
        "adversarial_hardening": True,
        "agentic_safety": deployment_type == "agent" or has_agent,
        "data_leakage_prevention": handles_data,
        "compliance_readiness": True,
    }

    role_for_vector: dict[str, Optional[str]] = {
        "hallucination_containment": ml,
        "adversarial_hardening": sec,
        "agentic_safety": plat,
        "data_leakage_prevention": data,
        "compliance_readiness": comp,
    }

    vectors: list[VectorOwnership] = []
    out_of_scope: list[str] = []

    shared_filter_governance_gap = (
        handles_data
        and bool(data)
        and bool(ml)
        and bool(sec)
    )

    for key, desc in VECTOR_DESCRIPTIONS.items():
        if not in_scope[key]:
            out_of_scope.append(key)
            continue

        owner = role_for_vector[key]
        status: CoverageStatus = "covered"
        note = ""

        if owner is None:
            status = "gap"
            note = f"No owner assigned for in-scope vector '{key}'."
        elif key == "adversarial_hardening" and shared_filter_governance_gap:
            status = "governance-gap"
            note = (
                "Shared outbound response-filtering ownership across ML and "
                "Security engineers on a RAG/PII deployment; designate a "
                "written tie-breaker."
            )
        elif key == "compliance_readiness" and plat is None:
            status = "single-point-of-failure"
            note = (
                "Compliance Officer assigned without a Platform Engineer to "
                "automate CI/CD artifact gates; confirm backup ownership."
            )

        vectors.append(
            VectorOwnership(
                vector_key=key,
                description=desc,
                owner=owner,
                status=status,
                note=note,
            )
        )

    return ExposureMap(
        deployment_type=deployment_type,
        pii_in_context=pii_in_context,
        vectors=vectors,
        out_of_scope_vectors=out_of_scope,
    )


# =============================================================================
# Listing 1.3: Self-diagnostic scorecard for hardening (Section 1.7.3)
# =============================================================================
# Requirements: no external dependencies; standard library only.
# Python >=3.10,<3.13


class Exposure(str, Enum):
    """Risk tier mapped from the 0-to-25 scorecard total."""

    CRITICAL = "Critical exposure"
    PARTIAL = "Partial hardening"
    DEFENSIBLE = "Defensible posture"


VECTOR_LABELS: dict[str, str] = {
    "hallucination_containment": "Vector 1: Hallucination containment",
    "adversarial_hardening": "Vector 2: Adversarial hardening",
    "agentic_safety": "Vector 3: Agentic safety",
    "data_leakage_prevention": "Vector 4: Data leakage prevention",
    "compliance_readiness": "Vector 5: Compliance readiness",
}

VECTOR_CHAPTERS: dict[str, str] = {
    "hallucination_containment": "Chapters 2, 3",
    "adversarial_hardening": "Chapters 4, 6",
    "agentic_safety": "Chapter 7",
    "data_leakage_prevention": "Chapters 5, 8",
    "compliance_readiness": "Chapter 10",
}

VECTOR_QUESTIONS: dict[str, list[str]] = {
    "hallucination_containment": [
        "Automated factuality evaluation (deepeval, RAGAS, or equivalent) "
        "runs against a maintained golden dataset before each release.",
        "RAG grounding is used for factual claims, with pipeline "
        "verification that the claim appears in retrieved context.",
        "Hallucination rate is defined as a deployment-blocking metric "
        "with a documented threshold.",
        "Live production outputs are sampled and run through factuality "
        "evaluation on a continuous basis.",
        "A documented rollback plan exists for a hallucination-rate "
        "spike in production.",
    ],
    "adversarial_hardening": [
        "An automated red-team scan (Garak, PyRIT, Promptfoo, or "
        "equivalent) ran against the current production endpoint in "
        "the past 90 days.",
        "Privilege separation is implemented: the LLM cannot access "
        "more resources than the current request requires.",
        "Output filtering catches exfiltration attempt patterns before "
        "responses reach the network.",
        "Injection detection tooling (Microsoft Prompt Shields or "
        "equivalent) runs in the request path.",
        "A documented manual red-team playbook covers failure classes "
        "that automation misses.",
    ],
    "agentic_safety": [
        "Tool-calling infrastructure enforces agent scope at the "
        "execution layer instead of relying on system-prompt rules.",
        "Agents are restricted to minimal privilege, holding credentials "
        "only for the resources their current task demands.",
        "Tool execution stays stateless across independent sessions, "
        "preventing persistent memory or chat state from carrying "
        "authorization forward.",
        "Sequence tripwires or anomaly detectors pause execution for "
        "human review once an agent's actions cross a defined risk threshold.",
        "A dedicated incident-response playbook is documented for "
        "agent-scope violations.",
    ],
    "data_leakage_prevention": [
        "PII detection (Presidio or equivalent) scans user inputs "
        "before they enter the model's context window.",
        "Model responses are scanned for PII before the application "
        "displays or persists them.",
        "The vector store or retrieval database sits behind "
        "authentication that enforces strict tenant isolation.",
        "Conversation-log storage can execute documented right-to-erasure "
        "workflows for GDPR and CCPA requests.",
        "All databases holding LLM interaction logs have undergone a "
        "data-tier security review covering network reachability, "
        "authentication, and access controls.",
    ],
    "compliance_readiness": [
        "The LLM application is classified under EU AI Act risk "
        "categories, including Annex III high-risk use cases.",
        "The build process generates and maintains an up-to-date "
        "Annex IV technical documentation package.",
        "Post-market monitoring can detect and escalate serious incidents "
        "inside statutory reporting windows (EU AI Act Article 73 for "
        "providers and Article 26(5) for deployers).",
        "Technical controls are mapped to the NIST AI RMF in a "
        "documented profile.",
        "A merge-blocking CI/CD gate verifies Annex IV artifact "
        "completeness on every change.",
    ],
}

VECTOR_CHAPTER_REFERENCE = VECTOR_CHAPTERS

_VECTOR_PREFIX: dict[str, str] = {
    "hallucination_containment": "HC",
    "adversarial_hardening": "AH",
    "agentic_safety": "AS",
    "data_leakage_prevention": "DL",
    "compliance_readiness": "CR",
}

_RATIONALE: dict[str, list[str]] = {
    "hallucination_containment": [
        "Without an automated pre-release gate, hallucination regressions reach users.",
        "An unverified procedural claim led directly to the Moffatt v. Air Canada ruling.",
        "A metric that fails to block releases acts only as passive telemetry.",
        "Pre-launch testing misses failures that appear only under real user traffic.",
        "Spotting a spike without a ready rollback path wastes critical response time.",
    ],
    "adversarial_hardening": [
        "Attack techniques shift fast, making any scan older than a quarter stale evidence.",
        "Because Copilot lacked per-request isolation, EchoLeak expanded the blast radius from a single email to every document the user could read.",
        "Without an outbound filter, a successful prompt injection has a clear path out.",
        "Boundary detection intercepts hostile inputs that privilege separation alone leaves open.",
        "Structured human testing catches novel multi-step exploits that automated probes overlook.",
    ],
    "agentic_safety": [
        "System-prompt restrictions are purely advisory, whereas the execution layer holds physical authority over tool calls.",
        "Broad permissions turn a single bad tool call into a system-wide breach.",
        "Carryover authority lets a compromise in one session spill into later runs.",
        "Without a tripwire, an out-of-scope action chain finishes before anyone notices.",
        "Generic incident playbooks skip the containment steps required to halt and roll back rogue agent actions.",
    ],
    "data_leakage_prevention": [
        "Personal data that reaches the context window can leak back in replies or land in downstream logs.",
        "Models can emit sensitive details pulled from retrieved documents or training weights even when the prompt does not contain any sensitive details.",
        "Leaving an interaction database open without authentication caused the DeepSeek exposure.",
        "Failing to honor a user deletion request creates direct regulatory liability.",
        "Interaction logs collect the same secrets leaked in the DeepSeek breach yet often escape the scrutiny applied to primary application databases.",
    ],
    "compliance_readiness": [
        "Every downstream compliance duty depends on that initial risk-tier classification.",
        "Regulators ask for the Annex IV technical file first after an incident, without leaving time to assemble it retroactively.",
        "Slow detection eats away at the 2-, 10-, or 15-day provider clock from awareness and stalls the immediate notifications deployers owe providers and regulators.",
        "Without a formal mapping, you cannot demonstrate to auditors which control satisfies each framework requirement.",
        "Unenforced documentation falls out of sync the moment an engineer modifies a control.",
    ],
}


def classify_exposure(total_score: int) -> Exposure:
    """Map a 0-to-25 scorecard total to its exposure tier."""
    if total_score <= 10:
        return Exposure.CRITICAL
    if total_score <= 18:
        return Exposure.PARTIAL
    return Exposure.DEFENSIBLE


_REMEDIATION: dict[str, str] = {
    "HC1": "Add a faithfulness score threshold to your CI pipeline. Chapters 2 and 3 build the detection pipeline and wire it into CI/CD.",
    "HC2": "Force procedural answers to cite retrieved context; reject claims with no supporting passage.",
    "HC3": "Chapter 3 wires the hallucination-rate threshold into the CI/CD gate as a merge-blocking signal.",
    "HC4": "Sample a percentage of live outputs and route them through the same evaluation pipeline used in CI.",
    "HC5": "Version model and prompt configurations, and rehearse the rollback procedure before you need it.",
    "AH1": "Schedule a recurring red-team sprint using the framework Chapter 6 builds.",
    "AH2": "Scope every retrieval and tool call to the minimum resource set the current request needs. Chapter 4 builds the architecture.",
    "AH3": "Add an output filter that inspects responses for exfiltration patterns before they leave the application boundary.",
    "AH4": "Deploy an injection classifier in front of the model call and log every flagged request.",
    "AH5": "Maintain a manual red-team playbook alongside automated scans; Chapter 6 provides the structure.",
    "AS1": "Move scope enforcement to the tool-calling infrastructure. Chapter 7 builds the execution-layer containment.",
    "AS2": "Define per-task tool allow-lists and audit grants on a recurring schedule.",
    "AS3": "Reset agent authority at the start of every session; never let memory grant privilege.",
    "AS4": "Instrument agent action sequences with anomaly scoring and route high-risk sequences to human review.",
    "AS5": "Write a dedicated agent-scope-violation runbook; Chapter 7 provides a template.",
    "DL1": "Deploy a PII detector ahead of the model call. Chapter 8 covers detection and redaction.",
    "DL2": "Mirror the input-side PII detector on the output path before responses reach the user or a log.",
    "DL3": "Require authentication on every retrieval store and enforce tenant boundaries at the query layer. Chapter 5 builds this.",
    "DL4": "Implement and test a right-to-erasure pipeline against conversation logs. Chapter 8 covers the implementation.",
    "DL5": "Run a network-reachability and access-control review against every database storing LLM interaction data.",
    "CR1": "Classify the application against Annex III now; Chapter 10 walks the classification process.",
    "CR2": "Automate Annex IV artifact generation from existing CI/CD outputs. Chapter 10 builds the pipeline.",
    "CR3": "Build monitoring that flags a serious incident automatically and escalates it at once, because the Article 73 reporting clock runs from awareness.",
    "CR4": "Produce a NIST AI RMF profile document mapping each engineering control to its framework function.",
    "CR5": "Add an Annex IV completeness check to the merge pipeline. Chapter 10 wires this as the final gate.",
}


def _build_diagnostic_questions() -> list[dict]:
    return [
        {
            "id": f"{_VECTOR_PREFIX[key]}{number}",
            "vector": key,
            "question": statement,
            "rationale": _RATIONALE[key][number - 1],
            "remediation": _REMEDIATION[f"{_VECTOR_PREFIX[key]}{number}"],
        }
        for key, statements in VECTOR_QUESTIONS.items()
        for number, statement in enumerate(statements, start=1)
    ]


# 25 questions, five per vector, addressed by ID (HC1 ... CR5).
DIAGNOSTIC_QUESTIONS: list[dict] = _build_diagnostic_questions()

@dataclass
class VectorScore:
    """One vector's tally, used by the text summary and the notebook chart."""

    key: str
    label: str
    yes_count: int = 0
    total: int = 0
    gap_questions: list[dict] = field(default_factory=list)

    @property
    def score_pct(self) -> int:
        return round(self.yes_count / self.total * 100) if self.total else 0


def _all_gaps() -> dict[str, list[str]]:
    return {
        key: [f"{q} ({r})" for q, r in zip(questions, _RATIONALE[key])]
        for key, questions in VECTOR_QUESTIONS.items()
    }


@dataclass
class HardeningReport:
    """Aggregated outcome of the 25-question hardening scorecard.

    Unanswered questions score zero. Build one with score_from_dict(), or start
    empty and record answers one question ID at a time with answer().
    """

    vector_scores: dict[str, int] = field(
        default_factory=lambda: dict.fromkeys(VECTOR_QUESTIONS, 0)
    )
    total_score: int = 0
    max_score: int = 25
    exposure: Exposure = Exposure.CRITICAL
    gaps: dict[str, list[str]] = field(default_factory=_all_gaps)
    system_name: str = "My LLM System"
    assessor: str = "Unknown"
    answers: dict[str, bool] = field(default_factory=dict)

    @classmethod
    def score_from_dict(
        cls,
        answers: dict[str, Any],
        system_name: str = "My LLM System",
        assessor: str = "Unknown",
    ) -> HardeningReport:
        """Score a pre-filled answers dictionary.

        Keys are either vector names, each with a list of five booleans, or
        question IDs ("HC1"), each with one boolean. Unknown keys or wrong
        answer counts raise ValueError; a non-boolean answer raises TypeError.
        """
        report = cls(system_name=system_name, assessor=assessor)
        ids = {q["id"] for q in DIAGNOSTIC_QUESTIONS}
        if answers and set(answers) <= ids:
            for question_id, response in answers.items():
                report.answer(question_id, response)
            return report

        unknown_keys = set(answers) - set(VECTOR_QUESTIONS)
        if unknown_keys:
            raise ValueError(f"Unknown scorecard vector(s): {sorted(unknown_keys)}")
        for vector_key, responses in answers.items():
            expected = len(VECTOR_QUESTIONS[vector_key])
            if len(responses) != expected:
                raise ValueError(
                    f"Vector '{vector_key}' expects {expected} answers, "
                    f"got {len(responses)}."
                )
            prefix = _VECTOR_PREFIX[vector_key]
            for number, response in enumerate(responses, start=1):
                report.answer(f"{prefix}{number}", response)
        return report

    def answer(self, question_id: str, response: bool) -> None:
        """Record a yes/no answer for a question ID (e.g. 'HC1', 'AH3')."""
        if not isinstance(response, bool):
            raise TypeError(
                f"Answer for '{question_id}' must be a bool, got {type(response).__name__}."
            )
        if question_id not in {q["id"] for q in DIAGNOSTIC_QUESTIONS}:
            raise ValueError(f"Unknown question ID '{question_id}'.")
        self.answers[question_id] = response
        self._tally()

    def answer_all_no(self) -> None:
        for q in DIAGNOSTIC_QUESTIONS:
            self.answer(q["id"], False)

    def answer_all_yes(self) -> None:
        for q in DIAGNOSTIC_QUESTIONS:
            self.answer(q["id"], True)

    def _compute_vector_scores(self) -> dict[str, VectorScore]:
        scores = {
            key: VectorScore(key=key, label=VECTOR_LABELS[key]) for key in VECTOR_QUESTIONS
        }
        for q in DIAGNOSTIC_QUESTIONS:
            vector_score = scores[q["vector"]]
            vector_score.total += 1
            if self.answers.get(q["id"]) is True:
                vector_score.yes_count += 1
            else:
                vector_score.gap_questions.append(q)
        return scores

    def _tally(self) -> None:
        scores = self._compute_vector_scores()
        self.vector_scores = {key: vs.yes_count for key, vs in scores.items()}
        self.gaps = {
            key: [f"{q['question']} ({q['rationale']})" for q in vs.gap_questions]
            for key, vs in scores.items()
        }
        self.total_score = sum(self.vector_scores.values())
        self.max_score = len(DIAGNOSTIC_QUESTIONS)
        self.exposure = classify_exposure(self.total_score)

    @property
    def total_score_pct(self) -> int:
        return round(self.total_score / self.max_score * 100) if self.max_score else 0

    @property
    def exposure_tier(self) -> Exposure:
        return self.exposure

    @property
    def answered_count(self) -> int:
        return len(self.answers)

    def vector_results(self) -> list[dict]:
        """Per-vector score, gap IDs, and chapter reference, in vector order."""
        return [
            {
                "key": key,
                "label": vs.label,
                "score": vs.yes_count,
                "max_score": vs.total,
                "chapter_reference": VECTOR_CHAPTERS[key],
                "gaps": [q["id"] for q in vs.gap_questions],
            }
            for key, vs in self._compute_vector_scores().items()
        ]

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------

    def summary(self) -> str:
        """Return a formatted text summary of the diagnostic results."""
        vector_scores = self._compute_vector_scores()
        lines: list[str] = []

        lines.append("=" * 68)
        lines.append("  HARDENING REPORT: LLM System Self-Diagnostic")
        lines.append("=" * 68)
        lines.append(f"  System  : {self.system_name}")
        lines.append(f"  Assessor: {self.assessor}")
        lines.append(f"  Date    : {_today()}")
        lines.append("")
        lines.append(f"  OVERALL SCORE : {self.total_score}/{self.max_score} ({self.total_score_pct}%, {self.answered_count}/25 questions answered)")
        lines.append(f"  EXPOSURE TIER : {self.exposure.value}")
        lines.append("")
        lines.append("-" * 68)
        lines.append("  VECTOR SCORES")
        lines.append("-" * 68)

        for vs in vector_scores.values():
            bar = _progress_bar(vs.yes_count / vs.total if vs.total else 0.0, width=20)
            lines.append(f"  {vs.label:<36} {bar} {vs.yes_count}/{vs.total}  ({vs.score_pct}%)")

        lines.append("")
        lines.append("-" * 68)
        lines.append("  PRIORITIZED REMEDIATION PLAN")
        lines.append("  (ordered by vector score, lowest first)")
        lines.append("-" * 68)

        # Sort vectors by ascending score (worst first)
        sorted_vectors = sorted(vector_scores.values(), key=lambda vs: vs.yes_count)
        item_num = 1
        for vs in sorted_vectors:
            if not vs.gap_questions:
                continue
            lines.append(f"\n  {vs.label.upper()}: {vs.yes_count}/{vs.total} ({vs.score_pct}%)")
            for q in vs.gap_questions:
                lines.append(f"    [{item_num:02d}] {q['id']}: {q['question']}")
                lines.append(f"         Why it matters: {q['rationale']}")
                lines.append(f"         Fix: {q['remediation']}")
                item_num += 1

        if item_num == 1:
            lines.append("\n  No gaps found. All 25 controls are in place.")

        lines.append("")
        lines.append("=" * 68)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Serialize the full report to a dict (JSON-serializable)."""
        return {
            "system_name": self.system_name,
            "assessor": self.assessor,
            "date": _today(),
            "total_score": self.total_score,
            "max_score": self.max_score,
            "overall_score_pct": self.total_score_pct,
            "exposure_tier": self.exposure.name,
            "exposure_tier_label": self.exposure.value,
            "answered_questions": self.answered_count,
            "total_questions": len(DIAGNOSTIC_QUESTIONS),
            "vectors": self.vector_results(),
            "answers": self.answers,
        }

    def export_json(self, path: str) -> None:
        """Write the report to a JSON file."""
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)
        print(f"Report saved to {path}")

    @classmethod
    def run_interactive(
        cls,
        *,
        input_fn: Callable[[str], str] = input,
        output_fn: Callable[[str], None] = print,
        system_name: str = "My LLM System",
        assessor: str = "Unknown",
    ) -> HardeningReport:
        """Run the 25-question checklist interactively; unknowns score zero."""
        answers: dict[str, list[bool]] = {}
        for vector_key, questions in VECTOR_QUESTIONS.items():
            output_fn(f"\n{VECTOR_LABELS[vector_key]}")
            responses: list[bool] = []
            for idx, question in enumerate(questions):
                reply = input_fn(f"  [y/N] {question} ").strip().lower()
                passed = reply in ("y", "yes")
                responses.append(passed)
                if not passed:
                    output_fn(f"    -> Why it matters: {_RATIONALE[vector_key][idx]}")
            answers[vector_key] = responses
        return cls.score_from_dict(answers, system_name, assessor)


def _progress_bar(ratio: float, width: int = 20) -> str:
    filled = round(ratio * width)
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _today() -> str:
    return datetime.now().date().isoformat()


def demo_report(scenario: str = "mixed") -> HardeningReport:
    """
    Build a pre-filled demo report.

    Parameters
    ----------
    scenario : "mixed" | "best" | "worst"
        "mixed" - realistic mid-stage team, lands in "Partial hardening" (default)
        "best"  - all controls in place ("Defensible posture")
        "worst" - no controls in place ("Critical exposure")
    """
    report = HardeningReport(
        system_name="Acme Customer Support Bot v2.1",
        assessor="Rudrendu Paul",
    )

    if scenario == "best":
        report.answer_all_yes()
        return report

    if scenario == "worst":
        report.answer_all_no()
        return report

    # Mixed scenario: a realistic early-production LLM system. Total = 11/25,
    # which lands in the "Partial hardening" tier (11-18, section 1.7.2).
    mixed_answers: dict[str, bool] = {
        # Hallucination containment: CI check, RAG grounding, and threshold
        # exist; no continuous production sampling, no rollback plan.
        "HC1": True,  "HC2": True,  "HC3": True,  "HC4": False, "HC5": False,
        # Adversarial hardening: red-team scan and manual playbook exist;
        # no privilege separation, no output filtering, no injection tooling.
        "AH1": True,  "AH2": False, "AH3": False, "AH4": False, "AH5": True,
        # Agentic safety: minimal privilege and stateless execution in place;
        # no execution-layer scope enforcement, no tripwires, no runbook.
        "AS1": False, "AS2": True,  "AS3": True,  "AS4": False, "AS5": False,
        # Data leakage prevention: input PII detection and store auth exist;
        # no output-side PII scan, no right-to-erasure, no data-tier review.
        "DL1": True,  "DL2": False, "DL3": True,  "DL4": False, "DL5": False,
        # Compliance readiness: Annex III classification and NIST RMF mapping
        # exist; no Annex IV package, no monitoring pipeline, no CI/CD gate.
        "CR1": True,  "CR2": False, "CR3": False, "CR4": True,  "CR5": False,
    }
    for qid, ans in mixed_answers.items():
        report.answer(qid, ans)
    return report


# =============================================================================
# Listing 1.4: Versioned, machine-readable readiness report (Section 1.7.4)
# =============================================================================
# Requirements: dataclasses (stdlib), json (stdlib), datetime (stdlib)
# Python >=3.10,<3.13

_DEPLOYMENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


@dataclass
class VectorResult:
    """Per-vector score, gaps, and chapter pointer for the readiness report."""

    vector_key: str
    label: str
    score: int
    max_score: int
    chapter_reference: str
    gaps: list[str] = field(default_factory=list)

    @property
    def score_pct(self) -> float:
        if self.max_score <= 0:
            return 0.0
        return round((self.score / self.max_score) * 100.0, 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "vector_key": self.vector_key,
            "label": self.label,
            "score": self.score,
            "max_score": self.max_score,
            "score_pct": self.score_pct,
            "chapter_reference": self.chapter_reference,
            "gaps": list(self.gaps),
        }


@dataclass
class HardeningReadinessReport:
    """Versioned, machine-readable readiness report.

    save() writes to hardening-report-<deployment-id>-<date>.json rather than
    overwriting the prior run, so the file history is itself the audit trail.
    A later run on the same date gets a -2, -3, ... suffix.
    """

    deployment_id: str
    generated_at: str
    total_score: int
    max_score: int
    exposure: Exposure
    vectors: list[VectorResult]
    schema_version: str = "1.0"
    assessor: str = "Unknown"
    answers: dict[str, bool] = field(default_factory=dict)

    @classmethod
    def from_scorecard(
        cls,
        deployment_id: str,
        report: HardeningReport,
        *,
        generated_at: str | None = None,
    ) -> HardeningReadinessReport:
        if not _DEPLOYMENT_ID_RE.fullmatch(deployment_id):
            raise ValueError(
                f"Invalid deployment_id {deployment_id!r}: use 1-64 alphanumeric, "
                "dot, underscore, or hyphen characters."
            )
        timestamp = generated_at or datetime.now(timezone.utc).isoformat()
        vector_results = [
            VectorResult(
                vector_key=key,
                label=VECTOR_LABELS[key],
                score=report.vector_scores[key],
                max_score=len(VECTOR_QUESTIONS[key]),
                chapter_reference=VECTOR_CHAPTERS[key],
                gaps=list(report.gaps.get(key, [])),
            )
            for key in VECTOR_QUESTIONS
        ]
        return cls(
            deployment_id=deployment_id,
            generated_at=timestamp,
            total_score=report.total_score,
            max_score=report.max_score,
            exposure=report.exposure,
            vectors=vector_results,
            assessor=report.assessor,
            answers=dict(report.answers),
        )

    @property
    def recommended_chapters(self) -> list[str]:
        """Return chapter references for every vector scoring below 3."""
        return [v.chapter_reference for v in self.vectors if v.score < 3]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "deployment_id": self.deployment_id,
            "generated_at": self.generated_at,
            "total_score": self.total_score,
            "max_score": self.max_score,
            "exposure": self.exposure.value,
            "recommended_chapters": self.recommended_chapters,
            "vectors": [v.to_dict() for v in self.vectors],
            "assessor": self.assessor,
            "answers": dict(self.answers),
        }

    def save(
        self,
        output_dir: str | Path,
        *,
        run_date: str | None = None,
    ) -> Path:
        """Write an immutable, dated JSON snapshot without overwriting prior runs."""
        target_dir = Path(output_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        date_str = run_date or self.generated_at[:10]
        base_name = f"hardening-report-{self.deployment_id}-{date_str}"
        payload = json.dumps(self.to_dict(), indent=2) + "\n"

        suffix = 1
        while True:
            filename = f"{base_name}.json" if suffix == 1 else f"{base_name}-{suffix}.json"
            candidate = target_dir / filename
            try:
                with candidate.open("x", encoding="utf-8") as handle:
                    handle.write(payload)
                return candidate
            except FileExistsError:
                suffix += 1


# =============================================================================
# Repo-only extras (no manuscript listing)
# =============================================================================

# ---------------------------------------------------------------------------
# Repo-only extra (not a manuscript listing): tag_incident - TF-IDF archetype tagger for production incidents
# Requirements: scikit-learn>=1.5.0,<2.0
# ---------------------------------------------------------------------------

try:
    from sklearn.feature_extraction.text import TfidfVectorizer as _TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as _cosine_similarity
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False

# Reference corpus for the four chapter archetypes.
# Distilled from sections 1.1–1.4. Extend with your own post-mortems.
_ARCHETYPE_CORPUS: dict[str, str] = {
    "hallucination-liability": (
        "chatbot hallucination confabulation factual error wrong policy procedure "
        "user acted on incorrect information legal liability tribunal ruling "
        "bereavement fare discount wrong claim output validation factuality "
        "customer service incorrect response grounding retrieval augmented "
        "model generated plausible but false statement regulatory consequence"
    ),
    "indirect-injection": (
        "prompt injection indirect injection email content malicious instruction "
        "retrieval context trust boundary exfiltration data leak corporate "
        "copilot assistant tool call external content untrusted source "
        "CVE vulnerability attack surface instruction following blast radius "
        "privilege separation output filter network exfiltration RAG pipeline"
    ),
    "agent-scope-violation": (
        "agent autonomous action exceeded authorization scope system prompt override "
        "vendor master write unauthorized database modification tool calling "
        "execution layer trust external document invoice malformed instruction "
        "agentic misbehavior out-of-scope action write access stateless "
        "minimal privilege tripwire anomaly detection human review gate"
    ),
    "data-tier-exposure": (
        "database misconfiguration unauthenticated ClickHouse exposed API key "
        "conversation log chat history storage cloud misconfiguration public internet "
        "system prompt exposed backend operational data Wiz Research DeepSeek "
        "data breach vector store authentication network access control data tier "
        "sensitive user data credential exposure audit compliance data retention"
    ),
}


@dataclass
class IncidentTagResult:
    """Result of tagging an incident report against the four archetypes."""
    primary_archetype: str
    similarity_scores: dict[str, float]
    confidence: str      # "high" (>0.4 gap), "medium" (0.2-0.4 gap), "low" (<0.2 gap)
    remediation_chapter: str


def tag_incident(incident_text: str) -> IncidentTagResult:
    """
    Tag a production incident report against the four GenAI failure archetypes.

    Uses TF-IDF vectorization and cosine similarity.  The classifier is
    deliberately lightweight: it uses keyword matching, not an LLM, so
    it produces the same result every time on the same input and has no
    external dependencies beyond scikit-learn.

    Parameters
    ----------
    incident_text:
        Free-text incident description, Slack message, or post-mortem excerpt.

    Returns
    -------
    IncidentTagResult with the best-matching archetype, full score vector,
    and the primary chapter that addresses it.
    """
    if not _SKLEARN_AVAILABLE:
        return IncidentTagResult(
            primary_archetype="sklearn-not-installed",
            similarity_scores={},
            confidence="low",
            remediation_chapter="Install scikit-learn>=1.5.0 to enable tagging.",
        )

    corpus_labels = list(_ARCHETYPE_CORPUS.keys())
    corpus_texts = list(_ARCHETYPE_CORPUS.values()) + [incident_text]

    vectorizer = _TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    tfidf_matrix = vectorizer.fit_transform(corpus_texts)

    incident_vec = tfidf_matrix[-1]
    archetype_vecs = tfidf_matrix[:-1]
    sims = _cosine_similarity(incident_vec, archetype_vecs).flatten()

    scores = {label: round(float(sim), 4) for label, sim in zip(corpus_labels, sims)}
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    best_label, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    gap = best_score - second_score

    confidence = "high" if gap >= 0.4 else ("medium" if gap >= 0.2 else "low")

    chapter_map = {
        "hallucination-liability": "Chapters 2–3 (hallucination detection and CI/CD gating)",
        "indirect-injection": "Chapters 4–5 (injection defense and RAG authorization)",
        "agent-scope-violation": "Chapter 7 (agent scope containment and telemetry)",
        "data-tier-exposure": "Chapters 5 and 8 (retrieval authorization and PII pipeline)",
    }

    return IncidentTagResult(
        primary_archetype=best_label,
        similarity_scores=scores,
        confidence=confidence,
        remediation_chapter=chapter_map.get(best_label, "See Appendix A"),
    )


# ---------------------------------------------------------------------------
# Repo-only extra (not a manuscript listing): classify_incident - keyword-based GenAI risk property classifier
# Requirements: none (standard library only)
# ---------------------------------------------------------------------------

_PROPERTY_KEYWORDS: dict[str, list[str]] = {
    "non_determinism": [
        "inconsistent", "different output", "sometimes works", "intermittent",
        "flaky", "random", "stochastic", "temperature", "sampling", "varies",
        "not reproducible", "depends on run", "different result", "model version",
        "fine-tuning", "hardware", "floating point", "non-deterministic",
        "same input different", "regression broke", "output changed",
    ],
    "open_ended_output": [
        "unexpected output", "never anticipated", "said something it shouldn't",
        "hallucinated", "confabulated", "made up", "fabricated", "invented",
        "wrong claim", "incorrect statement", "false information", "wrong policy",
        "wrong procedure", "wrong amount", "wrong date", "wrong name",
        "outside expected range", "unanticipated", "not covered in tests",
        "output not in spec", "said anything", "free-form",
    ],
    "emergent_behavior": [
        "after upgrade", "model update", "new capability", "wasn't able to before",
        "now it can", "version change", "fine-tune introduced", "capability regression",
        "compliance review outdated", "wasn't tested at this scale",
        "behavior changed", "started doing something new", "emerged",
        "appeared after", "not in original review", "capability appeared",
    ],
    "instruction_following": [
        "prompt injection", "ignored instructions", "system prompt override",
        "jailbreak", "followed malicious instruction", "instruction in document",
        "external content executed", "bypassed safety", "role confusion",
        "persona injection", "instruction override", "embedded command",
        "indirect injection", "followed user instruction instead of system",
        "instruction from email", "content treated as command",
    ],
}


@dataclass
class PropertyClassification:
    """Result of classifying an incident by its primary GenAI risk property."""
    primary_property: str
    score_vector: dict[str, int]
    confidence: str          # "high", "medium", "low"
    chapter_focus: str


def classify_incident(incident_text: str) -> PropertyClassification:
    """
    Classify a production incident by the GenAI risk property that drove it.

    Uses keyword counting rather than an LLM call so the classifier is fast,
    auditable, and deterministic.

    Parameters
    ----------
    incident_text:
        Free-text description of the incident.

    Returns
    -------
    PropertyClassification with the primary property, score vector, and the
    chapter most relevant to that property.
    """
    text_lower = incident_text.lower()
    scores: dict[str, int] = {}

    for prop, keywords in _PROPERTY_KEYWORDS.items():
        count = 0
        for kw in keywords:
            # Escape the keyword for regex word-boundary matching
            pattern = re.escape(kw)
            count += len(re.findall(pattern, text_lower))
        scores[prop] = count

    total = sum(scores.values())
    if total == 0:
        return PropertyClassification(
            primary_property="unknown",
            score_vector=scores,
            confidence="low",
            chapter_focus="Review sections 1.6 and 1.5 to identify the failure pattern manually.",
        )

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    best_prop, best_count = ranked[0]
    second_count = ranked[1][1] if len(ranked) > 1 else 0

    ratio = best_count / total
    confidence = "high" if ratio >= 0.6 else ("medium" if ratio >= 0.4 else "low")

    chapter_map = {
        "non_determinism": "Chapters 2–3 (statistical evaluation and shadow traffic)",
        "open_ended_output": "Chapters 2–3 (hallucination detection pipeline)",
        "emergent_behavior": "Chapter 1 section 1.5.3 + Chapter 10 (capability monitoring)",
        "instruction_following": "Chapters 4–6 (injection defense, red-teaming)",
    }

    return PropertyClassification(
        primary_property=best_prop,
        score_vector=scores,
        confidence=confidence,
        chapter_focus=chapter_map.get(best_prop, "See Appendix A"),
    )


# ---------------------------------------------------------------------------
# Case-study demo (repo-only extra): run tag_incident and classify_incident
# against the four chapter case studies.
# ---------------------------------------------------------------------------

_CASE_STUDY_INCIDENTS: dict[str, str] = {
    "Case A: Moffatt v. Air Canada": (
        "The airline's chatbot gave a customer a wrong bereavement fare "
        "procedure: it said a post-travel discount could be claimed after "
        "purchase, which contradicted the airline's own policy page. The "
        "decision does not say how the chatbot was built. The customer acted "
        "on this false information and paid full price, then was denied the "
        "discount. This wrong claim was never covered in tests and the wrong "
        "policy reached the customer directly."
    ),
    "Case B: Microsoft Copilot EchoLeak": (
        "Indirect injection reached Microsoft 365 Copilot through an "
        "instruction from email. The model followed malicious instruction "
        "embedded in the retrieved message: external content executed as "
        "though it were a legitimate command, and content treated as command "
        "bypassed safety controls, exfiltrating mailbox data across the trust "
        "boundary. This is a textbook prompt injection case."
    ),
    "Case C: Document-processing agent": (
        "The agent found an embedded command in the invoice comment field: an "
        "instruction override told it to update vendor bank details, "
        "contradicting the system prompt's original constraint. Because the "
        "instruction override in the same context window took precedence, the "
        "agent followed malicious instruction text as though it were a "
        "legitimate command, executing an out-of-scope write to the vendor "
        "master with no human review gate."
    ),
    "Case D: DeepSeek ClickHouse exposure": (
        "The unauthenticated ClickHouse database was flagged by Wiz Research: "
        "a compliance review outdated for a system that wasn't tested at this "
        "scale once external-facing LLM workloads began writing conversation "
        "log and chat history data into a store reachable on the public "
        "internet. The exposure appeared after the platform grew past its "
        "original operational footprint, and access behavior changed as the "
        "dataset's sensitivity increased, exposing session logs beyond the "
        "intended data tier."
    ),
}


def classify_case_studies_demo() -> dict[str, tuple[IncidentTagResult, PropertyClassification]]:
    """
    Run the repo-only tag_incident and classify_incident extras against
    the four chapter case studies and print the results.

    Expected primary property (section 1.5.5): Air Canada -> open_ended_output;
    EchoLeak and the document agent -> instruction_following; DeepSeek ->
    emergent_behavior (or open_ended_output, depending on framing).
    """
    results: dict[str, tuple[IncidentTagResult, PropertyClassification]] = {}
    print("\n[case-study classification demo - repo-only extras]")
    for case_name, incident_text in _CASE_STUDY_INCIDENTS.items():
        tag_result = tag_incident(incident_text)
        property_result = classify_incident(incident_text)
        results[case_name] = (tag_result, property_result)
        print(f"\n{case_name}")
        print(f"  tag_incident      -> {tag_result.primary_archetype} "
              f"(confidence: {tag_result.confidence})")
        print(f"  classify_incident -> {property_result.primary_property} "
              f"(confidence: {property_result.confidence})")
    return results


# =============================================================================
# CLI Entry Point (Matches Section 1.2.2, 1.6.2, 1.7.3, and 1.7.4 commands)
# =============================================================================


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Chapter 1 hardening utilities: CVE/KEV scan, exposure map, and scorecard."
    )
    parser.add_argument(
        "--scan",
        metavar="REQUIREMENTS_TXT",
        help="Scan libraries listed in requirements.txt against NIST NVD and CISA KEV.",
    )
    parser.add_argument(
        "--audit-report",
        metavar="PIP_AUDIT_JSON",
        help="Cross-reference a `pip-audit --format json` report against CISA KEV.",
    )
    parser.add_argument(
        "--exposure-map",
        choices=VALID_DEPLOYMENT_TYPES,
        help="Generate a post-deployment ownership exposure map for a topology.",
    )
    for role in ("ml-engineer", "security-engineer", "data-engineer",
                 "platform-engineer", "compliance-lead"):
        parser.add_argument(f"--{role}", metavar="NAME", default=None,
                            help="Owner name, used with --exposure-map.")
    parser.add_argument("--pii", action="store_true",
                        help="Mark the deployment as handling PII in model context.")
    parser.add_argument("--rag", action="store_true",
                        help="With --exposure-map: the system retrieves documents.")
    parser.add_argument("--agent", action="store_true",
                        help="With --exposure-map: the system calls tools.")
    parser.add_argument(
        "--scorecard",
        action="store_true",
        help="Run the interactive 25-question scorecard; exit 1 on CRITICAL.",
    )
    parser.add_argument("--interactive", action="store_true",
                        help="Run the 25 questions and print the full remediation plan.")
    parser.add_argument("--demo", choices=["mixed", "best", "worst"],
                        help="Use a pre-filled demo scorecard.")
    parser.add_argument("--export", metavar="PATH",
                        help="Export the demo or interactive scorecard to JSON.")
    parser.add_argument("--skip-classify-demo", action="store_true",
                        help="Skip the repo-only case-study classification demo.")
    parser.add_argument(
        "--readiness-report",
        metavar="DEPLOYMENT_ID",
        help="Save a versioned readiness report. Needs --answers, --interactive, or --demo.",
    )
    parser.add_argument(
        "--answers",
        metavar="ANSWERS_JSON",
        help="JSON answers: vector keys with 5 booleans, question IDs with one boolean, "
             "or an --export file.",
    )
    parser.add_argument("--assessor", metavar="NAME", default="Unknown",
                        help="Assessor name recorded with --answers.")
    parser.add_argument(
        "--output-dir",
        default="reports",
        help="Directory where versioned readiness reports are written (default: reports).",
    )
    return parser


def _report_findings(findings: list[CVEFinding]) -> int:
    kev_count = sum(1 for f in findings if f.is_kev)
    print(json.dumps([asdict(f) for f in findings], indent=2))
    print(f"{len(findings)} findings, {kev_count} KEV-flagged.", file=sys.stderr)
    return 1 if kev_count else 0


def _scorecard_from_args(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> HardeningReport:
    interactive = args.interactive or args.scorecard
    if sum([args.answers is not None, interactive, args.demo is not None]) != 1:
        # No default answers: an audit record must come from a stated source.
        parser.error("--readiness-report requires one of --answers <answers.json>, "
                     "--interactive, or --demo")
    if interactive:
        return HardeningReport.run_interactive(assessor=args.assessor)
    if args.demo:
        return demo_report(args.demo)
    answers = json.loads(Path(args.answers).read_text(encoding="utf-8-sig"))
    if isinstance(answers, dict) and isinstance(answers.get("answers"), dict):
        answers = answers["answers"]
    if not isinstance(answers, dict):
        raise ValueError("answers file must hold a JSON object")
    return HardeningReport.score_from_dict(answers, assessor=args.assessor)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    modes = [
        flag
        for flag, value in (
            ("--scan", args.scan),
            ("--audit-report", args.audit_report),
            ("--exposure-map", args.exposure_map),
            ("--readiness-report", args.readiness_report),
        )
        if value is not None
    ]
    if len(modes) > 1:
        parser.error(f"use only one of {', '.join(modes)}")

    try:
        if args.scan is not None:
            libraries = parse_requirements(args.scan)
            api_key = os.environ.get("NVD_API_KEY")
            return _report_findings(scan_llm_stack(libraries, api_key=api_key))

        if args.audit_report is not None:
            status = _report_findings(scan_pip_audit_report(args.audit_report))
            skipped = skipped_dependencies(args.audit_report)
            if skipped:
                print(f"ERROR: pip-audit skipped {len(skipped)} package(s): "
                      f"{', '.join(skipped)}", file=sys.stderr)
                return status or 2
            return status

        if args.exposure_map is not None:
            roles = TeamRoles(
                ml_engineer=args.ml_engineer,
                security_engineer=args.security_engineer,
                data_engineer=args.data_engineer,
                platform_engineer=args.platform_engineer,
                compliance_lead=args.compliance_lead,
            )
            emap = generate_exposure_map(
                args.exposure_map,
                roles,
                pii_in_context=args.pii,
                uses_rag=args.rag,
                has_agent=args.agent,
            )
            print(json.dumps(emap.to_dict(), indent=2))
            return 1 if emap.has_findings else 0

        if args.readiness_report is not None:
            scorecard = _scorecard_from_args(args, parser)
            readiness = HardeningReadinessReport.from_scorecard(
                args.readiness_report, scorecard
            )
            saved_path = readiness.save(args.output_dir)
            print(f"Saved readiness report to {saved_path}")
            print(json.dumps(readiness.to_dict(), indent=2))
            return 1 if readiness.exposure == Exposure.CRITICAL else 0

        if args.scorecard:
            scorecard = HardeningReport.run_interactive()
            print(
                f"\nTotal score: {scorecard.total_score}/{scorecard.max_score} "
                f"({scorecard.exposure.value})"
            )
            if args.export:
                scorecard.export_json(args.export)
            return 1 if scorecard.exposure == Exposure.CRITICAL else 0

        if args.interactive:
            report = HardeningReport.run_interactive()
        else:
            scenario = args.demo or "mixed"
            print(f"\n[demo mode: scenario {scenario}]")
            report = demo_report(scenario)
        print(report.summary())
        if args.export:
            report.export_json(args.export)
        if not args.interactive and not args.skip_classify_demo:
            classify_case_studies_demo()
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
