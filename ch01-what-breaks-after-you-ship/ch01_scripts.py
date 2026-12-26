"""
Chapter 1: What Breaks After You Ship
Hardening LLM Systems in Production — Companion Code
Author: Rudrendu Paul | https://orcid.org/0009-0008-0141-4690

This module implements the HardeningReport self-diagnostic scorecard: 25 yes/no questions
across 5 hardening vectors (hallucination containment, adversarial hardening, agentic
safety, data leakage prevention, compliance readiness — section 1.7). Run it against any
LLM-powered system to get a 0-25 exposure score and a prioritized remediation plan before
incidents occur in production.

Requirements:
    python>=3.10 (the root requirements.txt targets >=3.10,<3.13)
    Scorecard, exposure map, and readiness report: standard library only
    --scan: requests>=2.33.0,<3.0
    Incident tagger (optional): scikit-learn>=1.5.0,<2.0

Usage:
    python ch01_scripts.py
    python ch01_scripts.py --interactive
    python ch01_scripts.py --export report.json
    python ch01_scripts.py --scan requirements.txt   (needs requests; reads NVD_API_KEY)
    python ch01_scripts.py --exposure-map rag --ml-engineer Ana --security-engineer Ben --pii
    python ch01_scripts.py --readiness-report my-bot-prod --answers answers.json --output-dir reports
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, Optional


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

class Exposure(str, Enum):
    """The three exposure tiers from section 1.7.2, keyed to the 0-25 total score."""
    CRITICAL = "Critical exposure"
    PARTIAL = "Partial hardening"
    DEFENSIBLE = "Defensible posture"


VECTOR_LABELS: dict[str, str] = {
    "hallucination_containment": "Hallucination containment",
    "adversarial_hardening": "Adversarial hardening",
    "agentic_safety": "Agentic safety",
    "data_leakage_prevention": "Data leakage prevention",
    "compliance_readiness": "Compliance readiness",
}

# Each vector's primary chapter(s), per section 1.7.1's vector-to-case-study mapping.
VECTOR_CHAPTER_REFERENCE: dict[str, str] = {
    "hallucination_containment": "Chapters 2-3",
    "adversarial_hardening": "Chapters 4, 6",
    "agentic_safety": "Chapter 7",
    "data_leakage_prevention": "Chapters 5, 8",
    "compliance_readiness": "Chapter 10",
}

# The 25 scorecard statements, five per vector, matching Listing 1.3 (section 1.7.3)
# in the manuscript.
VECTOR_QUESTIONS: dict[str, list[str]] = {
    "hallucination_containment": [
        "Automated factuality evaluation (deepeval, RAGAS, or equivalent) runs against a maintained golden dataset before each release.",
        "RAG grounding is used for factual claims, with pipeline verification that the claim appears in retrieved context.",
        "Hallucination rate is defined as a deployment-blocking metric with a documented threshold.",
        "Live production outputs are sampled and run through factuality evaluation on a continuous basis.",
        "A documented rollback plan exists for a hallucination-rate spike in production.",
    ],
    "adversarial_hardening": [
        "An automated red-team scan (Garak, PyRIT, Promptfoo, or equivalent) ran against the current production endpoint in the past 90 days.",
        "Privilege separation is implemented: the LLM cannot access more resources than the current request requires.",
        "Output filtering catches exfiltration attempt patterns before responses reach the network.",
        "Injection detection tooling (Microsoft Prompt Shields or equivalent) runs in the request path.",
        "A documented manual red-team playbook covers failure classes that automation misses.",
    ],
    "agentic_safety": [
        "Scope enforcement for agents is implemented at the execution layer (tool-calling infrastructure), not only in the system prompt.",
        "Agents run with minimal privilege: access only to the resources the current task requires.",
        "Agents use stateless tool execution, without persistent memory that carries authority across sessions.",
        "Tripwires or anomaly detection on agent action sequences trigger human review above a defined risk threshold.",
        "A documented incident-response playbook exists specifically for agent-scope violations.",
    ],
    "data_leakage_prevention": [
        "PII detection (Presidio or equivalent) runs on inputs before they enter the LLM context.",
        "PII detection runs on LLM outputs before they are displayed or stored.",
        "The vector store or retrieval database is behind authentication that enforces tenant isolation.",
        "A documented right-to-erasure implementation exists for conversation logs under GDPR and CCPA.",
        "A data-tier security review (network reachability, authentication, access controls) has run on all databases that store LLM interaction logs.",
    ],
    "compliance_readiness": [
        "The LLM application has been classified under the EU AI Act risk categories, including the Annex III high-risk use cases.",
        "The system generates and maintains the Annex IV technical documentation package.",
        "A post-market monitoring pipeline detects and escalates serious incidents inside the statutory reporting windows (EU AI Act Article 73 for providers, Article 26(5) for deployers).",
        "System controls have been mapped to the NIST AI RMF and a profile document produced.",
        "The CI/CD pipeline includes an Annex IV artifact completeness check as a merge-blocking gate.",
    ],
}

_VECTOR_PREFIX: dict[str, str] = {
    "hallucination_containment": "HC",
    "adversarial_hardening": "AH",
    "agentic_safety": "AS",
    "data_leakage_prevention": "DL",
    "compliance_readiness": "CR",
}

# Verbatim from the rationales in section 1.7.1.
_RATIONALE: dict[str, str] = {
    "HC1": "Without an automated pre-release gate, hallucination regressions reach users.",
    "HC2": "An unverified procedural claim led directly to the Moffatt v. Air Canada ruling.",
    "HC3": "A metric that fails to block releases acts only as passive telemetry.",
    "HC4": "Pre-launch testing misses failures that appear only under real user traffic.",
    "HC5": "Spotting a spike without a ready rollback path wastes critical response time.",
    "AH1": "Attack techniques shift fast, making any scan older than a quarter stale evidence.",
    "AH2": "Because Copilot lacked per-request isolation, EchoLeak expanded the blast radius from a single email to every document the user could read.",
    "AH3": "Without an outbound filter, a successful prompt injection has a clear path out.",
    "AH4": "Boundary detection intercepts hostile inputs that privilege separation alone leaves open.",
    "AH5": "Structured human testing catches novel multi-step exploits that automated probes overlook.",
    "AS1": "System-prompt restrictions are purely advisory, whereas the execution layer holds physical authority over tool calls.",
    "AS2": "Broad permissions turn a single bad tool call into a system-wide breach.",
    "AS3": "Carryover authority lets a compromise in one session spill into later runs.",
    "AS4": "Without a tripwire, an out-of-scope action chain finishes before anyone notices.",
    "AS5": "Generic incident playbooks skip the containment steps required to halt and roll back rogue agent actions.",
    "DL1": "Personal data that reaches the context window can leak back in replies or land in downstream logs.",
    "DL2": "Models can emit sensitive details pulled from retrieved documents or training weights even when the prompt does not contain any sensitive details.",
    "DL3": "Leaving an interaction database open without authentication caused the DeepSeek exposure.",
    "DL4": "Failing to honor a user deletion request creates direct regulatory liability.",
    "DL5": "Interaction logs collect the same secrets leaked in the DeepSeek breach yet often escape the scrutiny applied to primary application databases.",
    "CR1": "Every downstream compliance duty depends on that initial risk-tier classification.",
    "CR2": "Regulators ask for the Annex IV technical file first after an incident, without leaving time to assemble it retroactively.",
    "CR3": "Slow detection eats away at the 15-day provider clock from awareness and stalls the immediate notifications deployers owe providers and regulators.",
    "CR4": "Without a formal mapping, you cannot demonstrate to auditors which control satisfies each framework requirement.",
    "CR5": "Unenforced documentation falls out of sync the moment an engineer modifies a control.",
}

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
    questions: list[dict] = []
    for vector_key, statements in VECTOR_QUESTIONS.items():
        prefix = _VECTOR_PREFIX[vector_key]
        for i, statement in enumerate(statements, start=1):
            qid = f"{prefix}{i}"
            questions.append({
                "id": qid,
                "vector": vector_key,
                "question": statement,
                "rationale": _RATIONALE[qid],
                "remediation": _REMEDIATION[qid],
            })
    return questions


# 25 questions: 5 per vector, in the same order as VECTOR_QUESTIONS.
DIAGNOSTIC_QUESTIONS: list[dict] = _build_diagnostic_questions()


# ---------------------------------------------------------------------------
# Core scorecard class
# ---------------------------------------------------------------------------

@dataclass
class VectorScore:
    key: str
    label: str
    yes_count: int = 0
    total: int = 0
    gap_questions: list[dict] = field(default_factory=list)

    @property
    def score_pct(self) -> int:
        return round(self.yes_count / self.total * 100) if self.total else 0


@dataclass
class HardeningReport:
    """
    Self-diagnostic scorecard for LLM systems in production (Listing 1.3, section 1.7).

    Covers 25 questions across 5 hardening vectors. Each question is answered
    yes (1) or no (0). The total (0-25) drives a 3-tier Exposure classification
    (Critical exposure / Partial hardening / Defensible posture, section 1.7.2)
    and a prioritized remediation plan targeting the most dangerous gaps first.

    Usage
    -----
    >>> report = HardeningReport()
    >>> report.answer("HC1", True)
    >>> report.answer("HC2", False)
    >>> print(report.summary())

    Or run the full interactive diagnostic:
    >>> report = HardeningReport.run_interactive()

    Or build one programmatically from a pre-filled answer dict:
    >>> report = HardeningReport.score_from_dict({"HC1": True, "HC2": False})
    """

    answers: dict[str, bool] = field(default_factory=dict)
    system_name: str = "My LLM System"
    assessor: str = "Unknown"

    # ------------------------------------------------------------------
    # Answering questions
    # ------------------------------------------------------------------

    def answer(self, question_id: str, response: bool) -> None:
        """Record a yes/no answer for a question ID (e.g. 'HC1', 'AH3')."""
        if not isinstance(response, bool):
            raise TypeError(f"Answer for '{question_id}' must be a bool, got {type(response).__name__}.")
        valid_ids = {q["id"] for q in DIAGNOSTIC_QUESTIONS}
        if question_id not in valid_ids:
            raise ValueError(f"Unknown question ID '{question_id}'. Valid IDs: {sorted(valid_ids)}")
        self.answers[question_id] = response

    def answer_all_no(self) -> None:
        """Seed all answers as 'no' — useful for demonstrating worst-case."""
        for q in DIAGNOSTIC_QUESTIONS:
            self.answers[q["id"]] = False

    def answer_all_yes(self) -> None:
        """Seed all answers as 'yes' — useful for demonstrating best-case."""
        for q in DIAGNOSTIC_QUESTIONS:
            self.answers[q["id"]] = True

    @classmethod
    def score_from_dict(
        cls,
        answers: dict[str, bool],
        system_name: str = "My LLM System",
        assessor: str = "Unknown",
    ) -> "HardeningReport":
        """
        Build a HardeningReport from a pre-filled answer dict.

        The programmatic counterpart to run_interactive(): pass a dict mapping
        question IDs (e.g. 'HC1', 'AH3') to bool answers and get back a scored
        report with no terminal interaction. Useful for CI jobs and
        new-feature onboarding checklists where the answers come from a
        config file, a form submission, or another automated source rather
        than an interactive prompt.

        Parameters
        ----------
        answers:
            dict mapping question IDs to bool responses. Every key is
            validated against DIAGNOSTIC_QUESTIONS via `answer()`.
        system_name, assessor:
            Same metadata fields as the HardeningReport constructor.

        Raises
        ------
        ValueError if any key in `answers` is not a valid question ID.
        TypeError if any value is not a bool.
        """
        report = cls(system_name=system_name, assessor=assessor)
        for question_id, response in answers.items():
            report.answer(question_id, response)
        return report

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def _compute_vector_scores(self) -> dict[str, VectorScore]:
        scores: dict[str, VectorScore] = {
            key: VectorScore(key=key, label=VECTOR_LABELS[key]) for key in VECTOR_QUESTIONS
        }
        for q in DIAGNOSTIC_QUESTIONS:
            vector_score = scores[q["vector"]]
            vector_score.total += 1
            # Unanswered counts as a gap: unknown exposure scores zero (section 1.7).
            if self.answers.get(q["id"]) is True:
                vector_score.yes_count += 1
            else:
                vector_score.gap_questions.append(q)
        return scores

    @property
    def max_score(self) -> int:
        return len(DIAGNOSTIC_QUESTIONS)

    @property
    def total_score(self) -> int:
        """Total points: 1 per 'yes' answer, out of 25 (section 1.7.2)."""
        return sum(vs.yes_count for vs in self._compute_vector_scores().values())

    @property
    def total_score_pct(self) -> int:
        return round(self.total_score / self.max_score * 100) if self.max_score else 0

    @property
    def exposure_tier(self) -> Exposure:
        """
        3-tier exposure classification from the 0-25 total score (section 1.7.2):
        0-10 Critical exposure, 11-18 Partial hardening, 19-25 Defensible posture.
        """
        if self.total_score >= 19:
            return Exposure.DEFENSIBLE
        if self.total_score >= 11:
            return Exposure.PARTIAL
        return Exposure.CRITICAL

    @property
    def answered_count(self) -> int:
        return len(self.answers)

    def vector_results(self) -> list[dict]:
        """
        Per-vector score, gap, and chapter-reference summary, in vector order.

        This is the single source of truth for per-vector results —
        HardeningReadinessReport.from_report() (Listing 1.4) consumes this
        directly rather than re-deriving a second, parallel classification
        from the raw answers dict (see section 1.7.4).
        """
        scores = self._compute_vector_scores()
        return [
            {
                "key": key,
                "label": vs.label,
                "score": vs.yes_count,
                "max_score": vs.total,
                "chapter_reference": VECTOR_CHAPTER_REFERENCE[key],
                "gaps": [q["id"] for q in vs.gap_questions],
            }
            for key, vs in scores.items()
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
        lines.append(f"  EXPOSURE TIER : {self.exposure_tier.value}")
        lines.append("")
        lines.append("-" * 68)
        lines.append("  VECTOR SCORES")
        lines.append("-" * 68)

        for vs in vector_scores.values():
            bar = _progress_bar(vs.yes_count / vs.total if vs.total else 0.0, width=20)
            lines.append(f"  {vs.label:<28} {bar} {vs.yes_count}/{vs.total}  ({vs.score_pct}%)")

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
            lines.append(f"\n  {vs.label.upper()} — {vs.yes_count}/{vs.total} ({vs.score_pct}%)")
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
            "exposure_tier": self.exposure_tier.name,
            "exposure_tier_label": self.exposure_tier.value,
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

    # ------------------------------------------------------------------
    # Interactive mode
    # ------------------------------------------------------------------

    @classmethod
    def run_interactive(cls, system_name: Optional[str] = None) -> "HardeningReport":
        """
        Run the full 25-question diagnostic interactively via stdin.

        Returns the completed HardeningReport for further use.
        """
        print("\n" + "=" * 68)
        print("  LLM HARDENING SELF-DIAGNOSTIC — Interactive Mode")
        print("=" * 68)

        if system_name is None:
            system_name = input("  System name (press Enter to skip): ").strip() or "My LLM System"

        assessor = input("  Your name (press Enter to skip): ").strip() or "Unknown"
        report = cls(system_name=system_name, assessor=assessor)

        print(f"\n  Answer each question with y/n (or yes/no).\n")

        current_vector = None
        for q in DIAGNOSTIC_QUESTIONS:
            if q["vector"] != current_vector:
                current_vector = q["vector"]
                print(f"\n  == {VECTOR_LABELS[current_vector].upper()} ==")

            while True:
                raw = input(f"  [{q['id']}] {q['question']}\n  > ").strip().lower()
                if raw in ("y", "yes"):
                    report.answer(q["id"], True)
                    break
                if raw in ("n", "no"):
                    report.answer(q["id"], False)
                    break
                print("  Please enter y or n.")

        return report


# ---------------------------------------------------------------------------
# Convenience helpers
# ---------------------------------------------------------------------------

def _today() -> str:
    from datetime import date
    return date.today().isoformat()


def _progress_bar(ratio: float, width: int = 20) -> str:
    filled = round(ratio * width)
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def demo_report(scenario: str = "mixed") -> HardeningReport:
    """
    Build a pre-filled demo report.

    Parameters
    ----------
    scenario : "mixed" | "best" | "worst"
        "mixed" — realistic mid-stage team, lands in "Partial hardening" (default)
        "best"  — all controls in place ("Defensible posture")
        "worst" — no controls in place ("Critical exposure")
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


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="LLM Hardening Self-Diagnostic — Chapter 1 companion script"
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run the full 25-question diagnostic interactively.",
    )
    parser.add_argument(
        "--demo",
        choices=["mixed", "best", "worst"],
        default=None,
        help="Print a pre-filled demo report without interactive input.",
    )
    parser.add_argument(
        "--export",
        metavar="PATH",
        default=None,
        help="Export report to a JSON file at the given path.",
    )
    parser.add_argument(
        "--skip-classify-demo",
        action="store_true",
        help="Skip the repo-only case-study classification demo.",
    )
    parser.add_argument(
        "--scan",
        metavar="REQUIREMENTS",
        default=None,
        help="Scan a requirements file against NVD and CISA KEV. Exit 1 on a KEV hit, 2 on error.",
    )
    parser.add_argument(
        "--exposure-map",
        choices=["chat", "rag", "agent", "api"],
        default=None,
        help="Print the post-deployment exposure map for this deployment type.",
    )
    for role in ("ml-engineer", "security-engineer", "data-engineer",
                 "platform-engineer", "compliance-lead"):
        parser.add_argument(f"--{role}", metavar="NAME", default=None,
                            help="Owner name, used with --exposure-map.")
    parser.add_argument("--pii", action="store_true",
                        help="With --exposure-map: PII can reach model inputs or outputs.")
    parser.add_argument("--rag", action="store_true",
                        help="With --exposure-map: the system retrieves documents.")
    parser.add_argument("--agent", action="store_true",
                        help="With --exposure-map: the system calls tools.")
    parser.add_argument(
        "--readiness-report",
        metavar="DEPLOYMENT_ID",
        default=None,
        help="Save a versioned readiness report. Needs --answers, --interactive, or --demo. "
             "Exit 1 on a CRITICAL tier, 2 on error.",
    )
    parser.add_argument("--answers", metavar="PATH", default=None,
                        help="JSON answers for --readiness-report: {\"HC1\": true, ...} or an --export file.")
    parser.add_argument("--output-dir", metavar="DIR", default=".",
                        help="Directory for --readiness-report files (default: current directory).")
    parser.add_argument("--assessor", metavar="NAME", default=None,
                        help="Assessor name recorded with --answers.")
    args = parser.parse_args()

    modes = [m for m in (args.scan, args.exposure_map, args.readiness_report) if m is not None]
    if len(modes) > 1:
        parser.error("use only one of --scan, --exposure-map, --readiness-report")

    if args.scan is not None:
        sys.exit(_run_scan(args.scan))

    if args.exposure_map is not None:
        roles = TeamRoles(
            ml_engineer=args.ml_engineer or None,
            security_engineer=args.security_engineer or None,
            data_engineer=args.data_engineer or None,
            platform_engineer=args.platform_engineer or None,
            compliance_lead=args.compliance_lead or None,
        )
        print(generate_exposure_map(
            args.exposure_map, roles,
            pii_in_context=args.pii, uses_rag=args.rag, has_agent=args.agent,
        ).summary())
        return

    if args.readiness_report is not None:
        sys.exit(_run_readiness_report(args))

    if args.interactive:
        report = HardeningReport.run_interactive()
    else:
        scenario = args.demo if args.demo else "mixed"
        print(f"\n[demo mode — scenario: {scenario}]")
        report = demo_report(scenario)

    print(report.summary())

    if args.export:
        report.export_json(args.export)

    if not args.interactive and not args.skip_classify_demo:
        classify_case_studies_demo()


# === Listings 1.1, 1.2, 1.4 plus repo-only extras (incident tagger, property classifier) ===

# ---------------------------------------------------------------------------
# Listing 1.1: scan_llm_stack — NIST NVD CVE scanner for LLM stack libraries
# Requirements: requests>=2.33.0,<3.0
# NIST NVD API v2 allows 5 requests per 30 seconds without an API key.
# Register at https://nvd.nist.gov/developers/request-an-api-key for higher limits.
# ---------------------------------------------------------------------------

import os
import re as _re
import time as _time

try:
    import requests
    _REQUESTS_AVAILABLE = True
except ImportError:
    _REQUESTS_AVAILABLE = False

NVD_BASE = "https://services.nvd.nist.gov/rest/json/cves/2.0"
CISA_KEV_URL = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"

_MAX_ATTEMPTS = 3

DEFAULT_LLM_STACK: list[str] = [
    "langchain",
    "langchain-core",
    "langchain-community",
    "llama-index",
    "openai",
    "anthropic",
    "chromadb",
    "faiss-cpu",
    "tiktoken",
    "transformers",
    "sentence-transformers",
    "requests",
    "pydantic",
]


@dataclass
class CVEFinding:
    """A single CVE finding for a library in the LLM stack."""
    library: str
    cve_id: str
    is_kev: bool           # True if in CISA Known Exploited Vulnerabilities catalog
    description: str
    cvss_score: float | None
    severity: str          # "CRITICAL", "HIGH", "MEDIUM", "LOW", "NONE"
    published: str


def _get_json(url: str, throttle=None, **kwargs) -> dict:
    """GET a JSON document with bounded retry. Raises after the last attempt."""
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        if throttle:
            throttle()
        try:
            resp = requests.get(url, timeout=30, **kwargs)
            resp.raise_for_status()
            return resp.json()
        except (OSError, ValueError) as exc:  # requests errors subclass OSError
            if attempt == _MAX_ATTEMPTS:
                raise
            print(f"[NVD] Request failed ({type(exc).__name__}); retry {attempt} of {_MAX_ATTEMPTS - 1} …")
            _time.sleep(2 ** attempt)


def _fetch_kev_set() -> set[str]:
    """Fetch the CISA KEV catalog and return a set of CVE IDs."""
    # No headers: the NVD API key must never be sent to a second host.
    return {v["cveID"] for v in _get_json(CISA_KEV_URL)["vulnerabilities"]}


def _fetch_cves_for_library(
    library: str,
    api_key: Optional[str] = None,
    throttle=None,
) -> list[dict]:
    """Query NVD API v2 for every CVE matching a library keyword (all pages)."""
    headers = {"apiKey": api_key} if api_key else {}
    entries: list[dict] = []
    while True:
        params = {"keywordSearch": library, "resultsPerPage": 2000, "startIndex": len(entries)}
        data = _get_json(NVD_BASE, throttle, headers=headers, params=params)
        page = data["vulnerabilities"]
        entries.extend(page)
        if len(entries) >= data["totalResults"]:
            return entries
        if not page:
            raise RuntimeError(f"NVD returned an incomplete result set for '{library}'.")


def scan_llm_stack(libraries: list[str], api_key: str | None = None) -> list[CVEFinding]:
    """Query NVD for each library, cross-reference the CISA KEV catalog, and
    return findings with is_kev=True sorted ahead of everything else.

    Without an API key, NVD allows 5 requests per 30 seconds; with one, 50.
    Register at https://nvd.nist.gov/developers/request-an-api-key.
    Fails closed: raises ImportError if requests is missing, and re-raises the
    fetch error if NVD or CISA still fails after the last retry.
    """
    if not _REQUESTS_AVAILABLE:
        raise ImportError("The 'requests' library is required for scan_llm_stack().")

    limit, window_seconds = (50 if api_key else 5), 30
    sent = 0

    def throttle() -> None:
        nonlocal sent
        if sent and sent % limit == 0:
            print(f"[NVD] Rate-limit pause: {window_seconds}s …")
            _time.sleep(window_seconds)
        sent += 1

    print(f"[NVD] Fetching CISA KEV catalog …")
    kev_set = _fetch_kev_set()
    print(f"[NVD] KEV catalog loaded: {len(kev_set)} entries.")

    all_findings: list[CVEFinding] = []

    for idx, library in enumerate(libraries):
        print(f"[NVD] Scanning '{library}' ({idx + 1}/{len(libraries)}) …")

        for entry in _fetch_cves_for_library(library, api_key, throttle):
            cve = entry.get("cve", {})
            cve_id = cve.get("id", "")
            descriptions = cve.get("descriptions", [])
            desc = next((d["value"] for d in descriptions if d.get("lang") == "en"), "")
            published = cve.get("published", "")[:10]

            metrics = cve.get("metrics", {})
            cvss_score = None
            severity = "NONE"
            for key in ("cvssMetricV31", "cvssMetricV30", "cvssMetricV40", "cvssMetricV2"):
                if key in metrics and metrics[key]:
                    metric = metrics[key][0]
                    cvss_data = metric.get("cvssData", {})
                    cvss_score = cvss_data.get("baseScore")
                    # CVSS v2 puts baseSeverity on the metric entry, not in cvssData.
                    severity = cvss_data.get("baseSeverity") or metric.get("baseSeverity", "NONE")
                    break

            all_findings.append(CVEFinding(
                library=library,
                cve_id=cve_id,
                is_kev=cve_id in kev_set,
                description=desc[:200],
                cvss_score=cvss_score,
                severity=severity.upper(),
                published=published,
            ))

    # Sort: KEV first, then by CVSS descending
    severity_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3, "NONE": 4}
    all_findings.sort(
        key=lambda f: (not f.is_kev, severity_order.get(f.severity, 5), -(f.cvss_score or 0))
    )
    return all_findings


def _read_requirement_names(path: str) -> list[str]:
    """Package names from a requirements file. Rejects lines it cannot scan."""
    ignored = ("-c", "-i", "-f", "--constraint", "--index-url", "--extra-index-url",
               "--find-links", "--trusted-host", "--hash", "--require-hashes",
               "--prefer-binary", "--only-binary", "--no-binary")
    names: list[str] = []
    with open(path, encoding="utf-8-sig") as fh:
        for number, raw in enumerate(fh, start=1):
            line = _re.sub(r"(^|\s)#.*", "", raw).strip().rstrip("\\").strip()
            if not line or line.startswith(ignored):
                continue
            match = _re.match(r"([A-Za-z0-9][A-Za-z0-9._-]*)\s*(\[[^\]]*\])?\s*($|[<>=!~;@(-])", line)
            if not match:
                raise ValueError(f"line {number} is not a package requirement; scan included files separately")
            names.append(match.group(1))
    if not names:
        raise ValueError("no package names found")
    return list(dict.fromkeys(names))


def _run_scan(path: str) -> int:
    """CLI gate: 0 = no KEV hit, 1 = KEV hit, 2 = the scan did not complete."""
    try:
        libraries = _read_requirement_names(path)
    except (OSError, ValueError) as exc:
        print(f"[NVD] Cannot read requirements: {exc}", file=sys.stderr)
        return 2
    try:
        findings = scan_llm_stack(libraries, api_key=os.environ.get("NVD_API_KEY"))
    except Exception as exc:
        # Type name only: some request errors echo header values.
        print(f"[NVD] Scan did not complete: {type(exc).__name__}", file=sys.stderr)
        return 2
    kev = [f for f in findings if f.is_kev]
    for f in kev:
        print(f"[KEV] {f.library}: {f.cve_id} ({f.severity}, CVSS {f.cvss_score})")
    print(f"[NVD] {len(libraries)} libraries, {len(findings)} keyword matches, {len(kev)} KEV-flagged.")
    return 1 if kev else 0


def _run_readiness_report(args: argparse.Namespace) -> int:
    """CLI for Listing 1.4: 0 = saved, 1 = saved with a CRITICAL tier, 2 = not saved."""
    sources = [args.answers is not None, args.interactive, args.demo is not None]
    if sum(sources) != 1 or not args.readiness_report.strip():
        # No default answers: an audit record must come from a stated source.
        print("[report] Give a deployment ID and one of --answers, --interactive, --demo.",
              file=sys.stderr)
        return 2
    try:
        if args.answers is not None:
            with open(args.answers, encoding="utf-8-sig") as fh:
                data = json.load(fh)
            if isinstance(data, dict) and "answers" in data:
                data = data["answers"]
            if not isinstance(data, dict):
                raise ValueError("answers must be a JSON object of question ID to true/false")
            report = HardeningReport.score_from_dict(data, assessor=args.assessor or "Unknown")
        elif args.interactive:
            report = HardeningReport.run_interactive()
        else:
            report = demo_report(args.demo)
        os.makedirs(args.output_dir, exist_ok=True)
        readiness = HardeningReadinessReport.from_report(report, args.readiness_report)
        readiness.save(args.output_dir)
    except (OSError, ValueError, TypeError, EOFError) as exc:
        print(f"[report] Report not saved: {exc}", file=sys.stderr)
        return 2
    print(f"[report] {readiness.total_score}/{readiness.max_score}, tier {readiness.exposure_tier}")
    return 1 if readiness.exposure_tier == "CRITICAL" else 0


# ---------------------------------------------------------------------------
# Repo-only extra (not a manuscript listing): tag_incident — TF-IDF archetype tagger for production incidents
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
# Repo-only extra (not a manuscript listing): classify_incident — keyword-based GenAI risk property classifier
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
            pattern = _re.escape(kw)
            count += len(_re.findall(pattern, text_lower))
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
    print("\n[case-study classification demo — repo-only extras]")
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


# ---------------------------------------------------------------------------
# Listing 1.2: generate_exposure_map — post-deployment exposure map generator
# Requirements: dataclasses (stdlib), typing (stdlib)
# ---------------------------------------------------------------------------

DeploymentType = Literal["chat", "rag", "agent", "api"]
CoverageStatus = Literal["covered", "gap", "single-point-of-failure", "governance-gap"]

VECTOR_DESCRIPTIONS: dict[str, str] = {
    "hallucination_containment": "Factuality evaluation, golden dataset, CI gate",
    "adversarial_hardening": "Red-teaming, privilege separation, output filtering",
    "agentic_safety": "Execution-layer scope, minimal privilege, tripwires",
    "data_leakage_prevention": "PII detection, vector store auth, right-to-erasure",
    "compliance_readiness": "Annex IV artifacts, NIST AI RMF mapping, audit trail",
}


@dataclass
class TeamRoles:
    """Fills in as team members are assigned to each vector. An unfilled role
    on a vector that's in scope for the deployment is a coverage gap."""
    ml_engineer: Optional[str] = None
    security_engineer: Optional[str] = None
    data_engineer: Optional[str] = None
    platform_engineer: Optional[str] = None
    compliance_lead: Optional[str] = None

    def filled_roles(self) -> list[str]:
        return [
            role for role in [
                self.ml_engineer,
                self.security_engineer,
                self.data_engineer,
                self.platform_engineer,
                self.compliance_lead,
            ]
            if role is not None
        ]


@dataclass
class ExposureVectorStatus:
    """Coverage status and ownership for a single hardening vector."""
    vector_key: str
    description: str
    status: CoverageStatus
    owner: Optional[str]
    gap_reason: str = ""


@dataclass
class ExposureMap:
    """Full post-deployment exposure map for an LLM system."""
    deployment_type: str
    team_roles: "TeamRoles"
    vectors: list[ExposureVectorStatus] = field(default_factory=list)

    def single_point_of_failure_count(self) -> int:
        return sum(1 for v in self.vectors if v.status == "single-point-of-failure")

    def gap_count(self) -> int:
        return sum(1 for v in self.vectors if v.status == "gap")

    def governance_gap_count(self) -> int:
        return sum(1 for v in self.vectors if v.status == "governance-gap")

    def summary(self) -> str:
        lines: list[str] = [
            "=" * 64,
            f"  EXPOSURE MAP — Deployment type: {self.deployment_type}",
            "=" * 64,
        ]
        for vs in self.vectors:
            status_tag = {
                "covered": "[OK  ]",
                "gap": "[GAP ]",
                "single-point-of-failure": "[SPOF]",
                "governance-gap": "[GOV ]",
            }.get(vs.status, "[?   ]")
            owner_str = f"  owner: {vs.owner}" if vs.owner else "  owner: UNASSIGNED"
            lines.append(f"  {status_tag} {vs.vector_key:<30}{owner_str}")
            if vs.gap_reason:
                lines.append(f"           -> {vs.gap_reason}")
        lines.append("-" * 64)
        lines.append(
            f"  SPOFs: {self.single_point_of_failure_count()} | "
            f"Gaps: {self.gap_count()} | "
            f"Governance gaps: {self.governance_gap_count()}"
        )
        lines.append("=" * 64)
        return "\n".join(lines)


def generate_exposure_map(
    deployment_type: DeploymentType,
    team_roles: "TeamRoles",
    pii_in_context: bool = False,
    uses_rag: bool = False,
    has_agent: bool = False,
) -> ExposureMap:
    """
    Generate a structured exposure map for an LLM deployment.

    Infers coverage status from the deployment configuration and team roster.
    Flags gaps, single-points-of-failure, and governance gaps automatically.

    Parameters
    ----------
    deployment_type:
        "chat" | "rag" | "agent" | "api"
    team_roles:
        TeamRoles instance with assigned role names.
    pii_in_context:
        True if user PII can appear in model inputs or outputs.
    uses_rag:
        True if the system retrieves documents into context.
    has_agent:
        True if the system performs multi-step tool-calling.

    Returns
    -------
    ExposureMap with per-vector status and a printable summary.
    """
    vectors: list[ExposureVectorStatus] = []

    # --- Hallucination containment ---
    if team_roles.ml_engineer is None:
        status: CoverageStatus = "gap"
        reason = "No ML engineer assigned. Hallucination evaluation pipeline unowned."
    else:
        status = "covered"
        reason = ""
    vectors.append(ExposureVectorStatus(
        vector_key="hallucination_containment",
        description=VECTOR_DESCRIPTIONS["hallucination_containment"],
        status=status,
        owner=team_roles.ml_engineer,
        gap_reason=reason,
    ))

    # --- Adversarial hardening ---
    if team_roles.security_engineer is None:
        status = "gap"
        reason = "No security engineer assigned. Red-teaming and injection defense unowned."
    else:
        status = "covered"
        reason = ""
    vectors.append(ExposureVectorStatus(
        vector_key="adversarial_hardening",
        description=VECTOR_DESCRIPTIONS["adversarial_hardening"],
        status=status,
        owner=team_roles.security_engineer,
        gap_reason=reason,
    ))

    # --- Agentic safety ---
    if has_agent or deployment_type == "agent":
        if team_roles.platform_engineer is None:
            status = "gap"
            reason = "Agent deployment with no platform engineer. Execution-layer scope enforcement unowned."
        else:
            status = "covered"
            reason = ""
    else:
        status = "covered"
        reason = ""
    vectors.append(ExposureVectorStatus(
        vector_key="agentic_safety",
        description=VECTOR_DESCRIPTIONS["agentic_safety"],
        status=status,
        owner=team_roles.platform_engineer,
        gap_reason=reason,
    ))

    # --- Data leakage prevention ---
    if pii_in_context or uses_rag or deployment_type == "rag":
        if team_roles.data_engineer is None:
            status = "gap"
            reason = "PII in context or RAG in use but no data engineer assigned."
        elif team_roles.ml_engineer and team_roles.security_engineer:
            # Both ML and security share output filtering — potential governance gap
            status = "governance-gap"
            reason = (
                f"Both '{team_roles.ml_engineer}' (ML) and "
                f"'{team_roles.security_engineer}' (Security) share output filtering "
                "without a documented decision protocol."
            )
        else:
            status = "covered"
            reason = ""
    else:
        status = "covered"
        reason = ""
    vectors.append(ExposureVectorStatus(
        vector_key="data_leakage_prevention",
        description=VECTOR_DESCRIPTIONS["data_leakage_prevention"],
        status=status,
        owner=team_roles.data_engineer,
        gap_reason=reason,
    ))

    # --- Compliance readiness ---
    if team_roles.compliance_lead is None:
        status = "gap"
        reason = "No compliance lead assigned. Annex IV artifact production unowned."
    elif team_roles.platform_engineer is None:
        status = "single-point-of-failure"
        reason = (
            f"Compliance requires CI/CD artifacts, but platform engineer is unassigned. "
            f"'{team_roles.compliance_lead}' is a single point of failure."
        )
    else:
        status = "covered"
        reason = ""
    vectors.append(ExposureVectorStatus(
        vector_key="compliance_readiness",
        description=VECTOR_DESCRIPTIONS["compliance_readiness"],
        status=status,
        owner=team_roles.compliance_lead,
        gap_reason=reason,
    ))

    return ExposureMap(
        deployment_type=deployment_type,
        team_roles=team_roles,
        vectors=vectors,
    )


# ---------------------------------------------------------------------------
# Listing 1.4: HardeningReadinessReport — versioned machine-readable report
# Requirements: dataclasses (stdlib), json (stdlib), datetime (stdlib)
# ---------------------------------------------------------------------------

import json as _json
import os as _os
from datetime import datetime as _dt, timezone as _tz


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
        """Score as a percentage of the maximum."""
        return round(self.score / self.max_score * 100, 1) if self.max_score else 0.0


@dataclass
class HardeningReadinessReport:
    """Versioned, machine-readable readiness report. save() writes to
    hardening-report-<deployment-id>-<date>.json rather than overwriting the
    prior run, so the file history is itself the audit trail. A later run on
    the same date gets a -2, -3, ... suffix.

    Usage
    -----
    >>> report = HardeningReport.score_from_dict({"HC1": True, "HC2": False})
    >>> readiness = HardeningReadinessReport.from_report(
    ...     report,
    ...     deployment_id="customer-rag-chatbot-prod-v2",
    ... )
    >>> readiness.save("/tmp/")
    """

    deployment_id: str
    assessor: str
    assessment_timestamp: str = field(
        default_factory=lambda: _dt.now(_tz.utc).isoformat()
    )
    total_score: int = 0
    max_score: int = 25
    exposure_tier: str = "CRITICAL"      # "CRITICAL" | "PARTIAL" | "DEFENSIBLE"
    vectors: list[VectorResult] = field(default_factory=list)
    recommended_chapters: list[str] = field(default_factory=list)
    answers: dict[str, bool] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_report(
        cls,
        report: "HardeningReport",
        deployment_id: str,
    ) -> "HardeningReadinessReport":
        """
        Build a HardeningReadinessReport directly from a completed HardeningReport.

        Consumes the HardeningReport's own vector_results() and exposure_tier
        (Listing 1.3) rather than re-deriving a second, parallel classification
        from the raw answers dict — the two reports must always agree, since
        this one is built from the other's own output, not a fresh computation.

        Parameters
        ----------
        report:
            A HardeningReport instance with all 25 questions answered.
        deployment_id:
            Human-readable identifier for the deployment, e.g.
            "customer-rag-chatbot-prod-v2".
        """
        vectors = [
            VectorResult(
                vector_key=v["key"],
                label=v["label"],
                score=v["score"],
                max_score=v["max_score"],
                chapter_reference=v["chapter_reference"],
                gaps=v["gaps"],
            )
            for v in report.vector_results()
        ]

        recommended = [v.chapter_reference for v in vectors if v.score < 3]

        return cls(
            deployment_id=deployment_id,
            assessor=report.assessor,
            total_score=report.total_score,
            max_score=report.max_score,
            exposure_tier=report.exposure_tier.name,
            vectors=vectors,
            recommended_chapters=recommended,
            answers=dict(report.answers),
        )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Serialize to a JSON-safe dictionary."""
        return {
            "deployment_id": self.deployment_id,
            "assessor": self.assessor,
            "assessment_timestamp": self.assessment_timestamp,
            "total_score": self.total_score,
            "max_score": self.max_score,
            "score_pct": round(self.total_score / self.max_score * 100, 1),
            "exposure_tier": self.exposure_tier,
            "vectors": [
                {
                    "vector_key": v.vector_key,
                    "label": v.label,
                    "score": v.score,
                    "max_score": v.max_score,
                    "score_pct": v.score_pct,
                    "chapter_reference": v.chapter_reference,
                    "gaps": v.gaps,
                }
                for v in self.vectors
            ],
            "recommended_chapters": self.recommended_chapters,
            "answers": self.answers,
        }

    def save(self, output_dir: str = ".") -> str:
        """
        Save the report to a versioned JSON file.

        Filename format: hardening-report-{deployment_id}-{date}.json, with a
        -2, -3, ... suffix if that name exists. Never overwrites.
        Returns the full file path.
        """
        date_str = self.assessment_timestamp[:10]  # YYYY-MM-DD
        slug = self.deployment_id.lower().replace(" ", "-").replace("/", "-")
        stem = f"hardening-report-{slug}-{date_str}"
        path = _os.path.join(output_dir, f"{stem}.json")
        run = 1
        while True:
            try:
                with open(path, "x", encoding="utf-8") as fh:
                    _json.dump(self.to_dict(), fh, indent=2)
                break
            except FileExistsError:
                run += 1
                path = _os.path.join(output_dir, f"{stem}-{run}.json")
        print(f"[HardeningReadinessReport] Saved to: {path}")
        return path


if __name__ == "__main__":
    main()
