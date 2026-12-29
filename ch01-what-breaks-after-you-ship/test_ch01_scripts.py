"""Regression and smoke test suite for Chapter 1 companion code (ch01_scripts.py).

Compatible with both `pytest -v test_ch01_scripts.py` and stdlib
`python -m unittest -v test_ch01_scripts.py`. Covers Listings 1.1 through 1.4,
every reviewer-flagged bug, fail-closed edge cases, rate-limit batching,
lockfile pip-audit KEV cross-referencing, exposure map rules, scorecard bands,
immutable report versioning, and CLI exit codes.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from typing import Any
import unittest
from unittest.mock import patch

import ch01_scripts as ch1


class FakeResponse:
    def __init__(self, payload: Any, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> Any:
        return self._payload


class FakeSession:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def get(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 20.0,
    ) -> FakeResponse:
        self.calls.append(
            {"url": url, "params": params, "headers": headers, "timeout": timeout}
        )
        return self._handler(url, params, headers, len(self.calls))


def _kev_payload(*cve_ids: str) -> dict[str, Any]:
    return {"vulnerabilities": [{"cveID": cid} for cid in cve_ids]}


def _nvd_payload(entries: list[tuple[str, float | None, str]]) -> dict[str, Any]:
    vulns = []
    for cve_id, score, severity in entries:
        metrics: dict[str, Any] = {}
        if score is not None:
            metrics["cvssMetricV31"] = [
                {"cvssData": {"baseScore": score, "baseSeverity": severity}}
            ]
        vulns.append(
            {
                "cve": {
                    "id": cve_id,
                    "published": "2025-06-11T00:00:00.000",
                    "descriptions": [{"lang": "en", "value": f"Details for {cve_id}"}],
                    "metrics": metrics,
                }
            }
        )
    return {"totalResults": len(vulns), "vulnerabilities": vulns}


class TestChapter01Scripts(unittest.TestCase):
    # --- Listing 1.1: CVE / KEV Scanner ---

    def test_scan_llm_stack_fails_closed_when_requests_missing(self) -> None:
        with patch.object(ch1, "_REQUESTS_AVAILABLE", False):
            with self.assertRaisesRegex(ImportError, "requests"):
                ch1.scan_llm_stack(["langchain"])

    def test_scan_llm_stack_rejects_empty_library_list(self) -> None:
        with patch.object(ch1, "_REQUESTS_AVAILABLE", True):
            with self.assertRaisesRegex(ValueError, "at least one"):
                ch1.scan_llm_stack([])

    def test_scan_llm_stack_sorts_kev_ahead_of_higher_cvss(self) -> None:
        def handler(url, params, headers, _call_idx):
            if url == ch1.CISA_KEV_URL:
                return FakeResponse(_kev_payload("CVE-2025-11111"))
            return FakeResponse(
                _nvd_payload(
                    [
                        ("CVE-2025-99999", 9.8, "CRITICAL"),
                        ("CVE-2025-11111", 7.2, "HIGH"),
                    ]
                )
            )

        findings = ch1.scan_llm_stack(
            ["langchain"], session=FakeSession(handler), sleep_fn=lambda _: None
        )
        self.assertEqual([f.cve_id for f in findings], ["CVE-2025-11111", "CVE-2025-99999"])
        self.assertTrue(findings[0].is_kev)
        self.assertFalse(findings[1].is_kev)

    def test_scan_llm_stack_respects_5_vs_50_rate_limit_windows(self) -> None:
        sleeps_no_key: list[float] = []
        sleeps_with_key: list[float] = []

        def handler(url, params, headers, _call_idx):
            if url == ch1.CISA_KEV_URL:
                return FakeResponse(_kev_payload())
            return FakeResponse(_nvd_payload([]))

        libs = [f"pkg-{i}" for i in range(6)]
        ch1.scan_llm_stack(
            libs, api_key=None, session=FakeSession(handler), sleep_fn=sleeps_no_key.append
        )
        self.assertEqual(sleeps_no_key, [ch1.NVD_WINDOW_SECONDS])

        session_key = FakeSession(handler)
        ch1.scan_llm_stack(
            libs, api_key="test-key", session=session_key, sleep_fn=sleeps_with_key.append
        )
        self.assertEqual(sleeps_with_key, [])
        nvd_calls = [c for c in session_key.calls if c["url"] == ch1.NVD_BASE]
        self.assertTrue(all(c["headers"] == {"apiKey": "test-key"} for c in nvd_calls))

    def test_scan_llm_stack_fails_closed_on_upstream_http_error(self) -> None:
        def handler(url, params, headers, _call_idx):
            if url == ch1.CISA_KEV_URL:
                return FakeResponse(_kev_payload())
            return FakeResponse({}, status_code=503)

        with self.assertRaisesRegex(RuntimeError, "failed after 2 attempts"):
            ch1.scan_llm_stack(
                ["openai"],
                session=FakeSession(handler),
                sleep_fn=lambda _: None,
                max_retries=2,
            )

    def test_parse_requirements_ignores_comments_flags_and_deduplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            req = Path(tmp) / "requirements.txt"
            req.write_text(
                "# Core stack\n"
                "-r base.txt\n"
                "requests>=2.33.0,<3.0\n"
                "openai[datalib]==1.66.0 ; python_version >= '3.10'\n"
                "REQUESTS==2.34.0  # duplicate\n",
                encoding="utf-8",
            )
            self.assertEqual(ch1.parse_requirements(req), ["requests", "openai"])

    def test_scan_pip_audit_report_matches_exact_versions_and_kev_aliases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audit_file = Path(tmp) / "pip-audit.json"
            audit_file.write_text(
                json.dumps(
                    {
                        "dependencies": [
                            {
                                "name": "langchain-core",
                                "version": "0.2.10",
                                "vulns": [
                                    {
                                        "id": "GHSA-aaaa-bbbb-cccc",
                                        "aliases": ["CVE-2025-32711"],
                                        "description": "Active exploit alias",
                                    }
                                ],
                            },
                            {
                                "name": "pyyaml",
                                "version": "6.0.1",
                                "vulns": [
                                    {
                                        "id": "PYSEC-2025-999",
                                        "aliases": [],
                                        "description": "Non-KEV PyPA advisory",
                                    }
                                ],
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            findings = ch1.scan_pip_audit_report(audit_file, kev_ids={"CVE-2025-32711"})
            self.assertEqual(len(findings), 2)
            self.assertEqual(findings[0].cve_id, "CVE-2025-32711")
            self.assertEqual(findings[0].library, "langchain-core==0.2.10")
            self.assertTrue(findings[0].is_kev)
            self.assertEqual(findings[1].cve_id, "PYSEC-2025-999")
            self.assertFalse(findings[1].is_kev)

    # --- Listing 1.2: Exposure Map ---

    def test_exposure_map_rejects_invalid_deployment_type(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported deployment_type"):
            ch1.generate_exposure_map("batch", ch1.TeamRoles())  # type: ignore[arg-type]

    def test_exposure_map_detects_pii_gap_governance_gap_and_spof(self) -> None:
        roles = ch1.TeamRoles(
            ml_engineer="Ana",
            security_engineer="Ben",
            data_engineer="Chen",
        )
        emap = ch1.generate_exposure_map("rag", roles, pii_in_context=True)
        by_key = {v.vector_key: v.status for v in emap.vectors}
        self.assertEqual(by_key["hallucination_containment"], "covered")
        self.assertEqual(by_key["adversarial_hardening"], "governance-gap")
        self.assertEqual(by_key["data_leakage_prevention"], "covered")
        self.assertEqual(by_key["compliance_readiness"], "gap")
        self.assertIn("agentic_safety", emap.out_of_scope_vectors)

        emap_pii = ch1.generate_exposure_map(
            "chat",
            ch1.TeamRoles(
                ml_engineer="Ana", security_engineer="Ben", compliance_lead="Dana"
            ),
            pii_in_context=True,
        )
        by_key_pii = {v.vector_key: v.status for v in emap_pii.vectors}
        self.assertEqual(by_key_pii["data_leakage_prevention"], "gap")
        self.assertEqual(by_key_pii["compliance_readiness"], "single-point-of-failure")

    # --- Listing 1.3: Scorecard ---

    def test_scorecard_bands_and_unknown_vectors_score_zero(self) -> None:
        self.assertEqual(len(ch1.VECTOR_QUESTIONS), 5)
        self.assertTrue(all(len(qs) == 5 for qs in ch1.VECTOR_QUESTIONS.values()))
        self.assertTrue(all(len(ch1._RATIONALE[k]) == 5 for k in ch1.VECTOR_QUESTIONS))
        self.assertIn("2-, 10-, or 15-day", ch1._RATIONALE["compliance_readiness"][2])

        empty_report = ch1.HardeningReport.score_from_dict({})
        self.assertEqual(empty_report.total_score, 0)
        self.assertEqual(empty_report.max_score, 25)
        self.assertEqual(empty_report.exposure, ch1.Exposure.CRITICAL)
        self.assertEqual(sum(len(g) for g in empty_report.gaps.values()), 25)

        self.assertEqual(ch1.classify_exposure(10), ch1.Exposure.CRITICAL)
        self.assertEqual(ch1.classify_exposure(11), ch1.Exposure.PARTIAL)
        self.assertEqual(ch1.classify_exposure(18), ch1.Exposure.PARTIAL)
        self.assertEqual(ch1.classify_exposure(19), ch1.Exposure.DEFENSIBLE)

        with self.assertRaisesRegex(ValueError, "Unknown scorecard vector"):
            ch1.HardeningReport.score_from_dict({"bogus": [True] * 5})
        with self.assertRaisesRegex(ValueError, "expects 5 answers"):
            ch1.HardeningReport.score_from_dict({"agentic_safety": [True, False]})

    def test_scorecard_interactive_prints_rationale_on_no(self) -> None:
        printed: list[str] = []
        replies = iter(["y"] * 24 + ["n"])
        report = ch1.HardeningReport.run_interactive(
            input_fn=lambda _prompt: next(replies),
            output_fn=printed.append,
        )
        self.assertEqual(report.total_score, 24)
        self.assertEqual(report.exposure, ch1.Exposure.DEFENSIBLE)
        self.assertTrue(any("Why it matters:" in line for line in printed))

    # --- Listing 1.4: Immutable Readiness Report & CLI ---

    def test_readiness_report_non_overwriting_save_and_recommendations(self) -> None:
        answers = {
            "hallucination_containment": [True, True, True, True, False],
            "adversarial_hardening": [True, True, False, False, False],
            "agentic_safety": [False, False, False, False, False],
            "data_leakage_prevention": [True, True, True, True, True],
            "compliance_readiness": [True, True, True, False, False],
        }
        scorecard = ch1.HardeningReport.score_from_dict(answers)
        self.assertEqual(scorecard.total_score, 14)
        self.assertEqual(scorecard.exposure, ch1.Exposure.PARTIAL)

        report = ch1.HardeningReadinessReport.from_scorecard(
            "support-bot-prod",
            scorecard,
            generated_at="2026-12-29T00:00:00+00:00",
        )
        self.assertEqual(report.recommended_chapters, ["Chapters 4, 6", "Chapter 7"])

        with tempfile.TemporaryDirectory() as tmp:
            p1 = report.save(tmp)
            p2 = report.save(tmp)
            p3 = report.save(tmp)
            self.assertEqual(p1.name, "hardening-report-support-bot-prod-2026-12-29.json")
            self.assertEqual(p2.name, "hardening-report-support-bot-prod-2026-12-29-2.json")
            self.assertEqual(p3.name, "hardening-report-support-bot-prod-2026-12-29-3.json")

            loaded = json.loads(p1.read_text(encoding="utf-8"))
            self.assertEqual(loaded["total_score"], 14)
            self.assertEqual(loaded["exposure"], "Partial hardening")
            self.assertEqual(loaded["vectors"][0]["score_pct"], 80.0)

    def test_readiness_report_rejects_path_traversal_deployment_id(self) -> None:
        scorecard = ch1.HardeningReport.score_from_dict({})
        with self.assertRaisesRegex(ValueError, "Invalid deployment_id"):
            ch1.HardeningReadinessReport.from_scorecard("../escape", scorecard)

    def test_cli_readiness_report_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ans_crit = tmp_path / "crit.json"
            ans_crit.write_text(json.dumps({}), encoding="utf-8")
            self.assertEqual(
                ch1.main(
                    [
                        "--readiness-report",
                        "billing-bot",
                        "--answers",
                        str(ans_crit),
                        "--output-dir",
                        str(tmp_path / "out"),
                    ]
                ),
                1,
            )

            ans_ok = tmp_path / "ok.json"
            ans_ok.write_text(
                json.dumps({k: [True] * 5 for k in ch1.VECTOR_QUESTIONS}),
                encoding="utf-8",
            )
            self.assertEqual(
                ch1.main(
                    [
                        "--readiness-report",
                        "billing-bot",
                        "--answers",
                        str(ans_ok),
                        "--output-dir",
                        str(tmp_path / "out"),
                    ]
                ),
                0,
            )

    def test_cli_scan_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            req = Path(tmp) / "requirements.txt"
            req.write_text("langchain==0.3.27\n", encoding="utf-8")

            with patch.object(
                ch1,
                "scan_llm_stack",
                return_value=[
                    ch1.CVEFinding(
                        "langchain", "CVE-2025-11111", True, "desc", 9.0, "CRITICAL", "2025-01-01"
                    )
                ],
            ):
                self.assertEqual(ch1.main(["--scan", str(req)]), 1)

            with patch.object(
                ch1,
                "scan_llm_stack",
                return_value=[
                    ch1.CVEFinding(
                        "langchain", "CVE-2025-22222", False, "desc", 5.0, "MEDIUM", "2025-01-01"
                    )
                ],
            ):
                self.assertEqual(ch1.main(["--scan", str(req)]), 0)

            with patch.object(
                ch1, "scan_llm_stack", side_effect=RuntimeError("NVD unreachable")
            ):
                self.assertEqual(ch1.main(["--scan", str(req)]), 2)


if __name__ == "__main__":
    unittest.main()
