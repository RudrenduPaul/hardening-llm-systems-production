> **Living document**: This file is updated as libraries and regulations evolve. Last updated: 2026-12-27.

# Appendix B: Regulatory Cross-Reference: EU AI Act, NIST AI 600-1, NIST AI 100-2, and ISO/IEC 42001

This appendix is your side-by-side mapping of four regulatory and standards frameworks, organized for engineers preparing for audits or regulatory inquiries. Use the tables and checklists here alongside Chapter 10 to determine which engineering artifacts satisfy which obligations across each framework. This appendix doesn't provide legal advice; interpretation of regulatory obligations belongs to legal counsel.

---

## B.1 How to use this appendix

The four frameworks covered here address overlapping but distinct concerns:

- **EU AI Act (Regulation 2024/1689)**: Binding EU law covering AI systems placed on the EU market or used by EU subjects. Requires conformity assessments, technical documentation (Annex IV), post-market monitoring, and incident reporting for high-risk systems. Penalties up to 35 million euros or 7% of global annual turnover.

- **NIST AI 600-1 (GenAI Profile)**: US voluntary framework with 400+ mitigation actions organized across 12 risk categories specific to generative AI systems. Widely used as a baseline for enterprise risk management and referenced in US federal AI governance guidance.

- **NIST AI 100-2 E2025 (Adversarial ML taxonomy)**: Technical taxonomy of attack types against AI systems, with mitigation guidance. Updated in 2025 to include GenAI-specific attack patterns (prompt injection, RAG poisoning, chain-of-thought manipulation).

- **ISO/IEC 42001**: International standard for AI management systems. Provides a process framework analogous to ISO 27001 for information security. Organizations can certify against it.

The cross-reference tables below show which framework elements share the same engineering artifact. Build the artifact once; reference it in all applicable frameworks.

---

## B.2 EU AI Act Annex III, High-risk system classification decision tree

Before producing Annex IV documentation, determine whether your system qualifies as high-risk under Annex III ([EU AI Act Annex III](https://artificialintelligenceact.eu/annex/3/)). High-risk obligations (conformity assessment, Annex IV documentation, post-market monitoring) apply only to high-risk systems.

**Step 1: Is your system a GPAI model?**
General-purpose AI models (foundation models) have separate obligations under EU AI Act Chapter V (Articles 51-56). If yes, the GPAI obligations apply regardless of Annex III classification.

**Step 2: Does your system fall into an Annex III category?**

| Annex III Category | Examples | Engineering implication |
|-------------------|----------|------------------------|
| Biometric identification and categorization | Facial recognition, emotion recognition | Full conformity assessment required |
| Critical infrastructure management | Power grid, water, transport AI | Full conformity assessment required |
| Education and vocational training | Student assessment, admission screening | Conformity assessment required |
| Employment and worker management | CV screening, performance monitoring | Conformity assessment required |
| Access to essential services | Credit scoring, insurance underwriting, social benefits eligibility | Conformity assessment required |
| Law enforcement | Predictive policing, evidence assessment | Conformity assessment + specific restrictions |
| Migration and border control | Asylum processing, visa assessment | Conformity assessment required |
| Administration of justice | Legal decision support | Conformity assessment required |

**Step 3: Does an exemption apply?**
AI systems used exclusively for research and development, narrow procedural tasks with human oversight, or spam detection may qualify for reduced obligations. Consult legal counsel.

**Step 4: Is your system excluded from high-risk classification?**
Annex III systems that don't pose significant risk to health, safety, or fundamental rights may be excluded: narrow scope, an AI that is a minor component, or a human making the final decision can each support an exclusion argument. The burden of demonstrating exclusion sits with the operator.

---

## B.3 EU AI Act Annex IV, Technical documentation checklist

The following checklist maps each Annex IV requirement to the engineering artifact that satisfies it. Items marked with the chapter reference indicate where in this book to find the implementation.

| Annex IV Requirement | Engineering Artifact | Chapter | Status |
|----------------------|---------------------|---------|--------|
| 1.1 General description of the AI system | System architecture diagram + model card | Ch 10 | |
| 1.2 Intended purpose and use cases | Use case specification document | Ch 10 | |
| 1.3 Version and change log | Git-tagged release notes, prompt template version log | Ch 10 | |
| 2.1 System components and interactions | Component diagram, API documentation | Ch 10 | |
| 2.2 Training data description | Data sheet (provenance, preprocessing, known biases) | Ch 10 | |
| 2.3 Development methodologies | MLOps documentation, evaluation methodology | Ch 10 | |
| 3.1 Monitoring and control measures | Observability dashboard config, alert thresholds | Ch 10, 11 | |
| 3.2 Human oversight mechanisms | Human-in-the-loop documentation (for agents: approval queue config) | Ch 7, 10 | |
| 3.3 Input data specifications | Input validation schema, PII handling policy | Ch 8 | |
| 4.1 Risk management documentation | Risk assessment, red-team report, bias assessment | Ch 6, 9, 10 | |
| 4.2 Robustness and cybersecurity measures | Injection defense architecture, adversarial test results | Ch 4, 6 | |
| 5.1 Lifecycle change documentation | Change log with dates, versions, approvals | Ch 10 | |
| 6.1 Conformity assessment results | Self-assessment checklist or third-party audit report | Ch 10 | |

Completeness target: 100% of required fields before production deployment of a high-risk system.

---

## B.4 NIST AI 600-1 risk category to EU AI Act article mapping

| NIST AI 600-1 Risk Category | EU AI Act Obligation | EU AI Act Article |
|----------------------------|---------------------|-------------------|
| CBRN Content (harmful content generation) | Prohibited AI practice prohibition | Article 5 |
| Confabulation (hallucination) | Accuracy and robustness requirements | Article 15 |
| Data Privacy (PII, memorization) | Data governance and management | Article 10 |
| Harmful Bias | Non-discrimination, fundamental rights | Articles 9, 10 |
| Data Disclosure (system prompt, training data) | Security requirements, information to users | Articles 13, 15 |
| Human-AI Configuration | Human oversight requirements | Article 14 |
| Information Security (adversarial attacks) | Cybersecurity and robustness | Article 15 |
| Intellectual Property | Transparency about training data | Article 53 (GPAI) |
| Obscene/Harmful Content | Prohibited practices, operator obligations | Articles 5, 26 |
| Operational Risk | Post-market monitoring, incident reporting | Articles 72, 73 |
| Value Chain (supply chain) | Provider obligations, transparency | Articles 25, 53 |
| Environmental Risk | Transparency about energy use | Article 53 (GPAI) |

---

## B.5 NIST AI 100-2 E2025 adversarial taxonomy to OWASP LLM Top 10 mapping

NIST AI 100-2 E2025 provides a taxonomy of adversarial attacks against AI/ML systems, updated in 2025 to include GenAI-specific patterns ([NIST AI 100-2 E2025](https://csrc.nist.gov/pubs/ai/100/2/e2025/final)). The following table maps the AI 100-2 attack classes to their OWASP LLM counterparts.

| NIST AI 100-2 Attack Class | OWASP LLM Top 10 Equivalent | This Book |
|---------------------------|----------------------------|-----------|
| Evasion attacks (adversarial inputs) | LLM01 Prompt Injection, LLM09 Misinformation | Ch 4, 6 |
| Poisoning attacks (training data) | LLM04 Data and Model Poisoning | Ch 5, 6 |
| Privacy attacks (membership inference, extraction) | LLM02 Sensitive Information Disclosure | Ch 9 |
| Abuse attacks (misuse of legitimate capabilities) | LLM06 Excessive Agency, LLM10 Unbounded Consumption | Ch 7, 11 |
| Prompt injection (GenAI-specific) | LLM01 Prompt Injection | Ch 4 |
| Clean-label poisoning (GenAI-specific) | LLM04 Data and Model Poisoning | Ch 5, 6 |
| RAG-specific attacks (GenAI-specific) | LLM08 Vector and Embedding Weaknesses | Ch 5 |

The OWASP identifiers in this table are the 2025 edition. Section B.8 maps them to the 2026 edition.

---

## B.6 ISO/IEC 42001 controls to engineering artifact mapping

ISO/IEC 42001 specifies requirements for AI management systems, the organizational processes, policies, and controls that govern how AI systems are developed, deployed, and monitored ([ISO](https://www.iso.org/standard/42001)).

The following table maps ISO 42001 clause requirements to the engineering artifacts in this book that provide evidence of compliance.

| ISO 42001 Clause | Requirement Summary | Engineering Artifact |
|-----------------|--------------------|--------------------|
| 4.1 Understanding the organization | Document AI context and stakeholder needs | System architecture + use case specification |
| 4.2 Understanding stakeholder needs | Identify interested parties and their requirements | Risk register, stakeholder impact assessment |
| 5.2 AI policy | Establish and communicate AI policy | AI governance policy document (not covered in this book, organizational) |
| 6.1 Risk and opportunity assessment | Identify and assess AI-specific risks | Risk assessment document, red-team report |
| 7.5 Documented information | Maintain required documentation | Annex IV package, evaluation results |
| 8.4 AI system impact assessment | Assess impacts before deployment | Bias assessment, PII impact assessment |
| 9.1 Monitoring and measurement | Establish AI performance monitoring | Observability dashboards, hallucination rate tracking |
| 10.1 Continual improvement | Process for improving AI systems | Incident post-mortems, bias trend analysis |

---

## B.7 Full cross-reference index

The following index maps each major engineering artifact in this book to the regulatory frameworks it addresses. Use this index when assembling compliance packages to identify which artifacts to include.

| Engineering Artifact | EU AI Act | NIST AI 600-1 | NIST AI 100-2 | ISO 42001 |
|---------------------|-----------|----------------|----------------|-----------|
| System architecture diagram | Annex IV 1.1 | Operational Risk | -- | 7.5 |
| Model card | Annex IV 1.2, 2.2 | Confabulation | -- | 7.5 |
| Hallucination rate CI gate | Article 15 | Confabulation | -- | 9.1 |
| Red-team report | Articles 9, 15 | Information Security | Evasion, Abuse | 6.1, 8.4 |
| Bias assessment | Articles 9, 10 | Harmful Bias | -- | 8.4 |
| PII detection pipeline | Article 10, 13 | Data Privacy | Privacy attacks | 8.4 |
| Memorization probe results | Article 10 | Data Privacy | Privacy attacks | 8.4 |
| Incident post-mortem | Article 73 | Operational Risk | -- | 10.1 |
| Post-market monitoring report | Article 72 | Operational Risk | -- | 9.1 |
| Audit log (tamper-evident) | Article 73 | Data Disclosure | -- | 7.5, 9.1 |
| Annex IV package | Annex IV | All categories | -- | 7.5 |
| Agent scope test results | Article 14, 15 | Human-AI Config, Value Chain | Evasion | 8.4 |
| MCP tool allowlist | Article 15, 26 | Value Chain | Abuse | 6.1 |
| Output provenance records | Article 13, 73 | Data Disclosure | -- | 7.5 |

---

## B.8 OWASP Top 10 for LLM Applications: 2025 to 2026 crosswalk

OWASP now republishes its LLM Top 10 every year, so an identifier alone goes stale. This book names each risk first and writes the edition after the identifier (for example LLM05:2025). The table maps the 2025 identifiers used throughout the book to the 2026 edition ([OWASP Top 10 for LLM Applications 2026](https://genai.owasp.org/top-10-for-llm-applications-2026/)). The companion repository keeps this table current.

| Risk name used in this book | 2025 identifier | 2026 identifier | Note |
|---|---|---|---|
| Prompt Injection | LLM01:2025 | LLM01:2026 | Same number |
| Sensitive Information Disclosure | LLM02:2025 | LLM02:2026 | Same number |
| Supply Chain | LLM03:2025 | LLM04:2026 | Renumbered |
| Data and Model Poisoning | LLM04:2025 | LLM05:2026 | Renumbered |
| Improper Output Handling | LLM05:2025 | LLM10:2026 | Renumbered |
| Excessive Agency | LLM06:2025 | LLM03:2026 | Renumbered |
| System Prompt Leakage | LLM07:2025 | LLM08:2026 Hidden Context Exposure | Renamed and broadened to cover inferring or reconstructing hidden context, not only the system prompt |
| Vector and Embedding Weaknesses | LLM08:2025 | LLM09:2026 | Renumbered |
| Misinformation | LLM09:2025 | LLM07:2026 | Renumbered |
| Unbounded Consumption | LLM10:2025 | LLM06:2026 | Renumbered |

The book's chapters cite the 2025 identifiers. When you read a 2026 report, look up the risk name here first and the number second.

---

## References

European Parliament and Council of the European Union. (2024). *Regulation (EU) 2024/1689: Artificial Intelligence Act.* https://eur-lex.europa.eu/eli/reg/2024/1689

European Parliament and Council of the European Union. (2024). *EU AI Act implementation timeline.* https://artificialintelligenceact.eu/implementation-timeline/

European Parliament and Council of the European Union. (2024). *EU AI Act Annex III.* https://artificialintelligenceact.eu/annex/3/

European Parliament and Council of the European Union. (2024). *EU AI Act Annex IV.* https://artificialintelligenceact.eu/annex/4/

National Institute of Standards and Technology. (2024). *Artificial intelligence risk management framework: Generative artificial intelligence profile* (NIST AI 600-1). https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence

National Institute of Standards and Technology. (2025). *Adversarial machine learning: A taxonomy and terminology of attacks and mitigations* (NIST AI 100-2 E2025). https://csrc.nist.gov/pubs/ai/100/2/e2025/final

International Organization for Standardization. (2023). *ISO/IEC 42001: Artificial intelligence, Management system.* https://www.iso.org/standard/42001

Morris, J. X., Kuleshov, V., Shmatikov, V., and Rush, A. M. (2023). *Text embeddings reveal (almost) as much as text.* Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, 12448-12460. https://aclanthology.org/2023.emnlp-main.765/

### Agent security sources cited in Chapter 7

Simon Willison. (2025, June 16). *The lethal trifecta for AI agents: Private data, untrusted content, and external communication.* https://simonwillison.net/2025/Jun/16/the-lethal-trifecta

Simon Willison. (2025, November 2). *New prompt injection papers: Agents Rule of Two and The Attacker Moves Second.* https://simonwillison.net/2025/Nov/2/new-prompt-injection-papers

Meta. (2025, October 31). *Agents Rule of Two: A practical approach to AI agent security.* https://ai.meta.com/blog/practical-ai-agent-security

Beurer-Kellner, L., and Fischer, M. (2025, April 1). *MCP security notification: Tool poisoning attacks.* Invariant Labs. https://invariantlabs.ai/blog/mcp-security-notification-tool-poisoning-attacks

Koi Security. (2025, September). *[Report on the malicious postmark-mcp npm package].* https://www.koi.security/blog/postmark-mcp-npm-malicious-backdoor-email-theft (original page no longer online: as of December 2026 the link redirects through koi.ai to a Palo Alto Networks product page, https://www.paloaltonetworks.com/cortex/agentic-endpoint-security; archived copy: http://web.archive.org/web/20250929094654/https://www.koi.security/blog/postmark-mcp-npm-malicious-backdoor-email-theft)

OWASP Gen AI Security Project. (n.d.). *ASI03: Identity and privilege abuse.* https://genai.owasp.org/agentic-applications-2026/asi03-identity-and-privilege-abuse

OWASP Gen AI Security Project. (n.d.). *ASI06: Memory and context poisoning.* https://genai.owasp.org/agentic-applications-2026/asi06-memory-context-poisoning

OWASP Gen AI Security Project. (n.d.). *ASI09: Human-agent trust exploitation.* https://genai.owasp.org/agentic-applications-2026/asi09-human-agent-trust-exploitation

OWASP Gen AI Security Project. (2026, August 3). *OWASP GenAI LLM Top 10 2026.* https://genai.owasp.org/resource/owasp-genai-llm-top-10-2026

Jones, M., Nadalin, A., Campbell, B. (Ed.), Bradley, J., and Mortimore, C. (2020). *OAuth 2.0 token exchange* (RFC 8693). Internet Engineering Task Force. https://datatracker.ietf.org/doc/html/rfc8693

Model Context Protocol. (n.d.). *Security best practices.* https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/security_best_practices

Rehberger, J. (2024, September 20). *Spyware injection into your ChatGPT's long-term memory (SpAIware).* Embrace The Red. https://embracethered.com/blog/posts/2024/chatgpt-macos-app-persistent-data-exfiltration

Rehberger, J. (2025, February 10). *Hacking Gemini's memory with prompt injection and delayed tool invocation.* Embrace The Red. https://embracethered.com/blog/posts/2025/gemini-memory-persistence-prompt-injection

Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., and Liang, P. (2024). Lost in the middle: How language models use long contexts. *Transactions of the Association for Computational Linguistics, 12*, 157-173. https://aclanthology.org/2024.tacl-1.9

Hong, K., Troynikov, A., and Huber, J. (2025, July 14). *Context rot: How increasing input tokens impacts LLM performance.* Chroma. https://www.trychroma.com/research/context-rot

### Sources cited in Chapter 10

Garante per la protezione dei dati personali. (2024). *Decision on OpenAI's ChatGPT service (EUR 15 million fine and information campaign).* https://www.garanteprivacy.it/home/docweb/-/docweb-display/docweb/10085432

Tribunale di Roma. (2026, March 18). *Judgment no. 4153/2026 annulling the Garante's decision against OpenAI (one-stop-shop competence of the Irish Data Protection Commission; merits not decided).* Copy: https://dei.web.uniroma1.it/sites/default/files/allegati/2026-05/Trib_Roma_OpenAI_Garante_2026.pdf

European Commission. (2025). *General-Purpose AI Code of Practice*, including the Model Documentation Form supporting Article 53(1)(b). https://digital-strategy.ec.europa.eu/en/policies/contents-code-gpai

European Parliament and Council of the European Union. (2022). *Directive (EU) 2022/2555 (NIS2 Directive).* https://eur-lex.europa.eu/eli/dir/2022/2555/oj

European Parliament and Council of the European Union. (2022). *Regulation (EU) 2022/2554 (Digital Operational Resilience Act).* https://eur-lex.europa.eu/eli/reg/2022/2554/oj

European Parliament and Council of the European Union. (2024). *Regulation (EU) 2024/2847 (Cyber Resilience Act)*; reporting obligations apply from September 11, 2026. https://eur-lex.europa.eu/eli/reg/2024/2847/oj

Rundgren, A., Jordan, B., and Erdtman, S. (2020). *JSON Canonicalization Scheme (JCS)* (RFC 8785). https://www.rfc-editor.org/rfc/rfc8785

Adams, C., Cain, P., Pinkas, D., and Zuccherato, R. (2001). *Internet X.509 Public Key Infrastructure Time-Stamp Protocol (TSP)* (RFC 3161). https://www.rfc-editor.org/rfc/rfc3161

Coalition for Content Provenance and Authenticity. (n.d.). *C2PA technical specification.* https://spec.c2pa.org/

