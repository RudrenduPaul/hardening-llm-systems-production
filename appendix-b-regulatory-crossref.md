> **Living document**: This file is updated as libraries and regulations evolve. Last updated: 2026-12-28.

# Appendix B: Regulatory Cross-Reference: EU AI Act, NIST AI 600-1, NIST AI 100-2, and ISO/IEC 42001

This appendix is your side-by-side mapping of four regulatory and standards frameworks, organized for engineers preparing for audits or regulatory inquiries. Use the tables and checklists here alongside Chapter 10 to determine which engineering artifacts satisfy which obligations across each framework. This appendix doesn't provide legal advice; interpretation of regulatory obligations belongs to legal counsel.

---

## B.1 How to use this appendix

The four frameworks covered here address overlapping but distinct concerns:

- **EU AI Act (Regulation 2024/1689)**: Binding EU law covering AI systems placed on the EU market or used by EU subjects. Requires conformity assessments, technical documentation (Annex IV), post-market monitoring, and incident reporting for high-risk systems. Article 99 sets three fine ceilings, each the higher of a fixed sum or a share of worldwide annual turnover: 35 million euros or 7% for prohibited practices, 15 million euros or 3% for listed operator and transparency obligations, and 7.5 million euros or 1% for incorrect or misleading information supplied to authorities (the lower figure applies to SMEs and start-ups). Regulation (EU) 2026/1744 amended the application dates: high-risk obligations apply from December 2, 2027 for Annex III systems and from August 2, 2028 for Annex I systems.

- **NIST AI 600-1 (GenAI Profile)**: US voluntary framework with more than 200 suggested actions organized across 12 risk categories specific to generative AI systems. Widely used as a baseline for enterprise risk management and referenced in US federal AI governance guidance.

- **NIST AI 100-2 E2025 (Adversarial ML taxonomy)**: Technical taxonomy of attack types against AI systems, with mitigation guidance. Updated in 2025 to include GenAI-specific attack patterns (direct prompting, indirect prompt injection, RAG knowledge base poisoning, AI supply chain attacks).

- **ISO/IEC 42001**: International standard for AI management systems. Provides a process framework analogous to ISO 27001 for information security. Organizations can certify against it.

The cross-reference tables below show which framework elements share the same engineering artifact. Build the artifact once; reference it in all applicable frameworks.

---

## B.2 EU AI Act Annex III, High-risk system classification decision tree

Before producing Annex IV documentation, determine whether your system qualifies as high-risk under Annex III ([EU AI Act Annex III](https://artificialintelligenceact.eu/annex/3/)). High-risk obligations (conformity assessment, Annex IV documentation, post-market monitoring) apply only to high-risk systems.

**Step 1: Is your system a GPAI model?**
General-purpose AI models (foundation models) have separate obligations under EU AI Act Chapter V (Articles 51-56). If yes, the GPAI obligations apply regardless of Annex III classification.

**Step 2: Does your system fall into an Annex III category?**

| Annex III Category | Examples | Conformity assessment route (Article 43) |
|-------------------|----------|------------------------|
| 1. Biometrics | Remote biometric identification, biometric categorisation, emotion recognition (identity verification alone is excluded) | Internal control only where harmonised standards or common specifications are applied; otherwise a notified body |
| 2. Critical infrastructure | Safety components in critical digital infrastructure, road traffic, water, gas, heating, electricity | Internal control |
| 3. Education and vocational training | Admission, evaluation of learning outcomes, exam monitoring | Internal control |
| 4. Employment and workers' management | CV screening, task allocation, performance monitoring | Internal control |
| 5. Access to essential services | Creditworthiness (fraud detection excluded), life and health insurance pricing, public benefits eligibility, emergency call triage | Internal control |
| 6. Law enforcement | Evidence reliability assessment, risk of offending or re-offending | Internal control |
| 7. Migration, asylum, and border control | Asylum, visa, and residence application support, risk assessment | Internal control |
| 8. Administration of justice and democratic processes | Legal research support for judicial authorities, systems that influence election outcomes | Internal control |

A system that is also covered by product legislation in Annex I, Section A follows that legislation's assessment procedure.

**Step 3: Does the Article 6(3) derogation apply?**
An Annex III system is not high-risk where it does not pose a significant risk of harm to health, safety, or fundamental rights, and at least one condition holds: it performs a narrow procedural task, improves the result of a completed human activity, detects decision-making patterns or deviations without replacing or influencing the human assessment without proper review, or performs a preparatory task. A system that profiles natural persons is always high-risk. Consult legal counsel.

**Step 4: Record the determination**
A provider who concludes that an Annex III system is not high-risk documents that assessment before the system is placed on the market or put into service, and registers the system in the EU database (Articles 6(4) and 49(2)). The burden of the assessment sits with the provider.

### Incident reporting triage (used in Chapter 10)

When a tripwire or incident fires, record the answer to each question with a timestamp. Chapter 10's `IncidentClassifier.classify()` and `evaluate_regulatory_clocks()` implement this triage.

1. **Is this a high-risk AI system?** Use Steps 1 to 4 above, or Article 6(1) for Annex I products.
2. **Is the event a serious incident under Article 3(49)?** For a high-risk system, a yes to questions 1 and 2 starts an Article 73 review. Report immediately once a causal link or its reasonable likelihood is established, and no later than 15 days after awareness, 10 days for a death, or 2 days for a widespread infringement or a serious and irreversible disruption of critical infrastructure. Article 73(9) and (10) narrow the duty for providers with equivalent reporting obligations.
3. **Is there a personal data breach under GDPR?** If yes, Article 33 gives 72 hours to notify the supervisory authority where feasible, unless the breach is unlikely to result in a risk to people. Article 34 requires notifying affected people without undue delay when the risk is high.
4. **Do sector rules apply?** NIS2 (24-hour early warning, 72-hour notification, one-month final report), DORA (financial entities, major ICT incidents), and the Cyber Resilience Act (from September 11, 2026: 24-hour early warning for actively exploited vulnerabilities and severe incidents in products with digital elements).

Questions 3 and 4 apply whatever the answers to questions 1 and 2. If no clock applies, record a non-reportable determination in the internal incident log.

---

## B.3 EU AI Act Annex IV, Technical documentation checklist

The following checklist maps each numbered point of Annex IV to the engineering artifact that satisfies it. Chapter references show where in this book to find the implementation.

| Annex IV Requirement | Engineering Artifact | Chapter | Status |
|----------------------|---------------------|---------|--------|
| 1. General description of the system, including intended purpose, provider, and version | Model card, intended-use policy, system architecture diagram, risk classification record | Ch 10 | |
| 2(a) to 2(c). Development methods, design specifications, system architecture | MLOps documentation, component diagram, GPAI Model Documentation Form from the model vendor | Ch 10 | |
| 2(d). Data requirements and datasheets | Data sheet (provenance, preprocessing, labelling, cleaning) | Ch 10 | |
| 2(e). Human oversight assessment | Human-in-the-loop protocol (for agents: approval queue config) | Ch 7, 10 | |
| 2(f). Pre-determined changes | Change-impact record | Ch 10 | |
| 2(g). Validation and testing, with dated and signed test reports | Evaluation results, red-team report, bias assessment | Ch 3, 6, 9, 10 | |
| 2(h). Cybersecurity measures | Injection defense architecture, adversarial test results | Ch 4, 6 | |
| 3. Monitoring, functioning, and control, including input data specifications | Observability dashboard config, alert runbook, input validation schema, PII handling policy | Ch 7, 8, 10, 11 | |
| 4. Appropriateness of the performance metrics | Metric rationale (narrative, reviewed by counsel) | Ch 2, 10 | |
| 5. Risk management system (Article 9) | Risk assessment, red-team report, bias assessment | Ch 6, 9, 10 | |
| 6. Changes through the lifecycle | Change log with dates, versions, approvals | Ch 10 | |
| 7. Harmonised standards applied, or the solutions adopted instead | Standards list (narrative, reviewed by counsel) | Ch 10 | |
| 8. Copy of the EU declaration of conformity (Article 47) | Signed declaration | Ch 10 | |
| 9. Post-market performance evaluation system, including the Article 72(3) plan | Post-market monitoring plan | Ch 10 | |

Article 43 conformity assessment records (self-assessment checklist or notified body report) are kept with the package, although they are not an Annex IV point.

Completeness target: 100% of applicable fields before production deployment of a high-risk system.

---

## B.4 NIST AI 600-1 risk category to EU AI Act article mapping

The article column is this book's engineering mapping. Neither NIST nor the EU publishes it as an official crosswalk.

| NIST AI 600-1 Risk Category | Nearest EU AI Act obligation | EU AI Act Article |
|----------------------------|---------------------|-------------------|
| CBRN Information or Capabilities | Systemic-risk obligations for GPAI models | Article 55 |
| Confabulation | Accuracy and robustness requirements | Article 15 |
| Dangerous, Violent, or Hateful Content | Risk management | Article 9 |
| Data Privacy | Data governance (GDPR applies alongside) | Article 10 |
| Environmental Impacts | Energy consumption in GPAI technical documentation | Article 53, Annex XI |
| Harmful Bias and Homogenization | Risk management, bias examination in data governance | Articles 9, 10 |
| Human-AI Configuration | Human oversight | Article 14 |
| Information Integrity | Transparency for AI interaction and generated content | Article 50 |
| Information Security | Accuracy, robustness, and cybersecurity | Article 15 |
| Intellectual Property | Copyright policy and training content summary (GPAI) | Article 53 |
| Obscene, Degrading, and/or Abusive Content | Prohibitions on non-consensual intimate imagery and child sexual abuse material (from December 2, 2026) | Article 5(1)(ba), (bb) |
| Value Chain and Component Integration | Responsibilities along the AI value chain | Article 25 |

Post-market monitoring (Article 72) and serious incident reporting (Article 73) cut across all twelve categories.

---

## B.5 NIST AI 100-2 E2025 adversarial taxonomy to OWASP LLM Top 10 mapping

NIST AI 100-2 E2025 provides a taxonomy of adversarial attacks against AI/ML systems, updated in 2025 with a generative AI taxonomy ([NIST AI 100-2 E2025](https://csrc.nist.gov/pubs/ai/100/2/e2025/final)). The following table maps the AI 100-2 attack classes to their OWASP LLM counterparts.

| NIST AI 100-2 Attack Class | OWASP LLM Top 10 Equivalent | This Book |
|---------------------------|----------------------------|-----------|
| Evasion attacks (predictive AI) | LLM01 Prompt Injection, LLM09 Misinformation | Ch 4, 6 |
| Poisoning attacks (predictive AI), including clean-label poisoning | LLM04 Data and Model Poisoning | Ch 5, 6 |
| Privacy attacks (data reconstruction, membership inference, model extraction) | LLM02 Sensitive Information Disclosure | Ch 8 |
| Supply chain attacks (generative AI), including data and model poisoning | LLM03 Supply Chain, LLM04 Data and Model Poisoning | Ch 5, 9 |
| Direct prompting attacks, including information extraction | LLM01 Prompt Injection, LLM07 System Prompt Leakage | Ch 4, 6 |
| Indirect prompt injection | LLM01 Prompt Injection | Ch 4, 5, 7 |
| Knowledge base poisoning (RAG, under indirect prompt injection) | LLM08 Vector and Embedding Weaknesses | Ch 5 |
| Security of agents | LLM06 Excessive Agency | Ch 7, 11 |
| Availability violations | LLM10 Unbounded Consumption | Ch 11 |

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
| System architecture diagram | Annex IV 1, 2(c) | Value Chain and Component Integration | -- | 7.5 |
| Model card | Annex IV 1, 2(d) | Confabulation | -- | 7.5 |
| Risk classification record | Articles 6(3), 6(4), 49(2) | -- | -- | 6.1 |
| Change-impact record | Article 43(4), Annex IV 2(f) | -- | -- | 7.5 |
| Hallucination rate CI gate | Article 15 | Confabulation | -- | 9.1 |
| Red-team report | Articles 9, 15 | Information Security | Evasion, Misuse | 6.1, 8.4 |
| Bias assessment | Articles 9, 10 | Harmful Bias and Homogenization | -- | 8.4 |
| PII detection pipeline | Articles 10, 13 | Data Privacy | Privacy attacks | 8.4 |
| Memorization probe results | Article 10 | Data Privacy | Privacy attacks | 8.4 |
| Incident post-mortem | Article 73 | -- | -- | 10.1 |
| Article 73 notification package and corrective action record | Articles 20, 73 | -- | -- | 10.1 |
| Post-market monitoring report | Article 72 | -- | -- | 9.1 |
| Audit log (tamper-evident) | Articles 12, 19, 26(6) | Information Security | -- | 7.5, 9.1 |
| Annex IV package | Annex IV | All categories | -- | 7.5 |
| Agent scope test results | Articles 14, 15 | Human-AI Configuration, Value Chain and Component Integration | Evasion | 8.4 |
| MCP tool allowlist | Articles 15, 26 | Value Chain and Component Integration | Misuse | 6.1 |
| Output provenance records | Articles 13, 73 | Information Integrity | -- | 7.5 |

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

Each source is listed once, under the first chapter group that cites it. The framework documents come first.

European Parliament and Council of the European Union. (2024). *Regulation (EU) 2024/1689: Artificial Intelligence Act.* https://eur-lex.europa.eu/eli/reg/2024/1689

Future of Life Institute. (n.d.). *EU AI Act implementation timeline.* https://artificialintelligenceact.eu/implementation-timeline/

Future of Life Institute. (n.d.). *EU AI Act Annex III.* https://artificialintelligenceact.eu/annex/3/

Future of Life Institute. (n.d.). *EU AI Act Annex IV.* https://artificialintelligenceact.eu/annex/4/

National Institute of Standards and Technology. (2024). *Artificial intelligence risk management framework: Generative artificial intelligence profile* (NIST AI 600-1). https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence

National Institute of Standards and Technology. (2025). *Adversarial machine learning: A taxonomy and terminology of attacks and mitigations* (NIST AI 100-2 E2025). https://csrc.nist.gov/pubs/ai/100/2/e2025/final

International Organization for Standardization. (2023). *ISO/IEC 42001: Artificial intelligence, Management system.* https://www.iso.org/standard/42001

### EU law and case law

European Parliament and Council of the European Union. (2016). *Regulation (EU) 2016/679 (General Data Protection Regulation).* https://eur-lex.europa.eu/eli/reg/2016/679/oj

European Parliament and Council of the European Union. (2026). *Regulation (EU) 2026/1744 amending Regulations (EU) 2024/1689, (EU) 2018/1139 and (EU) 2023/1230 (Digital Omnibus on AI).* https://eur-lex.europa.eu/eli/reg/2026/1744/oj/eng

European Union. (2026). *Regulation (EU) 2024/1689, consolidated text of July 27, 2026.* http://publications.europa.eu/resource/celex/02024R1689-20260727

European Parliament and Council of the European Union. (2024). *Regulation (EU) 2024/1689, Official Journal text.* https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=OJ:L_202401689

European Parliament and Council of the European Union. (2022). *Regulation (EU) 2022/2065 (Digital Services Act).* https://eur-lex.europa.eu/eli/reg/2022/2065/oj

European Parliament and Council of the European Union. (2021). *Regulation (EU) 2021/784 on addressing the dissemination of terrorist content online.* https://eur-lex.europa.eu/eli/reg/2021/784/oj/eng

Council of the European Union. (2008). *Council Framework Decision 2008/913/JHA on combating certain forms and expressions of racism and xenophobia by means of criminal law.* https://eur-lex.europa.eu/eli/dec_framw/2008/913/oj/eng

Court of Justice of the European Union. (2022, August 1). *Case C-184/20, OT v Vyriausioji tarnybinės etikos komisija.* https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:62020CJ0184

Court of Justice of the European Union. (2023, July 4). *Case C-252/21, Meta Platforms and Others v Bundeskartellamt.* https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:62021CJ0252

Court of Justice of the European Union. (2023, December 7). *Case C-634/21, OQ v Land Hessen (SCHUFA, scoring).* https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:62021CJ0634

Court of Justice of the European Union. (2024, October 4). *Case C-21/23, ND v DR.* https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:62023CJ0021

Court of Justice of the European Union. (2025, February 27). *Case C-203/22, CK v Magistrat der Stadt Wien (Dun & Bradstreet Austria).* https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:62022CJ0203

Court of Justice of the European Union. (2025, September 4). *Case C-413/23 P, EDPS v Single Resolution Board.* https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:62023CJ0413

### Sources cited in Chapters 1 to 4

Wiz Research (2025, January 29). *Wiz Research uncovers exposed DeepSeek database leaking sensitive information, including chat history.* https://www.wiz.io/blog/wiz-research-uncovers-exposed-deepseek-database-leak

Moffatt v. Air Canada, 2024 BCCRT 149 (British Columbia Civil Resolution Tribunal, February 14, 2024). https://www.canlii.org/en/bc/bccrt/doc/2024/2024bccrt149/2024bccrt149.html

Reddy, P., and Gujral, A. S. (2025). *EchoLeak: The First Real-World Zero-Click Prompt Injection Exploit in a Production LLM System.* https://arxiv.org/abs/2509.10540

Ravia, I. (2025, May 31). *Breaking down 'EchoLeak'.* https://www.catonetworks.com/blog/breaking-down-echoleak

National Vulnerability Database (2025). *CVE-2025-32711 (AI command injection in Microsoft 365 Copilot).* https://nvd.nist.gov/vuln/detail/CVE-2025-32711

MITRE (n.d.). *CWE-74: Improper neutralization of special elements in output used by a downstream component.* https://cwe.mitre.org/data/definitions/74.html

Cybersecurity and Infrastructure Security Agency (n.d.). *Known exploited vulnerabilities catalog.* https://www.cisa.gov/known-exploited-vulnerabilities-catalog

National Vulnerability Database (n.d.). *Developers: Start here.* https://nvd.nist.gov/developers/start-here

The Register (2025, July 21). *Vibe coding service Replit deleted production database.* https://www.theregister.com/software/2025/07/21/vibe_coding_service_replit_deleted_production_database/719783

The Register (2023, April 6). *Samsung reportedly leaked its own secrets through ChatGPT.* https://www.theregister.com/software/2023/04/06/samsung-reportedly-leaked-its-own-secrets-through-chatgpt/895536

Thinking Machines Lab (n.d.). *Defeating nondeterminism in LLM inference.* https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference

Wei, J., Tay, Y., Bommasani, R., Raffel, C., Zoph, B., Borgeaud, S., et al. (2022). *Emergent Abilities of Large Language Models.* https://arxiv.org/abs/2206.07682

Schaeffer, R., Miranda, B., and Koyejo, S. (2023). *Are Emergent Abilities of Large Language Models a Mirage?.* https://arxiv.org/abs/2304.15004

State of California Department of Justice (n.d.). *California Consumer Privacy Act (CCPA).* https://oag.ca.gov/privacy/ccpa

Future of Life Institute (n.d.). *EU AI Act, Article 73: Reporting of serious incidents.* https://artificialintelligenceact.eu/article/73

Future of Life Institute (n.d.). *EU AI Act, Article 99: Penalties.* https://artificialintelligenceact.eu/article/99

National Institute of Standards and Technology (n.d.). *AI risk management framework.* https://www.nist.gov/itl/ai-risk-management-framework

OWASP Gen AI Security Project (n.d.). *LLM01:2025 Prompt injection.* https://genai.owasp.org/llmrisk/llm01-prompt-injection

OWASP Gen AI Security Project (n.d.). *LLM02:2025 Sensitive information disclosure.* https://genai.owasp.org/llmrisk/llm022025-sensitive-information-disclosure

OWASP Gen AI Security Project (n.d.). *LLM05:2025 Improper output handling.* https://genai.owasp.org/llmrisk/llm052025-improper-output-handling

OWASP Gen AI Security Project (n.d.). *LLM07:2025 System prompt leakage.* https://genai.owasp.org/llmrisk/llm072025-system-prompt-leakage

OWASP Gen AI Security Project (n.d.). *LLM09:2025 Misinformation.* https://genai.owasp.org/llmrisk/llm092025-misinformation

Microsoft (n.d.). *Threats: Microsoft Threat Modeling Tool.* https://learn.microsoft.com/en-us/azure/security/develop/threat-modeling-tool-threats

Microsoft (n.d.). *Prompt Shields in Azure AI Content Safety.* https://learn.microsoft.com/en-us/azure/ai-services/content-safety/concepts/jailbreak-detection

OpenAI (n.d.). *Continuously hardening ChatGPT Atlas against prompt injection.* https://openai.com/index/hardening-atlas-against-prompt-injection

SecurityWeek (2025). *Cato Networks acquires AI security firm Aim Security.* https://www.securityweek.com/cato-networks-acquires-ai-security-firm-aim-security

Kaleli, B., Farooqi, S., Starov, O., and Mohamed, N. (2026, March 3). *Fooling AI agents: Web-based indirect prompt injection observed in the wild.* https://unit42.paloaltonetworks.com/ai-agent-prompt-injection

Nasr, M., Carlini, N., Sitawarin, C., Schulhoff, S. V., Hayes, J., Ilie, M., et al. (2025). *The Attacker Moves Second: Stronger Adaptive Attacks Bypass Defenses Against Llm Jailbreaks and Prompt Injections.* https://arxiv.org/abs/2510.09023

Debenedetti, E., Shumailov, I., Fan, T., Hayes, J., Carlini, N., Fabian, D., et al. (2025). *Defeating Prompt Injections by Design.* https://arxiv.org/abs/2503.18813

Anthropic (2024, November 25). *Introducing the Model Context Protocol.* https://www.anthropic.com/news/model-context-protocol

Anthropic (2025, December 9). *Donating the Model Context Protocol and establishing the Agentic AI Foundation.* https://www.anthropic.com/news/donating-the-model-context-protocol-and-establishing-of-the-agentic-ai-foundation

Protect AI (n.d.). *Prompt injection scanner, LLM Guard documentation.* https://protectai.github.io/llm-guard/input_scanners/prompt_injection

Protect AI (n.d.). *deberta-v3-base-prompt-injection-v2 [Model].* https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2

Sentence Transformers (n.d.). *all-MiniLM-L6-v2 [Model].* https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2

Turpin, M., Michael, J., Perez, E., and Bowman, S. R. (2023). *Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting.* https://arxiv.org/abs/2305.04388

Chen, Y., Benton, J., Radhakrishnan, A., Uesato, J., Denison, C., Schulman, J., et al. (2025). *Reasoning Models Don't Always Say What They Think.* https://arxiv.org/abs/2505.05410

 DeepSeek-AI, Guo, D., Yang, D., Zhang, H., Song, J., Wang, P., et al. (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.* https://arxiv.org/abs/2501.12948

Zheng, L., Chiang, W., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., et al. (2023). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* https://arxiv.org/abs/2306.05685

Zhang, T., Kishore, V., Wu, F., Weinberger, K. Q., and Artzi, Y. (2019). *BERTScore: Evaluating Text Generation with BERT.* https://arxiv.org/abs/1904.09675

Lin, C.-Y. (2004). *ROUGE: A package for automatic evaluation of summaries.* Text Summarization Branches Out, 74-81. https://aclanthology.org/W04-1013

Landis, J. R., and Koch, G. G. (1977). The measurement of observer agreement for categorical data. *Biometrics, 33*(1), 159-174. https://doi.org/10.2307/2529310 (also https://www.jstor.org/stable/2529310)

Feinstein, A. R., and Cicchetti, D. V. (1990). High agreement but low kappa: I. The problems of two paradoxes. *Journal of Clinical Epidemiology, 43*(6), 543-549. https://doi.org/10.1016/0895-4356(90)90158-L

Kohavi, R., Tang, D., and Xu, Y. (2020). *Trustworthy online controlled experiments.* Cambridge University Press. https://www.cambridge.org/core/books/abs/trustworthy-online-controlled-experiments/trustworthy-online-controlled-experiments/5FB3E0EFAF2980661AED5BE66511792B

Anthropic (n.d.). *Thinking, Claude Platform documentation.* https://platform.claude.com/docs/en/build-with-claude/thinking

OpenAI (n.d.). *Reasoning models.* https://developers.openai.com/api/docs/guides/reasoning

OpenAI (n.d.). *Function calling.* https://developers.openai.com/api/docs/guides/function-calling

Pydantic (n.d.). *Models, Pydantic Validation documentation.* https://pydantic.dev/docs/validation/latest/concepts/models

Apache Airflow (n.d.). *Google provider: BigQuery operators.* https://airflow.apache.org/docs/apache-airflow-providers-google/stable/_api/airflow/providers/google/cloud/operators/bigquery/index.html

LangChain (n.d.). *ToolNode, LangGraph prebuilt reference.* https://reference.langchain.com/python/langgraph.prebuilt/tool_node/ToolNode

LangChain (n.d.). *langchain_core tools base module [Source code].* https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/tools/base.py

Zhang, T. (n.d.). *BERTScore baseline rescaling notes [Source code].* https://github.com/Tiiiger/bert_score/blob/master/journal/rescale_baseline.md

Confident AI (n.d.). *Hallucination metric, DeepEval documentation.* https://deepeval.com/docs/metrics-hallucination

Ragas (n.d.). *Faithfulness metric.* https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness

Manakul, P., Liusie, A., and Gales, M. (2023). *SelfCheckGPT: Zero-resource black-box hallucination detection for generative large language models.* Proceedings of EMNLP 2023. https://aclanthology.org/2023.emnlp-main.557

Gekhman, Z., Yona, G., Aharoni, R., Eyal, M., Feder, A., Reichart, R., and Herzig, J. (2024). *Does fine-tuning LLMs on new knowledge encourage hallucinations?* Proceedings of EMNLP 2024. https://aclanthology.org/2024.emnlp-main.444

Xiong, M., Hu, Z., Lu, X., Li, Y., Fu, J., He, J., and Hooi, B. (2023). *Can LLMs Express Their Uncertainty? An Empirical Evaluation of Confidence Elicitation in LLMs.* https://arxiv.org/abs/2306.13063

Tian, K., Mitchell, E., Yao, H., Manning, C. D., and Finn, C. (2023). *Fine-tuning Language Models for Factuality.* https://arxiv.org/abs/2311.08401

Zhang, T., Patil, S. G., Jain, N., Shen, S., Zaharia, M., Stoica, I., and Gonzalez, J. E. (2024). *RAFT: Adapting Language Model to Domain Specific RAG.* https://arxiv.org/abs/2403.10131

OpenAI (n.d.). *text-embedding-3-small model.* https://developers.openai.com/api/docs/models/text-embedding-3-small

OpenAI (n.d.). *GPT-4o mini model.* https://developers.openai.com/api/docs/models/gpt-4o-mini

OpenAI (n.d.). *Supervised fine-tuning.* https://developers.openai.com/api/docs/guides/supervised-fine-tuning

OpenAI (n.d.). *Deprecations.* https://developers.openai.com/api/docs/deprecations

cross-encoder (n.d.). *nli-deberta-v3-base [Model].* https://huggingface.co/cross-encoder/nli-deberta-v3-base

NVIDIA (n.d.). *garak: LLM vulnerability scanner [Source code].* https://github.com/NVIDIA/garak

Microsoft (n.d.). *PyRIT [Source code].* https://github.com/microsoft/PyRIT

promptfoo (n.d.). *promptfoo [Source code].* https://github.com/promptfoo/promptfoo

Confident AI (n.d.). *DeepEval [Source code].* https://github.com/confident-ai/deepeval

Vibrant Labs (n.d.). *Ragas [Source code].* https://github.com/vibrantlabsai/ragas

Unitary (n.d.). *Detoxify [Source code].* https://github.com/unitaryai/detoxify

Mao, T. (n.d.). *SQLGlot [Source code].* https://github.com/tobymao/sqlglot

Deadbits (n.d.). *Vigil [Source code].* https://github.com/deadbits/vigil-llm

Protect AI (n.d.). *LLM Guard [Source code].* https://github.com/protectai/llm-guard

Google Research (n.d.). *CaMeL prompt injection defense [Source code].* https://github.com/google-research/camel-prompt-injection

Stanford NLP (n.d.). *DSPy [Source code].* https://github.com/stanfordnlp/dspy

SylphAI (n.d.). *AdalFlow [Source code].* https://github.com/SylphAI-Inc/AdalFlow

Zou Group (n.d.). *TextGrad [Source code].* https://github.com/zou-group/textgrad

Data Privacy Stack (n.d.). *Presidio [Source code].* https://github.com/data-privacy-stack/presidio

### Sources cited in Chapter 5

Morris, J. X., Kuleshov, V., Shmatikov, V., and Rush, A. M. (2023). *Text embeddings reveal (almost) as much as text.* Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, 12448-12460. https://aclanthology.org/2023.emnlp-main.765 (preprint: https://arxiv.org/abs/2310.06816)

Zou, W., Geng, R., Wang, B., and Jia, J. (2024). *PoisonedRAG: Knowledge Corruption Attacks to Retrieval-Augmented Generation of Large Language Models.* https://arxiv.org/abs/2402.07867

Ben-Tov, M., and Sharif, M. (2024). *GASLITEing the Retrieval: Exploring Vulnerabilities in Dense Embedding-based Search.* https://arxiv.org/abs/2412.20953

Microsoft Research (2024, February 13). *GraphRAG: Unlocking LLM discovery on narrative private data.* https://www.microsoft.com/en-us/research/blog/graphrag-unlocking-llm-discovery-on-narrative-private-data

Legit Security (n.d.). *The risks lurking in publicly exposed GenAI development services.* https://www.legitsecurity.com/blog/the-risks-lurking-in-publicly-exposed-genai-development-services

OWASP Gen AI Security Project (n.d.). *LLM08:2025 Vector and embedding weaknesses.* https://genai.owasp.org/llmrisk/llm082025-vector-and-embedding-weaknesses

OWASP Gen AI Security Project (n.d.). *LLM risks archive (2025 Top 10 for LLM Applications).* https://genai.owasp.org/llm-top-10

Pinecone (n.d.). *Implement multitenancy.* https://docs.pinecone.io/guides/index-data/implement-multitenancy

Weaviate (n.d.). *Multi-tenancy operations.* https://docs.weaviate.io/weaviate/manage-collections/multi-tenancy

Qdrant (n.d.). *Indexing.* https://qdrant.tech/documentation/concepts/indexing

PostgreSQL Global Development Group (n.d.). *Row security policies.* https://www.postgresql.org/docs/current/ddl-rowsecurity.html

pgvector (n.d.). *pgvector [Source code].* https://github.com/pgvector/pgvector

LangChain (n.d.). *LangChain [Source code].* https://github.com/langchain-ai/langchain

deepset (n.d.). *Haystack [Source code].* https://github.com/deepset-ai/haystack

### Sources cited in Chapter 6

Anthropic (2024, April 2). *Many-shot jailbreaking.* https://www.anthropic.com/research/many-shot-jailbreaking

Chao, P., Robey, A., Dobriban, E., Hassani, H., Pappas, G. J., and Wong, E. (2023). *Jailbreaking Black Box Large Language Models in Twenty Queries.* https://arxiv.org/abs/2310.08419

Russinovich, M., Salem, A., and Eldan, R. (2024). *Great, Now Write an Article About That: The Crescendo Multi-Turn LLM Jailbreak Attack.* https://arxiv.org/abs/2404.01833

### Agent security sources cited in Chapter 7

Simon Willison. (2025, June 16). *The lethal trifecta for AI agents: Private data, untrusted content, and external communication.* https://simonwillison.net/2025/Jun/16/the-lethal-trifecta

Simon Willison. (2025, November 2). *New prompt injection papers: Agents Rule of Two and The Attacker Moves Second.* https://simonwillison.net/2025/Nov/2/new-prompt-injection-papers

Meta. (2025, October 31). *Agents Rule of Two: A practical approach to AI agent security.* https://ai.meta.com/blog/practical-ai-agent-security

Beurer-Kellner, L., and Fischer, M. (2025, April 1). *MCP security notification: Tool poisoning attacks.* Invariant Labs. https://invariantlabs.ai/blog/mcp-security-notification-tool-poisoning-attacks

Koi Security. (2025, September). *First malicious MCP in the wild: The Postmark backdoor that's stealing your emails.* https://www.koi.security/blog/postmark-mcp-npm-malicious-backdoor-email-theft (original page no longer online: as of December 2026 the link redirects through koi.ai to a Palo Alto Networks product page, https://www.paloaltonetworks.com/cortex/agentic-endpoint-security; archived copy: http://web.archive.org/web/20250929094654/https://www.koi.security/blog/postmark-mcp-npm-malicious-backdoor-email-theft)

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

National Vulnerability Database (2025). *CVE-2025-53773 (command injection in GitHub Copilot and Visual Studio).* https://nvd.nist.gov/vuln/detail/CVE-2025-53773

Cloud Security Alliance (2025, November 10). *Introducing Cognitive Degradation Resilience (CDR): A framework for safeguarding agentic AI systems from systemic collapse.* https://cloudsecurityalliance.org/blog/2025/11/10/introducing-cognitive-degradation-resilience-cdr-a-framework-for-safeguarding-agentic-ai-systems-from-systemic-collapse

National Institute of Standards and Technology (2024). *NIST AI 600-1 (full text).* https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf

Future of Life Institute (n.d.). *EU AI Act, Article 14: Human oversight.* https://artificialintelligenceact.eu/article/14

OWASP Gen AI Security Project (n.d.). *LLM06:2025 Excessive agency.* https://genai.owasp.org/llmrisk/llm062025-excessive-agency

Google (2025, April 9). *Announcing the Agent2Agent Protocol (A2A).* https://developers.googleblog.com/en/a2a-a-new-era-of-agent-interoperability

OpenTelemetry (n.d.). *Semantic conventions for generative AI.* https://github.com/open-telemetry/semantic-conventions-genai

Langfuse (n.d.). *Langfuse [Source code].* https://github.com/langfuse/langfuse

LlamaIndex (n.d.). *LlamaIndex [Source code].* https://github.com/run-llama/llama_index

Microsoft (n.d.). *AutoGen [Source code].* https://github.com/microsoft/autogen

CrewAI (n.d.). *CrewAI [Source code].* https://github.com/crewAIInc/crewAI

### Sources cited in Chapter 8

Sweeney, L. (2000). *Simple demographics often identify people uniquely* (Data Privacy Working Paper 3). Carnegie Mellon University. https://dataprivacylab.org/projects/identifiability/

Narayanan, A., and Shmatikov, V. (2006). *How To Break Anonymity of the Netflix Prize Dataset.* https://arxiv.org/abs/cs/0610105

Shokri, R., Stronati, M., Song, C., and Shmatikov, V. (2016). *Membership Inference Attacks against Machine Learning Models.* IEEE Symposium on Security and Privacy, 2017. https://arxiv.org/abs/1610.05820

Abadi, M., Chu, A., Goodfellow, I., McMahan, H. B., Mironov, I., Talwar, K., and Zhang, L. (2016). *Deep Learning with Differential Privacy.* https://arxiv.org/abs/1607.00133

Veale, M., Binns, R., and Edwards, L. (2018). *Algorithms that Remember: Model Inversion Attacks and Data Protection Law.* https://arxiv.org/abs/1807.04644

Carlini, N., Tramer, F., Wallace, E., Jagielski, M., Herbert-Voss, A., Lee, K., et al. (2020). *Extracting Training Data from Large Language Models.* https://arxiv.org/abs/2012.07805

Yu, D., Naik, S., Backurs, A., Gopi, S., Inan, H. A., Kamath, G., et al. (2021). *Differentially Private Fine-tuning of Language Models.* https://arxiv.org/abs/2110.06500

Lee, K., Ippolito, D., Nystrom, A., Zhang, C., Eck, D., Callison-Burch, C., and Carlini, N. (2021). *Deduplicating Training Data Makes Language Models Better.* ACL 2022. https://arxiv.org/abs/2107.06499

Kandpal, N., Wallace, E., and Raffel, C. (2022). *Deduplicating Training Data Mitigates Privacy Risks in Language Models.* https://arxiv.org/abs/2202.06539

Carlini, N., Ippolito, D., Jagielski, M., Lee, K., Tramer, F., and Zhang, C. (2022). *Quantifying Memorization Across Neural Language Models.* https://arxiv.org/abs/2202.07646

Nasr, M., Carlini, N., Hayase, J., Jagielski, M., Cooper, A. F., Ippolito, D., et al. (2023). *Scalable Extraction of Training Data from (Production) Language Models.* https://arxiv.org/abs/2311.17035

California Privacy Protection Agency (n.d.). *California Consumer Privacy Act of 2018 (text effective July 15, 2024).* https://cppa.ca.gov/regulations/pdf/cppa_act.pdf

California Office of the Attorney General (2022, March 10). *Opinion No. 20-303.* https://oag.ca.gov/system/files/opinions/pdfs/20-303.pdf

European Data Protection Board (n.d.). *Opinion 28/2024 on certain data protection aspects related to the processing of personal data in the context of AI models.* https://www.edpb.europa.eu/our-work-tools/our-documents/opinion-board-art-64/opinion-282024-certain-data-protection-aspects_en

European Data Protection Board (2026, July 7). *Guidelines 02/2026 on anonymisation (version 1.0, for public consultation).* https://www.edpb.europa.eu/system/files_en?file=2026-09/edpb_guidelines_202602_anonymisation_v1_en_0.pdf

Explosion (n.d.). *en_core_web_lg 3.8.0 [Model].* https://github.com/explosion/spacy-models/releases/tag/en_core_web_lg-3.8.0

Explosion (n.d.). *en_core_web_sm 3.8.0 [Model].* https://github.com/explosion/spacy-models/releases/tag/en_core_web_sm-3.8.0

TensorFlow (n.d.). *TensorFlow Privacy [Source code].* https://github.com/tensorflow/privacy

Microsoft (n.d.). *dp-transformers [Source code].* https://github.com/microsoft/dp-transformers

### Sources cited in Chapter 9

Angwin, J., Larson, J., Mattu, S., and Kirchner, L. (2016, May 23). *Machine bias.* https://www.propublica.org/article/machine-bias-risk-assessments-in-criminal-sentencing

Dastin, J. (2018, October 10). *Amazon scraps secret AI recruiting tool that showed bias against women.* https://www.reuters.com/article/world/insight-amazon-scraps-secret-ai-recruiting-tool-that-showed-bias-against-women-idUSKCN1MK0AG

Bolukbasi, T., Chang, K., Zou, J., Saligrama, V., and Kalai, A. (2016). *Man is to Computer Programmer as Woman is to Homemaker? Debiasing Word Embeddings.* https://arxiv.org/abs/1607.06520

Kleinberg, J., Mullainathan, S., and Raghavan, M. (2016). *Inherent Trade-Offs in the Fair Determination of Risk Scores.* https://arxiv.org/abs/1609.05807

Chouldechova, A. (2017). *Fair prediction with disparate impact: A study of bias in recidivism prediction instruments.* https://arxiv.org/abs/1703.00056

Wilson, K., and Caliskan, A. (2024). Gender, race, and intersectional bias in resume screening via language model retrieval. *Proceedings of the AAAI/ACM Conference on AI, Ethics, and Society, 7*, 1578-1590. https://doi.org/10.1609/aies.v7i1.31748

Bai, X., Wang, A., Sucholutsky, I., and Griffiths, T. L. (2025). Explicitly unbiased large language models still form biased associations. *Proceedings of the National Academy of Sciences, 122*. https://doi.org/10.1073/pnas.2416228122

Ye, J., Wang, Y., Huang, Y., Chen, D., Zhang, Q., Moniz, N., et al. (2024). *Justice or Prejudice? Quantifying Biases in LLM-as-a-Judge.* https://arxiv.org/abs/2410.02736

U.S. Bureau of Labor Statistics (n.d.). *Current Population Survey, Table 11: Employed persons by detailed occupation, sex, race, and Hispanic or Latino ethnicity.* https://www.bls.gov/cps/cpsaat11.htm

Article 29 Data Protection Working Party (n.d.). *Guidelines on automated individual decision-making and profiling for the purposes of Regulation 2016/679 (WP251rev.01).* https://ec.europa.eu/newsroom/article29/items/612053

MLCommons (n.d.). *AILuminate.* https://mlcommons.org/ailuminate

Legal Information Institute (n.d.). *42 U.S. Code § 2000e-2: Unlawful employment practices.* https://www.law.cornell.edu/uscode/text/42/2000e-2

Legal Information Institute (n.d.). *42 U.S. Code § 1981a: Damages in cases of intentional discrimination in employment.* https://www.law.cornell.edu/uscode/text/42/1981a

Legal Information Institute (n.d.). *29 CFR Part 1607: Uniform Guidelines on Employee Selection Procedures (1978).* https://www.law.cornell.edu/cfr/text/29/part-1607

U.S. Equal Employment Opportunity Commission (2023, May 18). *Select issues: Assessing adverse impact in software, algorithms, and artificial intelligence used in employment selection procedures under Title VII of the Civil Rights Act of 1964 (archived copy).* https://data.aclum.org/storage/2025/01/EOCC_www_eeoc_gov_laws_guidance_select-issues-assessing-adverse-impact-software-algorithms-and-artificial.pdf

The White House (2025, April 23). *Restoring equality of opportunity and meritocracy.* https://www.whitehouse.gov/presidential-actions/2025/04/restoring-equality-of-opportunity-and-meritocracy

U.S. Department of Justice (2026, June 9). *Justice Department concludes EEOC disparate-impact guidelines violate the Constitution.* https://www.justice.gov/opa/pr/justice-department-concludes-eeoc-disparate-impact-guidelines-violate-constitution

U.S. Equal Employment Opportunity Commission (n.d.). *EEOC approves final rule rescinding Uniform Guidelines on Employee Selection Procedures.* https://www.eeoc.gov/newsroom/eeoc-approves-final-rule-rescinding-uniform-guidelines-employee-selection-procedures

Consumer Financial Protection Bureau (2026, April 22). *Equal Credit Opportunity Act (Regulation B).* https://www.federalregister.gov/documents/2026/04/22/2026-07804/equal-credit-opportunity-act-regulation-b

National Fair Housing Alliance (2026, May 27). *National Fair Housing Alliance sues CFPB and Acting Director Vought to block dismantling of 50 years of fair and affordable credit protections.* https://nationalfairhousing.org/nfha-sues-cfpb-ecoa-rule-change

Legal Defense Fund (n.d.). *National Urban League v. Consumer Financial Protection Bureau (NUL v. CFPB).* https://www.naacpldf.org/case-issue/national-urban-league-v-consumer-financial-protection-bureau-nul-v-cfpb

New York City Department of Consumer and Worker Protection (n.d.). *Automated Employment Decision Tools (updated), rulemaking under Local Law 144 of 2021.* https://rules.cityofnewyork.us/rule/automated-employment-decision-tools-updated/

Colorado General Assembly (2026). *SB26-189: Automated decision-making technology.* https://leg.colorado.gov/bills/sb26-189

Office of California State Senator Steve Padilla (2025, October 13). *First-in-the-nation AI chatbot safeguards signed into law (Senate Bill 243).* https://sd18.senate.ca.gov/news/first-nation-ai-chatbot-safeguards-signed-law

National Vulnerability Database (2026). *CVE-2026-45758 (malicious guardrails-ai 0.10.1 release on PyPI).* https://nvd.nist.gov/vuln/detail/CVE-2026-45758

Amazon Web Services (n.d.). *Trust and safety, Amazon Comprehend.* https://docs.aws.amazon.com/comprehend/latest/dg/trust-safety.html

Google Jigsaw (n.d.). *Perspective API.* https://perspectiveapi.com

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

Garante per la protezione dei dati personali (2023, March 30). *Provvedimento del 30 marzo 2023 [9870832].* https://www.garanteprivacy.it/home/docweb/-/docweb-display/docweb/9870832

Lomas, N. (2023, March 31). *Italy orders ChatGPT blocked citing data protection concerns.* https://techcrunch.com/2023/03/31/chatgpt-blocked-italy

European Commission (n.d.). *AI Act: Commission issues draft guidance and reporting template on serious AI incidents, and seeks stakeholders' feedback.* https://digital-strategy.ec.europa.eu/en/consultations/ai-act-commission-issues-draft-guidance-and-reporting-template-serious-ai-incidents-and-seeks

Iyer, V. (2025, March 4). *The evolution of IT operations and Opsgenie.* https://www.atlassian.com/blog/announcements/evolution-of-it-operations

Langfuse (n.d.). *Langfuse documentation.* https://langfuse.com/docs

### Sources cited in Chapter 11

The Register (2023, April 6). *Samsung reportedly leaked its own secrets through ChatGPT.* https://www.theregister.com/2023/04/06/samsung_reportedly_leaked_its_own

BerriAI (n.d.). *LiteLLM [Source code].* https://github.com/BerriAI/litellm

Portkey (n.d.). *Portkey (the page is now titled Prisma AIRS AI Gateway).* https://portkey.ai

Vercel (n.d.). *AI Gateway.* https://vercel.com/docs/ai-gateway

Amazon Web Services (n.d.). *Detect and filter harmful content by using Amazon Bedrock Guardrails.* https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails.html

NVIDIA (n.d.). *NeMo Guardrails [Source code].* https://github.com/NVIDIA-NeMo/Guardrails

Guardrails AI (n.d.). *Guardrails [Source code].* https://github.com/guardrails-ai/guardrails

Arize AI (n.d.). *Phoenix [Source code].* https://github.com/Arize-ai/phoenix

Microsoft (n.d.). *Region availability and service limits, Azure AI Content Safety.* https://learn.microsoft.com/en-us/azure/ai-services/content-safety/region-availability

Microsoft (n.d.). *Data, privacy, and security for AI Content Safety.* https://learn.microsoft.com/en-us/azure/foundry/responsible-ai/content-safety/data-privacy
