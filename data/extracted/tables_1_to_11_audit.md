# Tables 1–11 Extracted Audit — Generative AI as a General-Purpose Technology: Foundations, Applications, and Labor Market Implications Through 2030

Source: `gen ai as a general purpose technology.pdf` (26 pages)

## Table 1. Historical milestones in generative AI. (p. 4)
- ID: `table_1` | Method: `pdfplumber_whitespace_ruled`
- Shape: 4 cols × 5 body rows

| Year | Milestone | Description | Implications |
| --- | --- | --- | --- |
| 2013–2014 | GANs [1] | Introduced adversarial training between generator and discriminator networks. | Enabled realistic image synthesis and spurred research on adversarial games. |
| 2013–2014 | VAEs [2] | Formulated variational inference for latent variable models, maximizing a tractable evidence lower bound (ELBO). | Provided stochastic encoders/decoders for generative modeling and representation learning. |
| 2017 | Transformer [4] | Proposed self-attention mechanism with no recurrence; improved parallelism and performance on machine translation. | Became the foundation for large language models (LLMs) such as BERT [5] and the GPT series. |
| 2020 | Diffusion Models [3] | Introduced denoising diffusion probabilistic models that learn a reverse diffusion process. | Achieved high-fidelity image generation; later extended to latent diffusion [20]. |
| 2022 | Instruction-tuned LLMs | OpenAI’s InstructGPT used RLHF to align models with human instructions [6]. | Improved usefulness and reduced toxicity of LLM outputs; led to ChatGPT and similar assistants. |

## Table 2. Comparison of major generative models. (p. 6)
- ID: `table_2` | Method: `pdfplumber_whitespace_ruled`
- Shape: 4 cols × 5 body rows

| Model Class | Objective Function | Strengths | Limitations |
| --- | --- | --- | --- |
| GANs | Minimax game in Equation (1) between generator G and discriminator D | Produces sharp, realistic samples; flexible architectures; conditional generation possible | Training instability; mode collapse; difficulty estimating likelihood [1] |
| VAEs | Maximize ELBO in Equation (2); latent variable inference | Efficient learning and inference; continuous latent space enables interpolation; likelihood tractable | Tendency to produce blurry outputs; trade-off between reconstruction fidelity and latent regularization [2] |
| Diffusion | Minimize variational bound on negative log-likelihood; learn reverse denoising process | High sample quality; stable training; straightforward likelihood estimation | Slow sampling due to many timesteps; sensitive to variance schedule; computationally intensive [3] |
| Transformers (LLMs) | Next-token prediction using self-attention in Equation (3); pre-training on large corpora | Scalability; universal approximators of sequence data; strong zero-shot and few-shot performance | Resource intensive; susceptible to hallucination and bias; alignment challenges [4,21] |
| RLHF | Maximize expected human reward subject to KL regularization | Aligns outputs with human intent; reduces toxicity; improves usefulness | Requires costly human feedback; reward model may encode biases; may degrade base model quality [6,7] |

## Table 3. Selected evaluation metrics for generative models. (p. 8)
- ID: `table_3` | Method: `pdfplumber_whitespace_ruled`
- Shape: 3 cols × 5 body rows

| Metric | Formula | Interpretation |
| --- | --- | --- |
| Perplexity | (cid:16) 1 N (cid:17) ∑ exp − log p (x | x<t ) θ t N t=1 | Lower perplexity indicates better predictive performance for language models. |
| FID (Fréchet Inception Distance) | ∥2 (cid:0)Σ Σ 2(Σ Σ )1/2(cid:1) ∥µ − µ + Tr + − x g 2 x g x g | Measures similarity between real and generated feature distributions; lower values are better. |
| Inception Score | (cid:16) (cid:2) (cid:0) (cid:1)(cid:3)(cid:17) exp E KL p(y | x) ∥ p(y) x∼pg | Evaluates diversity and quality of generated images via an Inception classifier; higher is better. |
| BLEU | (cid:16) N (cid:17) ∑ BLEU = exp w log p n n n=1 | n-gram precision metric for machine translation and text generation; higher values indicate a closer match to reference texts. |
| ROUGE-L | (1 + β2) LCS(X, Y) F = LCS |X| + β2 |Y| | Measures the longest common subsequence overlap for summarization tasks; the higher the value, the better. |

## Table 4. Generative AI risk categories and mitigation actions. (p. 8)
- ID: `table_4` | Method: `pdfplumber_whitespace_ruled`
- Shape: 3 cols × 5 body rows

| Risk Category | Description | Recommended Mitigation |
| --- | --- | --- |
| Fairness | Models may perpetuate historical biases present in training data, leading to discriminatory outputs | Conduct bias audits; diversify and balance training datasets; implement fairness regularization or constraints. |
| Privacy | Generated outputs may memorize or leak sensitive personal information | Employ differential privacy, restrict training on protected data, and enforce data minimization and access controls. |
| Robustness | Generative models can produce unsafe or hallucinated content, or be susceptible to adversarial prompts | Adopt adversarial training, integrate guardrails and content filters, and implement uncertainty estimation and fallbacks to enhance security. |
| Transparency | Opaque generation processes and proprietary training data reduce user trust | Provide documentation, model cards, and transparency reports; offer explanations for model decisions; facilitate user feedback. |
| Security | Malicious actors may misuse generative models to automate scams, fraud, or misinformation | Monitor usage for potential abuse; implement usage policies and user verification procedures; align with regulatory standards while cooperating with law enforcement. |

## Table 5. Generative AI Adoption by demographic group (U.S., Aug 2024). (p. 10)
- ID: `table_5` | Method: `pdfplumber_whitespace_unruled`
- Shape: 3 cols × 13 body rows

| Group | At Work (%) | Daily Use (%) |
| --- | --- | --- |
| GENDER |  |  |
| Men | ∼32 | ∼12 |
| Women | ∼23 | ∼9 |
| AGE |  |  |
| Under 40 years | 34 | 11 |
| 50+ years | 17 | 5 |
| EDUCATION |  |  |
| Bachelor’s or higher | 40 | 14 |
| No college degree | 20 | 7 |
| OCCUPATION |  |  |
| Computer/Mathematical | 49.6 | 18 |
| Management | 49.0 | 16 |
| Blue collar | 22.1 | 6 |

## Table 6. Business adoption of AI and generative AI across countries. (p. 10)
- ID: `table_6` | Method: `pdfplumber_whitespace_ruled`
- Shape: 4 cols × 6 body rows

| Country | AI 2023 (%) | AI 2024 (%) | Generative AI Highlights |
| --- | --- | --- | --- |
| Canada | 6.1 | 10.6 | 9.3% used genAI in Q1 2024; 4.6% planned adoption |
| U.K. | 9.0 | 22.0 | ONS projects adoption will triple from 2023 to 2024 |
| United States | 4.2 | 8.3 | 8.3% used generative AI for production in Apr 2025; 10.9% plan adoption |
| Denmark | 16.0 | 25.0 | Communication sector exceeds 44% AI usage |
| Sweden | 15.0 | 24.0 | Two-thirds of ICT firms adopted AI in 2024 |
| Estonia | 10.0 | 27.0 | Adoption surged 2.7× after genAI release |

## Table 7. Representative use cases of generative AI across sectors. (p. 12)
- ID: `table_7` | Method: `pdfplumber_whitespace_ruled`
- Shape: 4 cols × 11 body rows

| Sector | Application | Benefits | Risks/Exposures |
| --- | --- | --- | --- |
| Customer operations | Chatbots and virtual assistants handle queries and generate responses. | Reduces workloads, improves response time, and personalizes support. | Hallucinations, privacy concerns, staff deskilling. |
| Marketing and sales | Generates marketing copy, emails, and ad creatives. | Boosts productivity, enables A/B testing, and personalizes at scale. | Bias, manipulation, compliance issues. |
| Software engineering | Code assistants autocomplete, generate boilerplate, and suggest fixes. | Speeds development, improves consistency. | Vulnerabilities, licensing issues, skill erosion. |
| Research and development | Molecular design, drug discovery, and material synthesis. | Accelerates discovery, and reduces lab costs. | Bias, ethical concerns, harmful agents. |
| Healthcare | Drafts notes, summarizes records, and assists in diagnosis. | Reduces admin burden, enhances decision support. | Hallucinations, privacy breaches, safety risks. |
| Finance | Summarizes reports, aids portfolio analysis, and generates scenarios. | Boosts efficiency, detects fraud patterns. | Model risk, regulation uncertainty. |
| Legal services | Drafts contracts, memos, and summarizes case law. | Saves time, expands access to justice. | Errors, privacy risks, and liability. |
| Logistics | Optimizes routing and scheduling, handles inquiries. | Improves efficiency, delivery accuracy. | Deskilling, uneven adoption. |
| Creative industries | Produces art, music, and designs. | Augments creativity, lowers entry barriers. | Copyright issues, artist displacement. |
| Education | Generates learning materials and tutoring support. | Improves access, frees instructor time. | Misinformation, bias, integrity risks. |
| Human resources | Writes job descriptions and screens résumés. | Speeds hiring, standardizes messaging. | Bias reproduction, privacy concerns. |

## Table 8. Extended sectoral use cases, economic potential, and adoption. (p. 14)
- ID: `table_8` | Method: `pdfplumber_whitespace_ruled`
- Shape: 4 cols × 6 body rows

| Sector | Expanded Applications | Value Potential and Adoption | Risks and Considerations |
| --- | --- | --- | --- |
| Manufacturing | Generative component design, process plan optimization, predictive maintenance, supply-chain simulation. | 51% adoption of code copilots; 31% for support chatbots. Investments rose from $2.3B (2023) to $13.8B (2024). 72% of leaders expect broader use [31]. | IP ambiguity, deskilling, design safety, and domain-expert dependence [30]. |
| Agriculture | Synthetic crop imagery, weather simulation, soil/nutrient modeling, protein design. | High value potential in yield and sustainability. Pilots ongoing; adoption limited by rural infrastructure. Estimated long-term value in hundreds of billions [32]. | Data scarcity, model bias, uneven access, and effects on smallholder livelihoods. |
| Energy | Forecasting, grid dispatch optimization, battery/catalyst design, virtual energy advisors. | Adoption is in its early stages, but promising for renewable integration. Dependent on climate alignment and regulatory clarity [26,34]. | Grid strain, rebound effects, opacity, and policy risk [33]. |
| Government | Chatbots, translation, policy drafting, comment summarization, and legal research. | Pilots launched in tax and legal systems. Efficiency potential in licensing and legislation workflows [35,36]. | Bias in decision making, accountability gaps, privacy/security concerns, and the need for human oversight [37]. |
| Science | Molecular and protein design, accelerated simulations, literature synthesis, and experimental code generation. | Enhances speed in drug discovery and materials science. Value manifests through faster innovation [38,41]. | Reproducibility issues, hallucination in synthesis, ethics in synthetic biology, credit assignment [26,39]. |
| Media | Art, music, journalism, VFX, dubbing, and co-creation. | Rapid adoption via accessible tools; reshaping platform economics and business models. | Copyright disputes, deepfakes, misinformation risks, and concerns about content authenticity [43,44]. |

## Table 9. Estimated generative AI disruption metrics by occupation (2025). (p. 18)
- ID: `table_9` | Method: `pdfplumber_whitespace_unruled`
- Shape: 4 cols × 8 body rows

| Occupation | Exposure E j (%) | Adoption A j,2025 (%) | Time Savings S j,2025 (%) |
| --- | --- | --- | --- |
| Software developers | 20 | 35 | 8 |
| Paralegals/assistants | 50 | 15 | 6 |
| Logistics managers | 90 | 30 | 5 |
| Claims adjusters | 70 | 25 | 7 |
| Personal financial advisors | 20 | 10 | 4 |
| Bus/truck mechanics | 0 | 5 | 1 |
| Clerical support workers | 82 | 20 | 6 |
| Data scientists | 15 | 50 | 10 |

## Table 10. Projected generative AI disruption index by occupation (2030). (p. 19)
- ID: `table_10` | Method: `pdfplumber_whitespace_unruled`
- Shape: 4 cols × 8 body rows

| Occupation | Exposure E j (%) | Adoption A j,2030 (%) | DI j,2030 |
| --- | --- | --- | --- |
| Software developers | 25 | 65 | 0.44 |
| Paralegals/assistants | 60 | 40 | 0.59 |
| Logistics managers | 95 | 60 | 0.77 |
| Claims adjusters | 75 | 50 | 0.68 |
| Personal financial advisors | 30 | 25 | 0.32 |
| Bus/truck mechanics | 0 | 10 | 0.06 |
| Clerical support workers | 85 | 50 | 0.71 |
| Data scientists | 20 | 80 | 0.35 |

## Table 11. Stakeholder-specific implications for generative AI governance and adoption. (p. 22)
- ID: `table_11` | Method: `pdfplumber_whitespace_ruled`
- Shape: 2 cols × 5 body rows

| Stakeholder | Key Implications |
| --- | --- |
| Policymakers | Mandate algorithmic impact assessments, energy and water usage reporting, and bias audits. Fund large-scale reskilling programs. Enact wage insurance and portable benefits. Balance innovation incentives with safeguards through adaptive regulation. |
| Firms and Employers | Align generative AI deployment with business objectives. Embed human oversight and context-aware evaluation. Retrain employees for augmented roles. Monitor bias, performance drift, and legal risks to ensure compliance. Adopt open innovation practices for safe technology integration. |
| Researchers and Scholars | Conduct longitudinal studies on productivity and inequality. Refine disruption metrics using granular task-level data. Explore fairness metrics for generative outputs. Contribute to interdisciplinary debates on IP, authorship, and liability. Develop benchmarks and best practices for empirical studies. |
| Technology Providers | Improve energy efficiency (e.g., through model sparsity and quantization). Support fairness audits and interpretability tools (e.g., ROLEX). Disclose model limitations and sources of training data. Engage in collaborative governance forums. |
| End Users and Institutions | Cultivate AI literacy and digital sobriety. Develop norms for responsible use of AI in education, healthcare, and law. Participate in audits, provide feedback, and demand transparency. Balance convenience with awareness of systemic risks. |

---
# Separate Audit Notes (Not Paper Claims)

- **[WARNING] audit_eq_garbled_eq_5** (p. 9, `equation_garbled`): Equation (5) on page 9 contains garbled math-font symbols/delimiters in extracted text.
- **[WARNING] audit_eq_garbled_eq_6** (p. 9, `equation_garbled`): Equation (6) on page 9 contains garbled math-font symbols/delimiters in extracted text.
- **[WARNING] audit_eq_garbled_eq_8** (p. 16, `equation_garbled`): Equation (8) on page 16 contains garbled math-font symbols/delimiters in extracted text.
- **[ERROR] audit_table10_eq7_inconsistency** (p. 19, `equation_inconsistency`): Table 10 DI_{j,2030} values may not follow from Equation (7) with stated weights (0.4, 0.3, 0.2, 0.1): S_{j,2030} and C_j are omitted from Table 10, and for 4 of 8 occupations the implied residual (0.2*S - 0.1*C) exceeds +0.20 (impossible if S, C are normalized to [0, 1]).
- **[WARNING] audit_eq_garbled_eq_3** (p. 5, `equation_garbled`): Equation (3) on page 5 has flattened fraction layout and a stray '!' character from a LaTeX big delimiter in PyMuPDF text extraction.
- **[WARNING] audit_eq_garbled_eq_10** (p. 21, `equation_garbled`): Equation (10) on page 21 dropped the 'DP =' prefix and absolute-value bars |...| during block-level extraction (rendered as control chars in raw text).
- **[INFO] audit_eq_duplicate_6_8** (p. 16, `equation_inconsistency`): Equation (8) on page 16 repeats the same logistic adoption formula already defined as Equation (6) on page 9.
