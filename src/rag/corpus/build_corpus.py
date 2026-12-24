"""Build and verify the ≥20 open-access PDF corpus and claim-audit manifest."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx

from rag.config import load_settings, to_project_relative
from rag.corpus.downloader import compute_sha256, download_and_verify, verify_pdf_file
from rag.corpus.schemas import (
    ClaimAuditEntry,
    CorpusDocument,
    CorpusManifest,
    DownloadFailure,
)
from rag.logging_utils import get_logger

logger = get_logger("corpus.build")


@dataclass(frozen=True)
class CandidatePDF:
    doc_id: str
    filename: str
    title: str
    authors: list[str]
    year: int
    category: str
    source_url: str
    license_label: str


CANDIDATES: list[CandidatePDF] = [
    # --- Primary requested sources ---
    CandidatePDF(
        doc_id="vaswani_2017_attention",
        filename="vaswani_2017_attention_is_all_you_need.pdf",
        title="Attention Is All You Need",
        authors=["Ashish Vaswani", "Noam Shazeer", "Niki Parmar", "Jakob Uszkoreit"],
        year=2017,
        category="genai_foundation",
        source_url="https://arxiv.org/pdf/1706.03762.pdf",
        license_label="arXiv perpetual non-exclusive license",
    ),
    CandidatePDF(
        doc_id="eloundou_2023_gpts_are_gpts",
        filename="eloundou_2023_gpts_are_gpts.pdf",
        title="GPTs are GPTs: An Early Look at the Labor Market Impact Potential",
        authors=["Tyna Eloundou", "Sam Manning", "Pamela Mishkin", "Daniel Rock"],
        year=2023,
        category="labor_market",
        source_url="https://arxiv.org/pdf/2303.10130.pdf",
        license_label="arXiv perpetual non-exclusive license",
    ),
    CandidatePDF(
        doc_id="stanford_ai_index_2025",
        filename="stanford_ai_index_report_2025.pdf",
        title="The AI Index 2025 Annual Report",
        authors=["Nestor Maslej", "Loredana Fattorini", "Raymond Perrault", "Stanford"],
        year=2025,
        category="adoption_report",
        source_url="https://arxiv.org/pdf/2504.07139.pdf",
        license_label="CC BY-ND 4.0 (arXiv distribution)",
    ),
    CandidatePDF(
        doc_id="bick_2024_rapid_adoption",
        filename="bick_blandin_deming_2024_rapid_adoption_genai.pdf",
        title="The Rapid Adoption of Generative AI",
        authors=["Alexander Bick", "Adam Blandin", "David J. Deming"],
        year=2024,
        category="adoption_report",
        source_url="https://www.nber.org/system/files/working_papers/w32966/w32966.pdf",
        license_label="NBER Working Paper (open access)",
    ),
    CandidatePDF(
        doc_id="acemoglu_2024_macro_ai",
        filename="acemoglu_2024_simple_macroeconomics_of_ai.pdf",
        title="The Simple Macroeconomics of AI",
        authors=["Daron Acemoglu"],
        year=2024,
        category="labor_market",
        source_url="https://www.nber.org/system/files/working_papers/w32487/w32487.pdf",
        license_label="NBER Working Paper (open access)",
    ),
    CandidatePDF(
        doc_id="brynjolfsson_2023_genai_at_work",
        filename="brynjolfsson_2023_generative_ai_at_work.pdf",
        title="Generative AI at Work",
        authors=["Erik Brynjolfsson", "Danielle Li", "Lindsey R. Raymond"],
        year=2023,
        category="labor_market",
        source_url="https://www.nber.org/system/files/working_papers/w31161/w31161.pdf",
        license_label="NBER Working Paper (open access)",
    ),
    CandidatePDF(
        doc_id="brynjolfsson_2023_genai_at_work_arxiv",
        filename="brynjolfsson_2023_generative_ai_at_work_arxiv.pdf",
        title="Generative AI at Work",
        authors=["Erik Brynjolfsson", "Danielle Li", "Lindsey R. Raymond"],
        year=2023,
        category="labor_market",
        source_url="https://arxiv.org/pdf/2304.11771.pdf",
        license_label="arXiv perpetual non-exclusive license",
    ),
    CandidatePDF(
        doc_id="rackauckas_2024_rag_fusion",
        filename="rackauckas_2024_rag_fusion.pdf",
        title="RAG-Fusion: a New Take on Retrieval-Augmented Generation",
        authors=["Zackary Rackauckas"],
        year=2024,
        category="rag_foundation",
        source_url="https://arxiv.org/pdf/2402.03367.pdf",
        license_label="arXiv perpetual non-exclusive license",
    ),
    # --- RAG foundations & security ---
    CandidatePDF(
        doc_id="lewis_2020_rag",
        filename="lewis_2020_rag_knowledge_intensive_nlp.pdf",
        title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        authors=["Patrick Lewis", "Ethan Perez", "Aleksandra Piktus"],
        year=2020,
        category="rag_foundation",
        source_url="https://arxiv.org/pdf/2005.11401.pdf",
        license_label="arXiv perpetual non-exclusive license",
    ),
    CandidatePDF(
        doc_id="karpukhin_2020_dpr",
        filename="karpukhin_2020_dense_passage_retrieval.pdf",
        title="Dense Passage Retrieval for Open-Domain Question Answering",
        authors=["Vladimir Karpukhin", "Barlas Oguz", "Sewon Min"],
        year=2020,
        category="rag_foundation",
        source_url="https://arxiv.org/pdf/2004.04906.pdf",
        license_label="arXiv perpetual non-exclusive license",
    ),
    CandidatePDF(
        doc_id="gao_2023_rag_survey",
        filename="gao_2023_rag_survey.pdf",
        title="Retrieval-Augmented Generation for Large Language Models: A Survey",
        authors=["Yunfan Gao", "Yun Xiong", "Xinyu Gao"],
        year=2023,
        category="rag_foundation",
        source_url="https://arxiv.org/pdf/2312.10997.pdf",
        license_label="arXiv perpetual non-exclusive license",
    ),
    CandidatePDF(
        doc_id="es_2023_ragas",
        filename="es_2023_ragas_evaluation.pdf",
        title="RAGAS: Automated Evaluation of Retrieval Augmented Generation",
        authors=["Shahul Es", "Jithin James", "Luis Espinosa-Anke", "Steven Schockaert"],
        year=2023,
        category="rag_foundation",
        source_url="https://arxiv.org/pdf/2309.15217.pdf",
        license_label="arXiv perpetual non-exclusive license",
    ),
    CandidatePDF(
        doc_id="liu_2023_lost_in_the_middle",
        filename="liu_2023_lost_in_the_middle.pdf",
        title="Lost in the Middle: How Language Models Use Long Contexts",
        authors=["Nelson F. Liu", "Kevin Lin", "John Hewitt"],
        year=2023,
        category="rag_foundation",
        source_url="https://arxiv.org/pdf/2307.03172.pdf",
        license_label="arXiv perpetual non-exclusive license",
    ),
    CandidatePDF(
        doc_id="xiao_2023_bge_cpack",
        filename="xiao_2023_bge_cpack_embeddings.pdf",
        title="C-Pack: Packaged Resources To Advance General Chinese Embedding",
        authors=["Shitao Xiao", "Zheng Liu", "Peitian Zhang", "Niklas Muennighoff"],
        year=2023,
        category="rag_foundation",
        source_url="https://arxiv.org/pdf/2309.07597.pdf",
        license_label="arXiv perpetual non-exclusive license",
    ),
    CandidatePDF(
        doc_id="perez_2022_ignore_previous_prompt",
        filename="perez_ribeiro_2022_ignore_previous_prompt.pdf",
        title="Ignore Previous Prompt: Attack Techniques For Language Models",
        authors=["Fábio Perez", "Ian Ribeiro"],
        year=2022,
        category="rag_security",
        source_url="https://arxiv.org/pdf/2211.09527.pdf",
        license_label="arXiv perpetual non-exclusive license",
    ),
    # --- Generative AI foundations (referenced by seed paper) ---
    CandidatePDF(
        doc_id="goodfellow_2014_gans",
        filename="goodfellow_2014_generative_adversarial_nets.pdf",
        title="Generative Adversarial Nets",
        authors=["Ian J. Goodfellow", "Jean Pouget-Abadie", "Mehdi Mirza"],
        year=2014,
        category="genai_foundation",
        source_url="https://arxiv.org/pdf/1406.2661.pdf",
        license_label="arXiv perpetual non-exclusive license",
    ),
    CandidatePDF(
        doc_id="kingma_2013_vae",
        filename="kingma_welling_2013_auto_encoding_vb.pdf",
        title="Auto-Encoding Variational Bayes",
        authors=["Diederik P. Kingma", "Max Welling"],
        year=2013,
        category="genai_foundation",
        source_url="https://arxiv.org/pdf/1312.6114.pdf",
        license_label="arXiv perpetual non-exclusive license",
    ),
    CandidatePDF(
        doc_id="ho_2020_ddpm",
        filename="ho_2020_denoising_diffusion.pdf",
        title="Denoising Diffusion Probabilistic Models",
        authors=["Jonathan Ho", "Ajay Jain", "Pieter Abbeel"],
        year=2020,
        category="genai_foundation",
        source_url="https://arxiv.org/pdf/2006.11239.pdf",
        license_label="arXiv perpetual non-exclusive license",
    ),
    CandidatePDF(
        doc_id="rombach_2021_latent_diffusion",
        filename="rombach_2021_latent_diffusion.pdf",
        title="High-Resolution Image Synthesis with Latent Diffusion Models",
        authors=["Robin Rombach", "Andreas Blattmann", "Dominik Lorenz"],
        year=2021,
        category="genai_foundation",
        source_url="https://arxiv.org/pdf/2112.10752.pdf",
        license_label="arXiv perpetual non-exclusive license",
    ),
    CandidatePDF(
        doc_id="ouyang_2022_instructgpt",
        filename="ouyang_2022_instructgpt_rlhf.pdf",
        title="Training language models to follow instructions with human feedback",
        authors=["Long Ouyang", "Jeff Wu", "Xu Jiang"],
        year=2022,
        category="genai_foundation",
        source_url="https://arxiv.org/pdf/2203.02155.pdf",
        license_label="arXiv perpetual non-exclusive license",
    ),
    CandidatePDF(
        doc_id="devlin_2018_bert",
        filename="devlin_2018_bert.pdf",
        title="BERT: Pre-training of Deep Bidirectional Transformers",
        authors=["Jacob Devlin", "Ming-Wei Chang", "Kenton Lee", "Kristina Toutanova"],
        year=2018,
        category="genai_foundation",
        source_url="https://arxiv.org/pdf/1810.04805.pdf",
        license_label="arXiv perpetual non-exclusive license",
    ),
    CandidatePDF(
        doc_id="brown_2020_gpt3",
        filename="brown_2020_language_models_few_shot.pdf",
        title="Language Models are Few-Shot Learners",
        authors=["Tom B. Brown", "Benjamin Mann", "Nick Ryder"],
        year=2020,
        category="genai_foundation",
        source_url="https://arxiv.org/pdf/2005.14165.pdf",
        license_label="arXiv perpetual non-exclusive license",
    ),
    CandidatePDF(
        doc_id="chen_2021_codex",
        filename="chen_2021_evaluating_llms_code.pdf",
        title="Evaluating Large Language Models Trained on Code",
        authors=["Mark Chen", "Jerry Tworek", "Heewoo Jun"],
        year=2021,
        category="genai_foundation",
        source_url="https://arxiv.org/pdf/2107.03374.pdf",
        license_label="arXiv perpetual non-exclusive license",
    ),
]


def build_claim_audit(extracted_seed_path: Path) -> list[ClaimAuditEntry]:
    """Build claim-vs-source audit entries for seed references 4, 10, 12, and 53."""
    seed_data = json.loads(extracted_seed_path.read_text(encoding="utf-8"))
    refs = {
        int(r["ref_number"]): str(r["text"])
        for r in seed_data["references"]
        if r["ref_number"]
    }

    return [
        ClaimAuditEntry(
            ref_number=4,
            seed_claim_quote=(
                "2017 Transformer [4] Proposed self-attention mechanism with no recurrence; "
                "Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) V [4]."
            ),
            seed_pages=[1, 3, 4, 5, 6],
            cited_reference_text=refs.get(4, "MISSING"),
            cited_source_actual_topic=(
                "Video frame interpolation using channel attention (Choi et al., AAAI 2020)."
            ),
            verdict="unsupported",
            evidence=(
                "Reference [4] cites Choi et al. (2020), 'Channel Attention Is All You Need "
                "for Video Frame Interpolation' (AAAI 2020, pp. 10663-10671), not the 2017 "
                "Transformer paper introducing self-attention for sequence/machine translation. "
                "Likely title-substring collision ('Attention Is All You Need')."
            ),
            suggested_better_source=(
                "Vaswani, A. et al. (2017). Attention Is All You Need. arXiv:1706.03762."
            ),
            in_corpus_doc_id="vaswani_2017_attention",
        ),
        ClaimAuditEntry(
            ref_number=10,
            seed_claim_quote=(
                "The St. Louis Fed [10] reports that the use of generative AI is associated "
                "with greater time savings in computer and mathematical occupations."
            ),
            seed_pages=[2, 15],
            cited_reference_text=refs.get(10, "MISSING"),
            cited_source_actual_topic=(
                "Literature review on generative AI and work productivity in Sustainability "
                "(Al Naqbi, Bahroun & Ahmed, 2024; MDPI Sustainability 16, 1166)."
            ),
            verdict="unverifiable",
            evidence=(
                "Seed p. 15 attributes the claim specifically to 'The St. Louis Fed [10]', "
                "but reference [10] points to an unrelated Sustainability literature review "
                "whose full text is not in our local corpus. Because the full text of Al Naqbi "
                "et al. (2024) was not downloaded/inspected here, it is marked unverifiable "
                "for whether it mentions St. Louis Fed findings, while clearly mismatched as "
                "the primary St. Louis Fed source."
            ),
            suggested_better_source=(
                "Bick, A., Blandin, A., & Deming, D. J. (2024). The Rapid Adoption of "
                "Generative AI. NBER Working Paper 32966 / Federal Reserve Bank of St. Louis."
            ),
            in_corpus_doc_id="bick_2024_rapid_adoption",
        ),
        ClaimAuditEntry(
            ref_number=12,
            seed_claim_quote=(
                "Canada 9.3% / UK ONS 9%->22% / US Census 8.3% / Southern Europe <10% / "
                "'2025 update of the OECD ICT Access and Usage by Businesses database [12]'."
            ),
            seed_pages=[2, 10, 17],
            cited_reference_text=refs.get(12, "MISSING"),
            cited_source_actual_topic=(
                "Rural e-governance ICT adoption challenges in Information Systems Journal "
                "(Shou, Jia, Yu & Wu, 2024, ISJ 35, 247-278)."
            ),
            verdict="unsupported",
            evidence=(
                "Reference [12] is Shou et al. (2024) on ICT use for rural e-governance "
                "(an ecology perspective in Inf. Syst. J.), not the OECD ICT Access and Usage "
                "by Businesses database or Statistics Canada / ONS / U.S. Census business "
                "AI adoption statistics. Classic keyword collision on 'ICT'."
            ),
            suggested_better_source=(
                "OECD ICT Access and Usage by Businesses database (2025 update); "
                "U.S. Census BTOS; UK ONS; Statistics Canada."
            ),
            in_corpus_doc_id=None,
        ),
        ClaimAuditEntry(
            ref_number=53,
            seed_claim_quote=(
                "(a) p.17: clerical workers face 24% of tasks in the high exposure category, "
                "most occupations <4% [53]. (b) p.20: global data center electricity use is "
                "expected to exceed 1000 TWh by 2026 [53]."
            ),
            seed_pages=[17, 20],
            cited_reference_text=refs.get(53, "MISSING"),
            cited_source_actual_topic=(
                "Enterprise sustainable use of generative AI via resource consumption "
                "optimization (Antoniuk & Koliada, 2025, East.-Eur. J. Enterp. Technol. 3, 68-77)."
            ),
            verdict="unverifiable",
            evidence=(
                "Reference [53] is a 2025 paper on enterprise AI resource optimization whose "
                "full text is not in our local corpus. Without inspecting its text, we cannot "
                "verify whether it cites the 1000 TWh figure on p. 20; however, the p. 17 "
                "occupational task-exposure statistic (24% vs <4%) clearly belongs to ILO "
                "labor-exposure research rather than a resource-optimization paper."
            ),
            suggested_better_source=(
                "p.17: Gmyrek, Berg & Bescond (2023), ILO Working Paper 96; "
                "p.20: IEA Electricity 2024 report."
            ),
            in_corpus_doc_id=None,
        ),
    ]


def build_corpus_manifest() -> CorpusManifest:
    """Download/verify corpus PDFs, keep seed intact, and write data/corpus_manifest.json."""
    settings = load_settings()
    raw_dir = settings.paths.raw_dir
    seed_pdf = settings.paths.seed_pdf
    now_iso = datetime.now(UTC).isoformat()

    documents: list[CorpusDocument] = []
    failures: list[DownloadFailure] = []

    # 1. Record the seed PDF without modifying it.
    ok, pages, t_ok, a_ok, note = verify_pdf_file(
        seed_pdf,
        "Generative AI as a General-Purpose Technology",
        ["Maikel Leon"],
    )
    documents.append(
        CorpusDocument(
            doc_id="gen_ai_as_a_general_purpose_technology",
            filename=seed_pdf.name,
            local_path=to_project_relative(seed_pdf),
            title=(
                "Generative AI as a General-Purpose Technology: Foundations, Applications, "
                "and Labor Market Implications Through 2030"
            ),
            authors=["Maikel Leon"],
            year=2026,
            category="seed",
            source_url="local://data/raw/gen ai as a general purpose technology.pdf",
            license="CC BY 4.0 (MDPI)",
            sha256=compute_sha256(seed_pdf),
            size_bytes=seed_pdf.stat().st_size,
            page_count=pages,
            download_date=now_iso,
            is_seed=True,
            verified_pdf=ok,
            title_match=t_ok,
            author_match=a_ok,
            verification_notes=note,
        )
    )

    # 2. Download and verify open-access candidates.
    timeout = httpx.Timeout(60.0, connect=20.0)
    with httpx.Client(timeout=timeout) as client:
        for cand in CANDIDATES:
            doc, fail = download_and_verify(
                client=client,
                raw_dir=raw_dir,
                doc_id=cand.doc_id,
                filename=cand.filename,
                title=cand.title,
                authors=cand.authors,
                year=cand.year,
                category=cand.category,
                source_url=cand.source_url,
                license_label=cand.license_label,
            )
            if doc is not None:
                documents.append(doc)
            if fail is not None:
                failures.append(fail)

    seed_json = settings.paths.extracted_dir / "gen_ai_as_a_general_purpose_technology.json"
    claim_audit = build_claim_audit(seed_json) if seed_json.exists() else []

    # Link replacements for logged NBER 403 failures where open-access arXiv versions succeeded.
    doc_ids = {d.doc_id for d in documents}
    for fail in failures:
        if (
            fail.candidate_id == "brynjolfsson_2023_genai_at_work"
            and "brynjolfsson_2023_genai_at_work_arxiv" in doc_ids
        ):
            fail.replacement_id = "brynjolfsson_2023_genai_at_work_arxiv"

    manifest = CorpusManifest(
        generated_at=now_iso,
        total_verified_pdfs=len(documents),
        documents=documents,
        failures=failures,
        claim_audit=claim_audit,
    )

    manifest_path = settings.paths.corpus_manifest
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    logger.info(
        "Wrote manifest %s: %d verified PDFs, %d failures, %d claim audit entries",
        manifest_path,
        len(documents),
        len(failures),
        len(claim_audit),
    )
    return manifest


if __name__ == "__main__":
    result = build_corpus_manifest()
    print(f"Total verified PDFs: {result.total_verified_pdfs}")
    print(f"Failures logged: {len(result.failures)}")
    print("\n=== VERIFIED DOCUMENTS ===")
    for d in result.documents:
        print(
            f"  - {d.doc_id} | {d.year} | {d.page_count}p | "
            f"{d.size_bytes // 1024}KB | {d.category} | {d.filename}"
        )
    if result.failures:
        print("\n=== FAILURES ===")
        for f in result.failures:
            print(f"  - {f.candidate_id} ({f.http_status}): {f.reason}")
    print("\n=== CLAIM AUDIT ===")
    for c in result.claim_audit:
        print(f"  - [{c.ref_number}] {c.verdict.upper()} (pages {c.seed_pages})")
