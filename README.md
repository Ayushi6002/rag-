# Cited & Validated RAG System (Single-Document Branch)

> **Single-Document Mode (`single-doc` branch):** Configured via `corpus.seed_only: true` in `config.yaml` to index and query **only** `data/raw/gen ai as a general purpose technology.pdf` (M. Leon, *Big Data Cogn. Comput.* 2026, 10, 69; 76 chunks) using separate paths under `data/single_doc/` so the 21-document index remains intact.
>
> **Single-Doc Offline Retrieval (21 answerable/partial questions, 27 abstain/clarify):**
> - `bm25`: Hit@5 `1.0000`, MRR `0.8810`, Full `20/21`, Mean `2.3 ms`
> - `vector`: Hit@5 `0.9524`, MRR `0.8468`, Full `18/21`, Mean `364.0 ms`
> - `hybrid`: Hit@5 `1.0000`, MRR `0.9087`, Full `19/21`, Mean `97.0 ms`
> - `hybrid_rerank`: Hit@5 `0.9524`, MRR `0.9143`, Full `19/21`, Mean `1666.7 ms`
>
> - **Hit@5:** Binary score (`1` if at least one expected page appears in the top 5 results, else `0`).
> - **Full hits:** Number of questions where *every* expected page appears in the top 5 results.
> - *Note:* Evaluating 21 questions over 76 chunks is a small, easy test and should not be over-interpreted as a hard benchmark.

A typed, modular Python Retrieval-Augmented Generation (RAG) system built with **FastAPI**, **PyMuPDF + pdfplumber**, **`sentence-transformers` (`BAAI/bge-base-en-v1.5`)**, **local Qdrant**, **BM25**, **cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`)**, and a swappable **LLM interface** (`GeminiProvider` + offline `MockLLMProvider`).

---

## Architecture

```mermaid
flowchart LR
    A["PDF Corpus (21 verified PDFs)"] --> B["Extraction\n(PyMuPDF + pdfplumber\nmixed 2-col + table QA)"]
    B --> C["Structured JSON\n(blocks, tables, equations;\nrefs & audit notes separate)"]
    C --> D["Section-Aware Chunker\n(NFKC, 300-400 tok,\nhard max 420, ~12% overlap)"]
    D --> E["Qdrant (local, Cosine)\n+ BGE-base-en-v1.5 (CPU)\n+ hash embedding cache"]
    D --> F["Persistent BM25 Index\n(decimal-preserving)"]
    Q["POST /query"] --> M{"Multi-part?\n(+ Eq/Table refs)"}
    M --> R1["BM25 (top 30)"]
    M --> R2["Vector Search (top 30)\n(BGE query instruction)"]
    R1 --> RRF["RRF Hybrid Fusion (k=60)"]
    R2 --> RRF
    RRF --> CE["Cross-Encoder Reranker\n(ms-marco-MiniLM-L-6-v2, <=512 pair)"]
    CE --> G["LLM Generator\n(Gemini / Mock,\nuntrusted XML delimiters)"]
    G --> V["Validator\n(schema, chunk_id, numbers,\npolarity, row/sent binding)"]
    V -- "fail (1 retry)" --> G
    V -- "answered / abstained /\nvalidation_rejected / provider_error" --> OUT["JSON Response"]
```

---

## Setup (Windows PowerShell + `uv`)

1. **Install dependencies (Python 3.13, locked in `uv.lock`):**
   ```powershell
   uv sync --extra dev --python 3.13
   ```

2. **Configure environment variables:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env` (never commit `.env`):
   ```env
   LLM_PROVIDER=gemini
   GEMINI_API_KEY=your_gemini_api_key_here
   GEMINI_MODEL=gemini-3.6-flash
   INGEST_API_TOKEN=change_me_ingest_token
   ```
   Precedence: **server process environment > `.env` > `config.yaml` > defaults**.

3. **Run tests & static checks (offline, mock-only — zero live API calls):**
   ```powershell
   uv run ruff check src tests
   uv run mypy src
   uv run pytest
   ```

---

## Pipeline Commands

| Step | Command |
|---|---|
| Seed extraction & Table 1–11 audit | `uv run python -m rag.extraction.seed_audit` |
| Corpus download & verification (21 PDFs) | `uv run python -m rag.corpus.build_corpus` |
| Full corpus extraction & chunking (≤420 tok) | `uv run python -m rag.chunking.pipeline` |
| Boilerplate cleanup + hash-cached re-ingest | `uv run python -m rag.store.cleanup_and_cache` |
| Phase 6 retrieval benchmark (15 frozen) | `uv run python -m rag.retrieval.benchmark` |
| Phase 7 10-case runner (resumable, `--cases`) | `uv run python -m rag.generation.run_10_cases --cases 1_factual` |
| Phase 9 offline 4-mode benchmark (48 frozen) | `uv run python -m rag.eval.run_phase9_retrieval` |
| Phase 9 resumable eval runner (`--mock` offline) | `uv run python -m rag.eval.run_phase9_eval --mock` |

---

## FastAPI Service & Windows PowerShell Examples

Start the API (loads models, Qdrant, and BM25 **once** at startup):
```powershell
uv run uvicorn rag.api.app:app --host 127.0.0.1 --port 8000
```

**`GET /health`:**
```powershell
curl.exe -s http://127.0.0.1:8000/health
```

**`POST /query`** (selectable `mode`: `bm25`, `vector`, `hybrid`, `hybrid_rerank`):
```powershell
curl.exe -s -X POST http://127.0.0.1:8000/query `
  -H "Content-Type: application/json" `
  -d "{\"question\":\"What is logistics managers' projected 2030 Disruption Index in Table 10?\",\"mode\":\"hybrid_rerank\",\"top_k\":5}"
```

Response statuses:
- `answered` (`200`): grounded answer with code-mapped `citations` (`chunk_id`, `doc_id`, `title`, `page`, `section`).
- `abstained` (`200`): `"I don't know based on the documents."` when unsupported.
- `validation_rejected` (`200`, `error_code: "validation_rejected"`): fallback after retry fails validation (distinct from abstention).
- `provider_error` (`429` for quota/rate limit, `503` for unavailable): safe public message — **never** leaks API keys or raw upstream errors.

**`POST /ingest`** (requires `X-Ingest-Token`; `409 Conflict` on concurrent runs):
```powershell
curl.exe -s -X POST http://127.0.0.1:8000/ingest `
  -H "Content-Type: application/json" `
  -H "X-Ingest-Token: change_me_ingest_token" `
  -d "{\"force_reembed\":false}"
```

---

## Evaluation Artifacts
- **Frozen Phase 6 tuning set (15 Qs):** [eval/phase6_retrieval_15.jsonl](eval/phase6_retrieval_15.jsonl)
- **Frozen Phase 9 held-out set (48 Qs, 4 × 12 categories):** [eval/phase9_questions_48.jsonl](eval/phase9_questions_48.jsonl)
- **SHA-256 freeze hash:** [eval/phase9_questions_48.sha256](eval/phase9_questions_48.sha256)
- **Phase 9 offline retrieval results:** `eval/phase9_retrieval_results.json`
- **Seed citation & Table 10 audit notes:** `data/corpus_manifest.json` and `data/extracted/gen_ai_as_a_general_purpose_technology.json` (`audit_notes`, kept separate from searchable chunks).

---

## Honest Limitations
1. **Chart data lost in image-heavy reports:** In the 457-page Stanford AI Index 2025 PDF, `192` sparse/chart-label grids across `153` pages were flagged as unreliable and excluded from the vector/BM25 index so junk cells wouldn't pollute retrieval. Page prose remains searchable (`153/153` pages retained), but numeric values embedded solely inside chart graphics are not extracted.
2. **Small evaluation set:** The held-out Phase 9 suite has `48` questions (`4` per category) across `21` open-access PDFs. Metrics are directional engineering checks, not statistically definitive benchmarks.
3. **Free-tier LLM quota & demand spikes:** Live Gemini runs (`gemini-3.8-flash` / `gemini-3.6-flash`) encountered `503 UNAVAILABLE` and `429 RESOURCE_EXHAUSTED` quota limits during testing. All runners are resumable, save atomically per question, respect `RetryInfo` delays, stop on daily quota exhaustion, and exclude `provider_error` rows from evaluation scores.
4. **CPU latency & single-process local Qdrant:** Local CPU reranking takes ~1–2.5s per query (`ms-marco-MiniLM-L-6-v2`). Local Qdrant holds an exclusive file lock, so only one server or CLI process should access `data/qdrant_db/` at a time.
5. **Seed paper source & math inconsistencies (audited, never altered):**
   - References `[4]`, `[10]`, `[12]`, `[31]` (Menlo Ventures figures), and `[53]` show citation mismatches/unverifiable claims recorded separately in `corpus_manifest.json`.
   - Table 10 (`p.19`) omits `S_{j,2030}` and `C_j`, and 4 of 8 occupations cannot be reproduced from Equation (7) (`p.15`) with weights `(0.4, 0.3, 0.2, 0.1)` under `[0, 1]` normalization.
   - 10 garbled equations / Table 3 formulas have manual visual transcriptions in `data/extracted/manual_overrides.json` (`verified_by_user: false`, not applied to searchable chunks until verified).
6. **Pre-existing warning:** `pytest-asyncio` emits a deprecation notice for unset `asyncio_default_fixture_loop_scope`; `sentence-transformers` emits a minor `get_sentence_embedding_dimension` rename warning.
