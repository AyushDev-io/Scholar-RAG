# ScholarRAG

> **Evaluated Hybrid RAG Research Workspace for Grounded Question Answering over ML Research Papers**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![React 19](https://img.shields.io/badge/Frontend-React%20%2B%20TypeScript-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant%20Persistent-DC382D?logo=qdrant&logoColor=white)](https://qdrant.tech/)
[![Embeddings](https://img.shields.io/badge/Embeddings-BAAI%2Fbge--base--en--v1.5-blue)](https://huggingface.co/BAAI/bge-base-en-v1.5)
[![LLM](https://img.shields.io/badge/Local%20LLM-Ollama%20Qwen%202.5%203B-black)](https://ollama.ai/)
[![Tests](https://img.shields.io/badge/Tests-92%20Passing-brightgreen?logo=pytest&logoColor=white)](https://docs.pytest.org/)

ScholarRAG is an offline-first, full-stack Retrieval-Augmented Generation (RAG) research assistant over machine learning papers. It pairs a **Hybrid Sparse-Dense Retrieval** pipeline (`BAAI/bge-base-en-v1.5` + `BM25Okapi` via Reciprocal Rank Fusion) and local **Qwen 2.5 3B** generation (`Ollama`) with a **React + TypeScript + Tailwind + shadcn/ui** three-region research workspace, deterministic citation validation (`[Doc X | ID: <arxiv_id>#<chunk_id>]`), and conservative `INSUFFICIENT_EVIDENCE` abstention.

---

## 1. System Architecture

ScholarRAG separates offline ingestion, hybrid retrieval, grounded generation/verification, and the Starlette + React web layer:

```mermaid
flowchart LR
    subgraph Ingestion["Offline Ingestion & Indexing"]
        direction TB
        PDF["arXiv PDFs (30 Papers)"] --> Parse["PDFParser (PyMuPDF + Cleaner)"]
        Parse --> Chunk["TokenChunker (512 size / 64 overlap)"]
        Chunk --> Embed["BGEEmbedder (bge-base-en-v1.5, 768d)"]
        Embed --> Qdrant[("Qdrant Local Store (1,924 Chunks)")]
        Qdrant --> BM25Idx["In-Memory BM25 Index (Excludes References)"]
    end

    subgraph Query["Online Query, Generation & Verification"]
        direction TB
        Q["User Query"] --> Dense["Dense Search (Top-20)"]
        Q --> Sparse["BM25 Search (Top-20)"]
        Dense --> RRF["Reciprocal Rank Fusion (k=60, Top-K)"]
        Sparse --> RRF
        RRF --> Rerank["Optional Cross-Encoder Reranker"]
        Rerank --> Budget["Context Budgeter (3,200 Token Cap)"]
        Budget --> LLM["Local Qwen 2.5 3B (Ollama, 4,096 ctx)"]
        LLM --> Gate{"Output Type"}
        Gate -->|"Unanswerable"| Refusal["INSUFFICIENT_EVIDENCE"]
        Gate -->|"Answer"| Val["Citation Validator (Level 1 & Level 2)"]
        Val --> Recon["Display-Layer Index Reconciler"]
    end

    subgraph Web["Public Web Layer (Starlette ASGI + React SPA)"]
        direction TB
        API["api/server.py (/api/query/stream SSE, /api/papers, /api/overview)"]
        UI["React + Vite + Tailwind + shadcn/ui Workspace"]
        API <--> UI
    end

    Qdrant -.-> Dense
    BM25Idx -.-> Sparse
    Query <--> API
```

### Core Subsystems

- **Ingestion (`ingestion/`):** `PDFParser` extracts section-segmented text while preserving `References` for traceability; `DenseRetriever` and `BM25Retriever` exclude `References` at search/index time. `TokenChunker` slices sections by model token count (capped at `510` effective tokens, `64` overlap) and assigns deterministic SHA-256 chunk IDs (`<arxiv_id>#c<idx>_<hash>`).
- **Hybrid Retrieval (`retrieval/`):** Fuses top-20 cosine matches from local Qdrant and top-20 lexical hits from an inverted-postings `BM25Okapi` index via RRF ($k=60$). `cross-encoder/ms-marco-MiniLM-L-6-v2` is available as an opt-in second-stage reranker.
- **Grounded Generation & Audit (`generation/`, `scripts/query.py`):** `GroundedAnswerGenerator` packs retrieved chunks into a configurable token budget (default `3,200` tokens inside a `4,096` context window), detects refusals, validates citations at Level 1 (syntax, bounds, chunk ID alignment) and Level 2 (content-word Jaccard overlap, keeping Level 3 explicitly `not_evaluated`), and reconciles ordinal `Doc X` swaps at display time.
- **HTTP/SSE API Bridge (`api/`):** Lightweight Starlette + Uvicorn ASGI server exposing `/api/health`, `/api/settings`, `/api/papers`, `/api/overview`, `/api/query`, and real-time 5-stage `/api/query/stream` SSE events—with configurable CORS, per-IP rate limiting, security headers, sanitized error responses, and production `frontend/dist/` SPA serving.
- **Web Workspace (`frontend/`):** Three-region desktop layout (`240px` collapsible navigation sidebar, flexible research workspace, `340px` collapsible evidence explorer) with full Dark (`#111827`) and Light (`#F8FAFC`) theme support, responsive tablet/mobile drawers, and 6 dedicated screens.

For detailed data models and prompt specifications, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 2. Web Workspace & Feature Overview

| Screen | Key Capabilities |
| :--- | :--- |
| **Home / New Research Query** | Focused query composer (`Enter` to submit), active retrieval parameter summary, verified corpus stats (`30` papers, `1,924` chunks, hybrid retrieval), and frozen benchmark preset prompts (`F001`, `M004`, `U001`, `F002`). |
| **Research Answer Workspace** | Live 5-stage SSE pipeline progress (`Understanding question` → `Retrieving relevant research` → `Preparing evidence` → `Generating response` → `Validating citations`), structured response with clickable reconciled inline citations, Level 1/2/3 verification strip, copy-answer button, dedicated `INSUFFICIENT_EVIDENCE` abstention banner, and actionable error states. |
| **Evidence Explorer (Right Panel)** | Independently scrollable inspector with **Retrieved Sources** + **Source Preview** (full supporting text, authors, section/pages, `Copy ID`, arXiv link, modality scores, mapped claims), **Retrieval Pipeline** summary, and **Details** (citation audit table + token budget). Clicking any inline citation scrolls to and highlights its evidence card. |
| **Retrieval Inspector** | 5-stage interactive breakdown showing real captured candidates and timings for: (1) Dense BGE cosine search, (2) Sparse BM25Okapi scores, (3) Hybrid RRF ranks/scores, (4) Optional Cross-Encoder logits, and (5) Final Context Budgeter (included vs. omitted chunks). |
| **Paper Library** | Read-only 30-paper corpus browser with live search across titles, authors, arXiv IDs, and abstracts, primary-category filter pills, per-paper indexed/body chunk counts, expandable abstracts, and arXiv PDF links. |
| **System Overview** | Offline evaluation dashboard explicitly segregated into **Retrieval Evaluation** (50 answerable queries, 16-config ablation matrix) and **Generation & Citation Evaluation** (75 queries), with clear offline benchmark disclosure. |
| **Settings** | Persisted Dark/Light theme switcher, supported backend query controls (`top_k` `3–20`, cross-encoder toggle, `max_context_tokens` `1,200–4,800`), read-only model/Qdrant runtime inspection, and local query history reset. |

---

## 3. Project Snapshots

### Three-Region Workspace Architecture

```text
+---------------------------------------------------------------------------------------------------+
| [≡] Home > Research Assistant                                    [● System ready]  [☀/☾]  [Panel] |
+-------------------+-----------------------------------------------------------+-------------------+
| ScholarRAG        |  [User] What is Low-Rank Adaptation (LoRA)...             | Evidence (10)     |
| [+ New Query]     |                                                           | [Sources|Pipe|Det]|
|                   |  Answer                 [✓ Citations verified] [Copy]     |                   |
| ▾ Recent Queries  |  LoRA freezes pre-trained weights and injects low-rank    | [1] MaLoRA (0.032)|
|   • LoRA eff...   |  trainable matrices [Doc 1].                            | [2] ...           |
| ⚙ Retrieval Insp. |                                                           | ----------------- |
| 📖 Paper Library  |  L1: 2/2 · L2: 100% · L3: not_evaluated · 190ms / 24s     | Source Preview    |
| 📊 System Overv.  |                                                           | arXiv:2611.14397  |
| ⚙ Settings        |  Supporting Evidence                                      | Full chunk text.. |
| ----------------- |  [1] A Margin Perspective on LoRA...                      | RRF · Dense · BM25|
| Theme: [Dark/Lt]  |                                                           |                   |
| 30 Papers · 1,924 |  [ Ask another research question...                [Ask] ]  | Mapped Claims     |
+-------------------+-----------------------------------------------------------+-------------------+
```

### Web Interface Snapshots

All screenshots below were captured directly from the live local ScholarRAG React + TypeScript UI connected to the Starlette API (`storage/qdrant/` with `1,924` indexed chunks and local Ollama `qwen2.5:3b`).

#### Home / New Research Query (Dark Theme)
![ScholarRAG Home Workspace](docs/assets/home-dark.png)
*Minimal landing workspace with active retrieval parameter summary (`Top-10 · Hybrid RRF · 3,200 tok`), collapsible sidebar, empty Evidence Explorer, and `scholarrag_eval_v1` benchmark prompt cards.*

#### Research Answer Workspace & Evidence Explorer
![ScholarRAG Answer Workspace](docs/assets/answer-workspace.png)
*Grounded answer for `F001` (LoRA) displaying verified clickable inline citations (`Doc 1`, `Doc 2`), `Citations verified` status, and synchronized right-hand Evidence Explorer with Hybrid RRF scores and Source Preview.*

#### Retrieval Inspector (5-Stage Pipeline Transparency)
![ScholarRAG Retrieval Inspector](docs/assets/retrieval-inspector.png)
*Interactive pipeline inspector exposing per-candidate Dense cosine (`0.8514`), Sparse BM25 (`26.04`), and Hybrid RRF (`0.032787`) ranks and scores alongside `Highlight in Evidence Panel` navigation.*

#### Paper Library (30-Paper arXiv Corpus)
![ScholarRAG Paper Library](docs/assets/paper-library.png)
*Read-only academic corpus browser with search across titles, authors, arXiv IDs, and abstracts, primary-category filter pills, and indexed/body chunk breakdowns.*

#### System Overview & Benchmark Ablation Dashboard
![ScholarRAG System Overview](docs/assets/system-overview.png)
*Offline benchmark dashboard clearly distinguishing `scholarrag_eval_v1_frozen` corpus composition (`30` single-hop, `20` multi-chunk, `25` unanswerable) and Retrieval Evaluation (`Recall@10: 91%`, `MRR: 0.7473`, `Complete@10: 84%`).*

<details>
<summary><strong>Additional Screenshots: 16-Config Ablation Table &amp; Settings (Dark / Light Themes)</strong></summary>

##### Retrieval Ablation Study (16 Evaluated Configurations)
![ScholarRAG Ablation Table](docs/assets/system-overview-ablation.png)

##### Settings — Dark Theme
![ScholarRAG Settings Dark](docs/assets/settings-dark.png)

##### Settings — Light Theme
![ScholarRAG Settings Light](docs/assets/settings-light.png)

</details>

### Live CLI & Verification Output Snapshots

Captured directly from executing ScholarRAG against the local Qdrant store (`1,924` chunks) and Ollama (`qwen2.5:3b`):

<details>
<summary><strong>Snapshot 1: Live End-to-End Streaming Pipeline (Unanswerable Control U001)</strong></summary>

```text
2026-12-19 11:57:38 [INFO] embedder - Embedding model loaded successfully. Dimension verified: 768
2026-12-19 11:57:39 [INFO] bm25_retriever - Built BM25 index over 1331 chunks (593 excluded) in 0.662s
2026-12-19 11:57:43 [INFO] ollama_provider - Ollama provider ready with model 'qwen2.5:3b' at http://localhost:11434
2026-12-19 11:57:43 [INFO] dense_retriever - Retrieved 20 chunks for query 'What SRAM tiling optimizations does FlashAttention' in 0.196s
2026-12-19 11:59:22 [INFO] ollama_provider - Operation 'ollama_generate' completed in 98.835s
2026-12-19 11:59:22 [INFO] grounded_answer_generator - Grounded answer processed | Abstained: True | Citations: 0 (Valid: 0) | Total Latency: 99.04s
```

</details>

<details>
<summary><strong>Snapshot 2: Citation Index-Swap Reconciliation (Scenario F002 in CLI)</strong></summary>

```text
[CITATION AUDIT & RECONCILIATION]
  Total Emitted Citations:     1
  Exact Level 1 Valid Matches: 0
  Reconciled Index Swaps:      1
  [1] Raw Citation:   [Doc 6 | ID: 2611.14413#c0_4fc8292d24f5a312]
      Status:         RECONCILED_SWAP
      Display Tag:    [Doc 7 (cited as Doc 6) | ID: 2611.14413#c0_4fc8292d24f5a312]
      Audit Note:     Index swap resolved: Model cited Doc 6, but canonical chunk ID '2611.14413#c0_4fc8292d24f5a312' is located at Context Doc 7.
```

</details>

---

## 4. Benchmark Results (Offline Frozen Evaluation)

Evaluated on a frozen 75-question benchmark (`scholarrag_eval_v1.json`: 30 single-hop, 20 multi-chunk, 25 unanswerable) over the 30-paper corpus (1,924 chunks):

```mermaid
xychart-beta
    title "Top-10 Retrieval Quality Across Modalities (50 Answerable Questions)"
    x-axis ["Dense Only", "BM25 Only", "Hybrid RRF (Default)", "Hybrid + Reranker"]
    y-axis "Score (0.0 to 1.0)" 0.4 --> 1.0
    bar "Recall@10" [0.87, 0.85, 0.91, 0.90]
    bar "MRR" [0.5849, 0.7372, 0.7473, 0.8535]
```

| Metric | Result | Benchmark Context |
| :--- | :---: | :--- |
| **Hybrid Recall@10** | **0.9100** | 50 answerable queries (+0.04 over Dense `0.8700`, +0.06 over BM25 `0.8500`) |
| **Hybrid MRR** | **0.7473** | 50 answerable queries (+0.1624 over Dense `0.5849`) |
| **Complete Evidence Set@10** | **0.8400** | 42/50 answerable queries retrieved all gold chunks (Multi-chunk: `0.6000`, 12/20) |
| **Hybrid P50 Retrieval Latency** | **188.58 ms** | CPU median latency across 75 queries (vs. `2,667.55 ms` with Cross-Encoder pool-20) |
| **Level 1 Citation Validity** | **91.89%** | 68/74 emitted citations syntactically aligned; 39/39 answers included citations |
| **Unanswerable Abstention Rate** | **96.00%** | 24/25 unanswerable queries abstained with `INSUFFICIENT_EVIDENCE` |
| **Benchmark Completion** | **100%** | 75/75 queries executed locally on CPU without runtime errors |

**Key Findings:**
1. **Hybrid RRF is Pareto-optimal on CPU:** Cross-encoder reranking raised MRR to `0.8535` (+0.1062) but added ~2.48s CPU latency (P50 `2,667.55 ms` vs. `188.58 ms`) and slightly lowered multi-chunk Recall@10 (`0.7500` vs. `0.7750`), so Hybrid RRF is the default.
2. **BGE Query Instructions Help Dense Search:** Prepending *"Represent this sentence for searching relevant passages: "* raised standalone dense MRR from `0.5849` to `0.6905` (+18.0% relative).
3. **Retrieval Scores Cannot Gate Answerability:** Across 5 retrieval score signals, even the best discriminator (`ce_top1`, ROC-AUC `0.9608`) admitted 4/25 unanswerable distractors (16% false accept rate); abstention must be handled by the generator.

---

## 5. Tech Stack

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Runtime** | Python 3.11, Node.js 20+ | Conda environment (`scholar-rag`) + Vite toolchain |
| **PDF & Chunking** | PyMuPDF (`fitz`), HuggingFace `AutoTokenizer` | Section-aware parsing, cleaning, 512-token sliding chunker |
| **Dense Embeddings** | `BAAI/bge-base-en-v1.5` (`sentence-transformers`) | 768-d normalized vectors on CPU |
| **Vector Store** | Qdrant (Local Persistent) | On-disk storage (`storage/qdrant/`, 1,924 points) |
| **Sparse Retrieval** | Custom `BM25Okapi` (inverted postings) | In-memory index with scientific tokenization |
| **Reranker (Opt-In)** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Second-stage query-chunk scoring |
| **Local LLM** | Ollama (`qwen2.5:3b`) | Local CPU generation via REST API |
| **API Bridge** | Starlette, Uvicorn, Pydantic v2 | ASGI REST + SSE streaming endpoints, rate limiting, SPA hosting (`api/`) |
| **Frontend UI** | React 19, TypeScript, Vite, Tailwind CSS v4, shadcn/ui, Lucide | Three-region research workspace, dark/light themes, inspector, library (`frontend/`) |
| **Testing** | PyTest (92 tests), `tsc -b` | Backend, evaluation, CLI, and API integration suite |

---

## 6. Quickstart & Public Deployment

**Prerequisites:** Python 3.11 (Conda), Node.js 20+ (`npm`), 16 GB RAM, and [Ollama](https://ollama.ai/) installed.

```powershell
# 1. Clone and set up Python environment
git clone git@github.com:AyushDev-io/Scholar-RAG.git
cd Scholar-RAG
conda create -n scholar-rag python=3.11 -y
conda activate scholar-rag
pip install -r requirements.txt

# 2. Install frontend dependencies
cd frontend
npm install
cd ..

# 3. Pull local model and configure environment
ollama pull qwen2.5:3b
Copy-Item .env.example .env
```

### Local Development Mode (Two Terminals)

```powershell
# Terminal 1 — Python API bridge (port 8000)
python -m uvicorn api.server:app --host 127.0.0.1 --port 8000

# Terminal 2 — React + Vite dev server (http://localhost:5173, proxies /api -> 8000)
cd frontend
npm run dev
```

### Single-Service Public / Production Mode

Build the static frontend once; `api/server.py` automatically mounts `frontend/dist/` assets and serves the SPA on `/` alongside `/api/*`:

```powershell
# 1. Build production static bundle
cd frontend
npm run build
cd ..

# 2. Configure public env vars in .env (e.g. SCHOLARRAG_CORS_ORIGINS, SCHOLARRAG_RATE_LIMIT_RPM=30, SCHOLARRAG_DEBUG=0)
# 3. Serve API + UI together behind your reverse proxy / TLS terminator
python -m uvicorn api.server:app --host 0.0.0.0 --port 8000
```

### API Endpoints

| Method & Path | Description |
| :--- | :--- |
| `GET /api/health` | Live readiness for Ollama (`qwen2.5:3b`) and local Qdrant (`storage/qdrant`). |
| `GET /api/settings` | Non-sensitive runtime model, storage, and default query configuration. |
| `GET /api/papers` | 30-paper metadata corpus joined with indexed and body chunk counts. |
| `GET /api/overview` | Frozen 75-question benchmark metrics, 16-config ablation matrix, and preset queries. |
| `POST /api/query` | Synchronous grounded RAG query execution (`question` max 2,000 chars, rate-limited). |
| `POST /api/query/stream` | SSE stream emitting real stage events (`stage`), final `QueryResponse` (`result`), or typed `error`. |

### CLI & Test Commands

```powershell
# Ask a question via CLI
python main.py query -q "What is Low-Rank Adaptation (LoRA) and what efficiency benefits does it offer?" --top-k 10

# End-to-end 30-paper pilot (ingest, index, sample query)
python main.py pilot

# Automated unit, regression, and API tests (stop any running API server first to release local Qdrant lock)
python -m pytest
```

For sample terminal walkthroughs, see [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md).

---

## 7. Project Structure

```text
Scholar-RAG/
├── api/                                # Starlette + Uvicorn ASGI bridge, rate limiting, security headers, SPA fallback
├── frontend/                           # React 19 + TypeScript + Vite + Tailwind CSS v4 + shadcn/ui web workspace
│   └── src/
│       ├── components/                 # layout/, query/, inspector/, library/, overview/, settings/, ui/
│       ├── hooks/                      # useTheme, useHealth, useResearchSession
│       ├── services/                   # apiClient (REST + SSE), localStorage persistence
│       └── types/                      # Strict TypeScript contracts matching api/schemas.py
├── main.py                             # Central CLI entry point (pilot, ingest, index, query)
├── requirements.txt                    # Python dependencies
├── .env.example                        # Environment overrides for settings, CORS, rate limiting, debug
├── configs/                            # Pydantic settings, YAML defaults, structured logging
├── data/                               # Local pilot corpus (raw PDFs, metadata, processed JSONLs)
├── docs/                               # Architecture, CLI demo guides, and UI screenshots (`assets/`)
├── evaluation/                         # Benchmark datasets, reliability runner, results, and reports
│   ├── dataset/                        # Frozen 75-question benchmark & 15-question calibration set
│   ├── results/                        # Machine-readable ablation, calibration, and generation JSONs
│   ├── review_batches/                 # Consolidated 20-question human review packet
│   ├── retrieval_metrics.py            # Shared retrieval metrics, latency stats, and hybrid pool
│   ├── evaluate_reliability.py         # Reliability, abstention, and adaptive routing evaluator
│   └── *.md                            # Final evaluation, corpus, and retrieval/reliability reports
├── generation/                         # Grounded generator, Ollama client, LLM interface, citation validator
├── ingestion/                          # arXiv client, PDF downloader, PyMuPDF parser, cleaner, chunker, pipeline
├── retrieval/                          # Embedder, Qdrant store, dense, BM25, RRF hybrid, cross-encoder reranker
├── scripts/                            # build_index.py, query.py, run_retrieval_ablation.py
├── storage/qdrant/                     # On-disk Qdrant collection (1,924 chunks)
├── tests/                              # 92 PyTest unit, regression, and API integration tests
```

---

## 8. Known Limitations & Documentation

- **Pilot Corpus & CPU Latency:** Benchmarked on 30 papers (1,924 chunks). Local `qwen2.5:3b` CPU generation averages `115.75s` (P50 `103.90s`); GPU/GGUF acceleration is needed for low-latency generation at public scale.
- **Single-Process Local Qdrant Lock:** Local persistent `QdrantClient(path=...)` uses a file lock on `storage/qdrant/`; run a standalone Qdrant server if multiple worker processes must access the index concurrently.
- **Citation Swaps & Stutters:** Small 3B models occasionally transpose `Doc X` indices (`F002`, `M010`) or stutter chunk ID prefixes (`F020`, `M008`); display-layer reconciliation resolves valid index swaps transparently.


