# ScholarRAG

> **Evaluated Hybrid RAG System for Grounded Question Answering over ML Research Papers**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant%20Persistent-DC382D?logo=qdrant&logoColor=white)](https://qdrant.tech/)
[![Embeddings](https://img.shields.io/badge/Embeddings-BAAI%2Fbge--base--en--v1.5-blue)](https://huggingface.co/BAAI/bge-base-en-v1.5)
[![LLM](https://img.shields.io/badge/Local%20LLM-Ollama%20Qwen%202.5%203B-black)](https://ollama.ai/)
[![Tests](https://img.shields.io/badge/Tests-89%20Passing-brightgreen?logo=pytest&logoColor=white)](https://docs.pytest.org/)

ScholarRAG is an offline-first Retrieval-Augmented Generation (RAG) system for answering research questions over machine learning papers. It combines hybrid sparse-dense retrieval with local 3B language model generation, enforcing chunk-level inline citations (`[Doc X | ID: <arxiv_id>#<chunk_id>]`) and conservative `INSUFFICIENT_EVIDENCE` abstention on unanswerable queries.

---

## 1. System Architecture

ScholarRAG separates offline corpus ingestion from online hybrid retrieval, token-budgeted generation, and deterministic citation verification:

```mermaid
flowchart LR
    subgraph Ingestion["Offline Ingestion and Indexing"]
        direction TB
        PDF["arXiv PDFs (30 Papers)"] --> Parse["PDFParser (PyMuPDF + Cleaner)"]
        Parse --> Chunk["TokenChunker (512 size / 64 overlap)"]
        Chunk --> Embed["BGEEmbedder (bge-base-en-v1.5, 768d)"]
        Embed --> Qdrant[("Qdrant Local Store (1,924 Chunks)")]
        Qdrant --> BM25Idx["In-Memory BM25 Index (Excludes References)"]
    end

    subgraph Query["Online Query, Generation and Verification"]
        direction TB
        Q["User Query"] --> Dense["Dense Search (Top-20)"]
        Q --> Sparse["BM25 Search (Top-20)"]
        Dense --> RRF["Reciprocal Rank Fusion (k=60, Top-10)"]
        Sparse --> RRF
        RRF --> Rerank["Optional Cross-Encoder Reranker"]
        Rerank --> Budget["Context Budgeter (3,200 Token Cap)"]
        Budget --> LLM["Local Qwen 2.5 3B (Ollama, 4,096 ctx)"]
        LLM --> Gate{"Output Type"}
        Gate -->|"Unanswerable"| Refusal["INSUFFICIENT_EVIDENCE"]
        Gate -->|"Answer"| Val["Citation Validator (Level 1 and Level 2)"]
        Val --> Out["Verified Grounded Answer"]
    end

    Qdrant -.-> Dense
    BM25Idx -.-> Sparse
```

- **Ingestion (`ingestion/`):** `PDFParser` extracts section-segmented text while preserving `References` for traceability; `DenseRetriever` and `BM25Retriever` exclude `References` at search/index time. `TokenChunker` slices sections by model token count (capped at `510` effective tokens, `64` overlap) and assigns deterministic SHA-256 chunk IDs.
- **Hybrid Retrieval (`retrieval/`):** Fuses top-20 cosine matches from Qdrant and top-20 lexical hits from an inverted-postings `BM25Okapi` index via RRF ($k=60$). `cross-encoder/ms-marco-MiniLM-L-6-v2` is available as an opt-in reranker.
- **Grounded Generation & Audit (`generation/`, `scripts/query.py`):** `GroundedAnswerGenerator` packs retrieved chunks into a 3,200-token prompt budget, detects refusals, validates citations at Level 1 (format, bounds, chunk ID alignment) and Level 2 (content-word overlap), and reconciles ordinal `Doc X` swaps at display time.

For full data models and prompt specifications, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 2. Benchmark Results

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

## 3. Tech Stack

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Runtime** | Python 3.11 | Conda environment (`scholar-rag`) |
| **PDF & Chunking** | PyMuPDF (`fitz`), HuggingFace `AutoTokenizer` | Section-aware parsing, cleaning, 512-token sliding chunker |
| **Dense Embeddings** | `BAAI/bge-base-en-v1.5` (`sentence-transformers`) | 768-d normalized vectors on CPU |
| **Vector Store** | Qdrant (Local Persistent) | On-disk storage (`storage/qdrant/`, 1,924 points) |
| **Sparse Retrieval** | Custom `BM25Okapi` (inverted postings) | In-memory index with scientific tokenization |
| **Reranker (Opt-In)** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Second-stage query-chunk scoring |
| **Local LLM** | Ollama (`qwen2.5:3b`) | Local CPU generation via REST API |
| **UI & Testing** | Streamlit, Pydantic, PyTest (89 tests) | Web dashboard, schemas, unit/regression suite |

---

## 4. Quickstart

**Prerequisites:** Python 3.11 (Conda), 16 GB RAM, and [Ollama](https://ollama.ai/) installed.

```powershell
# 1. Clone and set up environment
git clone https://github.com/ayush/scholar-rag.git
cd scholar-rag
conda create -n scholar-rag python=3.11 -y
conda activate scholar-rag
pip install -r requirements.txt

# 2. Pull local model and configure environment
ollama pull qwen2.5:3b
Copy-Item .env.example .env
```

### Run Commands

```powershell
# Interactive Streamlit dashboard
streamlit run app.py

# Ask a question via CLI
python main.py query -q "What is Low-Rank Adaptation (LoRA) and what efficiency benefits does it offer?" --top-k 10

# End-to-end 30-paper pilot (ingest, index, sample query)
python main.py pilot

# Automated unit/regression tests (89 tests)
python -m pytest

# Full 75-question end-to-end benchmark runner
python tests/run_tests.py
```

For sample terminal walkthroughs and UI guides, see [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md) and [docs/FRONTEND_GUIDE.md](docs/FRONTEND_GUIDE.md).

---

## 5. Project Structure

```text
scholar-rag/
├── app.py                              # Streamlit web dashboard
├── main.py                             # Central CLI entry point (pilot, ingest, index, query)
├── requirements.txt                    # Python dependencies
├── configs/                            # Pydantic settings, YAML defaults, structured logging
├── data/                               # Local pilot corpus (raw PDFs, metadata, processed JSONLs)
├── docs/                               # Architecture, CLI demo, frontend, and screenshot guides
├── evaluation/                         # Benchmark datasets, reliability runner, results, and reports
│   ├── dataset/                        # Frozen 75-question benchmark & 15-question calibration set
│   ├── results/                        # Machine-readable ablation, calibration, and generation JSONs
│   ├── review_batches/                 # Consolidated 20-question human review packet
│   ├── retrieval_metrics.py            # Shared retrieval metrics, latency stats, and hybrid pool
│   ├── evaluate_reliability.py         # Reliability, abstention, and adaptive routing evaluator
│   └── *.md                            # Final evaluation, corpus, retrieval, generation, review, optimization reports
├── generation/                         # Grounded generator, Ollama client, LLM interface, citation validator
├── ingestion/                          # arXiv client, PDF downloader, PyMuPDF parser, cleaner, chunker, pipeline
├── retrieval/                          # Embedder, Qdrant store, dense, BM25, RRF hybrid, cross-encoder reranker
├── scripts/                            # build_index.py, query.py, run_retrieval_ablation.py
├── storage/qdrant/                     # On-disk Qdrant collection (1,924 chunks)
├── tests/                              # 89 PyTest unit/regression tests + 75-question benchmark runner
└── ui/                                 # Streamlit styles, health checks, and UI components
```

---

## 6. Known Limitations & Documentation

- **Pilot Corpus & CPU Latency:** Benchmarked on 30 papers (1,924 chunks). Local `qwen2.5:3b` CPU generation averages `115.75s` (P50 `103.90s`); GPU/GGUF acceleration is needed for low-latency streaming.
- **Citation Swaps & Stutters:** Small 3B models occasionally transpose `Doc X` indices (`F002`, `M010`) or stutter chunk ID prefixes (`F020`, `M008`); display-layer reconciliation resolves valid index swaps transparently.
- **Pending Human Validation:** Level 1/2 citation checks and refusal rates are automated; Level 3 semantic entailment is marked `not_evaluated` and human review in [evaluation/HUMAN_REVIEW_REPORT.md](evaluation/HUMAN_REVIEW_REPORT.md) remains pending.

| Document | Purpose |
| :--- | :--- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | System design, data flow, and verification specs |
| [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md) | CLI demonstration walkthroughs and sample outputs |
| [docs/FRONTEND_GUIDE.md](docs/FRONTEND_GUIDE.md) | Streamlit UI setup, controls, and troubleshooting |
| [docs/assets/SCREENSHOT_CAPTURE_GUIDE.md](docs/assets/SCREENSHOT_CAPTURE_GUIDE.md) | Instructions for capturing terminal screenshots |
| [evaluation/FINAL_PROJECT_EVALUATION_REPORT.md](evaluation/FINAL_PROJECT_EVALUATION_REPORT.md) | Full quantitative analysis, bug triage, and handoff |
| [evaluation/RESUME_RESULTS_SUMMARY.md](evaluation/RESUME_RESULTS_SUMMARY.md) | Concise metrics summary and portfolio bullets |
| [evaluation/CORPUS_AND_DATASET_REPORT.md](evaluation/CORPUS_AND_DATASET_REPORT.md) | Corpus audit and frozen benchmark construction |
| [evaluation/RETRIEVAL_AND_RELIABILITY_REPORT.md](evaluation/RETRIEVAL_AND_RELIABILITY_REPORT.md) | 16-config ablation, calibration, and reliability study |
| [evaluation/GENERATION_EVALUATION_REPORT.md](evaluation/GENERATION_EVALUATION_REPORT.md) | Grounded generation implementation and 75-question eval |
| [evaluation/HUMAN_REVIEW_REPORT.md](evaluation/HUMAN_REVIEW_REPORT.md) | 20-question human review ledger and metrics audit |
| [evaluation/OPTIMIZATION_REPORT.md](evaluation/OPTIMIZATION_REPORT.md) | Prompt, refusal parser, and CPU threading optimizations |
