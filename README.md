# ScholarRAG — Evaluated Retrieval-Augmented QA over ML Research Papers

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![Tests](https://img.shields.io/badge/tests-pytest-green.svg)](https://docs.pytest.org/)
[![Vector DB](https://img.shields.io/badge/VectorDB-Qdrant%20Local-red.svg)](https://qdrant.tech/)
[![Embeddings](https://img.shields.io/badge/Embeddings-BAAI%2Fbge--base--en--v1.5-yellow.svg)](https://huggingface.co/BAAI/bge-base-en-v1.5)
[![LLM](https://img.shields.io/badge/LLM-Ollama%20qwen2.5%3A3b-orange.svg)](https://ollama.ai/)

## Project Overview

**ScholarRAG** is a production-quality, modular Retrieval-Augmented Generation (RAG) system engineered to answer complex questions over machine learning research papers sourced directly from arXiv (`cs.LG` and `cs.CL`).

This repository implements **Phase 1: Data Ingestion and Naive RAG Baseline** under strict environmental constraints:
- **Environment:** Windows 11, Python 3.11 (Conda environment `scholar-rag`).
- **Compute:** CPU-only inference, 16 GB RAM footprint.
- **Local Sovereignty:** 100% offline/local execution with **no paid APIs or cloud dependencies**.
- **LLM Engine:** Local Ollama running `qwen2.5:3b`.
- **Vector Database:** Qdrant local persistent mode (`storage/qdrant/`).
- **Embedding Model:** `BAAI/bge-base-en-v1.5` (768-dimensional normalized embeddings on CPU).

---

## Architectural Highlights & Phase 1 Decisions

1. **Polite & Fault-Tolerant arXiv Ingestion:**
   - Client implements exponential backoff and rate-limiting to adhere to arXiv's access guidelines.
   - Comprehensive metadata is captured: arXiv ID, version, title, authors, abstract, categories, DOI, publication/update timestamps, and download tracking.
   - Idempotent checkpointing prevents redundant downloads of existing, valid PDFs.

2. **Strict PDF Validation:**
   - Every downloaded PDF is validated via magic byte detection (`%PDF-`), minimum size thresholds (> 100 bytes), and structural PyMuPDF parsing integrity checks before being marked valid. Corrupted downloads are logged and quarantined.

3. **Heuristic Section Segmentation & Text Preprocessing:**
   - Uses PyMuPDF for page-by-page extraction, tracking layout and page boundaries.
   - Heuristically recognizes canonical research paper headings (`Abstract`, `Introduction`, `Related Work`, `Methodology`, `Experiments`, `Results`, `Conclusion`, `References`). If a heading is ambiguous, it defaults cleanly to `unknown`.
   - Normalizes whitespace, repairs hyphenated line breaks, removes repeated arXiv headers/footers, while strictly preserving mathematical notation, punctuation, and numerical data.
   - **Architectural Decision on References:** Reference sections are preserved as discrete chunks tagged with `section="References"` rather than deleted, allowing the retrieval system to surface citation relationships and prior work pointers.

4. **Deterministic Token-Based Chunking:**
   - Fixed-size token chunking using the Hugging Face `BAAI/bge-base-en-v1.5` tokenizer (512 tokens window, 64 tokens overlap, 2 tokens reserved for special tokens `[CLS]`/`[SEP]`).
   - Sentence boundaries are prioritized during windowing to prevent arbitrary truncation.
   - Chunks receive deterministic IDs formatted as `{arxiv_id}#c{chunk_index}_{md5_hash}`.

5. **Local Persistent Vector Store (Qdrant):**
   - Runs Qdrant locally in persistent directory mode at `storage/qdrant/` using Cosine similarity.
   - The interface (`VectorStoreInterface`) abstracts the storage backend, allowing seamless migration to Docker Qdrant or remote clusters in future phases without breaking retriever code.
   - Point IDs are deterministically generated as `UUIDv5(NAMESPACE_DNS, chunk_id)` ensuring strict idempotency across re-indexing runs.

6. **Grounding & Citation Enforcement:**
   - System prompt instructs `qwen2.5:3b` to formulate answers solely based on retrieved context, reject speculation, flag insufficient evidence, and cite sources explicitly using paper titles and arXiv IDs.

---

## Repository Structure

```
scholar-rag/
│
├── ingestion/                 # Data acquisition, parsing, cleaning & chunking
│   ├── __init__.py
│   ├── arxiv_client.py        # arXiv API query with backoff & metadata JSONL
│   ├── downloader.py          # PDF downloader with validation & checkpoints
│   ├── pdf_parser.py          # PyMuPDF parser & section heading detector
│   ├── text_cleaner.py        # Normalizer preserving math, symbols & terms
│   ├── chunker.py             # Token-based chunker with metadata & deterministic IDs
│   └── pipeline.py            # High-level orchestration pipeline
│
├── retrieval/                 # Embedding generation & vector search
│   ├── __init__.py
│   ├── embedder.py            # BAAI/bge-base-en-v1.5 CPU batch encoder
│   ├── vector_store.py        # Qdrant local persistent store (VectorStoreInterface)
│   └── dense_retriever.py     # Top-k dense similarity retriever
│
├── generation/                # LLM orchestration & answer synthesis
│   ├── __init__.py
│   ├── llm_interface.py       # Abstract provider-agnostic interface
│   ├── ollama_provider.py     # Local Ollama client (qwen2.5:3b)
│   └── answer_generator.py    # Strict grounded academic prompt generation
│
├── evaluation/                # Performance benchmarks & baseline reports
│   ├── __init__.py
│   └── baseline_report.py     # Latency & retrieval metric benchmarks
│
├── experiments/               # Experiment configurations
│   └── baseline_config.yaml   # Pilot (30 papers) & Full (2000 papers) specs
│
├── configs/                   # System settings & logging infrastructure
│   ├── settings.yaml          # Default operational parameters
│   ├── config.py              # Pydantic BaseSettings loader
│   └── logger.py              # Structured JSON logging & operation timers
│
├── data/                      # Data storage (gitignored)
│   ├── raw/                   # Downloaded arXiv PDF files
│   ├── processed/             # Parsed document & chunk JSONL files
│   └── metadata/              # Ingested paper metadata (papers_metadata.jsonl)
│
├── storage/                   # Vector database persistence (gitignored)
│   └── qdrant/                # Local Qdrant collections
│
├── logs/                      # Structured log output (gitignored)
│
├── scripts/                   # CLI execution entry points
│   ├── ingest_papers.py       # Fetch arXiv metadata & download PDFs
│   ├── build_index.py         # Parse, chunk, embed & populate Qdrant
│   └── query.py               # End-to-end interactive CLI QA query
│
├── tests/                     # Pytest suite
│   ├── test_chunker.py        # Chunk size, overlap, deterministic IDs
│   ├── test_text_cleaner.py   # Math preservation, whitespace normalization
│   ├── test_pdf_parser.py     # PyMuPDF section parsing & mock invalid docs
│   └── test_metadata.py       # ArXiv ID parsing & Pydantic models
│
├── .env.example               # Environment variables template
├── .gitignore                 # Exclusion rules for data, models, logs
├── requirements.txt           # Frozen Python dependencies
├── main.py                    # Root entrypoint
└── README.md                  # Comprehensive architectural documentation
```

---

## Installation & Setup

### 1. Prerequisites
- **Operating System:** Windows 10/11, macOS, or Linux.
- **Python:** 3.11 (Recommended: Anaconda / Miniconda).
- **RAM:** Minimum 8 GB (16 GB recommended for smooth CPU inference).
- **Ollama:** Installed and running locally ([Download Ollama](https://ollama.ai/)).

### 2. Conda Environment Setup
```powershell
# Create Conda environment with Python 3.11
conda create -n scholar-rag python=3.11 -y
conda activate scholar-rag

# Install PyTorch CPU-only build
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Install project dependencies
pip install -r requirements.txt
```

### 3. Setup Local LLM (Ollama)
Ensure the Ollama service is active and pull `qwen2.5:3b`:
```powershell
# In a separate terminal or PowerShell session:
ollama run qwen2.5:3b
```

---

## Execution Guide

All commands must be executed from the repository root:

### Step 1: Run Ingestion Pipeline (Pilot: 30 Papers)
Downloads metadata and PDFs for 30 machine learning papers (`cs.LG`, `cs.CL`), parses them with PyMuPDF, cleans text, and generates token chunks:
```powershell
python scripts/ingest_papers.py --pilot
```
*Outputs:*
- Metadata: `data/metadata/papers_metadata.jsonl`
- Raw PDFs: `data/raw/*.pdf`
- Chunks JSONL: `data/processed/*.jsonl`

### Step 2: Build Vector Index
Loads the generated chunks, encodes them with `BAAI/bge-base-en-v1.5`, and indexes vectors into Qdrant local storage:
```powershell
python scripts/build_index.py
```
*Outputs:*
- Qdrant collection `scholar_papers` stored under `storage/qdrant/`.

### Step 3: Run an Interactive Query
Ask an academic or technical question against the ingested corpus:
```powershell
python scripts/query.py --question "What is retrieval augmented generation?"
```
The script will display:
- Top-k retrieved chunks, paper titles, arXiv IDs, and cosine similarity scores.
- Synthesized answer generated strictly from retrieved evidence.
- Academic source citations.
- Detailed retrieval latency, generation latency, and total turnaround time.

### Step 4: Run Baseline Evaluation Benchmark
Runs a standardized benchmark across sample research queries and generates a latency/retrieval audit report:
```powershell
python evaluation/baseline_report.py
```
*Outputs report to:* `logs/baseline_eval_report.json`.

---

## Running Automated Tests

Run the full pytest suite with verbose output:
```powershell
pytest tests/ -v
```
All unit tests operate with mocks and synthetic fixtures, requiring no network connection or heavy model downloads.

---

## Known Limitations & Phase 1 Scope

- **Naive Dense Retrieval:** Phase 1 uses pure dense vector search with `BAAI/bge-base-en-v1.5`. Sparse search (BM25), hybrid fusion (RRF), and cross-encoder rerankers are reserved for Phase 2.
- **Heuristic Section Detection:** Regex-based heading detection operates effectively on conventional scientific layouts; however, multi-column or novel formatting may categorize sections as `unknown`.
- **CPU Embedding Latency:** Dense vector indexing runs on CPU. While optimized with batch processing, large corpus indexing (2,000+ papers) requires appropriate batch sizing.
- **Context Window:** The generation pipeline feeds top-5 chunks into `qwen2.5:3b`. Context compression and recursive summarization are out-of-scope for Phase 1.

