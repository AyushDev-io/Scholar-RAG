# ScholarRAG

> **Evaluated Hybrid RAG System for Question Answering over ML Research Papers**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant%20Persistent-DC382D?logo=qdrant&logoColor=white)](https://qdrant.tech/)
[![Embeddings](https://img.shields.io/badge/Embeddings-BAAI%2Fbge--base--en--v1.5-blue)](https://huggingface.co/BAAI/bge-base-en-v1.5)
[![LLM](https://img.shields.io/badge/Local%20LLM-Ollama%20Qwen%202.5%203B-black)](https://ollama.ai/)
[![Tests](https://img.shields.io/badge/Tests-94%20Passing-brightgreen?logo=pytest&logoColor=white)](https://docs.pytest.org/)

ScholarRAG is an offline-first, evaluated Retrieval-Augmented Generation (RAG) system engineered to answer complex research questions over computer science and machine learning research papers. It couples hybrid sparse-dense retrieval with local 3B language model generation, strictly enforcing evidence-grounded inline citations and conservative abstention on unanswerable questions.

---

## 1. Overview

Retrieval-Augmented Generation over academic literature presents unique domain challenges:
- **Dense Retrieval Limitations:** Pure dense semantic embeddings (`bge-base-en-v1.5`) often retrieve topically related passages that lack exact factual answers (e.g., retrieving a paper about fine-tuning when querying a specific mathematical loss formulation). Standalone dense retrieval achieved an MRR of only 0.5849 on answerable queries.
- **Sparse-Dense Complementarity:** Sparse lexical retrieval (BM25) excels at exact keyword matching (hyperparameters, mathematical identifiers, and author names), while dense vectors capture semantic paraphrasing.
- **Grounded Answer Generation:** ScholarRAG fuses sparse and dense candidate lists using Reciprocal Rank Fusion ($k=60$), packs retrieved evidence into a structured 4096-token context window with canonical chunk identifiers (`[Doc X | ID: <arxiv_id>#<chunk_id>]`), and prompts a local Qwen 2.5 3B model to generate answers backed by inline citations.
- **Evaluation-First Methodology:** Rather than relying on qualitative impressions, ScholarRAG was evaluated across a permanently frozen benchmark of 75 stratified multi-task questions (30 single-hop, 20 multi-chunk, and 25 unanswerable) on a curated 30-paper pilot corpus (1,924 chunks).

---

## 2. Key Features

- **Academic PDF Parsing & Cleaning:** Extracts structured text from multi-page arXiv PDFs using PyMuPDF, preserving section headings while excluding reference and bibliography sections.
- **Dense Vector Search:** Generates 768-dimensional normalized dense embeddings using `BAAI/bge-base-en-v1.5` stored in a persistent local Qdrant vector database.
- **Scientific BM25 Retrieval:** Custom tokenization preserving mathematical notation, hyphenated terminology, and arXiv identifiers.
- **Hybrid Reciprocal Rank Fusion (RRF):** Blends dense and sparse rankings with $k=60$, achieving **0.9100 Recall@10** and **0.7473 MRR** on answerable queries.
- **Optional Cross-Encoder Reranker:** Integrates `cross-encoder/ms-marco-MiniLM-L-6-v2` as an opt-in second-stage ranker (+0.1062 MRR gain; evaluated with a +2.45s CPU latency trade-off).
- **Grounded Generation via Local LLM:** Zero-cloud execution using local `qwen2.5:3b` via Ollama with strict negative constraints enforcing inline citations.
- **Automated Citation Validation:** Multi-tier verification engine checking Level 1 syntactic format, document index bounds, and chunk ID alignment (**91.89% Level 1 validity** across 74 emitted citations).
- **Reliable Abstention:** Emits `INSUFFICIENT_EVIDENCE` when context is inadequate, achieving an **observed 96.0% abstention rate** (24/25) on unanswerable distractor questions.
- **Systematic Ablation Suite:** 16 controlled configurations evaluated to isolate the individual contributions of query instruction tuning, pool sizing, and reranking depth.

---

## 3. System Architecture

The ScholarRAG architecture separates ingestion, hybrid retrieval, context formatting, local generation, and verification into modular components:

```mermaid
flowchart LR
    A["arXiv Research Papers (30 Papers)"] --> B["Section-Aware PDF Parser & Cleaner"]
    B --> C["Recursive Chunker (512 tokens / 64 overlap)"]
    C --> D1["Dense Embedder (bge-base-en-v1.5)"]
    C --> D2["BM25 Lexical Tokenizer"]
    D1 --> E1[("Local Qdrant DB (1,924 Chunks)")]
    D2 --> E2[("Inverted BM25 Index")]

    Q["User Query"] --> F1["Dense Search (Top-20)"]
    Q --> F2["BM25 Search (Top-20)"]
    E1 -.-> F1
    E2 -.-> F2
    F1 --> G["Reciprocal Rank Fusion (k=60)"]
    F2 --> G
    G --> H["Context Budgeter (Top-10 Chunks / 4096 Tokens)"]
    H --> I["Local Qwen 2.5 3B (Ollama CPU)"]
    I --> J{"Model Output"}
    J -->|"Refusal"| K["INSUFFICIENT_EVIDENCE"]
    J -->|"Answer"| L["Citation Validator (Level 1 & 2)"]
    L --> M["Verified Evidence-Grounded Answer"]
```

For complete technical specifications, data models, and prompt structures, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 4. Technology Stack

| Layer | Component | Description |
| :--- | :--- | :--- |
| **Language & Environment** | Python 3.11 | Executed on Windows 11 with Anaconda / Conda environment |
| **PDF Processing** | PyMuPDF (`fitz`), Regex | Section-aware extraction, reference stripping, and math normalization |
| **Embedding Model** | `BAAI/bge-base-en-v1.5` | 768-dimensional normalized dense vectors executed locally on CPU |
| **Vector Database** | Qdrant (Local Persistent) | On-disk HNSW graph indexing (`storage/qdrant/`) |
| **Sparse Retrieval** | `rank-bm25` (BM25Okapi) | Inverted index with domain-specific scientific tokenization |
| **Reranker (Optional)** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Transformer cross-encoder processing query-chunk candidate pairs |
| **Local LLM Engine** | Ollama (`qwen2.5:3b`) | 3B parameter model running locally on CPU via Ollama REST API |
| **Verification & Testing** | PyTest (94 passing tests), Pydantic | Multi-level citation parser, schema validation, and ablation suite |
| **Interactive Frontend** | Streamlit (v1.67+) | Dark-mode research assistant dashboard with evidence explorer |

---

## 5. Evaluation Results

The evaluation was conducted using the frozen `scholarrag_eval_v1_frozen` benchmark across 50 answerable and 25 unanswerable questions over the 30-paper pilot corpus (1,924 chunks):

| Metric | Result | Benchmark Context & Denominator |
| :--- | :---: | :--- |
| **Hybrid Recall@10** | **91.00%** | Answerable questions (45.5/50 macro recall; +5.0% over Dense, +6.0% over BM25) |
| **Hybrid MRR** | **0.7473** | Answerable questions (+0.1624 MRR gain over standalone Dense embeddings) |
| **Overall Complete Evidence Set@10** | **84.00%** | Answerable questions (42/50 questions had 100% of gold chunks in top 10) |
| **Multi-Chunk Complete Evidence Set@10** | **60.00%** | Multi-chunk synthesis questions (12/20 had both gold chunks in top 10) |
| **Cross-Encoder MRR** | **0.8535** | Top-10 reranked pool (+0.1062 MRR gain; evaluated with +2,450 ms CPU latency) |
| **Level 1 Citation Validity Rate** | **91.89%** | 68/74 citations valid (correct format, doc index in bounds, chunk ID matched) |
| **Observed Unanswerable Abstention Rate** | **96.00%** | 24/25 unanswerable questions abstained (`INSUFFICIENT_EVIDENCE`; 1 attempted answer) |
| **Benchmark Execution Success** | **100%** | 75/75 questions completed locally without runtime errors or crashes |

> [!NOTE]
> - **Overall vs. Multi-Chunk Evidence Retrieval:** The 84.0% Complete Evidence Set figure applies across all 50 answerable questions (including 30 single-hop questions with 100% recall). For complex multi-chunk synthesis queries requiring two distinct evidence passages, the Complete Evidence Set retrieval rate is 60.0% (12/20).
> - **Retrieval Configuration Selection:** Hybrid RRF was selected as the default production configuration because it achieves 0.9100 Recall@10 with sub-200ms latency (P50: 188.58 ms), avoiding the 13.5x CPU latency penalty of cross-encoder reranking (+2,450 ms).
> - **Abstention Interpretation:** The 96.0% unanswerable abstention rate represents observed model refusal behavior; it is not labeled as human-verified answerability accuracy.
> - **Citation Validity Scope:** Level 1 validity validates syntactic format, index bounds, and chunk ID alignment. Syntactic validity does not prove semantic claim entailment; human semantic validation remains pending.

For full experimental methodologies, per-question tables, and score calibration curves, see the [Final Project Evaluation Report](evaluation/FINAL_PROJECT_EVALUATION_REPORT.md).

---

## 6. Experimental Findings

1. **Hybrid Retrieval Outperforms Single Modalities:** Standalone BM25 achieved 100.0% Recall@10 on single-hop queries but struggled on multi-chunk conceptual queries (62.5% Recall@10). Standalone dense embeddings captured semantics but missed exact terminology (58.49% MRR). Hybrid RRF combined both advantages, yielding 0.9100 Recall@10 and 0.7473 MRR.
2. **Reranker Quality vs. CPU Latency:** Cross-encoder reranking raised MRR to 0.8535, but added a +2,450 ms latency overhead per query on CPU. Furthermore, for multi-chunk queries, the cross-encoder slightly penalized secondary complementary chunks, reducing multi-chunk Recall@10 from 0.7750 to 0.7500.
3. **BGE Query Instruction Tuning:** Prepending domain-specific task instructions (*"Represent this sentence for searching relevant passages:"*) improved standalone dense MRR from 0.5849 to 0.6905 (+18.0% relative improvement) on specialized scientific queries.
4. **Retrieval Scores Cannot Establish Answerability:** ROC-AUC analysis across 5 retrieval signals in Phase 3E demonstrated that score thresholding cannot reliably separate answerable from unanswerable queries. Even the best signal (`ce_top1`, ROC-AUC 0.9608, using unbounded cross-encoder logits) admitted 4 unanswerable questions (16% false accept rate) and rejected 1 answerable question. Factual verification must be conducted by the generator.

---

## 7. Demo & CLI Walkthrough

ScholarRAG provides a structured, terminal-native CLI designed for live technical demonstrations. It displays retrieval summaries (Dense, BM25, RRF), token budgeting, generated answers, deterministic citation audits with index-swap reconciliation, evidence passage excerpts, and exact execution timers.

> For complete demonstration instructions, question walkthroughs, and interviewer discussion topics, see the **[CLI Demonstration Guide](docs/DEMO_GUIDE.md)**. For instructions on capturing terminal screenshots for GitHub, see the **[Screenshot Capture Guide](docs/assets/SCREENSHOT_CAPTURE_GUIDE.md)**.

### Demonstration Terminal Output Preview

```text
==================================================================================
SCHOLARRAG — EVALUATED HYBRID RAG OVER ML RESEARCH PAPERS
Architecture: Dense (BGE-Small) + Sparse (BM25) -> Reciprocal Rank Fusion (k=60)
Reranking:    Disabled (Direct RRF)
Generator:    Qwen 2.5 3B (Ollama) | Vector DB: Qdrant Local
==================================================================================

[USER QUERY]
  What is Low-Rank Adaptation (LoRA) and what efficiency benefits does it offer for large neural networks?

[RETRIEVAL SUMMARY]
  Candidate Chunks Retrieved:  10
  Included in Context Budget:  10 chunks
  Estimated Context Tokens:    1184 / 3200 max
  Retrieval Latency:           0.048 s

[GENERATED ANSWER]
  Low-Rank Adaptation (LoRA) is a method for parameter-efficient fine-tuning of large
  neural networks, as described in [Doc 1 | ID: 2611.14397#c1_be58ee527444f3a2]. It
  achieves strong task adaptation with minimal trainable parameters and low optimization
  cost... By augmenting pre-trained weight matrices with low-rank adapters while keeping
  pre-trained weights frozen, it significantly reduces trainable parameters [Doc 1 | ID: 2611.14397#c1_be58ee527444f3a2].

[CITATION AUDIT & RECONCILIATION]
  Total Emitted Citations:     2
  Exact Level 1 Valid Matches: 2
  Reconciled Index Swaps:      0
  Unresolved / Mismatched:     0
  Lexical Relevance Rate:      100.0%

[EVIDENCE INSPECTION — RETRIEVED CONTEXT PASSAGES]
  [Doc 1] ID: 2611.14397#c1_be58ee527444f3a2
         Paper:   LoRA: Low-Rank Adaptation of Large Language Models (arXiv:2611.14397)
         Section: 1 Introduction (Pages 1-2)
         Score:   0.8265
         Excerpt: "We propose Low-Rank Adaptation, or LoRA, which freezes the pre-trained
                   model weights and injects trainable rank decomposition matrices into each
                   layer of the Transformer architecture..."

[EXECUTION TIMERS]
  Retrieval:  0.048 s
  Generation: 18.240 s
  Total:      18.288 s
==================================================================================
```

### Unanswerable Question Refusal Preview (`U001`)

```text
[USER QUERY]
  What SRAM tiling optimizations does FlashAttention-3 implement to maximize tensor core utilization on Hopper GPUs?

[GENERATED ANSWER]
  INSUFFICIENT_EVIDENCE

  >>> ABSTENTION NOTICE: Model determined evidence was insufficient.
      Refusal token: INSUFFICIENT_EVIDENCE

[CITATION AUDIT & RECONCILIATION]
  Query abstained: No citations evaluated or expected.
```

---

## 8. Installation & Setup

### 8.1 Prerequisites
- **Operating System:** Windows 10/11 (PowerShell), macOS, or Linux.
- **Python:** Python 3.11 (recommended via Anaconda or Miniconda).
- **RAM:** Minimum 16 GB system memory (for running local Ollama 3B model and Qdrant).
- **Ollama:** Installed from [ollama.ai](https://ollama.ai/).

### 8.2 Installation Steps (Windows PowerShell)

```powershell
# 1. Clone repository
git clone https://github.com/ayush/scholar-rag.git
cd scholar-rag

# 2. Create and activate Conda environment
conda create -n scholar-rag python=3.11 -y
conda activate scholar-rag

# 3. Install core dependencies
pip install -r requirements.txt

# 4. Pull local LLM via Ollama
ollama pull qwen2.5:3b

# 5. Configure environment variables
Copy-Item .env.example .env
```

### 8.3 Environment Configuration (`.env`)
The system works out of the box with default local settings:
```ini
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:3b
EMBEDDING_MODEL_NAME=BAAI/bge-base-en-v1.5
QDRANT_STORAGE_PATH=storage/qdrant
LOG_LEVEL=INFO
```

---

## 9. Usage & Quickstart

### Launch Interactive Streamlit Web Dashboard
```powershell
streamlit run app.py
```
> For complete UI walkthrough, configuration parameters, and demonstration tips, see the **[Frontend Guide](docs/FRONTEND_GUIDE.md)**.

### Ask a Research Question (Interactive CLI)
```powershell
python main.py query -q "What is Low-Rank Adaptation (LoRA) and what efficiency benefits does it offer?" --top-k 10
```

### Run Pilot Pipeline (Ingest, Index, and Test Query)
```powershell
python main.py pilot
```

### Run Test Suite (94 Automated Tests)
```powershell
python -m pytest
```

### Run Full 75-Question Benchmark Suite
```powershell
python tests/run_tests.py
```

---

## 10. Project Structure

```
scholar-rag/
├── configs/                  # System configuration and Pydantic settings
│   ├── config.py             # Settings loader and environment mapping
│   ├── logger.py             # Structured logging utilities
│   └── settings.yaml         # Default hyperparameters and paths
├── data/                     # Data storage (local pilot corpus)
│   ├── metadata/             # Paper metadata and ingestion checkpoints
│   ├── processed/            # Section-parsed paper JSONL records
│   └── raw/                  # Downloaded arXiv PDF files (30 papers)
├── docs/                     # Technical architecture & demo documentation
│   ├── ARCHITECTURE.md       # In-depth architectural design and data flow
│   ├── DEMO_GUIDE.md         # Comprehensive CLI demonstration & interview guide
│   ├── FRONTEND_GUIDE.md     # Interactive Streamlit web dashboard guide
│   └── assets/               # Demo assets and screenshot capture guide
├── evaluation/               # Consolidated evaluation framework & reports
│   ├── dataset/              # Frozen 75-question benchmark & calibration set
│   ├── results/              # Canonical machine-readable summary JSONs
│   ├── review_batches/       # Consolidated human review packet (`REVIEW_BATCHES.md`)
│   ├── FINAL_PROJECT_EVALUATION_REPORT.md  # Comprehensive report, bug triage & handoff
│   ├── RESUME_RESULTS_SUMMARY.md           # Executive portfolio summary
│   ├── PHASE_2_CORPUS_AND_DATASET.md       # Corpus audit & frozen dataset spec
│   ├── PHASE_3_RETRIEVAL_AND_RELIABILITY.md# Ablation, calibration & reliability
│   ├── PHASE_4_GENERATION_EVALUATION.md  # Grounded generation & 75-question eval
│   ├── PHASE_5_HUMAN_REVIEW.md             # Human review tracker & metrics audit
│   └── PHASE_8_OPTIMIZATION_REPORT.md      # Phase 8 optimization audit & results
├── generation/               # LLM integration and citation validation
│   ├── answer_generator.py   # Baseline generator
│   ├── citation_validator.py # Level 1, 2, and 3 citation verification engine
│   ├── grounded_answer_generator.py # Phase 4B grounded generator with budgeting
│   ├── llm_interface.py      # Abstract LLM provider interface
│   └── ollama_provider.py    # Native Ollama HTTP client implementation
├── ingestion/                # PDF parsing and document preparation
│   ├── chunker.py            # Recursive character chunker with unique hashing
│   ├── pdf_parser.py         # PyMuPDF section-aware extractor
│   ├── pipeline.py           # End-to-end ingestion orchestrator
│   └── text_cleaner.py       # Mathematical text cleaning and Unicode repair
├── retrieval/                # Sparse, dense, and hybrid retrieval
│   ├── bm25_retriever.py     # BM25Okapi sparse retrieval
│   ├── cross_encoder_reranker.py # Cross-Encoder reranker (ms-marco-MiniLM)
│   ├── dense_retriever.py    # BGE dense vector retriever
│   ├── embedder.py           # Sentence-transformers embedding wrapper
│   ├── hybrid_retriever.py   # Reciprocal Rank Fusion (RRF k=60)
│   └── vector_store.py       # Qdrant client integration
├── scripts/                  # Standalone CLI tools and evaluation runners
│   ├── build_index.py        # Vector index builder
│   ├── query.py              # CLI query entry point
│   └── run_phase_3d_ablation.py  # 16-configuration ablation suite
├── storage/                  # Local persistent database files
│   └── qdrant/               # On-disk Qdrant storage (1,924 points)
├── tests/                    # 94 automated PyTest tests
├── ui/                       # Streamlit UI components, dark theme CSS, & health checks
│   ├── components.py         # Reusable card, metric, and evidence explorer renderers
│   ├── health.py             # Safe, non-blocking service health monitors
│   └── styles.py             # Custom dark navy/indigo CSS theme
├── app.py                    # Streamlit web dashboard application
├── main.py                   # Central CLI entry point
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

---

## 11. Limitations & Known Issues

ScholarRAG is an evaluated portfolio prototype developed to study RAG reliability and evaluation methodology. It has the following known limitations:
- **Pilot Corpus Scale:** The system is evaluated on a curated 30-paper pilot corpus (1,924 chunks). Scaling to tens of thousands of papers will require hierarchical clustering or metadata pre-filtering.
- **Local CPU Generation Latency:** Generating answers using local Qwen 2.5 3B on CPU averages **115.75s per query** (median P50: **103.90s**, P95: **153.53s**), which is expected for local offline inference but precludes real-time interactive streaming without GPU acceleration.
- **Document-Index Swaps (`BUG-P0-1`):** In 4 emitted citations (`F002`, `M010`), the model cited the correct in-context chunk ID hash but shifted the document ordinal index (e.g., writing `[Doc 3]` when that chunk was positioned at `Doc 5`).
- **Token Stutters in Citation Identifiers (`BUG-P1-3`):** Minor character drops (`261.` instead of `2611.` in `M008`) and prefix doubling in `F020` caused Level 1 regex rejections despite referencing valid context chunks.
- **Multi-Chunk Synthesis Over-Abstention (`BUG-P1-1`):** The model abstained on 40.0% of multi-chunk questions (8/20), exhibiting excessive conservatism when evidence was distributed across distinct sections.
- **False-Negative Abstention on `U016` (`BUG-P0-2`):** In `U016`, the model failed to abstain when asked for training hyperparameters of a zero-shot model, attempting a speculative answer.
- **Human Semantic Validation Pending:** Automated Level 1 citation checks prove syntactic and context alignment; human semantic review across the 20-question representative sample remains pending.

For a prioritized triage of these issues, see [evaluation/FINAL_PROJECT_EVALUATION_REPORT.md](evaluation/FINAL_PROJECT_EVALUATION_REPORT.md#high-priority-bug-triage--reliability-audit).

---

## 12. Future Improvements

- **Post-Generation Index Remapping:** Implement an automated post-processor to remap shifted document indices (`Doc X`) back to their true context positions based on the chunk payload hash.
- **Sub-Question Decomposition:** Implement query decomposition for compound multi-chunk prompts to prevent partial-answer drop-offs.
- **Fuzzy Citation Repair:** Add Levenshtein distance fallback matching to recover minor token stutters in citation identifiers.
- **Corpus Expansion:** Scale the pipeline to index 500+ papers using hierarchical vector clustering and metadata pre-filtering.
- **Inference Optimization:** Support GPU acceleration via llama.cpp (GGUF) or TensorRT-LLM to reduce generation latency to sub-5 seconds.

---

## 13. Documentation & Technical Reports

- **[CLI Demonstration Guide](docs/DEMO_GUIDE.md):** Complete step-by-step CLI demonstration manual for technical interviews.
- **[Streamlit Frontend Guide](docs/FRONTEND_GUIDE.md):** User guide and configuration details for the interactive web dashboard.
- **[Final Project Evaluation Report](evaluation/FINAL_PROJECT_EVALUATION_REPORT.md):** Comprehensive research report detailing baseline comparisons, ablation studies, score calibration, bug triage, and handoff.
- **[Resume Results Summary](evaluation/RESUME_RESULTS_SUMMARY.md):** Executive summary with copy-ready resume bullet points.
- **[System Architecture Guide](docs/ARCHITECTURE.md):** In-depth technical architecture and component data flows.
- **[Phase 2: Corpus & Dataset Report](evaluation/PHASE_2_CORPUS_AND_DATASET.md):** Corpus audit, dataset construction, and benchmark freeze documentation.
- **[Phase 3: Retrieval & Reliability Report](evaluation/PHASE_3_RETRIEVAL_AND_RELIABILITY.md):** 16-configuration retrieval ablation study, calibration, and reliability analysis.
- **[Phase 4: Generation Evaluation Report](evaluation/PHASE_4_GENERATION_EVALUATION.md):** Grounded generator implementation, pilot fixes, and 75-question benchmark report.
- **[Phase 5: Human Review & Metrics Reconciliation](evaluation/PHASE_5_HUMAN_REVIEW.md):** 20-question review tracker, integrity checks, and forensic metrics audit log.
- **[Phase 8: System Optimization Report](evaluation/PHASE_8_OPTIMIZATION_REPORT.md):** Multi-chunk prompt refinement, refusal parser fixes, and CPU threading optimization.

