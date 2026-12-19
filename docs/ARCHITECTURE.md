# ScholarRAG Architecture & Technical Design

This document details the architectural design, component interactions, data models, and verification layers of the **ScholarRAG** pipeline.

---

## 1. System Architecture Overview

ScholarRAG processes academic machine learning papers through a decoupled, multi-stage pipeline designed for verifiable evidence retrieval and grounded generation:

![ScholarRAG End-to-End System Architecture](assets/system-architecture.png)

---

## 2. Core Components & Responsibilities

### 2.1 Ingestion & Preprocessing (`ingestion/`)
- **`PyMuPDFParser` (`ingestion/pdf_parser.py`):** Extracts textual content from PDF files while preserving section heading hierarchy (e.g., Abstract, Introduction, Methodology, Results). Strips reference sections, acknowledgments, and raw bibliographic metadata to prevent retrieval contamination.
- **`TextCleaner` (`ingestion/text_cleaner.py`):** Normalizes mathematical notation, handles Unicode ligature splits, collapses redundant whitespace, and repairs hyphenated line breaks.
- **`Chunker` (`ingestion/chunker.py`):** Implements recursive character chunking with a target window of 512 tokens and 64-token sliding overlap. Generates deterministic, globally unique canonical chunk identifiers using the format:
  $$\text{chunk\_id} = \text{arxiv\_id}\#c\{\text{index}\}\_\{\text{sha256\_payload\_hash[:16]}\}$$

### 2.2 Dual Retrieval & Fusion (`retrieval/`)
- **Dense Retriever (`retrieval/dense_retriever.py`):** Utilizes `BAAI/bge-base-en-v1.5` (768-dimensional normalized dense vectors) indexed in persistent local Qdrant. Computes cosine similarity with HNSW graph indexing. Supports domain-specific task query instruction prepending.
- **Sparse Retriever (`retrieval/bm25_retriever.py`):** Implements BM25Okapi ($k_1=1.5, b=0.75$) with custom scientific tokenization that preserves arXiv IDs, mathematical symbols, hyphenated terminology, and technical acronyms.
- **Reciprocal Rank Fusion (`retrieval/hybrid_retriever.py`):** Combines dense and sparse ranked lists using rank reciprocal weighting ($k=60$):
  $$\text{RRF Score}(d) = \frac{1}{60 + r_{\text{dense}}(d)} + \frac{1}{60 + r_{\text{sparse}}(d)}$$
  Ensures robust cross-modal score blending without requiring heuristic score calibration or scale normalization.
- **Cross-Encoder Reranker (`retrieval/cross_encoder_reranker.py`):** Optional second-stage reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) processing query-chunk pairs over the top-20 hybrid pool. Available as an opt-in toggle when maximum ranking precision is required.

### 2.3 Context Construction & Generation (`generation/`)
- **Context Budgeter (`generation/grounded_answer_generator.py`):** Packs retrieved chunks into a 4,096-token context window. Dynamically trims chunks from the bottom of the ranked list if token limits are exceeded, ensuring the local model remains within its effective context budget.
- **Local LLM Engine (`generation/ollama_provider.py`):** Communicates with a local Ollama instance running `qwen2.5:3b` via its native HTTP REST API. Executes locally on CPU without external API calls.
- **Prompt Architecture:** The model is instructed under strict negative constraints:
  1. Base factual assertions exclusively on the provided numbered context chunks.
  2. Append inline canonical citation tags (`[Doc {idx} | ID: {chunk_id}]`) immediately following every substantive claim.
  3. Emit strictly `INSUFFICIENT_EVIDENCE` when context is inadequate or missing.

### 2.4 Multi-Level Citation Verification (`generation/citation_validator.py`)
ScholarRAG decouples answer generation from citation verification:
- **Level 1 (Syntactic & Contextual Integrity):**
  - Parses citation tags via regex: `\[Doc (\d+) \| ID: ([a-zA-Z0-9\._#]+)\]`.
  - Verifies that the cited document index $X$ is within the bounds of the context ($1 \le X \le N$).
  - Verifies that the canonical chunk ID at context position $X$ exactly matches the chunk ID emitted by the model.
- **Level 2 (Lexical Grounding Check):**
  - Calculates lexical token overlap (Jaccard similarity on content words, excluding stop words) between the citing sentence and the referenced chunk text. Flags citations with $<0.15$ token overlap as potentially unsupportive.
- **Level 3 (Semantic Entailment):**
  - Natural Language Inference (NLI) verification. In the current release, semantic claim verification is handled via manual human review rather than uncalibrated automated NLI models.

---

## 3. Data Flow & Execution Sequence

```
User Query
    │
    ├──► Dense Embedding (BGE) ──► Qdrant (Cosine Similarity) ──► Top-20 Dense Candidates
    └──► BM25 Tokenizer        ──► Inverted Index              ──► Top-20 Sparse Candidates
                                                                      │
                                                                 RRF Merge (k=60)
                                                                      │
                                                             Top-10 Hybrid Chunks
                                                                      │
                                                             Context Budgeter (4096 tokens)
                                                             [Doc 1 | ID: ...]
                                                             [Doc 2 | ID: ...]
                                                                      │
                                                             Local Qwen 2.5 3B (Ollama)
                                                                      │
                                                        ┌─────────────┴─────────────┐
                                                        ▼                           ▼
                                              "INSUFFICIENT_EVIDENCE"        Substantive Answer
                                                                                    │
                                                                            Level 1 & 2 Validation
                                                                                    │
                                                                            Verified Output
```

---

## 4. Operational Boundaries & Trade-Offs

| Decision | Selected Option | Alternative Considered | Rationale |
| :--- | :--- | :--- | :--- |
| **Default Retrieval** | Hybrid RRF ($k=60$, Top-10) | Dense Only / BM25 Only | Hybrid achieves 0.9100 Recall@10 (vs 0.8600 Dense, 0.8500 BM25) and 0.8400 complete evidence set retrieval. |
| **Reranker Toggle** | Disabled by default (Opt-in) | Cross-Encoder enabled | Cross-encoder adds +2,450 ms CPU latency (+1,350%), making interactive local execution sluggish without proportional recall gain. |
| **Generation Engine** | Local Ollama `qwen2.5:3b` | Hosted Cloud LLM APIs | Offline-first privacy and zero operational cost on consumer hardware (16 GB RAM). |
| **Abstention Mechanism** | Generation-level refusal | Retrieval score thresholding | Reliability evaluation proved that retrieval scores have overlapping distributions between answerable and unanswerable queries. |

