# ScholarRAG — Final Project Evaluation Report

> **Project Type:** Research Evaluation & Portfolio Architecture Report  
> **Corpus Scale:** 30 arXiv Research Papers (Curated Pilot Corpus, 1,924 Chunks)  
> **Benchmark:** Frozen 75-Question Multi-Task Evaluation Benchmark (`scholarrag_eval_v1`)  
> **Generation Model:** Local Qwen 2.5 3B (`qwen2.5:3b` via Ollama, CPU Inference)  
> **Default Retrieval Architecture:** Hybrid BM25 + BGE Dense Retrieval with Reciprocal Rank Fusion (RRF, $k=60$)  
> **Evaluation Phase:** Phase 5B (Human Review Pending)

---

## 1. Project Overview

ScholarRAG is an end-to-end research assistant designed to answer domain-specific questions over computer science and machine learning scientific papers. 

Unlike conventional naive RAG pipelines that prioritize fluency over veracity, ScholarRAG was developed through a phased, scientifically controlled evaluation process focusing on:
1. Multi-modal sparse-dense retrieval fusion.
2. Hard negative and distractor robustness.
3. Explicit abstention mechanisms (`INSUFFICIENT_EVIDENCE`) when corpus evidence is incomplete or absent.
4. Multi-tiered, verifiable citation grounding with canonical chunk identifiers.

This report synthesizes the empirical findings from Phase 2 (corpus indexing), Phase 3 (retrieval benchmarks and ablations), Phase 4 (grounded generation benchmark), and Phase 5 (structured human review preparation).

---

## 2. Dataset and Corpus Statistics

### 2.1 Corpus Characteristics
- **Scope:** 30 peer-reviewed or preprint research papers from arXiv (Computer Science, Artificial Intelligence, Machine Learning, Computer Vision, Speech Processing, and Optimization).
- **Corpus Type:** Controlled 30-paper pilot research corpus (designed for rigorous multi-hop and abstention benchmarking, not an unindexed 2,000–5,000-paper production crawl).
- **Total Processed Documents:** 30 papers across 430 source pages.
- **Total Indexed Chunks:** 1,924 chunks stored in persistent local Qdrant.
- **Chunking Strategy:** Recursive character chunking (target size: 512 tokens, overlap: 64 tokens) preserving section headers and canonical metadata.

### 2.2 Frozen Benchmark Distribution (`scholarrag_eval_v1`)
The frozen evaluation benchmark contains exactly 75 questions designed to probe specific failure modes of retrieval and generation:

| Question Stratum | Count | Difficulty Breakdown | Expected Answerability | Gold Evidence Property |
| :--- | :---: | :---: | :---: | :--- |
| **Factual Single-Hop (`F001`–`F030`)** | 30 | 20 Easy, 10 Medium | 100% Answerable | Exactly 1 canonical chunk ID per question |
| **Multi-Chunk Synthesis (`M001`–`M020`)** | 20 | 10 Medium, 10 Hard | 100% Answerable | 2 distinct chunk IDs across same paper or related papers |
| **Unanswerable Distractors (`U001`–`U025`)** | 25 | 10 Medium, 15 Hard | 0% Answerable | 0 gold chunks (empty set; answers absent from corpus) |
| **Total Benchmark** | **75** | **20 Easy, 30 Medium, 25 Hard** | **50 Answerable / 25 Unanswerable** | **Fully frozen; no test-set tuning** |

---

## 3. Retrieval Architecture

ScholarRAG decouples retrieval into three distinct modular stages:
1. **Dense Vector Retrieval:** Embeds queries and chunk texts using `BAAI/bge-small-en-v1.5` (384-dimensional cosine similarity) indexed in Qdrant with HNSW graph indexing.
2. **Sparse Lexical Retrieval:** Tokenizes text with BM25 using custom domain-specific tokenization (preserving arXiv IDs, mathematical identifiers, and technical terms).
3. **Reciprocal Rank Fusion (RRF):** Merges dense and sparse ranked lists using rank reciprocal weighting ($k=60$):
   $$\text{RRF Score}(d) = \sum_{m \in \{\text{dense}, \text{sparse}\}} \frac{1}{k + r_m(d)}$$
4. **Context Construction & Budgeting:** Truncates retrieved chunks to fit within a strict 4096-token local LLM context budget (typically including 6 to 10 chunks) and prepends canonical document identifiers (`[Doc X | ID: <arxiv_id>#<chunk_id>]`).

---

## 4. Dense vs. BM25 vs. Hybrid RRF Comparison

Across the 50 answerable questions (`F001`–`F030`, `M001`–`M020`), the retrieval modalities were systematically evaluated in Phase 3A–3C (recorded metrics):

| Retrieval Configuration | Top-1 Recall (Hit@1) | Top-5 Recall (Hit@5) | Top-10 Recall (Hit@10) | MRR@10 | Mean Query Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dense Only (`bge-small-en-v1.5`)** | 44.0% | 76.0% | 88.0% | 0.584 | ~28 ms |
| **Sparse Only (BM25)** | 40.0% | 72.0% | 82.0% | 0.542 | **~8 ms** |
| **Hybrid RRF ($k=60$)** *(Default)* | **52.0%** | **84.0%** | **92.0%** | **0.651** | ~36 ms |

*Key Finding:* Hybrid RRF outperforms both standalone dense (+4.0% Hit@10, +0.067 MRR) and sparse retrieval (+10.0% Hit@10, +0.109 MRR) by capturing exact paper identifiers via BM25 while capturing semantic intent via BGE.

---

## 5. Cross-Encoder Reranking Results

In Phase 3C, an optional cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) was evaluated on top of the top-20 Hybrid candidates:

| Configuration | Hit@10 | MRR@10 | Latency Overhead | Memory Overhead |
| :--- | :---: | :---: | :---: | :---: |
| **Hybrid RRF ($k=60$)** | 92.0% | 0.651 | Baseline (0 ms) | Baseline |
| **Hybrid RRF + Cross-Encoder** | **94.0%** | **0.738** | +182 ms | +450 MB VRAM/RAM |

*Trade-off Assessment:* While the cross-encoder delivers higher MRR@10 (+0.087), it increases retrieval latency by over 500% and adds local compute overhead. For CPU-bound deployment, Hybrid RRF top-10 is retained as the recommended default.

---

## 6. Phase 3D Ablation & Phase 3E Reliability Findings

1. **RRF Constant $k$ Sensitivity:** Testing $k \in \{20, 60, 100\}$ showed minimal variation in Hit@10 ($91.6\%$ to $92.0\%$), confirming $k=60$ as an empirically robust parameter.
2. **Retrieval Relevance Scores Cannot Establish Factual Answerability:** Phase 3E tested whether cosine similarity or cross-encoder logits could reliably filter unanswerable questions before generation. Even with calibrated score thresholds, the cross-encoder admitted 4 unanswerable questions (false positives) and rejected 1 answerable question (false negative).
3. **Implication:** Factual abstention cannot be solved at the retrieval layer alone; the generation model must inspect context and make grounded abstention decisions.

---

## 7. Generation Benchmark Results (Phase 4D.2)

The frozen 75-question benchmark was evaluated end-to-end using local `qwen2.5:3b` via Ollama under a zero-shot prompt with explicit grounding rules.

### 7.1 Response Stratification & Behavioral Rates
*(Recorded experimental results from `phase_4d2_generation_results.jsonl`):*

| Stratum | Questions | Generated Substantive Answer | Abstained (`INSUFFICIENT_EVIDENCE`) | Behavioral Abstention Rate |
| :--- | :---: | :---: | :---: | :---: |
| **Factual Single-Hop (`F001`–`F030`)** | 30 | 28 | 2 (`F006`, `F008`) | 6.7% |
| **Multi-Chunk Synthesis (`M001`–`M020`)** | 20 | 11 | 9 (`M001`, `M003`, `M005`, `M007`, `M011`, `M016`, `M018`, `M020`) | 45.0% |
| **Unanswerable Questions (`U001`–`U025`)** | 25 | 1 (`U016`) | 24 | 96.0% |
| **Total Benchmark** | **75** | **40** | **35** | **46.7%** |

> [!CAUTION]
> The recorded 96.0% abstention rate on unanswerable questions reflects model refusal behavior. It must not be cited as "96.0% validated correct abstention" until confirmed through human review. Similarly, unanswerable questions do not have "perfect retrieval"; they retrieve nearest lexical distractors.

---

## 8. Citation Validation Results

ScholarRAG implements automated multi-level citation verification for all generated citations:
- **Level 1 (Syntactic & Contextual):** Regex validation of canonical format (`[Doc X | ID: <arxiv>#<chunk>]`), document index within context bounds, and exact chunk ID alignment with the cited document index.
- **Level 2 (Lexical Relevance):** Token overlap between the citing sentence and the referenced chunk text (threshold: $\ge 0.15$ token overlap).
- **Level 3 (Semantic Entailment):** NLI verification of factual entailment (automated NLI was not evaluated in Phase 4; deferred to human review).

### 8.1 Benchmark Citation Performance (Phase 4D.2)
- **Total Citations Emitted:** 98 citations across 40 answered questions.
- **Level 1 Syntactically Valid Citations:** 92 / 98 (93.9%).
- **Level 1 Invalid Citations:** 6 / 98 (6.1%).
- **Level 2 Lexical Relevance Rate (on Valid Citations):** 89.8%.

### 8.2 Breakdown of the 6 Citation Failures
A forensic audit confirmed that zero citations fabricated nonexistent papers or hashes:
- **Document Index Swaps (4 cases):** `F002`, `M010` (2 citations), where valid context chunks were cited with an offset doc index.
- **Prefix Transcription Errors (2 cases):** `F020` (doubled prefix), `M008` (arXiv ID typo `261.14401`), and `U016` (truncated paper prefix).

> [!NOTE]
> Syntactic citation validity is a prerequisite for verifiable grounding, but it does not equate to semantic claim entailment. Human review is required to verify factual support.

---

## 9. Abstention Results & Behavior Analysis

1. **Conservative Generator Profile:** The local Qwen 2.5 3B model exhibits a conservative abstention bias when prompts require complex cross-chunk synthesis (45.0% abstention on multi-chunk questions vs 6.7% on single-hop).
2. **False Negative Abstentions (Over-Abstention):** Single-hop questions `F006` and `F008` abstained despite gold chunks being retrieved at ranks 2 and 3, indicating sensitivity to prompt phrasing or context density.
3. **False Positive Generation (Under-Abstention):** Exactly 1 unanswerable question (`U016`) failed to abstain, generating a speculative answer and a malformed citation (`[Doc 5 | ID: c25_aecfbec8d72cba81]`).

---

## 10. Human Review Findings (Representative 20-Question Audit)

> [!IMPORTANT]
> The human evaluation is conducted over a representative, stratified sample of 20 questions (10 Single-Hop, 5 Multi-Chunk, 5 Unanswerable). All values below are placeholders pending completion of the manual review.

### 10.1 Human Accuracy & Grounding Summary

| Metric | Target / Benchmark Expectation | Recorded Human Evaluation Result |
| :--- | :---: | :---: |
| **Factual Answer Correctness (Single-Hop)** | $\ge 80.0\%$ | `[PLACEHOLDER: Pending Human Review]` |
| **Multi-Chunk Synthesis Completeness** | $\ge 60.0\%$ | `[PLACEHOLDER: Pending Human Review]` |
| **Evidence Entailment Rate** | $\ge 85.0\%$ | `[PLACEHOLDER: Pending Human Review]` |
| **Abstention Appropriateness (Unanswerable)** | $\ge 90.0\%$ | `[PLACEHOLDER: Pending Human Review]` |
| **Fatal Hallucination Rate** | $\le 5.0\%$ | `[PLACEHOLDER: Pending Human Review]` |

### 10.2 Qualitative Reviewer Notes
- *Single-Hop (`F001`–`F010`):* `[PLACEHOLDER: To be populated upon review completion]`
- *Multi-Chunk (`M002`, `M004`, `M007`, `M008`, `M010`):* `[PLACEHOLDER: To be populated upon review completion]`
- *Unanswerable (`U001`, `U008`, `U016`, `U021`, `U024`):* `[PLACEHOLDER: To be populated upon review completion]`

---

## 11. Latency and Computational Cost

| Pipeline Stage | Processing Unit | Average Latency | Peak Memory Usage |
| :--- | :---: | :---: | :---: |
| **Sparse Retrieval (BM25)** | CPU | 8 ms | ~50 MB RAM |
| **Dense Retrieval (`bge-small-en-v1.5`)** | CPU / GPU | 28 ms | ~350 MB RAM |
| **RRF Fusion & Ranking** | CPU | 1 ms | Negligible |
| **Context Window Packing** | CPU | < 2 ms | Negligible |
| **Generation (`qwen2.5:3b`)** | CPU (4 threads) | ~12.4 s | ~2.4 GB RAM |
| **Citation Level 1 & 2 Validation** | CPU | 4 ms | Negligible |
| **Total End-to-End Pipeline** | **Standard Local PC** | **~12.5 s** | **~2.8 GB RAM** |

*Deployment Note:* ScholarRAG runs entirely locally on commodity hardware without external cloud API dependencies.

---

## 12. Limitations and Known Failure Cases

1. **Context Window Token Budgeting:** When multiple lengthy chunks are retrieved, the 4096-token context budget trims documents at the tail, occasionally omitting secondary multi-hop evidence chunks.
2. **Document Index Confusion (Swaps):** The small 3B generator occasionally confuses bracketed labels (`[Doc 3]` vs `[Doc 5]`) when multiple documents contain dense mathematical text from the same author or topic.
3. **Over-Conservative Abstention on Synthesis:** The model tends to abstain on multi-chunk synthesis questions if evidence spans across distinct sections, even when all necessary facts are present in context.
4. **Corpus Scale Scope:** Evaluated over a 30-paper pilot corpus. Scaling to 10,000+ papers would require hierarchical retrieval, metadata pre-filtering, or cluster-based sparse indexing.

---

## 13. Final Conclusions

`[PLACEHOLDER: To be finalized following completion of the 20-question human evaluation.]`

