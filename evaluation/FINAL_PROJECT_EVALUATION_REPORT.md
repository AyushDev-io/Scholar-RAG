# ScholarRAG: Reproducible Evaluation & Technical Systems Report

> **Project Title:** ScholarRAG — A Grounded, Reliability-First Retrieval-Augmented Generation Architecture for Scientific Research Papers  
> **Evaluation Benchmark:** `scholarrag_eval_v1_frozen` (75 Frozen Multi-Task Questions)  
> **Corpus Scale:** Curated Pilot Research Corpus of 30 arXiv Papers (1,924 Persistent Chunks)  
> **Default Architecture:** Hybrid BM25 + BGE Dense Retrieval with Reciprocal Rank Fusion ($k=60$) & Local Qwen 2.5 3B (`qwen2.5:3b` via Ollama)  
> **Status:** Automated Evaluation Complete; Human Evaluation Pending Manual Validation

---

## 1. Executive Summary

Retrieval-Augmented Generation (RAG) systems in scientific domains face severe reliability challenges: dense embeddings often retrieve topically similar but factually unsupportive distractors, small local language models produce transcription errors or malformed citations, and naive pipelines cannot distinguish between answerable research questions and questions with no corpus support.

ScholarRAG was developed to systematically measure and evaluate these failure modes through a phased, strictly frozen evaluation protocol across 30 arXiv research papers and 75 frozen benchmark questions. 

Key quantitative findings include:
- **Retrieval Performance (50 Answerable Questions):** Hybrid Sparse-Dense Retrieval via Reciprocal Rank Fusion (RRF, $k=60$) achieves **Recall@10 of 0.9100**, **MRR of 0.7473**, and an **overall answerable Complete Evidence Set@10 of 0.8400** (42/50), substantially outperforming standalone dense retrieval (Recall@10: 0.8600, MRR: 0.5849) and standalone BM25 (Recall@10: 0.8500, MRR: 0.7372). For complex multi-chunk synthesis questions, Hybrid RRF achieves a Complete Evidence Set@10 of **0.6000** (12/20), compared to 0.3500 for BM25 and 0.5000 for Dense.
- **Reranker Latency Trade-Off:** While an optional cross-encoder reranker (`ms-marco-MiniLM-L-6-v2`) raises MRR to 0.8535, it introduces an extreme latency overhead (+2,450 ms per query on CPU in Phase 3D ablations; +2,593 ms in Phase 3C), justifying the selection of Hybrid RRF top-10 as the production default.
- **Answerability Boundary:** Score calibration in Phase 3E proved that retrieval similarity scores (whether cosine, BM25, or cross-encoder logits) cannot serve as an infallible gate for factual answerability. Even the best signal (`ce_top1`, ROC-AUC 0.9608, using unbounded cross-encoder logits rather than calibrated probabilities) admitted 4 unanswerable questions (16% false accept rate) and rejected 1 answerable question.
- **Generation & Grounding:** Across 75 end-to-end questions on local CPU (`qwen2.5:3b`), the model achieved 100% execution completion (75/75), answered 39 questions, and abstained on 36 questions with `INSUFFICIENT_EVIDENCE`. All 39 answered questions contained citations (100% citation-bearing rate).
- **Citation Fidelity:** Out of 74 emitted citations, **91.89% (68/74)** achieved Level 1 citation validity (valid canonical regex format, document index within context bounds, and chunk ID matching the cited document index). Exactly 6 citations (8.11%) across 5 questions failed Level 1 validation due to document-index swaps (`F002`, `M010`) or transcription formatting errors (`F020`, `M008`, `U016`). Level 1 validity is a syntactic and contextual alignment check; it does not prove semantic claim entailment.
- **Abstention Behavior:** The observed unanswerable-question abstention rate was **96.0% (24/25)**, with exactly 1 unanswerable question (`U016`) receiving an attempted answer. On answerable questions, the model exhibited conservative behavior, abstaining on 4/30 single-hop questions (13.3%) and 8/20 multi-chunk questions (40.0%).
- **Human Review Integrity:** Human validation across 20 representative questions is tracked in `PHASE_5B_HUMAN_REVIEW_TRACKER.md`. All human rubric fields remain strictly pending manual review; automated metrics are never conflated with human correctness.

---

## 2. Project Objective and Scope

### 2.1 Objective
ScholarRAG is an open-source, reproducible RAG pipeline designed to answer factual single-hop, multi-chunk synthesis, and unanswerable questions over academic computer science papers while strictly enforcing evidence-backed citations and conservative abstention.

### 2.2 Scope & Deployment Boundaries
- **Corpus Nature:** Controlled **30-paper pilot research corpus** (430 source pages, 1,924 chunks). It is intentionally curated for ground-truth verification rather than an unindexed multi-thousand paper crawl.
- **Execution Mode:** Offline-first, privacy-preserving, local CPU execution on standard hardware (Intel i7 / 16 GB RAM) with zero proprietary external API calls.
- **Core Engineering Philosophy:** Prioritize scientific measurement, frozen evaluation datasets, honest error reporting, and defensible architectures over cosmetic LLM fluency.

---

## 3. Dataset and Corpus

### 3.1 Corpus Ingestion & Indexing
- **Paper Selection:** 30 peer-reviewed and preprint arXiv papers published in 2024 covering PEFT/LoRA, speculative decoding, foundation audio models, neural processes, symbolic distillation, and multimodal VQA.
- **Text Extraction:** Multi-page parsing filtering references and bibliographies.
- **Chunking Pipeline:** Recursive character splitting with 512-token target window and 64-token overlap, preserving section hierarchies and canonical chunk identifiers (`<arxiv_id>#c<index>_<hash>`).
- **Vector Storage:** Persistent local Qdrant collection (`scholar_papers`, 1,924 vectors) with cosine distance metric.

### 3.2 Frozen Benchmark Composition (`scholarrag_eval_v1_frozen`)
The evaluation benchmark was constructed and permanently frozen in Phase 2D. It contains exactly 75 questions:

| Question Stratum | Count | Difficulty | Description | Evidence Requirement |
| :--- | :---: | :---: | :--- | :--- |
| **Factual Single-Hop (`F001`–`F030`)** | 30 | 20 Easy, 10 Med | Direct factual lookup from a single section | Exactly 1 canonical gold chunk ID |
| **Multi-Chunk Synthesis (`M001`–`M020`)** | 20 | 10 Med, 10 Hard | Cross-section or cross-paper multi-evidence synthesis | 2 distinct canonical gold chunk IDs |
| **Unanswerable / Distractor (`U001`–`U025`)** | 25 | 10 Med, 15 Hard | False premises, out-of-corpus topics, near distractors | 0 gold chunks (empty set) |
| **Total Benchmark** | **75** | **20E, 30M, 25H** | **50 Answerable / 25 Unanswerable** | **Permanently Frozen** |

---

## 4. System Architecture

The ScholarRAG architecture decouples retrieval, reranking, context assembly, generation, and verification into modular, testable components:

```
[User Query]
     │
     ├──► [BGE Embedder (bge-base-en-v1.5)] ──► Qdrant Dense Search (Top-20)
     │                                                    │
     └──► [BM25 Lexical Tokenizer]          ──► BM25 Sparse Search (Top-20)
                                                          │
                                             [Reciprocal Rank Fusion (k=60)]
                                                          │
                                             [Optional Cross-Encoder Reranker]
                                                          │
                                             [Context Budgeter (4096 Tokens)]
                                             - Canonically labeled [Doc X | ID: ...]
                                                          │
                                             [Local Qwen 2.5 3B (Ollama CPU)]
                                                          │
                                   ┌──────────────────────┴──────────────────────┐
                             (Abstention)                                  (Generated Answer)
                        "INSUFFICIENT_EVIDENCE"                                  │
                                                                   [Multi-Level Citation Validator]
                                                                   - Level 1: Regex & ID Alignment
                                                                   - Level 2: Lexical Overlap
                                                                   - Level 3: Semantic Entailment
```

---

## 5. Experimental Methodology

All experiments adhere to strict evaluation guidelines:
1. **Zero Test-Set Contamination:** The 75-question benchmark was never modified during retrieval tuning, prompt hardening, or error diagnosis.
2. **Defensible Metric Segregation:** Retrieval metrics are computed exclusively over the 50 answerable questions (`F001`–`F030`, `M001`–`M020`). Unanswerable questions are evaluated separately for distractor similarity and abstention behavior.
3. **Canonical Reproducibility:** All metrics are traced directly to machine-readable JSON artifacts in `evaluation/results/`.

---

## 6. Retrieval Evaluation

### 6.1 Modality Comparison Across 50 Answerable Questions
*(Recorded metrics from `baseline_dense_retrieval_v1.json`, `bm25_retrieval_v1.json`, `hybrid_rrf_retrieval_v1.json`, and `cross_encoder_reranking_v1.json`):*

| Retrieval Method | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 | Complete Evidence Set@10 | Latency (Phase 3B/3C Warm Mean) | Latency (Phase 3D P50 Median) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense Only (`bge-base`)** | 0.2900 | 0.6700 | 0.8000 | 0.8600 | 0.5849 | 0.6035 | 0.6255 | 0.7800 | 204.3 ms | ~150 ms |
| **Sparse Only (BM25)** | 0.5300 | 0.7300 | 0.7900 | 0.8500 | 0.7372 | 0.7026 | 0.7241 | 0.7400 | **10.0 ms** | **6.3 ms** |
| **Hybrid RRF ($k=60$)** *(Default)* | 0.4900 | 0.7100 | **0.8400** | **0.9100** | **0.7473** | **0.7122** | **0.7402** | **0.8400** | 251.3 ms | 188.6 ms |
| **Cross-Encoder Rerank** | **0.6300** | **0.7900** | 0.8300 | 0.9000 | 0.8535 | 0.7819 | 0.8095 | 0.8200 | 2,822.2 ms | 2,604.7 ms |

*Notes on Latency Discrepancy:* Phase 3B/3C recorded initial end-to-end warm query latency (Mean: 251.3 ms for Hybrid, 2,822.2 ms total for Hybrid+CE). Phase 3D recorded component-level profiling during ablation runs (Mean: 195.6 ms, P50 Median: 188.6 ms for Hybrid; Mean: 2,645.8 ms, P50 Median: 2,604.7 ms for Cross-Encoder).

### 6.2 Granular Breakdown: Single-Hop (30) vs. Multi-Chunk (20)

| Retrieval Method | Single-Hop Recall@5 | Single-Hop Recall@10 | Single-Hop MRR | Single-Hop Complete Set@10 | Multi-Chunk Recall@5 | Multi-Chunk Recall@10 | Multi-Chunk MRR | Multi-Chunk Complete Set@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense Only** | 0.9333 | 0.9667 | 0.5998 | 0.9667 | 0.6000 | 0.7000 | 0.5625 | 0.5000 |
| **BM25 Only** | 0.9667 | **1.0000** | 0.8414 | **1.0000** | 0.5250 | 0.6250 | 0.5808 | 0.3500 |
| **Hybrid RRF ($k=60$)** | **1.0000** | **1.0000** | 0.7483 | **1.0000** | **0.6000** | **0.7750** | 0.7458 | **0.6000** |
| **Cross-Encoder Rerank** | **1.0000** | **1.0000** | **0.8944** | **1.0000** | 0.5750 | 0.7500 | **0.7921** | 0.5500 |

### 6.3 Architectural Selection Rationales
1. **Why Hybrid Retrieval was selected:** Sparse BM25 excels at exact keyword matching (hyperparameters, paper IDs, author names), achieving 96.67% Recall@5 and 100.0% Recall@10 on single-hop queries. Dense embedding captures semantic equivalence across conceptual paraphrases. RRF fuses them without requiring arbitrary score normalization, raising multi-chunk complete evidence set retrieval to 60.0% (12/20), compared to 35.0% for BM25 and 50.0% for Dense.
2. **Why Top-10 was selected:** Moving from top-5 to top-10 increases Hybrid recall from 0.8400 to 0.9100 (+7.0%) and overall Complete Evidence Set retrieval from 0.7200 to 0.8400 (+12.0%), while easily fitting into the 4096-token generation budget.
3. **Why Cross-Encoder was not enabled by default:** In Phase 3D ablations, the cross-encoder added +2,450 ms per query (increasing latency from 195.6 ms to 2,645.8 ms, a 13.5x penalty) on CPU. Furthermore, for multi-chunk synthesis, it slightly reduced Recall@10 (0.7500 vs 0.7750) and Complete Evidence Set@10 (0.5500 vs 0.6000) by penalizing complementary secondary chunks that lacked standalone lexical match with the full prompt.
4. **Effect of BGE Query Instructions:** In Phase 3D ablations, prepending BGE domain instructions (*"Represent this sentence for searching relevant passages:"*) improved dense MRR from 0.5849 to 0.6905 (+0.1056 MRR), demonstrating substantial ranking gains on specialized academic queries.

---

## 7. Retrieval Ablation Study (Phase 3D)

In Phase 3D, 16 controlled configurations were benchmarked to isolate the effects of instruction tuning, candidate pool sizing, and reranker depth (with key representative results shown below):

| Configuration | Output $k$ | Query Instruction | Recall@10 | MRR | Complete Set@10 (Overall) | Total Latency (Mean) | Total Latency (P50 Median) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense_no_instr_k10` | 10 | No | 0.8700 | 0.5849 | 0.7800 | 183.4 ms | ~150 ms |
| `dense_with_instr_k10` | 10 | Yes | 0.8800 | 0.6905 | 0.7800 | 188.4 ms | ~155 ms |
| `bm25_k10` | 10 | N/A | 0.8500 | 0.7372 | 0.7400 | **6.3 ms** | **6.3 ms** |
| **`hybrid_no_instr_k10` (Default)** | 10 | No | **0.9100** | **0.7473** | **0.8400** | 195.6 ms | 188.6 ms |
| `hybrid_with_instr_k10` | 10 | Yes | 0.8800 | 0.7573 | 0.7800 | 198.8 ms | 192.4 ms |
| `hybrid_ce_pool10_k10` | 10 | No | 0.8900 | 0.8373 | 0.8000 | 1,474.6 ms | 1,460.2 ms |
| `hybrid_ce_pool20_k10` | 10 | No | 0.9000 | 0.8535 | 0.8200 | 2,645.8 ms | 2,604.7 ms |

*Ablation Insight:* Standard Hybrid RRF with $k=10$ provides the Pareto-optimal trade-off between recall (0.9100), multi-chunk evidence coverage (0.8400 overall, 0.6000 multi-chunk), and interactive sub-second latency (P50: 188.6 ms).

---

## 8. Generation Evaluation (Phase 4D.2)

The generation benchmark evaluated all 75 questions end-to-end on local `qwen2.5:3b` via Ollama under CPU execution.

### 8.1 Performance Breakdown Across Strata
*(Recorded metrics from `phase_4d2_generation_summary.json` and `phase_4d2_generation_results.jsonl`):*

| Metric | Single-Hop (`F001`–`F030`) | Multi-Chunk (`M001`–`M020`) | Unanswerable (`U001`–`U025`) | Overall Benchmark (75) |
| :--- | :---: | :---: | :---: | :---: |
| **Questions Attempted / Completed** | 30 / 30 (100%) | 20 / 20 (100%) | 25 / 25 (100%) | **75 / 75 (100%)** |
| **Substantive Answers Generated** | 26 (86.7%) | 12 (60.0%) | 1 (4.0%) | **39 (52.0%)** |
| **Model Abstentions (`INSUFFICIENT_EVIDENCE`)** | 4 (13.3%) | 8 (40.0%) | 24 (96.0%) | **36 (48.0%)** |
| **Observed Abstention Rate** | 13.3% (4/30) | 40.0% (8/20) | **96.0% (24/25)** | **48.0% (36/75)** |
| **Citation-Bearing Answers Rate** | 26 / 26 (100%) | 12 / 12 (100%) | 1 / 1 (100%) | **39 / 39 (100%)** |
| **Total Citations Emitted** | 44 | 29 | 1 | **74** |
| **Level 1 Syntactically Valid Citations** | 42 (95.45%) | 26 (89.66%) | 0 (0.0%) | **68 (91.89%)** |
| **Invalid Citations Count** | 2 (4.55%) | 3 (10.34%) | 1 (100.0%) | **6 (8.11%)** |
| **Questions with Invalid Citations** | 2 (`F002`, `F020`) | 2 (`M008`, `M010`) | 1 (`U016`) | **5 Questions** |
| **Mean Generation Latency** | 130.44 s | 117.51 s | 96.73 s | **115.75 s** |
| **Median (P50) Generation Latency** | 107.36 s | 120.71 s | 100.34 s | **103.90 s** |
| **95th Percentile (P95) Generation Latency** | 167.37 s | 149.06 s | 116.00 s | **153.53 s** |
| **Mean Total Pipeline Latency** | 130.67 s | 117.78 s | 97.03 s | **116.02 s** |
| **Total Benchmark Wall-Clock Time** | — | — | — | **8,702.04 s (~2.42 hrs)** |

---

## 9. Citation and Reliability Analysis

### 9.1 Multi-Signal Answerability ROC Analysis (Phase 3E)
Phase 3E evaluated five retrieval signals to determine whether retrieval relevance can filter unanswerable questions:

| Signal | ROC-AUC | PR-AUC (Answerable) | Answerable Mean (Std) | Unanswerable Mean (Std) | Score Overlap Range |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dense Cosine** | 0.8800 | 0.9302 | 0.8208 (0.037) | 0.7530 (0.037) | [0.7202, 0.8432] |
| **BM25 Score** | 0.6824 | 0.8196 | 33.61 (15.32) | 24.28 (9.81) | [10.93, 44.50] |
| **Hybrid RRF** | 0.7004 | 0.8713 | 0.0346 (0.007) | 0.0298 (0.007) | [0.0198, 0.0435] |
| **Cross-Encoder Top-1** | **0.9608** | **0.9803** | 3.568 (2.531) | -1.545 (2.585) | [-2.62, 2.87] |
| **Cross-Encoder Margin** | 0.6856 | 0.8076 | 2.112 (1.758) | 1.159 (1.096) | [0.03, 4.31] |

### 9.2 The Limits of Score Calibration
Even with calibrated thresholds on the strongest signal (`ce_top1` at threshold 0.9833, representing unbounded logits rather than calibrated probabilities):
- **False Rejections (Over-Abstention):** 1 answerable question (`M018`) was rejected.
- **False Acceptances (Under-Abstention):** 4 unanswerable questions (`U002`, `U007`, `U016`, `U019`) passed the threshold because distractors had high topical similarity.
- **Scientific Conclusion:** Retrieval scores cannot guarantee answerability. Answerability requires context verification by the generator.

### 9.3 Forensic Audit of the 6 Citation Failures
A forensic audit confirmed that zero citations referenced nonexistent papers, but malformed formatting and document-index swaps occurred:
1. `F002`: Emitted `[Doc 6 | ID: 2611.14413#c0_4fc8292d24f5a312]`. Chunk was in context at `Doc 7`. (Document-index swap).
2. `F020`: Emitted `2611.14492#c1_2611.14492#c1_efeb3520ad98d546`. (Token prefix doubling).
3. `M008`: Emitted `261.14401#c30_ec3ed89ae150a1c8`. (Typo in arXiv ID prefix `261.` vs `2611.`).
4. `M010`: Emitted `[Doc 3 | ID: 2611.14459#c14_aef2e75c65f8ed2e]`. Chunk was in context at `Doc 5`. (Document-index swap).
5. `M010`: Emitted `[Doc 1 | ID: 2611.14421#c4_e4fd44873ce94cda]`. Chunk was in context at `Doc 2`. (Document-index swap).
6. `U016`: Emitted `[Doc 5 | ID: c25_aecfbec8d72cba81]`. (Truncated paper prefix on unanswerable question).

---

## 10. Human Review — Pending Manual Validation

> [!IMPORTANT]
> In strict compliance with research methodology, human review is officially reported as **NOT COMPLETED**. Automated metrics are never substituted for human judgments.

A stratified representative sample of 20 questions was prepared in Phase 5B:
- **10 Single-Hop Questions:** `F001`–`F010` ([review_batches/phase_5a_batch_01_F001_F010.md](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/review_batches/phase_5a_batch_01_F001_F010.md))
- **5 Multi-Chunk Questions:** `M002`, `M004`, `M007`, `M008`, `M010` ([review_batches/phase_5b_batch_02_M001_M020.md](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/review_batches/phase_5b_batch_02_M001_M020.md))
- **5 Unanswerable Questions:** `U001`, `U008`, `U016`, `U021`, `U024` ([review_batches/phase_5b_batch_03_U001_U025.md](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/review_batches/phase_5b_batch_03_U001_U025.md))
- **Consolidated Tracking Ledger:** [evaluation/PHASE_5B_HUMAN_REVIEW_TRACKER.md](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/PHASE_5B_HUMAN_REVIEW_TRACKER.md)

All fields (`Correctness`, `Completeness`, `Evidence Support`, `Citation Quality`, `Abstention Appropriateness`) remain initialized to `pending`.

---

## 11. Latency and Computational Constraints

ScholarRAG was evaluated entirely on local consumer hardware without GPU acceleration for generation:
- **Hardware Profile:** Intel Core i7 (6 physical cores, 12 threads), 16 GB RAM, Windows 11.
- **Sparse Retrieval Latency:** 6.3 ms to 10.0 ms.
- **Dense Embedding & Search Latency:** ~180 ms to 204 ms.
- **Total Hybrid Retrieval Pipeline:** 188.6 ms (P50) to 251.3 ms (initial warm mean).
- **Generation Latency (Qwen 2.5 3B via Ollama):** Mean generation latency of **115.75 s per query** (Median P50: **103.90 s**, P95: **153.53 s**). Mean total pipeline latency: **116.02 s**.
- **Peak RAM Footprint:** ~2.8 GB total (Ollama model process: ~2.4 GB, Python runtime + Qdrant: ~400 MB).

---

## 12. Known Failure Cases

The evaluation identified five specific defects documented in [evaluation/FINAL_BUG_TRIAGE.md](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/FINAL_BUG_TRIAGE.md):

1. **Document-Index Citation Swaps (`BUG-P0-1`):** Model emits the correct canonical chunk hash but shifts the bracketed document index (`[Doc 6]` instead of `[Doc 7]` in `F002`; `[Doc 3]` for Doc 5, and `[Doc 1]` for Doc 2 in `M010`).
2. **False-Negative Abstention on `U016` (`BUG-P0-2`):** Model attempted an answer and generated a malformed citation on an unanswerable question querying zero-shot hyperparameters.
3. **Multi-Chunk Over-Abstention (`BUG-P1-1`):** The model abstained on 40.0% of multi-chunk questions (8/20), exhibiting excessive conservatism when evidence spanned across distinct paper sections.
4. **Incomplete Multi-Chunk Synthesis (`BUG-P1-2`):** In `M002`, the model answered only the first clause of a compound prompt and cited only one of two gold chunks.
5. **Token Prefix Stutters (`BUG-P1-3`):** In `F020` (prefix doubled) and `M008` (arXiv ID typo `261.` vs `2611.`), minor generative token stutters caused Level 1 regex rejection.

*Note on Resolution Status:* These defects are formally diagnosed and triaged; no fixes have been implemented yet, preserving historical benchmark integrity.

---

## 13. Limitations

1. **Citation Syntax vs. Semantic Entailment:** A 91.89% Level 1 citation validity rate proves that citations reference real in-context chunks in the correct format; it does not prove semantic claim entailment.
2. **Behavioral Abstention vs. Correct Abstention:** An observed unanswerable abstention rate of 96.0% (24/25) reflects model refusal behavior; human verification is required to confirm semantic refusal correctness.
3. **Retrieval on Unanswerable Queries:** Unanswerable questions do not have "perfect retrieval"; they retrieve nearest false distractors.
4. **Corpus Scale Scope:** ScholarRAG is benchmarked on a 30-paper pilot corpus. Scaling to tens of thousands of papers will require hierarchical clustering or metadata pre-filtering.

---

## 14. Final Conclusions

ScholarRAG demonstrates that an open-source, small-parameter local RAG pipeline can achieve high retrieval recall (0.9100 Recall@10) and robust grounding (91.89% Level 1 citation validity) without relying on commercial cloud APIs.

By combining hybrid sparse-dense search, canonical chunk identifiers, automated multi-level citation validation, and frozen multi-task benchmarking, ScholarRAG establishes an auditable, scientifically sound foundation for reliable academic AI assistants.
