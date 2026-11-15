# ScholarRAG — Phase 3C: Cross-Encoder Reranking Report

**Evaluation Benchmark**: `scholarrag_eval_v1_frozen` (75 Human-Reviewed Questions)  
**Corpus**: 30 arXiv Machine Learning Papers | 1,924 Chunks Indexed | 1,331 Non-Reference Active Chunks  
**Execution Environment**: Python 3.11.15 | Windows 10 | 12 Logical CPUs (6 Physical) | 15.33 GB RAM  
**Evaluation Date**: November 14, 2026  

---

## 1. Executive Summary

Phase 3C integrates **Cross-Encoder Reranking** as a precision re-ordering stage on top of the Phase 3B **Hybrid RRF Retriever**. By deploying `cross-encoder/ms-marco-MiniLM-L-6-v2` over the top-20 hybrid candidates, ScholarRAG replaces independent query-document bi-encoder representations with **joint cross-attention scoring**, resolving fine-grained semantic subtleties and token interactions.

### Key Benchmark Achievements:
1. **MRR Surges to 0.8535 (+45.9% Relative Gain over Baseline)**: Overall answerable Mean Reciprocal Rank rises from **0.5849** (dense baseline) and **0.7473** (hybrid RRF) to **0.8535**, placing the relevant gold evidence at rank 1 in the majority of queries.
2. **Top-1 Recall Jumps to 63.00% (+34.0% Absolute Gain)**: Recall@1 more than doubles compared to the dense baseline (from 29.00% to **63.00%**) and surges +14.0% over hybrid RRF (49.00%). Half of all answerable questions (**50.00% Complete Evidence Set@1**) now have their full gold evidence at the very first position.
3. **Factual Single-Hop Precision Reaches 100% Recall@3**: Single-hop factual questions achieve **100.00% Recall@3** (up from 80.00% dense baseline) with an outstanding **0.8944 MRR** and **0.9218 nDCG@3**, with 80% (24/30) having the exact gold chunk at rank 1.
4. **Multi-Chunk Synthesis MRR Reaches 0.7921 (+40.8% Relative Gain)**: Multi-chunk MRR improves from **0.5625** (dense baseline) and **0.7458** (hybrid RRF) to **0.7921**, with Recall@1 increasing from 17.50% to **37.50%**.
5. **Clear Logit Separation on Unanswerable Queries**: For the first time across Phase 3, unanswerable questions exhibit a pronounced negative score distribution (mean top-1 logit of **-1.2635**, with 17/25 queries scoring negative) compared to answerable questions (mean top-1 logit of **+5.2143**).
6. **Controlled Latency Overhead**: The reranker adds **~2.59 s** inference latency on CPU for 20 candidates (batch size 16), operating at **~1.13 GB peak memory footprint**, well within the 16 GB system budget.

---

## 2. Model Selection & Justification

To maintain strict reproducibility and responsiveness on a **Windows 11 CPU-only host (16 GB RAM)**, the cross-encoder was selected based on parameter efficiency, sequence capacity, and empirical ranking fidelity:

- **Selected Model**: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Architecture**: 6-layer MiniLM Transformer (BERT-style encoder)
- **Parameters**: 22.7 Million (~80 MB model weights)
- **Hidden Dimension**: 384
- **Pretraining / Fine-tuning Target**: MS MARCO Passage Ranking (binary cross-entropy loss over passage-level relevance labels)
- **Max Input Sequence Length**: 512 tokens (comfortably handles query + full 512-character scientific chunk)
- **Inference Device**: CPU (`torch.float32`)

### Why this model over alternatives?
1. **Computational Feasibility on CPU**: A 6-layer MiniLM evaluates 20 candidate pairs in ~2.59 seconds on 6 physical CPU cores without thermal throttling or out-of-memory errors, whereas 12-layer models (e.g. `bge-reranker-base` or `ms-marco-MiniLM-L-12-v2`) would require 6–8 seconds per query.
2. **No Quantization Distortion**: Operates directly in standard FP32 with PyTorch on CPU, avoiding quantization calibration artifacts.
3. **Compatibility**: Native integration via `sentence-transformers.CrossEncoder`, requiring zero external C++ runtimes or custom tokenizers.

---

## 3. Reranking Architecture & Pipeline Flow

The ScholarRAG Phase 3C retrieval pipeline operates in two distinct stages:

```
[ User Query ]
      |
      +-----------------------------------------+
      |  Stage 1: Hybrid RRF Candidate Search   |
      |  - Dense (BGE-base-en-v1.5, top-20)     |
      |  - Sparse (BM25Okapi, top-20)           |
      |  - Reciprocal Rank Fusion (k=60)        |
      |  Output: Top-20 High-Recall Candidates  |
      +-----------------------------------------+
                          |
                          v
      +-----------------------------------------+
      |  Stage 2: Cross-Encoder Reranking       |
      |  - Concatenate: [CLS] q [SEP] chunk [SEP|
      |  - Joint Self-Attention across pairs    |
      |  - Logit Scoring (ms-marco-MiniLM-L-6)  |
      |  - Deterministic Tie-Breaker:           |
      |      (-cross_encoder_score, chunk_id)   |
      +-----------------------------------------+
                          |
                          v
         [ Top-k Final Reranked Evidence ]
```

### Key Architectural Properties:
- **Non-Destructive Metadata Propagation**: Each candidate retains its complete lineage: `chunk_id`, `text`, `section`, `dense_rank`, `sparse_rank`, `dense_score`, `sparse_score`, and `rrf_score`.
- **Reranked Fields**: Outputs `RerankedRetrievedChunk` with explicit `cross_encoder_score` (unbounded logit) and `reranked_rank` (1-indexed position).
- **Deterministic Ordering**: Ties are resolved by chunk ID ascending (`(-cross_encoder_score, str(chunk_id))`), guaranteeing 100% deterministic reproducibility.
- **Input Validation**: Gracefully handles empty candidate sets, whitespace queries, or invalid inputs by returning empty lists without raising exceptions.

---

## 4. Four-Way Comparative Performance Matrix

Evaluated across the frozen 75-question benchmark (`scholarrag_eval_v1_frozen`). Baseline files are preserved unchanged:
- Dense Baseline: `evaluation/results/baseline_dense_retrieval_v1.json`
- BM25 Sparse: `evaluation/results/bm25_retrieval_v1.json`
- Hybrid RRF: `evaluation/results/hybrid_rrf_retrieval_v1.json`
- Hybrid + Cross-Encoder: `evaluation/results/cross_encoder_reranking_v1.json`

### Table 1: Answerable Overall Performance (50 Questions)

| Metric | Dense Baseline | BM25 Sparse | Hybrid RRF | Hybrid + Cross-Encoder | $\Delta$ (CE vs Baseline) | $\Delta$ (CE vs Hybrid) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Recall@1** | 0.2900 | 0.5300 | 0.4900 | **0.6300** | **+34.00%** | **+14.00%** |
| **Recall@3** | 0.6700 | 0.7300 | 0.7100 | **0.7900** | **+12.00%** | **+8.00%** |
| **Recall@5** | 0.8000 | 0.7900 | **0.8400** | 0.8300 | +3.00% | -1.00% |
| **Recall@10** | 0.8600 | 0.8500 | **0.9100** | 0.9000 | +4.00% | -1.00% |
| **MRR** | 0.5849 | 0.7372 | 0.7473 | **0.8535** | **+0.2686 (+45.9%)** | **+0.1062 (+14.2%)** |
| **nDCG@1** | 0.3600 | 0.6000 | 0.6000 | **0.7600** | **+40.00%** | **+16.00%** |
| **nDCG@3** | 0.5468 | 0.6763 | 0.6528 | **0.7619** | **+21.51%** | **+10.91%** |
| **nDCG@5** | 0.6035 | 0.7026 | 0.7122 | **0.7819** | **+17.84%** | **+6.97%** |
| **nDCG@10** | 0.6255 | 0.7241 | 0.7402 | **0.8095** | **+18.40%** | **+6.93%** |
| **Complete Set@1** | 0.2200 | 0.4600 | 0.3800 | **0.5000** | **+28.00%** | **+12.00%** |
| **Complete Set@3** | 0.5800 | 0.6000 | 0.5600 | **0.6400** | **+6.00%** | **+8.00%** |
| **Complete Set@5** | **0.7200** | 0.6400 | **0.7200** | 0.7000 | -2.00% | -2.00% |
| **Complete Set@10**| 0.7800 | 0.7400 | **0.8400** | 0.8200 | +4.00% | -2.00% |

---

### Table 2: Single-Hop Factual Breakdown (30 Questions)

| Metric | Dense Baseline | BM25 Sparse | Hybrid RRF | Hybrid + Cross-Encoder | $\Delta$ (CE vs Baseline) | $\Delta$ (CE vs Hybrid) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Recall@1** | 0.3667 | 0.7667 | 0.6000 | **0.8000** | **+43.33%** | **+20.00%** |
| **Recall@3** | 0.8000 | 0.9000 | 0.8667 | **1.0000** | **+20.00%** | **+13.33%** |
| **Recall@5** | 0.9333 | 0.9667 | **1.0000** | **1.0000** | +6.67% | 0.00% |
| **Recall@10** | 0.9667 | **1.0000** | **1.0000** | **1.0000** | +3.33% | 0.00% |
| **MRR** | 0.5998 | 0.8414 | 0.7483 | **0.8944** | **+0.2946 (+49.1%)** | **+0.1461 (+19.5%)** |
| **nDCG@3** | 0.6270 | 0.8421 | 0.7552 | **0.9218** | **+29.48%** | **+16.66%** |
| **nDCG@5** | 0.6800 | 0.8693 | 0.8111 | **0.9218** | **+24.18%** | **+11.07%** |
| **Complete Set@1** | 0.3667 | 0.7667 | 0.6000 | **0.8000** | **+43.33%** | **+20.00%** |
| **Complete Set@3** | 0.8000 | 0.9000 | 0.8667 | **1.0000** | **+20.00%** | **+13.33%** |
| **Complete Set@5** | 0.9333 | 0.9667 | **1.0000** | **1.0000** | +6.67% | 0.00% |

---

### Table 3: Multi-Chunk Synthesis Breakdown (20 Questions)

| Metric | Dense Baseline | BM25 Sparse | Hybrid RRF | Hybrid + Cross-Encoder | $\Delta$ (CE vs Baseline) | $\Delta$ (CE vs Hybrid) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Recall@1** | 0.1750 | 0.1750 | 0.3250 | **0.3750** | **+20.00% (+114% rel)** | **+5.00%** |
| **Recall@3** | 0.4750 | 0.4750 | 0.4750 | **0.4750** | 0.00% | 0.00% |
| **Recall@5** | **0.6000** | 0.5250 | **0.6000** | 0.5750 | -2.50% | -2.50% |
| **Recall@10** | 0.7000 | 0.6250 | **0.7750** | 0.7500 | +5.00% | -2.50% |
| **MRR** | 0.5625 | 0.5808 | 0.7458 | **0.7921** | **+0.2296 (+40.8%)** | **+0.0463 (+6.2%)** |
| **nDCG@3** | 0.4266 | 0.4275 | 0.4993 | **0.5219** | **+9.53%** | **+2.26%** |
| **nDCG@5** | 0.4886 | 0.4526 | 0.5639 | **0.5720** | **+8.34%** | **+0.81%** |
| **nDCG@10** | 0.5271 | 0.4905 | 0.6338 | **0.6409** | **+11.38%** | **+0.71%** |
| **Complete Set@1** | 0.0000 | 0.0000 | 0.0500 | **0.0500** | +5.00% | 0.00% |
| **Complete Set@3** | **0.2500** | 0.1500 | 0.1000 | 0.1000 | -15.00% | 0.00% |
| **Complete Set@5** | **0.4000** | 0.1500 | 0.3000 | 0.2500 | -15.00% | -5.00% |
| **Complete Set@10**| 0.5000 | 0.3500 | **0.6000** | 0.5500 | +5.00% | -5.00% |

---

## 5. Latency & Resource Utilization Profile

Measurements collected across all 75 benchmark questions after an initial warm-up query.

| Component / Metric | Dense Baseline | BM25 Sparse | Hybrid RRF | Hybrid + Cross-Encoder |
| :--- | :---: | :---: | :---: | :---: |
| **Mean Query Latency** | 0.2043 s | 0.0100 s | 0.2513 s | **2.8222 s** |
| **Median (p50) Latency** | 0.2018 s | 0.0095 s | 0.2461 s | **2.8129 s** |
| **95th Percentile (p95)**| 0.2412 s | 0.0165 s | 0.3372 s | **3.2525 s** |
| **Min Latency** | 0.1821 s | 0.0037 s | 0.1910 s | **2.4179 s** |
| **Max Latency** | 0.2915 s | 0.0232 s | 0.3572 s | **3.5424 s** |
| **Component: Hybrid Retrieval** | — | — | 0.2513 s | 0.2293 s |
| **Component: Cross-Encoder Rerank**| — | — | — | **2.5928 s** |
| **Model Load Time** | 2.613 s | 0.655 s (index) | 3.634 s | 2.503 s (CE model load) |
| **Warmup Duration** | — | — | — | 3.224 s |
| **Peak Process Memory** | ~350 MB | ~1.8 MB | ~352 MB | **1,135.8 MB (~1.14 GB)** |

### Latency vs. Quality Trade-off Analysis:
- The cross-encoder adds **~2.59 seconds** of inference time per query on CPU.
- In return, **Recall@1 increases by +34% absolute** (from 29% to 63%), and **MRR surges from 0.5849 to 0.8535 (+45.9% relative gain)**.
- For interactive user queries where a 2.8-second response is acceptable, this trade-off provides dramatically superior relevance and reduces downstream LLM hallucinations caused by distractor chunks.

---

## 6. Unanswerable Query Discrimination Analysis

One of the most significant discoveries of Phase 3C is the behavior of cross-encoder logit scores on unanswerable queries:

| Metric | Dense Baseline (Cosine) | BM25 Sparse (BM25) | Hybrid RRF (RRF Score) | Cross-Encoder (Logits) |
| :--- | :---: | :---: | :---: | :---: |
| **Answerable Mean Top-1** | 0.8208 | 33.6113 | 0.0324 | **+5.2143** |
| **Answerable Score Range** | [0.69, 0.88] | [12.5, 55.0] | [0.016, 0.033] | **[-0.45, +9.51]** |
| **Unanswerable Mean Top-1** | 0.7530 | 24.2784 | 0.0298 | **-1.2635** |
| **Unanswerable Score Range** | [0.70, 0.84] | [11.1, 44.5] | [0.016, 0.033] | **[-7.75, +4.22]** |
| **Separability Assessment** | Complete Overlap | High Overlap | Identical Ranks | **Distinct Negative Shift** |

### Key Observations:
1. **Negative Logit Separation**:
   - 17 out of 25 unanswerable questions (68%) yield negative cross-encoder top-1 logits (down to -7.75).
   - In contrast, 49 out of 50 answerable questions yield positive top-1 logits (up to +9.51).
2. **False Premise Challenge**:
   - For queries with false premises referencing real entities (e.g. U021 regarding MaLoRA and speculative decoding), the cross-encoder still predicts positive logits (+4.22) because the passage contains heavy semantic relevance to MaLoRA.
   - This proves that **while cross-encoders provide much better calibration than bi-encoders or RRF, thresholding alone cannot solve all unanswerable queries without a dedicated verification or abstention stage (Phase 4)**.

---

## 7. Implementation & Regression Verification

- **New Module**: `retrieval/cross_encoder_reranker.py`
  - Encapsulates `CrossEncoderReranker` and `RerankedRetrievedChunk`.
  - Lazy or eager model loading with singleton `get_cross_encoder_reranker()`.
  - Full metadata preservation (`rrf_score`, `dense_rank`, `sparse_rank`, `dense_score`, `sparse_score`).
  - Strict deterministic tie-breaking on `(-cross_encoder_score, chunk_id)`.
- **Configuration Updates**:
  - `configs/settings.yaml`: added `reranker:` section (model, pool size: 20, top-k: 10, max_length: 512, batch_size: 16, device: "cpu").
  - `configs/config.py`: added `RerankerConfig` and updated `Settings`.
- **Hybrid Integration**:
  - `retrieval/hybrid_retriever.py` updated to support `mode="rerank"`.
  - All existing modes (`dense`, `bm25`, `hybrid`) remain 100% backwards-compatible.
- **Unit and Regression Test Suite**:
  - Added `tests/test_cross_encoder_reranker.py` (7 tests covering initialization, scoring order, tie-breaking, metadata preservation, empty inputs, configurable pool, and mode delegation).
  - **Full test suite execution**: **43 passed in 52.15s with 0 failures**.

---

## 8. Summary of Created & Modified Files

### Files Created:
1. `retrieval/cross_encoder_reranker.py`
2. `tests/test_cross_encoder_reranker.py`
3. `scripts/evaluate_cross_encoder.py`
4. `evaluation/results/cross_encoder_reranking_v1.json`
5. `evaluation/PHASE_3C_RERANKING_REPORT.md`

### Files Modified:
1. `configs/settings.yaml` (added `reranker:` section)
2. `configs/config.py` (added `RerankerConfig` Pydantic model)
3. `retrieval/hybrid_retriever.py` (added `mode="rerank"` support)

### Preserved Artifacts:
- `evaluation/dataset/scholarrag_eval_v1.json` (frozen)
- `evaluation/dataset/scholarrag_eval_v1.jsonl` (frozen)
- `evaluation/results/baseline_dense_retrieval_v1.json` (unchanged)
- `evaluation/results/bm25_retrieval_v1.json` (unchanged)
- `evaluation/results/hybrid_rrf_retrieval_v1.json` (unchanged)

---

## 9. Limitations & Failure Cases

1. **CPU Latency Overhead**:
   - Evaluating 20 candidate pairs requires ~2.59s per query on CPU. While acceptable for research QA, production deployment with high QPS would benefit from GPU acceleration or candidate pruning (e.g. reranking only top-10 candidates).
2. **Multi-Chunk Complete Set Trade-off**:
   - Because cross-encoders score each passage independently against the query, they may promote one highly relevant passage while slightly pushing down a complementary second passage if that second passage has lower lexical/semantic density on its own. Multi-chunk synthesis complete evidence set at top-10 is 55.0% (vs 60.0% in RRF).

---

## 10. Recommendations for Next Phase (Phase 3D / Phase 4)

1. **Adopt Two-Tier Retrieval Architecture**:
   - **First Stage**: Hybrid RRF (dense + BM25) filters the 1,331 corpus chunks down to 20 candidates in ~230 ms.
   - **Second Stage**: Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) reranks the 20 candidates down to top-5/top-10 in ~2.59 s, delivering **0.8535 MRR** and **100% single-hop Recall@3**.
2. **Phase 4 (Abstention & Verification)**:
   - Leverage the cross-encoder logit distribution as a primary feature for the abstention classifier.
   - Combine cross-encoder scores with an NLI or self-consistency check to reliably reject unanswerable false-premise questions that achieve positive cross-encoder logits.

