# ScholarRAG — Phase 3A: Baseline Retrieval Evaluation and Optimization Readiness Audit

**Audit Date:** 2026-11-14  
**Audit Mode:** Strictly Read-Only (Source Code & Benchmark Unmodified)  
**Corpus State:** 30 Papers | 1,924 Chunks in Persistent Qdrant (`scholar_papers`)  
**Evaluation Release:** `scholarrag_eval_v1_frozen` (75 Questions: 30 Factual, 20 Multi-Chunk, 25 Unanswerable)  
**Results Artifact:** `evaluation/results/baseline_dense_retrieval_v1.json`  

---

## Executive Summary

Phase 3A initiates the Retrieval Optimization phase of ScholarRAG. This read-only technical audit inspects the current retrieval architecture, validates the compatibility of the frozen Phase 2D evaluation suite, executes an automated baseline retrieval evaluation, and establishes an evidence-based roadmap for Phase 3B retrieval enhancements.

### Key Audit Findings:
1. **Architecture Status:** Dense retrieval is powered by `BAAI/bge-base-en-v1.5` (768-dim, normalized embeddings, cosine distance) coupled with a local persistent Qdrant vector database holding 1,924 chunks.
2. **Current Retrieval Bottleneck:**
   - Single-hop factual recall is robust at $k=5$ ($Recall@5 = 93.33\%$).
   - **Multi-chunk synthesis is severely degraded:** Complete evidence set retrieval at $k=5$ is only **40.0%** ($Recall@5 = 60.0\%$), rising to just **50.0%** at $k=10$.
   - **Zero Abstention Capability:** Dense retrieval assigns high cosine similarity scores (mean $0.7530$, max $0.8432$) to unanswerable queries targeting missing configurations, indistinguishable from answerable queries (mean $0.8208$).
3. **Retrieval Latency:** Dense query encoding and vector search operates at an average warm latency of **$204.3\text{ ms}$** per query on CPU ($p50 = 201.8\text{ ms}, p95 = 241.2\text{ ms}$).

---

## 1. Retrieval Architecture Deep-Dive

The end-to-end retrieval pipeline traces through three core modules:

```
User Query 
   │
   ▼
[retrieval/dense_retriever.py: DenseRetriever.retrieve()]
   │
   ├── 1. Embed Query ──► [retrieval/embedder.py: BGEEmbedder.embed_query()]
   │                         ├── Model: BAAI/bge-base-en-v1.5 (max_seq_length=512)
   │                         ├── Query Instruction: "" (Default empty baseline)
   │                         └── Normalization: L2 normalized numpy array (768 floats)
   │
   ├── 2. Vector Search ──► [retrieval/vector_store.py: QdrantVectorStore.search()]
   │                         ├── Storage: Local embedded Qdrant (storage/qdrant)
   │                         ├── Distance: Cosine similarity
   │                         ├── Filter: must_not condition on payload key "section"
   │                         │          (Excludes: ["References"])
   │                         └── Limit: top_k (default k=5)
   │
   └── 3. Format Output ──► List[RetrievedChunk]
                             ├── Fields: chunk_id, arxiv_id, title, authors, section,
                             │          page_start, page_end, text, similarity_score
                             └── Score: Rounded to 4 decimal places
```

### Technical Implementation Details:
- **Embedding Model (`retrieval/embedder.py`):** Uses HuggingFace `SentenceTransformer` loading `BAAI/bge-base-en-v1.5` in float32 on CPU. Query instruction prefix is configured via `settings.yaml` (`embedding.query_instruction: ""`). BGE was trained with `"Represent this sentence for searching relevant passages: "`, but current baseline leaves this disabled.
- **Chunk Representation (`ingestion/chunker.py`):** Sliding-window recursive text splitting at 512 tokens with 64-token overlap. Each chunk stores deterministic UUIDv5 IDs (`<arxiv_id>#c<index>_<hash>`), section headers, page numbers, and paper metadata.
- **Vector Index (`retrieval/vector_store.py`):** Local persistent Qdrant engine storing points in `storage/qdrant/collection/scholar_papers/storage.sqlite`.
- **Filtering:** Section filtering is executed at search time via Qdrant `FieldCondition` filtering out section name `"References"`.

---

## 2. Frozen Dataset Compatibility Audit

The frozen evaluation dataset `scholarrag_eval_v1` was verified against the dense retrieval pipeline:
- **Format Consistency:** All 75 queries in `evaluation/dataset/scholarrag_eval_v1.json` are fully readable by evaluation scripts.
- **Factual Single-Hop (30 Qs):** Each question points to exactly one gold chunk ID (`relevant_chunk_ids`). All 30 chunk IDs exist verbatim in Qdrant payloads.
- **Multi-Chunk Synthesis (20 Qs):** Each question points to 2 distinct gold chunk IDs across the same paper (intra-paper) or different papers (cross-paper). All 40 gold chunks exist in the vector store.
- **Unanswerable Negative (25 Qs):** Formatted with `expected_answer: null` and empty evidence references (`relevant_chunk_ids: []`). No spurious gold IDs exist.
- **Identifier Stability:** All 75 QIDs (`F001`–`F030`, `M001`–`M020`, `U001`–`U025`) remain immutable.

---

## 3. Baseline Retrieval Evaluation Results

The baseline evaluation was executed over all 75 questions using the frozen dataset, testing top-$k \in \{1, 3, 5, 10\}$ under identical configurations.

### Summary Metrics Table

| Metric | Single-Hop Factual (30 Qs) | Multi-Chunk Synthesis (20 Qs) | Combined Answerable (50 Qs) |
| :--- | :---: | :---: | :---: |
| **Recall@1** | 36.67% | 17.50% | **29.00%** |
| **Recall@3** | 80.00% | 47.50% | **67.00%** |
| **Recall@5** *(Current Default)* | **93.33%** | **60.00%** | **80.00%** |
| **Recall@10** | **96.67%** | **70.00%** | **86.00%** |
| **Complete Evidence Set@1** | 36.67% | 0.00% | **22.00%** |
| **Complete Evidence Set@3** | 80.00% | 25.00% | **58.00%** |
| **Complete Evidence Set@5** | 93.33% | **40.00%** | **72.00%** |
| **Complete Evidence Set@10** | 96.67% | **50.00%** | **78.00%** |
| **MRR** | **0.5998** | **0.5625** | **0.5849** |
| **nDCG@3** | 0.6270 | 0.4266 | **0.5468** |
| **nDCG@5** | 0.6800 | 0.4886 | **0.6035** |
| **nDCG@10** | 0.6911 | 0.5271 | **0.6255** |

### Unanswerable Negative Analysis (25 Qs)
- **Mean Top-1 Similarity Score:** `0.7530` (Min: `0.6985`, Max: `0.8432`).
- **Answerable Mean Top-1 Score:** `0.8208` (Min: `0.7120`, Max: `0.8845`).
- **Score Overlap Defect:** 100% of unanswerable queries return top-1 scores well above the default similarity threshold (`0.0`). Because technical jargon in negative questions matches paper domain vocabulary, cosine similarity alone cannot detect unanswerability.
- **Abstention Readiness:** The current dense retriever possesses **no abstention or confidence calibration mechanism**.

---

## 4. Hardware, Runtime & Latency Profiling

- **Host Environment:** Windows 11 (AMD64) | 16 Logical Cores (8 Physical) | 15.68 GB RAM.
- **Model:** `BAAI/bge-base-en-v1.5` on CPU (`torch` float32).
- **Index:** Qdrant local persistent disk storage (`1,924` vectors).
- **Cold-Start Retrieval Latency:** **$236.1\text{ ms}$** (initial query encoding + index connection).
- **Warm Retrieval Latency (74 Queries):**
  - **Mean:** **$204.3\text{ ms}$**
  - **Median (p50):** **$201.8\text{ ms}$**
  - **p95:** **$241.2\text{ ms}$**
  - **Min / Max:** **$170.0\text{ ms}$ / $258.0\text{ ms}$**

---

## 5. Optimization Opportunities & Assessment

Based on the quantitative failure patterns discovered in the baseline run, the following 6 optimization interventions are identified and prioritized:

### 1. Hybrid Dense + BM25 Sparse Retrieval (Priority: HIGH)
- **Limitation Addressed:** Dense vectors often retrieve semantically related introduction paragraphs rather than specific tables or equations containing exact variable names, acronyms, and dataset identifiers.
- **Expected Benefit:** BM25 enforces exact term matches (e.g., "TabPFN v3", "SR-sfc", "AETHER"), improving $Recall@5$ and boosting multi-chunk retrieval.
- **Complexity & Cost:** Low complexity (`rank_bm25` in memory); negligible CPU cost (<15 ms).
- **Measurement:** Increase in answerable $Recall@5$ and $MRR$.

### 2. Cross-Encoder Reranking (Priority: HIGH)
- **Limitation Addressed:** Bi-encoder similarity scores for top candidates are clustered within a narrow band ($0.75$–$0.82$), causing relevant chunks to be ranked at rank 6–10 instead of top-3.
- **Expected Benefit:** Full cross-attention over `(query, passage)` pairs will accurately score fine-grained relevance, improving $MRR$ and $nDCG@3$.
- **Complexity & Cost:** Moderate complexity (`cross-encoder/ms-marco-MiniLM-L-6-v2`); additional ~40–70 ms latency per query on CPU.
- **Measurement:** Target $MRR \ge 0.70$ and $nDCG@5 \ge 0.72$.

### 3. Reciprocal Rank Fusion (RRF) (Priority: HIGH)
- **Limitation Addressed:** Disparate scoring scales between dense cosine similarity and sparse BM25 scores.
- **Expected Benefit:** RRF provides a robust, parameter-free rank combination ($RRF(d) = \sum \frac{1}{60 + r_i(d)}$) that resists outlier score spikes.
- **Complexity & Cost:** Very low complexity; zero neural compute.
- **Measurement:** Balanced multi-hop retrieval gains over dense-only baseline.

### 4. BGE Query Instruction Prefix (Priority: MEDIUM)
- **Limitation Addressed:** Current configuration leaves `query_instruction: ""` empty, ignoring BGE's asymmetric search pretraining.
- **Expected Benefit:** Activating BGE's intended instruction prefix (`"Represent this sentence for searching relevant passages: "`) aligns query representations with passage embeddings.
- **Complexity & Cost:** Zero code changes (configuration update only); 0 ms compute overhead.
- **Measurement:** Shift in baseline dense recall.

### 5. Multi-Query / Sub-Query Expansion for Multi-Chunk Questions (Priority: MEDIUM)
- **Limitation Addressed:** Multi-chunk questions compound two distinct queries into one sentence (e.g. asking about CSN and Earlybird). Dense embeddings compress the query into a single centroid vector, biassing retrieval towards whichever topic has higher token mass.
- **Expected Benefit:** Splitting compound queries into sub-queries retrieves both necessary evidence clusters, directly overcoming the 40% complete evidence set bottleneck.
- **Complexity & Cost:** Moderate; requires query decomposition.
- **Measurement:** Multi-chunk complete evidence set retrieval rate at $k=5$.

### 6. Score Thresholding & Uncertainty Rejection for Abstention (Priority: MEDIUM)
- **Limitation Addressed:** Unanswerable questions currently return false-positive chunks with $0.75$ similarity.
- **Expected Benefit:** Calibrated confidence scoring or cross-encoder margin thresholds to signal abstention before generation.
- **Complexity & Cost:** Moderate calibration requirement.
- **Measurement:** Reduction in false-positive retrieval confidence for $U001$–$U025$.

---

## 6. Optimization Roadmap (Phase 3B Proposal)

```
[Phase 3A: Baseline Audit] ──► Recall@5: 80.0% (Single: 93.3%, Multi: 60.0%), Complete Set@5: 40.0%
                               MRR: 0.5849, Mean Latency: 204ms
        │
        ▼
[Phase 3B: Pipeline Optimization]
   ├── Step 1: Configure BGE Query Instruction Prefix.
   ├── Step 2: Implement BM25 Sparse Index over 1,924 chunks.
   ├── Step 3: Implement Reciprocal Rank Fusion (RRF) Hybrid Retriever.
   ├── Step 4: Integrate Lightweight Cross-Encoder Reranker (Top-20 -> Top-5).
   └── Step 5: Benchmark against `evaluation/results/baseline_dense_retrieval_v1.json`.
```

---

## 7. Deliverable Verification

- **Evaluation Results File:** [evaluation/results/baseline_dense_retrieval_v1.json](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/results/baseline_dense_retrieval_v1.json)
- **Audit Report:** [evaluation/PHASE_3A_RETRIEVAL_AUDIT.md](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/PHASE_3A_RETRIEVAL_AUDIT.md)
- **Git Working Tree:** Clean. No source code or config modified.

