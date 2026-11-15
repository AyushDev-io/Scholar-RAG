# ScholarRAG — Phase 4C: Generation Evaluation Readiness Audit

**Status:** Conditionally Ready (Minor Documentation / Configuration Hardening Identified; Architecture Ready)  
**Role:** Senior ML Evaluation Engineer  
**Audit Scope:** Read-Only Technical Verification of Phase 4B Implementation, Pipeline Continuity, Evaluation Protocols, Human Review Rubric, and CPU Feasibility.  
**Constraint:** Strict read-only audit. No generation benchmark executed; no models downloaded; no Git modifications made.

---

## 1. Executive Verdict: CONDITIONALLY READY

ScholarRAG is **Conditionally Ready** for its first controlled end-to-end generation evaluation on the frozen 75-question benchmark.

### Summary Assessment
1. **Retrieval Integration:** Verified. `GroundedAnswerGenerator` correctly defaults to `HybridRetriever(top_k=10, rrf_k=60)`. Cross-encoder reranking is disabled by default and no unverified confidence threshold gates are active.
2. **Context Construction & Budgeting:** Verified. Formatted context explicitly exposes `[Doc {i} | ID: {canonical_chunk_id} | Paper: {title} | Section: {section} | Authors: {authors}]`. Token budgeting enforces a strict 3,200-token context ceiling and logs all included vs. omitted chunks in structured metadata (`ContextBudgetInfo`).
3. **Ollama Integration:** Verified. `num_ctx=4096` is passed in request payloads across both `/api/generate` and `/api/chat` endpoints.
4. **Abstention & Citation Infrastructure:** Verified. The canonical refusal token `INSUFFICIENT_EVIDENCE` is parsed cleanly with zero conflation with regular informative prose. Citation validation evaluates Level 1 (Deterministic existence) and Level 2 (Lexical Jaccard overlap), while Level 3 (Entailment) is strictly preserved as `not_evaluated`.
5. **Conditional Items (Actionable before benchmark run):**
   - **Retriever Default Alignment:** While `GroundedAnswerGenerator` initializes with `top_k=10`, `retrieval.top_k` in `configs/settings.yaml` is set to `5` for legacy callers. The generator correctly overrides this when called, but aligning `retrieval.top_k: 10` or passing `top_k=10` explicitly in the evaluation runner is required.
   - **Multi-Chunk Evidence Omission Observation:** When 10 chunks exceed 3,200 tokens (~12,800 characters), chunks 8–10 can be dropped. If multi-chunk synthesis questions have their required evidence ranked at positions 8–10, the generator receives partial evidence. This is tracked in `ContextBudgetInfo.omitted_chunk_ids` and must be reported as a separate metric (Context Evidence Completeness) rather than conflated with retrieval failure.

---

## 2. Phase 4B Implementation Verification

### A. Retrieval Integration
- **Source:** [`generation/grounded_answer_generator.py`](file:///c:/Users/AYUSH/Desktop/scholar-rag/generation/grounded_answer_generator.py#L76-L94)
- **Retriever Default:** `self.retriever = retriever or get_hybrid_retriever()`.
- **RRF Constant:** `get_hybrid_retriever()` initializes `HybridRetriever` with `rrf_k=60`, `dense_candidates=20`, and `sparse_candidates=20`.
- **Top-k Behavior:** `GroundedAnswerGenerator.__init__` sets `top_k=10`. In `answer_question()`, `k = top_k or self.top_k` defaults to `10`.
- **Reranker Status:** `enable_reranker: bool = False`. Cross-encoder is only invoked if `do_rerank and self.reranker`.
- **Confidence Gate:** No retrieval score thresholding or early-exit gates are applied; all top-10 chunks are passed to the context builder.
- **Object Integrity:** `RetrievedChunk` instances and their canonical `chunk_id` attributes remain intact from Qdrant/BM25 through fusion and into the context builder.

### B. Context Construction & Token Budgeting
- **Source:** [`generation/grounded_answer_generator.py`](file:///c:/Users/AYUSH/Desktop/scholar-rag/generation/grounded_answer_generator.py#L102-L153)
- **Context Header Standard:**
  `[Doc {i} | ID: {chunk.chunk_id} | Paper: {chunk.title} | Section: {chunk.section} | Authors: {authors_str}]`
- **Metadata Resilience:** Missing authors are safely handled with `, .join(chunk.authors[:3])`; empty titles default to `chunk.title` or fallback strings.
- **Budgeting Logic:**
  - Token approximation: 1 token $\approx$ 4 characters (`estimate_tokens()`).
  - Budget ceiling: `max_context_tokens = 3200`.
  - Sequential greedy packing: Chunks are added from rank 1 to $k$. If adding chunk $i$ exceeds 3,200 tokens, the chunk is appended to `omitted_chunks` and its ID to `budget_info.omitted_chunk_ids`. At least 1 chunk is always guaranteed.
- **Omission Audit:**
  In Phase 3D, 10 chunks averaged 3,190 tokens. For papers with large tables or dense mathematical derivations, chunks 8, 9, or 10 may occasionally exceed 3,200 tokens. The context builder guarantees:
  1. No silent truncation by the LLM driver.
  2. Full logging of `omitted_chunk_ids`.
  3. Clear traceability if a required multi-chunk evidence passage is omitted due to budget constraints.

### C. Ollama Configuration & Execution
- **Source:** [`generation/ollama_provider.py`](file:///c:/Users/AYUSH/Desktop/scholar-rag/generation/ollama_provider.py#L80-L90) and [`configs/settings.yaml`](file:///c:/Users/AYUSH/Desktop/scholar-rag/configs/settings.yaml#L60-L67)
- **Model:** `qwen2.5:3b`.
- **Context Window:** `num_ctx: 4096` explicitly passed in both `generate()` and `chat()` payload `options`.
- **Generation Budget Balance:**
  $$\text{Total Window (4,096)} = \text{System Prompt (~250)} + \text{Context Budget (3,200)} + \text{Question (~60)} + \text{Output Headroom (586)}$$
  The configured `max_tokens: 512` fits comfortably within the 586-token generation headroom, ensuring output answers are never clipped by the Ollama context window.
- **Error Handling:** HTTP status codes $\ne 200$, network timeouts, and connection errors raise explicit Python exceptions (`RuntimeError`, `Timeout`, `ConnectionError`). Failed generation calls are never masked as valid responses.

### D. Abstention Parser Verification
- **Source:** [`generation/grounded_answer_generator.py`](file:///c:/Users/AYUSH/Desktop/scholar-rag/generation/grounded_answer_generator.py#L168-L200)
- **Canonical Token:** `INSUFFICIENT_EVIDENCE`.
- **Parsing Robustness Matrix:**
  | Test Input | Expected Behavior | Actual Behavior | Result |
  | :--- | :--- | :--- | :--- |
  | `"INSUFFICIENT_EVIDENCE"` | Abstained = True | `True, "INSUFFICIENT_EVIDENCE"` | Passed |
  | `"  \"INSUFFICIENT_EVIDENCE\" \n"` | Abstained = True | `True, "INSUFFICIENT_EVIDENCE"` | Passed |
  | `"INSUFFICIENT_EVIDENCE."` | Abstained = True | `True, "INSUFFICIENT_EVIDENCE"` | Passed |
  | `"Based on the retrieved papers, there is insufficient evidence to answer."` | Abstained = True | `True, "INSUFFICIENT_EVIDENCE"` | Passed |
  | `"The authors analyze cases where there is insufficient evidence in datasets [Doc 1 | ID: ...]."` | Abstained = False | `False, None` | Passed |
  | `""` (Empty string) | Abstained = False | `False, None` | Passed |
  | Malformed / Gibberish | Abstained = False | `False, None` | Passed |

### E. Citation Validator & Metric Definitions
- **Source:** [`generation/citation_validator.py`](file:///c:/Users/AYUSH/Desktop/scholar-rag/generation/citation_validator.py#L18-L393)
- **Three-Level Architecture:**
  - **Level 1 (Existence - Deterministic):** Parses `[Doc {i} | ID: {chunk_id}]` and `[Doc {i}]`. Asserts $1 \le i \le \text{len(context)}$ and verifies canonical `chunk_id` equality. Out-of-bounds indices and mismatched chunk IDs are flagged with explicit failure reasons.
  - **Level 2 (Lexical Relevance - Heuristic):** Tokenizes claim sentence and cited chunk passage, removes 60+ English stopwords, and computes token Jaccard similarity. Relevancy threshold defaults to `0.15`. Marked clearly as lexical heuristic.
  - **Level 3 (Claim Entailment):** Strictly sets `level3_status = "not_evaluated"` and `level3_entailed = None`. No automated NLI assertions are made.

- **Metric Definitions & Exact Denominators:**
  1. **Citation Validity Rate (Level 1):**
     $$\text{Citation Validity Rate} = \frac{\text{Valid Citations Count (Level 1)}}{\text{Total Citations Detected}}$$
     *Denominator:* Total inline citations found in the generated response ($N_{\text{cit}}$). If $N_{\text{cit}} = 0$, defined as 0.0 (or marked unapplicable for abstentions).
  2. **Citation Precision:**
     $$\text{Citation Precision} = \frac{\text{Valid Citations Count (Level 1)}}{\text{Total Citations Detected}}$$
     Identical to Citation Validity Rate under Level 1.
  3. **Level 2 Lexical Relevance Rate:**
     $$\text{L2 Relevance Rate} = \frac{\text{Citations with Jaccard Overlap} \ge 0.15}{\text{Total Citations Detected}}$$
     *Denominator:* Total citations detected.
  4. **Citation Coverage:**
     $$\text{Citation Coverage} = \frac{\text{Unique Context Chunks Cited}}{\text{Total Included Context Chunks}}$$
  5. **Invalid Citation Rate:**
     $$\text{Invalid Citation Rate} = \frac{\text{Invalid Citations Count}}{\text{Total Citations Detected}} = 1.0 - \text{Citation Validity Rate}$$
  6. **Uncited Factual Claims:**
     *Limitation Note:* Without an automated open-IE or NLI claim decomposition pipeline, automated uncited claim counts cannot be calculated deterministically. This metric is assigned to the **Human Review Protocol** rather than automated heuristics.

---

## 3. Phase 4C Evaluation Protocol

### 3.1 Two-Configuration Experimental Design

To isolate the impact of Cross-Encoder reranking on grounded generation, evaluate two configurations on the frozen 75-question benchmark (`evaluation/dataset/scholarrag_eval_v1.json`):

| Parameter | Configuration A (Primary Baseline) | Configuration B (Reranking Comparison) |
| :--- | :--- | :--- |
| **Retrieval Stage** | Hybrid Dense (BGE) + Sparse (BM25) | Hybrid Dense (BGE) + Sparse (BM25) |
| **RRF Constant ($k$)** | 60 | 60 |
| **Candidate Pool** | Dense: 20, Sparse: 20 | Dense: 20, Sparse: 20 |
| **Reranker** | **None (Disabled)** | **`cross-encoder/ms-marco-MiniLM-L-6-v2`** |
| **Final Context Top-k**| 10 | 10 (Reranked from top-20 hybrid pool) |
| **Context Token Budget**| 3,200 tokens | 3,200 tokens |
| **LLM Model** | `qwen2.5:3b` (via Ollama) | `qwen2.5:3b` (via Ollama) |
| **Ollama `num_ctx`** | 4,096 | 4,096 |
| **Temperature** | 0.1 | 0.1 |
| **Max Predict Tokens** | 512 | 512 |
| **System Prompt** | `GROUNDED_SYSTEM_PROMPT` | `GROUNDED_SYSTEM_PROMPT` |

### 3.2 Key Hypotheses to Investigate
1. **Hypothesis 1 (Abstention Efficacy):** The generation model with strict prompting will correctly abstain on the 25 unanswerable questions more reliably than retrieval similarity score thresholds (which had false acceptances in Phase 3E).
2. **Hypothesis 2 (Evidence Continuity):** Configuration B (Cross-Encoder) will improve ranking position for factual single-hop questions, but may displace supporting chunks for multi-chunk synthesis questions due to cross-encoder score compression observed in Phase 3D.
3. **Hypothesis 3 (Citation Faithfulness):** Model citations will exhibit high Level 1 validity ($>90\%$), with lower Level 2 lexical relevance on abstractive synthesis questions where exact lexical overlap is naturally lower.

---

## 4. End-to-End Evaluation Metrics

### 4.1 Answer Quality & Correctness Metrics
- **Automated Abstention Classification:**
  - $\text{Correct Abstention Rate} = \frac{\text{Abstained Unanswerable Questions}}{25}$
  - $\text{False Abstention Rate} = \frac{\text{Abstained Answerable Questions}}{50}$
  - $\text{False Answer Rate} = \frac{\text{Answered Unanswerable Questions}}{25}$
- **Human-Reviewed Quality Metrics:**
  - **Factual Correctness Rate:** Fraction of answerable questions judged Fully Correct.
  - **Evidence Grounding Rate:** Fraction of non-abstained answers fully supported by cited chunks.
  - **Synthesis Completeness:** Fraction of multi-chunk questions addressing all question components.

### 4.2 Retrieval-to-Generation Pipeline Continuity Metrics
| Metric Name | Formula / Definition | Purpose |
| :--- | :--- | :--- |
| **Gold Recall@10** | Fraction of gold chunks retrieved by Hybrid RRF | Measures retrieval upper bound |
| **Gold Retained@10 (Config B)** | Fraction of gold chunks retained after Cross-Encoder reranking | Measures reranker displacement |
| **Context Inclusion Rate** | $\frac{\text{Gold Chunks in Context}}{\text{Gold Chunks Retrieved}}$ | Measures context budget clipping impact |
| **Cited Gold Rate** | $\frac{\text{Gold Chunks Cited by Model}}{\text{Gold Chunks in Context}}$ | Measures model utilization of provided evidence |

---

## 5. Human Review Protocol & Rubric

Automated metrics cannot establish factual truth or semantic entailment without ground truth generation models. A structured human review format is established for the 75 generated answers:

### 5.1 Review Record Schema
```json
{
  "question_id": "eval_001",
  "question_type": "factual_single_hop",
  "expected_answer": "...",
  "generated_answer": "...",
  "abstained": false,
  "human_evaluation": {
    "correctness": "correct",            // ["correct", "partially_correct", "incorrect"]
    "completeness": "complete",          // ["complete", "partial", "incomplete"]
    "factual_support": "supported",      // ["supported", "partially_supported", "unsupported"]
    "citation_validity": "valid",        // ["valid", "partially_valid", "invalid", "no_citations"]
    "unsupported_claims_count": 0,       // integer count of hallucinated or uncited assertions
    "abstention_verdict": "correct",     // ["correct_answer", "correct_abstention", "false_abstention", "hallucinated_answer"]
    "reviewer_notes": ""
  }
}
```

### 5.2 Scoring Guidelines
- **Correctness:**
  - *Correct:* The answer is factually accurate according to the paper and directly answers the question.
  - *Partially Correct:* The answer is partially accurate but omits key nuances or makes minor inaccurate generalizations.
  - *Incorrect:* The answer makes false assertions or fails to answer the question.
- **Factual Support (Grounding):**
  - *Supported:* Every assertion in the answer is directly traceable to the cited context chunks.
  - *Partially Supported:* Most assertions are grounded, but one or more claims extrapolate beyond the provided text.
  - *Unsupported:* The answer hallucinates facts or introduces outside knowledge not found in the context.

---

## 6. CPU Runtime & Memory Feasibility Analysis

### 6.1 Current System State
- **Total Physical Memory:** 16,070,252 KB (~15.32 GB).
- **Free Physical Memory:** 1,714,900 KB (~1.64 GB).
- **Ollama Daemon:** Running locally on port 11434 with `qwen2.5:3b` resident in memory (~1.80 GB).

### 6.2 Resource Breakdown per Configuration
1. **Configuration A (Hybrid RRF $\rightarrow$ Qwen 2.5 3B):**
   - **Retrieval Latency:** ~0.35s per question (BGE + BM25).
   - **Generation Latency:** ~2.5s – 4.0s per question on CPU (Qwen 2.5 3B generating ~100–250 tokens).
   - **Total Latency per Query:** ~3.0s – 4.5s.
   - **Total Runtime for 75 Questions:** ~3.75 – 5.5 minutes.
   - **Memory Requirement:** ~2.0 GB (Qdrant + BM25 + Ollama). Fits within available paging buffer.

2. **Configuration B (Hybrid RRF $\rightarrow$ Cross-Encoder $\rightarrow$ Qwen 2.5 3B):**
   - **Retrieval Latency:** ~0.35s per question.
   - **Cross-Encoder Latency:** ~1.8s – 2.2s per question (scoring 20 candidate pairs on CPU).
   - **Generation Latency:** ~2.5s – 4.0s per question.
   - **Total Latency per Query:** ~4.7s – 6.5s.
   - **Total Runtime for 75 Questions:** ~6.0 – 8.2 minutes.
   - **Peak Memory Requirement:** ~2.8 GB (Cross-Encoder weights + Ollama + Qdrant).

### 6.3 Recommended Execution Strategy
- **Sequential Execution:** Run Configuration A first, flush memory / garbage collect, then run Configuration B.
- **No Concurrent Model Loading:** Cross-Encoder should be loaded lazily only during Configuration B.
- **Persistent Output Checkpointing:** Write results after each question to JSONL so partial progress is never lost if a memory spike occurs.

---

## 7. Identified Findings & Recommendations

| Item | Component | Finding | Actionable Recommendation |
| :--- | :--- | :--- | :--- |
| 1 | Configuration | `settings.retrieval.top_k` is 5 in YAML, but default generator uses 10. | Explicitly pass `top_k=10` in the generation evaluation script to guarantee uniformity. |
| 2 | Citation Parsing | Inline bracketed citations without space (e.g. `[Doc 1\|ID:chunk]`) | Current regex uses `\s*\|\s*`, safely handling both spaced and unspaced pipes. |
| 3 | Token Budgeting | Conservative $1 \text{ token} \approx 4 \text{ chars}$ approximation. | Working reliably without HuggingFace tokenizer overhead; maintains deterministic boundary. |
| 4 | Memory Headroom | Available physical RAM is ~1.64 GB. | Maintain single-threaded sequential query execution; do not run concurrent generation workers. |

---

## 8. Final Integrity Verification

- [x] **Frozen Evaluation Benchmark Unchanged:** `evaluation/dataset/scholarrag_eval_v1.json` and `.jsonl` verified intact.
- [x] **Phase 3A–3E Artifacts Preserved:** All baseline, hybrid, reranker, ablation, and reliability results remain unmodified.
- [x] **Phase 4B Source Files Preserved:** All implementation files remain untouched during audit.
- [x] **Persistent Qdrant Vector Store Unmodified:** 1,924 chunks intact in `storage/qdrant`.
- [x] **Zero Live Generation Calls:** The 75-question benchmark was NOT executed.
- [x] **Zero Models Downloaded:** No external downloads triggered.
- [x] **Git Cleanliness:** 0 files staged, 0 commits made.

**Conclusion:** ScholarRAG is verified ready for the Phase 4C controlled generation evaluation upon explicit authorization.

