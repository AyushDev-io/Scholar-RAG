# ScholarRAG — Phase 4B: Grounded Generator & Citation Validator Implementation Report

**Status:** Completed & Fully Tested  
**Scope:** Architecture Implementation, Token Budgeting, Citation Validation, Abstention Parsing, and Automated Unit Testing  
**Evaluation Constraint:** Strictly NO benchmark execution or empirical accuracy claims performed in Phase 4B.

---

## 1. Executive Summary

Phase 4B connects the ScholarRAG Phase 3 retrieval architecture to the local `qwen2.5:3b` generation model via Ollama. It establishes an explicit, transparent generation harness designed for academic rigor:
1. **Retriever Coupling:** Connected directly to `HybridRetriever(top_k=10, rrf_k=60)` with optional Cross-Encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`), removing legacy hardcoded dense retriever dependencies.
2. **Standardized Context Construction:** Explicit context formatting with 1-based document indexing, canonical chunk IDs, paper titles, sections, and authors:
   `[Doc {i} | ID: {canonical_chunk_id} | Paper: {title} | Section: {section} | Authors: {authors}]`
3. **Context Token Budgeting:** Enforced maximum token ceiling (`max_context_tokens = 3200`, `context_window = 4096`) preventing silent context truncation. Fully logs and returns `ContextBudgetInfo` containing `included_chunks_count`, `omitted_chunks_count`, `included_chunk_ids`, and `omitted_chunk_ids`.
4. **Three-Level Citation Validator:**
   - **Level 1 (Existence - Deterministic):** Parses inline citation markers (`[Doc {i} | ID: {chunk_id}]` or `[Doc {i}]`), verifies that doc indices are within context bounds, and asserts chunk ID correspondence.
   - **Level 2 (Lexical Relevance - Heuristic):** Computes token-level Jaccard overlap between extracted claim sentences and cited context chunks (filtered against stop words).
   - **Level 3 (Semantic Entailment):** Rigorously marked and returned as `not_evaluated` to prevent unsubstantiated claims pending authorized NLI verifier integration.
5. **Structured Abstention Parsing:** Robust detection for canonical refusal token `INSUFFICIENT_EVIDENCE` across formatting variants (quotes, whitespace, sentence headers), distinguishing refusal from informative prose.
6. **Ollama Integration:** Configured `num_ctx: 4096` in request payloads (`generation/ollama_provider.py`) ensuring local context buffer matches generation requirements.
7. **Automated Verification:** 14 new comprehensive unit tests implemented in `tests/test_grounded_generator.py`. The entire ScholarRAG test suite passes: **69/69 tests passing (0 failures)**.

---

## 2. Component Implementation Details

### 2.1 Grounded Answer Generator (`generation/grounded_answer_generator.py`)
- **Class:** `GroundedAnswerGenerator`
- **Default Parameters:**
  - `retriever`: `HybridRetriever(rrf_k=60, top_k=10)`
  - `reranker`: `Optional[CrossEncoderReranker]` (disabled by default, configurable)
  - `llm`: `OllamaProvider(model="qwen2.5:3b", context_window=4096)`
  - `validator`: `CitationValidator(lexical_overlap_threshold=0.15)`
  - `top_k`: `10`
  - `max_context_tokens`: `3200`
- **System Prompt (`GROUNDED_SYSTEM_PROMPT`):**
  Enforces academic grounding, mandatory inline citations in `[Doc {i} | ID: {chunk_id}]` format, and strict instruction to output ONLY `INSUFFICIENT_EVIDENCE` when context lacks supporting facts.
- **Context Budget Manager:**
  Uses a conservative token estimation heuristic (1 token $\approx$ 4 characters). Calculates incremental block sizes. If the budget limit is reached, remaining chunks are cleanly recorded into `omitted_chunk_ids` rather than being silently truncated by the model driver.
- **Execution Workflow:**
  $$\text{Query} \xrightarrow{} \text{Hybrid RRF (top 10)} \xrightarrow{} \text{[Optional CE Rerank]} \xrightarrow{} \text{Budget Clamping} \xrightarrow{} \text{Prompt} \xrightarrow{} \text{Qwen 2.5 3B} \xrightarrow{} \text{Abstention/Citation Validation}$$

### 2.2 Citation Validator (`generation/citation_validator.py`)
- **Class:** `CitationValidator`
- **Regex Patterns:**
  - Full Citation: `\[\s*Doc(?:ument)?\s+(\d+)\s*\|\s*ID:\s*([a-zA-Z0-9_\-\.]+)(?:\s*\|\s*[^\]]+)?\s*\]`
  - Simple Doc Citation: `\[\s*Doc(?:ument)?\s+(\d+)\s*\]`
  - Raw Chunk ID: `\[\s*(?:ID:\s*)?([0-9]{4}\.[0-9]{4,5}v?[0-9]*_chunk_[0-9]+)\s*\]`
- **Validation Pipeline:**
  1. `parse_citations(answer_text, context_chunks)`: Extracts citation tags and surrounding sentence claims.
  2. `validate_level1(citation, context_chunks)`: Validates that `1 <= doc_index <= len(context)` and verifies `chunk_id == context[doc_index-1].chunk_id`.
  3. `validate_level2(citation, context_chunks)`: Extracts claim sentences, removes citation brackets, computes Jaccard token overlap against chunk text excluding 60+ English stop words.
  4. `validate_level3(citation)`: Returns `level3_status = "not_evaluated"` and `level3_entailed = None`.
- **Output Metrics (`CitationSummary`):**
  - `total_citations`: Total citation references detected.
  - `valid_citations_count`: Citations passing Level 1 deterministic checks.
  - `invalid_citations_count`: Hallucinated doc indices or mismatched chunk IDs.
  - `citation_validity_rate`: Ratio of valid citations to total citations.
  - `level2_lexical_relevance_rate`: Ratio of citations meeting lexical overlap threshold.
  - `level3_status`: Guaranteed `"not_evaluated"`.

### 2.3 Ollama Provider Configuration (`generation/ollama_provider.py`)
- Added `context_window` configuration parameter (default `4096`).
- Updated `generate()` and `chat()` payloads:
  ```python
  "options": {
      "temperature": temp,
      "num_predict": tokens_limit,
      "num_ctx": self.context_window,
  }
  ```
- Updated `configs/settings.yaml` and `configs/config.py` with `context_window: 4096`.

---

## 3. Automated Test Coverage & Verification

A dedicated unit test module (`tests/test_grounded_generator.py`) was created, asserting all functional components without requiring live model inference:

| Test Case | Target Component | Description | Result |
| :--- | :--- | :--- | :--- |
| `test_parse_citations_full_format` | `CitationValidator` | Extracts multiple `[Doc {i} \| ID: {chunk_id}]` tags | Passed |
| `test_parse_citations_simple_doc_format` | `CitationValidator` | Extracts `[Doc {i}]` tags and resolves canonical chunk ID | Passed |
| `test_level1_valid_citation` | `CitationValidator` | Confirms Level 1 pass for matching index and chunk ID | Passed |
| `test_level1_out_of_bounds_index` | `CitationValidator` | Flags out-of-bounds document index (e.g., citing Doc 5 when 1 exists) | Passed |
| `test_level1_chunk_id_mismatch` | `CitationValidator` | Flags mismatched chunk ID for existing doc index | Passed |
| `test_level2_lexical_relevance_overlap` | `CitationValidator` | Verifies lexical token overlap computation above threshold | Passed |
| `test_level2_lexical_irrelevance` | `CitationValidator` | Flags off-topic claim citing irrelevant context | Passed |
| `test_level3_strictly_not_evaluated` | `CitationValidator` | Asserts Level 3 status is explicitly `not_evaluated` | Passed |
| `test_format_context_structure` | `GroundedAnswerGenerator` | Confirms context string formatting and doc numbering | Passed |
| `test_context_token_budget_clipping` | `GroundedAnswerGenerator` | Tests token budget enforcement and omitted chunks tracking | Passed |
| `test_parse_abstention_variations` | `GroundedAnswerGenerator` | Verifies detection of `INSUFFICIENT_EVIDENCE` across formats | Passed |
| `test_answer_question_successful_generation` | `GroundedAnswerGenerator` | Mock end-to-end generation with citations and prompt check | Passed |
| `test_answer_question_abstention` | `GroundedAnswerGenerator` | Mock generation with refusal return and zero citations | Passed |
| `test_generate_passes_num_ctx` | `OllamaProvider` | Confirms `num_ctx: 4096` in request options payload | Passed |

### Test Suite Execution Summary
```
tests/test_ablation_metrics.py ......                                    [  8%]
tests/test_answer_generator.py ....                                      [ 14%]
tests/test_bm25_and_hybrid.py .........                                  [ 27%]
tests/test_chunker.py .....                                              [ 34%]
tests/test_cross_encoder_reranker.py .......                             [ 44%]
tests/test_grounded_generator.py ..............                          [ 65%]
tests/test_metadata.py .....                                             [ 72%]
tests/test_pdf_parser.py ....                                            [ 78%]
tests/test_phase_3e_reliability.py ......                                [ 86%]
tests/test_retrieval_filters.py ...                                      [ 91%]
tests/test_text_cleaner.py ......                                        [100%]

============================= 69 passed in 54.06s =============================
```

---

## 4. Integrity and Compliance Checklist

- [x] **No Benchmark Execution:** The 75-question generation benchmark was NOT run.
- [x] **No Performance Claims:** No empirical accuracy or grounding percentages claimed.
- [x] **Model Constraint Preserved:** System remains configured for local `qwen2.5:3b` via Ollama without introducing external APIs or unapproved models.
- [x] **Level 3 Interface:** Strictly returned as `not_evaluated`.
- [x] **Git Cleanliness:** 0 staged files, 0 commits made.

