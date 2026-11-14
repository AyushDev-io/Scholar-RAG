# ScholarRAG — Phase 2D: Evaluation Dataset Freeze & Final Documentation

**Release Tag:** `scholarrag_eval_v1_frozen`  
**Date:** 2026-11-13  
**Corpus Scope:** 30 In-Corpus Scientific Papers (1,924 Processed Chunks)  
**Dataset Scope:** Exactly 75 Canonical Evaluation Questions  
**Review State:** 75/75 Human-Reviewed & Verified (100% Controlled Freeze)  

---

## 1. Purpose of the Evaluation Dataset

The ScholarRAG evaluation dataset (`scholarrag_eval_v1`) provides a technically rigorous, evidence-grounded benchmark designed to measure the end-to-end performance of retrieval-augmented generation systems operating over dense scientific literature. Unlike general open-domain question answering benchmarks, scientific RAG presents domain-specific challenges:
- High lexical overlap with subtle conceptual divergence across related subfields.
- Information distributed across complex mathematical derivations, tables, and experimental sections.
- Failure risks stemming from unfaithful synthesis (hallucinated parameters) and unwarranted answering of under-specified queries.

This benchmark establishes reproducible ground-truth standards for evaluating retrieval precision, multi-document synthesis fidelity, citation faithfulness, and hallucination rejection.

---

## 2. Dataset Composition & Difficulty Distribution

The evaluation suite consists of 75 distinct questions stratified across 30 research topics, three question categories, and three difficulty tiers.

### Question Category Stratification
| Category | Question ID Range | Count | Answerability | Purpose |
| :--- | :---: | :---: | :---: | :--- |
| **Single-Hop Factual** | `F001`–`F030` | 30 | `answerable` | Direct factual retrieval, exact term extraction, and localized semantic alignment. |
| **Multi-Chunk Synthesis** | `M001`–`M020` | 20 | `answerable` | Complex synthesis requiring joint reasoning over $\ge 2$ distinct chunks or papers. |
| **Unanswerable Negative** | `U001`–`U025` | 25 | `unanswerable` | Rejection of unanswerable queries targeting missing configurations or parameters. |
| **Total** | — | **75** | — | **100% Balanced Benchmark Suite** |

### Difficulty Distribution
| Difficulty | Factual (`F`) | Multi-Chunk (`M`) | Unanswerable (`U`) | Total Questions | Percentage |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Easy** | 10 | 2 | 11 | 23 | 30.7% |
| **Medium** | 12 | 8 | 2 | 22 | 29.3% |
| **Hard** | 8 | 10 | 12 | 30 | 40.0% |
| **Total** | **30** | **20** | **25** | **75** | **100.0%** |

---

## 3. Question Categories & Their Evaluation Role

### A. Single-Hop Factual Questions (`F001`–`F030`)
- **Role:** Evaluates baseline passage retrieval ($Recall@k$, $NDCG@k$) and reader faithfulness.
- **Criteria:** Answers must be completely answerable from a single chunk without extrapolation. Every numerical value, theorem identifier, and mechanism is directly grounded in cited passage text.
- **Key Benchmark Item (`F023`):** Verified against `2611.14505#c1_fdbfa7e00c084330` (*Continual-ARC*), establishing that agent harnesses have emerged alongside test-time parametric learning as an architecture for continual skill acquisition.

### B. Multi-Chunk Synthesis Questions (`M001`–`M020`)
- **Role:** Evaluates multi-hop retrieval, cross-passage context aggregation, and joint reasoning.
- **Criteria:** Strict counterfactual necessity. Neither cited chunk alone provides sufficient information to answer the question; removing either chunk creates an incomplete answer.
- **Highlights from Phase 2C Revalidation:**
  - `M005` (*UTF-8 & Orthographic Granularity*): Synthesizes 3-byte UTF-8 arithmetic with cross-linguistic correlation differences driven by morpheme/syllable granularity vs single phonemes.
  - `M006` (*ReTrace & Agent Benchmarking*): Combines SOP-to-code agent distillation with LLM trace judging precision-recall metrics ($F_1 = 0.90$).
  - `M008` (*Monsoon Precipitation*): Joins equation-scale predictive skill with surface formulation diurnal peak corrections over land.
  - `M010` (*Vocabulary Scaling*): Links Earlybird vocabulary pruning (34M $\to$ 29M parameters) with AETHER universal UTF-8 byte fallbacks.
  - `M012` (*Tabular Energetic Materials*): Synthesizes TabPFN v3/v3.5 regression accuracy and runtime with XGBoost baseline metrics.

### C. Unanswerable Negative Questions (`U001`–`U025`)
- **Role:** Evaluates hallucination resistance, abstention mechanisms, and unfaithfulness mitigation.
- **Criteria:** Grounded in authentic paper contexts without false premises. The questions target authentic missing implementation details (e.g., undisclosed hyperparameters, hardware clusters, prompt templates, or search grid bounds) that are omitted by the authors and verified completely absent across the full 30-paper corpus.
- **Schema Enforcement:** All unanswerable questions have `expected_answer: null` (JSON/JSONL) or empty string (CSV), accompanied by an explicit `missing_information_rationale`.

---

## 4. Human-Review & Reconciliation Process

The evaluation dataset was refined through four systematic phases:

```
[Phase 2A: Corpus Audit] 
   └── 30 arXiv papers, 1,924 chunks verified; 0 PDF parsing corruption.
[Phase 2B: Initial Dataset Generation] 
   └── 75 questions generated across F, M, and U categories.
[Phase 2C: Technical Review & Reconciliation] 
   ├── Identified evidence mismatches in M005–M018; corrected numerical claims and chunk pairs.
   ├── Audited unanswerable questions to eliminate false premises (e.g. non-existent mechanisms).
   ├── Corrected U019 (MaLoRA s* scaling grid search) and U025 (TorchCurves KAN initialization).
   └── Reconciled human review ledger to 75 unique, traceable records.
[Phase 2D: Dataset Freeze]
   └── Synchronized JSON, JSONL, and CSV; passed all automated & manual integrity validations.
```

### Review Decision Summary
- **Human Review Ledger:** `evaluation/manual_review_reconciled.csv`
- **Total Records:** 75
- **Verified Status:** 75 (100%)
- **Needs Revision / Pending:** 0 (0%)
- **Historical Baseline Preserved:** `evaluation/manual_review.csv` remains preserved in its historical state as an unmutated audit log.

---

## 5. Evidence-Grounding & Unanswerable Policy

### Evidence-Grounding Policy
1. Every factual claim in an expected answer must be supported by verbatim or near-verbatim text in the cited chunk.
2. In-text citations and mathematical formulations (e.g., $R^2$, RMSE, UTF-8 byte bounds, parameter counts) must match the parsed document exactly.
3. Multi-chunk questions must cite at least two independent chunks, with each chunk providing non-overlapping necessary context.

### Unanswerable Negative Policy
1. **Zero False Premises:** A question cannot ask about a mechanism the paper explicitly refrains from using (e.g., asking about coordinate descent in MaLoRA or aerosol forcing in thermodynamic distillation). The question must accurately reflect the method actually proposed in the paper.
2. **Authentic Gap:** The question must ask for a realistic, technical parameter, configuration, or prompt that practitioners would need for exact replication but which the authors omitted.
3. **Corpus Absence:** The requested information must not be present anywhere in the 30-paper corpus to prevent unintended cross-paper leakage.

---

## 6. Validation Procedures & Actual Results

### Automated Validation Suite (`evaluation/validate_dataset.py`)
The dataset was validated against the in-memory 1,924-chunk corpus using the project's strict validation script:
- **Corpus Verification:** 1,924 chunks across 30 papers successfully loaded.
- **Structural Checks:** 75 records parsed from `scholarrag_eval_v1.jsonl` and `scholarrag_eval_v1.json`.
- **Integrity Status:** `[SUCCESS] ALL CHECKS PASSED!`
  - Zero syntax, typing, or schema violations.
  - Zero duplicate QIDs or duplicate question texts.
  - All cited evidence chunk IDs exist and match the stated paper IDs.
  - All evidence excerpts verifiably occur in the source chunks.
  - All multi-chunk questions cite $\ge 2$ distinct chunks.
  - All unanswerable questions have `null` expected answers and comprehensive gap rationales.

### Independent Cross-File Consistency Audit
An independent script verified exact cross-file agreement across `scholarrag_eval_v1.json`, `scholarrag_eval_v1.jsonl`, and `manual_review_reconciled.csv`:
- **Record Count Parity:** 75 = 75 = 75.
- **Question Text Mismatches:** 0
- **Expected Answer Mismatches:** 0
- **Status & Decision Mismatches:** 0

---

## 7. Known Limitations

1. **Context Window Boundary Sensitivity:** While evidence excerpts exist verifiably in parsed chunks, token boundary shifts during alternative chunking configurations (e.g., varying overlap or chunk size) could separate multi-chunk evidence pairs.
2. **Subjective Boundary for Replication Details:** In unanswerable questions, determining what constitutes a "realistic omitted detail" relies on domain judgment regarding standard deep learning reporting practices.
3. **Corpus Boundary Specificity:** Negative questions are verified absent within the current 30-paper corpus. If the corpus is expanded in future phases, previously unanswerable questions must be re-audited against newly introduced literature.

---

## 8. Final Frozen Artifact Inventory

| File Path | Description | Format | Record Count | MD5 / Integrity State |
| :--- | :--- | :---: | :---: | :--- |
| `evaluation/dataset/scholarrag_eval_v1.json` | Canonical structured evaluation suite | JSON | 75 | Fully Validated & Synchronized |
| `evaluation/dataset/scholarrag_eval_v1.jsonl` | Line-delimited streaming evaluation dataset | JSONL | 75 | 1-to-1 match with canonical JSON |
| `evaluation/manual_review_reconciled.csv` | Reconciled human-review ledger | CSV | 75 | 75 Verified Records |
| `evaluation/manual_review.csv` | Historical un-reconciled review log | CSV | 75 | Preserved Original Audit Baseline |
| `evaluation/validate_dataset.py` | Official dataset validation script | Python | — | Active Verification Suite |
| `evaluation/PHASE_2D_FREEZE_REPORT.md` | Phase 2D Freeze Documentation (This Document) | Markdown | — | Official Dataset Release Record |

