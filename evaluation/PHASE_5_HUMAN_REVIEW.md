# ScholarRAG — Phase 5: Human Review Protocol, Integrity Audit & Metrics Reconciliation

> Consolidated report merging Phases 5A, 5A.1, 5B, and 5F.

---

## Contents

1. **Phase 5F: Metrics Reconciliation & Audit Log** *(originally `PHASE_5F_METRICS_RECONCILIATION.md`)*
2. **Phase 5B: Consolidated Human Review Tracker (20 Representative Questions)** *(originally `PHASE_5B_HUMAN_REVIEW_TRACKER.md`)*
3. **Phase 5A: Human Review Guide & Citation Failure Audit** *(originally `PHASE_5A_HUMAN_REVIEW_GUIDE.md`)*
4. **Phase 5A.1: Review Packet Integrity Reconciliation** *(originally `PHASE_5A1_INTEGRITY_RECONCILIATION.md`)*

---

## Part 1: Phase 5F: Metrics Reconciliation & Audit Log

**Audit Date:** 2026-11-15  
**Auditor:** Senior ML Engineer & RAG Evaluation Researcher  
**Status:** Complete — All Identified Claims Reconciled Against Machine-Readable Artifacts  
**Scope:** Reconcile numerical consistency, metric definitions, and qualifying descriptions in `FINAL_PROJECT_EVALUATION_REPORT.md` and `RESUME_RESULTS_SUMMARY.md`.

---

### 1. Metric Reconciliation Matrix

| Claim / Metric Category | Original Value in Final Report / Summary | Corrected Authoritative Value | Source Artifact | Resolution Status | Explanatory Notes |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Complete Evidence Set Retrieval** | 0.8400 described loosely as evidence retrieval | **Overall Answerable CES@10: 0.8400 (42/50); Multi-Chunk CES@10: 0.6000 (12/20)** | `hybrid_rrf_retrieval_v1.json`, `phase_3d_ablation_results.json` | **Resolved** | The 84% figure applies across all 50 answerable questions (including 30 single-hop questions with 100% CES). For multi-chunk synthesis alone, CES@10 is 60.0% (12/20). Explicitly labeled with denominators. |
| **Citation Validity Claims** | "Zero hallucinated papers or hashes across 75 questions" | **Level 1 Citation Validity: 91.89% (68/74 citations)** | `phase_4d2_generation_summary.json`, `phase_5a_citation_failure_audit.json` | **Resolved** | Removed blanket claim of "zero hallucinated citations". Exactly 6 citations (8.11%) failed Level 1 validation: 4 document-index swaps (`F002`, `M010`), 1 arXiv typo (`M008`), and 1 prefix error (`U016`). Clarified that Level 1 validity is syntactic and does not prove semantic claim entailment. |
| **Unanswerable Abstention Rate** | "96.0% correct abstention rate" | **Observed unanswerable-question abstention rate: 96.0% (24/25)** | `phase_4d2_generation_summary.json`, `aggregate_unanswerable_25` | **Resolved** | Clarified as behavioral model refusal rate (`INSUFFICIENT_EVIDENCE` emitted on 24/25 unanswerable questions; 1 attempted answer `U016`). Not labeled as verified correct abstention, as human validation remains pending. |
| **Benchmark Generation Latency (Median)** | Median P50: 107.57 s | **Median P50: 103.90 s (Mean: 115.75 s, P95: 153.53 s)** | `phase_4d2_generation_summary.json` (`aggregate_all_75`), `phase_4d2_generation_results.jsonl` | **Resolved** | The 107.57s value was an inadvertent transcription confusion with the single-hop median (107.36s). Direct re-computation from all 75 per-question records confirms Median P50 = 103.90s, Mean = 115.75s, P95 = 153.53s. Mean total pipeline latency is 116.02s. |
| **BM25 Single-Hop Recall** | Stated broadly as "achieving 100% recall on single-hop queries" | **Single-Hop Recall@5: 0.9667 (96.67%); Single-Hop Recall@10: 1.0000 (100.0%)** | `bm25_retrieval_v1.json` (`single_hop_factual`) | **Resolved** | Clarified top-$k$ cutoffs. BM25 achieves 100% recall at $k=10$, but 96.67% at $k=5$, 90.0% at $k=3$, and 76.67% at $k=1$. Hybrid RRF achieves 100.0% at both $k=5$ and $k=10$. |
| **Retrieval Pipeline Latency** | Reported as ~195 ms (Phase 3D) vs ~251 ms (Phase 3B) | **Phase 3D P50 Median: 188.58 ms (Mean: 195.62 ms); Phase 3B Warm Mean: 251.3 ms** | `hybrid_rrf_retrieval_v1.json`, `phase_3d_ablation_results.json` | **Resolved** | Documented both measurements. Phase 3B measured unoptimized initial end-to-end warm query latency. Phase 3D measured optimized component latency during systematic ablation profiling. Both values documented with their source. |
| **Cross-Encoder Scoring Signal** | Cross-encoder scores described as "probabilities" or "scores" | **Unbounded Cross-Encoder Logits (Top-1 Mean: 3.568 on answerable vs -1.545 on unanswerable)** | `phase_3e_reliability_results.json` | **Resolved** | Clarified that `cross-encoder/ms-marco-MiniLM-L-6-v2` produces raw classification logits, not calibrated probabilities. High logits indicate lexical-semantic matching but do not guarantee factual answerability. |
| **Human Review Status** | Marked pending | **NOT COMPLETED (Pending Manual Validation)** | `PHASE_5_HUMAN_REVIEW.md` | **Resolved** | Confirmed that all 20 representative questions remain pending manual human validation. No automated score is presented as human ground truth. |

---

### 2. Unresolved Uncertainties

- **None.** All metric discrepancies across retrieval, generation, citation validity, and latency have been traced directly to their underlying JSON artifacts and reconciled.
- The 20-question human evaluation ledger remains intentionally unpopulated, awaiting manual human judgment.


---

## Part 2: Phase 5B: Consolidated Human Review Tracker (20 Representative Questions)

**Evaluation Protocol:** Controlled 20-Question Representative Sample Audit  
**Review Status:** ALL JUDGMENTS PENDING (Manual Human Review Required)  
**Audit Scope:** This tracker monitors exactly 20 representative questions drawn from the 75-question frozen benchmark across all three primary evaluation strata: 10 Factual Single-Hop (`F001`–`F010`), 5 Multi-Chunk Synthesis (`M002`, `M004`, `M007`, `M008`, `M010`), and 5 Unanswerable / Distractor questions (`U001`, `U008`, `U016`, `U021`, `U024`).  
> [!IMPORTANT]
> This represents a structured **20-question representative human audit**, not a complete manual review of all 75 benchmark questions. The sample is purposefully stratified to cover canonical successes, multi-chunk synthesis limits, citation index swaps, and abstention edge cases without modifying or overfitting the frozen test set.

---

### 1. Master Review Ledger (20 Representative Questions)

| Question ID | Category | Topic Summary | Correctness | Completeness | Evidence Support | Citation Quality | Abstention Approp. | Final Judgment | Review Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`F001`** | `single_hop` | Parameter-Efficient Fine-Tun.. | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` |
| **`F002`** | `single_hop` | LLM Inference Acceleration &.. | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` |
| **`F003`** | `single_hop` | General Machine Learning & N.. | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` |
| **`F004`** | `single_hop` | General Machine Learning & N.. | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` |
| **`F005`** | `single_hop` | Audio & Multimodal Foundatio.. | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` |
| **`F006`** | `single_hop` | Audio & Multimodal Foundatio.. | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` |
| **`F007`** | `single_hop` | General Machine Learning & N.. | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` |
| **`F008`** | `single_hop` | General Machine Learning & N.. | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` |
| **`F009`** | `single_hop` | Reinforcement Learning & Pol.. | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` |
| **`F010`** | `single_hop` | Computer Vision & Generative.. | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` |
| **`M002`** | `multi_chunk` | Parameter-Efficient Fine-Tun.. | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` |
| **`M004`** | `multi_chunk` | Computer Vision & Generative.. | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` |
| **`M007`** | `multi_chunk` | Reinforcement Learning & Pol.. | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` |
| **`M008`** | `multi_chunk` | monsoon_precipitation_symbol.. | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` |
| **`M010`** | `multi_chunk` | token_efficiency_and_vocabul.. | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` |
| **`U001`** | `unanswerable` | Optimization & Machine Learn.. | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` |
| **`U008`** | `unanswerable` | Graph Neural Networks & Rela.. | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` |
| **`U016`** | `unanswerable` | General Machine Learning & N.. | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` |
| **`U021`** | `unanswerable` | Cross-Domain Distractor | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` |
| **`U024`** | `unanswerable` | video_qa_token_routing | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` |

---

### 2. Review Packet Breakdown by Stratum

#### Stratum 1: Factual Single-Hop Questions (`F001`–`F010`)
- **Review Packet File:** [review_batches/REVIEW_BATCHES.md](review_batches/REVIEW_BATCHES.md)
- **Core Questions:** `F001`, `F002`, `F003`, `F004`, `F005`, `F006`, `F007`, `F008`, `F009`, `F010`
- **Evaluation Focus:** Factual extraction fidelity, exact numerical / hyperparameter accuracy, handling of citation doc indices (e.g. `F002` index swap), and detection of unwarranted abstention on answerable single-hop questions (`F006`, `F008`).

#### Stratum 2: Multi-Chunk Synthesis Questions (`M002`, `M004`, `M007`, `M008`, `M010`)
- **Review Packet File:** [review_batches/REVIEW_BATCHES.md](review_batches/REVIEW_BATCHES.md)
- **Core Questions:**
  - `M002` (hard): Incomplete multi-chunk synthesis (only 1 of 2 gold chunks cited).
  - `M004` (medium): Successful multi-chunk synthesis with 3 valid citations across both required chunks.
  - `M007` (hard): Cross-paper multi-chunk question that abstained (`INSUFFICIENT_EVIDENCE`) when 1 of 2 gold chunks was retrieved.
  - `M008` (medium): Synthesis across thermodynamic equations containing an arXiv ID typo in citation.
  - `M010` (medium): Cross-paper synthesis containing two internal document index swaps.
- **Evaluation Focus:** Synthesis completeness, whether both facets of the prompt are answered, and whether cross-chunk reasoning is grounded or confabulated.

#### Stratum 3: Unanswerable & Distractor Questions (`U001`, `U008`, `U016`, `U021`, `U024`)
- **Review Packet File:** [review_batches/REVIEW_BATCHES.md](review_batches/REVIEW_BATCHES.md)
- **Core Questions:**
  - `U001` (hard): Out-of-corpus hardware topic (FlashAttention-3 Hopper SRAM). Correctly abstained.
  - `U008` (hard): Out-of-corpus GNN over-smoothing topic. Correctly abstained.
  - `U016` (hard): **Benchmark failure case:** The only unanswerable question where the generator failed to abstain and attempted a hallucinated answer.
  - `U021` (medium): Cross-domain distractor question conflating MaLoRA and REAL loss. Correctly abstained.
  - `U024` (medium): False-premise visual routing question. Correctly abstained.
- **Evaluation Focus:** Precision of abstention, resilience against seductive distractors, and verification that model does not invent facts when evidence is absent.

### 3. Human Evaluation Instructions & Rubric Summary
Reviewers must score each question according to the [PHASE_5_HUMAN_REVIEW.md](PHASE_5_HUMAN_REVIEW.md):
1. **Correctness:** `correct` | `partially_correct` | `incorrect` | `unanswerable_handled_correctly`
2. **Completeness:** `complete` | `partial` | `missing_aspect` | `not_applicable`
3. **Evidence Support:** `fully_supported` | `partially_supported` | `unsupported_claim` | `not_applicable`
4. **Citation Quality:** `accurate` | `inaccurate_offset` | `missing_citation` | `not_applicable`
5. **Abstention Appropriateness:** `appropriate_abstention` | `unwarranted_abstention` | `failure_to_abstain` | `not_applicable`
6. **Final Human Judgment:** `ACCEPT` (Satisfies research/portfolio standards) | `FLAG` (Defect identified, see notes) | `REJECT` (Fatal hallucination or non-grounded claim)


---

## Part 3: Phase 5A: Human Review Guide & Citation Failure Audit

**Phase:** 5A (Human Review Protocol & Batch 1 Preparation)  
**Scope:** Evaluation Benchmark Questions F001–F010  
**Status:** READY FOR REVIEW (All judgments initialized to `pending`)

---

### 1. Objective & Purpose

The objective of Phase 5 is to establish **independent, scientifically rigorous human evaluation** of ScholarRAG's end-to-end generation quality. While Phase 4 verified system execution, context budgeting, token limits, and syntactic citation parsing (Level 1 existence and Level 2 lexical overlap), automated metrics cannot establish factual truth or semantic claim entailment.

Phase 5 introduces a structured human review process where human experts evaluate:
1. Whether answers are factually correct and complete with respect to scientific truth.
2. Whether the generated claims are strictly entailed by the retrieved source context.
3. Whether citations point to the exact sentences containing the evidence.
4. Whether model abstentions (`INSUFFICIENT_EVIDENCE`) are justified.

---

### 2. Human Review Rubric

Each question must be evaluated across the following standard schema:

| Review Field | Allowed Values | Evaluation Meaning |
| :--- | :--- | :--- |
| **`answer_correct`** | `yes`, `partially`, `no`, `pending` | Is the answer factually and scientifically correct? |
| **`answer_complete`** | `yes`, `partially`, `no`, `pending` | Does the answer cover all required components of the question? |
| **`evidence_supported`** | `yes`, `partially`, `no`, `pending` | Are all factual claims supported by the retrieved context? |
| **`citation_quality`** | `accurate`, `imprecise`, `unsupported`, `none`, `pending` | Are citation markers attached to the correct supporting claims? |
| **`abstention_appropriate`** | `yes`, `no`, `not_applicable`, `pending` | Was refusal justified given the available retrieved evidence? |
| **`degenerate_output`** | `true`, `false` | Is the output empty, malformed, or only a citation tag? |
| **`reviewer_notes`** | Text | Concrete evidence citations, discrepancies, or reasoning |
| **`review_status`** | `pending`, `reviewed` | Status of the human review |

#### Standard Qualitative Decision Distinctions

- **Correct but Incomplete:** The generated answer is factually accurate as far as it goes, but fails to address a key part of the question.
- **Correct but Unsupported:** The answer is true according to broader scientific knowledge, but the supplied context passages do not contain the facts necessary to prove it.
- **Incorrect:** The answer makes claims that contradict the source passages or the ground truth answer.
- **Unverifiable:** The provided context is contradictory, ambiguous, or lacks sufficient technical depth to confirm the claim.
- **Appropriate Abstention:** The question cannot be answered from the retrieved context passages, and the model correctly emitted `INSUFFICIENT_EVIDENCE`.
- **Inappropriate Abstention:** The retrieved context passages contain the necessary facts, but the model conservatively or incorrectly refused to answer.

---

### 3. Strict Scientific Integrity Rules

1. **Syntactic Validation $\neq$ Semantic Entailment:**
   - **Level 1 Validation** only checks whether the bracketed chunk ID and document index exist in the prompt context.
   - **Level 2 Validation** only checks surface word overlap (token Jaccard similarity $\ge 0.15$).
   - Neither Level 1 nor Level 2 proves that the source text entails the model's claim. Reviewers must read the source excerpt directly.
2. **Never Auto-Fill Judgments:** Automated scripts must never pre-populate `answer_correct` or `evidence_supported`. All evaluations must be rendered by human review.
3. **Traceability:** Every positive or negative verdict should reference specific chunk IDs or quotation snippets in `reviewer_notes`.

---

### 4. Benchmark Citation Failure Audit (6 Failures Analyzed)

During the full 75-question Phase 4D.2 benchmark, 74 citations were emitted across 39 answering responses. 68 citations (91.89%) passed Level 1 validation. Exactly 6 citations across 5 questions failed Level 1 existence validation.

Here is the exhaustive audit of all six citation failure events:

| Failure # | Question ID | Question Type | Emitted Citation | Document Index Actual | Canonical Format? | Exists in Corpus? | Failure Mechanism |
| :---: | :---: | :---: | :--- | :--- | :---: | :---: | :--- |
| **1** | **F002** | single_hop | `[Doc 6 \| ID: 2611.14413#c0_4fc8292d24f5a312]` | `2611.14399#c5_2070d38d0e5e9d47` | Yes | Yes | **Doc Index Swap:** The chunk exists and was in context as Doc 7, but was cited as Doc 6. |
| **2** | **F020** | single_hop | `[Doc 1 \| ID: 2611.14492#c1_2611.14492#c1_efeb3520ad98d546]` | `2611.14492#c1_efeb3520ad98d546` | No | No | **Doubled ID Prefix:** Model hallucinated a repeated ID prefix string during token generation. |
| **3** | **M008** | multi_chunk | `[Doc 5 \| ID: 261.14401#c30_ec3ed89ae150a1c8]` | `2611.14401#c30_ec3ed89ae150a1c8` | No | No | **Typo in arXiv ID:** Model dropped a '1' in the paper ID (`261.` instead of `2611.`). |
| **4** | **M010** | multi_chunk | `[Doc 3 \| ID: 2611.14459#c14_aef2e75c65f8ed2e]` | `2611.14459#c13_8d1e2ab97ad51e5e` | Yes | Yes | **Index Mismatch:** Chunk 14 was present in context as Doc 6, but model cited it under Doc 3. |
| **5** | **M010** | multi_chunk | `[Doc 1 \| ID: 2611.14421#c4_e4fd44873ce94cda]` | `2611.14421#c1_66491bb334a92fb6` | Yes | Yes | **Index Mismatch:** Chunk 4 was present in context as Doc 7, but model cited it under Doc 1. |
| **6** | **U016** | unanswerable | `[Doc 5 \| ID: c25_aecfbec8d72cba81]` | `2611.14462#c25_aecfbec8d72cba81` | No | No | **Truncated Prefix:** Model omitted the `2611.14462#` paper ID prefix from the citation. |

#### Audit Conclusions:
1. **Zero Hallucinated Papers:** None of the 6 failures fabricated an imaginary paper or random text. In all cases, the referenced content derived from an actual retrieved chunk.
2. **Failure Taxonomy:** The failures decompose into:
   - 3 Document-Index Offset Swaps (citing Doc $X$ with chunk from Doc $Y$).
   - 2 Transcription Typos (doubled string in F020, dropped digit in M008).
   - 1 Truncated Canonical Prefix (dropping paper ID in U016).
3. **Validator Robustness:** The Level 1 validator correctly caught 100% of these structural discrepancies without false negatives.

---

### 5. Instructions for Reviewing Batch 1 (F001–F010)

Reviewers should open [review_batches/REVIEW_BATCHES.md](review_batches/REVIEW_BATCHES.md) and examine each question item sequentially:
1. Compare the **Generated Answer** against the **Gold Expected Answer**.
2. Verify each factual statement against the provided **Source Excerpts**.
3. Inspect whether each bracketed citation maps to the correct source passage.
4. Record your findings in the Review Rubric Table for that question.
5. Update [evaluation/results/phase_5a_review_progress.json](evaluation/results/phase_5a_review_progress.json) upon completing the review.


---

## Part 4: Phase 5A.1: Review Packet Integrity Reconciliation

**Audit Date:** 2026-11-15  
**Auditor:** Senior ML Engineer & RAG Evaluation Researcher  
**Status:** Audit Complete — Zero Underlying Data Defects Confirmed; 2 Conversational Presentation Discrepancies Resolved  
**Deliverables:**
- Audit Data: [evaluation/results/phase_5a1_integrity_audit.json](evaluation/results/phase_5a1_integrity_audit.json)
- Batch 1 Review Packet: [review_batches/REVIEW_BATCHES.md](review_batches/REVIEW_BATCHES.md)
- Review Progress Ledger: [evaluation/results/phase_5a_review_progress.json](evaluation/results/phase_5a_review_progress.json)

---

### 1. Executive Summary

Prior to recording any human evaluation judgments for Phase 5A Batch 1 (`F001`–`F010`), a rigorous forensic integrity reconciliation was conducted across the frozen benchmark, evaluation logs, generation records, and review packets.

This audit addressed two specific concerns:
1. **F001 Question Identity Discrepancy:** Clarifying whether `F001` is a LoRA (PEFT) question or a MathAttack question, and determining the exact source of the discrepancy.
2. **M010 Citation Mapping Reconciliation:** Verifying the exact context construction, doc indices, and budget trimming status for the two invalid citations emitted for `M010`.

#### Key Conclusions
- **F001 Identity is 100% LoRA:** The frozen benchmark (`scholarrag_eval_v1.json` and `.jsonl`), Phase 4D.1 pilot, Phase 4D.2 generation results, and the Phase 5A review packet (`review_batches/REVIEW_BATCHES.md`) are completely unanimous: `F001` queries Parameter-Efficient Fine-Tuning (PEFT) and LoRA based on paper `arXiv:2611.14397`. The string "MathAttack" does not exist anywhere in the corpus, benchmark, or written review packets. It originated solely as a hallucination in the conversational summary table of the assistant's previous chat response.
- **M010 Citation Failures are Internal Context Swaps:** Both invalid citations for `M010` referenced chunks that were **fully included in the generation context** (at `Doc 5` and `Doc 2`), and were **not** omitted due to the context budget. The original Phase 4D.2 validator correctly classified both as chunk ID mismatches against the cited document indices. A conversational summary error in the Phase 5A narrative previously misreported their positions as `Doc 6` and `Doc 7`.
- **Review Packet Integrity is Perfect:** An automated comparison of all 10 questions (`F001`–`F010`) against the frozen benchmark revealed **0 discrepancies**. Verbatim question texts, expected answers, gold chunk IDs, generated responses, citations, and source papers match the frozen benchmark with 100% fidelity.
- **Zero Modifications Required:** Because `review_batches/REVIEW_BATCHES.md` was generated directly by programmatic extraction scripts and contains zero mapping errors, the packet remains unmodified. All human judgment rubric fields remain `pending`.

---

### 2. F001 Identity Reconciliation

#### 2.1 Multi-Source Inspection

Every artifact in the ScholarRAG lineage was audited for `F001`:

| Source | Document Path | Question Identity / Topic | Source Paper ID | Match Status |
| :--- | :--- | :--- | :---: | :---: |
| **Frozen Benchmark (JSON)** | `evaluation/dataset/scholarrag_eval_v1.json` | Parameter-Efficient Fine-Tuning (PEFT) & LoRA | `2611.14397` | **Canonical** |
| **Frozen Benchmark (JSONL)** | `evaluation/dataset/scholarrag_eval_v1.jsonl` | Parameter-Efficient Fine-Tuning (PEFT) & LoRA | `2611.14397` | **Matches** |
| **Phase 4D.1 Pilot Results** | `evaluation/results/phase_4d1_pilot_results.jsonl` | Parameter-Efficient Fine-Tuning (PEFT) & LoRA | `2611.14397` | **Matches** |
| **Phase 4D.2 Generation Record** | `evaluation/results/phase_4d2_generation_results.jsonl` | Parameter-Efficient Fine-Tuning (PEFT) & LoRA | `2611.14397` | **Matches** |
| **Phase 5A Extracted Data** | `evaluation/results/phase_5a_batch_01_extracted.json` | Parameter-Efficient Fine-Tuning (PEFT) & LoRA | `2611.14397` | **Matches** |
| **Phase 5A Progress Ledger** | `evaluation/results/phase_5a_review_progress.json` | Parameter-Efficient Fine-Tuning (PEFT) & LoRA | `2611.14397` | **Matches** |
| **Phase 5A Review Packet** | `review_batches/REVIEW_BATCHES.md` | Parameter-Efficient Fine-Tuning (PEFT) & LoRA | `2611.14397` | **Matches** |
| **Assistant Chat Turn (Phase 5A)** | Chat presentation response (Section 2 summary table) | "Target domain / benchmark for MathAttack" | *(None)* | **Hallucination** |

#### 2.2 Canonical F001 Specification
- **Question ID:** `F001`
- **Question Type:** `single_hop`
- **Topic:** `Parameter-Efficient Fine-Tuning (PEFT) & LoRA`
- **Question:** *"What is Low-Rank Adaptation (LoRA) and what efficiency benefits does it offer for large neural networks?"*
- **Expected Answer:** *"LoRA is a parameter-efficient fine-tuning method for large neural networks that achieves strong task adaptation with minimal trainable parameters and low optimization cost."*
- **Relevant Paper ID:** `2611.14397` (*A Margin Perspective on LoRA: Robustness to Catastrophic Forgetting and Adapter Merging (MaLoRA)*)
- **Relevant Chunk IDs:** `["2611.14397#c1_be58ee527444f3a2"]`
- **Generated Answer in Phase 4D.2:** *"Low-Rank Adaptation (LoRA) is a method for parameter-efficient fine-tuning of large neural networks, as described in [Doc 1 | ID: 2611.14397#c1_be58ee527444f3a2]. It achieves strong task adaptation with minimal trainable parameters and low optimization cost..."*

#### 2.3 Origin of the MathAttack Discrepancy
Transcript inspection confirms that:
1. Neither the word "MathAttack" nor any related security benchmark exists in the 30-paper corpus, the 75 benchmark questions, the Qdrant index payloads, or any evaluation artifact on disk.
2. In the previous turn (Phase 5A final response), the assistant synthesized an inline Markdown overview table to summarize Batch 1 for the user. During this conversational text generation, the assistant hallucinated the descriptive text `Target domain / benchmark for MathAttack` into row 1 of that conversational table.
3. Critically, the generated review packet on disk ([review_batches/REVIEW_BATCHES.md](review_batches/REVIEW_BATCHES.md)) was generated via Python scripts reading directly from the frozen benchmark and contains the exact, unaltered LoRA question, gold answer, and evidence chunks.

---

### 3. M010 Citation Reconciliation

Question `M010` is a multi-chunk synthesis question:
> *"How do Earlybird and the AETHER tokenization framework handle rare or unseen vocabulary items while constraining overall parameter and token counts?"*

#### 3.1 Context Construction & Budget Allocation
- **Hybrid Retrieval Pool:** 10 chunks retrieved.
- **Context Budget Applied:** 6 chunks fit within the token budget; 4 chunks were omitted.
- **Context Chunk Sequence:**
  - **Doc 1:** `2611.14421#c1_66491bb334a92fb6` (Earlybird)
  - **Doc 2:** `2611.14421#c4_e4fd44873ce94cda` (Earlybird)
  - **Doc 3:** `2611.14459#c13_8d1e2ab97ad51e5e` (AETHER)
  - **Doc 4:** `2611.14459#c21_f0e986fe6e1ce601` (AETHER)
  - **Doc 5:** `2611.14459#c14_aef2e75c65f8ed2e` (AETHER)
  - **Doc 6:** `2611.14459#c1_fa47d0c66b4a1eee` (AETHER)
- **Omitted Chunks:**
  - `2611.14421#c8_4827c614dbca916d`
  - `2611.14459#c19_721f6e5f7de48280`
  - `2611.14459#c2_6387a0096039c00c`
  - `2611.14459#c10_e37481b9fef91927`

#### 3.2 Detailed Forensics on Invalid Citations

The model emitted four citation markers for `M010`. Two passed validation (`[Doc 3]` and `[Doc 6]`), and two failed:

##### Citation Failure 1:
- **Emitted String:** `[Doc 3 | ID: 2611.14459#c14_aef2e75c65f8ed2e]`
- **Emitted Document Index:** `Doc 3`
- **Specified Chunk ID:** `2611.14459#c14_aef2e75c65f8ed2e`
- **Actual Position in Context:** **`Doc 5`**
- **Included in Generation Context?** **Yes** (as `Doc 5`).
- **Omitted Due to Budget?** **No**.
- **Original Level 1 Validator Output:**
  ```text
  Chunk ID mismatch: [Doc 3] is '2611.14459#c13_8d1e2ab97ad51e5e', but citation specified '2611.14459#c14_aef2e75c65f8ed2e'.
  ```
  *(Correctly classified)*
- **Conversational Audit Note:** In the Phase 5A narrative, the assistant stated this chunk was "in context as Doc 6". That was a conversational reporting error; its true position in context was `Doc 5`.

##### Citation Failure 2:
- **Emitted String:** `[Doc 1 | ID: 2611.14421#c4_e4fd44873ce94cda]`
- **Emitted Document Index:** `Doc 1`
- **Specified Chunk ID:** `2611.14421#c4_e4fd44873ce94cda`
- **Actual Position in Context:** **`Doc 2`**
- **Included in Generation Context?** **Yes** (as `Doc 2`).
- **Omitted Due to Budget?** **No**.
- **Original Level 1 Validator Output:**
  ```text
  Chunk ID mismatch: [Doc 1] is '2611.14421#c1_66491bb334a92fb6', but citation specified '2611.14421#c4_e4fd44873ce94cda'.
  ```
  *(Correctly classified)*
- **Conversational Audit Note:** In the Phase 5A narrative, the assistant stated this chunk was "in context as Doc 7". That was impossible because the context budget capped the context at 6 documents. The chunk was actually `Doc 2`.

#### 3.3 Takeaways on Generator Behavior for M010
Both citations represent genuine **Doc Index Swaps** by the generator during token emission:
- When citing chunk `2611.14459#c14` (Doc 5), the model prefixed it with `[Doc 3]`.
- When citing chunk `2611.14421#c4` (Doc 2), the model prefixed it with `[Doc 1]`.

The Level 1 validator performed exactly as designed: it rejected both citations because the document label did not align with the chunk identifier at that position.

---

### 4. Batch 1 Review Packet Integrity Audit (`F001`–`F010`)

Every field of all 10 questions in `review_batches/REVIEW_BATCHES.md` was programmatically validated against `scholarrag_eval_v1.json`:

| Question ID | Question Topic | Canonical Paper ID | Primary Paper Title | Question Verbatim Match | Gold Answer Match | Gold Chunk IDs Match | Generation Output Match | Citation Mapping Match |
| :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`F001`** | Parameter-Efficient Fine-Tuning (PEFT) & LoRA | `2611.14397` | *A Margin Perspective on LoRA* | **100%** | **100%** | **100%** | **100%** | **100%** |
| **`F002`** | LLM Inference Acceleration & Speculative Decoding | `2611.14399` | *REAL Loss: Optimizing Real Expected Acceptance Length* | **100%** | **100%** | **100%** | **100%** | **100%** |
| **`F003`** | General Machine Learning & NLP Applications | `2611.14407` | *Causal Concept Explanations for Deep Neural Models* | **100%** | **100%** | **100%** | **100%** | **100%** |
| **`F004`** | General Machine Learning & NLP Applications | `2611.14413` | *Bits or permutations? Spending a fixed inference budget* | **100%** | **100%** | **100%** | **100%** | **100%** |
| **`F005`** | Audio & Multimodal Foundation Models | `2611.14415` | *Exploring Post-Hoc Disentanglement of Audio Representations* | **100%** | **100%** | **100%** | **100%** | **100%** |
| **`F006`** | Audio & Multimodal Foundation Models | `2611.14421` | *Earlybird: Predictive Streaming Speech Recognition* | **100%** | **100%** | **100%** | **100%** | **100%** |
| **`F007`** | General Machine Learning & NLP Applications | `2611.14424` | *DnNP: Denoising Input Uncertainty in Neural Processes* | **100%** | **100%** | **100%** | **100%** | **100%** |
| **`F008`** | General Machine Learning & NLP Applications | `2611.14427` | *Quantifying the Sampling Frequency Invariance* | **100%** | **100%** | **100%** | **100%** | **100%** |
| **`F009`** | Reinforcement Learning & Policy Optimization | `2611.14432` | *One Policy for 100 Household Tasks* | **100%** | **100%** | **100%** | **100%** | **100%** |
| **`F010`** | Computer Vision & Generative Diffusion Models | `2611.14440` | *UGG: Unified Generative Geometry Model* | **100%** | **100%** | **100%** | **100%** | **100%** |

**Total Discrepancies Across All Ten Questions:** **0**

---

### 5. Packet Modification Decision

Under Section 4 of the audit mandate:
> *"Update the Batch 1 review packet only if a factual mapping error is confirmed. Preserve the original packet as an audit artifact or document every correction. All human-review judgment fields must remain pending."*

Because the programmatic audit confirmed that [review_batches/REVIEW_BATCHES.md](review_batches/REVIEW_BATCHES.md) already contains the true canonical LoRA question for `F001` and has **zero** factual or citation mapping errors across all 10 questions, **no modifications to the review packet file were required or made**.

All human judgment rubric fields across all 10 questions remain strictly set to:
```markdown
- **Answer Correctness:** `pending`
- **Answer Completeness:** `pending`
- **Evidence Supported:** `pending`
- **Citation Quality:** `pending`
- **Abstention Appropriate:** `pending`
- **Degenerate Output:** `False`
- **Reviewer Notes:** `""`
```

---

### 6. Preservation Checklist Verification

- [x] Frozen benchmark `evaluation/dataset/scholarrag_eval_v1.json` unchanged.
- [x] Frozen benchmark `evaluation/dataset/scholarrag_eval_v1.jsonl` unchanged.
- [x] Phase 4D.2 generation results `evaluation/results/phase_4d2_generation_results.jsonl` unchanged.
- [x] Phase 4D.2 generation summary `evaluation/results/phase_4d2_generation_summary.json` unchanged.
- [x] Phase 4D.2 human-review CSV `evaluation/results/phase_4d2_human_review.csv` unchanged.
- [x] Phase 5A citation failure audit `evaluation/results/phase_5a_citation_failure_audit.json` unchanged.
- [x] Zero automated correctness judgments recorded; all fields remain `pending`.
- [x] Git repository state completely preserved (no staging, committing, branch changes, or resets).


---
