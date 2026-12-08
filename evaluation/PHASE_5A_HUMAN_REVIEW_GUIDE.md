# ScholarRAG — Phase 5A: Human Review Guide & Citation Audit

**Phase:** 5A (Human Review Protocol & Batch 1 Preparation)  
**Scope:** Evaluation Benchmark Questions F001–F010  
**Status:** READY FOR REVIEW (All judgments initialized to `pending`)

---

## 1. Objective & Purpose

The objective of Phase 5 is to establish **independent, scientifically rigorous human evaluation** of ScholarRAG's end-to-end generation quality. While Phase 4 verified system execution, context budgeting, token limits, and syntactic citation parsing (Level 1 existence and Level 2 lexical overlap), automated metrics cannot establish factual truth or semantic claim entailment.

Phase 5 introduces a structured human review process where human experts evaluate:
1. Whether answers are factually correct and complete with respect to scientific truth.
2. Whether the generated claims are strictly entailed by the retrieved source context.
3. Whether citations point to the exact sentences containing the evidence.
4. Whether model abstentions (`INSUFFICIENT_EVIDENCE`) are justified.

---

## 2. Human Review Rubric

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

### Standard Qualitative Decision Distinctions

- **Correct but Incomplete:** The generated answer is factually accurate as far as it goes, but fails to address a key part of the question.
- **Correct but Unsupported:** The answer is true according to broader scientific knowledge, but the supplied context passages do not contain the facts necessary to prove it.
- **Incorrect:** The answer makes claims that contradict the source passages or the ground truth answer.
- **Unverifiable:** The provided context is contradictory, ambiguous, or lacks sufficient technical depth to confirm the claim.
- **Appropriate Abstention:** The question cannot be answered from the retrieved context passages, and the model correctly emitted `INSUFFICIENT_EVIDENCE`.
- **Inappropriate Abstention:** The retrieved context passages contain the necessary facts, but the model conservatively or incorrectly refused to answer.

---

## 3. Strict Scientific Integrity Rules

1. **Syntactic Validation $\neq$ Semantic Entailment:**
   - **Level 1 Validation** only checks whether the bracketed chunk ID and document index exist in the prompt context.
   - **Level 2 Validation** only checks surface word overlap (token Jaccard similarity $\ge 0.15$).
   - Neither Level 1 nor Level 2 proves that the source text entails the model's claim. Reviewers must read the source excerpt directly.
2. **Never Auto-Fill Judgments:** Automated scripts must never pre-populate `answer_correct` or `evidence_supported`. All evaluations must be rendered by human review.
3. **Traceability:** Every positive or negative verdict should reference specific chunk IDs or quotation snippets in `reviewer_notes`.

---

## 4. Benchmark Citation Failure Audit (6 Failures Analyzed)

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

### Audit Conclusions:
1. **Zero Hallucinated Papers:** None of the 6 failures fabricated an imaginary paper or random text. In all cases, the referenced content derived from an actual retrieved chunk.
2. **Failure Taxonomy:** The failures decompose into:
   - 3 Document-Index Offset Swaps (citing Doc $X$ with chunk from Doc $Y$).
   - 2 Transcription Typos (doubled string in F020, dropped digit in M008).
   - 1 Truncated Canonical Prefix (dropping paper ID in U016).
3. **Validator Robustness:** The Level 1 validator correctly caught 100% of these structural discrepancies without false negatives.

---

## 5. Instructions for Reviewing Batch 1 (F001–F010)

Reviewers should open [evaluation/review_batches/phase_5a_batch_01_F001_F010.md](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/review_batches/phase_5a_batch_01_F001_F010.md) and examine each question item sequentially:
1. Compare the **Generated Answer** against the **Gold Expected Answer**.
2. Verify each factual statement against the provided **Source Excerpts**.
3. Inspect whether each bracketed citation maps to the correct source passage.
4. Record your findings in the Review Rubric Table for that question.
5. Update [evaluation/results/phase_5a_review_progress.json](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/results/phase_5a_review_progress.json) upon completing the review.
