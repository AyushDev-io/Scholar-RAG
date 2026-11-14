# ScholarRAG — Manual Review Guide for Evaluation Dataset (v1)

## 1. Overview and Purpose
This document provides explicit guidelines for conducting human manual review and quality verification of the ScholarRAG Evaluation Dataset (`scholarrag_eval_v1.jsonl` / `scholarrag_eval_v1.json`).

The dataset contains **75 benchmark questions** across three categories:
1. **Factual Single-Hop (30 questions, `F001` - `F030`)**: Grounded in a single chunk with direct factual answers.
2. **Multi-Chunk Synthesis (20 questions, `M001` - `M020`)**: Requires reasoning across two or more distinct chunks (intra-paper or inter-paper).
3. **Genuinely Unanswerable (25 questions, `U001` - `U025`)**: Topics related to ML/AI where the specific information is missing from the 30-paper corpus.

Reviewers will use `evaluation/manual_review.csv` to record verification decisions, amendments, and quality scores.

---

## 2. Review Workflow
1. Open [`evaluation/manual_review.csv`](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/manual_review.csv) in a spreadsheet editor (Excel, LibreOffice, VS Code, etc.).
2. For each question row:
   - Read the `question` and `question_type`.
   - Inspect the `expected_answer` and `reasoning`.
   - Verify the listed `relevant_paper_ids` and `relevant_chunk_ids`.
   - Inspect the `evidence_excerpts` to confirm that the text truly exists in the corpus and directly answers the question.
   - For unanswerable questions, verify that the answer is truly missing and not answerable from other chunks.
   - Enter your review decision in `manual_verification_status`:
     - `verified`: Question, answer, and evidence are accurate, complete, and properly grounded.
     - `needs_revision`: Minor adjustment needed (e.g., phrasing, extra chunk, formatting).
     - `rejected`: Flawed question, hallucinated evidence, or ungrounded claim.
   - Enter your rationale and suggestions in `reviewer_notes`.
   - Add your name/ID to `reviewer_name` and the date (YYYY-MM-DD) to `review_date`.
3. Save the modified CSV file and run the validation script:
   ```powershell
   python evaluation/validate_dataset.py
   ```

---

## 3. Verification Criteria by Question Category

### Category A: Factual Single-Hop (`single_hop`)
- **Directness**: The question must ask for a specific factual fact, architecture choice, empirical finding, or definition present in the designated chunk.
- **Answer Sufficiency**: The `expected_answer` must be fully supported by the excerpt without requiring external knowledge.
- **Evidence Integrity**: Verify that `relevant_chunk_ids` contains exactly the chunk where the evidence occurs.
- **Answerability**: Must be marked `expected_answerability == "answerable"`.

### Category B: Multi-Chunk Synthesis (`multi_chunk`)
- **Multiplicity**: Must genuinely require $\ge 2$ distinct chunks to form a complete answer. A single chunk must *not* be sufficient on its own.
- **Synthesis Quality**: The `reasoning` field must explain how the evidence from the multiple chunks connects (e.g. comparing two models, combining methodology with benchmark results, or cross-paper comparison).
- **Chunk Tracking**: Confirm that every chunk listed in `relevant_chunk_ids` has a corresponding evidence entry with clear contribution notes.

### Category C: Genuinely Unanswerable (`unanswerable`)
- **Corpus Independence**: The question must *not* be answerable from any chunk in the 30 papers.
- **Plausibility**: The question must sound like a legitimate ML researcher query (not gibberish), but target hyperparameters, ablations, baseline models, or hardware setups that the authors omit or that were published in unrelated literature.
- **Null Fields Check**: Ensure `expected_answer` is empty (`None`), and `relevant_paper_ids` / `relevant_chunk_ids` are empty lists.
- **Gap Documentation**: Verify that `missing_information`, `closest_related_passages`, and `corpus_search_notes` provide explicit justification for why the question cannot be answered.

---

## 4. Column Schema in `evaluation/manual_review.csv`

| Column Name | Type | Description |
|---|---|---|
| `question_id` | String | Unique ID (`F001`-`F030`, `M001`-`M020`, `U001`-`U025`) |
| `question_type` | String | `single_hop`, `multi_chunk`, or `unanswerable` |
| `topic` | String | Topic cluster (e.g., "Medical Imaging & Deep Learning") |
| `difficulty` | String | `easy`, `medium`, or `hard` |
| `question` | String | The benchmark query text |
| `expected_answerability` | String | `answerable` or `unanswerable` |
| `expected_answer` | String | Ground-truth reference answer (empty for unanswerable) |
| `relevant_paper_ids` | String | Pipe-separated arXiv IDs (e.g., `2611.14413\|2611.14467`) |
| `relevant_chunk_ids` | String | Pipe-separated chunk IDs |
| `evidence_excerpts` | String | Verbatim excerpts from source chunks supporting the answer |
| `reasoning` | String | Step-by-step reasoning linking chunks to the answer |
| `missing_information` | String | Reason why question is unanswerable (empty for answerable) |
| `manual_verification_status` | String | Current status: `pending`, `verified`, `needs_revision`, `rejected` |
| `reviewer_notes` | String | Comments, amendments, or suggestions by reviewer |
| `reviewer_name` | String | Name or initials of human reviewer |
| `review_date` | String | ISO Date of review (YYYY-MM-DD) |

---

## 5. Rejection & Amendment Guidelines
- **When to reject**:
  - The question asks about external knowledge and cannot be answered from the cited chunks.
  - The question is ambiguous or leads to multiple contradictory interpretations.
  - An "unanswerable" question is actually answerable by a chunk in the corpus.
- **When to revise**:
  - Minor typo or phrasing awkwardness in the query or expected answer.
  - An additional chunk could be added to provide more context.

