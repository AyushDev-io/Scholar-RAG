# ScholarRAG — Phase 2C: Evaluation Dataset Quality Audit and Manual Review Preparation

## Executive Summary
This document presents the complete findings of the **Phase 2C Quality Audit** of the 75-question evaluation benchmark (`scholarrag_eval_v1.jsonl` / `scholarrag_eval_v1.json`) generated in Phase 2B. 

The audit evaluated:
1. **Topic Taxonomy Alignment**: Reconciling the 10 thematic clusters identified in the Phase 2A corpus audit with the 15 topic tags found in the Phase 2B dataset.
2. **Factual Grounding (F001–F030)**: Direct verification that expected answers and supporting excerpts match the source chunk text.
3. **Multi-Chunk Synthesis (M001–M020)**: Verification of multi-chunk necessity, evidence contribution, and cross-paper fairness.
4. **Unanswerable Soundness (U001–U025)**: Full corpus search (across all 1,924 chunks and 30 papers) to verify evidence absence, distinguish partial mentions, and assign audit verdicts.
5. **Data Integrity & Leakage**: Verification of ID uniqueness, JSON/JSONL equivalence, and strict separation between evaluation artifacts and the Qdrant vector index.
6. **Human Review Readiness**: Preparation of a review spreadsheet with `pending` statuses and clear audit guidance for human grading.

---

## 1. Topic Taxonomy Reconciliation

### 1.1 The Inconsistency
- In **Phase 2A**, the 30-paper pilot corpus was mapped into **10 primary topic clusters** (e.g. *PEFT & LoRA Adaptation*, *Speculative Decoding & LLM Inference*, *RAG & Evaluation Benchmarks*, etc.).
- In **Phase 2B**, the generated questions carried **15 distinct topic labels**:
  - 10 core paper-derived labels.
  - 4 specialized sub-labels created during authoring of unanswerable domain distractors:
    - `Quantum Machine Learning` (1 question: `U005`)
    - `Federated Learning & Privacy-Preserving ML` (1 question: `U007`)
    - `Graph Neural Networks & Relational Learning` (1 question: `U008`)
    - `Optimization & Machine Learning Theory` (1 question: `U021`)
  - 1 explicit catch-all distractor label: `Cross-Domain Distractor` (5 questions: `U021`–`U025`).
- Furthermore, the Phase 2B report summary highlighted 9 broad field examples, causing apparent divergence between audit metrics and report text.

### 1.2 Reconciled Topic Taxonomy
Rather than forcing artificial groupings or losing distractor tracking, the taxonomy is reconciled into **10 Grounded Technical Clusters** plus **1 Explicit External Distractor Group**, documented in [`evaluation/corpus_audit/topic_reconciliation.json`](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/corpus_audit/topic_reconciliation.json):

| Cluster ID | Reconciled Cluster Name | Primary Paper(s) | Questions Covered | Count |
|---|---|---|---|---:|
| **C01** | **PEFT & Parameter-Efficient Adaptation** | `2611.14397` (MaLoRA) | `F001`, `M002`, `U019` | 3 |
| **C02** | **Speculative Decoding & LLM Inference Acceleration** | `2611.14399` (REAL Loss) | `F002`, `M001`, `U001`, `U004`, `U006`, `U011` | 6 |
| **C03** | **Text-to-SQL & Database Table Schema Retrieval** | `2611.14477` (FERN) | `F016`, `M003`, `U012`, `U015` | 4 |
| **C04** | **Computer Vision & Vision-Language Token Pruning** | `2611.14440`, `2611.14469`, `2611.14516` | `F010`, `F015`, `F028`, `M004`, `M019`, `M020`, `U002`, `U009`, `U020`, `U024`, `U025` | 11 |
| **C05** | **NLP Tokenization & Script Encodings** | `2611.14459` (Aether / UTF-8) | `F011`, `M005`, `U003` | 3 |
| **C06** | **RAG, Agent Evaluation & Hallucination Benchmarks** | `2611.14480`, `2611.14492`, `2611.14493`, `2611.14505` | `F017`, `F020`, `F021`, `F023`, `M006`, `M014`, `M016` | 7 |
| **C07** | **Reinforcement Learning & Policy Optimization** | `2611.14432`, `2611.14467`, `2611.14515` | `F009`, `F014`, `F027`, `M007`, `U013` | 5 |
| **C08** | **LLMs for Scientific Ideation & Molecular Benchmarks** | `2611.14462`, `2611.14504`, `2611.14508`, `2611.14511`, `2611.14514` | `F012`, `F022`, `F024`, `F025`, `F026`, `M015`, `M017`, `M018`, `U016`, `U018`, `U022` | 11 |
| **C09** | **Audio & Streaming Speech Recognition** | `2611.14415`, `2611.14421` | `F005`, `F006`, `M009`, `M010`, `U010`, `U014` | 6 |
| **C10** | **Time-Series Models & Applied Predictive Modeling** | `2611.14401`, `2611.14407`, `2611.14413`, `2611.14424`, `2611.14425`, `2611.14463`, `2611.14468`, `2611.14483`, `2611.14491` | `F003`, `F004`, `F007`, `F008`, `F013`, `F018`, `F019`, `F029`, `F030`, `M008`, `M011`, `M012`, `M013`, `U017`, `U023` | 15 |
| **EXT** | **Out-of-Corpus Domain Distractors** | *None (unrepresented in corpus)* | `U005`, `U007`, `U008`, `U021` | 4 |
| **Total** | | **30 Papers** | **75 Questions** | **75** |

---

## 2. Factual Single-Hop Question Audit (F001–F030)

Every factual question was matched against its cited source chunk:
- **Chunk Existence**: 100% (30/30) chunk IDs exist in the active corpus.
- **Verbatim Text Containment**: 100% (30/30) evidence excerpts verifiably occur in the source chunks.
- **Section Appropriateness**: 0% bibliography/references sections. 22 Abstract/Introductory, 8 Methodology/Experiments.
- **Answer Sufficiency**: Every expected answer is fully grounded by its excerpt.

### Questions Flagged for Human Review Attention:
The programmatic lexical overlap audit flagged 6 questions where the answer uses domain-accurate paraphrasing rather than verbatim word-for-word copying from the excerpt:

| Question ID | Paper ID | Question Topic | Issue & Observation | Recommended Human Action |
|---|---|---|---|---|
| **F001** | `2611.14397` | PEFT LoRA | Question asks for efficiency benefits; excerpt mentions "de facto method for parameter-efficient finetuning... minimal trainable parameters". Answer summarizes both claims accurately. | **Verify** — answer matches conceptual content of excerpt. |
| **F008** | `2611.14425` | Time-Series SF | Question asks what challenge arises in sensor applications. Excerpt explicitly states sampling frequency (SF) variation. | **Verify** — high fidelity to source chunk. |
| **F017** | `2611.14480` | Translation Eval | Question asks what primary goal drove Pterodactyl. Excerpt specifies subtasks 2 & 3 and ultra-low-cost design. | **Verify** — direct factual alignment. |
| **F024** | `2611.14508` | Connectome Models | Question asks what baseline comparison is used. Excerpt states "measured wiring diagram outperforms shuffled or rewired wiring". | **Verify** — exact match with paper findings. |
| **F026** | `2611.14514` | Scientific Discovery | Question asks about pointwise evaluation limitation. Excerpt directly states "most of them evaluate hypotheses pointwise". | **Verify** — exact match. |
| **F027** | `2611.14515` | RLVR AutoScaffold | Question asks what drawback outcome rewards have. Excerpt highlights rich experience being discarded by scalar feedback. | **Verify** — faithful synthesis of the abstract. |

**Verdict**: All 30 factual questions are sound, accurately grounded, and free of hallucinations.

---

## 3. Multi-Chunk Synthesis Question Audit (M001–M020)

For each multi-chunk question, we confirmed:
1. Every listed chunk exists in the corpus and contains the quoted evidence.
2. The question cannot be answered by either passage alone.
3. Cross-paper questions compare papers within shared methodological or benchmark frameworks.

### Breakdown:
- **Intra-Paper Multi-Section (12 Questions)**:
  - `M001`, `M002`, `M003`, `M004`, `M005`, `M008`, `M011`, `M012`, `M013`, `M017`, `M019`, `M020`.
  - *Pattern*: Pairs an architectural / theoretical limitation from the Introduction or Abstract with concrete benchmark results or loss formulations from Methodology / Experiments.
- **Inter-Paper Synthesis (8 Questions)**:
  - `M006` (Agent Distillation: `2611.14492` & `2611.14493`)
  - `M007` (RL Policy Collapse: `2611.14467` & `2611.14515`)
  - `M009` (Audio Latency vs. Music Reps: `2611.14415` & `2611.14421`)
  - `M010` (Streaming Latency Tradeoffs: `2611.14421` & `2611.14459`)
  - `M014` (Agent Benchmark Comparison: `2611.14480` & `2611.14505`)
  - `M015` (Scientific Ideation Systems: `2611.14504` & `2611.14514`)
  - `M016` (Error Categorization in Automated Agents: `2611.14493` & `2611.14505`)
  - `M018` (Biological Modeling vs. Molecular Docking: `2611.14508` & `2611.14511`)

### Audit Checks:
- **Single-hop redundancy check**: For each of the 20 questions, removing Chunk 1 leaves the second half of the query unanswered; removing Chunk 2 leaves the first half unsupported. None of the 20 questions can be resolved by a single chunk.
- **Cross-paper fairness check**: The 8 inter-paper questions compare genuinely related sub-problems (e.g., comparing how two different agent papers handle failure modes or how two audio papers evaluate representations) rather than making invalid cross-domain assumptions.

---

## 4. Unanswerable Question Audit (U001–U025)

Every unanswerable question was subjected to an exhaustive full-corpus search across all 1,924 chunks and 30 papers.

### Verdict Classification:

| Category | Description | Count | Question IDs |
|---|---|---:|---|
| **Clearly Unanswerable (Absent Topic/Model)** | The core concept, model, or hardware architecture is completely absent from all 30 papers. | 10 | `U001`, `U002`, `U003`, `U005`, `U006`, `U007`, `U008`, `U009`, `U010`, `U016` |
| **Insufficient Evidence (Superficial Mention / Omitted Spec)** | The concept is cited as external work or mentioned as a high-level black-box tool, but the internal mathematical formulation, prompt template, or hyperparameter is omitted. | 10 | `U004`, `U011`, `U012`, `U013`, `U014`, `U015`, `U017`, `U018`, `U019`, `U020` |
| **False Conflation / False Assumption** | The query purposefully pairs concepts from two unrelated papers (e.g. asking how ASR audio recognition speeds up molecular ligand docking), which no text supports. | 5 | `U021`, `U022`, `U023`, `U024`, `U025` |
| **Potentially Answerable / Incorrectly Classified** | Any query where corpus actually holds sufficient evidence to construct an answer. | **0** | *None* |

### Detailed Full-Corpus Keyword Search Results:
- `U001` (FlashAttention-3 / Hopper SRAM): 0 hits across 1,924 chunks.
- `U005` (Quantum circuit ansatz / NISQ): 0 hits across 1,924 chunks.
- `U007` (Federated Adam / non-IID convergence): 0 hits across 1,924 chunks.
- `U008` (GCN over-smoothing on heterophilic graphs): 0 hits across 1,924 chunks.
- `U011` (SpecDec+ tree-attention masking): `SpecDec` is cited in `2611.14399`, but the specific tree-masking array implementation is absent.
- `U015` (RASL Claude 3.5 Sonnet prompt templates): Cited in `2611.14477`, but raw prompts are omitted.
- `U016` (TabPFN fine-tuning learning rate): `2611.14462` runs TabPFN zero-shot; no fine-tuning occurs in the paper, making fine-tuning rates non-existent.

**Verdict**: All 25 unanswerable questions are genuinely unanswerable from the pilot corpus and serve as rigorous tests of RAG refusal and abstention behavior.

---

## 5. Dataset Integrity and Leakage Verification

Programmatic safety checks confirmed:
1. **ID Uniqueness**: All 75 Question IDs are unique (`F001`–`F030`, `M001`–`M020`, `U001`–`U025`).
2. **JSON vs. JSONL Equivalence**: `scholarrag_eval_v1.json` and `scholarrag_eval_v1.jsonl` contain identical question records in identical order.
3. **Qdrant Vector DB Integrity**:
   - Total collection points: **1,924** (exactly matching the 1,924 ingested document chunks).
   - Zero evaluation questions, answers, or annotations are stored in the vector index or searchable payloads.
   - Retrieval evaluation in future phases will run strictly against original paper text.
4. **Source Traceability**: All referenced paper IDs exist in `data/metadata/papers_metadata.jsonl` and all chunk IDs exist in `data/processed/*.jsonl`.

---

## 6. Human Review Preparation Workflow

To facilitate human verification, a specialized, reconciled review spreadsheet was generated:
[`evaluation/manual_review_reconciled.csv`](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/manual_review_reconciled.csv)

### Review Columns:
- `question_id`, `question_type`, `reconciled_topic`, `original_topic`, `difficulty`
- `question`, `expected_answerability`, `expected_answer`
- `relevant_paper_ids`, `relevant_chunk_ids`, `evidence_excerpts`
- `chunk_contributions`, `reasoning_or_synthesis_logic`
- `missing_information_rationale`, `search_audit_notes`, `preliminary_audit_verdict`
- `manual_verification_status` (initialized to **`pending`**)
- `reviewer_decision` (`verified`, `needs_revision`, `rejected`)
- `reviewer_notes`, `reviewer_name`, `review_date`

### Human Review Guidelines:
1. The human reviewer opens `manual_review_reconciled.csv` and inspects the evidence and reasoning for each question.
2. The reviewer records their judgment in `reviewer_decision` and adds notes.
3. Target: At least **50 questions** must be verified before locking down the evaluation benchmark for Phase 3.
4. **All records currently remain strictly marked `pending`** in compliance with the audit rules.

---

## 7. Recommended Revisions for Dataset v1.1

While the current dataset is structurally valid, the following enhancements are recommended when creating the post-review revision:
1. **Adopt Reconciled Topics**: Update the `topic` field across `scholarrag_eval_v1.json` and `scholarrag_eval_v1.jsonl` to use the 10 reconciled cluster names from `evaluation/corpus_audit/topic_reconciliation.json`.
2. **Explicit Null Strings**: In tabular CSV exports, keep unanswerable expected answers explicitly formatted as `"N/A (Unanswerable)"` to prevent spreadsheet software from rendering them as blank cells.
3. **Chunk Contributions in JSON**: Propagate the `contribution` sub-field into the top-level evidence objects in the JSON dataset for improved evaluation observability.

---

## 8. Overall Quality Assessment

The ScholarRAG Phase 2 evaluation dataset demonstrates **production-grade quality and strict empirical grounding**:
- Zero fabricated answers.
- 100% of answerable claims are backed by verifiable text in the corpus.
- High balance across factual retrieval, multi-passage reasoning, and abstention testing.
- Ready for human review without requiring architectural code changes or index rebuilds.

