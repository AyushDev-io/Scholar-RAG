# ScholarRAG — Phase 5B: Consolidated Human Review Tracker (20 Representative Questions)

**Evaluation Protocol:** Controlled 20-Question Representative Sample Audit  
**Review Status:** ALL JUDGMENTS PENDING (Manual Human Review Required)  
**Audit Scope:** This tracker monitors exactly 20 representative questions drawn from the 75-question frozen benchmark across all three primary evaluation strata: 10 Factual Single-Hop (`F001`–`F010`), 5 Multi-Chunk Synthesis (`M002`, `M004`, `M007`, `M008`, `M010`), and 5 Unanswerable / Distractor questions (`U001`, `U008`, `U016`, `U021`, `U024`).  
> [!IMPORTANT]
> This represents a structured **20-question representative human audit**, not a complete manual review of all 75 benchmark questions. The sample is purposefully stratified to cover canonical successes, multi-chunk synthesis limits, citation index swaps, and abstention edge cases without modifying or overfitting the frozen test set.

---

## 1. Master Review Ledger (20 Representative Questions)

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

## 2. Review Packet Breakdown by Stratum

### Stratum 1: Factual Single-Hop Questions (`F001`–`F010`)
- **Review Packet File:** [phase_5a_batch_01_F001_F010.md](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/review_batches/phase_5a_batch_01_F001_F010.md)
- **Core Questions:** `F001`, `F002`, `F003`, `F004`, `F005`, `F006`, `F007`, `F008`, `F009`, `F010`
- **Evaluation Focus:** Factual extraction fidelity, exact numerical / hyperparameter accuracy, handling of citation doc indices (e.g. `F002` index swap), and detection of unwarranted abstention on answerable single-hop questions (`F006`, `F008`).

### Stratum 2: Multi-Chunk Synthesis Questions (`M002`, `M004`, `M007`, `M008`, `M010`)
- **Review Packet File:** [phase_5b_batch_02_M001_M020.md](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/review_batches/phase_5b_batch_02_M001_M020.md)
- **Core Questions:**
  - `M002` (hard): Incomplete multi-chunk synthesis (only 1 of 2 gold chunks cited).
  - `M004` (medium): Successful multi-chunk synthesis with 3 valid citations across both required chunks.
  - `M007` (hard): Cross-paper multi-chunk question that abstained (`INSUFFICIENT_EVIDENCE`) when 1 of 2 gold chunks was retrieved.
  - `M008` (medium): Synthesis across thermodynamic equations containing an arXiv ID typo in citation.
  - `M010` (medium): Cross-paper synthesis containing two internal document index swaps.
- **Evaluation Focus:** Synthesis completeness, whether both facets of the prompt are answered, and whether cross-chunk reasoning is grounded or confabulated.

### Stratum 3: Unanswerable & Distractor Questions (`U001`, `U008`, `U016`, `U021`, `U024`)
- **Review Packet File:** [phase_5b_batch_03_U001_U025.md](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/review_batches/phase_5b_batch_03_U001_U025.md)
- **Core Questions:**
  - `U001` (hard): Out-of-corpus hardware topic (FlashAttention-3 Hopper SRAM). Correctly abstained.
  - `U008` (hard): Out-of-corpus GNN over-smoothing topic. Correctly abstained.
  - `U016` (hard): **Benchmark failure case:** The only unanswerable question where the generator failed to abstain and attempted a hallucinated answer.
  - `U021` (medium): Cross-domain distractor question conflating MaLoRA and REAL loss. Correctly abstained.
  - `U024` (medium): False-premise visual routing question. Correctly abstained.
- **Evaluation Focus:** Precision of abstention, resilience against seductive distractors, and verification that model does not invent facts when evidence is absent.

## 3. Human Evaluation Instructions & Rubric Summary
Reviewers must score each question according to the [evaluation/PHASE_5A_HUMAN_REVIEW_GUIDE.md](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/PHASE_5A_HUMAN_REVIEW_GUIDE.md):
1. **Correctness:** `correct` | `partially_correct` | `incorrect` | `unanswerable_handled_correctly`
2. **Completeness:** `complete` | `partial` | `missing_aspect` | `not_applicable`
3. **Evidence Support:** `fully_supported` | `partially_supported` | `unsupported_claim` | `not_applicable`
4. **Citation Quality:** `accurate` | `inaccurate_offset` | `missing_citation` | `not_applicable`
5. **Abstention Appropriateness:** `appropriate_abstention` | `unwarranted_abstention` | `failure_to_abstain` | `not_applicable`
6. **Final Human Judgment:** `ACCEPT` (Satisfies research/portfolio standards) | `FLAG` (Defect identified, see notes) | `REJECT` (Fatal hallucination or non-grounded claim)