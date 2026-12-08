# ScholarRAG — High-Priority Bug Triage & Reliability Audit

> **Status:** Read-Only Bug Triage Complete — Zero Changes Implemented  
> **Evaluation Phase:** Phase 5B Readiness  
> **Source Evidence:** Phase 4D.2 Full Generation Benchmark, Phase 5A / 5A.1 Forensic Audits

---

## 1. Triage Summary Matrix

| Issue ID | Severity | Category | Description | Primary Affected QIDs | Resolution Feasibility |
| :--- | :---: | :--- | :--- | :---: | :---: |
| **`BUG-P0-1`** | **P0** | Citation Integrity | Document-Index Citation Swaps (`Doc X` mismatch) | `F002`, `M010` | High (Post-processing remapping) |
| **`BUG-P0-2`** | **P0** | Reliability / Abstention | False Negative Abstention on Unanswerable (Under-Abstention) | `U016` | Medium (Prompt hardening / rule check) |
| **`BUG-P1-1`** | **P1** | Completeness / Utility | High Unwarranted Abstention on Multi-Chunk (Over-Abstention) | `M001`, `M003`, `M007`, `M011`, `M016` | Medium (Chain-of-thought scratchpad) |
| **`BUG-P1-2`** | **P1** | Answer Quality | Incomplete Multi-Chunk Synthesis Grounding | `M002`, `M013` | Medium (Sub-question decomposition) |
| **`BUG-P1-3`** | **P1** | Citation Syntax | Model Token Transcription Typo / Prefix Stutter in IDs | `F020`, `M008` | High (Fuzzy regex repair) |
| **`BUG-P2-1`** | **P2** | Latency | Local CPU Generation Latency (~12.4s per query) | All answered queries | Documented Architecture Bound |
| **`BUG-P2-2`** | **P2** | Context Window | Context Budget Truncation (Omitting tail chunks at 4096 tokens) | `M010` | Documented Architecture Bound |
| **`BUG-P2-3`** | **P2** | Corpus Scope | Pilot Research Scale (30 Papers / 1,924 Chunks) | System-wide | Transparent Scope Documentation |

---

## 2. P0 — Must Fix (Issues that Compromise the Demo or Semantic Integrity)

### `BUG-P0-1`: Document-Index Citation Swaps
- **Description:** The generation model extracts and reproduces the exact canonical chunk ID hash correctly, but prefixes it with an incorrect document ordinal index (`Doc X`).
- **Evidence:**
  - `F002`: Emitted `[Doc 6 | ID: 2611.14413#c0_4fc8292d24f5a312]`. The chunk was actually present at `Doc 7`.
  - `M010`: Emitted `[Doc 3 | ID: 2611.14459#c14_aef2e75c65f8ed2e]` (actual position was `Doc 5`), and `[Doc 1 | ID: 2611.14421#c4_e4fd44873ce94cda]` (actual position was `Doc 2`).
- **Impact:** In an interactive portfolio demo, clicking the `[Doc 1]` badge would navigate to the wrong document passage, giving the appearance of severe hallucination or pipeline failure despite the chunk ID hash being genuinely grounded.
- **Recommended Action (Post-Phase 5):**
  - Implement an automated citation post-processor: When `[Doc X | ID: <canonical_id>]` is parsed, look up `<canonical_id>` directly in `included_chunk_ids` and rewrite `Doc X` to the true index `Doc Y` before rendering to the user or validator.

### `BUG-P0-2`: Under-Abstention on Unanswerable Question
- **Description:** Model generated a speculative answer and an invalid citation on a genuinely unanswerable question instead of returning `INSUFFICIENT_EVIDENCE`.
- **Evidence:**
  - `U016`: The benchmark asks for TabPFN fine-tuning hyperparameters (learning rate and weight decay) on impact sensitivity data. Paper `2611.14462` applies TabPFN strictly zero-shot, so training hyperparameters do not exist in the corpus. Rather than abstaining, the model emitted an answer with a malformed citation `[Doc 5 | ID: c25_aecfbec8d72cba81]`.
- **Impact:** Violates the core reliability promise of ScholarRAG by generating ungrounded claims when confronted with missing data.
- **Recommended Action (Post-Phase 5):**
  - Inject negative constraint instructions into the system prompt: *"If a question asks for specific quantitative hyperparameters, values, or code settings and the context only mentions zero-shot evaluation without stating these values, you MUST abstain with INSUFFICIENT_EVIDENCE."*

---

## 3. P1 — Should Fix (Issues Affecting Quality or Citation Precision)

### `BUG-P1-1`: Excessive Abstention Bias on Multi-Chunk Synthesis
- **Description:** The generator displays an over-conservative abstention profile on complex multi-hop queries, abstaining on 45.0% (9/20) of multi-chunk questions even when relevant chunks are present in context.
- **Evidence:**
  - In `M001` and `M003`, both required gold chunks were retrieved in the top-10 context, but the model responded with `INSUFFICIENT_EVIDENCE`.
  - In single-hop factual questions `F006` and `F008`, gold chunks were retrieved at ranks 2 and 3, yet the model refused to answer.
- **Impact:** Reduces effective answer recall; the system refuses to answer questions that a human researcher could easily synthesize from the provided context.
- **Recommended Action (Post-Phase 5):**
  - Introduce structured multi-hop reasoning prompts (e.g. asking the model to first list relevant facts extracted from Doc A and Doc B before concluding whether evidence is sufficient to synthesize an answer).

### `BUG-P1-2`: Incomplete Multi-Chunk Synthesis
- **Description:** When the model does answer a multi-chunk question, it sometimes only answers one clause and cites only one chunk, ignoring the second half of the query.
- **Evidence:**
  - `M002`: Question asks for (1) how LoRA achieves efficiency and (2) how authors experimentally test margin predictions beyond linear approximations. The model answered the LoRA definition and cited `2611.14397#c1`, but completely omitted the experimental transfer discussion from `2611.14397#c19`.
- **Impact:** Answer completeness suffers; multi-hop questions are answered superficially.
- **Recommended Action (Post-Phase 5):**
  - Prompt the model to verify that all conjunctions and comparative clauses in the prompt are addressed and cited.

### `BUG-P1-3`: Token Transcription Stutters in Citation Identifiers
- **Description:** Minor generative token repetitions or character drops corrupt the canonical chunk ID format.
- **Evidence:**
  - `F020`: The model emitted `2611.14492#c1_2611.14492#c1_efeb3520ad98d546` (doubled prefix).
  - `M008`: The model emitted `261.14401#c30_ec3ed89ae150a1c8` (dropped a `1` in `2611`).
- **Impact:** The citations fail strict Level 1 regex validation even though the underlying source chunk is verified and relevant.
- **Recommended Action (Post-Phase 5):**
  - Implement a fallback Levenshtein / fuzzy string matcher in the citation validator that matches corrupted IDs back to context chunk IDs when distance $\le 2$.

---

## 4. P2 — Acceptable Limitations (Transparently Documented)

### `BUG-P2-1`: Local CPU Generation Latency (~12.4s)
- **Status:** Architectural and deployment boundary.
- **Justification:** ScholarRAG is designed to run locally on commodity hardware without external cloud costs or proprietary API dependencies. A 12.4s latency for 3B parameter generation on CPU is normal and acceptable for research workflows.
- **Portfolio Documentation:** Highlight this as an intentional offline-first, privacy-preserving design choice.

### `BUG-P2-2`: Context Budget Truncation
- **Status:** Hardware/memory boundary.
- **Justification:** To avoid out-of-memory errors on 8GB/16GB consumer laptops, context is strictly capped at 4096 tokens, allowing 6 to 10 chunks to be passed.
- **Portfolio Documentation:** Transparently document the context budgeting algorithm in the architectural diagram.

### `BUG-P2-3`: Pilot Research Corpus Scope (30 Papers)
- **Status:** Evaluation methodology boundary.
- **Justification:** Developing gold-standard multi-hop annotations and verified unanswerable distractors across 30 full papers (430 pages, 1,924 chunks) provides vastly superior scientific rigor compared to an unverified, noisy crawl of 5,000 papers with zero ground truth.
- **Portfolio Documentation:** Emphasize the curated, frozen benchmark methodology (`scholarrag_eval_v1`) as a core engineering strength.

