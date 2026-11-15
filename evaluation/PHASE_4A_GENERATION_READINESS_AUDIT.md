# ScholarRAG — Phase 4A: LLM Generation, Grounding & Evaluation Readiness Audit

**Date:** November 14, 2026  
**Status:** Completed (Strict Read-Only Audit)  
**Target Next Phase:** Phase 4B (LLM Generation Implementation & Evaluation)  
**Model Under Audit:** `qwen2.5:3b` via Ollama local daemon  
**Benchmark Release:** `scholarrag_eval_v1_frozen` (75 questions: 30 single-hop factual, 20 multi-chunk synthesis, 25 unanswerable)  

---

## 1. Executive Summary

Phase 4A is a strict, read-only technical audit of ScholarRAG's existing generation architecture, prompt engineering pipeline, citation extraction mechanisms, and hardware/model readiness.

### Key Audit Findings:
1. **Disconnected Pipeline Components**:
   - The existing generation module (`generation/answer_generator.py`) is hard-coded to use the obsolete Phase 1 `DenseRetriever` with fixed top-k=5.
   - It is completely decoupled from the Phase 3 winning architecture (**Fixed Top-10 Hybrid RRF**) and does not support the optional Cross-Encoder confidence gate established in Phase 3E.
2. **Missing Chunk Identifiers in Context Assembly**:
   - In `BaselineAnswerGenerator.build_context_prompt()`, context blocks are labeled with paper titles, arXiv IDs, and sections, but **omit the canonical `chunk_id`**.
   - As a result, the model cannot produce granular, traceable chunk-level citations (e.g., `[2611.14401#c6_98666597214d3709]` or `[Chunk 1]`), making fine-grained grounding verification impossible.
3. **Superficial Citation Extraction**:
   - The existing `extract_citations()` method performs simple substring matching on `arxiv_id` and paper `title`.
   - It fails to distinguish between the three critical levels of citation correctness:
     - **Level 1 (Existence):** Does the citation reference an actual retrieved chunk?
     - **Level 2 (Relevance):** Does the cited chunk discuss the topic of the claim?
     - **Level 3 (Entailment / Support):** Does the cited passage explicitly support and prove the factual claim made by the LLM?
4. **Context Window & Ollama Configuration Vulnerability**:
   - In `configs/settings.yaml` and `generation/ollama_provider.py`, generation requests do not set Ollama's `num_ctx` parameter.
   - Ollama defaults to `num_ctx = 2048` tokens. In Phase 3D/3E, 10 retrieved chunks average ~3,200 tokens. Without explicitly configuring `num_ctx >= 4096`, **Ollama will silently truncate context passages**, losing multi-chunk evidence.
5. **Hardware & Model Readiness**:
   - Ollama is verified to be installed on PATH (`C:\Users\AYUSH\AppData\Local\Programs\Ollama\ollama.EXE`).
   - The local Ollama daemon is running and reachable at `http://localhost:11434`.
   - The target model **`qwen2.5:3b` (1.80 GB)** is **already downloaded and locally available**.
   - The host machine has 6 physical / 12 logical CPU cores and 15.33 GB RAM, sufficient for local 3B model execution.

---

## 2. Existing Generation Architecture Trace

The current end-to-end question-answering path proceeds as follows:

```mermaid
flowchart TD
    Query["User Query"] --> Bag["BaselineAnswerGenerator.answer_question()"]
    Bag --> Ret["DenseRetriever.retrieve(query, top_k=5) [HARD-CODED DENSE]"]
    Ret --> PromptBuild["build_context_prompt() [Paper-level headers, NO chunk_ids]"]
    PromptBuild --> Ollama["OllamaProvider.generate() [POST http://localhost:11434/api/generate]"]
    Ollama --> RawResp["LLMResponse (Free-form string, temperature=0.1, max_tokens=512)"]
    RawResp --> CiteExtract["extract_citations() [Substrings of arXiv ID or Title in text]"]
    CiteExtract --> Output["GeneratedAnswer(question, answer, retrieved_chunks, citations, latencies)"]
```

### Trace Walkthrough:
1. **Entrypoint**: `BaselineAnswerGenerator.answer_question(question, top_k=5)`.
2. **Retrieval Call**: Calls `self.retriever.retrieve(question, top_k=k)`. Default is `DenseRetriever()`. It does **not** call `HybridRetriever`.
3. **Context Construction**: Formats context into a monolithic text block with headers like:
   `[Document {i}] arXiv:{chunk.arxiv_id} | Title: {chunk.title} | Section: {chunk.section} | Pages {chunk.page_start}-{chunk.page_end}`
   The canonical `chunk_id` is discarded.
4. **Prompting**: Combines system prompt (`SYSTEM_PROMPT`) and user context into a single prompt.
5. **LLM Invocation**: Dispatches HTTP POST to `http://localhost:11434/api/generate` with `stream: False`, `options: {"temperature": 0.1, "num_predict": 512}`.
6. **Citation Matching**: Loops over retrieved chunks and checks `if chunk.arxiv_id in answer_text or chunk.title.lower() in answer_text.lower():`.
7. **Return**: Returns `GeneratedAnswer` pydantic model.

---

## 3. File-by-File Implementation Inventory

| File Path | Primary Class / Functions | Current Status | Deficiencies / Required Phase 4 Enhancements |
|---|---|---|---|
| `generation/llm_interface.py` | `LLMInterface`, `LLMMessage`, `LLMResponse` | Implemented | Clean provider abstraction. Needs additional metadata in `LLMResponse` for prompt token count and eval metrics. |
| `generation/ollama_provider.py` | `OllamaProvider(LLMInterface)` | Implemented | Working. Missing explicit `num_ctx` in `options` (causes 2048 token truncation). Missing structured JSON mode option. |
| `generation/answer_generator.py` | `BaselineAnswerGenerator`, `GeneratedAnswer` | Basic Baseline | Tied to `DenseRetriever`. Missing `chunk_id` in context. Naive substring citation extraction. No refusal classification. |
| `generation/__init__.py` | Module exports | Implemented | Exports `BaselineAnswerGenerator`, `GeneratedAnswer`, `LLMInterface`, `OllamaProvider`. |
| `configs/settings.yaml` | `llm` config block | Implemented | Sets `base_url`, `model: "qwen2.5:3b"`, `temperature: 0.1`, `max_tokens: 512`. Missing `context_window` setting. |
| `configs/config.py` | `LLMConfig` pydantic model | Implemented | Maps YAML settings. Needs `context_window` (default 4096 or 8192). |
| `scripts/query.py` | CLI query runner | Implemented | Demonstrates end-to-end querying; uses `BaselineAnswerGenerator(top_k=5)`. |
| `tests/test_answer_generator.py` | Mock unit tests | Implemented | 4 tests passing against dummy chunks. Tests substring citation matching. |

---

## 4. Prompt and Context Construction Audit

### 4.1 Existing System Prompt Analysis
The current system prompt in `generation/answer_generator.py` (lines 15–24):
```text
You are a rigorous, academic research assistant for machine learning literature.
Your task is to answer the user's question based EXCLUSIVELY on the provided research paper contexts.

Strict Instructions:
1. Answer ONLY using information explicitly stated in the context.
2. If the context does not contain sufficient evidence to answer the question, state: "Based on the retrieved papers, there is insufficient evidence to answer this question."
3. Never invent, extrapolate, or hallucinate facts, numbers, equations, or citations.
4. Distinguish between direct evidence ("The authors report that...") and logical inference.
5. Every claim must cite its source in brackets using the paper title or arXiv ID and section (e.g., [Title, arXiv:XXXX.XXXX, Section]).
6. Do NOT invent or mention citations from outside the provided context.
```

### Prompt Deficiencies:
1. **Instruction 5 is Unrealistic for Small LLMs**: Asking a 3B model to cite `[Title, arXiv:XXXX.XXXX, Section]` causes high token overhead, frequent syntax truncation, and hallucinations of long titles. It is far more reliable to label context chunks with explicit numeric tags (e.g., `[Doc 1]`, `[Doc 2]`) or short IDs (e.g., `[Chunk 1: 2611.14401#c6]`) and require citations as bracketed indices `[1]`, `[2]`.
2. **No Multi-Chunk Synthesis Guidance**: The prompt contains zero instructions on combining multiple pieces of evidence, identifying contradictions, or synthesizing distributed steps.
3. **No Unanswerable Rejection Structure**: If the query is unanswerable, Instruction 2 instructs the model to produce a specific text phrase. However, small LLMs frequently prefix or suffix this phrase with speculative commentary. The prompt must instruct the model to output a strict, standardized refusal sentence when evidence is absent.
4. **Token Budget & Context Overflow**:
   - `build_context_prompt()` does not compute token length before passing text to the LLM.
   - 10 chunks from Hybrid RRF average 3,200 tokens. With system prompt and query, total prompt length is ~3,500 tokens.
   - Because Ollama's default context window is 2,048 tokens, **the bottom 4 to 6 chunks are silently truncated by Ollama**, completely destroying multi-chunk synthesis retrieval!

---

## 5. Citation and Grounding Audit

### 5.1 Existing Citation Extraction Logic
```python
def extract_citations(self, answer_text: str, chunks: List[RetrievedChunk]) -> List[Dict[str, str]]:
    citations = []
    seen_ids = set()
    for chunk in chunks:
        if chunk.arxiv_id not in seen_ids:
            if chunk.arxiv_id in answer_text or chunk.title.lower() in answer_text.lower():
                citations.append({
                    "arxiv_id": chunk.arxiv_id,
                    "title": chunk.title,
                    "section": chunk.section,
                    "similarity_score": str(chunk.similarity_score)
                })
                seen_ids.add(chunk.arxiv_id)
    return citations
```

### Critical Flaws in Existing Citation System:
1. **Paper-Level Rather than Chunk-Level**: If an answer mentions `2611.14401`, all retrieved chunks from that paper receive a positive citation match, even if the answer cited the wrong section or a hallucinated claim.
2. **False Citation Attribution**: If an answer mentions "We evaluate against TabPFN", the extractor matches paper `2611.14462` regardless of whether the claim was supported by chunk `c33` or chunk `c4`.
3. **No Sentence-to-Citation Alignment**: The method does not associate citations with specific factual claims in the answer text.
4. **Three Levels of Citation Correctness (Mandatory for Phase 4)**:
   - **Level 1 — Reference Existence (Deterministic):** Does the citation marker `[i]` or chunk ID correspond to an actual chunk in the retrieved context pool?
   - **Level 2 — Relevance (Deterministic / Lexical):** Does the cited chunk share overlapping named entities, numerical values, or technical terms with the sentence making the citation?
   - **Level 3 — Factual Entailment (Semantic / NLI / LLM Judge):** Does the cited chunk strictly entail and prove the claim made in the sentence?
   - *Current Implementation covers none of these three levels rigorously.*

---

## 6. Unanswerable-Question Handling Audit

Phase 3E demonstrated that **retrieval scores alone cannot prevent hallucinations**:
- The Cross-Encoder threshold accepted 4 unanswerable questions (`U016`, `U021`, `U015`, `U018`) with logits up to $+4.22$.
- In each case, the paper discusses the domain in depth, but omits the exact requested parameter (e.g. TabPFN learning rate in `U016`, Claude prompt in `U015`).

### Vulnerability of Current Generation Code:
1. If topically related chunks are passed into `BaselineAnswerGenerator`, a generative model like Qwen 2.5 3B will naturally attempt to answer using whatever related information is in the context or fallback to pre-trained weights.
2. The current prompt does not enforce an entity presence check: if the query asks for "numerical learning rate", the model must verify that an actual numerical value for learning rate exists in the context before answering.
3. There is no automated classifier or regex that parses whether the model's output constitutes an **Abstention / Refusal** versus an **Attempted Answer**.

---

## 7. Model and Hardware Readiness

We audited the local runtime environment:

### 7.1 Ollama & Model Status
- **Ollama CLI Binary:** Located at `C:\Users\AYUSH\AppData\Local\Programs\Ollama\ollama.EXE` (verified on PATH).
- **Daemon Connectivity:** `http://localhost:11434/api/tags` responds with HTTP 200.
- **Available Models:**
  - `qwen2.5:3b` (Size: 1.80 GB, 3.09B parameters, Q4_K_M quantization).
- **Availability Verdict:** **READY**. No downloads or installations are required.

### 7.2 Host Hardware Constraints
- **Processor:** 6 physical cores / 12 logical threads.
- **System Memory:** 15.33 GB total RAM (~2.0 GB currently free, 87% utilization).
- **Inference Suitability:** Qwen 2.5 3B requires ~2.0 GB RAM for weights and KV cache. It runs comfortably on CPU at approximately 15–25 tokens/second.
- **Required Configuration Prerequisite:** To avoid context clipping, Ollama requests must pass `"options": {"num_ctx": 4096}` (or 8192) in the request payload.

---

## 8. Proposed Phase 4 Implementation Architecture

Phase 4 should introduce a clean, modular architecture that leaves existing Phase 3 code untouched:

```mermaid
flowchart TD
    UserQuery["Query"] --> Retriever["HybridRetriever (Top-10 Chunks)"]
    Retriever --> CtxFormatter["GroundingContextFormatter"]
    
    subgraph ContextAssembly ["Context Assembly (Token Budget Protected)"]
        CtxFormatter --> TagChunks["Tag Chunks: [Doc 1: cid], [Doc 2: cid]"]
        TagChunks --> TokenBudget["Clip to Token Budget (num_ctx = 4096)"]
    end
    
    TokenBudget --> GenPrompt["GroundingPromptBuilder (Strict Citation Rules)"]
    GenPrompt --> OllamaClient["OllamaProvider (qwen2.5:3b, num_ctx=4096, temp=0.1)"]
    OllamaClient --> RawGen["Generated Answer Text"]
    
    subgraph PostGenerationValidation ["Citation & Grounding Verification"]
        RawGen --> RefusalDetector["Refusal & Abstention Classifier"]
        RawGen --> CitationParser["Citation Parser (Extracts [Doc i] / chunk mappings)"]
        CitationParser --> DetValidator["Deterministic Level-1/2 Validator (Existence & Overlap)"]
        DetValidator --> FactChecker["Faithfulness & Grounding Scorer"]
    end
    
    FactChecker --> FinalOutput["GroundedAnswerRecord"]
```

### Key Architectural Improvements for Phase 4:
1. **`GroundingContextFormatter`**:
   - Formats each chunk with explicit index and chunk ID:
     `[Document 1 | ID: 2611.14401#c6_98666597214d3709 | Section: Methodology]`
   - Enforces token budgeting with accurate tokenizer counts, ensuring context fits within `num_ctx = 4096`.
2. **`GroundingPromptBuilder`**:
   - Requires inline citations in square brackets immediately following each claim: e.g. `"The boundary layer is defined as the lowest 100 hPa [1]."`
   - Instructs the model to output a canonical refusal string when evidence is missing:
     `"INSUFFICIENT_EVIDENCE: The provided context does not contain supporting evidence to answer this question."`
3. **`CitationVerifier`**:
   - **Level 1 (Existence):** Verifies that cited indices `[i]` exist in the retrieved pool.
   - **Level 2 (Lexical Alignment):** Computes token overlap between the citing sentence and the cited chunk.
   - **Level 3 (Faithfulness):** Measures whether claims contradict or extrapolate beyond context passages.
4. **`AbstentionDetector`**:
   - Detects canonical refusal markers and semantic abstentions deterministically.

---

## 9. Phase 4 Evaluation Methodology

The Phase 4 evaluation will be conducted against the **75 frozen benchmark questions** across two controlled retrieval configurations:

### Controlled Retrieval Baselines:
1. **Configuration 1 (Production Default):** **Hybrid RRF (Top-10)** + LLM Generation.
2. **Configuration 2 (Safety Guard Tier):** **Hybrid RRF (Top-10) + Cross-Encoder Reranking** + LLM Generation.
*(Note: As mandated, the cross-encoder threshold will NOT be used as an automatic refusal rule; rather, the full retrieved context is provided to the LLM to evaluate the generator's intrinsic ability to detect unanswerability).*

### Core Evaluation Metrics:

#### 1. Answer Correctness & Faithfulness
- **Factual Single-Hop Accuracy:** Macro-averaged correctness against gold answers for `F001`–`F030`.
- **Multi-Chunk Synthesis Completeness:** Macro-averaged coverage of multi-part evidence for `M001`–`M020`.
- **Context Faithfulness Rate:** Fraction of generated claims that are supported by retrieved context (anti-hallucination metric).

#### 2. Citation Quality
- **Citation Precision:** Fraction of generated citations that reference valid, relevant retrieved chunks.
- **Citation Recall / Coverage:** Fraction of factual claims in the answer that have at least one supporting citation.
- **Hallucinated Citation Rate:** Fraction of citations referencing non-existent chunks or outside papers.

#### 3. Abstention & Reliability
- **Unanswerable Rejection Rate (TRR):** Fraction of unanswerable questions (`U001`–`U025`) where the model correctly abstains.
- **False Rejection Rate (FRR):** Fraction of answerable questions (`F001`–`F030`, `M001`–`M020`) where the model incorrectly abstains.
- **Balanced Accuracy:** $\frac{\text{TAR} + \text{TRR}}{2}$.
- **Selective Risk:** Fraction of non-abstained answers that are actually unanswerable.

#### 4. Latency & Resource Utilization
- **Retrieval Latency (P50/Mean)**.
- **Generation Latency (P50/Mean, tokens/second)**.
- **End-to-End Latency**.
- **Peak Memory RSS**.

---

## 10. Risks and Limitations

1. **Small Model Parameter Scale (3B)**:
   - Qwen 2.5 3B is highly capable for its size, but smaller LLMs have lower instruction-following fidelity than 70B+ models when handling complex bracketed citations.
   - Prompts must be concise, unambiguous, and formatted with clear examples.
2. **Context Window Contention**:
   - Passing 10 full chunks (~3,200 tokens) leaves ~800 tokens for generation within a 4,096-token window. Setting `num_ctx: 4096` in Ollama is strictly mandatory.
3. **CPU Generation Latency**:
   - Generating 150–250 tokens per answer on CPU at ~20 tokens/second takes 8–15 seconds per question.
   - Evaluating all 75 questions will take approximately 12–18 minutes of wall-clock time.
4. **Citation Support vs. Entailment**:
   - Deterministic Level-1 and Level-2 checks verify citation existence and keyword overlap, but full Level-3 entailment requires NLI classification or careful rubric matching.

---

## 11. Recommended Implementation Sequence for Phase 4

```mermaid
graph LR
    P4A["Phase 4A: Audit (Complete)"] --> P4B["Phase 4B: Grounded Generator Implementation"]
    P4B --> P4C["Phase 4C: Citation & Grounding Validator"]
    P4C --> P4D["Phase 4D: End-to-End Benchmark Evaluation"]
    P4D --> P4E["Phase 4E: Final Grounding Report & Delivery"]
```

1. **Phase 4B**: Implement `GroundedAnswerGenerator` supporting `HybridRetriever` (top-k=10), chunk ID tagging, Ollama `num_ctx: 4096`, and strict bracketed citation prompts.
2. **Phase 4C**: Implement deterministic `CitationValidator` (Level 1 existence, Level 2 overlap, refusal parser) and unit tests.
3. **Phase 4D**: Execute end-to-end evaluation across the 75 frozen benchmark questions comparing Hybrid RRF vs Hybrid RRF + Cross-Encoder.
4. **Phase 4E**: Compile the comprehensive Phase 4 Evaluation Report and per-question answer ledger.

---

## 12. Files to be Modified or Created in Later Phases

- **Files to Create:**
  - `generation/grounded_generator.py` (New grounded generator supporting Hybrid RRF and chunk tags).
  - `generation/citation_validator.py` (Deterministic Level-1/2 citation verification).
  - `scripts/evaluate_generation.py` (Evaluation runner for Phase 4D).
  - `tests/test_grounded_generator.py` (Unit tests for grounding, citation parsing, and context window).
- **Files to Modify (Minor Config Updates):**
  - `configs/settings.yaml` (Add `context_window: 4096` to `llm` block).
  - `configs/config.py` (Add `context_window` field to `LLMConfig`).
- **Files Preserved Strictly Unchanged:**
  - `evaluation/dataset/scholarrag_eval_v1.json` (Frozen benchmark).
  - `evaluation/results/*` (Phase 3A–3E results).
  - Persistent Qdrant index `scholar_papers`.

