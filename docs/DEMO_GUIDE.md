# ScholarRAG — CLI Demonstration Guide

This guide provides reproducible, step-by-step instructions for demonstrating the ScholarRAG command-line interface (CLI) to recruiters, hiring managers, and ML/AI interviewers.

ScholarRAG answers questions over a corpus of 30 machine learning and NLP research papers (1,924 chunks) using:
- **Hybrid Retrieval**: Dense vector search (BGE-Small-EN-v1.5) combined with Sparse lexical search (BM25) via Reciprocal Rank Fusion (RRF, $k=60$).
- **Optional Reranking**: Cross-Encoder (`ms-marco-MiniLM-L-6-v2`).
- **Grounded Answer Generation**: Local 3B LLM (`qwen2.5:3b` via Ollama) with strict inline academic citations (`[Doc i | ID: chunk_id]`) and canonical refusal (`INSUFFICIENT_EVIDENCE`).
- **Deterministic Citation Audit & Display Reconciliation**: Multi-level citation validation and display-layer index reconciliation.

---

## 1. Prerequisites & Environment Activation

Ensure your environment satisfies the following prerequisites:

- **Python**: 3.11+
- **Conda Environment**: `scholar-rag`
- **Ollama**: Running locally with the `qwen2.5:3b` model downloaded.
- **Storage / Vector Database**: Local Qdrant instance and BM25 index built in `storage/`.

### Activation Steps

```bash
# 1. Activate the project environment
conda activate scholar-rag

# 2. Confirm Ollama is running and has the required 3B model
ollama list
# Expected output should include: qwen2.5:3b

# If not running, start Ollama in another terminal:
ollama serve

# 3. Confirm indexed storage assets exist
# storage/qdrant/ (vector store)
# storage/bm25/bm25_corpus.pkl (sparse index)
```

*(Note: If setting up on a fresh machine without pre-built indexes, run `python main.py ingest --pilot` followed by `python main.py index` to build both indices from the 30 papers.)*

---

## 2. CLI Invocation Syntax

The application provides two equivalent CLI entry points:

```bash
# Direct query script
python scripts/query.py -q "<RESEARCH QUESTION>" [OPTIONS]

# Or via main entry point
python main.py query -q "<RESEARCH QUESTION>" [OPTIONS]
```

### CLI Arguments

| Argument | Flag | Default | Description |
| :--- | :--- | :--- | :--- |
| `--question` | `-q` | *Required* | Research question to answer from the indexed papers |
| `--top-k` | `-k` | `10` | Number of context chunks retrieved for prompt budget |
| `--rerank` | | `False` | Enable Cross-Encoder reranker (`ms-marco-MiniLM-L-6-v2`) |
| `--max-tokens` | | `3200` | Context token ceiling (conservatively calculated) |
| `--no-evidence` | | `False` | Omit passage text previews from terminal output |
| `--json` | | `False` | Output machine-readable JSON record for programmatic evaluation |

---

## 3. Four Core Demonstration Scenarios

To demonstrate the system's capabilities effectively during an interview, use these four verified questions from the frozen benchmark (`evaluation/dataset/scholarrag_eval_v1.json`).

### Scenario 1: Single-Hop Grounded Question (`F001`)

Demonstrates factual hybrid retrieval, token budgeting, grounded generation, and valid Level 1 citation alignment.

```bash
python scripts/query.py -q "What is Low-Rank Adaptation (LoRA) and what efficiency benefits does it offer for large neural networks?"
```

#### What the Interviewer Should Observe:
1. **Header & Query**: Displays system architecture, model, and the input question.
2. **Retrieval Summary**: Reports 10 candidate chunks retrieved via Dense + BM25 RRF fusion, with estimated tokens (~1,200 / 3,200) and sub-second retrieval latency (~0.05s).
3. **Generated Answer**: Model generates a coherent academic explanation citing the LoRA paper (`2611.14397#c1_be58ee527444f3a2`).
4. **Citation Audit**: Validates citation against retrieved context; reports `VALID_ALIGNED` with 100% precision.
5. **Evidence Inspection**: Shows Doc 1 passage excerpt with exact canonical chunk ID, paper title, and section.

---

### Scenario 2: Multi-Chunk Synthesis Question (`M004`)

Demonstrates multi-passage reasoning and evidence integration across different sections of a research paper.

```bash
python scripts/query.py -q "What computational problem does high-resolution VQA create for vision-language models, and what dual approach does C2-Routing use to reduce inference FLOPs?"
```

#### What the Interviewer Should Observe:
1. **Multi-Chunk Evidence**: Retrieves complementary passages discussing the computational bottleneck of visual tokens in VLMs alongside the dual cropping vs. compression strategy of C2-Routing.
2. **Grounded Synthesis**: Generates a unified response integrating evidence across 3 distinct passages:
   - `[Doc 2 | ID: 2611.14469#c2_fb8ba9e890909cb4]` (VQA FLOP bottleneck)
   - `[Doc 1 | ID: 2611.14469#c1_16dcfe75b087c8be]` (Cropping vs compression trade-off)
   - `[Doc 4 | ID: 2611.14469#c15_8407371ba7525203]` (Quantitative efficiency gains: 36.5% FLOP reduction)
3. **Multi-Citation Validation**: Confirms all emitted citation tags match distinct passages present in context.

---

### Scenario 3: Unanswerable Query & Strict Abstention (`U001`)

Demonstrates hallucination mitigation and canonical refusal behavior when the context lacks sufficient evidence.

```bash
python scripts/query.py -q "What SRAM tiling optimizations does FlashAttention-3 implement to maximize tensor core utilization on Hopper GPUs?"
```

#### What the Interviewer Should Observe:
1. **Retrieval Execution**: Hybrid retrieval searches the corpus for FlashAttention/SRAM concepts.
2. **Abstention Decision**: Recognizing that the indexed corpus does not contain the specific FlashAttention-3 technical details, the model does not hallucinate facts. Instead, it outputs:
   ```
   INSUFFICIENT_EVIDENCE
   ```
3. **CLI Handling**: The CLI displays a dedicated `[ABSTENTION NOTICE]` indicating refusal. Citation validation is cleanly bypassed (`Query abstained: No citations evaluated or expected`).

---

### Scenario 4: Evidence Inspection & Index-Swap Reconciliation (`F002`)

Demonstrates the deterministic display-layer reconciler resolving model index swaps transparently.

```bash
python scripts/query.py -q "How does speculative decoding accelerate LLM inference during generation?"
```

#### What the Interviewer Should Observe:
1. **Index Swap Detection**: The 3B model correctly identifies the canonical chunk ID for Real loss (`2611.14413#c0_4fc8292d24f5a312`), but emits `[Doc 6]` when the chunk was positioned at `Doc 7` in the prompt context.
2. **Transparent Display Reconciliation**: Rather than silently misattributing evidence or failing silently, the CLI reports:
   ```
   [Doc 7 (cited as Doc 6) | ID: 2611.14413#c0_4fc8292d24f5a312]
   Status:     RECONCILED_SWAP
   Audit Note: Index swap resolved: Model cited Doc 6, but canonical chunk ID '2611.14413#c0_4fc8292d24f5a312' is located at Context Doc 7.
   ```
3. **Audit Integrity**: The raw emitted text is preserved while the display clarifies the true supporting context document for the interviewer.

---

## 4. Expected Performance & System Latency

| Pipeline Stage | Typical Latency (CPU) | Typical Latency (GPU / Apple Silicon) |
| :--- | :--- | :--- |
| **Dense Search (BGE-Small)** | 0.030 – 0.070 s | 0.010 – 0.020 s |
| **BM25 Sparse Search** | 0.008 – 0.015 s | 0.008 – 0.015 s |
| **Reciprocal Rank Fusion** | < 0.005 s | < 0.005 s |
| **Cross-Encoder Rerank (optional)**| 0.150 – 0.350 s | 0.030 – 0.060 s |
| **Local LLM Generation (Qwen 2.5 3B)**| 15.0 – 35.0 s (Answerable) / 0.3 – 1.0 s (Abstained)| 2.0 – 5.0 s |
| **Total Query Latency** | 16.0 – 36.0 s | 2.5 – 6.0 s |

> **Interviewer Note on Local CPU Execution**:
> In local CPU development environments, 3B LLM inference generates ~5–12 tokens/sec. Allow 15–30 seconds for complete answers, or demonstrate abstention (`U001`) which terminates in under 1 second.

---

## 5. Known Limitations & Technical Honesty

When discussing ScholarRAG with technical interviewers, highlight these genuine engineering trade-offs:

1. **Document-Index Transposition**: Small local models (3B parameters) occasionally swap document indices in multi-citation answers while retaining the correct canonical chunk hash. ScholarRAG handles this at the display layer via deterministic hash mapping rather than claiming the underlying model is flawless.
2. **Level 3 Semantic Entailment**: Level 1 (existence & ID matching) and Level 2 (lexical Jaccard overlap) are evaluated automatically. Level 3 (NLI semantic entailment) remains an active research direction and is honestly reported as `not_evaluated`.
3. **Context Window vs. Budget**: Context is budgeted at 3,200 tokens (4 chars/token heuristic). Top-10 chunks rarely exceed this budget, but the CLI monitors and reports any omitted passages.

