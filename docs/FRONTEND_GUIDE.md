# ScholarRAG — Streamlit Frontend Guide

This guide provides complete instructions for running, demonstrating, and troubleshooting the interactive Streamlit research assistant for ScholarRAG.

ScholarRAG provides a web interface designed for recruiters, hiring managers, and AI researchers to query 30 indexed ML papers (1,924 chunks) with full evidence inspection and citation auditing.

---

## 1. Prerequisites & Installation

### Environment Setup

Ensure the `scholar-rag` Conda environment is active and all dependencies are installed:

```bash
# 1. Activate the project environment
conda activate scholar-rag

# 2. Confirm Streamlit is installed (Streamlit 1.67+)
pip install -r requirements.txt
```

### Local Services

1. **Ollama Service & Model**:
   - Ollama must be running locally: `ollama serve`
   - Target model: `qwen2.5:3b` (`ollama pull qwen2.5:3b`)
2. **Qdrant Vector Database**:
   - Local on-disk Qdrant storage located at `storage/qdrant/` (1,924 chunks).
3. **BM25 Lexical Index**:
   - Built in memory directly from the local Qdrant collection at startup.

---

## 2. Launch Instructions

Launch the Streamlit frontend with a single command from the repository root:

```bash
streamlit run app.py
```

The web dashboard will automatically open in your default browser at:
`http://localhost:8501`

*(Optional custom port: `streamlit run app.py --server.port 8502`)*

---

## 3. Configuration & Sidebar Controls

The sidebar exposes real-time system settings that directly configure the underlying hybrid retrieval and generation engines:

| Parameter | Type | Default | Engineering Purpose |
| :--- | :--- | :--- | :--- |
| **Retrieved Passages (Top-K)** | Slider | `10` | Controls number of candidate chunks retrieved via Dense + BM25 Reciprocal Rank Fusion. |
| **Cross-Encoder Reranker** | Toggle | `Disabled` | When enabled, applies `cross-encoder/ms-marco-MiniLM-L-6-v2` cross-attention (+2,450ms CPU latency). |
| **Context Token Budget** | Slider | `3200` | Token budget ceiling allocated for retrieved evidence in the prompt context. |
| **Expand Top Evidence Cards** | Checkbox | `Enabled` | Automatically expands the top retrieved evidence cards for immediate inspection. |
| **Benchmark Example Queries** | Dropdown | `Select...` | Loads authentic frozen benchmark questions without auto-submitting. |

---

## 4. Main User Interface Features

The user interface follows a modern dark dashboard layout:

### A. Live System Status Bar
- **Header Badges**: Real-time non-blocking pings to Ollama (`http://localhost:11434/api/tags`) and Qdrant local storage.
- Displays green `🟢` when services and the `qwen2.5:3b` model are ready, and red `🔴` if a service is unreachable.

### B. Interactive RAG Pipeline Bar
- Visualizes the execution path: `User Query ➔ BGE Dense + BM25 ➔ RRF Fusion (k=60) ➔ Context Budgeting ➔ Qwen 2.5 3B ➔ Grounded Answer`.

### C. KPI Metrics Bar
Surfaces instant feedback upon query completion:
- **Retrieval Latency**: Millisecond-precision search latency (typically ~40–80 ms).
- **Generation Latency**: Model inference time on CPU (~15–35 s).
- **Total Latency**: End-to-end round trip time.
- **Context Budget**: Number of estimated tokens used against the 3,200 token ceiling.
- **Citation Precision**: Percentage of emitted citations that pass Level 1 verification.

### D. Multi-Tabbed Result Views
1. **📝 Answer & Citations**:
   - Full explanatory answer with inline academic citations `[Doc i | ID: chunk_id]`.
   - Dedicated `[ABSTENTION NOTICE]` if the model refuses due to insufficient evidence.
   - **Citation Audit Table**: Lists each citation, its raw emitted string, target context document, Level 1 status, and display-layer index reconciliation notes.
2. **📚 Evidence Explorer**:
   - Expandable cards for each retrieved passage displaying Document Index, Paper Title, arXiv ID hyperlink, Section, Page Range, selectable Canonical Chunk ID, and Passage Excerpt.
3. **⚙️ Retrieval Inspector**:
   - Technical breakdown showing dense candidate targets, sparse targets, RRF fusion parameters, and context token utilization.
4. **⏱️ Performance Breakdown**:
   - Millisecond breakdown across pipeline stages with practical notes on CPU inference vs. GPU acceleration.

---

## 5. Authentic Benchmark Demonstration Walkthroughs

Use the **Benchmark Example Queries** dropdown in the sidebar to populate these verified evaluation questions:

### 1. Single-Hop Factual Query (`F001`)
- **Question**: `"What is Low-Rank Adaptation (LoRA) and what efficiency benefits does it offer for large neural networks?"`
- **What to Observe**: Sub-100ms retrieval; complete explanatory answer citing `[Doc 1 | ID: 2611.14397#c1_be58ee527444f3a2]`; 100% Level 1 citation validity.

### 2. Multi-Chunk Synthesis Query (`M004`)
- **Question**: `"What computational problem does high-resolution VQA create for vision-language models, and what dual approach does C2-Routing use to reduce inference FLOPs?"`
- **What to Observe**: Multi-passage reasoning integrating evidence across 3 distinct passages (`#c2_fb8ba9e890909cb4`, `#c1_16dcfe75b087c8be`, `#c15_8407371ba7525203`).

### 3. Unanswerable Query Abstention (`U001`)
- **Question**: `"What SRAM tiling optimizations does FlashAttention-3 implement to maximize tensor core utilization on Hopper GPUs?"`
- **What to Observe**: Immediate refusal banner `INSUFFICIENT_EVIDENCE` without hallucinated facts; sub-second latency (<1.0s).

### 4. Citation Index-Swap Reconciliation (`F002`)
- **Question**: `"How does speculative decoding accelerate LLM inference during generation?"`
- **What to Observe**: In Tab 1, the audit table highlights:
  `[Doc 7 (cited as Doc 6) | ID: 2611.14413#c0_4fc8292d24f5a312]`
  Demonstrates display-layer index reconciliation resolving model index transposition transparently.

---

## 6. Troubleshooting

| Symptom | Cause | Solution |
| :--- | :--- | :--- |
| **"Ollama service offline" in red** | Ollama daemon not running | Run `ollama serve` in a background terminal. |
| **"qwen2.5:3b missing" in red** | Target model not pulled | Run `ollama pull qwen2.5:3b` in your terminal. |
| **"Qdrant collection error"** | On-disk storage missing or locked | Confirm `storage/qdrant/` exists. If another process holds a file lock, close other CLI query sessions. |
| **Long generation time (20–40s)** | Normal CPU inference latency | Small 3B models running on local CPU generate ~5–12 tokens/sec. For instant demonstrations, use `U001` (abstention). |

---

## 7. Important Technical Limitations

1. **Local CPU Inference**: Generating substantive multi-paragraph answers on CPU requires 15–35 seconds.
2. **Model Ordinal Swaps**: 3B models occasionally transpose document indices while keeping the correct chunk hash. The frontend reconciles these at the display layer rather than altering raw model output.
3. **Level 3 Semantic Entailment**: NLI-based semantic entailment remains an active research direction and is honestly marked as `not evaluated`.

