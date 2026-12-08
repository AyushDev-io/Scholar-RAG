# Terminal Screenshot Capture Guide for ScholarRAG

This document provides exact, reproducible instructions for capturing genuine terminal screenshots of ScholarRAG in action for portfolio presentation.

> **Integrity Notice**: To preserve academic and engineering integrity, fake image placeholders are not included. Screenshots must be captured from genuine terminal runs of the ScholarRAG CLI.

---

## 1. Environment & Terminal Setup

For clean, readable presentation on GitHub:
- **Terminal**: Windows Terminal, iTerm2, or standard Linux/macOS terminal.
- **Font**: Cascadia Code, JetBrains Mono, or Fira Code (size 12-14pt).
- **Theme**: Dark mode (Campbell, One Dark, or Dracula).
- **Window Size**: 85-95 columns wide, cleanly framed.

---

## 2. Screenshot 1: Query & Retrieval Summary (`cli_query_demo.png`)

### Command
```bash
python scripts/query.py -q "What is Low-Rank Adaptation (LoRA) and what efficiency benefits does it offer for large neural networks?"
```

### Region to Capture
Capture the top portion of the output containing:
- The `SCHOLARRAG — EVALUATED HYBRID RAG OVER ML RESEARCH PAPERS` header
- `[USER QUERY]` block
- `[RETRIEVAL SUMMARY]` block showing candidate chunks, context budget tokens, and retrieval latency.

### Destination
Save as: `docs/assets/cli_query_demo.png`

---

## 3. Screenshot 2: Grounded Answer & Citation Audit (`grounded_answer_citation.png`)

### Command
```bash
python scripts/query.py -q "What computational problem does high-resolution VQA create for vision-language models, and what dual approach does C2-Routing use to reduce inference FLOPs?"
```

### Region to Capture
Capture the middle portion of the output containing:
- `[GENERATED ANSWER]` displaying the multi-chunk synthesized answer with inline `[Doc i | ID: chunk_id]` citations.
- `[CITATION AUDIT & RECONCILIATION]` displaying the citation counts, Level 1 exact validity, and the reconciliation mapping table.

### Destination
Save as: `docs/assets/grounded_answer_citation.png`

---

## 4. Screenshot 3: Retrieved Evidence Passages (`retrieved_passages.png`)

### Command
```bash
python scripts/query.py -q "Why are concept-based explanations considered important for autonomous neural systems?"
```

### Region to Capture
Capture the `[EVIDENCE INSPECTION — RETRIEVED CONTEXT PASSAGES]` block showing:
- Document index (`[Doc 1]`, `[Doc 2]`)
- Canonical chunk IDs (`2611.14413#c0_...`)
- Paper metadata (Title, arXiv ID, Section, Page numbers)
- Passage text excerpts.

### Destination
Save as: `docs/assets/retrieved_passages.png`

---

## 5. Screenshot 4: Unanswerable Abstention (`unanswerable_abstention.png`)

### Command
```bash
python scripts/query.py -q "What SRAM tiling optimizations does FlashAttention-3 implement to maximize tensor core utilization on Hopper GPUs?"
```

### Region to Capture
Capture the complete output showing:
- Query
- `[GENERATED ANSWER]` displaying `INSUFFICIENT_EVIDENCE`
- `[ABSTENTION NOTICE]` highlighting refusal behavior and absence of hallucinated facts
- Sub-second execution latency.

### Destination
Save as: `docs/assets/unanswerable_abstention.png`

