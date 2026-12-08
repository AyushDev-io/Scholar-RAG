# ScholarRAG — Phase 5F: Metrics Reconciliation & Audit Log

**Audit Date:** 2026-11-15  
**Auditor:** Senior ML Engineer & RAG Evaluation Researcher  
**Status:** Complete — All Identified Claims Reconciled Against Machine-Readable Artifacts  
**Scope:** Reconcile numerical consistency, metric definitions, and qualifying descriptions in `FINAL_PROJECT_EVALUATION_REPORT.md` and `RESUME_RESULTS_SUMMARY.md`.

---

## 1. Metric Reconciliation Matrix

| Claim / Metric Category | Original Value in Final Report / Summary | Corrected Authoritative Value | Source Artifact | Resolution Status | Explanatory Notes |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Complete Evidence Set Retrieval** | 0.8400 described loosely as evidence retrieval | **Overall Answerable CES@10: 0.8400 (42/50); Multi-Chunk CES@10: 0.6000 (12/20)** | `hybrid_rrf_retrieval_v1.json`, `phase_3d_ablation_results.json` | **Resolved** | The 84% figure applies across all 50 answerable questions (including 30 single-hop questions with 100% CES). For multi-chunk synthesis alone, CES@10 is 60.0% (12/20). Explicitly labeled with denominators. |
| **Citation Validity Claims** | "Zero hallucinated papers or hashes across 75 questions" | **Level 1 Citation Validity: 91.89% (68/74 citations)** | `phase_4d2_generation_summary.json`, `phase_5a_citation_failure_audit.json` | **Resolved** | Removed blanket claim of "zero hallucinated citations". Exactly 6 citations (8.11%) failed Level 1 validation: 4 document-index swaps (`F002`, `M010`), 1 arXiv typo (`M008`), and 1 prefix error (`U016`). Clarified that Level 1 validity is syntactic and does not prove semantic claim entailment. |
| **Unanswerable Abstention Rate** | "96.0% correct abstention rate" | **Observed unanswerable-question abstention rate: 96.0% (24/25)** | `phase_4d2_generation_summary.json`, `aggregate_unanswerable_25` | **Resolved** | Clarified as behavioral model refusal rate (`INSUFFICIENT_EVIDENCE` emitted on 24/25 unanswerable questions; 1 attempted answer `U016`). Not labeled as verified correct abstention, as human validation remains pending. |
| **Benchmark Generation Latency (Median)** | Median P50: 107.57 s | **Median P50: 103.90 s (Mean: 115.75 s, P95: 153.53 s)** | `phase_4d2_generation_summary.json` (`aggregate_all_75`), `phase_4d2_generation_results.jsonl` | **Resolved** | The 107.57s value was an inadvertent transcription confusion with the single-hop median (107.36s). Direct re-computation from all 75 per-question records confirms Median P50 = 103.90s, Mean = 115.75s, P95 = 153.53s. Mean total pipeline latency is 116.02s. |
| **BM25 Single-Hop Recall** | Stated broadly as "achieving 100% recall on single-hop queries" | **Single-Hop Recall@5: 0.9667 (96.67%); Single-Hop Recall@10: 1.0000 (100.0%)** | `bm25_retrieval_v1.json` (`single_hop_factual`) | **Resolved** | Clarified top-$k$ cutoffs. BM25 achieves 100% recall at $k=10$, but 96.67% at $k=5$, 90.0% at $k=3$, and 76.67% at $k=1$. Hybrid RRF achieves 100.0% at both $k=5$ and $k=10$. |
| **Retrieval Pipeline Latency** | Reported as ~195 ms (Phase 3D) vs ~251 ms (Phase 3B) | **Phase 3D P50 Median: 188.58 ms (Mean: 195.62 ms); Phase 3B Warm Mean: 251.3 ms** | `hybrid_rrf_retrieval_v1.json`, `phase_3d_ablation_results.json` | **Resolved** | Documented both measurements. Phase 3B measured unoptimized initial end-to-end warm query latency. Phase 3D measured optimized component latency during systematic ablation profiling. Both values documented with their source. |
| **Cross-Encoder Scoring Signal** | Cross-encoder scores described as "probabilities" or "scores" | **Unbounded Cross-Encoder Logits (Top-1 Mean: 3.568 on answerable vs -1.545 on unanswerable)** | `phase_3e_reliability_results.json` | **Resolved** | Clarified that `cross-encoder/ms-marco-MiniLM-L-6-v2` produces raw classification logits, not calibrated probabilities. High logits indicate lexical-semantic matching but do not guarantee factual answerability. |
| **Human Review Status** | Marked pending | **NOT COMPLETED (Pending Manual Validation)** | `PHASE_5B_HUMAN_REVIEW_TRACKER.md` | **Resolved** | Confirmed that all 20 representative questions remain pending manual human validation. No automated score is presented as human ground truth. |

---

## 2. Unresolved Uncertainties

- **None.** All metric discrepancies across retrieval, generation, citation validity, and latency have been traced directly to their underlying JSON artifacts and reconciled.
- The 20-question human evaluation ledger remains intentionally unpopulated, awaiting manual human judgment.

