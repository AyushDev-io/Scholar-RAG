# ScholarRAG — Executive Resume & Portfolio Results Summary

## 1. Project Description
ScholarRAG is an offline-first, reliability-focused Retrieval-Augmented Generation (RAG) system engineered to answer complex scientific questions over academic research papers. Built with a local 3B language model and hybrid sparse-dense retrieval, it enforces verifiable evidence grounding through canonical chunk-level citation validation and conservative abstention on unanswerable queries. The system was systematically evaluated across a frozen 75-question multi-task benchmark on a curated 30-paper pilot corpus.

---

## 2. Technical Highlights
- **Hybrid Retrieval Fusion:** Combined dense semantic embeddings (`BAAI/bge-base-en-v1.5`) in persistent Qdrant with sparse BM25 lexical search using Reciprocal Rank Fusion ($k=60$).
- **Multi-Level Citation Verification Engine:** Engineered automated Level 1 (regex format, document index bounds, and in-context hash alignment) and Level 2 (token overlap relevance) citation validation.
- **Reliability & Abstention Layer:** Evaluated 5 retrieval signals across 75 frozen questions, proving that score thresholds cannot guarantee answerability and establishing a conservative generation-level abstention mechanism.
- **Strictly Frozen Evaluation Protocol:** Benchmarked across 30 single-hop, 20 multi-chunk synthesis, and 25 unanswerable distractor questions without test-set tuning.
- **Local CPU Deployment:** Integrated local `qwen2.5:3b` via Ollama with strict 4096-token context budgeting and zero external cloud API dependencies.

---

## 3. Defensible Quantitative Results

| Evaluation Metric | Baseline / Target | ScholarRAG Result | Impact / Significance |
| :--- | :---: | :---: | :--- |
| **Hybrid Retrieval Recall@10** | 0.8500 (BM25) / 0.8600 (Dense) | **0.9100** | +5.0% to +6.0% recall over individual modalities across 50 answerable questions |
| **Hybrid Retrieval MRR** | 0.5849 (Dense Only) | **0.7473** | +0.1624 MRR gain over standalone dense embeddings |
| **Overall Answerable Complete Evidence Set@10** | 0.7400 (BM25) / 0.7800 (Dense) | **0.8400** (42/50) | Retrieved 100% of required evidence chunks for 84% of answerable questions (Multi-chunk CES@10: 0.6000) |
| **Cross-Encoder Ranking Gain** | 0.7473 (Hybrid MRR) | **0.8535** (+0.1062) | Evaluated `ms-marco-MiniLM-L-6-v2`; isolated a 13.5x latency trade-off (+2,450 ms) on CPU |
| **BGE Instruction Tuning Gain** | 0.5849 (Dense MRR) | **0.6905** (+0.1056) | Demonstrated +18.0% relative MRR boost by prepending domain-specific retrieval instructions |
| **Level 1 Citation Validity Rate** | N/A (Naive RAG: ~0%) | **91.89% (68/74)** | 100% of non-abstained answers contained citations; 68/74 met Level 1 format and context alignment |
| **Observed Unanswerable Abstention Rate** | N/A (Naive RAG: 0%) | **96.0% (24/25)** | Abstained with `INSUFFICIENT_EVIDENCE` on 24/25 unanswerable queries (1 attempted answer: `U016`) |
| **Generation Benchmark Latency** | Consumer Laptop CPU | **103.90s (P50) / 115.75s (Mean)** | Executed 75-question benchmark with 100% completion rate (zero runtime failures or crashes) |

*Scope Disclosures:* All results measured over a curated 30-paper pilot research corpus (1,924 chunks) and frozen 75-question benchmark. Human-reviewed correctness is tracked as a representative 20-question audit and remains pending manual validation.

---

## 4. Resume Bullet Points (Copy-Ready)

### Recommended Core Bullet Points
- **Hybrid Retrieval Engineering:** Architected an academic RAG pipeline combining BGE dense embeddings and BM25 via Reciprocal Rank Fusion ($k=60$), achieving **0.9100 Recall@10**, **0.7473 MRR**, and **0.8400 Complete Evidence Set retrieval** on answerable questions over a 30-paper pilot corpus (1,924 chunks).
- **Controlled Ablation & Trade-Off Analysis:** Benchmarked 16 retrieval configurations and isolated a 13.5x CPU latency penalty (+2,450 ms) for cross-encoder reranking (+0.1062 MRR), establishing sub-200ms Hybrid RRF as the optimal production configuration for resource-constrained environments.
- **Reliability & Grounded Evaluation:** Implemented an automated citation validator achieving a **91.89% Level 1 validity rate** (68/74 citations) and an **observed 96.0% abstention rate** (24/25) on unanswerable distractor questions using local Qwen 2.5 3B across a frozen 75-question benchmark.
