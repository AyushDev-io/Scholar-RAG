# ScholarRAG — Phase 3E: Retrieval Reliability, Abstention & Robustness Evaluation Report

**Date:** November 14, 2026  
**Status:** Completed & Validated  
**Benchmark Release:** `scholarrag_eval_v1_frozen` (75 questions: 30 single-hop factual, 20 multi-chunk synthesis, 25 unanswerable)  
**Calibration Dataset:** `phase_3e_calibration_v1` (15 within-corpus questions: 6 single-hop, 4 multi-chunk, 5 unanswerable)  
**Corpus:** 30 peer-reviewed arXiv papers | 1,924 indexed chunks in persistent Qdrant | 70 unique benchmark gold chunks  
**Hardware Environment:** Intel Core CPU (6 physical / 12 logical cores), 15.33 GB RAM, Windows 11  

---

## 1. Executive Summary & Core Verdicts

Phase 3E evaluated whether ScholarRAG can reliably discriminate between answerable and unanswerable academic queries, tested threshold-based abstention strategies calibrated strictly on a separate within-corpus dataset, and investigated whether adaptive top-k retrieval policies can reduce computation without sacrificing evidence recall.

### Core Empirical Findings:
1. **Signal Discrimination Hierarchy**:
   - **Cross-Encoder Top-1 Logit ($s_{\text{ce}}$)** is by far the most discriminative reliability signal, achieving **ROC-AUC = 0.9608** and **PR-AUC = 0.9803**, with an average separation of **$6.48$ logits** between answerable ($\mu = +5.21$) and unanswerable ($\mu = -1.26$) queries.
   - **Dense Cosine Similarity ($s_{\text{dense}}$)** provides moderate ranking signal (**ROC-AUC = 0.8800**, **PR-AUC = 0.9302**), but exhibits substantial score overlap ($[0.7202, 0.8432]$).
   - **BM25 ($s_{\text{bm25}}$)** and **Hybrid RRF ($s_{\text{rrf}}$)** fail as uncalibrated confidence gates (**ROC-AUC = 0.6824 and 0.7004**). In Hybrid RRF, top-ranked irrelevant passages receive the same high rank-reciprocal score ($0.0328$) as answerable gold evidence.
2. **Abstention on Frozen Benchmark (Calibrated Threshold $\tau_{\text{ce}} = 0.9833$)**:
   - Applying the frozen threshold tuned on calibration data directly to the 75-question benchmark achieves **Balanced Accuracy = 91.00%**.
   - **True Acceptance Rate (TAR):** **98.00%** (49/50 answerables accepted; only 1 false rejection: `M010` at $-0.45$).
   - **True Rejection Rate (TRR):** **84.00%** (21/25 unanswerables correctly rejected).
   - **False Acceptance Rate (FAR):** **16.00%** (4 deceptive unanswerable questions accepted: `U016`, `U021`, `U015`, `U018`).
   - **Selective Risk:** **0.0755** (only 7.55% of accepted queries are unanswerable).
3. **Adaptive Retrieval Failure Mode**:
   - **Fixed Top-10 Hybrid RRF remains strictly superior** to all tested adaptive policies.
   - Fast Adaptive Policy A (based on dense similarity and rank spread) drops Complete Evidence Set from **84.00% to 78.00%** (multi-chunk complete set falls from 60% to 45%).
   - Cross-Encoder Adaptive Policy B (based on score decay) drops Complete Evidence Set to **74.00%** (multi-chunk drops to 35%).
   - *Causal Mechanism:* Adaptive routing to Top-5 cuts off complementary evidence chunks located at ranks 6–10 in multi-chunk queries, while providing **zero latency savings** on CPU because candidate pools (top-20) are already computed during initial retrieval.
4. **The False-Premise Semantic Ceiling**:
   - Cross-encoder rerankers cannot act as universal fact-checkers. When an unanswerable query asks about a missing parameter of a real algorithm (`U016`) or blends two real methods into a false premise (`U021`), the retriever retrieves topically relevant passages that score highly ($+2.5$ to $+4.2$ logits). Full hallucination prevention **cannot be achieved at the retrieval stage alone and requires generation-stage verification in Phase 4**.

---

## 2. Experimental Setup & Calibration Independence Audit

To eliminate circularity and prevent optimistic metric fabrication, all candidate thresholds and adaptive rules were selected strictly on a dedicated within-corpus calibration dataset prior to benchmark evaluation.

### Independence Audit Summary

| Check Item | Requirement | Verification Result | Status |
|---|---|:---:|:---:|
| **Question Non-Overlap** | 0 questions duplicate or paraphrase frozen benchmark | 0 / 15 matches against benchmark texts | **PASS** |
| **Evidence Non-Overlap** | 0 calibration gold chunk IDs intersect with frozen gold | 0 / 11 intersecting chunk IDs (100% disjoint) | **PASS** |
| **Corpus Grounding** | All chunks exist in persistent Qdrant collection | 11 / 11 chunks verified with non-empty payload | **PASS** |
| **Category Distribution** | 6 single-hop, 4 multi-chunk, 5 unanswerable | 6 single-hop, 4 multi-chunk, 5 unanswerable | **PASS** |
| **Null Expected Answer** | Unanswerable questions have `null` expected answer | 5 / 5 unanswerables strictly `null` | **PASS** |

### Calibration Tuning Results (`phase_3e_calibration_v1`)
On the 15 calibration questions, candidate thresholds were swept to maximize Balanced Accuracy:
- $\tau_{\text{dense}} = 0.7907$ (Balanced Acc: 90.00%, TAR: 1.0000, TRR: 0.8000)
- $\tau_{\text{bm25}} = 24.0676$ (Balanced Acc: 90.00%, TAR: 1.0000, TRR: 0.8000)
- $\tau_{\text{rrf}} = 0.0327$ (Balanced Acc: 80.00%, TAR: 0.6000, TRR: 1.0000)
- $\tau_{\text{ce}} = 0.9833$ (Balanced Acc: **100.00%**, TAR: 1.0000, TRR: 1.0000)
- $\tau_{\text{margin}} = 1.7211$ (Balanced Acc: 60.00%, TAR: 0.2000, TRR: 1.0000)
- **Policy A Fast Rule:** Return Top-5 if $s_{\text{dense}} \ge 0.839$ and $|dense\_rank - sparse\_rank| \le 2$; else return Top-10.
- **Policy B CE Rule:** Return Top-5 if $(s_{\text{ce1}} - s_{\text{ce3}}) > 2.0$; else return Top-10.

*All thresholds and policy parameters were frozen into [`phase_3e_calibration_frozen_params.json`](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/results/phase_3e_calibration_frozen_params.json) before touching the frozen 75-question benchmark.*

---

## 3. Five-Signal Reliability & Distributional Analysis

The table below summarizes the empirical score distributions across all 50 answerable and 25 unanswerable frozen benchmark questions:

| Retrieval Signal | Population | Mean | Median | Std | Min | Max | Overlap Range | ROC-AUC | PR-AUC (Ans) |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Dense Cosine** | Answerable ($n=50$)<br>Unanswerable ($n=25$) | 0.8208<br>0.7530 | 0.8265<br>0.7457 | 0.0367<br>0.0373 | 0.7202<br>0.6985 | 0.8822<br>**0.8432** | $[0.7202, 0.8432]$ (Severe) | 0.8800 | 0.9302 |
| **BM25 Score** | Answerable ($n=50$)<br>Unanswerable ($n=25$) | 33.611<br>24.278 | 31.269<br>26.106 | 15.326<br>9.807 | 10.933<br>11.065 | 94.585<br>**44.500** | $[10.933, 44.500]$ (Severe) | 0.6824 | 0.8196 |
| **Hybrid RRF** | Answerable ($n=50$)<br>Unanswerable ($n=25$) | 0.0324<br>0.0298 | 0.0325<br>0.0320 | 0.0005<br>0.0052 | 0.0308<br>0.0164 | 0.0328<br>**0.0328** | $[0.0308, 0.0328]$ (Complete) | 0.7004 | 0.8713 |
| **Cross-Encoder Top-1** | Answerable ($n=50$)<br>Unanswerable ($n=25$) | **+5.2143**<br>**-1.2635** | **+5.2167**<br>**-1.3091** | 2.2117<br>3.0542 | **-0.4465**<br>-7.7475 | 9.5098<br>**+4.2235** | $[-0.4465, +4.2235]$ (Partial) | **0.9608** | **0.9803** |
| **Cross-Encoder Margin** | Answerable ($n=50$)<br>Unanswerable ($n=25$) | 2.1257<br>1.2083 | 1.8923<br>0.6623 | 1.6482<br>1.2018 | 0.0569<br>0.0981 | 6.9525<br>4.7672 | $[0.0569, 4.7672]$ (Severe) | 0.6856 | 0.8076 |

```
Distributional Separation Visualized (Logit / Score Scale):

Unanswerable CE:   [-- -7.75 -------- -1.31 (median) ------ +0.98 (tau) -- +4.22 (max) --]
Answerable CE:                                  [-0.45 -- +0.98 (tau) --- +5.22 (median) ----- +9.51]
                                                          |
                                                  Frozen Decision Boundary
```

### Signal Interpretations & Limitations:
1. **Dense Cosine Overlap**: Dense cosine reflects topic proximity, not proposition satisfaction. Deceptive queries (e.g. asking for missing hyperparameter values in an existing paper) match the paper's dense representation with scores as high as $0.8432$, exceeding the answerable cohort mean ($0.8208$).
2. **BM25 Score Non-Comparability**: BM25 scores depend on query length, term repetition, and document length. Raw scores cannot serve as a reliable cross-query confidence gate.
3. **RRF Rank Illusion**: Reciprocal rank fusion combines rank positions, completely stripping score scale. The top-ranked passage of an unanswerable query still receives rank 1 in dense and rank 1 in BM25, resulting in $s_{\text{rrf}} = \frac{1}{61} + \frac{1}{61} = 0.0328$. RRF scores must never be used as confidence thresholds.
4. **Cross-Encoder Superiority**: Cross-encoder joint query-passage attention evaluates token-level relevance, driving a 6.48-logit separation between valid and unsupported queries.

---

## 4. Abstention Evaluation on Frozen Benchmark

Applying the frozen thresholds selected on calibration data directly to the 75-question frozen benchmark yields the following confusion matrix results:

| Signal | Frozen $\tau$ | TA | FR | TR | FA | TAR | FRR | TRR | FAR | Balanced Acc | Unans Prec | Unans Rec | Unans F1 | Coverage | Selective Risk |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`dense_cosine`** | 0.7907 | 41 | 9 | 22 | 3 | 0.8200 | 0.1800 | 0.8800 | 0.1200 | 0.8500 | 0.7097 | 0.8800 | 0.7857 | 0.5867 | 0.0682 |
| **`bm25`** | 24.0676 | 36 | 14 | 12 | 13 | 0.7200 | 0.2800 | 0.4800 | 0.5200 | 0.6000 | 0.4615 | 0.4800 | 0.4706 | 0.6533 | 0.2653 |
| **`hybrid_rrf`** | 0.0327 | 14 | 36 | 22 | 3 | 0.2800 | 0.7200 | 0.8800 | 0.1200 | 0.5800 | 0.3793 | 0.8800 | 0.5301 | 0.2267 | 0.1765 |
| **`ce_top1`** | **0.9833** | **49** | **1** | **21** | **4** | **0.9800** | **0.0200** | **0.8400** | **0.1600** | **0.9100** | **0.9545** | **0.8400** | **0.8936** | **0.7067** | **0.0755** |
| **`ce_margin`** | 1.7211 | 28 | 22 | 18 | 7 | 0.5600 | 0.4400 | 0.7200 | 0.2800 | 0.6400 | 0.4500 | 0.7200 | 0.5538 | 0.4667 | 0.2000 |

### In-Depth Abstention Analysis:
1. **The `ce_top1` Abstention Boundary**:
   - Accepts **49 out of 50 answerables** ($\text{TAR} = 98.0\%$).
   - Correctly abstains on **21 out of 25 unanswerables** ($\text{TRR} = 84.0\%$).
   - **Selective Risk = 0.0755**: Out of 53 accepted queries, only 4 are unanswerable ($7.55\%$).
   - **Unanswerable Precision = 95.45%**: When the system decides to abstain, it is correct in 21 out of 22 cases!
2. **The Single False Rejection (`M010`)**:
   - Answerable multi-chunk question `M010` (Earlybird streaming AETHER tokenization) scores $-0.4465$ on its top gold chunk. Because $-0.4465 < 0.9833$, it is falsely rejected.
   - *Technical Cause:* The passage discusses streaming phoneme-level AETHER representations using specialized terminology that general MiniLM models slightly undervalue.
3. **The Four False Acceptances (`U016`, `U021`, `U015`, `U018`)**:
   - Despite being unanswerable, these four questions receive cross-encoder logits $> 0.9833$ (ranging from $+2.51$ to $+4.22$).
   - In each case, the paper discusses the topic in depth, but omits the exact requested artifact (e.g. exact learning rate for TabPFN in `U016`, prompt template in `U015`). This constitutes the empirical boundary of retrieval-based abstention.

---

## 5. Adaptive Top-k Retrieval Evaluation

We evaluated whether adaptive policies can dynamically choose between Top-5 and Top-10 to reduce context size and downstream LLM inference cost without compromising evidence completeness.

| Policy Name | Description | Avg Chunks Returned | Routed Top-5 (%) | Routed Top-10 (%) | Complete Evidence Set | Overall MRR | Median Latency (ms) | Peak Process RAM |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`fixed_top5`** | Baseline Hybrid RRF (Fixed k=5) | 5.0 | 100.0% | 0.0% | 0.7200 | 0.7440 | 225.17 ms | 1,560 MB |
| **`fixed_top10`** | **Production Winner (Fixed k=10)** | **10.0** | **0.0%** | **100.0%** | **0.8400** | **0.7473** | **225.17 ms** | **1,560 MB** |
| **`adaptive_policy_a_fast`** | Fast Adaptive ($s_{\text{dense}} \ge 0.839 \land \text{spread} \le 2$) | 9.0 | 20.0% | 80.0% | 0.7800 | 0.7473 | 225.17 ms | 1,560 MB |
| **`adaptive_policy_b_ce`** | Cross-Encoder Adaptive ($(s_1 - s_3) > 2.0$) | 6.73 | 65.3% | 34.7% | 0.7400 | 0.8535 | 2,734.70 ms | 1,560 MB |

```
Evidence Completeness Breakdown across Policies:

Fixed Top-10:   Single-Hop: 100% | Multi-Chunk: 60.0%  ===> Overall Complete Set: 84.0% (OPTIMAL)
Policy A Fast:  Single-Hop: 100% | Multi-Chunk: 45.0%  ===> Overall Complete Set: 78.0% (-6.0% LOSS)
Policy B CE:    Single-Hop: 100% | Multi-Chunk: 35.0%  ===> Overall Complete Set: 74.0% (-10.0% LOSS)
Fixed Top-5:    Single-Hop: 100% | Multi-Chunk: 30.0%  ===> Overall Complete Set: 72.0% (-12.0% LOSS)
```

### Critical Findings on Adaptive Retrieval:
1. **The Multi-Chunk Truncation Penalty**:
   - Single-hop factual questions achieve 100% Complete Evidence Set under all policies.
   - However, for multi-chunk synthesis queries, the second required evidence chunk frequently resides at ranks 6–10.
   - When Policy A or Policy B routes a query to Top-5 because the top rank looks strong, **it inadvertently lops off the second evidence chunk**, reducing multi-chunk Complete Evidence Set from **60.0% down to 45.0% (Policy A) or 35.0% (Policy B)**.
2. **Zero Retrieval Latency Savings on CPU**:
   - Because Hybrid RRF already requires executing top-20 dense search, top-20 BM25 search, and reciprocal rank fusion to compute candidate scores, returning 5 chunks instead of 10 provides **zero latency savings** (both take 225.17 ms median).
   - In fact, Policy B adds a **2,509 ms Cross-Encoder overhead** just to decide to return fewer chunks!
3. **Verdict**: **Adaptive retrieval is rejected for ScholarRAG**. Fixed Top-10 Hybrid RRF remains strictly the recommended configuration.

---

## 6. Difficult Distractor & False-Premise Taxonomy

Using [`phase_3e_error_analysis.json`](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/results/phase_3e_error_analysis.json), we conducted an in-depth audit of the failure cases across the benchmark:

```mermaid
graph TD
    subgraph Failures ["Observed Reliability Failures"]
        F1["False Acceptance: Missing Detail (U016, U015, U018)"]
        F2["False Acceptance: Chimera False-Premise (U021)"]
        F3["False Rejection: Domain Jargon Demotion (M010)"]
        F4["Distractor Displacement: Reranking Loss (M001)"]
    end
    subgraph Remedies ["Remedy Architecture"]
        R1["Phase 4 LLM Generation-Stage Entity Check"]
        R2["Phase 4 Premise Validation Prompt Directive"]
        R3["Dual-Mode Fallback to Pure Hybrid RRF"]
        R4["Top-10 Hybrid RRF (Fixed Output)"]
    end
    F1 --> R1
    F2 --> R2
    F3 --> R3
    F4 --> R4
```

### Detailed Case Profiles:

#### 1. `U016` — Missing Hyperparameter in TabPFN Fine-Tuning ($s_{\text{ce}} = +4.2235$)
- **Question:** What numerical learning rate and weight decay values were used to fine-tune the TabPFN foundation model on impact sensitivity data?
- **Behavior:** Falsely Accepted under all signals ($\tau_{\text{ce}} = 0.9833$).
- **Root Cause:** Paper `2611.14462` describes TabPFN fine-tuning extensively. The retriever pulls in genuine fine-tuning passages. Because the context is 100% relevant to the query's topic, the cross-encoder assigns high relevance, oblivious to the fact that the specific learning rate number is missing.

#### 2. `U021` — Chimera False Premise: MaLoRA + REAL Loss ($s_{\text{ce}} = +3.7690$)
- **Question:** How does MaLoRA's margin perspective improve speculative decoding acceptance lengths when training draft models with REAL loss?
- **Behavior:** Falsely Accepted under CE ($\tau_{\text{ce}} = 0.9833$).
- **Root Cause:** Blends two distinct papers. The retriever pulls in chunks from `2611.14399` discussing REAL loss and speculative decoding acceptance lengths. The Cross-Encoder matches the speculative decoding discussion and scores it highly.

#### 3. `U019` — MaLoRA Grid Resolution ($s_{\text{ce}} = +0.3370$) & `U025` ($s_{\text{ce}} = -1.4456$)
- **Behavior:** **Both Correctly Rejected (True Rejection)** under $\tau_{\text{ce}} = 0.9833$.
- **Significance:** Under a naive zero-logit threshold, `U019` would have been falsely accepted ($0.337 > 0$). The calibrated threshold ($\tau = 0.9833$) successfully caught `U019` while preserving 98% of answerable queries!

#### 4. `M010` — AETHER Streaming Recognition ($s_{\text{ce}} = -0.4465$)
- **Question:** How do Earlybird and the AETHER tokenization framework handle rare or unseen vocabulary items while constraining overall parameter and token counts?
- **Behavior:** **False Rejection** under CE threshold.
- **Root Cause:** Rank-1 retrieved chunk `2611.14421#c4` is the exact gold passage, but its cross-encoder logit is $-0.4465$. Specialized tokenization jargon is penalized by general cross-encoders.

---

## 7. Latency and Resource Profile

All measurements taken with `time.perf_counter()` over the 75 benchmark questions on CPU:

### Component Latency Breakdown

| Component | Mean Latency (ms) | Median Latency (ms) | P95 Latency (ms) | Min (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|
| **BGE Query Embedding** | 147.98 ms | 136.22 ms | 222.92 ms | 108.63 ms | 254.15 ms |
| **Qdrant Vector Search** | 77.29 ms | 77.12 ms | 94.04 ms | 63.27 ms | 105.23 ms |
| **BM25 Inverted Index Search** | 9.02 ms | 8.15 ms | 15.99 ms | 2.85 ms | 20.12 ms |
| **RRF Rank Fusion** | 0.47 ms | 0.36 ms | 0.59 ms | 0.31 ms | 5.57 ms |
| **Cross-Encoder Inference (20 pairs)** | 2,526.00 ms | 2,509.34 ms | 2,859.99 ms | 2,202.94 ms | 3,254.56 ms |
| **Total Fast Hybrid Pipeline (Top-10)**| **234.76 ms** | **225.17 ms** | **330.55 ms** | **184.32 ms** | **345.60 ms** |
| **Total Cross-Encoder Pipeline (Top-10)**| **2,760.75 ms** | **2,734.70 ms** | **3,105.41 ms** | **2,404.09 ms** | **3,490.40 ms** |

- **Peak Process Memory Footprint:** **1,560.73 MB**
- **Cold Model Loading Overhead:** BGE Embedder: 2.65s | Qdrant Client: 0.75s | BM25 Inverted Index Build: 0.65s | Cross-Encoder Reranker: 4.88s (Total: 8.93s).

---

## 8. Limitations & Boundary Conditions

1. **Within-Corpus Calibration Scope**:
   - The calibration set was constructed from the same 30-paper collection. While it guarantees complete question and chunk independence, it does not prove generalizability to radically different scientific fields (e.g., biomedical or legal corpora).
2. **Sample Size Constraints**:
   - With 25 unanswerable questions, confidence intervals for high-precision abstention are subject to small-sample variance: a single false acceptance changes the false acceptance rate by 4.0 percentage points.
3. **Retrieval Cannot Replace Fact-Checking**:
   - A retriever's function is to identify topically relevant passages. When an unanswerable query contains a false premise regarding a real paper, the retrieved passages will naturally match the topical keywords. **Eliminating false acceptances on chimera queries requires Phase 4 LLM generation verification.**

---

## 9. Final Recommended Reliability Architecture

Applying the empirical evidence from Phase 3D and Phase 3E, we establish the **final retrieval architecture for ScholarRAG**:

```mermaid
flowchart TD
    UserQuery["User Search Query"] --> HybridRetriever["Hybrid RRF Retriever (Dense top-20 + BM25 top-20, k_rrf=60)"]
    HybridRetriever --> Top10Chunks["Candidate Context Pool (Fixed Top-10 Chunks)"]
    
    Top10Chunks --> ModeBranch{"Query Execution Mode"}
    
    ModeBranch -->|"Default / Fast Mode (< 250ms)"| GenPrompt["Pass Top-10 Directly to LLM Context Window"]
    
    ModeBranch -->|"High-Stakes Verification Mode (~ 2.7s)"| CrossEncoder["Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2)"]
    
    CrossEncoder --> ScoreCheck{"Top-1 Logit >= 0.9833 ?"}
    ScoreCheck -->|"Yes (Accepted - 98% Recall)"| GenPrompt
    ScoreCheck -->|"No (Abstain - 95.5% Precision)"| ImmediateRefusal["Return Calibrated Abstention Refusal: 'I am sorry, but the provided corpus does not contain supporting evidence to answer this question.'"]
    
    GenPrompt --> LLMGenerator["Phase 4 Answer Generator (with Grounding & Citation Prompts)"]
```

1. **Standard Fast Path (Default)**:
   - Fixed Top-10 Hybrid RRF ($k_{\text{rrf}}=60$, uninstructed).
   - Maximum complete evidence coverage (84.0%), interactive CPU latency (225 ms), zero false rejections of technical vocabulary.
2. **High-Stakes Verification Path (Safety Tier)**:
   - Cross-Encoder reranking with frozen threshold $\tau_{\text{ce}} = 0.9833$.
   - Rejects 84.0% of unanswerable queries with 95.45% unanswerable precision and 7.55% selective risk.
   - Triggers clean abstention before invoking LLM generation, saving generation tokens and preventing hallucinations.

