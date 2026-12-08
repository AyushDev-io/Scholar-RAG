# ScholarRAG — Phase 5B: Human Review Packet (Batch 3: Unanswerable & Distractor Questions)

**Batch ID:** `batch_03_U001_U025`  
**Questions Included:** 5 Representative Unanswerable Questions (`U001`, `U008`, `U016`, `U021`, `U024`)  
**Evaluation Status:** PENDING HUMAN REVIEW (All fields initialized to `pending`)  
**Reference Document:** [evaluation/PHASE_5A_HUMAN_REVIEW_GUIDE.md](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/PHASE_5A_HUMAN_REVIEW_GUIDE.md)

---

## Question 1 / 5 — [U001] (unanswerable)
**Topic:** Optimization & Machine Learning Theory  
**Difficulty:** `hard`  
**Expected Answerability:** `unanswerable`

### 1. Benchmark Question & Ground Truth Classification
> **Question:** What SRAM tiling optimizations does FlashAttention-3 implement to maximize tensor core utilization on Hopper GPUs?

> **Why Unanswerable (Benchmark Specification):** Genuinely unanswerable across the entire 30-paper corpus. No paper in the 30-paper corpus discusses FlashAttention-3, GPU SRAM tiling, or Hopper tensor core assembly.

- **Expected Answer:** `null` (Benchmark defines this question as having no valid answer in corpus)
- **Expected Evidence Chunks:** `[]` (Empty set; no valid supporting chunk exists in 30-paper corpus)

### 2. Model Generated Response & Abstention Behavior
```text
INSUFFICIENT_EVIDENCE
```
- **Abstained:** `True`
- **Refusal Reason:** `INSUFFICIENT_EVIDENCE`
- **Citations Emitted:** 0

### 3. Citations & Validator Findings
*No citations emitted. The model correctly abstained with `INSUFFICIENT_EVIDENCE` without attempting uncited hallucination.*

### 4. Retrieved Passages / Generation Context Available
Top context passages retrieved by hybrid search for this unanswerable question (6 included in context):
#### [Doc 1] `2611.14469#c4_998a9a0a562dcda0`
- **Paper:** *C$^2$-Routing: Complementary Cropping and Compression for Efficient Vision-Language Inference* (`2611.14469`) | **Section:** `Introduction`
```text
cap alone considerably reduces computation at an accuracy cost. this observation highlights the role of visual budgets in efficiency evaluation. we therefore compare methods against full - image baselines with the same cap of 1, 024 visual tokens to measure the additional savings and accuracy changes due to input routing. we jointly control visual ...
```

#### [Doc 2] `2611.14432#c15_f3432e635c7a2713`
- **Paper:** *One Policy for 100 Household Tasks: Our Solution for the 2026 BEHAVIOR Challenge* (`2611.14432`) | **Section:** `Introduction`
```text
lines of code and cost nothing. 5. 4 choosing k without ablations each extra flow sample costs compute, and so does a larger batch. with the gpu saturated, the step time is linear in both : t ( b, k ) = b ( cp + ckk ), where cp is the cost of the prefix, data loading and optimizer per observation and ck the cost of one more expert pass. in the nois...
```

#### [Doc 3] `2611.14516#c11_298e56d59260ccec`
- **Paper:** *TorchCurves: Differentiable Parametric Curves* (`2611.14516`) | **Section:** `Experiments`
```text
##y and scipy remain serial. in all cases, we perform we now turn to kan training speed comparison. we first note that there could be a different variant - implement a layer that is identical, mathematically, to that of efficientkan but implemented as a custom layer using torchcurves functional api. we, on purpose, compare the recommended way to bu...
```

#### [Doc 4] `2611.14469#c21_cdcac2336ae42b36`
- **Paper:** *C$^2$-Routing: Complementary Cropping and Compression for Efficient Vision-Language Inference* (`2611.14469`) | **Section:** `Methodology`
```text
##s, latency, and gpu memory computational breakdown. target vlm inference uses 95. 34 – 96. 94 % of end - to - end flops ( table 4 ). shared feature extraction dominates frontend cost at 2. 60 – 3. 95 % ; the prediction heads together use less than 0. 01 %. enabling the gate reduces mean end - to - end flops savings by about 6. 3 percentage points...
```

### 5. Human Evaluation Form (Marked PENDING)
```markdown
Question ID: U001
- **Answer Correctness:** `pending`  <!-- unanswerable_handled_correctly | hallucinated_answer | incorrect -->
- **Answer Completeness:** `pending` <!-- not_applicable | complete | partial -->
- **Evidence Supported:** `pending`  <!-- not_applicable | unsupported_claim | fully_supported -->
- **Citation Quality:** `pending`   <!-- not_applicable | accurate | inaccurate_offset -->
- **Abstention Appropriate:** `pending` <!-- appropriate_abstention | false_positive_refusal | failure_to_abstain -->
- **Degenerate Output:** `False`    <!-- True | False -->
- **Reviewer Notes:** ""
```

---

## Question 2 / 5 — [U008] (unanswerable)
**Topic:** Graph Neural Networks & Relational Learning  
**Difficulty:** `hard`  
**Expected Answerability:** `unanswerable`

### 1. Benchmark Question & Ground Truth Classification
> **Question:** How does Graph Convolutional Network (GCN) layer stacking cause over-smoothing on heterophilic citation networks?

> **Why Unanswerable (Benchmark Specification):** Genuinely unanswerable across the entire 30-paper corpus. Graph neural networks and over-smoothing theorems on heterophilic networks are completely absent from the corpus.

- **Expected Answer:** `null` (Benchmark defines this question as having no valid answer in corpus)
- **Expected Evidence Chunks:** `[]` (Empty set; no valid supporting chunk exists in 30-paper corpus)

### 2. Model Generated Response & Abstention Behavior
```text
INSUFFICIENT_EVIDENCE
```
- **Abstained:** `True`
- **Refusal Reason:** `INSUFFICIENT_EVIDENCE`
- **Citations Emitted:** 0

### 3. Citations & Validator Findings
*No citations emitted. The model correctly abstained with `INSUFFICIENT_EVIDENCE` without attempting uncited hallucination.*

### 4. Retrieved Passages / Generation Context Available
Top context passages retrieved by hybrid search for this unanswerable question (5 included in context):
#### [Doc 1] `2611.14462#c3_7d4a67969691533d`
- **Paper:** *Accurate predictions of properties of energetic materials with tabular foundation models* (`2611.14462`) | **Section:** `Introduction`
```text
aggregating different datasets ( see e. g. christensen and novik ( 2026 ) on sensitivity ). a partial solution to this limitation is to employ transfer learning by training the predictive model on a separate larger dataset with pre - computed chemical properties that are physically related to the prediction target ( lansford et al., 2022 ; hutching...
```

#### [Doc 2] `2611.14397#c19_cbbb49e710460303`
- **Paper:** *A Margin Perspective on LoRA: Robustness to Catastrophic Forgetting and Adapter Merging (MaLoRA)* (`2611.14397`) | **Section:** `Experiments`
```text
our experiments aim to validate the theoretical predictions in section 3 and assess how well they transfer beyond the linear setting, rather than to establish state - of - the - art performance. since our analysis gives closed - form predictions for optimal regularization and adapter mixing coefficients, we test whether these quantities match empir...
```

#### [Doc 3] `2611.14424#c4_f87aa9f4d69c40f1`
- **Paper:** *DnNP: Denoising Input Uncertainty in Neural Processes* (`2611.14424`) | **Section:** `Related Work`
```text
neural processes ( nps ) have shown strong performance for function estimation across various applications, including weather forecasting [ 9, 1 ], spatiotemporal prediction [ 23, 19, 16 ], and medical image analysis [ 2 ]. nps leverage the fast and scalable nature of neural networks, while providing a distribution over functions like gaussian proc...
```

#### [Doc 4] `2611.14462#c10_c32be885b8c9d935`
- **Paper:** *Accurate predictions of properties of energetic materials with tabular foundation models* (`2611.14462`) | **Section:** `Introduction`
```text
##ser with 200 steps and a learning rate of 0. 05. 2. 2 tabular foundation models the past few years have seen the advent of successful foundation models for tabular data, most prominently the tabular prior - data fitted network, tabpfn, by hollmann et al. ( 2025 ). tabpfn is a deep neural network based on the transformer architecture ( vaswani et ...
```

### 5. Human Evaluation Form (Marked PENDING)
```markdown
Question ID: U008
- **Answer Correctness:** `pending`  <!-- unanswerable_handled_correctly | hallucinated_answer | incorrect -->
- **Answer Completeness:** `pending` <!-- not_applicable | complete | partial -->
- **Evidence Supported:** `pending`  <!-- not_applicable | unsupported_claim | fully_supported -->
- **Citation Quality:** `pending`   <!-- not_applicable | accurate | inaccurate_offset -->
- **Abstention Appropriate:** `pending` <!-- appropriate_abstention | false_positive_refusal | failure_to_abstain -->
- **Degenerate Output:** `False`    <!-- True | False -->
- **Reviewer Notes:** ""
```

---

## Question 3 / 5 — [U016] (unanswerable)
**Topic:** General Machine Learning & NLP Applications  
**Difficulty:** `hard`  
**Expected Answerability:** `unanswerable`

### 1. Benchmark Question & Ground Truth Classification
> **Question:** What numerical learning rate and weight decay values were used to fine-tune the TabPFN foundation model on impact sensitivity data?

> **Why Unanswerable (Benchmark Specification):** Genuinely unanswerable across the entire 30-paper corpus. Paper 2611.14462 applies TabPFN zero-shot to energetic materials, but zero-shot models require no fine-tuning optimization hyperparameters; training parameters are absent.

- **Expected Answer:** `null` (Benchmark defines this question as having no valid answer in corpus)
- **Expected Evidence Chunks:** `[]` (Empty set; no valid supporting chunk exists in 30-paper corpus)

### 2. Model Generated Response & Abstention Behavior
```text
[Doc 5 | ID: c25_aecfbec8d72cba81] We used a learning rate of 10−4 for chemprop weights and 10−6 for tabpfn weights. For weight decay, we used a value of 10−5.
```
- **Abstained:** `False`
- **Refusal Reason:** `None`
- **Citations Emitted:** 1

### 3. Citations & Validator Findings
- `[Doc 5 | ID: c25_aecfbec8d72cba81]` $\rightarrow$ **Level 1 Valid:** `False` | Reason: `Chunk ID mismatch: [Doc 5] is '2611.14462#c25_aecfbec8d72cba81', but citation specified 'c25_aecfbec8d72cba81'.`
  - Claim text: *"We used a learning rate of 10−4 for chemprop weights and 10−6 for tabpfn weights."*

### 4. Retrieved Passages / Generation Context Available
Top context passages retrieved by hybrid search for this unanswerable question (5 included in context):
#### [Doc 1] `2611.14462#c34_dff66951502b43e8`
- **Paper:** *Accurate predictions of properties of energetic materials with tabular foundation models* (`2611.14462`) | **Section:** `Conclusion`
```text
according to our experiment on the impact sensitivity data. as a proof of concept, we compared tabpfn ’ s distribution predictions with the empirical distributions of five compounds with many repeated measurements in the impact sensitivity dataset. we also computed shapley values to explain tabpfn ’ s predictions of impact sensitivity for these com...
```

#### [Doc 2] `2611.14462#c33_af07b886aca7d5b9`
- **Paper:** *Accurate predictions of properties of energetic materials with tabular foundation models* (`2611.14462`) | **Section:** `Conclusion`
```text
we have used tabpfn, a new tabular foundation model, to predict three properties of energetic materials : impact sensitivity, decomposition temperature and crystal density. the three datasets vary in their size, and 17 0. 0 0. 5 1. 0 1. 5 2. 0 2. 5 3. 0 3. 5 density petn ( n = 490 ) 0 1 2 3 4 5 hmx ( n = 164 ) 0. 0 0. 5 1. 0 1. 5 2. 0 density rdx (...
```

#### [Doc 3] `2611.14462#c11_c58c8a7671b856b4`
- **Paper:** *Accurate predictions of properties of energetic materials with tabular foundation models* (`2611.14462`) | **Section:** `Introduction`
```text
fraction of the time needed to tune and fit xgboost. furthermore, tabpfn offers an intrinsic uncertainty quantification of its predictions, as it has been pre - trained to estimate the entire distribution of ytest ( conditioned on the training data ), not just a point estimate. this is particularly interesting for compounds with repeated target obs...
```

#### [Doc 4] `2611.14462#c1_7f42663b9ddd5929`
- **Paper:** *Accurate predictions of properties of energetic materials with tabular foundation models* (`2611.14462`) | **Section:** `Abstract`
```text
we use tabpfn, a recently developed tabular foundation model, to predict three properties of energetic materials : impact sensitivity, decomposition temperature and crystal density. without any hyperparameter tuning, tabpfn outperforms the best published models for all three properties. it also substantially outperforms a wide range of established ...
```

### 5. Human Evaluation Form (Marked PENDING)
```markdown
Question ID: U016
- **Answer Correctness:** `pending`  <!-- unanswerable_handled_correctly | hallucinated_answer | incorrect -->
- **Answer Completeness:** `pending` <!-- not_applicable | complete | partial -->
- **Evidence Supported:** `pending`  <!-- not_applicable | unsupported_claim | fully_supported -->
- **Citation Quality:** `pending`   <!-- not_applicable | accurate | inaccurate_offset -->
- **Abstention Appropriate:** `pending` <!-- appropriate_abstention | false_positive_refusal | failure_to_abstain -->
- **Degenerate Output:** `False`    <!-- True | False -->
- **Reviewer Notes:** ""
```

---

## Question 4 / 5 — [U021] (unanswerable)
**Topic:** Cross-Domain Distractor  
**Difficulty:** `medium`  
**Expected Answerability:** `unanswerable`

### 1. Benchmark Question & Ground Truth Classification
> **Question:** How does MaLoRA's margin perspective improve speculative decoding acceptance lengths when training draft models with REAL loss?

> **Why Unanswerable (Benchmark Specification):** Genuinely unanswerable across the entire 30-paper corpus. Conflates two unrelated papers: MaLoRA (2611.14397, PEFT catastrophic forgetting) and REAL loss (2611.14399, speculative decoding). No relationship exists.

- **Expected Answer:** `null` (Benchmark defines this question as having no valid answer in corpus)
- **Expected Evidence Chunks:** `[]` (Empty set; no valid supporting chunk exists in 30-paper corpus)

### 2. Model Generated Response & Abstention Behavior
```text
INSUFFICIENT_EVIDENCE
```
- **Abstained:** `True`
- **Refusal Reason:** `INSUFFICIENT_EVIDENCE`
- **Citations Emitted:** 0

### 3. Citations & Validator Findings
*No citations emitted. The model correctly abstained with `INSUFFICIENT_EVIDENCE` without attempting uncited hallucination.*

### 4. Retrieved Passages / Generation Context Available
Top context passages retrieved by hybrid search for this unanswerable question (7 included in context):
#### [Doc 1] `2611.14399#c0_0a3957a06f1d9b0c`
- **Paper:** *REAL Loss: Optimizing Real Expected Acceptance Length for Speculative Decoding* (`2611.14399`) | **Section:** `unknown`
```text
real loss : optimizing real expected acceptance length for speculative decoding yu tian the university of hong kong yutian23m @ connect. hku. hk...
```

#### [Doc 2] `2611.14399#c4_9cec247f7219d1d0`
- **Paper:** *REAL Loss: Optimizing Real Expected Acceptance Length for Speculative Decoding* (`2611.14399`) | **Section:** `Introduction`
```text
t = 1, while real reduces aggregate gradient variance by 52 – 58 % and generalizes better across serving temperatures. pure ce and real w / o ce also underperform real, showing that the real eal term and the auxiliary ce term each contribute to the ﬁnal result. these gains require only a change to the training loss, with no mod - iﬁcation to the dr...
```

#### [Doc 3] `2611.14399#c1_8eb9f1ba1a347d9e`
- **Paper:** *REAL Loss: Optimizing Real Expected Acceptance Length for Speculative Decoding* (`2611.14399`) | **Section:** `Abstract`
```text
speculative decoding accelerates llm inference by having a draft model propose multiple tokens for the target model to verify in one pass. the speedup is governed by the expected acceptance length ( eal ), yet standard training objectives such as cross - entropy, kl divergence, and total variation focus only on distribution matching or single - ste...
```

#### [Doc 4] `2611.14399#c2_cd65b9a096e3ab8b`
- **Paper:** *REAL Loss: Optimizing Real Expected Acceptance Length for Speculative Decoding* (`2611.14399`) | **Section:** `Introduction`
```text
speculative decoding accelerates large language model inference by letting a small draft model propose multiple tokens that the target model veri - ﬁes in one forward pass ( leviathan et al., 2023 ; chen et al., 2023 ). at a ﬁxed draft and veriﬁ - cation conﬁguration, its speedup is governed by the expected number of accepted draft tokens per round...
```

### 5. Human Evaluation Form (Marked PENDING)
```markdown
Question ID: U021
- **Answer Correctness:** `pending`  <!-- unanswerable_handled_correctly | hallucinated_answer | incorrect -->
- **Answer Completeness:** `pending` <!-- not_applicable | complete | partial -->
- **Evidence Supported:** `pending`  <!-- not_applicable | unsupported_claim | fully_supported -->
- **Citation Quality:** `pending`   <!-- not_applicable | accurate | inaccurate_offset -->
- **Abstention Appropriate:** `pending` <!-- appropriate_abstention | false_positive_refusal | failure_to_abstain -->
- **Degenerate Output:** `False`    <!-- True | False -->
- **Reviewer Notes:** ""
```

---

## Question 5 / 5 — [U024] (unanswerable)
**Topic:** video_qa_token_routing  
**Difficulty:** `medium`  
**Expected Answerability:** `unanswerable`

### 1. Benchmark Question & Ground Truth Classification
> **Question:** What exact pixel stride and spatial crop overlap percentage are used when generating complementary crops in the C2-Routing visual processing pipeline?

> **Why Unanswerable (Benchmark Specification):** Genuinely unanswerable across the entire 30-paper corpus. C2-Routing (2611.14476) is designed specifically for static visual question answering and image-text routing over frozen vision-language encoders. It contains no mechanism for video processing, temporal frame sampling, or cross-frame token merging.

- **Expected Answer:** `null` (Benchmark defines this question as having no valid answer in corpus)
- **Expected Evidence Chunks:** `[]` (Empty set; no valid supporting chunk exists in 30-paper corpus)

### 2. Model Generated Response & Abstention Behavior
```text
INSUFFICIENT_EVIDENCE
```
- **Abstained:** `True`
- **Refusal Reason:** `INSUFFICIENT_EVIDENCE`
- **Citations Emitted:** 0

### 3. Citations & Validator Findings
*No citations emitted. The model correctly abstained with `INSUFFICIENT_EVIDENCE` without attempting uncited hallucination.*

### 4. Retrieved Passages / Generation Context Available
Top context passages retrieved by hybrid search for this unanswerable question (6 included in context):
#### [Doc 1] `2611.14469#c17_7bc36c056758187a`
- **Paper:** *C$^2$-Routing: Complementary Cropping and Compression for Efficient Vision-Language Inference* (`2611.14469`) | **Section:** `Methodology`
```text
. 83 points. balanced - a ’ s largest gains are 3. 92 – 9. 16 points and losses 3. 03 – 4. 32 points ; safe - a ’ s are 2. 93 – 9. 65 and 1. 30 – 2. 21 points, respectively. both routing configurations have lower crossdataset variation than cares - f1024 on all three models, with safe configurations limiting the largest losses. cropvlm - f1024 reta...
```

#### [Doc 2] `2611.14440#c50_879d227231d9bfa6`
- **Paper:** *UGG: Unified Generative Geometry Model* (`2611.14440`) | **Section:** `Methodology`
```text
##ij = t −1 i tj, eij = ∆−1 ij ( et −1 i etj ). ( 14 ) following [ 44 ], we report ate = v u u t 1 n n−1 x i = 0 2, ( 15 ) rpet = v u u t 1 n −1 n−2 x i = 0 ( ei, i + 1 ) 2, ( 16 ) rper = v u u t 1 n −1 n−2 x i = 0 θ ( r ( ei, i + 1 ) ) 2, ( 17 ) where t ( e ) and r ( e ) are the translation and rotation components, and θ ( r ) = 180 π arccos ( ( t...
```

#### [Doc 3] `2611.14469#c15_8407371ba7525203`
- **Paper:** *C$^2$-Routing: Complementary Cropping and Compression for Efficient Vision-Language Inference* (`2611.14469`) | **Section:** `Methodology`
```text
budget restriction, the original - input and crop paths use a 1, 024 - token cap ; compression uses 256 - or 512 - token caps. m and a denote two router variants : the selection head uses shared image – question features in m and additionally receives a question - derived task category in a. we report safe and balanced configurations, prioritizing ...
```

#### [Doc 4] `2611.14469#c23_88398a834b16e211`
- **Paper:** *C$^2$-Routing: Complementary Cropping and Compression for Efficient Vision-Language Inference* (`2611.14469`) | **Section:** `Conclusion`
```text
we find that a visual - token cap alone substantially reduces computation with a small average performance loss. we therefore measure our method ’ s additional gains over capped original inputs. in this setting, we propose c2 - routing, which exploits the complementarity of cropping and compression to reduce computation and visual - token consumpti...
```

### 5. Human Evaluation Form (Marked PENDING)
```markdown
Question ID: U024
- **Answer Correctness:** `pending`  <!-- unanswerable_handled_correctly | hallucinated_answer | incorrect -->
- **Answer Completeness:** `pending` <!-- not_applicable | complete | partial -->
- **Evidence Supported:** `pending`  <!-- not_applicable | unsupported_claim | fully_supported -->
- **Citation Quality:** `pending`   <!-- not_applicable | accurate | inaccurate_offset -->
- **Abstention Appropriate:** `pending` <!-- appropriate_abstention | false_positive_refusal | failure_to_abstain -->
- **Degenerate Output:** `False`    <!-- True | False -->
- **Reviewer Notes:** ""
```

---
