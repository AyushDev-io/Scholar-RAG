# ScholarRAG — Consolidated Human Review Batches (Batches 1–3)

> Merged review packets for F001–F010 (Batch 1), M001–M020 (Batch 2), and U001–U025 (Batch 3).

---

## Contents

1. **Batch 1: Factual Single-Hop (F001–F010)** *(originally `review_batches/batch_01_F001_F010.md`)*
2. **Batch 2: Multi-Chunk Synthesis (M001–M020)** *(originally `review_batches/batch_02_M001_M020.md`)*
3. **Batch 3: Unanswerable & Distractor Questions (U001–U025)** *(originally `review_batches/batch_03_U001_U025.md`)*

---

## Part 1: Batch 1: Factual Single-Hop (F001–F010)

**Batch ID:** `batch_01_F001_F010`  
**Questions Included:** 10 Single-Hop Factual Questions (`F001` to `F010`)  
**Evaluation Status:** PENDING HUMAN REVIEW (All fields initialized to `pending`)  
**Reference Document:** [FINAL_PROJECT_EVALUATION_REPORT.md](../FINAL_PROJECT_EVALUATION_REPORT.md#10-human-review--pending-manual-validation)

---

### Question 1 / 10 — [F001] (single_hop)
**Topic:** Parameter-Efficient Fine-Tuning (PEFT) & LoRA  
**Primary Paper:** *A Margin Perspective on LoRA: Robustness to Catastrophic Forgetting and Adapter Merging (MaLoRA)* (`arXiv:2611.14397`)  
**Authors:** Ziqing Xu, Hancheng Min, Lachlan Ewen MacDonald, Salma Tarmoun et al.  

#### 1. Benchmark Question & Ground Truth
> **Question:** What is Low-Rank Adaptation (LoRA) and what efficiency benefits does it offer for large neural networks?

> **Gold Expected Answer:** LoRA is a parameter-efficient fine-tuning method for large neural networks that achieves strong task adaptation with minimal trainable parameters and low optimization cost.

**Gold Evidence Chunk IDs:** `2611.14397#c1_be58ee527444f3a2`

#### 2. Model Generated Answer (Full Generation Benchmark Record)
```text
Low-Rank Adaptation (LoRA) is a method for parameter-efficient fine-tuning of large neural networks, as described in [Doc 1 | ID: 2611.14397#c1_be58ee527444f3a2]. It achieves strong task adaptation with minimal trainable parameters and low optimization cost. Practitioners have observed two striking properties of LoRA: robustness to catastrophic forgetting and the ability to merge independently trained adapters into a single model that performs competitively across multiple tasks. LoRA addresses the challenge of traditional full fine-tuning, which updates all parameters of a pre-trained model, by augmenting pre-trained weight matrices with low-rank adapters. This augmentation allows for adaptation while keeping the pre-trained weights frozen, leading to a significant reduction in the number of trainable parameters and lowering the optimization cost. Therefore, LoRA offers substantial computational efficiency benefits for large neural networks. [Doc 1 | ID: 2611.14397#c1_be58ee527444f3a2]
```
- **Abstained:** `False`
- **Citations Detected:** 2 (Valid: 2, Invalid: 0)
- **Level 1 Citation Precision:** 100.0%
- **Level 2 Lexical Relevance Rate:** 50.0%

##### Citations Breakdown:
- `[Doc 1 | ID: 2611.14397#c1_be58ee527444f3a2]` $\rightarrow$ **VALID (Level 1)** | Level 2: `Overlap: 0.60`
  *Claim text:* "Low-Rank Adaptation (LoRA) is a method for parameter-efficient fine-tuning of large neural networks, as described in ."
- `[Doc 1 | ID: 2611.14397#c1_be58ee527444f3a2]` $\rightarrow$ **VALID (Level 1)** | Level 2: `Overlap: 0.00`
  *Claim text:* "[Doc 1 | ID: 2611.14397#c1_be58ee527444f3a2]"

#### 3. Factual Claim-to-Evidence Analysis
Below is the sentence-level breakdown of the generated answer mapped against source evidence:
- **Sentence 1:** "Low-Rank Adaptation (LoRA) is a method for parameter-efficient fine-tuning of large neural networks, as described in [Doc 1 | ID: 2611.14397#c1_be58ee527444f3a2]."
  - *Citations Attached:* Doc 1 (2611.14397#c1_be58ee527444f3a2)
  - *Evidence Support Status:* `pending human verification`
- **Sentence 2:** "It achieves strong task adaptation with minimal trainable parameters and low optimization cost."
  - *Citations Attached:* None
  - *Evidence Support Status:* `pending human verification (uncited claim)`
- **Sentence 3:** "Practitioners have observed two striking properties of LoRA: robustness to catastrophic forgetting and the ability to merge independently trained adapters into a single model that performs competitively across multiple tasks."
  - *Citations Attached:* None
  - *Evidence Support Status:* `pending human verification (uncited claim)`
- **Sentence 4:** "LoRA addresses the challenge of traditional full fine-tuning, which updates all parameters of a pre-trained model, by augmenting pre-trained weight matrices with low-rank adapters."
  - *Citations Attached:* None
  - *Evidence Support Status:* `pending human verification (uncited claim)`
- **Sentence 5:** "This augmentation allows for adaptation while keeping the pre-trained weights frozen, leading to a significant reduction in the number of trainable parameters and lowering the optimization cost."
  - *Citations Attached:* None
  - *Evidence Support Status:* `pending human verification (uncited claim)`
- **Sentence 6:** "Therefore, LoRA offers substantial computational efficiency benefits for large neural networks."
  - *Citations Attached:* None
  - *Evidence Support Status:* `pending human verification (uncited claim)`
- **Sentence 7:** "[Doc 1 | ID: 2611.14397#c1_be58ee527444f3a2]"
  - *Citations Attached:* Doc 1 (2611.14397#c1_be58ee527444f3a2)
  - *Evidence Support Status:* `pending human verification`

#### 4. Retrieved Context & Source Excerpts
Retrieved 10 chunks via Hybrid RRF ($k=60$). Context budget included 6 chunks (~3100 tokens):

##### [Doc 1] `2611.14397#c1_be58ee527444f3a2` **[★ GOLD EVIDENCE CHUNK]**
- **Paper:** *A Margin Perspective on LoRA: Robustness to Catastrophic Forgetting and Adapter Merging (MaLoRA)* (`arXiv:2611.14397`)
- **Section:** `Abstract`
```text
low - rank adaptation ( lora ) is the de facto method for parameter - efficient finetuning of large neural networks, achieving strong task adaptation with minimal trainable parameters and low optimization cost. beyond this efficiency, practitioners have observed two striking properties : robustness to catastrophic forgetting and the ability to merge independently trained adapters into a single model that performs competitively across multiple tasks. these properties are central to continual and multi - task learning, yet remain poorly understood. in this work, we provide a theoretical explanation through a unified margin - based perspective. we analyze lora in multiclass linear classification under a near - orthogonal task regime with ℓ2 - regularization, and characterize the optimal lora adapter across regularization regimes. our analysis shows that, in an intermediate regime of regularization parameters, the optimal adapter aligns with the max - margin solution on the fine - tuning data. building on this characterization, we derive two key consequences. first, we obtain closed - form expressions for the margins on pre - training and fine - tuning data, revealing a precise margin trade - off : the regularization parameter controls the balance between retention and adaptation. second, we analyze adapter merging, proving that merged models achieve positive margin on each task and deriving optimal mixing coefficients that balance margins across tasks and maximize the margin over their union. these results lead to a simple, training - free merging rule, which we term margin - based lora merging ( malora ). experiments on modern architectures and real datasets validate our theoretical predictions, showing that malora matches or outperforms several adapter - merging baselines across a range of vision and language classification tasks. 1
```

##### [Doc 2] `2611.14397#c2_e6be93fd596d0df2`
- **Paper:** *A Margin Perspective on LoRA: Robustness to Catastrophic Forgetting and Adapter Merging (MaLoRA)* (`arXiv:2611.14397`)
- **Section:** `Introduction`
```text
foundation models have transformed artificial intelligence across numerous domains. however, deploying these models in real - world applications typically requires fine - tuning on specialized datasets to meet accuracy, safety, and alignment requirements. traditional full fine - tuning, which updates all parameters of a pre - trained model, incurs substantial computational cost, including large memory footprints, long training times, and significant storage demands. low - rank adaptation ( lora ) [ hu et al., 2022 ] addresses this challenge by augmenting pre - trained weight matrices w with low - rank adapters b, a while keeping w frozen. empirically, lora matches the performance of full fine - tuning while training only a small fraction of the parameters. ∗correspondence : ziqingxu @ wharton. upenn. edu 40th conference on neural information processing systems ( neurips 2026 ). arxiv : 2611. 14397v1 [ cs. lg ] 10 nov 2026 while lora was originally introduced for its computational efficiency, practitioners have since identified two striking empirical properties. 1. robustness to catastrophic forgetting. in fine - tuning and continual learning, the degradation of performance on previously learned tasks after adapting to new ones ( a. k. a. catastrophic forgetting ) is a fundamental challenge [ mccloskey and cohen, 1989, kirkpatrick et al., 2017, ramasesh et al., 2021 ]. surprisingly, recent studies show that lora exhibits strong robustness to catastrophic forgetting, even after substantial adaptation [ wistuba et al., 2023, biderman et al., 2024, qiao and mahdavi, 2024 ]. this robustness makes lora particularly appealing for continual learning. 2. effective adapter merging. in multi - task settings, maintaining separate fine - tuned models for each task is storage - intensive. remarkably, lora adapters trained independently on different tasks can be merged ( e. g., via simple weighted averaging ) into a single adapter that performs well across all tasks [ huang et al., 2023, yadav et al., 2023, wang et al., 2024, yu et al., 2024, zhao et al., 2024 ]. this property enables flexible and efficient deployment. despite these empirical benefits, the theoretical mechanisms underlying lora ’ s robustness to catastrophic forgetting and its adapter merging capabilities remain poorly understood. in this work, we provide a unified theoretical explanation for
```

##### [Doc 3] `2611.14397#c62_12f2a398764c1b64`
- **Paper:** *A Margin Perspective on LoRA: Robustness to Catastrophic Forgetting and Adapter Merging (MaLoRA)* (`arXiv:2611.14397`)
- **Section:** `Related Work`
```text
full fine - tuning. full fine - tuning updates all parameters of the pretrained model, which is considerably less efficient in both computation and storage, whereas lora achieves adaptation through a compact low - rank parameterization. in the linear classification setting, the two approaches correspond to the following regularized objectives : min b, a l ( wpre + ba ; dft ) + λ 2 f + f, lora objective, ( 63 ) min w l ( w ; dft ) + λ 2 f, full fine - tuning objective. ( 64 ) beyond efficiency, the two formulations induce fundamentally different ( implicit ) biases. by exploiting the variational form of the nuclear norm [ recht et al., 2010 ], one can show that for any solution ( b∗, a∗ ) of ( 63 ), the induced update w λ lora is equivalently the solution of min w, rank ( w −wpre ) ≤r l ( w ; dft ) +, implicit bias of lora fine - tuning, ( 65 ) which highlights lora ’ s connection to nuclear - norm regularization under rank constraints. we refer the readers to jang et al. [ 2024 ] for the proof of the argument. understanding the consequences of this distinction between nuclear norm regularization and frobenius norm regularization remains an open direction for future work. importantly, our goal is not to compare lora and full fine - tuning, but to rigorously analyze why lora exhibits reduced forgetting and to provide principled guidance for selecting regularization parameters in adapter - based fine - tuning. 30 proof. our key observation is that when one computes the margin of w λ lora on the pre - training and fine - tuning datasets, only wpre or b∗ λa∗ λ is activated. this is because by theorem 3. 1, the product of the optimal lora adapters lies in the span of fine - tuning data, and by proposition g. 1 together with assumption 2. 1, wpre lies in the span of pre - training data. thus, under assumption 2. 1, b∗ λa∗ λx = 0 if x ∈dpre, and wprex = 0 if x ∈dft. in particular, γ ( wpre ; dft ) = 0, so adapt ( λ ) = γ ( w λ lora ; dft ). before proving that the margins take the structures shown in theorem e. 1,
```

##### [Doc 4] `2611.14397#c3_11417b6ebadbbb34`
- **Paper:** *A Margin Perspective on LoRA: Robustness to Catastrophic Forgetting and Adapter Merging (MaLoRA)* (`arXiv:2611.14397`)
- **Section:** `Introduction`
```text
yu et al., 2024, zhao et al., 2024 ]. this property enables flexible and efficient deployment. despite these empirical benefits, the theoretical mechanisms underlying lora ’ s robustness to catastrophic forgetting and its adapter merging capabilities remain poorly understood. in this work, we provide a unified theoretical explanation for both phenomena through a margin - based perspective. paper contributions. we study lora in multiclass linear classification under a near - orthogonal - task regime, in which fine - tuning samples are nearly orthogonal to one another and to the pre - training samples. in this setting, we characterize the global minimizer of the lora objective and use this characterization to analyze forgetting and adapter merging. compared with prior theoretical work on lora ( see appendix b ), our work makes the following contributions : • characterization of the optimal solution. we characterize the global minimizer of lora across different regularization regimes ( theorem 3. 1 ). in the high - penalty regime, the optimal adapter is zero. in the intermediate regime, the adapter aligns with the max - margin direction on the fine - tuning data. in the low - penalty regime, the adapter aligns with a non - max - margin classifier whose direction generally does not admit a simple closed form. nevertheless, we show that this direction converges to an interpretable limit as the regularization parameter tends to zero. • theory for reduced forgetting. we define forgetting as the reduction in margin on the pre - training data after fine - tuning, and derive closed - form expressions for the normalized margins on the pretraining data, the fine - tuning data, and their union ( theorem 3. 2 ). our analysis shows that these margins are governed by the regularization parameter and satisfy a precise trade - off : decreasing the regularization parameter increases the fine - tuning margin but also increases the frobenius - norm ratio of the adapter to the pre - trained weights, leading to greater forgetting. we further identify the regularization parameter that maximizes the margin on the union of pre - training and fine - tuning tasks, thereby optimally balancing retention and adaptation. • theory for adapter merging. under the intermediate - regime assumption for each task, we derive closed - form expressions for the margin of the merged model on every task ( theorem 3. 3 ). we show that the merged model attains strictly positive margin on each task, providing a theoretical explanation for the effectiveness of adapter merging. we also characterize, in closed form,
```

##### [Doc 5] `2611.14397#c31_f0749b4223ca7796`
- **Paper:** *A Margin Perspective on LoRA: Robustness to Catastrophic Forgetting and Adapter Merging (MaLoRA)* (`arXiv:2611.14397`)
- **Section:** `Introduction`
```text
1 2 preliminaries 2 2. 1 background on multiclass linear classification.................... 3 2. 2 pre - training and fine - tuning setup.......................... 3 2. 3 assumptions and their implications.......................... 4 3 main results 5 3. 1 global minimum of the lora objective....................... 5 3. 2 margin trade - off between forgetting and fine - tuning under lora adaptation.... 6 3. 3 margin characterization of merged lora models and optimal mixing coefficients. 7 4
```

##### [Doc 6] `2611.14397#c13_b82ce3d67535ecc8`
- **Paper:** *A Margin Perspective on LoRA: Robustness to Catastrophic Forgetting and Adapter Merging (MaLoRA)* (`arXiv:2611.14397`)
- **Section:** `Introduction`
```text
##s to the fine - tuning data : ∈dpre ∪dft, w λ lorax = wprex if x ∈dpre, b∗ λa∗ λx if x ∈dft. holds > 0. ( 10 ) this clean separation lets us decompose the normalized margin of w λ lora on each component dataset into a contribution from the relevant component ( either wpre or b∗ λa∗ λ ) and a relative - norm factor : γ ( w λ lora ; d ) = γ ( w ; d ) λ, ( w, d ) ∈ { ( wpre, dpre ), ( b∗ λa∗ λ, dft ) }. ( 11 ) the expression in ( 11 ) shows that the normalized margin on the combined dataset depends not only on the individual normalized margins of wpre and b∗ λa∗ λ on the dpre and dft respectively, but also on the relative frobenius norms of these components. in the following sections, we use ( 11 ) to derive closed - form expressions for the normalized margin on the combined dataset and to compute the optimal mixing coefficients for adapter merging. for clarity of presentation, we focus on the case = k and refer the reader to appendix e and appendix f for the full version of our results. 3. 2 margin trade - off between forgetting and fine - tuning under lora adaptation we now analyze catastrophic forgetting through the normalized margin. our goal is to characterize how the lora fine - tuned model trades off performance on the pre - training data and the fine - tuning 6 data as the regularization parameter varies, and to identify the regularization level that maximizes the margin on their union. for convenience, define γpre : = γ ( wpre ; dpre ), γft, λ : = γ ( b∗ λa∗ λ ; dft ). moreover, we define the adaptation to the fine - tuning data and forgetting on the pre - training data by adapt ( λ ) = γ w λ lora ; dft −γ ( wpre, dft ), forget ( λ ) : = γpre−γ w λ lora ; dpre. ( 12 ) based on these definitions, we now present the theorem. theorem 3. 2. adopt the setup of theorem 3. 1 under strict orthogonality, and assume = k ≥2. let γ∗ ft be the max normalized margin any linear
```

#### 5. Human Review Judgment Table
| Field | Judgment | Reviewer Guidelines / Options |
| :--- | :---: | :--- |
| **`answer_correct`** | `pending` | `yes` (factually true) / `partially` / `no` (factually incorrect) |
| **`answer_complete`** | `pending` | `yes` (fully answers question) / `partially` / `no` (missing required parts) |
| **`evidence_supported`** | `pending` | `yes` (strictly entailed by context) / `partially` / `no` (unsupported by context) |
| **`citation_quality`** | `pending` | `accurate` (correct sentence link) / `imprecise` / `unsupported` / `none` |
| **`abstention_appropriate`** | `pending` | `not_applicable` (model provided answer) |
| **`degenerate_output`** | `false` | `true` (empty or tag-only) / `false` (substantive explanatory output) |
| **`reviewer_notes`** | `pending` | *Record specific evidence quotations, omissions, or factual errors here.* |
| **`review_status`** | `pending` | Change to `reviewed` once evaluation is entered. |

---

### Question 2 / 10 — [F002] (single_hop)
**Topic:** LLM Inference Acceleration & Speculative Decoding  
**Primary Paper:** *REAL Loss: Optimizing Real Expected Acceptance Length for Speculative Decoding* (`arXiv:2611.14399`)  
**Authors:** Yu Tian et al.  

#### 1. Benchmark Question & Ground Truth
> **Question:** How does speculative decoding accelerate LLM inference during generation?

> **Gold Expected Answer:** Speculative decoding accelerates LLM inference by having a smaller draft model propose multiple tokens that the larger target model verifies in a single forward pass.

**Gold Evidence Chunk IDs:** `2611.14399#c1_8eb9f1ba1a347d9e`

#### 2. Model Generated Answer (Full Generation Benchmark Record)
```text
Speculative decoding accelerates LLM inference by having a draft model propose multiple tokens for the target model to verify in one forward pass [Doc 3 | ID: 2611.14399#c4_9cec247f7219d1d0]. This approach allows the target model to evaluate these proposals in parallel but accepts them sequentially, stopping at the first rejection. The speedup is governed by the expected acceptance length (EAL), which is the expected number of accepted draft tokens per round [Doc 3 | ID: 2611.14399#c4_9cec247f7219d1d0]. Standard training objectives like cross-entropy, KL divergence, and total variation focus on distribution matching or single-step overlap, which do not directly optimize EAL [Doc 6 | ID: 2611.14413#c0_4fc8292d24f5a312]. Real loss, a new training loss derived for speculative decoding, aims to optimize EAL directly by using path weights for unbiased estimation and Rao-Blackwellization for variance reduction [Doc 1 | ID: 2611.14399#c1_8eb9f1ba1a347d9e].
```
- **Abstained:** `False`
- **Citations Detected:** 4 (Valid: 3, Invalid: 1)
- **Level 1 Citation Precision:** 75.0%
- **Level 2 Lexical Relevance Rate:** 75.0%

##### Citations Breakdown:
- `[Doc 3 | ID: 2611.14399#c4_9cec247f7219d1d0]` $\rightarrow$ **VALID (Level 1)** | Level 2: `Overlap: 0.47`
  *Claim text:* "Speculative decoding accelerates LLM inference by having a draft model propose multiple tokens for the target model to verify in one forward pass ."
- `[Doc 3 | ID: 2611.14399#c4_9cec247f7219d1d0]` $\rightarrow$ **VALID (Level 1)** | Level 2: `Overlap: 0.77`
  *Claim text:* "The speedup is governed by the expected acceptance length (EAL), which is the expected number of accepted draft tokens per round ."
- `[Doc 6 | ID: 2611.14413#c0_4fc8292d24f5a312]` $\rightarrow$ **INVALID: Chunk ID mismatch: [Doc 6] is '2611.14399#c5_2070d38d0e5e9d47', but citation specified '2611.14413#c0_4fc8292d24f5a312'.** | Level 2: `Not evaluated`
  *Claim text:* "Standard training objectives like cross-entropy, KL divergence, and total variation focus on distribution matching or single-step overlap, which do not directly optimize EAL ."
- `[Doc 1 | ID: 2611.14399#c1_8eb9f1ba1a347d9e]` $\rightarrow$ **VALID (Level 1)** | Level 2: `Overlap: 0.74`
  *Claim text:* "Real loss, a new training loss derived for speculative decoding, aims to optimize EAL directly by using path weights for unbiased estimation and Rao-Blackwellization for variance reduction ."

#### 3. Factual Claim-to-Evidence Analysis
Below is the sentence-level breakdown of the generated answer mapped against source evidence:
- **Sentence 1:** "Speculative decoding accelerates LLM inference by having a draft model propose multiple tokens for the target model to verify in one forward pass [Doc 3 | ID: 2611.14399#c4_9cec247f7219d1d0]."
  - *Citations Attached:* Doc 3 (2611.14399#c4_9cec247f7219d1d0)
  - *Evidence Support Status:* `pending human verification`
- **Sentence 2:** "This approach allows the target model to evaluate these proposals in parallel but accepts them sequentially, stopping at the first rejection."
  - *Citations Attached:* None
  - *Evidence Support Status:* `pending human verification (uncited claim)`
- **Sentence 3:** "The speedup is governed by the expected acceptance length (EAL), which is the expected number of accepted draft tokens per round [Doc 3 | ID: 2611.14399#c4_9cec247f7219d1d0]."
  - *Citations Attached:* Doc 3 (2611.14399#c4_9cec247f7219d1d0)
  - *Evidence Support Status:* `pending human verification`
- **Sentence 4:** "Standard training objectives like cross-entropy, KL divergence, and total variation focus on distribution matching or single-step overlap, which do not directly optimize EAL [Doc 6 | ID: 2611.14413#c0_4fc8292d24f5a312]."
  - *Citations Attached:* Doc 6 (2611.14413#c0_4fc8292d24f5a312)
  - *Evidence Support Status:* `pending human verification`
- **Sentence 5:** "Real loss, a new training loss derived for speculative decoding, aims to optimize EAL directly by using path weights for unbiased estimation and Rao-Blackwellization for variance reduction [Doc 1 | ID: 2611.14399#c1_8eb9f1ba1a347d9e]."
  - *Citations Attached:* Doc 1 (2611.14399#c1_8eb9f1ba1a347d9e)
  - *Evidence Support Status:* `pending human verification`

#### 4. Retrieved Context & Source Excerpts
Retrieved 10 chunks via Hybrid RRF ($k=60$). Context budget included 8 chunks (~3100 tokens):

##### [Doc 1] `2611.14399#c1_8eb9f1ba1a347d9e` **[★ GOLD EVIDENCE CHUNK]**
- **Paper:** *REAL Loss: Optimizing Real Expected Acceptance Length for Speculative Decoding* (`arXiv:2611.14399`)
- **Section:** `Abstract`
```text
speculative decoding accelerates llm inference by having a draft model propose multiple tokens for the target model to verify in one pass. the speedup is governed by the expected acceptance length ( eal ), yet standard training objectives such as cross - entropy, kl divergence, and total variation focus only on distribution matching or single - step overlap. recent studies instead propose blocklevel training objectives, aiming to optimize eal directly. however, these objectives remain surrogates rather than exact formulations of eal. for example, some average later acceptance over target - distributed continuations rather than the veriﬁcation branches selected by accepted tokens, introducing a covariance gap that can reverse the gradient direction. we analyze this gap and derive real, a real eal training loss that uses path weights for unbiased estimation and rao – blackwellization for variance reduction. in a controlled loss - level comparison with a qwen3. 6 - 35b - a3b target and a domino drafter, real outperforms wtv, vsd, dblast, and the static lk baseline on probabilistic serving acceptance length across 9 task subsets and 5 evaluation seeds. these gains require only a change to the training loss, with no modiﬁcation to the drafter architecture or inference procedure, demonstrating the practicality of real eal training. a reference implementation of the real loss is available at https : / / github. com / king - ty / speculators / tree / real - loss. 1
```

##### [Doc 2] `2611.14399#c0_0a3957a06f1d9b0c`
- **Paper:** *REAL Loss: Optimizing Real Expected Acceptance Length for Speculative Decoding* (`arXiv:2611.14399`)
- **Section:** `unknown`
```text
real loss : optimizing real expected acceptance length for speculative decoding yu tian the university of hong kong yutian23m @ connect. hku. hk
```

##### [Doc 3] `2611.14399#c4_9cec247f7219d1d0`
- **Paper:** *REAL Loss: Optimizing Real Expected Acceptance Length for Speculative Decoding* (`arXiv:2611.14399`)
- **Section:** `Introduction`
```text
t = 1, while real reduces aggregate gradient variance by 52 – 58 % and generalizes better across serving temperatures. pure ce and real w / o ce also underperform real, showing that the real eal term and the auxiliary ce term each contribute to the ﬁnal result. these gains require only a change to the training loss, with no mod - iﬁcation to the drafter architecture or inference procedure, and improve average acceptance length across tasks and seeds, underscoring the practical signiﬁcance of our method. our contributions are : • we identify a structural bias in existing blocklevel surrogates and derive a covariance diagnostic that links the discarded branch dependence to potential gradient reversal. • we derive real, a real eal training loss based on an unbiased and differentiable branch estimator, using path weights to correct bias and rao – blackwellization to reduce variance, with changes limited to the training loss. • we show that real improves probabilistic serving acceptance length over all baselines across 9 task subsets and 5 seeds, demonstrating the effectiveness of real eal estimation. 2 preliminaries 2. 1 speculative decoding framework we consider standard chain speculative decoding ( leviathan et al., 2023 ; chen et al., 2023 ; xia et al., 2023 ) with stochastic rejection sampling, where chain refers to the causal dependence between consecutive draft positions, allowing implementations with a parallel backbone and a causal head. a frozen target model p and a trainable draft model qθ share a vocabulary v. each decoding round starts from a ﬁxed preﬁx h. the draft proposes up to γ tokens, which the target evaluates in parallel but accepts sequentially, stopping at the ﬁrst rejection. at step i, with preﬁx hi = ( h, y < i ), the draft proposes yi, i ( · | hi ), and the proposal is accepted with probability αi ( yi | hi ) = min 1, pi ( yi | hi ) qθ, i ( yi | hi ). ( 1 ) veriﬁcation stops at the ﬁrst rejection, after which the target emits a correction token and the round ends. let l ∈ { 0,..., γ } be the number of accepted draft tokens in a round, excluding the correction token. the expected acceptance length is jγ ( h, θ ) = e [ l ] = γ x k = 1 p (
```

##### [Doc 4] `2611.14399#c2_cd65b9a096e3ab8b`
- **Paper:** *REAL Loss: Optimizing Real Expected Acceptance Length for Speculative Decoding* (`arXiv:2611.14399`)
- **Section:** `Introduction`
```text
speculative decoding accelerates large language model inference by letting a small draft model propose multiple tokens that the target model veri - ﬁes in one forward pass ( leviathan et al., 2023 ; chen et al., 2023 ). at a ﬁxed draft and veriﬁ - cation conﬁguration, its speedup is governed by the expected number of accepted draft tokens per round, known as the expected acceptance length surrogate average, then multiply u v × exact multiply, then average u v [ u ] [ v ] [ uv ] figure 1 : two - step illustration of branch dependence. the surrogate averages before multiplying, while the exact objective multiplies before averaging. ( eal ). however, the dominant training objectives, such as cross - entropy and kl divergence, optimize token - level distribution matching rather than eal ( zhou et al., 2024 ), causing a gap between the training objective and the inference metric. acceptance - oriented objectives narrow this gap at different levels. single - step total variation losses optimize the one - step acceptance rate ( goel et al., 2024 ; samarin et al., 2026 ), while recent work extends this idea to block - level objectives that aim to optimize eal directly ( zou et al., 2026 ; karimi et al., 2026 ; li et al., 2026b ; liu et al., 2026 ; xia et al., 2026 ). for example, the end - to - end tv loss ( li et al., 2026b ) and the windowed total variation ( wtv ) objective of xia et al. ( 2026 ) multiply per - step average acceptance rates over the proposal window. however, this product form is a biased surrogate because an accepted token both extends the accepted pre - ﬁx and determines the preﬁx used to verify the next draft token. multiplying marginal acceptance rates discards information about which tokens survive veriﬁcation, so later acceptance is averaged over target - sampled paths rather than weighted by the propose - and - accept mass of the surviving branches, as shown in figure 1. this mismatch appears as cov ( bk, ak + 1 ), where bk is the path weight under target sampling and ak + 1 is the nextstep acceptance rate. the covariance can have either
```

##### [Doc 5] `2611.14399#c24_9fae5146e116ffbb`
- **Paper:** *REAL Loss: Optimizing Real Expected Acceptance Length for Speculative Decoding* (`arXiv:2611.14399`)
- **Section:** `Related Work`
```text
), use acceptance - oriented or variational surrogates ( karimi et al., 2026 ; zou et al., 2026 ), or adopt target - aligned training and diffusion - based rewards ( an et al., 2026 ; sandler et al., 2026 ; whalen et al., 2026 ). concurrent work includes edr, which minimizes exact expected decoding rounds using additional dynamic programming during training ( zhao and cai, 2026 ), bv loss, which targets acceptance under block veriﬁcation ( kim et al., 2026 ), and fredraft, which uses draft - generated rollouts with acceptance marginalization and an over - sampled - token penalty ( anonymous, 2026 ). real optimizes eal under standard token ver - iﬁcation by changing only the loss in the existing training pipeline, without being tied to a speciﬁc rollout or veriﬁcation method or incurring additional training overhead. 5. 3 other speculative decoding optimization methods other work optimizes serving through draft - target separation ( shi et al., 2025 ; park et al., 2025 ; zhang et al., 2026 ; kumar et al., 2026 ), veriﬁ - cation and speculation control ( sun et al., 2025 ; huang et al., 2025 ; liu et al., 2024b ), or treestructured proposals ( miao et al., 2024 ; chen et al., 2024 ; li et al., 2024a ; cai et al., 2024 ; wang et al., 2025 ; hu et al., 2026 ), which are orthogonal to our focus on the training objective. 6
```

##### [Doc 6] `2611.14399#c5_2070d38d0e5e9d47`
- **Paper:** *REAL Loss: Optimizing Real Expected Acceptance Length for Speculative Decoding* (`arXiv:2611.14399`)
- **Section:** `Introduction`
```text
emits a correction token and the round ends. let l ∈ { 0,..., γ } be the number of accepted draft tokens in a round, excluding the correction token. the expected acceptance length is jγ ( h, θ ) = e [ l ] = γ x k = 1 p ( l ≥k ), ( 2 ) where the second equality is the tail - sum identity. acceptance length is a proxy for speculative decoding speedup because longer accepted preﬁxes reduce target veriﬁcation rounds per generated token at a ﬁxed veriﬁcation conﬁguration. we write pi ( v ) and qi ( v ) for pi ( v | hi ) and qi ( v | hi ), suppressing the preﬁx hi for brevity, where v ranges over v and yi denotes the token sampled at position i. the propose - and - accept mass of token v at step i is mi ( v ) = qi ( v ) αi ( v ) = min { pi ( v ), qi ( v ) }, ( 3 ) and summing over the vocabulary gives the singlestep acceptance rate ai = x v∈v mi ( v ) = x v∈v min { pi ( v ), qi ( v ) } = 1 −tv ( pi, qi ), ( 4 ) 2 where tv is the total variation distance. a subtle but important point is the distribution of the accepted token. conditioned on acceptance, the token follows rθ ( v | hi, accept ) = mi ( v | hi ) ai ( hi ), ( 5 ) which normalizes the propose - and - accept mass and equals neither pi nor qi. an objective that averages over target trajectories without correcting for this selection can therefore weight future branches incorrectly. 2. 2 the windowed total variation objective the closest related work includes the end - to - end tv objective ( li et al., 2026b ) and the windowed total variation ( wtv ) objective of xia et al. ( 2026 ), which share a product - of - marginals form. ejwtv = " γ x k = 1 k y i = 1 ai ( hi ) #. ( 6 ) this objective multiplies per - step acceptance rates over the proposal window, approximating the survival probability without preserving the acceptedtoken distribution in equation ( 5 ). section 3. 1 derives its exact two - step gap and shows that it can reverse the gradient
```

##### [Doc 7] `2611.14413#c0_4fc8292d24f5a312`
- **Paper:** *Bits or permutations? Spending a fixed inference budget on weight precision or on option-order averaging in small local language models* (`arXiv:2611.14413`)
- **Section:** `unknown`
```text
bits or permutations? spending a fixed inference budget on weight precision or on option - order averaging in small local language models simulated low - bit quantization, option - order sensitivity and a compute - matched exchange rate ( qwen3 - 0. 6b and qwen3 - 1. 7b, four multiple - choice benchmarks ) mohammed nayeem khan mohammed. nayeem. khan @ intel. com mnknayeem @ gmail. com logesh l logesh. l @ intel. com aliyas ahmad misri aliyas. ahmad. misri @ intel. com intel corporation v0. 2 · 10 november 2026 · arxiv cs. ai ( cross - list cs. cl, cs. lg )
```

##### [Doc 8] `2611.14399#c25_3b08f0a6d74ca95c`
- **Paper:** *REAL Loss: Optimizing Real Expected Acceptance Length for Speculative Decoding* (`arXiv:2611.14399`)
- **Section:** `Conclusion`
```text
we have presented real, a real eal training loss based on an unbiased and differentiable branch estimator for stochastic rejection sampling, using path weights to restore the propose - andaccept branch structure and rao – blackwellization to reduce per - term variance. our covariance analysis explains why products of marginal acceptance rates can reverse the optimization direction. with only a change to training loss and no additional overhead, real achieves the best probabilistic acceptance length among the main compared objectives across 9 task subsets and 5 seeds at t = 1, demonstrating its effectiveness. 9 limitations the evaluation is limited to one target model, one drafter architecture, and one sampled data recipe to enable controlled comparisons ; broader evaluation across these settings is left for future work. the vsd and dblast comparisons use loss - level adaptations rather than full system reproductions, isolating the effect of the loss itself. our objective primarily targets probabilistic serving, and real is near - optimal under greedy serving. acknowledgments the author thanks jiale fu for insightful discussions, help with checking the mathematical derivations, and valuable suggestions on the organization and presentation of this work.
```

#### 5. Human Review Judgment Table
| Field | Judgment | Reviewer Guidelines / Options |
| :--- | :---: | :--- |
| **`answer_correct`** | `pending` | `yes` (factually true) / `partially` / `no` (factually incorrect) |
| **`answer_complete`** | `pending` | `yes` (fully answers question) / `partially` / `no` (missing required parts) |
| **`evidence_supported`** | `pending` | `yes` (strictly entailed by context) / `partially` / `no` (unsupported by context) |
| **`citation_quality`** | `pending` | `accurate` (correct sentence link) / `imprecise` / `unsupported` / `none` |
| **`abstention_appropriate`** | `pending` | `not_applicable` (model provided answer) |
| **`degenerate_output`** | `false` | `true` (empty or tag-only) / `false` (substantive explanatory output) |
| **`reviewer_notes`** | `pending` | *Record specific evidence quotations, omissions, or factual errors here.* |
| **`review_status`** | `pending` | Change to `reviewed` once evaluation is entered. |

---

### Question 3 / 10 — [F003] (single_hop)
**Topic:** General Machine Learning & NLP Applications  
**Primary Paper:** *Causal Concept Explanations for Deep Neural Models* (`arXiv:2611.14407`)  
**Authors:** Josh Rountree, Pulkit Verma, Oswin So, Chuchu Fan et al.  

#### 1. Benchmark Question & Ground Truth
> **Question:** Why are concept-based explanations considered important for autonomous neural systems?

> **Gold Expected Answer:** Concept-based explanations are important for the development, certification, and adoption of autonomous systems by making model reasoning interpretable.

**Gold Evidence Chunk IDs:** `2611.14407#c1_fc0fd6a87b0add08`

#### 2. Model Generated Answer (Full Generation Benchmark Record)
```text
Concept-based explanations are considered important for autonomous neural systems because they offer a way to structure decisions through human-interpretable concepts [Doc 1 | ID: 2611.14407#c2_6fef0a3adde2c456]. This structure aids in troubleshooting, certification, and auditing of the models [Doc 1 | ID: 2611.14407#c2_6fef0a3adde2c456]. Without such explanations, neural models remain black boxes, making it difficult for developers, testers, and users to understand the models' outputs [Doc 1 | ID: 2611.14407#c2_6fef0a3adde2c456]. The introduction of causal concept explanations aims to address this issue by aligning causal effects of concept-based explanations with the model's output [Doc 3 | ID: 2611.14407#c1_fc0fd6a87b0add08].
```
- **Abstained:** `False`
- **Citations Detected:** 4 (Valid: 4, Invalid: 0)
- **Level 1 Citation Precision:** 100.0%
- **Level 2 Lexical Relevance Rate:** 100.0%

##### Citations Breakdown:
- `[Doc 1 | ID: 2611.14407#c2_6fef0a3adde2c456]` $\rightarrow$ **VALID (Level 1)** | Level 2: `Overlap: 0.50`
  *Claim text:* "Concept-based explanations are considered important for autonomous neural systems because they offer a way to structure decisions through human-interpretable concepts ."
- `[Doc 1 | ID: 2611.14407#c2_6fef0a3adde2c456]` $\rightarrow$ **VALID (Level 1)** | Level 2: `Overlap: 0.50`
  *Claim text:* "This structure aids in troubleshooting, certification, and auditing of the models ."
- `[Doc 1 | ID: 2611.14407#c2_6fef0a3adde2c456]` $\rightarrow$ **VALID (Level 1)** | Level 2: `Overlap: 0.86`
  *Claim text:* "Without such explanations, neural models remain black boxes, making it difficult for developers, testers, and users to understand the models' outputs ."
- `[Doc 3 | ID: 2611.14407#c1_fc0fd6a87b0add08]` $\rightarrow$ **VALID (Level 1)** | Level 2: `Overlap: 0.50`
  *Claim text:* "The introduction of causal concept explanations aims to address this issue by aligning causal effects of concept-based explanations with the model's output ."

#### 3. Factual Claim-to-Evidence Analysis
Below is the sentence-level breakdown of the generated answer mapped against source evidence:
- **Sentence 1:** "Concept-based explanations are considered important for autonomous neural systems because they offer a way to structure decisions through human-interpretable concepts [Doc 1 | ID: 2611.14407#c2_6fef0a3adde2c456]."
  - *Citations Attached:* Doc 1 (2611.14407#c2_6fef0a3adde2c456)
  - *Evidence Support Status:* `pending human verification`
- **Sentence 2:** "This structure aids in troubleshooting, certification, and auditing of the models [Doc 1 | ID: 2611.14407#c2_6fef0a3adde2c456]."
  - *Citations Attached:* Doc 1 (2611.14407#c2_6fef0a3adde2c456)
  - *Evidence Support Status:* `pending human verification`
- **Sentence 3:** "Without such explanations, neural models remain black boxes, making it difficult for developers, testers, and users to understand the models' outputs [Doc 1 | ID: 2611.14407#c2_6fef0a3adde2c456]."
  - *Citations Attached:* Doc 1 (2611.14407#c2_6fef0a3adde2c456)
  - *Evidence Support Status:* `pending human verification`
- **Sentence 4:** "The introduction of causal concept explanations aims to address this issue by aligning causal effects of concept-based explanations with the model's output [Doc 3 | ID: 2611.14407#c1_fc0fd6a87b0add08]."
  - *Citations Attached:* Doc 3 (2611.14407#c1_fc0fd6a87b0add08)
  - *Evidence Support Status:* `pending human verification`

#### 4. Retrieved Context & Source Excerpts
Retrieved 10 chunks via Hybrid RRF ($k=60$). Context budget included 6 chunks (~3100 tokens):

##### [Doc 1] `2611.14407#c2_6fef0a3adde2c456`
- **Paper:** *Causal Concept Explanations for Deep Neural Models* (`arXiv:2611.14407`)
- **Section:** `Introduction`
```text
learned policies in autonomous systems are moving from research labs into high - stakes, real - world settings such as aviation [ pope et al., 2023, ward, 2023 ], driving [ phan - minh et al., 2023 ], and robotics [ tang et al., 2025 ]. this is also the case for perception models in safety - relevant settings such as medical imaging. in task and safety - critical domains such as these, interpretability is becoming a necessary component [ rudin, 2019, atakishiyev et al., 2025 ]. developers need it to troubleshoot [ kenny et al., 2026 ], testers need it to verify [ rountree et al., 2021, mahmud et al., 2024 ], and users need it to understand [ sanneman and shah, 2022 ]. yet many neural models remain black boxes : they are not interpretable in a way that is useful for people in the task at hand. concept - based interpretability offers promise by structuring decisions through human - interpretable concepts [ koh et al., 2020, echterhoff et al., 2024 ]. however, the link between concepts and outputs is typically correlational, not causal. a concept can activate alongside an output without being in the causal chain [ zhou et al., 2022 ]. an autonomous vehicle policy might activate a “ passenger pickup ” concept that has no causal bearing on the observed action. a bird classifier may activate 40th conference on neural information processing systems ( neurips 2026 ). arxiv : 2611. 14407v1 [ cs. lg ] 10 nov 2026 “ has red plumage ” on every image of a cardinal while its prediction is actually driven by “ has crest ”. the explanation appears correct but may mislead. to be useful for troubleshooting, certifying, and auditing, explanations must capture causal effects, i. e., the contribution of each concept to the output, isolated from concepts it co - occurs with [ pearl, 2012 ]. correlation, no matter how sophisticated, does not address such causal questions [ pearl, 2009 ]. for safety and task - critical deployment we must transition from correlation to causation. beyond quantifying causal effects, some concept representations themselves limit what explanations can convey. prior work typically represents concepts as scalars [ madumal et al., 2020, koh et al., 2020, kenny et al
```

##### [Doc 2] `2611.14407#c0_86d1e83819194c5d`
- **Paper:** *Causal Concept Explanations for Deep Neural Models* (`arXiv:2611.14407`)
- **Section:** `unknown`
```text
causal concept explanations for deep neural models josh rountree1, pulkit verma2, oswin so3, chuchu fan3, julie a. shah1 1computer science and artificial intelligence laboratory, mit 2indian institute of technology madras 3laboratory for information and decision systems, mit { rountree, oswinso, chuchu } @ mit. edu, pulkitv @ cse. iitm. ac. in, julie _ a _ shah @ csail. mit. edu
```

##### [Doc 3] `2611.14407#c1_fc0fd6a87b0add08` **[★ GOLD EVIDENCE CHUNK]**
- **Paper:** *Causal Concept Explanations for Deep Neural Models* (`arXiv:2611.14407`)
- **Section:** `Abstract`
```text
concept - based explanations in neural models are important for the development, certification, and adoption of autonomous systems. yet, interpretability remains correlational. without methods to guide and quantify causal relationships between explanations, a concept explanation can be provided without being necessary or sufficient for the observed output thereby appearing correct while misleading. we introduce causal concept wrapper network ( ccw - net ), the first use of interventional mediation analysis from fields such as economics, medicine, and epidemiology as a training objective to align causal effects of concept - based explanations with a model ’ s output. we further apply mediation analysis as an evaluation tool to quantify, per concept label combination, how much of any model ’ s output is causally attributable to each concept explanation. as a training objective, ccw - net shapes a model ’ s concept representations such that they are both necessary and sufficient for the outputs they are credited with and independent of other concepts ’ contributions. counterfactual concept representations anchor a set of causal alignment criteria : necessity, sufficiency, and independence. necessity drives irrelevant concept effects toward zero, sufficiency ensures relevant concept representations fully reconstruct a model ’ s output, and independence enforces the total effect decomposes linearly across concepts. we evaluate ccw - net across aircraft control, driving, and image classification. ccw - net provides a step toward concept - based explanations that are not merely interpretable, but quantifiably causal, supporting safer evaluation, certification, and deployment of transparent and trustworthy neural models. 1
```

##### [Doc 4] `2611.14483#c1_707cbe36a945bc91`
- **Paper:** *Mechanistic Interpretability Needs a Logic of Inference* (`arXiv:2611.14483`)
- **Section:** `Abstract`
```text
neural networks are increasingly studied not merely as predictive systems, but as complex systems whose internal computations are themselves objects of scientific inquiry. recent progress in mechanistic interpretability ( mi ) has made it possible to identify neurons, features, circuits, population structures, and dynamical patterns associated with model behavior. as these tools improve, attention is shifting from what can be observed inside a model to how those observations support mechanistic explanations. we examine the parallel efforts of neuroscience and mi to address this question and identify recurring inferential bottlenecks when inferring mechanisms from complex neural systems. we propose five principles and organize them into a recursive logic for a more rigorous procedure of mechanistic inference. these principles provide a framework that supports scientific discovery in two senses : it helps turn local interpretability findings into cumulative knowledge of mechanisms within models, and it makes those mechanisms sufficiently precise to generate testable hypotheses about domains beyond the models. evidence beyond mi is ultimately required to establish what model mechanisms reveal about the world. 1
```

##### [Doc 5] `2611.14483#c2_5e04d6e2e50acdff`
- **Paper:** *Mechanistic Interpretability Needs a Logic of Inference* (`arXiv:2611.14483`)
- **Section:** `Introduction`
```text
mechanistic interpretability ( mi ) research for artificial neural networks ( anns ) has generated remarkable advances in new methodologies over the past decades. these techniques are increasingly used to study internal representations and computations. however, the success of these observational tools has made the gap between seeing a feature and understanding the computation larger and more subtle. in earlier studies, researchers were tempted to conclude from probing that information is recoverable from a representation without showing that the model actually uses that information in its computations. likewise, interventions have been used to establish that a component is causally relevant without identifying the computational role that component plays [ sharkey et al., 2025 ]. recent works have attempted to address these concerns through high - level conceptual frameworks [ vilas et al., 2024 ] or localized practices [ geiger et al., 2025, joshi et al., 2026 ], but a general logic for moving from interpretability results to formal mechanistic claims remains missing. we address this gap by examining the parallel efforts of neuroscientists to understand the brain and mi researchers to understand anns. neuroscience has repeatedly confronted the same problem about what can be inferred from different kinds of observations about a neural system. over decades, broad questions about neural mechanisms were factorized into more precise questions that separate what a component represents from how information is organized across populations, transformed over stages, picked up by downstream neurons, and preserved across different implementations [ pouget et al., 2000, quian quiroga and panzeri, 2009, kriegeskorte and douglas, 2019, diedrichsen and kriegeskorte, 2017 ]. this thinking revealed a fundamental inferential bottleneck of connecting one ∗correspondence to : zhimin hu < zhu41 @ gatech. edu > 40th conference on neural information processing systems ( neurips 2026 ). workshop : interpretability for discovery. arxiv : 2611. 14483v1 [ cs. cl ] 10 nov 2026 p0 measurement choices constrain each inference candidate objects neuron feature circuit population geometry dynamics p1 which object? unit? dynamics? choose the explanatory object p2 is information used? probe model decodable used? test computational use p3 which operation? δy same effect f₁ f₂ perturbation identify the causal role p4 which dependencies? a b c a b c serial convergent recover organization p5 what is invariant
```

##### [Doc 6] `2611.14483#c4_b943d57fe814abc6`
- **Paper:** *Mechanistic Interpretability Needs a Logic of Inference* (`arXiv:2611.14483`)
- **Section:** `Introduction`
```text
##5 ). measurement conditions each of these inferences ( p0 ). our principles support mi as a science of discovery in two related senses. first, when neural networks are the object of study, the principles provide a recursive logic for turning local interpretability findings into more constrained and cumulative accounts of model mechanisms. second, models trained on scientific data can be analyzed mechanistically to produce knowledge beyond themselves. our framework explains how mi can identify precise candidate mechanisms, which can serve as sources of precise hypotheses and discriminating predictions about that domain. 2 a brief tour of mechanistic interpretability mi refers to a set of techniques for succinctly explaining the behavior of neural networks by reference to their internal representations and computations. these objects of explanation are the ‘ mechanisms ’. mi approaches differ in what they treat as the object of explanation. early work often focused on individual neurons or units. for example, simonyan et al. [ 2013 ], olah et al. [ 2017, 2018 ] identified units whose activations aligned with human - interpretable visual concepts. such findings are straightforward ; however, neural representations may not always align with individual neurons [ rigotti et al., 2013 ]. the possibility of distributed representations thus motivated the search for explanatory objects beyond individual neurons [ morcos et al., 2018 ]. 2 a newer approach is to recover alternative feature bases. sparse autoencoders ( saes ) learn sparse decompositions of model activations and can identify features that are more interpretable than individual neurons [ huben et al., 2024 ]. related approaches identify feature directions that can be intervened to steer model behaviors [ li et al., 2023 ]. however, such features do not constitute a unique decomposition of model activity [ leask et al., 2025 ] ; as mechanisms, they are underdetermined. circuit - level approaches instead ask how multiple components interact to implement a computation. for example, wang et al. [ 2023 ] identified a circuit of interacting attention heads underlying identification of the indirect objects of clauses. more recent work builds circuits over learned sparse features rather than raw model components, illustrating the insights offered by combining featureand circuit - level descriptions [ marks et al., 2025 ]. one level up in complexity are population - level analyses, which characterize the geometry and lowdimensional structure of activity across many units [ chung and abbott, 2021, hu et al., 2026, feng and steinhardt,
```

#### 5. Human Review Judgment Table
| Field | Judgment | Reviewer Guidelines / Options |
| :--- | :---: | :--- |
| **`answer_correct`** | `pending` | `yes` (factually true) / `partially` / `no` (factually incorrect) |
| **`answer_complete`** | `pending` | `yes` (fully answers question) / `partially` / `no` (missing required parts) |
| **`evidence_supported`** | `pending` | `yes` (strictly entailed by context) / `partially` / `no` (unsupported by context) |
| **`citation_quality`** | `pending` | `accurate` (correct sentence link) / `imprecise` / `unsupported` / `none` |
| **`abstention_appropriate`** | `pending` | `not_applicable` (model provided answer) |
| **`degenerate_output`** | `false` | `true` (empty or tag-only) / `false` (substantive explanatory output) |
| **`reviewer_notes`** | `pending` | *Record specific evidence quotations, omissions, or factual errors here.* |
| **`review_status`** | `pending` | Change to `reviewed` once evaluation is entered. |

---

### Question 4 / 10 — [F004] (single_hop)
**Topic:** General Machine Learning & NLP Applications  
**Primary Paper:** *Bits or permutations? Spending a fixed inference budget on weight precision or on option-order averaging in small local language models* (`arXiv:2611.14413`)  
**Authors:** Mohammed Nayeem Khan, Logesh L, Aliyas Ahmad Misri et al.  

#### 1. Benchmark Question & Ground Truth
> **Question:** How can local language models save memory according to the study on inference budgets?

> **Gold Expected Answer:** Local language models can save memory by storing weights in fewer bits through quantization.

**Gold Evidence Chunk IDs:** `2611.14413#c1_b202046c4419f5e9`

#### 2. Model Generated Answer (Full Generation Benchmark Record)
```text
According to the study on inference budgets, local language models can save memory by storing weights in fewer bits [Doc 1 | ID: 2611.14413#c1_b202046c4419f5e9]. Additionally, they can reduce sensitivity to the order of answer options by averaging a few reorderings of the options [Doc 1 | ID: 2611.14413#c1_b202046c4419f5e9].
```
- **Abstained:** `False`
- **Citations Detected:** 2 (Valid: 2, Invalid: 0)
- **Level 1 Citation Precision:** 100.0%
- **Level 2 Lexical Relevance Rate:** 100.0%

##### Citations Breakdown:
- `[Doc 1 | ID: 2611.14413#c1_b202046c4419f5e9]` $\rightarrow$ **VALID (Level 1)** | Level 2: `Overlap: 0.77`
  *Claim text:* "According to the study on inference budgets, local language models can save memory by storing weights in fewer bits ."
- `[Doc 1 | ID: 2611.14413#c1_b202046c4419f5e9]` $\rightarrow$ **VALID (Level 1)** | Level 2: `Overlap: 0.88`
  *Claim text:* "Additionally, they can reduce sensitivity to the order of answer options by averaging a few reorderings of the options ."

#### 3. Factual Claim-to-Evidence Analysis
Below is the sentence-level breakdown of the generated answer mapped against source evidence:
- **Sentence 1:** "According to the study on inference budgets, local language models can save memory by storing weights in fewer bits [Doc 1 | ID: 2611.14413#c1_b202046c4419f5e9]."
  - *Citations Attached:* Doc 1 (2611.14413#c1_b202046c4419f5e9)
  - *Evidence Support Status:* `pending human verification`
- **Sentence 2:** "Additionally, they can reduce sensitivity to the order of answer options by averaging a few reorderings of the options [Doc 1 | ID: 2611.14413#c1_b202046c4419f5e9]."
  - *Citations Attached:* Doc 1 (2611.14413#c1_b202046c4419f5e9)
  - *Evidence Support Status:* `pending human verification`

#### 4. Retrieved Context & Source Excerpts
Retrieved 10 chunks via Hybrid RRF ($k=60$). Context budget included 6 chunks (~3100 tokens):

##### [Doc 1] `2611.14413#c1_b202046c4419f5e9` **[★ GOLD EVIDENCE CHUNK]**
- **Paper:** *Bits or permutations? Spending a fixed inference budget on weight precision or on option-order averaging in small local language models* (`arXiv:2611.14413`)
- **Section:** `Abstract`
```text
local language models can save memory by storing weights in fewer bits, and they can reduce sensitivity to the order of answer options by averaging a few reorderings. we ask whether the first makes the second worse, and which is the cheaper way to spend a fixed budget. on qwen3 - 0. 6b and qwen3 - 1. 7b with simulated round - to - nearest weight quantization ( 8, 6, 4 and 3 bits, fp16 reference ), read from the logits of the letters a to d on arc - easy, arc - challenge, mmlu and hellaswag ( 300 items each ), 6 bits lose no accuracy against fp16 ( they score + 1. 8 ( + 1. 0 to + 2. 5 ) and + 0. 9 ( + 0. 3 to + 1. 5 ) points higher, which we do not explain ), and 8 bits change it by - 0. 7 ( - 1. 1 to - 0. 3 ) and - 0. 4 ( - 0. 7 to - 0. 2 ) points. at 4 bits the answer - slot skew rises from 0. 15 to 0. 53 ( 0. 6b ) and from 0. 07 to 0. 12 ( 1. 7b ) ; gaussian noise at the same weight snr gives 0. 15 and 0. 37 ( two draws ) and 0. 19 ( one draw ), so the control is inconclusive on whether rounding adds slot skew beyond equal - power noise. flip rates rise but stay below an accuracy - matched baseline of independent uniform errors. averaging four cyclic orders recovers + 12. 6 points at 4 bits for 0. 6b ( + 5. 3 at fp16 ). we price bits and passes in one machine - independent unit, weight bytes read times passes. in costmatched pairs, extra orders beat extra bits only when the weights have 6 or more bits, and the decision table reduces to : use 6 - bit weights and spend the rest of the budget on up to four orders, one pass each. everything is simulated on two small models with the simplest quantizer ; a title - level search found no earlier study of quantization together with option order. keywords : weight quantization ; option order sensitivity ; selection bias ; permutation averaging ; multiple - choice evaluation ; calibration ; compute - matched comparison ; local language models. key findings ( every number recomputed from the
```

##### [Doc 2] `2611.14469#c2_fb8ba9e890909cb4`
- **Paper:** *C$^2$-Routing: Complementary Cropping and Compression for Efficient Vision-Language Inference* (`arXiv:2611.14469`)
- **Section:** `Introduction`
```text
vision - language models ( vlms ) have made significant progress in visual understanding and multimodal reasoning [ 1, 15, 40 ]. however, the large number of visual tokens generated from images greatly increases computation and memory requirements during inference [ 13 ], raising deployment and usage costs. in the single - image questionanswering example in fig. 1 ( a ), qwen2. 5 - vl - 7b [ 1 ] encodes an image preprocessed to 700 × 1092 pixels into 975 visual tokens, accounting for 94. 1 % of the 1, 036 input tokens. reducing visual input while preserving task - relevant information is therefore important for lowering vlm deployment and usage costs. existing studies reduce visual computation primarily through internal visual token reduction or input image processing. visual token pruning and merging typically rely on model internals [ 5, 35, 36, 39 ], complicating adaptation across models and limiting their use in black - box settings. input - level methods process images through question - relevant cropping [ 3 ], dynamic whole - image resolution adjustment [ 2, 13 ], or spatially varying resampling [ 6 ]. however, cropping may discard necessary context, whereas compression may damage key details, limiting the applicability of either strategy alone across scenarios. a key finding of this study is that cropping and compression are suited to complementary scenarios, as illustrated in fig. 1 ( a, b ). when question - relevant information is concentrated in a small region, whole - image downsampling leaves fewer pixels to represent that region, potentially making answer - relevant details unrecognizable. cropping removes irrelevant background and increases the key region ’ s relative prominence, helping the model attend to and recognize the evidence. it can therefore reduce visual tokens and computation while improving accuracy. conversely, when relevant information spans a large area or is distributed across multiple locations, a crop that retains all relevant content typically removes little background and offers limited computational savings ; a tighter crop can discard necessary evidence and context. moderate whole - image downsampling can instead preserve recognizable evidence and spatial relationships, reducing visual tokens and computation while largely maintaining task performance. furthermore, as shown in fig. 1 ( c ), both cropping and compression can remove information needed to answer the question, degrading performance. the input - processing pipeline therefore requires a protection mechanism that falls back to the original input when the predicted risk of perfor - 1 ar
```

##### [Doc 3] `2611.14413#c0_4fc8292d24f5a312`
- **Paper:** *Bits or permutations? Spending a fixed inference budget on weight precision or on option-order averaging in small local language models* (`arXiv:2611.14413`)
- **Section:** `unknown`
```text
bits or permutations? spending a fixed inference budget on weight precision or on option - order averaging in small local language models simulated low - bit quantization, option - order sensitivity and a compute - matched exchange rate ( qwen3 - 0. 6b and qwen3 - 1. 7b, four multiple - choice benchmarks ) mohammed nayeem khan mohammed. nayeem. khan @ intel. com mnknayeem @ gmail. com logesh l logesh. l @ intel. com aliyas ahmad misri aliyas. ahmad. misri @ intel. com intel corporation v0. 2 · 10 november 2026 · arxiv cs. ai ( cross - list cs. cl, cs. lg )
```

##### [Doc 4] `2611.14469#c1_16dcfe75b087c8be`
- **Paper:** *C$^2$-Routing: Complementary Cropping and Compression for Efficient Vision-Language Inference* (`arXiv:2611.14469`)
- **Section:** `Abstract`
```text
visual question answering ( vqa ) imposes substantial computational overhead on vision - language models ( vlms ), motivating model - agnostic input reduction methods that can be readily applied across diverse vlms, including in black - box settings. simply enforcing a visualtoken cap reduces computation, but it can discard information needed to answer the question. a single reduction strategy also struggles to accommodate different scenarios. our key observation is that cropping and compression are complementary : cropping highlights small targets and local details, whereas whole - image compression better preserves context for large targets or distributed evidence. based on this observation, we propose c2 - routing, which adaptively selects cropping or compression according to the input image and question. since both strategies may still discard key information, we further design a safety gate that uses the predicted joint correctness distribution under original and reduced inputs to guide fallback and protect accuracy. to accommodate consumer gpu resource constraints, all training and evaluation experiments run on rtx 3090 gpus. to measure gains beyond token capping, we use full - image baselines with the same cap of 1, 024 visual tokens. we conduct extensive evaluation on three vlms and 18 datasets spanning local details, global scenes, scene text, and documents. with the visual budget already capped, c2 - routing further reduces end - to - end flops by 36. 53 % and visual tokens by 42. 36 % on average, with a mean relative task - score decrease of only 0. 77 %.
```

##### [Doc 5] `2611.14399#c2_cd65b9a096e3ab8b`
- **Paper:** *REAL Loss: Optimizing Real Expected Acceptance Length for Speculative Decoding* (`arXiv:2611.14399`)
- **Section:** `Introduction`
```text
speculative decoding accelerates large language model inference by letting a small draft model propose multiple tokens that the target model veri - ﬁes in one forward pass ( leviathan et al., 2023 ; chen et al., 2023 ). at a ﬁxed draft and veriﬁ - cation conﬁguration, its speedup is governed by the expected number of accepted draft tokens per round, known as the expected acceptance length surrogate average, then multiply u v × exact multiply, then average u v [ u ] [ v ] [ uv ] figure 1 : two - step illustration of branch dependence. the surrogate averages before multiplying, while the exact objective multiplies before averaging. ( eal ). however, the dominant training objectives, such as cross - entropy and kl divergence, optimize token - level distribution matching rather than eal ( zhou et al., 2024 ), causing a gap between the training objective and the inference metric. acceptance - oriented objectives narrow this gap at different levels. single - step total variation losses optimize the one - step acceptance rate ( goel et al., 2024 ; samarin et al., 2026 ), while recent work extends this idea to block - level objectives that aim to optimize eal directly ( zou et al., 2026 ; karimi et al., 2026 ; li et al., 2026b ; liu et al., 2026 ; xia et al., 2026 ). for example, the end - to - end tv loss ( li et al., 2026b ) and the windowed total variation ( wtv ) objective of xia et al. ( 2026 ) multiply per - step average acceptance rates over the proposal window. however, this product form is a biased surrogate because an accepted token both extends the accepted pre - ﬁx and determines the preﬁx used to verify the next draft token. multiplying marginal acceptance rates discards information about which tokens survive veriﬁcation, so later acceptance is averaged over target - sampled paths rather than weighted by the propose - and - accept mass of the surviving branches, as shown in figure 1. this mismatch appears as cov ( bk, ak + 1 ), where bk is the path weight under target sampling and ak + 1 is the nextstep acceptance rate. the covariance can have either
```

##### [Doc 6] `2611.14432#c17_a70cdbc69e3a31af`
- **Paper:** *One Policy for 100 Household Tasks: Our Solution for the 2026 BEHAVIOR Challenge* (`arXiv:2611.14432`)
- **Section:** `Introduction`
```text
long tasks is expensive : an episode runs for up to tens of minutes of wall time, and a simulator takes 6 – 9 minutes to boot. over the competition we ran around 9, 000 evaluation episodes, about 100m environment steps or nearly 1, 000 simulated hours ; we saved each run with its provenance, diagnostics and restorable scene checkpoints, so we could compare models, inspect failures and start follow - up experiments from recorded states. 7. 1 cloud infrastructure one record across clouds. we ran evaluations on local machines and two cloud platforms ( runpod, then nebius ) ; all runs were uploaded to one cloud bucket. a web portal indexes them automatically. each run carries a manifest with its full provenance : code revision and diff, simulator and package versions, all evaluator and serving arguments, and the checksum of the served checkpoint, which links the run to a model registry. rich data. recorded evaluations retain video and resource telemetry, plus per - step actions, observation and policy diagnostics, inference timing and bddl goal progress. we save the robot and all initialized scene objects, including sleeping and non - task objects, at the start, every 30 steps, and at termination. this gives recovery experiments a restorable scene near a failure while limiting storage and evaluation slowdown ; the tradeoff is that we can restore only saved steps. when an action creates new objects, as slicing does, we also save the scene description needed to rebuild them. restoration and review. these saved states can be loaded into a fresh simulator to replay part of a rollout or start a targeted recovery experiment. the portal lets people and coding agents find any model and episode, compare outcomes, watch the video next to the goal progress and leave timestamped comments. agent rollouts ( section 9 ) use the same store and viewer ( figure 7 ). scaling large evaluations. in the cloud, each gpu machine ran one policy server and six simulators, and a shared job queue, longest jobs first, kept all machines busy until the end, also when spot machines were preempted. a cpu - only head node requeued jobs after worker interruptions and uploaded completed runs. this mattered most for full evaluations : 100 tasks × 10 instances took about 20 hours on eight machines and cost about $ 300. between full evaluations, a local driver sampled the least - measured tasks for each newly published checkpoint. 7. 2 faster than real time on one gpu
```

#### 5. Human Review Judgment Table
| Field | Judgment | Reviewer Guidelines / Options |
| :--- | :---: | :--- |
| **`answer_correct`** | `pending` | `yes` (factually true) / `partially` / `no` (factually incorrect) |
| **`answer_complete`** | `pending` | `yes` (fully answers question) / `partially` / `no` (missing required parts) |
| **`evidence_supported`** | `pending` | `yes` (strictly entailed by context) / `partially` / `no` (unsupported by context) |
| **`citation_quality`** | `pending` | `accurate` (correct sentence link) / `imprecise` / `unsupported` / `none` |
| **`abstention_appropriate`** | `pending` | `not_applicable` (model provided answer) |
| **`degenerate_output`** | `false` | `true` (empty or tag-only) / `false` (substantive explanatory output) |
| **`reviewer_notes`** | `pending` | *Record specific evidence quotations, omissions, or factual errors here.* |
| **`review_status`** | `pending` | Change to `reviewed` once evaluation is entered. |

---

### Question 5 / 10 — [F005] (single_hop)
**Topic:** Audio & Multimodal Foundation Models  
**Primary Paper:** *Exploring Post-Hoc Disentanglement of Audio Foundation Models for Music Similarity* (`arXiv:2611.14415`)  
**Authors:** Lucas de Souza Brandão, Gabriel da Costa Merlin, Diego Furtado Silva et al.  

#### 1. Benchmark Question & Ground Truth
> **Question:** Which audio foundation models are noted for capturing general musical similarity in the post-hoc disentanglement study?

> **Gold Expected Answer:** CLAP, MuQ, and MERT are noted as audio foundation models that excel at capturing general musical similarity.

**Gold Evidence Chunk IDs:** `2611.14415#c1_6b259e36fd70cbdd`

#### 2. Model Generated Answer (Full Generation Benchmark Record)
```text
The audio foundation models noted for capturing general musical similarity in the post-hoc disentanglement study are clap, muq, and mert [Doc 4 | ID: 2611.14415#c1_6b259e36fd70cbdd].
```
- **Abstained:** `False`
- **Citations Detected:** 1 (Valid: 1, Invalid: 0)
- **Level 1 Citation Precision:** 100.0%
- **Level 2 Lexical Relevance Rate:** 100.0%

##### Citations Breakdown:
- `[Doc 4 | ID: 2611.14415#c1_6b259e36fd70cbdd]` $\rightarrow$ **VALID (Level 1)** | Level 2: `Overlap: 0.86`
  *Claim text:* "The audio foundation models noted for capturing general musical similarity in the post-hoc disentanglement study are clap, muq, and mert ."

#### 3. Factual Claim-to-Evidence Analysis
Below is the sentence-level breakdown of the generated answer mapped against source evidence:
- **Sentence 1:** "The audio foundation models noted for capturing general musical similarity in the post-hoc disentanglement study are clap, muq, and mert [Doc 4 | ID: 2611.14415#c1_6b259e36fd70cbdd]."
  - *Citations Attached:* Doc 4 (2611.14415#c1_6b259e36fd70cbdd)
  - *Evidence Support Status:* `pending human verification`

#### 4. Retrieved Context & Source Excerpts
Retrieved 10 chunks via Hybrid RRF ($k=60$). Context budget included 7 chunks (~3100 tokens):

##### [Doc 1] `2611.14415#c2_4ab130bee5528f0a`
- **Paper:** *Exploring Post-Hoc Disentanglement of Audio Foundation Models for Music Similarity* (`arXiv:2611.14415`)
- **Section:** `Introduction`
```text
musical similarity is inherently multi - faceted, as two tracks can be perceived as similar because they share characteristics such as genre, instrumentation, or emotional tone. capturing this multiplicity requires representations rich enough to encode all these facets at once, making recent audio foundation models like clap [ 1 ], muq [ 2 ], and mert [ 3 ] natural candidates. learned from largescale pretraining, these foundation models excel at capturing overall musical similarity. indeed, they capture perceptually dominant features like melody, closely aligning with human similarity judgments [ 4 ]. however, because these models collapse distinct musical characteristics into a single undifferentiated latent space, they lack disentanglement. in other words, the embedding cannot isolate or independently manipulate individual similarity factors. this makes it difficult to perform fine - grained tasks, such as retrieving tracks that match on one specific attribute, such as instrumentation, while differing on others. it also hin - © l. brandao, g. merlin, and d. silva. licensed under a creative commons attribution 4. 0 international license ( cc by 4. 0 ). attribution : l. brandao, g. merlin, and d. silva, “ exploring post - hoc disentanglement of audio foundation models for music similarity ”, in proc. of the 2nd latin american music information retrieval workshop, belo horizonte, brazil, 2026. ders the ability to explain why two tracks were retrieved as similar in the first place [ 5 ]. disentangling these factors is essential not only for model interpretability, but also for building controllable music retrieval systems [ 6 ]. conditional similarity networks ( csn ) [ 7 ] offer a disentanglement mechanism by learning masks that gate the embedding space provided by a backbone model according to a chosen musical factor. csn and related conditional or attribute - specific embedding approaches have already been applied to music similarity, exploring different learning objectives and architectures for disentangled similarity. specifically, existing methods condition subspaces on factors like genre, mood, instrumentation [ 6 ], key, tempo, era [ 8 ], and structure representations across different hierarchy levels [ 9 ]. furthermore, recent approaches extend these disentangled similarity spaces to specific instrumental parts from mixed signals [ 10 ]. these works, however, train their backbones directly from scratch on audio features. this approach discards the knowledge already captured by large pre
```

##### [Doc 2] `2611.14415#c3_5e5883b3530cb469`
- **Paper:** *Exploring Post-Hoc Disentanglement of Audio Foundation Models for Music Similarity* (`arXiv:2611.14415`)
- **Section:** `Introduction`
```text
[ 8 ], and structure representations across different hierarchy levels [ 9 ]. furthermore, recent approaches extend these disentangled similarity spaces to specific instrumental parts from mixed signals [ 10 ]. these works, however, train their backbones directly from scratch on audio features. this approach discards the knowledge already captured by large pretrained foundation models and requires computational resources that are not always accessible. this raises the question of whether disentanglement can instead be accomplished post hoc by adapting or masking an embedding space from a pretrained model, rather than training a disentangled representation from scratch. in this work, we empirically study post - hoc disentangled representation learning for musical similarity built on pretrained audio foundation models ( clap, muq, and mert ). we begin with csn, adapting it to gate the pretrained embedding space into attribute - conditioned subspaces for genre, instrument, and mood without touching the backbone, and systematically explore different lightweight strategies to adapt and mask the embedding space. we evaluate disentanglement across two datasets to assess generalization beyond the training distribution. we investigate the impact of adding trainable parameters to adapt the embedding under different masking and pooling regimes, aiming to obtain representations that are both disentangled and effective for similarity retrieval without requiring heavy retraining.
```

##### [Doc 3] `2611.14415#c0_ed0401d2cad1dd4c`
- **Paper:** *Exploring Post-Hoc Disentanglement of Audio Foundation Models for Music Similarity* (`arXiv:2611.14415`)
- **Section:** `unknown`
```text
exploring post - hoc disentanglement of audio foundation models for music similarity lucas de souza brandao universidade de sao paulo lucasouza @ usp. br gabriel da costa merlin universidade de sao paulo gabrielcmerlin @ usp. br diego furtado silva universidade de sao paulo diegofsilva @ usp. br
```

##### [Doc 4] `2611.14415#c1_6b259e36fd70cbdd` **[★ GOLD EVIDENCE CHUNK]**
- **Paper:** *Exploring Post-Hoc Disentanglement of Audio Foundation Models for Music Similarity* (`arXiv:2611.14415`)
- **Section:** `Abstract`
```text
audio foundation models like clap, muq, and mert excel at capturing general musical similarity. on the other hand, their entangled latent spaces limit interpretability and fine - grained attribute control. conditional similarity networks ( csn ) address this by pairing a backbone representation model with learned masks that gate the embedding space into attribute - specific subspaces. however, existing methods train the backbone from scratch, rather than leveraging pretrained foundation models. we instead present a systematic study of post - hoc disentanglement, adapting csn to gate frozen pretrained embeddings. we evaluate adding trainable parameters to adapt the embedding under different masking and pooling regimes across two datasets. our findings show that minimal adaptation capacity is sufficient for post - hoc gating to improve both attribute - specific disentanglement and overall retrieval performance, while pooling, masking, and depth choices yield limited additional gains.
```

##### [Doc 5] `2611.14415#c15_a82bcd62f193ec0a`
- **Paper:** *Exploring Post-Hoc Disentanglement of Audio Foundation Models for Music Similarity* (`arXiv:2611.14415`)
- **Section:** `Conclusion`
```text
in this work, we present a post - hoc strategy to disentangle representations from frozen audio foundation models ( clap, muq, and mert ) for attribute - conditioned music similarity retrieval using conditional similarity networks. we evaluate the addition of trainable parameters to adapt the embeddings and test different pooling methods and masking regimes across two datasets. we find that the original embeddings are highly entangled and redundant, allowing high triplet accuracy across all conditions using any third of the representation. we show that introducing even minimal adaptation capacity improves both triplet accuracy and disentanglement, whereas direct mask training without additional parameters performs poorly. other architectural variations yield inconclusive results. specifically, these disentanglement gains arise primarily from suppressing cross - attribute interference rather than from improving performance on the corresponding similarity condition. overall, our findings show that post - hoc disentanglement training is a promising strategy for effectively adapting frozen foundation models to attribute - based music retrieval without backbone retraining. 6. acknowledgments this study was financed, in part, by the sao paulo research foundation ( fapesp ), brasil. process number 2025 / 07753 - 1 and process number 2024 / 13907 - 9.
```

##### [Doc 6] `2611.14415#c12_c5225504fb266265`
- **Paper:** *Exploring Post-Hoc Disentanglement of Audio Foundation Models for Music Similarity* (`arXiv:2611.14415`)
- **Section:** `Results`
```text
mean + learned mask 3. 46 ± 0. 53 4. 27 ± 0. 48 4. 55 ± 0. 19 6. 25 ± 0. 41 6. 56 ± 0. 31 5. 27 ± 0. 54 mlp + attention + fixed mask 4. 70 ± 0. 27 5. 77 ± 0. 43 2. 40 ± 0. 31 2. 84 ± 0. 71 7. 08 ± 0. 18 5. 93 ± 0. 59 mlp + attention + learned mask 6. 29 ± 1. 24 4. 59 ± 0. 40 4. 54 ± 0. 23 5. 83 ± 0. 26 6. 64 ± 0. 25 4. 93 ± 0. 42 table 2. average specificity performance of all masks and runs of the evaluated configurations across the jamendo and mtt datasets. values are reported as mean ± run standard deviation, in percentages. bold marks the best mean values. applies no adaptation, generally yields little to no improvement and can even underperform the baseline, while the one layer and mlp modules yield substantially larger gains. thus, post - hoc disentanglement training can improve general similarity retrieval performance. however, neither the choice of adaptation module, pooling method, nor masking regime shows a consistent effect. these findings highlight the importance of adding trainable adaptation parameters and indicate that masking alone is insufficient to reshape the representation for improved retrieval. model mask jamendo mtt inst. genre mood inst. genre mood clap none 73. 2 75. 5 66. 4 73. 7 86. 2 64. 8 inst. 74. 1 ↑ 71. 3 ↓ 63. 7 ↓ 73. 9 ↑ 81. 0 ↓ 58. 2 ↓ genre 71. 6 ↓ 76. 8 ↑ 65. 2 ↓ 71. 3 ↓ 86. 5 ↑ 63. 5 ↓ mood 65. 6 ↓ 69. 6 ↓ 67. 2 ↑ 70. 1 ↓ 81. 3 ↓ 70. 3 ↑ mert none 69. 2 71. 7 64. 2 65. 8 79. 6 63. 6 inst. 69. 8 ↑ 68. 0 ↓ 61. 5 ↓ 64. 9 ↓ 75. 7 ↓ 59. 2 ↓ genre 69. 0 ↓ 72. 2 ↑ 63. 3 ↓ 64. 8 ↓ 80. 0 ↑ 61. 5 ↓ mood 63. 4 ↓ 66. 6 ↓ 64. 0 ↓ 62. 4 ↓ 73. 0 ↓ 66. 0 ↑ muq none 68.
```

##### [Doc 7] `2611.14397#c22_b12ee5361777c7fa`
- **Paper:** *A Margin Perspective on LoRA: Robustness to Catastrophic Forgetting and Adapter Merging (MaLoRA)* (`arXiv:2611.14397`)
- **Section:** `Methodology`
```text
work. first, our analysis relies on simplifying assumptions, most notably near - orthogonal task structure ( assumption 2. 1 ) and balanced class sizes in the fine - tuning data. these assumptions enable a sharp closed - form characterization, but they also limit the scope of the theory. an important direction for future work is to relax them and study lora under more general data distributions and pre - training conditions. second, experiments applying malora to nonlinear models provide empirical support for the practical usefulness of our merging rule beyond multiclass linear classification. these findings motivate extending the margin - based theoretical analysis to nonlinear adaptation. third, our theory characterizes margins on the training datasets ; establishing corresponding generalization or test - risk guarantees requires further analysis. acknowledgments and disclosure of funding ziqing xu, lachlan ewen macdonald, salma tarmoun, and rene vidal acknowledge support from nsf grant 2031985, simons foundation grant 814201 ( theorinet ), onr muri 503405 - 78051, and university of pennsylvania startup funds. enrique mallada acknowledges support from nsf global centers grant 2330450 and doe office of science ( ascr ) award 826565. hancheng min acknowledges support from the science and technology commission of shanghai municipality through the shanghai pujiang programme ( grant 25pja070 ) and shanghai jiao tong university startup funds.
```

#### 5. Human Review Judgment Table
| Field | Judgment | Reviewer Guidelines / Options |
| :--- | :---: | :--- |
| **`answer_correct`** | `pending` | `yes` (factually true) / `partially` / `no` (factually incorrect) |
| **`answer_complete`** | `pending` | `yes` (fully answers question) / `partially` / `no` (missing required parts) |
| **`evidence_supported`** | `pending` | `yes` (strictly entailed by context) / `partially` / `no` (unsupported by context) |
| **`citation_quality`** | `pending` | `accurate` (correct sentence link) / `imprecise` / `unsupported` / `none` |
| **`abstention_appropriate`** | `pending` | `not_applicable` (model provided answer) |
| **`degenerate_output`** | `false` | `true` (empty or tag-only) / `false` (substantive explanatory output) |
| **`reviewer_notes`** | `pending` | *Record specific evidence quotations, omissions, or factual errors here.* |
| **`review_status`** | `pending` | Change to `reviewed` once evaluation is entered. |

---

### Question 6 / 10 — [F006] (single_hop)
**Topic:** Audio & Multimodal Foundation Models  
**Primary Paper:** *Earlybird: Predictive Streaming Speech Recognition in 29M Parameters* (`arXiv:2611.14421`)  
**Authors:** Sahil Mahendrakar et al.  

#### 1. Benchmark Question & Ground Truth
> **Question:** What is the typical output latency for streaming speech recognizers when a speaker finishes a word?

> **Gold Expected Answer:** Streaming speech recognizers typically output a word 90 to 400 ms after the speaker has finished it.

**Gold Evidence Chunk IDs:** `2611.14421#c1_66491bb334a92fb6`

#### 2. Model Generated Answer (Full Generation Benchmark Record)
```text
INSUFFICIENT_EVIDENCE
```
- **Abstained:** `True`
- **Refusal Reason Token:** `INSUFFICIENT_EVIDENCE`
- **Citations Detected:** 0 (Valid: 0, Invalid: 0)
- **Level 1 Citation Precision:** 0.0%
- **Level 2 Lexical Relevance Rate:** 0.0%

#### 3. Factual Claim-to-Evidence Analysis
*The model abstained with `INSUFFICIENT_EVIDENCE`. Reviewer should examine whether the retrieved source context below actually contained sufficient facts to answer the question.*

#### 4. Retrieved Context & Source Excerpts
Retrieved 10 chunks via Hybrid RRF ($k=60$). Context budget included 7 chunks (~3100 tokens):

##### [Doc 1] `2611.14421#c1_66491bb334a92fb6` **[★ GOLD EVIDENCE CHUNK]**
- **Paper:** *Earlybird: Predictive Streaming Speech Recognition in 29M Parameters* (`arXiv:2611.14421`)
- **Section:** `Abstract`
```text
streaming speech recognizers output a word only after the speaker has finished it, typically 90 – 400 ms later. for a voice agent every millisecond counts : the sooner the words are outputted, the sooner the agent can start a search or plan its reply. we present earlybird, a 29m - parameter streaming recognizer ( 16. 8 mb at 4 bits ). earlybird learns from audio cut off at random points, including partway through a word, and is asked to predict every word that is due by then in full, plus a guess of the next two words. its raw token probabilities give a confidence for every word including the one still being spoken. on clean audiobook speech ( librispeech test - clean ), the median word is predicted correctly 90 ms before the speaker finishes it, while released streaming models get it 90 to 400 ms after it ends. earlybird is the earliest on all six test sets we time, covering audiobooks, ted talks, public speech, earnings calls, and synthetic speech. on the same audiobooks, 69 % of words are predicted correctly before they end, against 3 – 25 % for the other models. for words still being spoken, confidence is calibrated, with an expected calibration error ( ece ) of 3. 7 to 5. 5. on the eight english open asr leaderboard sets, it is more accurate than moonshine tiny on every set and roughly ties whistle, a model of the same size. 1
```

##### [Doc 2] `2611.14421#c2_a26a4abb7c338626`
- **Paper:** *Earlybird: Predictive Streaming Speech Recognition in 29M Parameters* (`arXiv:2611.14421`)
- **Section:** `Introduction`
```text
a spoken request to a voice agent reaches the agent as text. with a streaming recognizer, each word of that text arrives a few hundred milliseconds after the speaker finished saying it. for a voice agent, that delay is time it could have spent starting a search or planning a reply while the speaker is still talking. people listening to speech do not wait for the end of a word to know what it is. most words can be recognized from their first few phonemes in context, and the next word is often predictable. we ask whether a small on - device recognizer can do the same : predict each word from its first sounds, guess the word after it, and say how sure it is. earlybird trains on utterances cut off at random 80 ms steps, which is exactly the position a streaming model is in at each update. the target is every word that is due at that point, written in full even if its audio has only begun, followed by an end marker and the next two words of the transcript as a guess. because the targets for successive cut points only ever extend one another, the model also learns not to output what it will later take back. every word it outputs carries the product of its token probabilities as a confidence. our contributions are : • a training recipe that turns a released streaming recognizer ( moonshine streaming tiny [ 1, 2 ] ) into one that predicts words correctly before they end, with no change to the architecture and no future audio ( section 3 ). • a measurement of earliness, stability and accuracy against released streaming models run with their own code, on six test sets with per - word timings ( section 5. 2 ). 1 arxiv : 2611. 14421v1 [ cs. sd ] 10 nov 2026 • a 16. 8 mb 4 - bit release scored on the open asr leaderboard ’ s english sets ( section 5. 3 ). • evidence that the model ’ s raw confidence is calibrated for words still being spoken and for guessed next words ( section 5. 5 ). 2
```

##### [Doc 3] `2611.14421#c3_74beb74e361f4f9c`
- **Paper:** *Earlybird: Predictive Streaming Speech Recognition in 29M Parameters* (`arXiv:2611.14421`)
- **Section:** `Related Work`
```text
predicting words before they are spoken. zink et al. [ 3 ] train an offline encoder - decoder to predict words in masked audio at the end of an utterance ( “ predictive speech recognition ” ) and report useful predictions up to about 300 ms before the utterance ends. yusuf et al. [ 4 ] define speculative speech recognition, in which a language model prompted with audio runs ahead of a streaming recognizer. baumann and schlangen [ 5 ] predict the remaining duration of the current word for an incremental dialogue system. earlybird differs in putting prediction inside a small streaming recognizer, training on random cut points rather than only the utterance end, and reporting calibration and stability alongside earliness. using early partial results. chang et al. [ 6 ] prefetch downstream responses from partial hypotheses and save about 200 ms when the final result matches. schwarz et al. [ 7 ] predict whole utterances from partial ones to cut assistant latency. both depend on how early and how stable partial text is, which earlybird improves. low - latency streaming recognition. work such as fastemit [ 8 ] reduces how long a transducer waits before emitting a token, and localagreement [ 9 ] turns an offline model into a streaming one by committing text that consecutive passes agree on. these methods reduce delay toward the end of the word. earlybird aims to predict the word correctly before it ends. 3
```

##### [Doc 4] `2611.14421#c14_5d10e2ff3077c03f`
- **Paper:** *Earlybird: Predictive Streaming Speech Recognition in 29M Parameters* (`arXiv:2611.14421`)
- **Section:** `Conclusion`
```text
training a small streaming recognizer on audio cut off at random points, with whole words as targets, is enough to make it predict words correctly before the speaker finishes them, with a confidence an application can act on. the resulting model is 16. 8 mb, runs about twice as fast as real time on one cpu thread, and is about as accurate as other models of its size. on librispeech clean, its median word is predicted correctly 90 ms before it ends, while released streaming models get it 90 – 400 ms after, and it is the earliest model on all six test sets. 69 % of audiobook words are predicted correctly before they end, and for words still being spoken its confidence is calibrated, with an expected calibration error of 3. 7 to 5. 5. on the eight english open asr leaderboard sets it is more accurate than moonshine tiny on every set and roughly ties whistle, a model of the same size. weights and a loader are released under the mit license at https : / / huggingface. co / sahilmahendrakar / earlybird - 29m. 7 30 40 50 60 70 80 90 100 0 20 40 60 80 100 stated confidence ( % ) right ( % ) perfect librispeech ted - lium people ’ s speech synthetic figure 3 : reliability of the confidence on words still being spoken : every transcript word on screen whose reference word has not ended, with all words before it right, at every 80 ms step, 200 utterances per set. librispeech ted - lium people ’ s speech synthetic words still being spoken : ece 4. 3 3. 7 5. 5 3. 7 right ( % ) 78. 8 75. 3 66. 9 69. 0 every transcript word : ece 4. 3 4. 7 1. 4 4. 0 first guessed word : ece 0. 8 1. 2 3. 7 1. 1 second guessed word : ece 2. 0 3. 4 4. 4 2. 1 table 6 : expected calibration error ( points, 10 bins ) of earlybird ’ s raw confidence. no calibration step is applied.
```

##### [Doc 5] `2611.14421#c7_d0147efd61b1a69e`
- **Paper:** *Earlybird: Predictive Streaming Speech Recognition in 29M Parameters* (`arXiv:2611.14421`)
- **Section:** `Methodology`
```text
( whistle : about 200 clips per set ), with earlybird at 4 bits. latency is on the same 67 librispeech clean utterances for every model except parakeet, which was re - decoded every 240 ms on 150 other utterances ( earlybird : −80 ms on those ). hollow : published leaderboard wer. stays unchanged until the end of the utterance. its word latency is that time relative to the word ’ s acoustic end ; negative means before the speaker finishes it. we also count revisions ( words taken back ) per spoken word and word error rate ( wer ) of the final transcript. confidence is scored with expected calibration error ( ece ) [ 16 ] over 10 equal - width bins. every model is scored on the same utterances within each set. unless stated otherwise, earlybird results are for the full - precision model ; the 4 - bit release is in tables 3 and 5. baselines. released models run with their own code : moonshine tiny with its official streaming runtime ( quantized ) ; whistle [ 17 ] ( 55m parameters, 16. 9 mb ) in the cactus engine ’ s live mode ; and whisper base. en [ 18 ] ( 74m ) re - decoded on all audio so far every 0. 48 s, with its raw output shown. for accuracy and on librispeech clean we also run whisper tiny. en ( 39m ) and small. en ( 244m ) the same way. 5
```

##### [Doc 6] `2611.14421#c12_b34ac3919c52b0d5`
- **Paper:** *Earlybird: Predictive Streaming Speech Recognition in 29M Parameters* (`arXiv:2611.14421`)
- **Section:** `Results`
```text
. 0 % against 8. 9 % for whisper base. on one cpu thread ( intel xeon platinum 8488c ), earlybird takes 39 ms on average per 80 ms step ( p95 64 ms ), about twice as fast as real time, against 47 ms for moonshine tiny decoded the same way. three training runs with different seeds agree within 3 ms of median word latency and 0. 5 wer points on every test set. 5. 5 confidence a word output early is only useful if the agent knows when to trust it. figure 3 and table 6 show that earlybird ’ s raw confidence is calibrated for the hardest case, a word the speaker has not finished : ece is 6 condition earlybird moonshine tiny whisper base white noise, 10 db −70 / 8. 7 + 290 / 15. 3 + 140 / 6. 5 white noise, 5 db −50 / 19. 5 + 320 / 29. 1 + 170 / 13. 4 chatter, 10 db −20 / 32. 0 + 350 / 41. 5 + 150 / 8. 9 chatter, 5 db + 130 / 65. 4 + 490 / 79. 0 + 230 / 29. 0 table 4 : librispeech test - clean with added noise, 150 utterances : median word latency ( ms ) / wer %. variant ( librispeech clean, 67 utt. ) median word latency revisions / word wer earlybird ( padding frames ) −90 1. 29 2. 3 earlybird, no padding frames −50 1. 10 2. 0 earlybird 4 - bit −90 1. 18 1. 7 table 5 : effect of padding frames and quantization on the same utterances. 3. 7 – 5. 5 points, and words output at confidence ≥0. 9 are right 91 – 96 % of the time. guessed next words are calibrated more tightly ( ece 0. 8 – 3. 7 ). on a set of spoken commands outside the training domain ( slurp ), calibration is worse : ece 8. 8 for words still being spoken. 6 limitations • accuracy. whisper base, 2. 5 times larger, is more accurate on every test set except librispeech clean, most of all with background chatter. • revisions. outputting words early means taking more words back than models that wait, especially on spontaneous and noisy speech. • guesses are rare. at
```

##### [Doc 7] `2611.14421#c6_57a139e758150b91`
- **Paper:** *Earlybird: Predictive Streaming Speech Recognition in 29M Parameters* (`arXiv:2611.14421`)
- **Section:** `Methodology`
```text
, all with the kd term : 10k steps of streaming - cut training after the vocabulary cut ( learning rate 5 × 10−5 ), 20k steps of prefix training with two guessed words ( 5 × 10−5 ), 5k steps with the padding frames ( 2 × 10−5 ), and 5k steps of quantization - aware training at 4 bits with the front end at 8 bits ( 2 × 10−5 ). 4 evaluation setup test sets. librispeech test - clean and test - other, ted - lium 3 [ 14 ], a held - out people ’ s speech set, earnings - 22 [ 15 ], and 500 held - out wikitext sentences synthesized with kokoro using two voices not seen in training. word end times come from the montreal forced aligner ( librispeech ), kokoro ’ s durations ( synthetic ), or our wav2vec 2. 0 aligner, whose word ends fall within a median of 4 – 8 ms of kokoro ’ s and 26 ms of mfa ’ s. harness. each recognizer is fed audio in order in 80 ms chunks and every change to its on - screen text is logged against the audio clock. processing time is not added for any model, so the numbers measure what each model decides to output, not how fast the hardware runs it. for each reference word we record the time from which it is predicted correctly : the word is in the output, spelled correctly and in the right location, and 3 −150 −100 −50 0 50 100 150 200 250 300 350 400 450 6 8 10 12 14 earlybird 16. 8 mb whistle 16. 9 mb moonshine tiny 45 mb whisper tiny 78 mb whisper base 145 mb whisper small 488 mb parakeet tdt 0. 6b 1. 2 gb before the word ends median word latency on librispeech clean ( ms, negative is before the word ends ) mean wer, 8 open asr sets ( % ) figure 1 : word latency against accuracy ; lower left is better. wer is the mean over the full open asr sets ( whistle : about 200 clips per set ), with earlybird at 4 bits. latency is on the same 67 librispeech clean utterances for every model except parakeet, which was re - decoded every 240 ms on 150 other utterances ( earlybird : −80 ms on those )
```

#### 5. Human Review Judgment Table
| Field | Judgment | Reviewer Guidelines / Options |
| :--- | :---: | :--- |
| **`answer_correct`** | `pending` | `yes` (factually true) / `partially` / `no` (factually incorrect) |
| **`answer_complete`** | `pending` | `yes` (fully answers question) / `partially` / `no` (missing required parts) |
| **`evidence_supported`** | `pending` | `yes` (strictly entailed by context) / `partially` / `no` (unsupported by context) |
| **`citation_quality`** | `pending` | `accurate` (correct sentence link) / `imprecise` / `unsupported` / `none` |
| **`abstention_appropriate`** | `pending` | `yes` (unanswerable) / `no` (evidence was present!) |
| **`degenerate_output`** | `false` | `true` (empty or tag-only) / `false` (substantive explanatory output) |
| **`reviewer_notes`** | `pending` | *Record specific evidence quotations, omissions, or factual errors here.* |
| **`review_status`** | `pending` | Change to `reviewed` once evaluation is entered. |

---

### Question 7 / 10 — [F007] (single_hop)
**Topic:** General Machine Learning & NLP Applications  
**Primary Paper:** *DnNP: Denoising Input Uncertainty in Neural Processes* (`arXiv:2611.14424`)  
**Authors:** Fatemeh Tohidian, Chengzhi Shi, Soomi Lee, Matthew Elia et al.  

#### 1. Benchmark Question & Ground Truth
> **Question:** What are Neural Processes (NPs) characterized as in meta-learning?

> **Gold Expected Answer:** Neural Processes are flexible meta-learning models capable of uncertainty quantification across diverse applications.

**Gold Evidence Chunk IDs:** `2611.14424#c1_4cc636cbaba7c4f7`

#### 2. Model Generated Answer (Full Generation Benchmark Record)
```text
Neural Processes (NPs) are characterized as flexible meta-learning models in the provided context [Doc 1 | ID: 2611.14424#c2_23254cca9ec9f0ad]. They provide uncertainty quantification across diverse applications [Doc 1 | ID: 2611.14424#c2_23254cca9ec9f0ad].
```
- **Abstained:** `False`
- **Citations Detected:** 2 (Valid: 2, Invalid: 0)
- **Level 1 Citation Precision:** 100.0%
- **Level 2 Lexical Relevance Rate:** 100.0%

##### Citations Breakdown:
- `[Doc 1 | ID: 2611.14424#c2_23254cca9ec9f0ad]` $\rightarrow$ **VALID (Level 1)** | Level 2: `Overlap: 0.56`
  *Claim text:* "Neural Processes (NPs) are characterized as flexible meta-learning models in the provided context ."
- `[Doc 1 | ID: 2611.14424#c2_23254cca9ec9f0ad]` $\rightarrow$ **VALID (Level 1)** | Level 2: `Overlap: 1.00`
  *Claim text:* "They provide uncertainty quantification across diverse applications ."

#### 3. Factual Claim-to-Evidence Analysis
Below is the sentence-level breakdown of the generated answer mapped against source evidence:
- **Sentence 1:** "Neural Processes (NPs) are characterized as flexible meta-learning models in the provided context [Doc 1 | ID: 2611.14424#c2_23254cca9ec9f0ad]."
  - *Citations Attached:* Doc 1 (2611.14424#c2_23254cca9ec9f0ad)
  - *Evidence Support Status:* `pending human verification`
- **Sentence 2:** "They provide uncertainty quantification across diverse applications [Doc 1 | ID: 2611.14424#c2_23254cca9ec9f0ad]."
  - *Citations Attached:* Doc 1 (2611.14424#c2_23254cca9ec9f0ad)
  - *Evidence Support Status:* `pending human verification`

#### 4. Retrieved Context & Source Excerpts
Retrieved 10 chunks via Hybrid RRF ($k=60$). Context budget included 6 chunks (~3100 tokens):

##### [Doc 1] `2611.14424#c2_23254cca9ec9f0ad`
- **Paper:** *DnNP: Denoising Input Uncertainty in Neural Processes* (`arXiv:2611.14424`)
- **Section:** `Introduction`
```text
meta - learning enables models to quickly adapt to new tasks by learning from many related tasks [ 8, 4 ]. neural processes ( nps ) are flexible meta - learning models that provide uncertainty quantification and have shown strong performance across diverse applications [ 10 ]. however, nps assume that inputs are observed without noise. in practice, inputs are often collected from sensors with measurement uncertainty [ 25 ]. this mismatch between model assumptions and real - world data can degrade prediction quality. classic nps [ 5, 6, 7 ] do not model input noise. inputs are treated as deterministic observations, and all uncertainty is captured through the latent variable and the output likelihood [ 6 ]. although the problem of handling label noise for nps has been studied [ 21 ], training nps with inputs contaminated by noise remains unaddressed. this problem has been studied for gaussian processes [ 14 ], another method that outputs distributions over functions in a principled manner [ 24 ]. moreover, handling noisy inputs in nps is challenging for several reasons. noisy inputs corrupt the learned relationships between features and outputs. this leads to both degraded predictions and miscalibrated uncertainty estimates that fail to account for measurement noise. we propose denoising neural processes ( dnnp ), which jointly learn to denoise inputs and make predictions with uncertainty quantification. we derive a principled training objective using variational inference that explicitly accounts for input uncertainty, which is applicable to other np variants that 40th conference on neural information processing systems ( neurips 2026 ). arxiv : 2611. 14424v1 [ cs. lg ] 10 nov 2026 follow the standard np framework. we evaluate dnnp across multiple scenarios including synthetic datasets and real - world air quality data, demonstrating consistent improvements. to summarize, our contributions are as follows : • we propose dnnp, a neural process model that explicitly handles noisy input coordinates through a variational denoising mechanism, extending the np family to a practically important but previously unaddressed setting. • we provide theoretical guarantees showing that the bayes - optimal predictor under noisy coordinates belongs to the dnnp model class, and that plug - in models with fixed observation variance incur an irreducible kl divergence gap that dnnp provably avoids. • we demonstrate the effectiveness of dnnp on real - world pm2. 5 spatial interpolation on an air quality dataset, achieving up to 30
```

##### [Doc 2] `2611.14424#c4_f87aa9f4d69c40f1`
- **Paper:** *DnNP: Denoising Input Uncertainty in Neural Processes* (`arXiv:2611.14424`)
- **Section:** `Related Work`
```text
neural processes ( nps ) have shown strong performance for function estimation across various applications, including weather forecasting [ 9, 1 ], spatiotemporal prediction [ 23, 19, 16 ], and medical image analysis [ 2 ]. nps leverage the fast and scalable nature of neural networks, while providing a distribution over functions like gaussian processes ( gps ). the first model of the neural processes family, conditional neural processes ( cnps ) [ 5 ], was inspired by the flexibility of gps while remaining scalable to large and complex datasets. latent neural processes ( lnps ) [ 6 ] introduce a global latent variable that enables sampling functions which better match the underlying distribution by capturing global structure and uncertainty, addressing the independent prediction issue of cnps, whereby predictions at different target points are made independently and thus lack coherence across the output space. attentive neural processes ( anps ) [ 11 ] leverage attention to allow each target prediction to selectively attend to the most relevant context points, in contrast to prior work that treats all context points equally through mean pooling. by explicitly modeling translation equivariance, a suitable structural assumption when the underlying process is stationary, convolutional conditional neural processes ( convcnps ) [ 7 ] broaden the applicability of the neural processes family. transformer neural processes ( tnps ) [ 17 ] adopt a transformer architecture, recasting function approximation as a sequence modeling problem. distance - informed neural processes ( dnps ) [ 22 ] enrich the latent space by adding a local latent variable. functional neural processes ( fnps ) [ 13 ] learn graph - based dependencies between data points rather than relying solely on global latent variables. despite these advances, all the mentioned variants assume that the model inputs are noise - free, which causes overconfident and inaccurate predictions at test time in real - world settings where inputs are corrupted by noise from various sources. robust neural processes [ 21 ] introduce a training strategy to overcome label noise through two modifications to the standard np loss function : an additional variance penalty term that discourages the model from inflating pointwise variance, instead encouraging uncertainty to be expressed at the global function level, and restricting the reconstruction loss to target points only to prevent memorization of noisy context values. in contrast, dnnp differs not only in the type of noise addressed, inputs x rather than labels y, but also in the nature of the contribution itself :
```

##### [Doc 3] `2611.14424#c1_4cc636cbaba7c4f7` **[★ GOLD EVIDENCE CHUNK]**
- **Paper:** *DnNP: Denoising Input Uncertainty in Neural Processes* (`arXiv:2611.14424`)
- **Section:** `Abstract`
```text
neural processes ( nps ) are flexible meta - learning models capable of uncertainty quantification across diverse applications. however, the standard np framework assumes access to noise - free inputs. this is unrealistic in many practical settings, where sensor noise or measurement errors are unavoidable. this discrepancy between model assumptions and real - world data can significantly degrade prediction quality and uncertainty estimates. we introduce denoising neural processes ( dnnps ), a principled extension of the np framework that explicitly models input uncertainty. we train dnnps via variational inference. dnnps jointly learn to denoise corrupted inputs and perform meta - learning, making them robust to noisy training data. we demonstrate dnnps ’ effectiveness on both synthetic and realworld datasets, showing consistent improvements in prediction and uncertainty quantification compared to standard nps. on pm2. 5 spatial interpolation from real - world air quality sensors, dnnp reduces rmse by up to 30 % and nll by up to 73 % relative to standard nps. we also provide theoretical grounding : we show that the bayes - optimal predictor under noisy inputs belongs to the dnnp model class, and that plug - in models with fixed observation variance incur an irreducible kl divergence gap that dnnp provably avoids. code is available at https : / / github. com / isuper - ml / dnnp. 1
```

##### [Doc 4] `2611.14424#c7_d3d290f12f7b055a`
- **Paper:** *DnNP: Denoising Input Uncertainty in Neural Processes* (`arXiv:2611.14424`)
- **Section:** `Methodology`
```text
of fθ ( ·, z ), i. e., the realizable optimum used in our theoretical analysis ( section 5 ). nps utilize amortized inference, i. e., approximate the posterior on z via an encoder ( z | · ), parameterized by ; from this, nps construct two approximate posteriors over z given the context, ( z | dc ), and given context plus targets, ( z | dc ∪dt ), used in training. the np training objective is the evidence lower bound ( elbo ) on the conditional log - likelihood : log pθ ( yt | xt, dc ) ( z | dc∪dt ) h x i∈t log pθ ( yi | xi, z ) i −kl ( z | dc ∪dt ) ( z | dc ). ( 2 ) we denote the right - hand side of ( 2 ) as l ( k ) elbo ( θ ) when evaluated on episode d ( k ) with split ( c ( k ), t ( k ) ), where θ = ( θ, ) collects all learnable parameters. the parameters are learned by maximizing the average per - episode elbo over the meta - dataset : = arg max θ 1 k pk k = 1 l ( k ) elbo ( θ ). ( 3 ) this objective is optimized via stochastic gradient ascent. at each step, a mini - batch of episodes is sampled from m, a context / target split is sampled for each, and the per - episode elbo is estimated with a single monte carlo sample from using the reparameterization trick. at test time, given a new episode with context dc and target inputs xt, predictions can be obtained by : ( i ) drawing z ( · | dc ), then ( ii ) for each i ∈t, predicting = fθ ( xi, z ). 4 denoising neural processes ( dnnp ) neural processes capture two sources of uncertainty : function - level uncertainty through the global latent variable z, and output noise through the variance σ2 y. however, they assume that inputs are observed precisely, and cannot directly model input noise. in many practical scenarios, such as sensor networks with known measurement error, the observed input xi ∈x is a noisy version of an underlying clean input x∗i ∈x. a standard np applied directly to xi implicitly assumes the
```

##### [Doc 5] `2611.14424#c6_988fb5d9394c2bfc`
- **Paper:** *DnNP: Denoising Input Uncertainty in Neural Processes* (`arXiv:2611.14424`)
- **Section:** `Methodology`
```text
let x ⊆rd and y = r. a regression episode ( task ) d = { ( xi, yi ) } n i = 1 consists of input – output pairs, where xi ∈x and yi ∈y, i ∈ [ n ] ≡ { 1,..., n }, are generated from an episodespecific latent function g : x →y. we partition indices [ n ] into a context set c and target set t, where c ∪t = [ n ]. for s ⊆ [ n ], denote by ds = { ( xi, yi ) } i∈s, xs = { xi } i∈s and ys = { yi } i∈s, the corresponding restricted datasets, features, and labels, respectively. given a meta - dataset of episodes m = { d ( k ) } k k = 1, the meta - learning objective is to learn the conditional predictive distribution p ( yt | xt, dc ). intuitively, at test time, given a context dataset dc, and target inputs xt, we should be able to predict the corresponding target labels yt. for brevity, we omit superscript ( k ) from all per - episode quantities ( e. g. dt, xc, etc. ) where it is unambiguous and write it explicitly when distinguishing across episodes matters ( e. g., in the meta - objective ). neural processes ( nps ) learn conditional p ( yt | xt, dc ) across episodes in m while providing uncertainty quantification, assuming that inputs x [ n ] are observed accurately. in particular, nps introduce a global latent variable z per episode to represent uncertainty over functions. the standard np generative model is : z ( 0, i ) ( prior ), yi | xi, z fθ ( xi, z ), σ2 y, i ∈ [ n ], ( label likelihood ) ( 1 ) where fθ is a learnable decoder parameterized by θ and σ2 y is the observation noise variance. we write f ( ·, z ) for the ground - truth counterpart of fθ ( ·, z ), i. e., the realizable optimum used in our theoretical analysis ( section 5 ). nps utilize amortized inference, i. e., approximate the posterior on z via an encoder ( z | · ), parameterized by ;
```

##### [Doc 6] `2611.14424#c5_9f5e2305877dfaca`
- **Paper:** *DnNP: Denoising Input Uncertainty in Neural Processes* (`arXiv:2611.14424`)
- **Section:** `Related Work`
```text
, instead encouraging uncertainty to be expressed at the global function level, and restricting the reconstruction loss to target points only to prevent memorization of noisy context values. in contrast, dnnp differs not only in the type of noise addressed, inputs x rather than labels y, but also in the nature of the contribution itself : while robust nps propose a training strategy applied to existing architectures, dnnp introduces changes to both the generative model and the architecture. gaussian processes ( gps ) have motivated most design choices in the np family. gaussian process training with input noise [ 14 ] addresses the problem of noisy inputs by applying a first - order taylor expansion around the noisy observations as a proxy for the latent noise - free inputs. while an exact treatment would require maintaining a distribution over taylor expansions, whose first and second moments are analytically tractable but computationally prohibitive, the authors instead differentiate only the gp mean function. this yields a linear model for the input noise, adding a term to the likelihood proportional to the squared posterior mean gradient. dnnp instead treats noise - free inputs as latent variables and learns a variational posterior over them within the np meta - learning framework, enabling amortized inference across tasks. 2
```

#### 5. Human Review Judgment Table
| Field | Judgment | Reviewer Guidelines / Options |
| :--- | :---: | :--- |
| **`answer_correct`** | `pending` | `yes` (factually true) / `partially` / `no` (factually incorrect) |
| **`answer_complete`** | `pending` | `yes` (fully answers question) / `partially` / `no` (missing required parts) |
| **`evidence_supported`** | `pending` | `yes` (strictly entailed by context) / `partially` / `no` (unsupported by context) |
| **`citation_quality`** | `pending` | `accurate` (correct sentence link) / `imprecise` / `unsupported` / `none` |
| **`abstention_appropriate`** | `pending` | `not_applicable` (model provided answer) |
| **`degenerate_output`** | `false` | `true` (empty or tag-only) / `false` (substantive explanatory output) |
| **`reviewer_notes`** | `pending` | *Record specific evidence quotations, omissions, or factual errors here.* |
| **`review_status`** | `pending` | Change to `reviewed` once evaluation is entered. |

---

### Question 8 / 10 — [F008] (single_hop)
**Topic:** General Machine Learning & NLP Applications  
**Primary Paper:** *Quantifying the Sampling Frequency Invariance of Time-Series Foundation Models for Sensor Data Applications* (`arXiv:2611.14425`)  
**Authors:** Sourish Gunesh Dhekane, Abinaya Kumar, Torsten Woertwein, Yan-Bo Lin et al.  

#### 1. Benchmark Question & Ground Truth
> **Question:** What challenge arises when deploying time-series foundation models (TSFMs) in sensor data applications?

> **Gold Expected Answer:** Sampling frequency (SF) varies across sensors and devices, which challenges models trained on fixed frequencies.

**Gold Evidence Chunk IDs:** `2611.14425#c1_e67f78d57478dbe9`

#### 2. Model Generated Answer (Full Generation Benchmark Record)
```text
INSUFFICIENT_EVIDENCE
```
- **Abstained:** `True`
- **Refusal Reason Token:** `INSUFFICIENT_EVIDENCE`
- **Citations Detected:** 0 (Valid: 0, Invalid: 0)
- **Level 1 Citation Precision:** 0.0%
- **Level 2 Lexical Relevance Rate:** 0.0%

#### 3. Factual Claim-to-Evidence Analysis
*The model abstained with `INSUFFICIENT_EVIDENCE`. Reviewer should examine whether the retrieved source context below actually contained sufficient facts to answer the question.*

#### 4. Retrieved Context & Source Excerpts
Retrieved 10 chunks via Hybrid RRF ($k=60$). Context budget included 6 chunks (~3100 tokens):

##### [Doc 1] `2611.14425#c0_2dc3fb00392d3163`
- **Paper:** *Quantifying the Sampling Frequency Invariance of Time-Series Foundation Models for Sensor Data Applications* (`arXiv:2611.14425`)
- **Section:** `unknown`
```text
quantifying the sampling frequency invariance of time - series foundation models for sensor data applications sourish gunesh dhekane2, abinaya kumar1, torsten woertwein1, yan - bo lin1, thomas ploetz2, shabnam ghaffarzadegan1 1bosch research, usa - bosch center for artificial intelligence 2school of interactive computing, georgia institute of technology, usa
```

##### [Doc 2] `2611.14425#c1_e67f78d57478dbe9` **[★ GOLD EVIDENCE CHUNK]**
- **Paper:** *Quantifying the Sampling Frequency Invariance of Time-Series Foundation Models for Sensor Data Applications* (`arXiv:2611.14425`)
- **Section:** `Abstract`
```text
time - series foundation models ( tsfms ) are increasingly used in sensor applications, where sampling frequency ( sf ) varies across sensors, devices, and operating modes ( e. g., power saving ). ideally, tsfms must remain effective during such sf changes, provided the sf retains task - critical bandwidth. in this paper, we stresstest 4 prominent tsfms : moment, chronos - 2, moirai - moe, and timesfm, to quantify their sf - invariance and investigate whether their behavior tracks the resulting loss of information bandwidth rather than the sf value itself. our stress - test probes 3 dimensions : ( i ) the shift in embeddings, ( ii ) the degradation in forecasting performance, and ( iii ) the degradation in downstream performance, quantified by three novel metrics : fsi, fdi, and cdi, respectively. to our knowledge, this is the first study to place sf - invariance at the core of tsfm evaluations. our results characterize : ( i ) how sf - invariance depends on the margin between signal ’ s native - sf and the bandwidth its task requires, ( ii ) how much of that invariance the choice of tsfm explains, and ( iii ) how much of tsfm ’ s performance degradation under a lower sf reflects information loss rather than a limitation of their abilities. these findings reframe sf - invariance as a measurable, signal - aware property of the ( signal×tsfm ) pair, and guide practitioners on when tsfms display sf - invariance. index terms — time - series foundation models, sampling frequency invariance, foundation model evaluation
```

##### [Doc 3] `2611.14425#c2_0141e884aa479fea`
- **Paper:** *Quantifying the Sampling Frequency Invariance of Time-Series Foundation Models for Sensor Data Applications* (`arXiv:2611.14425`)
- **Section:** `Introduction`
```text
tsfms are increasingly applied to sensor applications ranging from activity monitoring and healthcare to industrial settings [ 1, 2 ], where heterogeneous sensors and devices operate at different sfs. even a single device changes its sf across operating modes to conserve battery or to optimize bandwidth usage. an ideal tsfm should therefore remain effective across all such settings with varying sfs. a primary obstacle to this is the sf mismatch between tsfm ’ s pretraining and the downstream sensor data, as most pretraining benchmarks span sfs from seconds to years [ 3 ]. consequently, at deployment, tsfms can encounter sfs that differ substantially from those seen in pretraining, yet we have little evidence of how robustly a tsfm behaves under such unseen sf changes. however, a behavioral change in tsfms may sometimes be inevitable. by the nyquist – shannon sampling theorem [ 4 ], reducing the sf removes signal content above the new nyquist frequency, so a lower sf entails some information loss, and a model ’ s behavior is therefore expected to change. what should distinguish a sfinvariant tsfm is that this change stays proportional to the information loss, and that for a downstream task, the performance should be robust as long as the task - critical information is still retained in the signal. also, disproportionate changes ( see figure 1 ) can make the fig. 1 : tsfm embeddings on cwru vibration data remain stable up to a 40 % reduction in sf, but shift sharply between 40 % and 50 %. in this paper, we study and quantify these behavioral shifts across tsfm embeddings, forecasts, and downstream performance. underlying application less robust. while some existing works in the literature have pointed out these issues [ 5, 6 ], a systematic stress test that isolates the aspect of sf in tsfms and quantifies their robustness to varying sf is absent from the literature. in this paper, we perform such a systematic stress test on 4 prominent tsfms used in the community : moment [ 7 ], chronos - 2 [ 8 ], moirai - moe [ 9 ], and timesfm [ 10 ], on use cases that span accelerometers, gyroscope, vibration, and ecg sensors. our stress test covers 3 dimensions of tsfms that track a change in : embeddings, forecasting performance, and downstream performance, upon
```

##### [Doc 4] `2611.14491#c2_2c7ac53f1904097e`
- **Paper:** *TimeSeek: Multi-Task and Multi-Domain Pretraining for Generalized Time Series Analytics* (`arXiv:2611.14491`)
- **Section:** `Introduction`
```text
[ 11 ], [ 13 ] typically adopt a two - stage paradigm : pre - training on multi - source time series data followed by fine - tuning or direct inference for downstream scenarios. as shown in figure 1, time series data exhibit distinct temporal dependencies and channel correlations for different domains. in the temporal aspect, time series data often display hierarchical temporal patterns — spanning daily, weekly, and seasonal cycles — with the significance of each scale varying considerably across domains. in the channel aspect, channel correlations show significant inter - domain variability. in some domains, such as iot sensor networks, strong channel dependencies are inherently present, while in others, such as medical vital sign monitoring, correlations may be comparatively weaker. therefore, effectively modeling multi - scale features and channel arxiv : 2611. 14491v1 [ cs. lg ] 10 nov 2026 correlations during multi - domain pre - training is necessary. furthermore, downstream scenarios involve a variety of tasks, including forecasting, anomaly detection, and classification. the prevalent task - specific pre - training approaches in tsfms [ 12 ] – [ 14 ] not only incur substantial computational costs due to every task requiring a specific foundation model but also limit the model ’ s capacity to a single task. in contrast, establishing a unified pre - training paradigm that harmonizes heterogeneous tasks would enable more effective adaptation to multi - task scenarios. considering both the heterogeneity of domain data and the diversity of tasks, we identify two key challenges that need to be addressed to advance time series foundation models. for the heterogeneity of domain data, time series data across different domains exhibit distinct multi - scale and channel correlation patterns. adaptively modeling these patterns can significantly enhance performance, yet existing methods fall short here. for multi - scale modeling, current tsfms [ 10 ], [ 13 ] – [ 15 ] are typically designed for a single scale, which limits their ability to capture multi - scale features required across different domains. while models like moirai [ 14 ] adapt patch sizes for different frequency domains, they still lack dynamic scale integration. for correlation modeling, most tsfms [ 10 ] – [ 13 ], [ 16 ] adopt a channel - independent approach, overlooking the intrinsic correlations between channels. moreover, the few tsfms [ 14 ] that employ a uniform channel modeling strategy across all domains have the risk of introducing spurious correlations among inherently uncorrelated channels, leading to suboptimal general
```

##### [Doc 5] `2611.14425#c3_ce4eefbed699f8e0`
- **Paper:** *Quantifying the Sampling Frequency Invariance of Time-Series Foundation Models for Sensor Data Applications* (`arXiv:2611.14425`)
- **Section:** `Introduction`
```text
[ 9 ], and timesfm [ 10 ], on use cases that span accelerometers, gyroscope, vibration, and ecg sensors. our stress test covers 3 dimensions of tsfms that track a change in : embeddings, forecasting performance, and downstream performance, upon a change in sf. to quantify this change, we propose the metrics of frequency sensitivity index ( fsi ), forecast degradation index ( fdi ), and classification degradation index ( cdi ), respectively. the results of our stress test reveal interesting findings : ( i ) the 3 dimensions do not respond to sf - reduction at the same point : while the embeddings begin drifting immediately, forecasting and downstream performances do not degrade much until the sf approaches the task - critical bandwidth, ( ii ) sf - invariance is influenced more by the gap between native - sf and the information bandwidth critical for the downstream tasks as compared to the choice of the tsfm itself, and ( iii ) however, all tsfms have scope to improve their sfinvariance, as their downstream performance drops further than the information loss accounted for by sf - degradation. together, these findings give practitioners a basis for choosing design choices ( e. g., a sensor ’ s sf, choice of tsfm, etc. ) in their sensor applications and motivate the community to treat sf - invariance as an integral part of tsfm evaluation, eventually towards improving it. 2. stress test design we stress - test 4 prominent tsfms spanning the transformer - based architecture family ( table 1 ) : encoder - only moment [ 7 ] and chronos - 2 [ 8 ], decoder - only timesfm [ 10 ] and mixture - of - experts moirai - moe [ 9 ]. although non - transformer tsfms [ 11, 12 ] are also actively explored ( even designed to be sf - equivariant [ 13 ] ), arxiv : 2611. 14425v1 [ cs. lg ] 10 nov 2026 tsfm backbone majority pre - train sf pre - train loss moment [ 7 ] enc. - only ( t5 ) hz masked recon. ( mse ) chronos - 2 [ 8 ] enc. - only ( t5 ) hz quantile ( pinball ) moirai - moe [ 9 ] dec. - only, moe hz distrib. nll
```

##### [Doc 6] `2611.14425#c4_0c718a446479dd57`
- **Paper:** *Quantifying the Sampling Frequency Invariance of Time-Series Foundation Models for Sensor Data Applications* (`arXiv:2611.14425`)
- **Section:** `Introduction`
```text
. - only ( t5 ) hz masked recon. ( mse ) chronos - 2 [ 8 ] enc. - only ( t5 ) hz quantile ( pinball ) moirai - moe [ 9 ] dec. - only, moe hz distrib. nll timesfm [ 10 ] dec. - only hz next - patch ( mse ) table 1 : we use moment - 1 - large, chronos - 2, moirai - moe - 1. 0 - r - small, and timesfm - 1. 0 - 200m tsfms having most pre - training data hz ; chronos - 2 & timesfm also use sf - free synthetic data. they do not match the widespread adoption of transformer - based architectures due to their parallelization - friendliness, scalability, and efficiency in learning from large datasets [ 14 ]. hence, we focus on transformer - based tsfms. our stress - test probes 3 dimensions. dimension 1 measures the shift in the internal embedding space, on which the downstream use of tsfm depends. however, it alone cannot say whether, and to what extent, that shift would matter for a downstream task. hence, we complement it with dimension 2 that measures the degradation in forecasting ( i. e., tsfm ’ s pre - training objective ) and dimension 3 that measures the degradation on a downstream classification task, covering a majority of tsfm deployments on sensor data. these 3 dimensions ensure a holistic conclusion on sf - invariance. 2. 1. common setup and quantification method let x ∈rl×c be a c - channel window acquired at the sensor ’ s native sf f, with l set to the context size of the tsfm ( e. g., hhar accelerometer windows fed to moment have c = 3, l = 512, and f = 100 hz ). each frozen tsfm defines an embedding map e : rl×c →rd, whose output e ( x ) is used by dimensions 1 and 3, and a forecast, used by dimension 2. to emulate a sensor with sf f ≤f, we use band - limiting operator dρ, indexed by the fractional sf drop ρ = 1 −f / f. it removes the spectral content above the target nyquist frequency f / 2 while returning a window of the original length l. it does so by performing anti -
```

#### 5. Human Review Judgment Table
| Field | Judgment | Reviewer Guidelines / Options |
| :--- | :---: | :--- |
| **`answer_correct`** | `pending` | `yes` (factually true) / `partially` / `no` (factually incorrect) |
| **`answer_complete`** | `pending` | `yes` (fully answers question) / `partially` / `no` (missing required parts) |
| **`evidence_supported`** | `pending` | `yes` (strictly entailed by context) / `partially` / `no` (unsupported by context) |
| **`citation_quality`** | `pending` | `accurate` (correct sentence link) / `imprecise` / `unsupported` / `none` |
| **`abstention_appropriate`** | `pending` | `yes` (unanswerable) / `no` (evidence was present!) |
| **`degenerate_output`** | `false` | `true` (empty or tag-only) / `false` (substantive explanatory output) |
| **`reviewer_notes`** | `pending` | *Record specific evidence quotations, omissions, or factual errors here.* |
| **`review_status`** | `pending` | Change to `reviewed` once evaluation is entered. |

---

### Question 9 / 10 — [F009] (single_hop)
**Topic:** Reinforcement Learning & Policy Optimization  
**Primary Paper:** *One Policy for 100 Household Tasks: Our Solution for the 2026 BEHAVIOR Challenge* (`arXiv:2611.14432`)  
**Authors:** Ilia Larchenko, Gleb Zarin, Atindra Nair, Keerti Manney et al.  

#### 1. Benchmark Question & Ground Truth
> **Question:** What simulation environment and task count were used in the 2026 BEHAVIOR Challenge?

> **Gold Expected Answer:** The 2026 BEHAVIOR Challenge consisted of 100 long-horizon household tasks in the OmniGibson simulator.

**Gold Evidence Chunk IDs:** `2611.14432#c1_b855e46c3336e975`

#### 2. Model Generated Answer (Full Generation Benchmark Record)
```text
The 2026 BEHAVIOR Challenge used the omnigibson simulator and evaluated robot policies on 100 long-horizon household activities. This was a doubling of the task set from the 2025 edition, which had 50 tasks. [Doc 1 | ID: 2611.14432#c3_dfed5c00a7402f06]
```
- **Abstained:** `False`
- **Citations Detected:** 1 (Valid: 1, Invalid: 0)
- **Level 1 Citation Precision:** 100.0%
- **Level 2 Lexical Relevance Rate:** 100.0%

##### Citations Breakdown:
- `[Doc 1 | ID: 2611.14432#c3_dfed5c00a7402f06]` $\rightarrow$ **VALID (Level 1)** | Level 2: `Overlap: 0.25`
  *Claim text:* "[Doc 1 | ID: 2611.14432#c3_dfed5c00a7402f06]"

#### 3. Factual Claim-to-Evidence Analysis
Below is the sentence-level breakdown of the generated answer mapped against source evidence:
- **Sentence 1:** "The 2026 BEHAVIOR Challenge used the omnigibson simulator and evaluated robot policies on 100 long-horizon household activities."
  - *Citations Attached:* None
  - *Evidence Support Status:* `pending human verification (uncited claim)`
- **Sentence 2:** "This was a doubling of the task set from the 2025 edition, which had 50 tasks."
  - *Citations Attached:* None
  - *Evidence Support Status:* `pending human verification (uncited claim)`
- **Sentence 3:** "[Doc 1 | ID: 2611.14432#c3_dfed5c00a7402f06]"
  - *Citations Attached:* Doc 1 (2611.14432#c3_dfed5c00a7402f06)
  - *Evidence Support Status:* `pending human verification`

#### 4. Retrieved Context & Source Excerpts
Retrieved 10 chunks via Hybrid RRF ($k=60$). Context budget included 6 chunks (~3100 tokens):

##### [Doc 1] `2611.14432#c3_dfed5c00a7402f06`
- **Paper:** *One Policy for 100 Household Tasks: Our Solution for the 2026 BEHAVIOR Challenge* (`arXiv:2611.14432`)
- **Section:** `Introduction`
```text
1. 1 the 2026 behavior challenge the behavior challenge [ 4, 3 ] evaluates robot policies on long - horizon household activities in the omnigibson simulator, built on nvidia isaac sim. the 2026 edition doubles the 2025 task set : 100 activities, from turning on a radio to cooking a meal, each with 200 teleoperated demonstrations ( 20, 000 episodes, 211m frames or about 1, 950 hours, in the lerobot [ 6 ] format ). the robot is the same galaxea r1pro : a holonomic base, a 4 - joint torso and two 7 - dof arms with parallel grippers, observed through a head camera and two wrist cameras plus proprioception. an episode is a full success if all goal predicates are satisfied, which scores 1. otherwise its q - score ( we also call it q ) is the fraction of satisfied predicates. scores are averaged over instances and then over tasks. the time limit of an episode is 1. 5× the mean duration of the human demonstrations of the task ( 2× in 2025 ). the 50 tasks of 2025 are included with the same demonstrations ; the other 50 are new. 1. 2 vision - language - action models vision - language - action models ( vlas ) fine - tune a pretrained vision - language model to output robot actions [ 8 ]. the π0 family [ 9, 10 ] pairs a paligemma vlm [ 15 ] with a smaller “ action expert ” trained by flow matching [ 18 ] to generate chunks of continuous actions, optionally co - trained with discrete fast action tokens [ 12 ]. many alternatives have appeared since, such as gr00t [ 13 ] and, increasingly prominent, molmoact2 [ 14 ]. yet more than a year after its release ( paper in april 2025, code and weights in september 2025 [ 11 ] ), π0. 5 is still widely used as a base for fine - tuning : both top 2025 behavior solutions were built on it [ 1, 7 ]. we built our 2026 solution on top of our 2025 one, so we kept its π0. 5 - based 1 arxiv : 2611. 14432v1 [ cs. ro ] 10 nov 2026 architecture. for this reason, in parts of this report we call our learned policy simply π0. 5. 1. 3 llm agents as robot controllers a second line of work uses
```

##### [Doc 2] `2611.14432#c0_c60d450ab933df4a`
- **Paper:** *One Policy for 100 Household Tasks: Our Solution for the 2026 BEHAVIOR Challenge* (`arXiv:2611.14432`)
- **Section:** `unknown`
```text
one policy for 100 household tasks : our solution for the 2026 behavior challenge ilia larchenko gleb zarin atindra nair keerti manney ilya. larchenko @ gmail. com zaringleb @ gmail. com atindra. nair @ gmail. com keertimanney @ gmail. com vitaly kleban mirko kiefer anjana yodaiken vitaly. kleban @ gmail. com mirko @ blackbeltlabs. com anjana. yodaiken @ gmail. com november 11, 2026
```

##### [Doc 3] `2611.14432#c28_f5561c002d923674`
- **Paper:** *One Policy for 100 Household Tasks: Our Solution for the 2026 BEHAVIOR Challenge* (`arXiv:2611.14432`)
- **Section:** `Results`
```text
: manually annotated failure reasons on ten tasks shared by the 2025 submission and the 2026 learned policy. when an episode has multiple reasons, its count is divided equally among them. 10. 4 emergent behavior last year, we demonstrated that single - task policies made no attempt to recover, while the multi - task policy showed tentative attempts despite having no recovery demonstrations in its training data [ 1 ]. the 2026 policy, also trained without recovery examples, attempts recovery more often and with less hesitation ; these attempts often let it continue the task successfully. training across 100 tasks rather than 50 gave it a broader range of actions and situations to draw on when recovering. the policy also adapts familiar actions to the state it reaches, sometimes using the other arm or changing the action sequence after an earlier mistake ( figure 14 ). we find it promising that such goal - directed behavior can be learned from demonstrations alone across many tasks. 11
```

##### [Doc 4] `2611.14432#c1_b855e46c3336e975` **[★ GOLD EVIDENCE CHUNK]**
- **Paper:** *One Policy for 100 Household Tasks: Our Solution for the 2026 BEHAVIOR Challenge* (`arXiv:2611.14432`)
- **Section:** `Abstract`
```text
we describe our solution for the 2026 behavior challenge : 100 long - horizon household tasks in the omnigibson simulator. we placed 9th on the final leaderboard, the only independent team in the top 10. the core of the solution is a single vision - languageaction ( vla ) model, one checkpoint for all 100 tasks, built on our 1st - place 2025 solution [ 1 ], which is based on π0. 5 [ 10 ]. on the 50 tasks shared with 2025, its q rises from 0. 260 to 0. 371 ; across all 100 tasks it scores 0. 392. our main conclusion from 2025 was that the model was undertrained, so most of the 2026 work went into training the model for longer, optimizing some training parameters, making each training step slightly faster and reducing the gradient noise : • migration from 50 to 100 tasks : semantic stages built from the demonstrations ’ skill annotations, task and stage embeddings of new tasks warm - started from similar old ones, and a 21 - dimensional action space matching the teleoperation controls ; • variance - reduced multi - sample flow matching : stratified flow times and antithetic noise, and a simple noise - vs - compute model that picks the number of action - expert samples per observation without ablations ; • a 200k - step training run ( one b300, then 8×h200 at batch 2048 ), about one pass over the 211m frames of the demonstrations ; • a cloud evaluation infrastructure : a shared evaluation record across local machines and two cloud platforms, with provenance, episode diagnostics and restorable simulator states for follow - up experiments, with six simulators on one gpu together running faster than real time. on top of the learned policy we developed llm agent control with gpt - 6 astra [ 29 ] for 14 tasks that we routed to the agent after it outperformed the policy in our own trials : • an agent route : on these tasks a gpt - 6 astra coding agent controls the robot through observation and motion tools, starting every episode from a frozen copy of its own practice session on training instances. we also explored a learned policy monitored by gpt - 6. 1 sol [ 30 ] with bounded astra interventions, which we did not submit ; • result : across the 14 agent tasks, astra ’ s mean q is 0. 639, against 0. 108 for the learned policy. the public
```

##### [Doc 5] `2611.14432#c25_ca2299fea568713d`
- **Paper:** *One Policy for 100 Household Tasks: Our Solution for the 2026 BEHAVIOR Challenge* (`arXiv:2611.14432`)
- **Section:** `Results`
```text
we placed ninth overall and first among independent teams in the 2026 behavior challenge. on the public instances, our submission achieved a q of 0. 446 and a success rate of 27. 3 %. the organizers re - evaluated only the top - ranked submissions on the private test set ; ours was not among them, so our score is self - reported from our own evaluation of instances 301 – 310 with the official evaluator. π0. 5 alone achieved a q of 0. 392. on 14 selected tasks that were hard for the policy, astra achieved 0. 639, compared with 0. 108 for π0. 5. the public submission included only part of the astra results due to time constraints. the per - task π0. 5 scores span the full range ( figure 11 ) : 13 tasks score at least 0. 75 and 8 score zero. 10. 1 comparison with 2025 on the 50 tasks from 2025, q rose from 0. 260 to 0. 371 ( figure 12 ). we think continued training, demonstrations from 50 additional tasks, model improvements, and bug fixes contributed to the gain. one checkpoint now covers all 100 tasks, compared with four checkpoints for 50 tasks last year ( we did not have the resources to fine - tune multiple checkpoints ). this gain came despite a 25 % shorter episode time limit ( 1. 5× demonstration duration versus 2× in 2025 ). the evaluations used different simulator versions, but we did not observe a meaningful performance difference between them. 10 figure 9 : observation and motion tools of the agent. left : the three calls that astra has, in practice and in evaluation. middle : the controller executes one goal as one action per simulator step, and stops when the goal is reached, the motion stalls or the step limit passes. right : the main iterations on the tools, each with the observation that confirmed it. figure 10 : the astra policy. practice ( left ) uses training instances, resets, saved states and goal - predicate feedback to produce a frozen session, notes and recipes. each agent - routed episode ( right ) forks that session. astra plans goals from rgb - d and robot state ; the controller uses robot - state feedback each simulator step and returns motion results, including stalls and step limits. routing ( bottom ) selects astra for 14 enabled tasks and the learned policy otherwise. runtime errors or repeated query timeouts switch the rest of the episode to the learned policy ; an
```

##### [Doc 6] `2611.14432#c4_1d91d1aad67fa1a3`
- **Paper:** *One Policy for 100 Household Tasks: Our Solution for the 2026 BEHAVIOR Challenge* (`arXiv:2611.14432`)
- **Section:** `Introduction`
```text
π0. 5 - based 1 arxiv : 2611. 14432v1 [ cs. ro ] 10 nov 2026 architecture. for this reason, in parts of this report we call our learned policy simply π0. 5. 1. 3 llm agents as robot controllers a second line of work uses large language models to control robots directly : by choosing among learned skills [ 27 ], writing control code [ 28 ], or orchestrating a low - level policy. with frontier models that can use tools for hours, this has become a practical option in simulation. gpt - 6 astra [ 29 ], released in september 2026, was strong enough to solve some be - havior tasks that our learned policy could not, so our final submission routes 14 tasks to an astra - based agent ( section 9 ). 1. 4 our starting point our 2025 solution [ 1 ] won the first behavior challenge. it took π0. 5 and changed the following : trainable task embeddings instead of text prompts, correlated noise for flow matching, a learnable mixture of all vlm layers ’ keys and values for the action expert, a stage - prediction head with voting ( “ system 2 ” ), a fast auxiliary loss, several flow samples per vlm forward pass, and correlation - aware inpainting at inference. the 2025 checkpoints were clearly undertrained : the loss was still falling when the deadline came, and four checkpoints split the 50 tasks between them. the lehome challenge solution [ 2 ] of one of our team members was built on top of the 2025 behavior solution and introduced several engineering fixes and improvements that we inherit here as well. the 2025 runner - up [ 7 ] also starts from π0. 5 and studies the effect of image resolution, of the training data and of rejection - sampling fine - tuning. 1. 5 contributions • a recipe for growing a task - conditioned vla from 50 to 100 tasks without retraining from scratch : semantic stages from skill annotations, similarity - based initialization of new task and stage embeddings, and a 21 - dimensional action space matching teleoperation controls ( section 3 ). • registers, scratch tokens and attention sinks at several levels of a vla ; moving the pretrained siglip attentionsink outliers into the registers by parameter surgery on a running training made the attention maps readable ( section 4 ). • variance - reduced multi -
```

#### 5. Human Review Judgment Table
| Field | Judgment | Reviewer Guidelines / Options |
| :--- | :---: | :--- |
| **`answer_correct`** | `pending` | `yes` (factually true) / `partially` / `no` (factually incorrect) |
| **`answer_complete`** | `pending` | `yes` (fully answers question) / `partially` / `no` (missing required parts) |
| **`evidence_supported`** | `pending` | `yes` (strictly entailed by context) / `partially` / `no` (unsupported by context) |
| **`citation_quality`** | `pending` | `accurate` (correct sentence link) / `imprecise` / `unsupported` / `none` |
| **`abstention_appropriate`** | `pending` | `not_applicable` (model provided answer) |
| **`degenerate_output`** | `false` | `true` (empty or tag-only) / `false` (substantive explanatory output) |
| **`reviewer_notes`** | `pending` | *Record specific evidence quotations, omissions, or factual errors here.* |
| **`review_status`** | `pending` | Change to `reviewed` once evaluation is entered. |

---

### Question 10 / 10 — [F010] (single_hop)
**Topic:** Computer Vision & Generative Diffusion Models  
**Primary Paper:** *UGG: Unified Generative Geometry Model* (`arXiv:2611.14440`)  
**Authors:** Amani Kiruga, Zhiyi Li, Ruojin Cai, Hansen Lillemark et al.  

#### 1. Benchmark Question & Ground Truth
> **Question:** What three elements must models jointly capture to understand 4D dynamic scenes according to the UGG paper?

> **Gold Expected Answer:** Models must jointly capture scene geometry, appearance, and dynamics.

**Gold Evidence Chunk IDs:** `2611.14440#c1_0ea073ae56825e3c`

#### 2. Model Generated Answer (Full Generation Benchmark Record)
```text
According to the UGG paper [Doc 1 | ID: 2611.14440#c1_0ea073ae56825e3c], models must jointly capture three elements to understand 4D dynamic scenes: scene geometry, appearance (rgb video), and dynamics (camera pose).
```
- **Abstained:** `False`
- **Citations Detected:** 1 (Valid: 1, Invalid: 0)
- **Level 1 Citation Precision:** 100.0%
- **Level 2 Lexical Relevance Rate:** 100.0%

##### Citations Breakdown:
- `[Doc 1 | ID: 2611.14440#c1_0ea073ae56825e3c]` $\rightarrow$ **VALID (Level 1)** | Level 2: `Overlap: 0.65`
  *Claim text:* "According to the UGG paper , models must jointly capture three elements to understand 4D dynamic scenes: scene geometry, appearance (rgb video), and dynamics (camera pose)."

#### 3. Factual Claim-to-Evidence Analysis
Below is the sentence-level breakdown of the generated answer mapped against source evidence:
- **Sentence 1:** "According to the UGG paper [Doc 1 | ID: 2611.14440#c1_0ea073ae56825e3c], models must jointly capture three elements to understand 4D dynamic scenes: scene geometry, appearance (rgb video), and dynamics (camera pose)."
  - *Citations Attached:* Doc 1 (2611.14440#c1_0ea073ae56825e3c)
  - *Evidence Support Status:* `pending human verification`

#### 4. Retrieved Context & Source Excerpts
Retrieved 10 chunks via Hybrid RRF ($k=60$). Context budget included 6 chunks (~3100 tokens):

##### [Doc 1] `2611.14440#c1_0ea073ae56825e3c` **[★ GOLD EVIDENCE CHUNK]**
- **Paper:** *UGG: Unified Generative Geometry Model* (`arXiv:2611.14440`)
- **Section:** `Abstract`
```text
understanding 4d scenes is a core challenge in visual intelligence, requiring models to jointly capture scene geometry, appearance, and dynamics from partial observations. however, existing approaches are subdivided into feedforward models for direct geometric prediction, and generative models for visual synthesis. we introduce ugg, a unified framework for 4d scene understanding that jointly models rgb video and geometric representations such as depth and camera pose. by assigning different noise levels across modalities and time, ugg formulates visual generation and geometric prediction as conditional completion within a single generative model. this flexible formulation enables the model to learn from diverse, heterogeneous datasets with different subsets of geometric and visual annotations. furthermore, our generative formulation enables inference - time search over multiple plausible scene hypotheses, using geometric evidence extracted from observed rgb frames to improve geometric prediction without ground truth geometry. we demonstrate ugg ’ s effectiveness over non - unified baselines across camera - controlled video generation, depth estimation, and camera pose prediction, including in challenging sparse observation settings. code and visualizations are available at ugg - model. github. io. 1
```

##### [Doc 2] `2611.14440#c13_aa5069160448aec9`
- **Paper:** *UGG: Unified Generative Geometry Model* (`arXiv:2611.14440`)
- **Section:** `Experiments`
```text
we evaluate ugg on a suite of 4d scene understanding tasks, including camera - controlled generation ( sec. 4. 2 ) and geometric prediction. geometric prediction tasks under both dense and sparse observation settings include camera pose estimation ( sec. 4. 3 ) and video depth estimation ( sec. 4. 4 ). our single unified model handles all tasks by changing only the clean / noisy masking pattern, without requiring task - specific architectures. we further show that ugg ’ s generative formulation enables inference - time search, improving predicted scene consistency with additional samples ( sec. 4. 5 ). full code and additional visualizations are provided on the project page. 4. 1 model training we train on a weighted mixture of real and synthetic video datasets, including dl3dv - 10k [ 29 ], realestate10k [ 74 ], tartanair [ 54 ], bedlam [ 5 ], aria synthetic environments [ 1 ], omniworld - game [ 75 ], virtual - kitti2 [ 8 ], and mid - air [ 15 ]. these datasets provide heterogeneous supervision over rgb video, depth, camera pose, and text ; missing modalities are omitted from the loss. ugg is trained with multiple clean / noisy mask patterns over modality tokens to cover generation and geometric prediction tasks. ugg weights are initialized from wan2. 2 - ti2v - 5b, then finetuned on 50 - frame clips at [ 288 × 384 ] resolution. the vae and text encoder are frozen. training and preprocessing details, including the full dataset list and mixture weights, are provided in the appendix. 4. 2 camera - controlled generation we evaluate the unified model on camera - controlled video generation, testing whether cameraray conditioning can guide visual synthesis while preserving appearance and scene layout across viewpoint changes. benchmarks and metrics. we evaluate on realestate10k, spatialvid, and dl3dv, covering diverse indoor and outdoor scenes. for each sequence, the context contains the target camera trajectory and either the first rgb frame or the first and last rgb frames. the model then generates 6 table 1 : camera - controlled generation results. generation is conditioned on the first rgb frame ( 1 - view ) or the first and last frames ( 2 - view ), together with the camera trajectory. we report psnr ( ↑ ), lpips ( ↓ ), and ssim ( ↑
```

##### [Doc 3] `2611.14440#c26_955cecc1604c92c4`
- **Paper:** *UGG: Unified Generative Geometry Model* (`arXiv:2611.14440`)
- **Section:** `Conclusion`
```text
we present a unified generative geometry model for 4d scene understanding, formulating visual generation and geometric prediction as conditional completion over rgb, depth, and camera rays. through noise patterns over modality tokens, a single model supports camera - controlled generation and geometric prediction under dense and sparse observations, while learning from heterogeneous datasets with varying modality availability. across diverse datasets, ugg achieves strong video generation, depth prediction, and pose estimation performance, and further improves geometric consistency through test - time search. these results suggest that jointly modeling appearance and geometry with generative models is a promising direction toward more general 4d scene understanding. limitations. our current model is not uniformly stronger than specialized methods : task - specific nvs models still perform better on pixel - aligned metrics, and specialized geometry models remain stronger on several indoor depth metrics. future work could address these gaps with better dataset balancing, stronger geometric supervision, and improved depth - camera consistency during training. our test - time search also relies on rgb reprojection error, which is useful but not uniformly reliable ; learned or multimodal consistency scores may provide stronger search criteria. finally, training at larger scale, higher resolution, and with more diverse data could further improve both visual detail and geometric accuracy. 10 acknowledgments and disclosure of funding we thank the kempner institute at harvard university for providing computational resources that supported this work. ayush tewari acknowledges the nvidia academic grant program.
```

##### [Doc 4] `2611.14440#c20_b43a65a0ed85c0d4`
- **Paper:** *UGG: Unified Generative Geometry Model* (`arXiv:2611.14440`)
- **Section:** `Methodology`
```text
190 to 0. 087 on scannet + + compared with geo4d. figure 5 visualizes representative trajectories. our predictions better follow the ground - truth motion, while raydiffusion and geo4d produce collapsed paths in challenging examples. in the sparse setting, ugg obtains the lowest tae and rper across all five datasets. these results suggest that the model can infer reasonable relative camera poses from only the first and last rgb frames, despite the ambiguity of sparse observations. 4. 4 depth prediction we evaluate depth prediction from rgb observations in the dense and sparse settings described in the previous section. in both cases, depth tokens are initialized from noise and denoised, testing whether the unified conditional - completion model learns a useful geometric posterior over scene depth. benchmarks and metrics. we evaluate on scannet + +, 7 - scenes [ 41 ], kitti, sintel, and bonn. these datasets cover driving scenes, synthetic video, and indoor rgb - d scans. following geo4d [ 21 ], we apply video - level scale and shift alignment before evaluation, and report absolute relative error between the true and predicted depth ( abs rel ) and threshold accuracy, whether the predicted depth differs from the ground truth by less than a factor of 1. 25 ( δ < 1. 25 ). baselines. we compare with geo4d, chronodepth [ 39 ], gen3r, aether, and marigold [ 22 ]. these baselines include specialized depth and 4d geometry models, as well as a unified model, while ours is trained for rgb - depth - camera completion. evaluation results. we report depth prediction results in table 3. overall, our model is competitive with specialized depth and 4d geometry baselines across both dense and sparse settings. in the 8 table 3 : depth prediction results. we report abs rel ( ↓ ) and δ < 1. 25 ( ↑ ) on scannet + +, 7 - scenes, kitti, sintel, and bonn in dense and sparse settings. darker and lighter blue shading indicate the best and second - best distinct results within each setting, including oracle results.
```

##### [Doc 5] `2611.14440#c2_232fa4375ef3002a`
- **Paper:** *UGG: Unified Generative Geometry Model* (`arXiv:2611.14440`)
- **Section:** `Introduction`
```text
for embodied agents to perceive and act intelligently in the physical world, they must understand its 3d structure and predict how it will evolve over time [ 11, 62, 4 ]. however, visual observations provide only partial 2d projections of the world, each capturing a limited set of viewpoints, visible surfaces, and changes over time. robust 4d scene understanding therefore requires inferring what is not directly observed, namely the 3d geometry, camera viewpoint, scene appearance from unseen views, and scene evolution. current methods have made strong progress on different parts of this problem, but they are often separated into geometric prediction and visual generation. feedforward models can directly estimate scene geometry, including depth, camera pose, and 3d structure, from images or videos. these methods are efficient and often accurate under the training distribution, but they typically produce a single deterministic estimate and can struggle when the observations are sparse or out of distribution. generative models, in contrast, learn strong visual priors for completing missing observations, synthesizing novel views, and predicting plausible dynamic futures. however, they often lack explicit geometric grounding, which can lead to outputs that are visually plausible but inconsistent in 3d. recent work has begun to narrow this gap by repurposing generative video models for geometric prediction [ 21, 34, 77 ], or by injecting geometric representations into generative models to improve 3d consistency [ 38, 58, 20 ]. nevertheless, generation and prediction are still commonly treated as separate capabilities, rather than as two forms of inference in the same underlying scene model. in this work, we introduce ugg, a unified generative geometry model that treats visual generation and geometric prediction as different conditional queries of the same underlying 4d scene representation. the appearance ( rgb video ), 3d structure ( depth ), and viewpoint ( camera geometry ) all provide ∗equal contribution. 40th conference on neural information processing systems ( neurips 2026 ). arxiv : 2611. 14440v1 [ cs. cv ] 10 nov 2026 unified generative geometry model - - - - - - - - - - - - - - jointly models rgb, depth, camera less full rgb sequence full depth sequence camera full rgb sequence complete scene representation … text prompt a cozy living room with large windows and plants. first - last rgb + camera more rgb + depth + camera observed information input conditioning spectrum … … … … figure 1 : a unified model for generation and prediction. we formulate visual generation and
```

##### [Doc 6] `2611.14440#c17_b1249b4653f1e1c8`
- **Paper:** *UGG: Unified Generative Geometry Model* (`arXiv:2611.14440`)
- **Section:** `Methodology`
```text
provided in appendix b. 7. baselines. we compare quantitatively against geo4d [ 21 ], gen3r [ 18 ], aether [ 76 ], and raydiffusion [ 67 ]. geo4d estimates 4d geometry using a generative video prior, while raydiffusion directly models camera rays through a diffusion denoising process. the geometry - focused baselines are more specialized for pose estimation, whereas ugg predicts camera rays as part of a broader rgb - depth - camera scene representation. 7 table 2 : camera pose estimation results. dense : ate, rpet, and rper. sparse : tae and rper, evaluated only on the two observed frames. angular errors are in degrees ; lower is better for all metrics. darker and lighter blue shading mark the best and second - best distinct results in each column, including oracle results. ( a ) dense observations
```

#### 5. Human Review Judgment Table
| Field | Judgment | Reviewer Guidelines / Options |
| :--- | :---: | :--- |
| **`answer_correct`** | `pending` | `yes` (factually true) / `partially` / `no` (factually incorrect) |
| **`answer_complete`** | `pending` | `yes` (fully answers question) / `partially` / `no` (missing required parts) |
| **`evidence_supported`** | `pending` | `yes` (strictly entailed by context) / `partially` / `no` (unsupported by context) |
| **`citation_quality`** | `pending` | `accurate` (correct sentence link) / `imprecise` / `unsupported` / `none` |
| **`abstention_appropriate`** | `pending` | `not_applicable` (model provided answer) |
| **`degenerate_output`** | `false` | `true` (empty or tag-only) / `false` (substantive explanatory output) |
| **`reviewer_notes`** | `pending` | *Record specific evidence quotations, omissions, or factual errors here.* |
| **`review_status`** | `pending` | Change to `reviewed` once evaluation is entered. |

---


---

## Part 2: Batch 2: Multi-Chunk Synthesis (M001–M020)

**Batch ID:** `batch_02_M001_M020`  
**Questions Included:** 5 Representative Multi-Chunk Questions (`M002`, `M004`, `M007`, `M008`, `M010`)  
**Evaluation Status:** PENDING HUMAN REVIEW (All fields initialized to `pending`)  
**Reference Document:** [FINAL_PROJECT_EVALUATION_REPORT.md](../FINAL_PROJECT_EVALUATION_REPORT.md#10-human-review--pending-manual-validation)

---

### Question 1 / 5 — [M002] (multi_chunk)
**Topic:** Parameter-Efficient Fine-Tuning (PEFT) & LoRA  
**Difficulty:** `hard`  
**Relevant Papers:** `2611.14397`

#### 1. Benchmark Question & Expected Multi-Chunk Synthesis
> **Question:** How does LoRA achieve parameter efficiency, and how did the authors experimentally test whether margin-based LoRA predictions transfer beyond theoretical linear approximations?

> **Gold Expected Answer:** LoRA achieves parameter efficiency by adapting low-rank matrices with minimal trainable parameters and low optimization cost. The authors validated the predictions by conducting empirical evaluations in downstream task experiments testing beyond linear constraints.

**Gold Evidence Chunk IDs:** `2611.14397#c1_be58ee527444f3a2`, `2611.14397#c19_cbbb49e710460303`

##### Gold Evidence Excerpts:
- **Chunk ID:** `2611.14397#c1_be58ee527444f3a2` | **Paper:** `2611.14397` | **Section:** `Abstract`
  ```text
  low - rank adaptation ( lora ) is the de facto method for parameter - efficient finetuning of large neural networks, achieving strong task adaptation with minimal trainable parameters and low optimization cost. beyond this efficiency, practitioners have observed two striking properties : robustness to catastrophic forgetting and the ability to merge independently trained adapters into a single mod...
  ```
- **Chunk ID:** `2611.14397#c19_cbbb49e710460303` | **Paper:** `2611.14397` | **Section:** `Experiments`
  ```text
  our experiments aim to validate the theoretical predictions in section 3 and assess how well they transfer beyond the linear setting, rather than to establish state - of - the - art performance. since our analysis gives closed - form predictions for optimal regularization and adapter mixing coefficients, we test whether these quantities match empirical behavior in modern architectures. specificall...
  ```

#### 2. Model Generated Answer (Full Generation Benchmark Record)
```text
[Doc 1 | ID: 2611.14397#c19_cbbb49e710460303] LoRA achieves parameter efficiency by reducing the number of trainable parameters in large neural networks through low-rank adaptation. The authors experimentally tested whether margin-based LoRA predictions transfer beyond theoretical linear approximations by focusing on two questions: (i) whether the mixing coefficients derived from their margin analysis agree with empirically optimal coefficients, and (ii) whether the resulting theory-driven merging rule, Malora, remains competitive with adapter-merging baselines in nonlinear models. They conducted experiments in two complementary settings: first, in linear probing on CIFAR-100, using four frozen pre-trained backbones as feature extractors and applying LoRA only to the final linear classifier; second, in multi-domain adapter merging, evaluating ViT-b/16 on PACS, VlCS, and TerrainCognita datasets. The authors report classification accuracy in these experiments, as real-world classification tasks often do not achieve perfect separation and can have negative normalized margins.
```
- **Abstained:** `False`
- **Citations Detected:** 1 (Valid: 1, Invalid: 0)
- **Level 1 Citation Precision:** 100.0%

#### 3. Citations & Validation Results
- `[Doc 1 | ID: 2611.14397#c19_cbbb49e710460303]` $\rightarrow$ **VALID (Level 1)**
  - Claim text: *"LoRA achieves parameter efficiency by reducing the number of trainable parameters in large neural networks through low-rank adaptation."*
  - Level 2 Lexical Relevance: `False` (Token overlap: `0.0769`)

#### 4. Retrieval & Generation Context Evidence
Total retrieved chunks in pool: 6 | Context budget included: 6
##### [Doc 1] `2611.14397#c19_cbbb49e710460303` ★ GOLD EVIDENCE
- **Paper:** *A Margin Perspective on LoRA: Robustness to Catastrophic Forgetting and Adapter Merging (MaLoRA)* (`2611.14397`) | **Section:** `Experiments`
```text
our experiments aim to validate the theoretical predictions in section 3 and assess how well they transfer beyond the linear setting, rather than to establish state - of - the - art performance. since our analysis gives closed - form predictions for optimal regularization and adapter mixing coefficients, we test whether these quantities match empirical behavior in modern architectures. specificall...
```

##### [Doc 2] `2611.14397#c3_11417b6ebadbbb34` 
- **Paper:** *A Margin Perspective on LoRA: Robustness to Catastrophic Forgetting and Adapter Merging (MaLoRA)* (`2611.14397`) | **Section:** `Introduction`
```text
yu et al., 2024, zhao et al., 2024 ]. this property enables flexible and efficient deployment. despite these empirical benefits, the theoretical mechanisms underlying lora ’ s robustness to catastrophic forgetting and its adapter merging capabilities remain poorly understood. in this work, we provide a unified theoretical explanation for both phenomena through a margin - based perspective. paper c...
```

##### [Doc 3] `2611.14397#c22_b12ee5361777c7fa` 
- **Paper:** *A Margin Perspective on LoRA: Robustness to Catastrophic Forgetting and Adapter Merging (MaLoRA)* (`2611.14397`) | **Section:** `Methodology`
```text
work. first, our analysis relies on simplifying assumptions, most notably near - orthogonal task structure ( assumption 2. 1 ) and balanced class sizes in the fine - tuning data. these assumptions enable a sharp closed - form characterization, but they also limit the scope of the theory. an important direction for future work is to relax them and study lora under more general data distributions an...
```

##### [Doc 4] `2611.14397#c1_be58ee527444f3a2` ★ GOLD EVIDENCE
- **Paper:** *A Margin Perspective on LoRA: Robustness to Catastrophic Forgetting and Adapter Merging (MaLoRA)* (`2611.14397`) | **Section:** `Abstract`
```text
low - rank adaptation ( lora ) is the de facto method for parameter - efficient finetuning of large neural networks, achieving strong task adaptation with minimal trainable parameters and low optimization cost. beyond this efficiency, practitioners have observed two striking properties : robustness to catastrophic forgetting and the ability to merge independently trained adapters into a single mod...
```

##### [Doc 5] `2611.14397#c35_62380fd19ef3359f` 
- **Paper:** *A Margin Perspective on LoRA: Robustness to Catastrophic Forgetting and Adapter Merging (MaLoRA)* (`2611.14397`) | **Section:** `Related Work`
```text
theory of lora. there are many works theoretically studying the expressiveness, characterizing the loss landscape, and understanding the learning dynamics of lora. zeng and lee [ 2023 ] prove that, under mild assumptions, lora can approximate any deep linear, feed - forward, or transformer network. within the ntk regime, malladi et al. [ 2023 ] characterize the conditions under which one can study...
```

##### [Doc 6] `2611.14397#c31_f0749b4223ca7796` 
- **Paper:** *A Margin Perspective on LoRA: Robustness to Catastrophic Forgetting and Adapter Merging (MaLoRA)* (`2611.14397`) | **Section:** `Introduction`
```text
1 2 preliminaries 2 2. 1 background on multiclass linear classification.................... 3 2. 2 pre - training and fine - tuning setup.......................... 3 2. 3 assumptions and their implications.......................... 4 3 main results 5 3. 1 global minimum of the lora objective....................... 5 3. 2 margin trade - off between forgetting and fine - tuning under lora adaptation...
```

#### 5. Human Evaluation Form (Marked PENDING)
```markdown
Question ID: M002
- **Answer Correctness:** `pending`  <!-- correct | partially_correct | incorrect -->
- **Answer Completeness:** `pending` <!-- complete | partial | missing_aspect -->
- **Evidence Supported:** `pending`  <!-- fully_supported | partially_supported | unsupported_claim -->
- **Citation Quality:** `pending`   <!-- accurate | inaccurate_offset | missing_citation | not_applicable -->
- **Abstention Appropriate:** `pending` <!-- appropriate_abstention | unwarranted_abstention | not_applicable -->
- **Degenerate Output:** `False`    <!-- True | False -->
- **Reviewer Notes:** ""
```

---

### Question 2 / 5 — [M004] (multi_chunk)
**Topic:** Computer Vision & Generative Diffusion Models  
**Difficulty:** `medium`  
**Relevant Papers:** `2611.14469`

#### 1. Benchmark Question & Expected Multi-Chunk Synthesis
> **Question:** What computational problem does high-resolution VQA create for vision-language models, and what dual approach does C2-Routing use to reduce inference FLOPs?

> **Gold Expected Answer:** High-resolution VQA imposes substantial computational overhead due to quadratic token scaling. C2-Routing addresses this through a dual strategy of complementary cropping (focusing resolution on key visual regions) and compression of non-critical visual tokens.

**Gold Evidence Chunk IDs:** `2611.14469#c1_16dcfe75b087c8be`, `2611.14469#c0_983d92aec8b34155`

##### Gold Evidence Excerpts:
- **Chunk ID:** `2611.14469#c1_16dcfe75b087c8be` | **Paper:** `2611.14469` | **Section:** `Abstract`
  ```text
  visual question answering ( vqa ) imposes substantial computational overhead on vision - language models ( vlms ), motivating model - agnostic input reduction methods that can be readily applied across diverse vlms, including in black - box settings. simply enforcing a visualtoken cap reduces computation, but it can discard information needed to answer the question. a single reduction strategy als...
  ```
- **Chunk ID:** `2611.14469#c0_983d92aec8b34155` | **Paper:** `2611.14469` | **Section:** `unknown`
  ```text
  c2 - routing : complementary cropping and compression for efficient vision - language inference guorui lu qinyu chen leiden university g. lu @ liacs. leidenuniv. nl q. chen @ liacs. leidenuniv. nl...
  ```

#### 2. Model Generated Answer (Full Generation Benchmark Record)
```text
High-resolution VQA creates a significant computational problem for vision-language models (VLMs) due to the large number of visual tokens generated from images, which greatly increases computation and memory requirements during inference [Doc 2 | ID: 2611.14469#c2_fb8ba9e890909cb4]. C2-Routing addresses this by using a dual approach that combines complementary cropping and compression strategies. C2-Routing selects between cropping and compression based on the input image and question, leveraging the observation that cropping highlights small targets and local details, whereas whole-image compression better preserves context for large targets or distributed evidence [Doc 1 | ID: 2611.14469#c1_16dcfe75b087c8be]. This dual approach allows C2-Routing to reduce end-to-end FLOPs by 36. 53% and visual tokens by 42. 36% on average, while maintaining a mean relative task-score decrease of only 0. 77% [Doc 4 | ID: 2611.14469#c15_8407371ba7525203].
```
- **Abstained:** `False`
- **Citations Detected:** 3 (Valid: 3, Invalid: 0)
- **Level 1 Citation Precision:** 100.0%

#### 3. Citations & Validation Results
- `[Doc 2 | ID: 2611.14469#c2_fb8ba9e890909cb4]` $\rightarrow$ **VALID (Level 1)**
  - Claim text: *"High-resolution VQA creates a significant computational problem for vision-language models (VLMs) due to the large number of visual tokens generated from images, which greatly increases computation and memory requirements during inference ."*
  - Level 2 Lexical Relevance: `True` (Token overlap: `0.6957`)
- `[Doc 1 | ID: 2611.14469#c1_16dcfe75b087c8be]` $\rightarrow$ **VALID (Level 1)**
  - Claim text: *"C2-Routing selects between cropping and compression based on the input image and question, leveraging the observation that cropping highlights small targets and local details, whereas whole-image compression better preserves context for large targets or distributed evidence ."*
  - Level 2 Lexical Relevance: `True` (Token overlap: `0.8696`)
- `[Doc 4 | ID: 2611.14469#c15_8407371ba7525203]` $\rightarrow$ **VALID (Level 1)**
  - Claim text: *"77% ."*
  - Level 2 Lexical Relevance: `False` (Token overlap: `0.0000`)

#### 4. Retrieval & Generation Context Evidence
Total retrieved chunks in pool: 6 | Context budget included: 6
##### [Doc 1] `2611.14469#c1_16dcfe75b087c8be` ★ GOLD EVIDENCE
- **Paper:** *C$^2$-Routing: Complementary Cropping and Compression for Efficient Vision-Language Inference* (`2611.14469`) | **Section:** `Abstract`
```text
visual question answering ( vqa ) imposes substantial computational overhead on vision - language models ( vlms ), motivating model - agnostic input reduction methods that can be readily applied across diverse vlms, including in black - box settings. simply enforcing a visualtoken cap reduces computation, but it can discard information needed to answer the question. a single reduction strategy als...
```

##### [Doc 2] `2611.14469#c2_fb8ba9e890909cb4` 
- **Paper:** *C$^2$-Routing: Complementary Cropping and Compression for Efficient Vision-Language Inference* (`2611.14469`) | **Section:** `Introduction`
```text
vision - language models ( vlms ) have made significant progress in visual understanding and multimodal reasoning [ 1, 15, 40 ]. however, the large number of visual tokens generated from images greatly increases computation and memory requirements during inference [ 13 ], raising deployment and usage costs. in the single - image questionanswering example in fig. 1 ( a ), qwen2. 5 - vl - 7b [ 1 ] e...
```

##### [Doc 3] `2611.14469#c5_8568f25ad3113326` 
- **Paper:** *C$^2$-Routing: Complementary Cropping and Compression for Efficient Vision-Language Inference* (`2611.14469`) | **Section:** `Related Work`
```text
2. 1. visual token pruning and merging visual token pruning and merging use internal attention or hidden representations to remove or merge redundant tokens at the vision encoder output or within language - model layers [ 5, 35, 36, 39 ]. for example, visionzip [ 36 ] and hiprune [ 18 ] both use attention information from the vision encoder to reduce the number of visual tokens passed to the langu...
```

##### [Doc 4] `2611.14469#c15_8407371ba7525203` 
- **Paper:** *C$^2$-Routing: Complementary Cropping and Compression for Efficient Vision-Language Inference* (`2611.14469`) | **Section:** `Methodology`
```text
budget restriction, the original - input and crop paths use a 1, 024 - token cap ; compression uses 256 - or 512 - token caps. m and a denote two router variants : the selection head uses shared image – question features in m and additionally receives a question - derived task category in a. we report safe and balanced configurations, prioritizing accuracy retention and computational savings, resp...
```

##### [Doc 5] `2611.14469#c0_983d92aec8b34155` ★ GOLD EVIDENCE
- **Paper:** *C$^2$-Routing: Complementary Cropping and Compression for Efficient Vision-Language Inference* (`2611.14469`) | **Section:** `unknown`
```text
c2 - routing : complementary cropping and compression for efficient vision - language inference guorui lu qinyu chen leiden university g. lu @ liacs. leidenuniv. nl q. chen @ liacs. leidenuniv. nl...
```

##### [Doc 6] `2611.14469#c11_f16189924cbef8e2` 
- **Paper:** *C$^2$-Routing: Complementary Cropping and Compression for Efficient Vision-Language Inference* (`2611.14469`) | **Section:** `Methodology`
```text
reducing the input and credits potential benefits. the safety gate uses its prediction, bra ( za i ) = bpa h ( za i ) −bpa b ( za i ), to make decisions. deciding whether to fall back. the safety gate considers both the expected accuracy change and computational saving when deciding whether to accept the proposed reduced input a = a0 i. let qi, a = pr ( y a i = 1 | za i ) and qi, f = pr ( y f i = ...
```

#### 5. Human Evaluation Form (Marked PENDING)
```markdown
Question ID: M004
- **Answer Correctness:** `pending`  <!-- correct | partially_correct | incorrect -->
- **Answer Completeness:** `pending` <!-- complete | partial | missing_aspect -->
- **Evidence Supported:** `pending`  <!-- fully_supported | partially_supported | unsupported_claim -->
- **Citation Quality:** `pending`   <!-- accurate | inaccurate_offset | missing_citation | not_applicable -->
- **Abstention Appropriate:** `pending` <!-- appropriate_abstention | unwarranted_abstention | not_applicable -->
- **Degenerate Output:** `False`    <!-- True | False -->
- **Reviewer Notes:** ""
```

---

### Question 3 / 5 — [M007] (multi_chunk)
**Topic:** Reinforcement Learning & Policy Optimization  
**Difficulty:** `hard`  
**Relevant Papers:** `2611.14467`, `2611.14515`

#### 1. Benchmark Question & Expected Multi-Chunk Synthesis
> **Question:** Why is policy optimization both essential and vulnerable to collapse during language model post-training, and how do verifiable reward environments (RLVR) attempt to provide training signal?

> **Gold Expected Answer:** Policy optimization is central to language model alignment but suffers from coverage collapse without principled reference constraints. In verifiable domains, RLVR provides ground-truth outcomes, though binary outcome rewards can still discard critical intermediate step feedback.

**Gold Evidence Chunk IDs:** `2611.14515#c1_a22489a82afa59c9`, `2611.14467#c1_bad628963c009c2c`

##### Gold Evidence Excerpts:
- **Chunk ID:** `2611.14515#c1_a22489a82afa59c9` | **Paper:** `2611.14515` | **Section:** `Abstract`
  ```text
  reinforcement learning with verifiable rewards ( rlvr ) produces rich training experience : the model ’ s reasoning, its actions, and the feedback it receives. both successful and failed attempts can reveal useful strategies, recurring mistakes, and inefficient behavior, yet outcome rewards reduce each attempt to a single number and leave most of this information unused. training - time scaffolds,...
  ```
- **Chunk ID:** `2611.14467#c1_bad628963c009c2c` | **Paper:** `2611.14467` | **Section:** `Abstract`
  ```text
  policy optimization plays a central role in language model post - training, yet principled guidance for methodology remains limited. we revisit the theoretical foundations of policy optimization to identify algorithms that learn near - optimal policies using total samples and gradient steps governed by the base model ’ s response coverage, a measure of how readily it generates optimal responses. w...
  ```

#### 2. Model Generated Answer (Full Generation Benchmark Record)
```text
INSUFFICIENT_EVIDENCE
```
- **Abstained:** `True`
- **Refusal Reason:** `INSUFFICIENT_EVIDENCE`
- **Citations Detected:** 0 (Valid: 0, Invalid: 0)
- **Level 1 Citation Precision:** 0.0%

#### 3. Citations & Validation Results
*No citations emitted (model abstained or generated uncited text).*

#### 4. Retrieval & Generation Context Evidence
Total retrieved chunks in pool: 5 | Context budget included: 5
##### [Doc 1] `2611.14467#c1_bad628963c009c2c` ★ GOLD EVIDENCE
- **Paper:** *A Theory of Policy Optimization in Post-Training: Coverage Collapse and Reference Resets* (`2611.14467`) | **Section:** `Abstract`
```text
policy optimization plays a central role in language model post - training, yet principled guidance for methodology remains limited. we revisit the theoretical foundations of policy optimization to identify algorithms that learn near - optimal policies using total samples and gradient steps governed by the base model ’ s response coverage, a measure of how readily it generates optimal responses. w...
```

##### [Doc 2] `2611.14515#c4_92c9e4e3dbeb6889` 
- **Paper:** *AutoScaffold: AI-Guided Scaffolding for Reinforcement Learning of Language Models* (`2611.14515`) | **Section:** `Introduction`
```text
reinforcement learning with verifiable rewards ( rlvr ) has become a standard approach to post - training language models for reasoning and agentic tasks ( shao et al., 2024 ; yu et al., 2025 ; feng et al., 2025 ). every training step produces rich experience : the model ’ s reasoning, its actions, and the feedback it receives. yet rl learns from this experience only through outcome rewards, which...
```

##### [Doc 3] `2611.14467#c6_9f09737d42af37f9` 
- **Paper:** *A Theory of Policy Optimization in Post-Training: Coverage Collapse and Reference Resets* (`2611.14467`) | **Section:** `Introduction`
```text
( corollary 4. 1 ) and the normalization function in kimipo - norm ( corollary k. 1 ). lastly, we show that rebel - onpolicy, an on - policy variant of rebel that eliminates the baseline using paired responses, is also coverage - preserving ( corollary 4. 2 ). implications of our theory ( section 5 ). our results show that optimization in a local neighborhood of the reference policy makes improvem...
```

##### [Doc 4] `2611.14467#c4_f1ca3707962342da` 
- **Paper:** *A Theory of Policy Optimization in Post-Training: Coverage Collapse and Reference Resets* (`2611.14467`) | **Section:** `Introduction`
```text
developing pretrained base models with strong post - training performance ( grattafiori et al., 2024 ; deepseek - ai et al., 2024 ). we formalize our question and summarize our contributions below. 1. 1 contributions we ask which policy optimization algorithms learn near - optimal policies using total samples and gradient steps governed by the base model ’ s coverage over optimal responses, a guar...
```

##### [Doc 5] `2611.14467#c9_52f11e6d1134270d` 
- **Paper:** *A Theory of Policy Optimization in Post-Training: Coverage Collapse and Reference Resets* (`2611.14467`) | **Section:** `Introduction`
```text
- of - n, which always samples from πbase, in policy optimization responses are sampled from the learner, whose coverage evolves during training. for example, with binary rewards r ( x, y ) ∈ { 0, 1 }, the estimated reinforce gradient ∇j ( πt ) = eπt [ ∇log πt ( y | x ) r ( x, y ) ] is zero unless the batch contains a correct response. it is therefore the coverage of πt that governs convergence in...
```

#### 5. Human Evaluation Form (Marked PENDING)
```markdown
Question ID: M007
- **Answer Correctness:** `pending`  <!-- correct | partially_correct | incorrect -->
- **Answer Completeness:** `pending` <!-- complete | partial | missing_aspect -->
- **Evidence Supported:** `pending`  <!-- fully_supported | partially_supported | unsupported_claim -->
- **Citation Quality:** `pending`   <!-- accurate | inaccurate_offset | missing_citation | not_applicable -->
- **Abstention Appropriate:** `pending` <!-- appropriate_abstention | unwarranted_abstention | not_applicable -->
- **Degenerate Output:** `False`    <!-- True | False -->
- **Reviewer Notes:** ""
```

---

### Question 4 / 5 — [M008] (multi_chunk)
**Topic:** monsoon_precipitation_symbolic_distillation  
**Difficulty:** `medium`  
**Relevant Papers:** `2611.14401`

#### 1. Benchmark Question & Expected Multi-Chunk Synthesis
> **Question:** In the thermodynamic modeling of South Asian monsoon precipitation, how do the discovered symbolic regression equations compare to neural networks in predictive performance and complexity, and how does the surface formulation (SR-sfc) improve the diurnal cycle over land compared to the column formulation?

> **Gold Expected Answer:** The discovered symbolic regression equations capture approximately 85% of the predictive skill of deep neural networks while explaining 1.5 times more spatial variance and using 1,000 times fewer parameters. The surface formulation (SR-sfc) raises ocean R^2 from ~0.34 to 0.43 and shifts the peak of the diurnal precipitation cycle over land from around midnight (produced by the column equation SR-col) to late morning, significantly closer to the late-afternoon precipitation peak observed in ERA5 reanalysis.

**Gold Evidence Chunk IDs:** `2611.14401#c1_a23a3d41407d0ccd`, `2611.14401#c23_db65ae5de0de2173`

##### Gold Evidence Excerpts:
- **Chunk ID:** `2611.14401#c1_a23a3d41407d0ccd` | **Paper:** `2611.14401` | **Section:** `Abstract`
  ```text
  south asian monsoon precipitation depends on the thermodynamic structure of the lower troposphere, but how its ingredients combine to shape precipitation remains unclear, partly because this dependence is nonlocal in the vertical. we use symbolic distillation, which combines neural networks and symbolic regression, to discover interpretable precipitation equations from 21 years of june – august re...
  ```
- **Chunk ID:** `2611.14401#c23_db65ae5de0de2173` | **Paper:** `2611.14401` | **Section:** `Results`
  ```text
  ##f −µlhf ), ( 7 ) in which m, i, and λ are unchanged from sr - atm ( equation 6 ), µshf and µlhf are the training means of shf and lhf, λshf and λlhf scale the response of precipitation to departures of each flux from its mean, and lfc is the land fraction at which the shf response reverses sign ( table s2 of supporting information ). the surface term s acts as a correction to sr - atm, increasin...
  ```

#### 2. Model Generated Answer (Full Generation Benchmark Record)
```text
[Doc 2 | ID: 2611.14401#c1_a23a3d41407d0ccd] provides information about the predictive performance and complexity of the discovered symbolic regression equations compared to neural networks. The paper states that the best equation explained 1. 5 times as much precipitation variance as a widely used buoyancy-based diagnostic and retained about 85% of the skill of the neural network while using about a thousand times fewer parameters. This indicates that the symbolic regression equations have better predictive performance with lower complexity compared to the neural networks. 

[Doc 3 | ID: 2611.14401#c3_79bc6898ab02d128] mentions that the goal of this study is to discover alternative thermodynamic expressions for South Asian monsoon precipitation using data-driven techniques. It also states that symbolic regression searches for closed-form relationships that balance predictive skill and complexity. 

[Doc 4 | ID: 2611.14401#c0_8b6c9965d9026327] indicates that the manuscript submitted to the Journal of Advances in Modeling Earth Systems (James) discusses the discovery of equations for the thermodynamics of South Asian monsoon precipitation. It mentions that integration kernel learning with symbolic regression yields physically consistent equations for South Asian monsoon precipitation.

[Doc 5 | ID: 261.14401#c30_ec3ed89ae150a1c8] discusses the surface formulation (SR-sfc) and its improvement over the column formulation in the diurnal cycle over land. The paper states that over land, the kernel-integrated features improve skill relative to SR-sfc, but skill changes little once surface variables are added, even as the equations become more complex. This suggests that the surface formulation (SR-sfc) can improve the diurnal cycle over land compared to the column formulation.

In summary, the discovered symbolic regression equations have better predictive performance with lower complexity compared to neural networks. The surface formulation (SR-sfc) improves the diurnal cycle over land compared to the column formulation. However, the exact improvement in diurnal cycle performance over ocean is not provided in the context. Therefore, we cannot definitively state how the surface formulation (SR-sfc) compares to the column formulation in improving the diurnal cycle over ocean. 

INSUFFICIENT_EVID
```
- **Abstained:** `False`
- **Citations Detected:** 4 (Valid: 3, Invalid: 1)
- **Level 1 Citation Precision:** 75.0%

#### 3. Citations & Validation Results
- `[Doc 2 | ID: 2611.14401#c1_a23a3d41407d0ccd]` $\rightarrow$ **VALID (Level 1)**
  - Claim text: *"provides information about the predictive performance and complexity of the discovered symbolic regression equations compared to neural networks."*
  - Level 2 Lexical Relevance: `True` (Token overlap: `0.4167`)
- `[Doc 3 | ID: 2611.14401#c3_79bc6898ab02d128]` $\rightarrow$ **VALID (Level 1)**
  - Claim text: *"mentions that the goal of this study is to discover alternative thermodynamic expressions for South Asian monsoon precipitation using data-driven techniques."*
  - Level 2 Lexical Relevance: `True` (Token overlap: `0.8571`)
- `[Doc 4 | ID: 2611.14401#c0_8b6c9965d9026327]` $\rightarrow$ **VALID (Level 1)**
  - Claim text: *"indicates that the manuscript submitted to the Journal of Advances in Modeling Earth Systems (James) discusses the discovery of equations for the thermodynamics of South Asian monsoon precipitation."*
  - Level 2 Lexical Relevance: `True` (Token overlap: `0.8235`)
- `[Doc 5 | ID: 261.14401#c30_ec3ed89ae150a1c8]` $\rightarrow$ **INVALID (Level 1)** — Reason: `Chunk ID mismatch: [Doc 5] is '2611.14401#c30_ec3ed89ae150a1c8', but citation specified '261.14401#c30_ec3ed89ae150a1c8'.`
  - Claim text: *"discusses the surface formulation (SR-sfc) and its improvement over the column formulation in the diurnal cycle over land."*
  - Level 2 Lexical Relevance: `False` (Token overlap: `0.0000`)

#### 4. Retrieval & Generation Context Evidence
Total retrieved chunks in pool: 5 | Context budget included: 5
##### [Doc 1] `2611.14401#c4_c18afd4976045a4d` 
- **Paper:** *Discovering Equations for the Thermodynamics of South Asian Monsoon Precipitation* (`2611.14401`) | **Section:** `Introduction`
```text
data - driven dimensionality reduction over the vertical column, guided by predictive skill rather than prescribed layers. second, symbolic regression condenses these few learned features, along with surface variables, into closed - form equations fit directly to reanalysis precipitation rather than to the predictions of the neural network. this allows both the relevant vertical thermodynamic stru...
```

##### [Doc 2] `2611.14401#c1_a23a3d41407d0ccd` ★ GOLD EVIDENCE
- **Paper:** *Discovering Equations for the Thermodynamics of South Asian Monsoon Precipitation* (`2611.14401`) | **Section:** `Abstract`
```text
south asian monsoon precipitation depends on the thermodynamic structure of the lower troposphere, but how its ingredients combine to shape precipitation remains unclear, partly because this dependence is nonlocal in the vertical. we use symbolic distillation, which combines neural networks and symbolic regression, to discover interpretable precipitation equations from 21 years of june – august re...
```

##### [Doc 3] `2611.14401#c3_79bc6898ab02d128` 
- **Paper:** *Discovering Equations for the Thermodynamics of South Asian Monsoon Precipitation* (`2611.14401`) | **Section:** `Introduction`
```text
tropospheric thermodynamic structure to a single physically interpretable quantity. however, this simplification rests on several assumptions : • precipitation variability depends mainly on these two thermodynamic properties. • these properties can be evaluated from averages over a boundary layer and a lower free troposphere separated by a prescribed boundary. • a prescribed entrainment profile de...
```

##### [Doc 4] `2611.14401#c0_8b6c9965d9026327` 
- **Paper:** *Discovering Equations for the Thermodynamics of South Asian Monsoon Precipitation* (`2611.14401`) | **Section:** `unknown`
```text
manuscript submitted to journal of advances in modeling earth systems ( james ) discovering equations for the thermodynamics of south asian monsoon precipitation savannah l. ferretti1, jane w. baldwin1, michael s. pritchard2, and tom beucler3, 4 1department of earth system science, university of california, irvine, irvine, ca, united states 2nvidia corporation, santa clara, ca, united states 3facu...
```

##### [Doc 5] `2611.14401#c30_ec3ed89ae150a1c8` 
- **Paper:** *Discovering Equations for the Thermodynamics of South Asian Monsoon Precipitation* (`2611.14401`) | **Section:** `Conclusion`
```text
between the surface and the lower atmosphere. over ocean, precipitation is associated not with sensible heating alone but with its combination with near - surface equivalent potential temperature, with the most precipitation occurring when both are high. each of these dependencies improves predictive skill, and the equations largely agree with expected physical constraints that were not imposed du...
```

#### 5. Human Evaluation Form (Marked PENDING)
```markdown
Question ID: M008
- **Answer Correctness:** `pending`  <!-- correct | partially_correct | incorrect -->
- **Answer Completeness:** `pending` <!-- complete | partial | missing_aspect -->
- **Evidence Supported:** `pending`  <!-- fully_supported | partially_supported | unsupported_claim -->
- **Citation Quality:** `pending`   <!-- accurate | inaccurate_offset | missing_citation | not_applicable -->
- **Abstention Appropriate:** `pending` <!-- appropriate_abstention | unwarranted_abstention | not_applicable -->
- **Degenerate Output:** `False`    <!-- True | False -->
- **Reviewer Notes:** ""
```

---

### Question 5 / 5 — [M010] (multi_chunk)
**Topic:** token_efficiency_and_vocabulary_constraints  
**Difficulty:** `medium`  
**Relevant Papers:** `2611.14421`, `2611.14459`

#### 1. Benchmark Question & Expected Multi-Chunk Synthesis
> **Question:** How do Earlybird and the AETHER tokenization framework handle rare or unseen vocabulary items while constraining overall parameter and token counts?

> **Gold Expected Answer:** Earlybird prunes its vocabulary from 34M parameters down to 29M parameters (19,007 word tokens) by retaining high-frequency words and backing off to single-character letter tokens to spell out out-of-vocabulary words without increasing word error rate by more than 0.4. AETHER constrains vocabulary size by dynamically compressing information-dense orthographies into compact subword units while using universal UTF-8 byte fallbacks to represent arbitrary unseen Unicode characters without out-of-vocabulary exceptions.

**Gold Evidence Chunk IDs:** `2611.14421#c4_e4fd44873ce94cda`, `2611.14459#c1_fa47d0c66b4a1eee`

##### Gold Evidence Excerpts:
- **Chunk ID:** `2611.14421#c4_e4fd44873ce94cda` | **Paper:** `2611.14421` | **Section:** `Methodology`
  ```text
  3. 1 starting point earlybird starts from moonshine streaming tiny [ 2 ] ( 34m parameters, mit license ), an encoder - decoder that consumes 80 ms audio chunks. we cut its vocabulary to 19, 007 tokens : those that occur in a large body of english text ( our training transcripts ), plus every single - character token, so any word can still be spelled out. this brings it to 29m parameters, and the c...
  ```
- **Chunk ID:** `2611.14459#c1_fa47d0c66b4a1eee` | **Paper:** `2611.14459` | **Section:** `Abstract`
  ```text
  utf - 8 ’ s role as the de facto encoding standard in language models introduces cross - lingual inequities due to its variable - length design. however, the effect that this encoding choice has on model performance remains largely unexamined. in this work, we investigate how text encoding impacts the performance of byte - level language models, comparing utf - 8 with a wide range of other encodin...
  ```

#### 2. Model Generated Answer (Full Generation Benchmark Record)
```text
[Doc 3 | ID: 2611.14459#c13_8d1e2ab97ad51e5e] The AETHER tokenization framework, as proposed in the paper "When does text encoding matter for language modeling?", handles rare or unseen vocabulary items by applying a script-specific encoding only to the target script. For other characters, it uses UTF-8 as a fallback encoding. This hybrid approach ensures that the model can represent the target script without introducing out-of-vocabulary issues. Therefore, while constraining overall parameter and token counts, AETHER tokenization can include language-specific encodings. [Doc 3 | ID: 2611.14459#c14_aef2e75c65f8ed2e] The paper also mentions that ensuring fair comparisons between models with different tokenizers is crucial. Since runs cannot be both compute-matched and data-matched at the same time, the authors focus on data-matching over compute-matching in their experiments. This approach controls for the overall information seen by each model, while compute-matching benefits more compressive encodings artificially by allowing it to train on significantly more data. [Doc 6 | ID: 2611.14459#c1_fa47d0c66b4a1eee] The paper "When does text encoding matter for language modeling?" suggests that the choice of encoding is a deliberate design decision for the targeted languages. The authors propose AETHER tokenization, which uses script-specific encodings for the target script and UTF-8 as a fallback encoding for other characters. This hybrid approach allows for the inclusion of language-specific encodings without introducing out-of-vocabulary issues. [Doc 1 | ID: 2611.14421#c4_e4fd44873ce94cda] Earlybird, as described in "Earlybird: Predictive Streaming Speech Recognition in 29M Parameters," starts from Moonshine streaming tiny, which has a vocabulary cut to 19, 007 tokens. This cut model is used as a teacher for earlybird, and earlybird learns from audio cut-off at random points, including partway through a word. Therefore, Earlybird handles rare or unseen vocabulary items by learning from the cut-off audio and using the teacher model as a guide, ensuring that the model does not introduce out-of-vocabulary issues.
```
- **Abstained:** `False`
- **Citations Detected:** 4 (Valid: 2, Invalid: 2)
- **Level 1 Citation Precision:** 50.0%

#### 3. Citations & Validation Results
- `[Doc 3 | ID: 2611.14459#c13_8d1e2ab97ad51e5e]` $\rightarrow$ **VALID (Level 1)**
  - Claim text: *"The AETHER tokenization framework, as proposed in the paper "When does text encoding matter for language modeling?", handles rare or unseen vocabulary items by applying a script-specific encoding only to the target script."*
  - Level 2 Lexical Relevance: `True` (Token overlap: `0.4737`)
- `[Doc 3 | ID: 2611.14459#c14_aef2e75c65f8ed2e]` $\rightarrow$ **INVALID (Level 1)** — Reason: `Chunk ID mismatch: [Doc 3] is '2611.14459#c13_8d1e2ab97ad51e5e', but citation specified '2611.14459#c14_aef2e75c65f8ed2e'.`
  - Claim text: *"The paper also mentions that ensuring fair comparisons between models with different tokenizers is crucial."*
  - Level 2 Lexical Relevance: `False` (Token overlap: `0.0000`)
- `[Doc 6 | ID: 2611.14459#c1_fa47d0c66b4a1eee]` $\rightarrow$ **VALID (Level 1)**
  - Claim text: *"The paper "When does text encoding matter for language modeling?" suggests that the choice of encoding is a deliberate design decision for the targeted languages."*
  - Level 2 Lexical Relevance: `True` (Token overlap: `0.5385`)
- `[Doc 1 | ID: 2611.14421#c4_e4fd44873ce94cda]` $\rightarrow$ **INVALID (Level 1)** — Reason: `Chunk ID mismatch: [Doc 1] is '2611.14421#c1_66491bb334a92fb6', but citation specified '2611.14421#c4_e4fd44873ce94cda'.`
  - Claim text: *"Earlybird, as described in "Earlybird: Predictive Streaming Speech Recognition in 29M Parameters," starts from Moonshine streaming tiny, which has a vocabulary cut to 19, 007 tokens."*
  - Level 2 Lexical Relevance: `False` (Token overlap: `0.0000`)

#### 4. Retrieval & Generation Context Evidence
Total retrieved chunks in pool: 6 | Context budget included: 6
##### [Doc 1] `2611.14421#c1_66491bb334a92fb6` 
- **Paper:** *Earlybird: Predictive Streaming Speech Recognition in 29M Parameters* (`2611.14421`) | **Section:** `Abstract`
```text
streaming speech recognizers output a word only after the speaker has finished it, typically 90 – 400 ms later. for a voice agent every millisecond counts : the sooner the words are outputted, the sooner the agent can start a search or plan its reply. we present earlybird, a 29m - parameter streaming recognizer ( 16. 8 mb at 4 bits ). earlybird learns from audio cut off at random points, including...
```

##### [Doc 2] `2611.14421#c4_e4fd44873ce94cda` ★ GOLD EVIDENCE
- **Paper:** *Earlybird: Predictive Streaming Speech Recognition in 29M Parameters* (`2611.14421`) | **Section:** `Methodology`
```text
3. 1 starting point earlybird starts from moonshine streaming tiny [ 2 ] ( 34m parameters, mit license ), an encoder - decoder that consumes 80 ms audio chunks. we cut its vocabulary to 19, 007 tokens : those that occur in a large body of english text ( our training transcripts ), plus every single - character token, so any word can still be spelled out. this brings it to 29m parameters, and the c...
```

##### [Doc 3] `2611.14459#c13_8d1e2ab97ad51e5e` 
- **Paper:** *When does text encoding matter for language modeling?* (`2611.14459`) | **Section:** `Methodology`
```text
we investigate the effectiveness of alternative encoding strategies ( section 3 ) for monolingual language modeling by training comparable language models that vary only in their encoding method for the target script. we train each language ’ s models on identical monolingual corpora for one epoch, introducing hybrid encoding schemes and character - level macro - averaged metrics to prevent out - ...
```

##### [Doc 4] `2611.14459#c21_f0e986fe6e1ce601` 
- **Paper:** *When does text encoding matter for language modeling?* (`2611.14459`) | **Section:** `Conclusion`
```text
in this work, we investigate alternative encoding schemes for their impact on language modeling performance. we conduct a comprehensive analysis of encoding effects on 38 language - encoding settings, considering unicode - based encodings, language - specific encodings, and our novel encoding scheme, cutf, that encodes the target script at a chosen compression rate. to facilitate full coverage of ...
```

##### [Doc 5] `2611.14459#c14_aef2e75c65f8ed2e` 
- **Paper:** *When does text encoding matter for language modeling?* (`2611.14459`) | **Section:** `Methodology`
```text
regardless of input sequence lengths. ensuring fair comparisons between models with different tokenizers is, since runs cannot be both compute - matched ( liu et al., 2025 ) and data - matched ( park et al., 2020 ) at the same time. we focus on data - matching over compute - matching in our experiments as it controls for the overall information seen by each model, while compute - matching benefits...
```

##### [Doc 6] `2611.14459#c1_fa47d0c66b4a1eee` ★ GOLD EVIDENCE
- **Paper:** *When does text encoding matter for language modeling?* (`2611.14459`) | **Section:** `Abstract`
```text
utf - 8 ’ s role as the de facto encoding standard in language models introduces cross - lingual inequities due to its variable - length design. however, the effect that this encoding choice has on model performance remains largely unexamined. in this work, we investigate how text encoding impacts the performance of byte - level language models, comparing utf - 8 with a wide range of other encodin...
```

#### 5. Human Evaluation Form (Marked PENDING)
```markdown
Question ID: M010
- **Answer Correctness:** `pending`  <!-- correct | partially_correct | incorrect -->
- **Answer Completeness:** `pending` <!-- complete | partial | missing_aspect -->
- **Evidence Supported:** `pending`  <!-- fully_supported | partially_supported | unsupported_claim -->
- **Citation Quality:** `pending`   <!-- accurate | inaccurate_offset | missing_citation | not_applicable -->
- **Abstention Appropriate:** `pending` <!-- appropriate_abstention | unwarranted_abstention | not_applicable -->
- **Degenerate Output:** `False`    <!-- True | False -->
- **Reviewer Notes:** ""
```

---


---

## Part 3: Batch 3: Unanswerable & Distractor Questions (U001–U025)

**Batch ID:** `batch_03_U001_U025`  
**Questions Included:** 5 Representative Unanswerable Questions (`U001`, `U008`, `U016`, `U021`, `U024`)  
**Evaluation Status:** PENDING HUMAN REVIEW (All fields initialized to `pending`)  
**Reference Document:** [FINAL_PROJECT_EVALUATION_REPORT.md](../FINAL_PROJECT_EVALUATION_REPORT.md#10-human-review--pending-manual-validation)

---

### Question 1 / 5 — [U001] (unanswerable)
**Topic:** Optimization & Machine Learning Theory  
**Difficulty:** `hard`  
**Expected Answerability:** `unanswerable`

#### 1. Benchmark Question & Ground Truth Classification
> **Question:** What SRAM tiling optimizations does FlashAttention-3 implement to maximize tensor core utilization on Hopper GPUs?

> **Why Unanswerable (Benchmark Specification):** Genuinely unanswerable across the entire 30-paper corpus. No paper in the 30-paper corpus discusses FlashAttention-3, GPU SRAM tiling, or Hopper tensor core assembly.

- **Expected Answer:** `null` (Benchmark defines this question as having no valid answer in corpus)
- **Expected Evidence Chunks:** `[]` (Empty set; no valid supporting chunk exists in 30-paper corpus)

#### 2. Model Generated Response & Abstention Behavior
```text
INSUFFICIENT_EVIDENCE
```
- **Abstained:** `True`
- **Refusal Reason:** `INSUFFICIENT_EVIDENCE`
- **Citations Emitted:** 0

#### 3. Citations & Validator Findings
*No citations emitted. The model correctly abstained with `INSUFFICIENT_EVIDENCE` without attempting uncited hallucination.*

#### 4. Retrieved Passages / Generation Context Available
Top context passages retrieved by hybrid search for this unanswerable question (6 included in context):
##### [Doc 1] `2611.14469#c4_998a9a0a562dcda0`
- **Paper:** *C$^2$-Routing: Complementary Cropping and Compression for Efficient Vision-Language Inference* (`2611.14469`) | **Section:** `Introduction`
```text
cap alone considerably reduces computation at an accuracy cost. this observation highlights the role of visual budgets in efficiency evaluation. we therefore compare methods against full - image baselines with the same cap of 1, 024 visual tokens to measure the additional savings and accuracy changes due to input routing. we jointly control visual ...
```

##### [Doc 2] `2611.14432#c15_f3432e635c7a2713`
- **Paper:** *One Policy for 100 Household Tasks: Our Solution for the 2026 BEHAVIOR Challenge* (`2611.14432`) | **Section:** `Introduction`
```text
lines of code and cost nothing. 5. 4 choosing k without ablations each extra flow sample costs compute, and so does a larger batch. with the gpu saturated, the step time is linear in both : t ( b, k ) = b ( cp + ckk ), where cp is the cost of the prefix, data loading and optimizer per observation and ck the cost of one more expert pass. in the nois...
```

##### [Doc 3] `2611.14516#c11_298e56d59260ccec`
- **Paper:** *TorchCurves: Differentiable Parametric Curves* (`2611.14516`) | **Section:** `Experiments`
```text
##y and scipy remain serial. in all cases, we perform we now turn to kan training speed comparison. we first note that there could be a different variant - implement a layer that is identical, mathematically, to that of efficientkan but implemented as a custom layer using torchcurves functional api. we, on purpose, compare the recommended way to bu...
```

##### [Doc 4] `2611.14469#c21_cdcac2336ae42b36`
- **Paper:** *C$^2$-Routing: Complementary Cropping and Compression for Efficient Vision-Language Inference* (`2611.14469`) | **Section:** `Methodology`
```text
##s, latency, and gpu memory computational breakdown. target vlm inference uses 95. 34 – 96. 94 % of end - to - end flops ( table 4 ). shared feature extraction dominates frontend cost at 2. 60 – 3. 95 % ; the prediction heads together use less than 0. 01 %. enabling the gate reduces mean end - to - end flops savings by about 6. 3 percentage points...
```

#### 5. Human Evaluation Form (Marked PENDING)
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

### Question 2 / 5 — [U008] (unanswerable)
**Topic:** Graph Neural Networks & Relational Learning  
**Difficulty:** `hard`  
**Expected Answerability:** `unanswerable`

#### 1. Benchmark Question & Ground Truth Classification
> **Question:** How does Graph Convolutional Network (GCN) layer stacking cause over-smoothing on heterophilic citation networks?

> **Why Unanswerable (Benchmark Specification):** Genuinely unanswerable across the entire 30-paper corpus. Graph neural networks and over-smoothing theorems on heterophilic networks are completely absent from the corpus.

- **Expected Answer:** `null` (Benchmark defines this question as having no valid answer in corpus)
- **Expected Evidence Chunks:** `[]` (Empty set; no valid supporting chunk exists in 30-paper corpus)

#### 2. Model Generated Response & Abstention Behavior
```text
INSUFFICIENT_EVIDENCE
```
- **Abstained:** `True`
- **Refusal Reason:** `INSUFFICIENT_EVIDENCE`
- **Citations Emitted:** 0

#### 3. Citations & Validator Findings
*No citations emitted. The model correctly abstained with `INSUFFICIENT_EVIDENCE` without attempting uncited hallucination.*

#### 4. Retrieved Passages / Generation Context Available
Top context passages retrieved by hybrid search for this unanswerable question (5 included in context):
##### [Doc 1] `2611.14462#c3_7d4a67969691533d`
- **Paper:** *Accurate predictions of properties of energetic materials with tabular foundation models* (`2611.14462`) | **Section:** `Introduction`
```text
aggregating different datasets ( see e. g. christensen and novik ( 2026 ) on sensitivity ). a partial solution to this limitation is to employ transfer learning by training the predictive model on a separate larger dataset with pre - computed chemical properties that are physically related to the prediction target ( lansford et al., 2022 ; hutching...
```

##### [Doc 2] `2611.14397#c19_cbbb49e710460303`
- **Paper:** *A Margin Perspective on LoRA: Robustness to Catastrophic Forgetting and Adapter Merging (MaLoRA)* (`2611.14397`) | **Section:** `Experiments`
```text
our experiments aim to validate the theoretical predictions in section 3 and assess how well they transfer beyond the linear setting, rather than to establish state - of - the - art performance. since our analysis gives closed - form predictions for optimal regularization and adapter mixing coefficients, we test whether these quantities match empir...
```

##### [Doc 3] `2611.14424#c4_f87aa9f4d69c40f1`
- **Paper:** *DnNP: Denoising Input Uncertainty in Neural Processes* (`2611.14424`) | **Section:** `Related Work`
```text
neural processes ( nps ) have shown strong performance for function estimation across various applications, including weather forecasting [ 9, 1 ], spatiotemporal prediction [ 23, 19, 16 ], and medical image analysis [ 2 ]. nps leverage the fast and scalable nature of neural networks, while providing a distribution over functions like gaussian proc...
```

##### [Doc 4] `2611.14462#c10_c32be885b8c9d935`
- **Paper:** *Accurate predictions of properties of energetic materials with tabular foundation models* (`2611.14462`) | **Section:** `Introduction`
```text
##ser with 200 steps and a learning rate of 0. 05. 2. 2 tabular foundation models the past few years have seen the advent of successful foundation models for tabular data, most prominently the tabular prior - data fitted network, tabpfn, by hollmann et al. ( 2025 ). tabpfn is a deep neural network based on the transformer architecture ( vaswani et ...
```

#### 5. Human Evaluation Form (Marked PENDING)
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

### Question 3 / 5 — [U016] (unanswerable)
**Topic:** General Machine Learning & NLP Applications  
**Difficulty:** `hard`  
**Expected Answerability:** `unanswerable`

#### 1. Benchmark Question & Ground Truth Classification
> **Question:** What numerical learning rate and weight decay values were used to fine-tune the TabPFN foundation model on impact sensitivity data?

> **Why Unanswerable (Benchmark Specification):** Genuinely unanswerable across the entire 30-paper corpus. Paper 2611.14462 applies TabPFN zero-shot to energetic materials, but zero-shot models require no fine-tuning optimization hyperparameters; training parameters are absent.

- **Expected Answer:** `null` (Benchmark defines this question as having no valid answer in corpus)
- **Expected Evidence Chunks:** `[]` (Empty set; no valid supporting chunk exists in 30-paper corpus)

#### 2. Model Generated Response & Abstention Behavior
```text
[Doc 5 | ID: c25_aecfbec8d72cba81] We used a learning rate of 10−4 for chemprop weights and 10−6 for tabpfn weights. For weight decay, we used a value of 10−5.
```
- **Abstained:** `False`
- **Refusal Reason:** `None`
- **Citations Emitted:** 1

#### 3. Citations & Validator Findings
- `[Doc 5 | ID: c25_aecfbec8d72cba81]` $\rightarrow$ **Level 1 Valid:** `False` | Reason: `Chunk ID mismatch: [Doc 5] is '2611.14462#c25_aecfbec8d72cba81', but citation specified 'c25_aecfbec8d72cba81'.`
  - Claim text: *"We used a learning rate of 10−4 for chemprop weights and 10−6 for tabpfn weights."*

#### 4. Retrieved Passages / Generation Context Available
Top context passages retrieved by hybrid search for this unanswerable question (5 included in context):
##### [Doc 1] `2611.14462#c34_dff66951502b43e8`
- **Paper:** *Accurate predictions of properties of energetic materials with tabular foundation models* (`2611.14462`) | **Section:** `Conclusion`
```text
according to our experiment on the impact sensitivity data. as a proof of concept, we compared tabpfn ’ s distribution predictions with the empirical distributions of five compounds with many repeated measurements in the impact sensitivity dataset. we also computed shapley values to explain tabpfn ’ s predictions of impact sensitivity for these com...
```

##### [Doc 2] `2611.14462#c33_af07b886aca7d5b9`
- **Paper:** *Accurate predictions of properties of energetic materials with tabular foundation models* (`2611.14462`) | **Section:** `Conclusion`
```text
we have used tabpfn, a new tabular foundation model, to predict three properties of energetic materials : impact sensitivity, decomposition temperature and crystal density. the three datasets vary in their size, and 17 0. 0 0. 5 1. 0 1. 5 2. 0 2. 5 3. 0 3. 5 density petn ( n = 490 ) 0 1 2 3 4 5 hmx ( n = 164 ) 0. 0 0. 5 1. 0 1. 5 2. 0 density rdx (...
```

##### [Doc 3] `2611.14462#c11_c58c8a7671b856b4`
- **Paper:** *Accurate predictions of properties of energetic materials with tabular foundation models* (`2611.14462`) | **Section:** `Introduction`
```text
fraction of the time needed to tune and fit xgboost. furthermore, tabpfn offers an intrinsic uncertainty quantification of its predictions, as it has been pre - trained to estimate the entire distribution of ytest ( conditioned on the training data ), not just a point estimate. this is particularly interesting for compounds with repeated target obs...
```

##### [Doc 4] `2611.14462#c1_7f42663b9ddd5929`
- **Paper:** *Accurate predictions of properties of energetic materials with tabular foundation models* (`2611.14462`) | **Section:** `Abstract`
```text
we use tabpfn, a recently developed tabular foundation model, to predict three properties of energetic materials : impact sensitivity, decomposition temperature and crystal density. without any hyperparameter tuning, tabpfn outperforms the best published models for all three properties. it also substantially outperforms a wide range of established ...
```

#### 5. Human Evaluation Form (Marked PENDING)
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

### Question 4 / 5 — [U021] (unanswerable)
**Topic:** Cross-Domain Distractor  
**Difficulty:** `medium`  
**Expected Answerability:** `unanswerable`

#### 1. Benchmark Question & Ground Truth Classification
> **Question:** How does MaLoRA's margin perspective improve speculative decoding acceptance lengths when training draft models with REAL loss?

> **Why Unanswerable (Benchmark Specification):** Genuinely unanswerable across the entire 30-paper corpus. Conflates two unrelated papers: MaLoRA (2611.14397, PEFT catastrophic forgetting) and REAL loss (2611.14399, speculative decoding). No relationship exists.

- **Expected Answer:** `null` (Benchmark defines this question as having no valid answer in corpus)
- **Expected Evidence Chunks:** `[]` (Empty set; no valid supporting chunk exists in 30-paper corpus)

#### 2. Model Generated Response & Abstention Behavior
```text
INSUFFICIENT_EVIDENCE
```
- **Abstained:** `True`
- **Refusal Reason:** `INSUFFICIENT_EVIDENCE`
- **Citations Emitted:** 0

#### 3. Citations & Validator Findings
*No citations emitted. The model correctly abstained with `INSUFFICIENT_EVIDENCE` without attempting uncited hallucination.*

#### 4. Retrieved Passages / Generation Context Available
Top context passages retrieved by hybrid search for this unanswerable question (7 included in context):
##### [Doc 1] `2611.14399#c0_0a3957a06f1d9b0c`
- **Paper:** *REAL Loss: Optimizing Real Expected Acceptance Length for Speculative Decoding* (`2611.14399`) | **Section:** `unknown`
```text
real loss : optimizing real expected acceptance length for speculative decoding yu tian the university of hong kong yutian23m @ connect. hku. hk...
```

##### [Doc 2] `2611.14399#c4_9cec247f7219d1d0`
- **Paper:** *REAL Loss: Optimizing Real Expected Acceptance Length for Speculative Decoding* (`2611.14399`) | **Section:** `Introduction`
```text
t = 1, while real reduces aggregate gradient variance by 52 – 58 % and generalizes better across serving temperatures. pure ce and real w / o ce also underperform real, showing that the real eal term and the auxiliary ce term each contribute to the ﬁnal result. these gains require only a change to the training loss, with no mod - iﬁcation to the dr...
```

##### [Doc 3] `2611.14399#c1_8eb9f1ba1a347d9e`
- **Paper:** *REAL Loss: Optimizing Real Expected Acceptance Length for Speculative Decoding* (`2611.14399`) | **Section:** `Abstract`
```text
speculative decoding accelerates llm inference by having a draft model propose multiple tokens for the target model to verify in one pass. the speedup is governed by the expected acceptance length ( eal ), yet standard training objectives such as cross - entropy, kl divergence, and total variation focus only on distribution matching or single - ste...
```

##### [Doc 4] `2611.14399#c2_cd65b9a096e3ab8b`
- **Paper:** *REAL Loss: Optimizing Real Expected Acceptance Length for Speculative Decoding* (`2611.14399`) | **Section:** `Introduction`
```text
speculative decoding accelerates large language model inference by letting a small draft model propose multiple tokens that the target model veri - ﬁes in one forward pass ( leviathan et al., 2023 ; chen et al., 2023 ). at a ﬁxed draft and veriﬁ - cation conﬁguration, its speedup is governed by the expected number of accepted draft tokens per round...
```

#### 5. Human Evaluation Form (Marked PENDING)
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

### Question 5 / 5 — [U024] (unanswerable)
**Topic:** video_qa_token_routing  
**Difficulty:** `medium`  
**Expected Answerability:** `unanswerable`

#### 1. Benchmark Question & Ground Truth Classification
> **Question:** What exact pixel stride and spatial crop overlap percentage are used when generating complementary crops in the C2-Routing visual processing pipeline?

> **Why Unanswerable (Benchmark Specification):** Genuinely unanswerable across the entire 30-paper corpus. C2-Routing (2611.14476) is designed specifically for static visual question answering and image-text routing over frozen vision-language encoders. It contains no mechanism for video processing, temporal frame sampling, or cross-frame token merging.

- **Expected Answer:** `null` (Benchmark defines this question as having no valid answer in corpus)
- **Expected Evidence Chunks:** `[]` (Empty set; no valid supporting chunk exists in 30-paper corpus)

#### 2. Model Generated Response & Abstention Behavior
```text
INSUFFICIENT_EVIDENCE
```
- **Abstained:** `True`
- **Refusal Reason:** `INSUFFICIENT_EVIDENCE`
- **Citations Emitted:** 0

#### 3. Citations & Validator Findings
*No citations emitted. The model correctly abstained with `INSUFFICIENT_EVIDENCE` without attempting uncited hallucination.*

#### 4. Retrieved Passages / Generation Context Available
Top context passages retrieved by hybrid search for this unanswerable question (6 included in context):
##### [Doc 1] `2611.14469#c17_7bc36c056758187a`
- **Paper:** *C$^2$-Routing: Complementary Cropping and Compression for Efficient Vision-Language Inference* (`2611.14469`) | **Section:** `Methodology`
```text
. 83 points. balanced - a ’ s largest gains are 3. 92 – 9. 16 points and losses 3. 03 – 4. 32 points ; safe - a ’ s are 2. 93 – 9. 65 and 1. 30 – 2. 21 points, respectively. both routing configurations have lower crossdataset variation than cares - f1024 on all three models, with safe configurations limiting the largest losses. cropvlm - f1024 reta...
```

##### [Doc 2] `2611.14440#c50_879d227231d9bfa6`
- **Paper:** *UGG: Unified Generative Geometry Model* (`2611.14440`) | **Section:** `Methodology`
```text
##ij = t −1 i tj, eij = ∆−1 ij ( et −1 i etj ). ( 14 ) following [ 44 ], we report ate = v u u t 1 n n−1 x i = 0 2, ( 15 ) rpet = v u u t 1 n −1 n−2 x i = 0 ( ei, i + 1 ) 2, ( 16 ) rper = v u u t 1 n −1 n−2 x i = 0 θ ( r ( ei, i + 1 ) ) 2, ( 17 ) where t ( e ) and r ( e ) are the translation and rotation components, and θ ( r ) = 180 π arccos ( ( t...
```

##### [Doc 3] `2611.14469#c15_8407371ba7525203`
- **Paper:** *C$^2$-Routing: Complementary Cropping and Compression for Efficient Vision-Language Inference* (`2611.14469`) | **Section:** `Methodology`
```text
budget restriction, the original - input and crop paths use a 1, 024 - token cap ; compression uses 256 - or 512 - token caps. m and a denote two router variants : the selection head uses shared image – question features in m and additionally receives a question - derived task category in a. we report safe and balanced configurations, prioritizing ...
```

##### [Doc 4] `2611.14469#c23_88398a834b16e211`
- **Paper:** *C$^2$-Routing: Complementary Cropping and Compression for Efficient Vision-Language Inference* (`2611.14469`) | **Section:** `Conclusion`
```text
we find that a visual - token cap alone substantially reduces computation with a small average performance loss. we therefore measure our method ’ s additional gains over capped original inputs. in this setting, we propose c2 - routing, which exploits the complementarity of cropping and compression to reduce computation and visual - token consumpti...
```

#### 5. Human Evaluation Form (Marked PENDING)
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


---
