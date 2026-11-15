# ScholarRAG — Phase 3E: Calibration Dataset Report

**Release Identifier:** `phase_3e_calibration_v1`  
**Dataset Location:** `evaluation/dataset/phase_3e_calibration.json`  
**Evaluation Scope:** Phase 3E Retrieval Reliability, Abstention & Robustness Calibration  
**Classification:** **Within-Corpus Calibration Dataset**  
*(Note: As mandated by evaluation integrity principles, this dataset is derived from the same 30-paper corpus and serves for parameter and threshold tuning; it does not claim external generalizability to unseen academic paper domains).*

---

## 1. Executive Summary & Independence Verification

To avoid circular threshold tuning and ensure scientifically defensible evaluation on the frozen benchmark (`scholarrag_eval_v1_frozen`), we established a dedicated 15-question within-corpus calibration dataset.

### Strict Independence Audit Results
1. **Question Independence:** **0 / 15** questions duplicate or paraphrase any of the 75 frozen benchmark questions.
2. **Evidence Independence:** **0 / 11** unique gold chunk IDs overlap with the gold chunk IDs in the frozen benchmark.
3. **Corpus Grounding:** Every answerable question was constructed from newly selected passages in the 30-paper corpus and verified against the raw text stored in the persistent Qdrant index.
4. **Unanswerable Rigor:** All 5 unanswerable questions were manually verified to ensure that the requested parameter, formulation, or premise is genuinely absent or unsupported in the corpus.
5. **Automated Validation:** The dedicated validator `scripts/validate_calibration_dataset.py` confirmed 100% compliance with zero assertion errors.

---

## 2. Category Distribution

| Category | Question IDs | Count | Answer Status | Expected Answer Format | Gold Evidence Requirement |
|---|---|:---:|:---:|:---:|:---:|
| **Single-Hop Factual** | `CAL_F001`–`CAL_F006` | 6 | Answerable | Verified text summary | Exactly 1 supporting chunk ID |
| **Multi-Chunk Synthesis** | `CAL_M001`–`CAL_M004` | 4 | Answerable | Multi-concept synthesis | Exactly 2 supporting chunk IDs |
| **Unanswerable** | `CAL_U001`–`CAL_U005` | 5 | Unsupported | `null` | Empty list `[]` + rationale |
| **Total** | — | **15** | — | — | **11 unique gold chunks** |

---

## 3. Complete Question Inventory & Verification Ledger

### 3.1 Single-Hop Factual Questions (6 Questions)

#### `CAL_F001`
- **Question:** In the thermodynamic precipitation equation discovered for the South Asian monsoon, what vertical pressure intervals define the boundary layer ($b$) and the lower free troposphere ($l$)?
- **Source Paper:** `2611.14401`
- **Supporting Chunk ID:** `2611.14401#c6_98666597214d3709` (Section: Methodology)
- **Verified Fact:** Boundary layer ($b$) is defined as the lowest 100 hPa above the surface; lower free troposphere ($l$) is defined from the top of the boundary layer to 500 hPa.
- **Expected Answer:** "The boundary layer (b) is defined as the lowest 100 hPa above the surface, and the lower free troposphere (l) is defined from the top of the boundary layer to 500 hPa."

#### `CAL_F002`
- **Question:** What hidden layer dimensions, activation function, and dropout probability are used in the neural network architecture that predicts South Asian monsoon precipitation from learned kernels?
- **Source Paper:** `2611.14401`
- **Supporting Chunk ID:** `2611.14401#c9_74ff332a27560562` (Section: Methodology)
- **Verified Fact:** Hidden layer sizes of 256, 128, 64, and 32, GELU activation functions, and dropout probability of 0.1, trained with Adam.
- **Expected Answer:** "The architecture uses hidden layer sizes of 256, 128, 64, and 32 with GELU activations and dropout probability of 0.1, trained using the Adam optimizer."

#### `CAL_F003`
- **Question:** Which three physical and chemical properties of energetic materials are predicted using the TabPFN tabular foundation model?
- **Source Paper:** `2611.14462`
- **Supporting Chunk ID:** `2611.14462#c33_af07b886aca7d5b9` (Section: Conclusion)
- **Verified Fact:** TabPFN is evaluated on predicting impact sensitivity, decomposition temperature, and crystal density.
- **Expected Answer:** "TabPFN is used to predict impact sensitivity, decomposition temperature, and crystal density."

#### `CAL_F004`
- **Question:** In TimeSeek's adaptive slot channel modeling, what parameter controls the activation routing probability between channel-independent and channel-dependent modeling?
- **Source Paper:** `2611.14491`
- **Supporting Chunk ID:** `2611.14491#c16_9ce8c00f643378f9` (Section: Methodology)
- **Verified Fact:** A predefined threshold $\tau$ controls the routing probability $w$ to activate channel modeling.
- **Expected Answer:** "A predefined threshold tau controls the routing probability w to activate channel modeling."

#### `CAL_F005`
- **Question:** What simulation environment is utilized by the 2026 BEHAVIOR Challenge to evaluate robot policies on long-horizon household activities?
- **Source Paper:** `2611.14432`
- **Supporting Chunk ID:** `2611.14432#c3_dfed5c00a7402f06` (Section: Introduction)
- **Verified Fact:** The challenge evaluates policies in the OmniGibson simulation environment.
- **Expected Answer:** "The OmniGibson simulation environment."

#### `CAL_F006`
- **Question:** Which two standard numerical Python libraries are cited by TorchCurves as providing established 1D and 2D polynomial and B-spline implementations?
- **Source Paper:** `2611.14516`
- **Supporting Chunk ID:** `2611.14516#c3_9bbd5ad126d7f0b0` (Section: Related Work)
- **Verified Fact:** NumPy (Harris et al., 2020) and SciPy (Virtanen et al., 2020) provide standard 1D and 2D spline and B-spline implementations.
- **Expected Answer:** "NumPy and SciPy."

---

### 3.2 Multi-Chunk Synthesis Questions (4 Questions)

#### `CAL_M001`
- **Question:** In discovering equations for South Asian monsoon precipitation, how are the vertical thermodynamic kernels for relative humidity and equivalent potential temperature defined and jointly learned with the predictive neural network?
- **Source Paper:** `2611.14401`
- **Supporting Chunk IDs:**
  1. `2611.14401#c6_98666597214d3709` (Methodology: Boundary layer and lower free troposphere definitions)
  2. `2611.14401#c10_4901aa7594cd63d3` (Methodology: Joint kernel learning with downstream network)
- **Synthesis:** Requires combining the atmospheric layer intervals with the joint kernel-network training objective.

#### `CAL_M002`
- **Question:** How does the TimeSeek foundation model structure its feature extraction to handle multi-task pre-training across diverse time-series domains with varying temporal dependencies?
- **Source Paper:** `2611.14491`
- **Supporting Chunk IDs:**
  1. `2611.14491#c2_2c7ac53f1904097e` (Introduction: Two-stage pre-training paradigm and domain variations)
  2. `2611.14491#c15_ac53d89addaf4c78` (Methodology: Multi-scale fusion and fine-scale representation routing)
- **Synthesis:** Requires linking the domain dependency challenge to the dual multi-scale fusion mechanism.

#### `CAL_M003`
- **Question:** What operational bottlenecks make evaluating long-horizon household policies in the BEHAVIOR OmniGibson challenge computationally expensive?
- **Source Paper:** `2611.14432`
- **Supporting Chunk IDs:**
  1. `2611.14432#c3_dfed5c00a7402f06` (Introduction: Complex activities evaluated in OmniGibson)
  2. `2611.14432#c17_a70cdbc69e3a31af` (Introduction: Simulator boot time of 6–9 minutes and tens of minutes episode wall time)
- **Synthesis:** Combines the simulation task scope with empirical timing constraints.

#### `CAL_M004`
- **Question:** How does TorchCurves bridge classical numerical spline representations with deep neural networks using PyTorch modules?
- **Source Paper:** `2611.14516`
- **Supporting Chunk IDs:**
  1. `2611.14516#c3_9bbd5ad126d7f0b0` (Related Work: Classical 1D/2D splines in NumPy/SciPy)
  2. `2611.14516#c7_7ce72d7aa28d33ba` (Related Work: Composing PyTorch `nn.Embedding` with Legendre curve modules)
- **Synthesis:** Connects established scientific spline packages to differentiable PyTorch embedding layers.

---

### 3.3 Unanswerable Questions (5 Questions)

#### `CAL_U001`
- **Question:** What exact numerical random seed and convergence tolerance threshold epsilon were specified for the PySR symbolic regression search in Discovering Equations for South Asian Monsoon Precipitation?
- **Type:** Missing experimental hyperparameter.
- **Verification:** Paper `2611.14401` describes symbolic distillation via PySR, but never specifies a numerical random seed or convergence epsilon for the Pareto frontier search.
- **Expected Answer:** `null` | **Gold Chunks:** `[]`

#### `CAL_U002`
- **Question:** How does TimeSeek's discrete Fourier tokenizer compress 44.1 kHz audio spectrograms into temporal patch embeddings for multi-domain pre-training?
- **Type:** False premise / Domain chimera.
- **Verification:** Paper `2611.14491` is strictly an analytic time-series foundation model for sensor, energy, and traffic sequences; it does not process audio spectrograms or contain an audio Fourier tokenizer.
- **Expected Answer:** `null` | **Gold Chunks:** `[]`

#### `CAL_U003`
- **Question:** What exact hardware power meter sampling frequency in Hertz was used to measure GPU energy consumption during the Pterodactyl translation evaluation benchmark?
- **Type:** Missing physical measurement detail.
- **Verification:** Paper `2611.14480` focuses on automated translation evaluation speed and cost, but does not benchmark hardware watt-meter sampling frequencies.
- **Expected Answer:** `null` | **Gold Chunks:** `[]`

#### `CAL_U004`
- **Question:** How does the BEHAVIOR robot policy utilize 6-axis optical tactile fingertip sensors to prevent slip when grasping kitchen utensils in OmniGibson?
- **Type:** False premise.
- **Verification:** Paper `2611.14432` models household tasks in OmniGibson using vision and proprioceptive joint control; it does not model or employ 6-axis optical tactile fingertip sensors.
- **Expected Answer:** `null` | **Gold Chunks:** `[]`

#### `CAL_U005`
- **Question:** What exact total training compute FLOPs and batch sizing schedule were utilized to train the Gemini 1.5 Flash vision encoder on 3D Gaussian splat datasets?
- **Type:** Completely out-of-corpus.
- **Verification:** The 30 indexed arXiv papers in ScholarRAG do not contain Google DeepMind internal training FLOP budgets or batch sizing schedules for Gemini 1.5 Flash.
- **Expected Answer:** `null` | **Gold Chunks:** `[]`

---

## 4. Usage Rules for Calibration

1. All candidate thresholds for abstention ($\tau_{\text{dense}}$, $\tau_{\text{bm25}}$, $\tau_{\text{rrf}}$, $\tau_{\text{ce}}$, $\tau_{\text{margin}}$) must be tuned **strictly** on these 15 questions.
2. The adaptive routing rule (thresholds for switching between Top-5 and Top-10) must be tuned **strictly** on these 15 questions.
3. Once tuned, all thresholds and policy parameters are **frozen**.
4. The frozen 75-question benchmark (`scholarrag_eval_v1.json`) is evaluated **exactly once** using the frozen settings.

