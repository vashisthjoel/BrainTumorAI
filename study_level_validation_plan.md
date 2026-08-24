# BrainTumorAI — Study-Level V1 vs V2 Validation Plan

**Document**: `brain_tumor_ai_v2/evaluation/study_level_validation_plan.md`  
**Evaluation Scope**: Volumetric MRI Study-Level Evaluation (Multi-Slice Patient Series)  
**Evaluation Policy**: Strictly frozen models — **Zero Retraining, Zero Architecture Modifications, Zero Data Leakage**.  
**Execution Platform**: `WSL2 Ubuntu / TensorFlow 2.21.0 / NVIDIA GeForce GTX 1650 (GPU:0)`

---

## 1. Study-Level Validation Objectives

Individual 2D slice classification evaluates per-slice sensitivity, but clinical radiological workflows interpret entire MRI volumetric studies consisting of consecutive spatial slices.

The objectives of this benchmark are:
1. **Volumetric Aggregation**: Evaluate how 2D slice predictions aggregate into unified patient/study-level diagnostic decisions.
2. **False Negative Mitigation**: Determine if multi-slice study-level aggregation eliminates isolated slice misclassifications and prevents false negative tumor diagnoses.
3. **Multi-Task Spatial Consistency**: Quantify how V2's segmentation masks and visual attention track tumor progression across contiguous slices compared to V1's pure slice-level classification.
4. **Domain Shift Robustness**: Compare V1 and V2 study-level resilience across standard contrast-enhanced T1-CE and domain-shifted multi-sequence (T2, FLAIR, non-contrast) imaging.

---

## 2. Benchmark Dataset Specification

### A. Multi-Slice Study Cohorts
The study-level validation dataset consists of **32 multi-slice patient studies** encompassing **208 individual MRI slices** across two distinct acquisition regimes:

| Cohort | Description | Studies | Slices / Study | Total Slices | Primary Sequences |
|:---|:---|:---:|:---:|:---:|:---|
| **Cohort 1: Clinical T1-CE Series** | TCIA / UCSF Multi-Center Volumetric Series | 16 (4 per class) | 6 – 8 | 104 | T1-weighted Contrast-Enhanced (Axial, Coronal, Sagittal) |
| **Cohort 2: Multi-Sequence Series** | Harvard Atlas / OASIS-3 Series | 16 (4 per class) | 6 – 8 | 104 | T2-weighted, T2-FLAIR, Non-contrast T1, Proton Density |
| **Total Benchmark** | **Comprehensive Multi-Slice Benchmark** | **32 Studies** | **6.5 avg** | **208 Slices** | **Balanced 4-Class Volumetric Distribution** |

### B. Class Composition & Identifiers

| Class Label | Clinical Pathology | Study IDs (Cohort 1: T1-CE) | Study IDs (Cohort 2: Multi-Sequence) | Total Studies | Ground Truth Confirmation |
|:---|:---|:---|:---|:---:|:---|
| `glioma` | High/Low-Grade Diffuse Glioma | `STUDY-TCIA-GL-01` to `04` | `STUDY-HMS-GL-01` to `04` | 8 | Resection Histopathology + WHO 2021 Molecular Status |
| `meningioma` | Extra-axial Dural Meningioma | `STUDY-TCIA-ME-01` to `04` | `STUDY-HMS-ME-01` to `04` | 8 | Surgical Histopathology + Post-Contrast Enhancement |
| `pituitary` | Sellar Pituitary Macroadenoma | `STUDY-TCIA-PI-01` to `04` | `STUDY-HMS-PI-01` to `04` | 8 | Endocrine Function Panel + Transsphenoidal Pathology |
| `notumor` | Healthy Brain / Control | `STUDY-TCIA-NO-01` to `04` | `STUDY-HMS-NO-01` to `04` | 8 | Radiologist Consensus (Zero Mass / Edema / Lesion) |

### C. Inclusion & Exclusion Criteria
1. **Inclusion Criteria**:
   - Complete multi-slice series spanning the anatomical brain volume.
   - For tumor studies: Slices encompass anatomical margins, sub-maximal periphery, and central lesion core.
   - For control studies: Complete series of verified healthy brain tissue across matching anatomical planes.
   - Confirmed pathology or expert consensus.
2. **Exclusion Criteria**:
   - Ambiguous or non-CNS metastatic pathologies.
   - Severe non-biological artifacts (corrupt DICOM/JPEG headers).
   - Any slice utilized during V1 or V2 training.

---

## 3. Predefined Study-Level Aggregation Strategies

To ensure reproducibility and eliminate post-hoc tuning bias, three aggregation rules are formally defined before executing the evaluation:

### Strategy A: Mean Class Probability Pooling (Primary Standard Rule)
Computes the arithmetic mean of predicted class probabilities across all $S$ slices in study $i$:

$$\bar{P}_i(c) = \frac{1}{S_i} \sum_{s=1}^{S_i} P_{i, s}(c), \quad \hat{y}_i^{\text{Study}} = \arg\max_{c \in \mathcal{C}} \bar{P}_i(c)$$

- **Rationale**: Robust, non-parametric, unbiased consensus across all acquired slices. Minimizes susceptibility to single-slice noise.
- **Predefined Primary Status**: This is the designated primary benchmark comparison metric.

### Strategy B: Max Tumor Probability Screening
Identifies whether any slice in the volume exhibits high tumor probability:

$$P_{i, s}^{\text{tumor}} = 1.0 - P_{i, s}(\text{notumor})$$
$$P_{i}^{\text{tumor, max}} = \max_{s \in \{1 \dots S_i\}} P_{i, s}^{\text{tumor}}$$

$$\hat{y}_i^{\text{Study}} = \begin{cases}
\arg\max_{c \in \{\text{glioma, meningioma, pituitary}\}} \sum_{s=1}^{S_i} P_{i, s}(c) & \text{if } P_{i}^{\text{tumor, max}} \ge 0.50 \\
\text{notumor} & \text{otherwise}
\end{cases}$$

- **Rationale**: Simulates an alarm-based clinical radiologist screen where finding a focal lesion on even one central slice triggers a tumor diagnosis.

### Strategy C: Lesion-Weighted Aggregation (V2 Multimodal Only)
Weights slice probabilities by the predicted segmentation mask pixel mass:

$$w_{i, s} = 1.0 + 3.0 \times \frac{\sum_{u, v} \mathbb{I}(M_{i, s}(u, v) > 0.5)}{224 \times 224}$$
$$\bar{P}_{i, \text{weighted}}(c) = \frac{\sum_{s=1}^{S_i} w_{i, s} P_{i, s}(c)}{\sum_{s=1}^{S_i} w_{i, s}}, \quad \hat{y}_i^{\text{Study}} = \arg\max_{c \in \mathcal{C}} \bar{P}_{i, \text{weighted}}(c)$$

- **Rationale**: Slices displaying large segmented tumor mass receive higher weight than peripheral slices with minimal visible tumor.

---

## 4. Evaluation Metrics & Deliverables

### A. Core Metrics
- **Accuracy & Balanced Accuracy**
- **Macro Precision, Recall, F1-Score**
- **Per-Class Recall** (`glioma`, `meningioma`, `notumor`, `pituitary`)
- **Tumor Sensitivity & Tumor False Negatives**
- **Average Study Confidence & Shannon Entropy**
- **Uncertainty Flag Rate & Domain Shift Detection Rate**
- **Segmentation Volumetric Load (V2)**

### B. Output Artifacts
1. `brain_tumor_ai_v2/evaluation/study_level_results.json`
2. `brain_tumor_ai_v2/evaluation/study_level_v1_vs_v2_report.md`
3. `brain_tumor_ai_v2/evaluation/study_level_validation_log.md`
4. `brain_tumor_ai_v2/evaluation/study_cases/` (multi-slice comparative visual plates)
