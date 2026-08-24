# BrainTumorAI — Real External Clinical MRI Qualitative Evaluation

**Phase**: `PHASE_10_REAL_EXTERNAL_TEST`  
**Purpose**: Qualitative generalization test on genuine uncurated external MRI scans without prior exposure, retraining, or threshold adjustments.  
**Disclaimer**: **RESEARCH PROTOTYPE ONLY — NOT A CLINICAL DIAGNOSIS OR MEDICAL DEVICE.**  
**Date**: 2026-08-21 10:32:57  

---

## 1. External Case Diagnostics Breakdown

### External Case 1: `WhatsApp Image 2026-08-16 at 00.33.40.jpeg`

- **V1 Baseline Prediction**: **No Tumor / Healthy Control** (Confidence: **89.71%**)
- **V2 Multimodal Prediction**: **Glioma** (Confidence: **75.18%**)
- **V2 Segmentation Mask**: **7,818 pixels** detected in pathological lesion ROI
- **Uncertainty Calibration**: Entropy: **0.7208 nats**, Margin: **0.5812**
- **Domain Shift Diagnostics**: 
  - Status: **NORMAL DOMAIN**
  - Mean Intensity: 26.31, Variance Std: 49.06
  - Observations: Normal intensity range within training domain limits

#### Diagnostic Probability Distribution Comparison
| Diagnostic Category | V1 Baseline Probability | V2 Multimodal Probability |
|:---|:---:|:---:|
| **Glioma** | 7.54% | 75.18% |
| **Meningioma** | 2.46% | 7.63% |
| **No Tumor** | 89.71% | 17.06% |
| **Pituitary** | 0.28% | 0.12% |

- **Generated Diagnostic Artifact**: [`results/diagnostics/v2_external/external_case_1_v2_diagnostic.png`](file:////mnt/d/PROJECTS/BRAINTUMORCLASSIFICATION2026/results/diagnostics/v2_external/external_case_1_v2_diagnostic.png)

---
### External Case 2: `WhatsApp Image 2026-08-16 at 00.29.28.jpeg`

- **V1 Baseline Prediction**: **No Tumor / Healthy Control** (Confidence: **53.32%**)
- **V2 Multimodal Prediction**: **No Tumor / Healthy Control** (Confidence: **99.83%**)
- **V2 Segmentation Mask**: **11,499 pixels** detected in pathological lesion ROI
- **Uncertainty Calibration**: Entropy: **0.0128 nats**, Margin: **0.9968**
- **Domain Shift Diagnostics**: 
  - Status: **NORMAL DOMAIN**
  - Mean Intensity: 48.48, Variance Std: 48.71
  - Observations: Normal intensity range within training domain limits

#### Diagnostic Probability Distribution Comparison
| Diagnostic Category | V1 Baseline Probability | V2 Multimodal Probability |
|:---|:---:|:---:|
| **Glioma** | 3.01% | 0.00% |
| **Meningioma** | 16.03% | 0.15% |
| **No Tumor** | 53.32% | 99.83% |
| **Pituitary** | 27.65% | 0.01% |

- **Generated Diagnostic Artifact**: [`results/diagnostics/v2_external/external_case_2_v2_diagnostic.png`](file:////mnt/d/PROJECTS/BRAINTUMORCLASSIFICATION2026/results/diagnostics/v2_external/external_case_2_v2_diagnostic.png)

---
### External Case 3: `WhatsApp Image 2026-08-16 at 00.03.21.jpeg`

- **V1 Baseline Prediction**: **No Tumor / Healthy Control** (Confidence: **84.20%**)
- **V2 Multimodal Prediction**: **Glioma** (Confidence: **87.61%**)
- **V2 Segmentation Mask**: **18,799 pixels** detected in pathological lesion ROI
- **Uncertainty Calibration**: Entropy: **0.3796 nats**, Margin: **0.7528**
- **Domain Shift Diagnostics**: 
  - Status: **NORMAL DOMAIN**
  - Mean Intensity: 47.64, Variance Std: 58.48
  - Observations: Normal intensity range within training domain limits

#### Diagnostic Probability Distribution Comparison
| Diagnostic Category | V1 Baseline Probability | V2 Multimodal Probability |
|:---|:---:|:---:|
| **Glioma** | 4.55% | 87.61% |
| **Meningioma** | 7.07% | 12.32% |
| **No Tumor** | 84.20% | 0.05% |
| **Pituitary** | 4.19% | 0.02% |

- **Generated Diagnostic Artifact**: [`results/diagnostics/v2_external/external_case_3_v2_diagnostic.png`](file:////mnt/d/PROJECTS/BRAINTUMORCLASSIFICATION2026/results/diagnostics/v2_external/external_case_3_v2_diagnostic.png)

---
