# BrainTumorAI — V1 Final Baseline Official Benchmark

**Phase**: `PHASE_1_FREEZE_AND_VERIFY_V1`  
**Status**: `FROZEN_AND_VERIFIED`  
**Evaluation Date**: 2026-08-21  
**Target Hardware**: NVIDIA GeForce GTX 1650 (4GB VRAM, WSL2, `GPU:0`)  

---

## 1. Frozen Baseline Architecture & Checkpoint
- **Architecture**: ConvNeXt-Tiny (ImageNet Feature Backbone + Custom Classification Head)
- **Checkpoint Location**: [`saved_models/convnext_tiny_brain_tumor_gpu.keras`](file:///d:/PROJECTS/BRAINTUMORCLASSIFICATION2026/saved_models/convnext_tiny_brain_tumor_gpu.keras)
- **Total Model Parameters**: **28,021,092**
- **Test Dataset**: Untouched 4-class Brain Tumor MRI Test Set
- **Total Test Slices ($N$)**: **1,311**
- **Class Indexing**:
  - `0`: Glioma (300 slices, 22.88%)
  - `1`: Meningioma (306 slices, 23.34%)
  - `2`: No Tumor (405 slices, 30.89%)
  - `3`: Pituitary (300 slices, 22.88%)

---

## 2. Exact Numerical Baseline Metrics

### Overall Classification Performance
| Metric | Value | Percentage |
|:---|:---:|:---:|
| **Overall Accuracy** | 0.787948 | **78.79%** (1,033 / 1,311) |
| **Balanced Accuracy** | 0.773569 | **77.36%** |
| **Macro Precision** | 0.775665 | **77.57%** |
| **Macro Recall** | 0.773569 | **77.36%** |
| **Macro F1-Score** | 0.759400 | **0.7594** |
| **Weighted Precision** | 0.783687 | **78.37%** |
| **Weighted Recall** | 0.787948 | **78.79%** |
| **Weighted F1-Score** | 0.771539 | **0.7715** |
| **Inference Latency** | 18.66 ms / image | **~53.6 FPS** (GPU:0) |

---

## 3. Tumor Screening & Safety Performance
- **Total Tumor Cases**: 906
- **Total Healthy (No Tumor) Cases**: 405
- **Tumor Sensitivity**: **94.04%** (852 / 906 tumor slices correctly identified)
- **Tumor Specificity**: **97.28%** (394 / 405 healthy control slices verified)
- **Tumor False Negatives (Tumor classified as No Tumor)**: **54 cases** (**5.96%** False Negative Rate)
  - Glioma misclassified as No Tumor: **1 case**
  - Meningioma misclassified as No Tumor: **53 cases** (Primary clinical vulnerability)
  - Pituitary misclassified as No Tumor: **0 cases**

---

## 4. Per-Class Diagnostic Breakdown

| Class | Support | Precision | Recall (Sensitivity) | F1-Score | Specificity | TP | FP | FN | TN |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Glioma** | 300 | 79.10% | 70.67% | 0.7465 | 94.46% | 212 | 56 | 88 | 955 |
| **Meningioma** | 306 | 71.20% | **42.81%** | **0.5347** | 94.73% | 131 | 53 | **175** | 952 |
| **No Tumor** | 405 | 87.95% | 97.28% | 0.9238 | 94.04% | 394 | 54 | 11 | 852 |
| **Pituitary** | 300 | 72.02% | **98.67%** | 0.8326 | 88.63% | 296 | 115 | 4 | 896 |

---

## 5. Confusion Matrix

```
                      Predicted Label
               Glioma   Meningioma   No Tumor   Pituitary    Total
Actual:
Glioma            212           47          1          40      300
Meningioma         50          131         53          72      306
No Tumor            5            3        394           3      405
Pituitary           1            3          0         296      300
```

---

## 6. Uncertainty & Confidence Distribution
- **Mean Prediction Confidence**: **83.69%**
- **Mean Shannon Entropy**: **0.4160** nats
- **Mean Probability Margin (Top-1 - Top-2)**: **0.7170**
- **High Confidence Proportion ($\ge 90\%$)**: **55.07%** (722 / 1,311)
- **Uncertainty Flag Rate**: **14.34%** (188 / 1,311 flagged for review)
