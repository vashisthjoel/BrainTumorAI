# BrainTumorAI — V2 Final Multimodal Evaluation Report

**Phase**: `PHASE_8_V2_EVALUATION`  
**Model Architecture**: Multimodal V2 (ConvNeXt-Tiny + Segmentation Decoder + Non-Leaky Knowledge Gated Fusion)  
**Checkpoint**: [`brain_tumor_ai_v2/models/multimodal/v2_best.keras`](file:////mnt/d/PROJECTS/BRAINTUMORCLASSIFICATION2026/brain_tumor_ai_v2/models/multimodal/v2_best.keras)  
**Evaluation Date**: 2026-08-21 10:30:49  
**Target Hardware**: NVIDIA GeForce GTX 1650 (4GB VRAM, WSL2, `GPU:0`)  

---

## 1. Executive Performance Summary

| Metric | V2 Multimodal Value | Percentage / Score |
|:---|:---:|:---:|
| **Overall Accuracy** | 0.926773 | **92.68%** (1215 / 1311) |
| **Balanced Accuracy** | 0.920703 | **92.07%** |
| **Macro Precision** | 0.927386 | **92.74%** |
| **Macro Recall** | 0.920703 | **92.07%** |
| **Macro F1-Score** | 0.922286 | **0.9223** |
| **Weighted F1-Score** | 0.925787 | **0.9258** |
| **Mean Segmentation Dice** | 0.738144 | **0.7381** |
| **Mean Segmentation IoU** | 0.684016 | **0.6840** |
| **Inference Latency** | 311.22 ms / image | **~3.2 FPS** |

---

## 2. Tumor Screening & Safety Performance
- **Tumor Sensitivity**: **97.24%** (881 / 906 true tumors detected)
- **Tumor Specificity**: **100.00%** (405 / 405 healthy controls verified)
- **Tumor False Negatives (Tumor misclassified as Healthy)**: **25 cases** (**2.76%** False Negative Rate)
  - Glioma misclassified as No Tumor: **0**
  - Meningioma misclassified as No Tumor: **25**
  - Pituitary misclassified as No Tumor: **0**

---

## 3. Per-Class Diagnostic Breakdown

| Class | Support | Precision | Recall (Sensitivity) | F1-Score | Specificity | Mean Dice | TP | FP | FN | TN |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Glioma** | 300 | 97.27% | 83.00% | 0.8957 | 99.31% | 0.9133 | 249 | 7 | 51 | 1004 |
| **Meningioma** | 306 | 84.29% | 85.95% | 0.8511 | 95.12% | 0.7561 | 263 | 49 | 43 | 956 |
| **No Tumor** | 405 | 94.19% | 100.00% | 0.9701 | 97.24% | 0.4716 | 405 | 25 | 0 | 881 |
| **Pituitary** | 300 | 95.21% | 99.33% | 0.9723 | 98.52% | 0.9045 | 298 | 15 | 2 | 996 |

---

## 4. Confusion Matrix

```
                      Predicted Label
               Glioma   Meningioma   No Tumor   Pituitary    Total
Actual:
Glioma            249           47           0           4      300
Meningioma          7          263          25          11      306
No Tumor            0            0         405           0      405
Pituitary           0            2           0         298      300
```

---

## 5. Uncertainty & Reliability Calibration
- **Mean Confidence**: **95.38%**
- **Mean Shannon Entropy**: **0.1242** nats
- **Mean Probability Margin**: **0.9120**
- **High Confidence Rate ($\ge 90\%$)**: **86.50%**
- **Uncertainty Flag Rate**: **5.42%**
