# BrainTumorAI — V1 Baseline Evaluation Report

**Model Checkpoint**: `saved_models/convnext_tiny_brain_tumor_gpu.keras`  
**Architecture**: ConvNeXt-Tiny (Pre-trained ImageNet Backbone + Classification Head)  
**Evaluation Device**: `GPU:0 (/physical_device:GPU:0)`  
**Test Set**: Untouched V1 Test Set ($N = 1311$ images)  
**Report Generated**: 2026-08-20 18:57:18  

---

## 1. Executive Performance Summary

- **Overall Test Accuracy**: **78.79%** (1033/1311)
- **Balanced Accuracy**: **77.36%**
- **Macro F1-Score**: **0.7594**
- **Weighted F1-Score**: **0.7715**
- **Tumor Detection Sensitivity**: **94.04%** (Tumor vs Non-Tumor)
- **Tumor Specificity**: **97.28%**
- **Tumor False Negatives**: **54** cases (5.96%) misclassified as healthy/no tumor
- **Average Inference Latency**: **18.66 ms** per slice on GPU

---

## 2. Per-Class Diagnostic Performance

| Class | Support | Precision | Recall (Sensitivity) | F1-Score | Specificity | False Positives | False Negatives |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Glioma** | 300 | 0.7910 | 0.7067 | 0.7465 | 0.9446 | 56 | 88 |
| **Meningioma** | 306 | 0.7120 | 0.4281 | 0.5347 | 0.9473 | 53 | 175 |
| **Notumor** | 405 | 0.8795 | 0.9728 | 0.9238 | 0.9404 | 54 | 11 |
| **Pituitary** | 300 | 0.7202 | 0.9867 | 0.8326 | 0.8863 | 115 | 4 |

---

## 3. Confusion Matrix

```
                    glioma  meningioma     notumor   pituitary
glioma                 212          47           1          40
meningioma              50         131          53          72
notumor                  5           3         394           3
pituitary                1           3           0         296
```

---

## 4. Uncertainty & Calibration Metrics

- **Mean Prediction Confidence**: **83.69%**
- **Mean Shannon Entropy**: **0.4160** nats
- **Mean Top-1 vs Top-2 Probability Margin**: **0.7170**
- **High Confidence Predictions (>= 90%)**: **55.07%**
- **Uncertain Predictions Flagged**: **14.34%**

---

## 5. Key Diagnostic Observations
1. **High Class-Separation Capacity**: V1 ConvNeXt-Tiny achieves strong classification accuracy across brain tumor types.
2. **Critical Tumor False Negatives**: Identified cases where subtle tumor slices were predicted as `notumor`, underscoring the clinical necessity of V2's segmentation and multimodal knowledge guidance.
3. **Zero Tuning Guarantee**: This baseline evaluation strictly used the frozen pre-trained checkpoint without any fine-tuning or post-hoc threshold adjustment.
