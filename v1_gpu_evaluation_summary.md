# BrainTumorAI — V1 Baseline GPU Evaluation Summary

Comprehensive summary of the baseline evaluation conducted on the **NVIDIA GeForce GTX 1650 4GB GPU via WSL2**.

---

## 1. Hardware & Environment Specifications

| Component | Specification | Verification Status |
|:---|:---|:---:|
| **Operating System** | WSL2 Ubuntu (Linux kernel 5.15 / 6.6) | **VERIFIED** |
| **Python Version** | Python 3.12.13 (`/home/hp/tf-gpu312/bin/python`) | **VERIFIED** |
| **TensorFlow Version** | TensorFlow 2.21.0 | **VERIFIED** |
| **CUDA / cuDNN** | CUDA 13.1 / Driver 592.82 / cuDNN 9.24 | **VERIFIED** |
| **Target GPU Device** | NVIDIA GeForce GTX 1650 (4,096 MB VRAM, Compute Capability 7.5) | **VERIFIED** |
| **TensorFlow Device ID** | `GPU:0` (`/job:localhost/replica:0/task:0/device:GPU:0`) | **VERIFIED** |
| **GPU Memory Allocation** | 2,244 MB reserved by BFC allocator (Memory Growth Enabled) | **VERIFIED** |
| **GPU Kernel Execution** | CUDA StreamExecutor and XLA compilation confirmed | **VERIFIED** |

---

## 2. Checkpoint & Evaluation Scope

- **Model Architecture**: ConvNeXt-Tiny (Pre-trained ImageNet Feature Backbone + Custom Classification Head)
- **Checkpoint File**: `saved_models/convnext_tiny_brain_tumor_gpu.keras`
- **Total Model Parameters**: **28,021,092**
- **Untouched Test Dataset**: V1 Test Set (`C:/Users/HP/Downloads/braintumorclassificationpics/Testing`)
- **Total Test Images**: **1,311**
  - `glioma`: 300 images (22.88%)
  - `meningioma`: 306 images (23.34%)
  - `notumor`: 405 images (30.89%)
  - `pituitary`: 300 images (22.88%)
- **Zero-Modification Policy**: No fine-tuning, threshold tuning, or weight modifications were performed.

---

## 3. Exact Test & Evaluation Metrics

### Overall Classification Performance
- **Overall Accuracy**: **78.79%** (1,033 / 1,311 correctly classified)
- **Balanced Accuracy**: **77.36%**
- **Macro Precision**: **0.7757**
- **Macro Recall**: **0.7736**
- **Macro F1-Score**: **0.7594**
- **Weighted Precision**: **0.7837**
- **Weighted Recall**: **0.7879**
- **Weighted F1-Score**: **0.7715**
- **Average Inference Latency**: **18.66 ms** per slice on GPU:0 (~53.6 slices/sec)

### Tumor vs. Healthy Binary Screening Metrics
- **Tumor Sensitivity**: **94.04%** (852 / 906 true tumor slices detected)
- **Tumor Specificity**: **97.28%** (394 / 405 healthy control slices verified)
- **Tumor False Negatives**: **54 cases** (**5.96%** false negative rate: tumors misclassified as `notumor`)
  - 1 Glioma misclassified as `notumor`
  - **53 Meningiomas misclassified as `notumor`** (Major clinical vulnerability)

### Uncertainty & Calibration Distribution
- **Mean Prediction Confidence**: **83.69%**
- **Mean Shannon Entropy**: **0.4160** nats
- **Mean Top-1 vs Top-2 Probability Margin**: **0.7170**
- **High Confidence Rate ($\ge 90\%$)**: **55.07%** (722 / 1,311)
- **Uncertainty Flag Rate**: **14.34%** (188 / 1,311 flagged by probability analyzer)

---

## 4. Per-Class Diagnostic Breakdown

| Diagnostic Class | Support ($N$) | Precision | Recall (Sensitivity) | F1-Score | Specificity | True Positives (TP) | False Positives (FP) | False Negatives (FN) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Glioma** | 300 | 79.10% | 70.67% | 0.7465 | 94.46% | 212 | 56 | 88 |
| **Meningioma** | 306 | 71.20% | **42.81%** | **0.5347** | 94.73% | 131 | 53 | **175** |
| **No Tumor** | 405 | 87.95% | 97.28% | 0.9238 | 94.04% | 394 | 54 | 11 |
| **Pituitary** | 300 | 72.02% | **98.67%** | 0.8326 | 88.63% | 296 | 115 | 4 |

---

## 5. Confusion Matrix

```
                  Predicted:
                  glioma  meningioma     notumor   pituitary    Total
Actual:
glioma               212          47           1          40      300
meningioma            50         131          53          72      306
notumor                5           3         394           3      405
pituitary              1           3           0         296      300
```

---

## 6. Generated Output Files

1. **Structured Metrics Data**:
   [`brain_tumor_ai_v2/evaluation/v1_baseline_report.json`](file:///d:/PROJECTS/BRAINTUMORCLASSIFICATION2026/brain_tumor_ai_v2/evaluation/v1_baseline_report.json)
2. **Detailed Baseline Report**:
   [`brain_tumor_ai_v2/evaluation/v1_baseline_report.md`](file:///d:/PROJECTS/BRAINTUMORCLASSIFICATION2026/brain_tumor_ai_v2/evaluation/v1_baseline_report.md)
3. **GPU Evaluation Script**:
   [`brain_tumor_ai_v2/evaluation/evaluate_v1_baseline.py`](file:///d:/PROJECTS/BRAINTUMORCLASSIFICATION2026/brain_tumor_ai_v2/evaluation/evaluate_v1_baseline.py)
4. **WSL2 Runner Script**:
   [`run_v1_eval_wsl.sh`](file:///d:/PROJECTS/BRAINTUMORCLASSIFICATION2026/run_v1_eval_wsl.sh)

---

## 7. Errors, Warnings & Observations

1. **Batch Size & VRAM Headroom**:
   - Initial inference run with batch size 32 triggered a TensorFlow `ResourceExhaustedError: OOM when allocating tensor with shape[32,28,28,768]` on the 4GB GTX 1650.
   - Adjusting to a conservative **batch size of 8** with graph-compiled `@tf.function` execution completely resolved the issue, executing in **18.66 ms/image** without VRAM exhaustion.
2. **TensorFlow Retracing Warnings**:
   - `WARNING:tensorflow:5 out of the last 5 calls to <function conv...> triggered tf.function retracing` occurred due to the final partial batch (15 samples). This is a known non-fatal TensorFlow logging warning for dynamic tail batch shapes.
3. **Diagnostic Vulnerability (Meningioma Under-Recall)**:
   - Meningioma exhibited severe diagnostic under-recall (**42.81%**), with **53 true meningioma slices misclassified as healthy (`notumor`)** and 72 misclassified as `pituitary`.
   - This empirically demonstrates the limitations of purely image-based classification without spatial tumor segmentation masks or clinical knowledge constraints.
