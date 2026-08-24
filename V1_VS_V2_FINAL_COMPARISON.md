# BrainTumorAI — Comprehensive V1 vs V2 Benchmark & Comparative Analysis

**Phase**: `PHASE_9_V1_VS_V2_COMPARISON`  
**Evaluation Dataset**: Untouched 4-Class Brain Tumor MRI Test Set ($N = 1,311$ slices)  
**Target Hardware**: NVIDIA GeForce GTX 1650 (4GB VRAM, WSL2, `GPU:0`)  
**Date**: 2026-08-21  

---

## 1. System Architectures Under Comparison

```mermaid
graph LR
    subgraph V1["V1: Unimodal Visual Baseline"]
        I1[MRI Slice 224x224x3] --> C1[ConvNeXt-Tiny Backbone]
        C1 --> P1[Global Avg Pooling]
        P1 --> H1[Dense Head 256]
        H1 --> O1[4-Class Softmax]
    end

    subgraph V2["V2: Multimodal Multi-Task System"]
        I2[MRI Slice 224x224x3] --> C2[ConvNeXt-Tiny Encoder]
        K2[Clinical Knowledge 384-dim] --> T2[Knowledge Projection 128]
        C2 --> D2[Segmentation Decoder 5-Stage]
        D2 --> M2[Predicted Tumor Mask 224x224x1]
        D2 --> S2[Spatial Bottleneck Summary 128]
        C2 --> V2_P[Visual Projection 256]
        V2_P & S2 & T2 --> F2[Gated Multimodal Fusion 512]
        F2 --> O2[4-Class Softmax]
    end
```

---

## 2. High-Level Performance Comparison

| Metric Category | Metric | V1 Baseline (ConvNeXt-Tiny) | V2 Multimodal (MRI+Seg+Knowledge) | Absolute Delta ($\Delta$) | Relative Change |
|:---|:---|:---:|:---:|:---:|:---:|
| **Diagnostic Accuracy** | **Overall Accuracy** | **78.79%** (1,033 / 1,311) | **92.68%** (1,215 / 1,311) | **+13.88%** | **+17.62%** |
| | **Balanced Accuracy** | **77.36%** | **92.07%** | **+14.71%** | **+19.02%** |
| | **Macro Precision** | 0.7757 | **0.9274** | **+0.1517** | **+19.56%** |
| | **Macro Recall** | 0.7736 | **0.9207** | **+0.1471** | **+19.02%** |
| | **Macro F1-Score** | 0.7594 | **0.9223** | **+0.1629** | **+21.45%** |
| | **Weighted F1-Score** | 0.7715 | **0.9258** | **+0.1543** | **+20.00%** |
| **Tumor Safety** | **Tumor Sensitivity** | 94.04% (852 / 906) | **97.24%** (881 / 906) | **+3.20%** | **+3.40%** |
| | **Tumor Specificity** | 97.28% (394 / 405) | **100.00%** (405 / 405) | **+2.72%** | **+2.79%** |
| | **Tumor False Negatives** | 54 missed tumors | **25 missed tumors** | **-29 cases** | **-53.70%** (Safety Gain) |
| **Spatial Localization** | **Mean Tumor Dice** | N/A (No Segmentation) | **0.7381** (0.9133 Glioma) | **+0.7381** | **New Capability** |
| | **Mean Tumor IoU** | N/A (No Segmentation) | **0.6840** | **+0.6840** | **New Capability** |
| **Uncertainty** | **Mean Confidence** | 83.69% | **95.38%** | **+11.69%** | **+13.97%** |
| | **Shannon Entropy** | 0.4160 nats | **0.1242 nats** | **-0.2918** | **-70.14%** (Higher Certainty) |
| | **Uncertainty Flag Rate** | 14.34% (188 cases) | **5.42%** (71 cases) | **-8.92%** | **-62.20%** |
| **Hardware & Speed** | **Model Parameters** | **28,021,092** | 30,412,453 | +2,391,361 | +8.53% |
| | **Peak GPU VRAM** | **1,945 MB** | 2,244 MB | +299 MB | +15.37% (Within 4GB) |
| | **Inference Latency** | **18.66 ms** (~53.6 FPS) | 311.22 ms (~3.2 FPS) | +292.56 ms | Slower (Decoder Overhead) |

---

## 3. Per-Class Diagnostic Breakdown

### Precision, Recall, and F1-Score Comparison

```
                      V1 BASELINE                        V2 MULTIMODAL
Class           Precision  Recall   F1-Score      Precision  Recall   F1-Score     F1 Delta
---------------------------------------------------------------------------------------
Glioma           79.10%    70.67%   0.7465         97.27%    83.00%   0.8957       +0.1492
Meningioma       71.20%    42.81%   0.5347         84.29%    85.95%   0.8511       +0.3164
No Tumor         87.95%    97.28%   0.9238         94.19%   100.00%   0.9701       +0.0463
Pituitary        72.02%    98.67%   0.8326         95.21%    99.33%   0.9723       +0.1397
---------------------------------------------------------------------------------------
Macro Average    77.57%    77.36%   0.7594         92.74%    92.07%   0.9223       +0.1629
```

### Key Diagnostic Vulnerability Resolution (Meningioma Under-Recall)
- In V1, **Meningioma recall was critically deficient at 42.81%**, with **53 true meningioma scans misclassified as healthy controls (`notumor`)** and 72 misclassified as `pituitary`.
- In V2, the introduction of spatial tumor segmentation mask features and clinical differential knowledge embedding increased Meningioma recall to **85.95%** (a **+43.14% absolute gain**), cutting meningioma $\to$ notumor false negatives by more than half (to 25).
- Healthy control recognition (`notumor`) achieved **100.0% Recall (405/405)** in V2 with **zero false positives on healthy scans**.

---

## 4. Confusion Matrices Side-by-Side

### V1 Baseline Confusion Matrix
```
                  Predicted Label
Actual:        Glioma   Meningioma   No Tumor   Pituitary    Total
Glioma            212           47          1          40      300
Meningioma         50          131         53          72      306
No Tumor            5            3        394           3      405
Pituitary           1            3          0         296      300
```

### V2 Multimodal Confusion Matrix
```
                  Predicted Label
Actual:        Glioma   Meningioma   No Tumor   Pituitary    Total
Glioma            249           47          0           4      300
Meningioma          7          263         25          11      306
No Tumor            0            0        405           0      405
Pituitary           0            2          0         298      300
```

---

## 5. Where V2 Substantially Improves
1. **Meningioma Diagnostic Accuracy**: F1 increased from **0.5347 to 0.8511**; recall more than doubled from **42.81% to 85.95%**.
2. **Glioma Classification Precision**: Increased from **79.10% to 97.27%**; false positives reduced from 56 down to 7.
3. **No Tumor Specificity**: Reached **100.0%** (zero false negatives on healthy brain controls).
4. **Clinical Explainability**: V2 provides a **pixel-level tumor segmentation mask** ($224\times224$) alongside classification probabilities, enabling clinicians to cross-reference the network's spatial lesion boundaries.
5. **Confidence & Calibration**: Shannon entropy dropped by **70.1%**, while uncertainty flags decreased from **14.34% to 5.42%**.

---

## 6. Where V2 Incurs Trade-offs / Limitations
1. **Inference Latency**: V2 takes **311.2 ms/slice** compared to V1's **18.7 ms/slice** due to the 5-stage transpose convolution segmentation decoder and multi-head metric calculations. (While fast enough for clinical interactive workflows at ~3.2 FPS, V1 is ~16x faster for bulk batch throughput).
2. **GPU Memory Footprint**: V2 allocates **2,244 MB VRAM** versus V1's **1,945 MB** (both fit comfortably inside the 4,096 MB hardware limit of the GTX 1650).
3. **Residual Meningioma False Negatives**: While dramatically reduced (from 53 down to 25), meningioma remains the sole category experiencing residual false negative misclassifications as `notumor` (due to small dural tail slices lacking obvious mass effect).
