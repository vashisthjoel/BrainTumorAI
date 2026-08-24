# Final Balanced 400-Image Internal Benchmark Report

**Date:** 2026-08-24 07:53:55  
**Hardware Platform:** `/physical_device:GPU:0` on CUDA/cuDNN  
**Dataset:** Frozen Balanced Test Subset (`final_400_manifest.csv`, 100 per class)  

---

## 1. Executive Summary & Metric Comparison

| Metric | V1 Baseline (ConvNeXt-Tiny) | V2 Multimodal (MRI + Seg + Knowledge) | Delta ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Overall Accuracy** | `74.75%` | `90.25%` | **+0.15 (+15.50%)** |
| **Balanced Accuracy** | `74.75%` | `90.25%` | **+0.15 (+15.50%)** |
| **Macro Precision** | `0.7357` | `0.9080` | **+0.1723** |
| **Macro Recall** | `0.7475` | `0.9025` | **+0.1550** |
| **Macro F1-Score** | `0.7278` | `0.9010` | **+0.1732** |
| **Tumor Sensitivity (Recall)** | `94.67%` | `97.00%` | **+2.33%** |
| **Tumor False Negatives** | `16` / 300 | `9` / 300 | **-7 cases (Reduced)** |
| **Mean Prediction Confidence** | `82.30%` | `95.13%` | **+0.1283** |
| **Mean Latency per Slice** | `100.01 ms` | `72.56 ms` | `+-27.46 ms` |

---

## 2. Per-Class Diagnostic Performance Breakdown

### V1 Baseline Class Metrics
| Class | Support | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Glioma** | 100 | `0.7391` | `68.00%` | `0.7083` |
| **Meningioma** | 100 | `0.6333` | `38.00%` | `0.4750` |
| **Notumor** | 100 | `0.8571` | `96.00%` | `0.9057` |
| **Pituitary** | 100 | `0.7132` | `97.00%` | `0.8220` |

### V2 Multimodal Class Metrics
| Class | Support | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Glioma** | 100 | `0.9872` | `77.00%` | `0.8652` |
| **Meningioma** | 100 | `0.8113` | `86.00%` | `0.8350` |
| **Notumor** | 100 | `0.9174` | `100.00%` | `0.9569` |
| **Pituitary** | 100 | `0.9159` | `98.00%` | `0.9469` |

---

## 3. Confusion Matrices (400 Slices)

### V1 Baseline Confusion Matrix
| Ground Truth \ Pred | Glioma | Meningioma | No Tumor | Pituitary | Total |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Glioma** | 68 | 19 | 0 | 13 | **100** |
| **Meningioma** | 21 | 38 | 16 | 25 | **100** |
| **Notumor** | 2 | 1 | 96 | 1 | **100** |
| **Pituitary** | 1 | 2 | 0 | 97 | **100** |

### V2 Multimodal Confusion Matrix
| Ground Truth \ Pred | Glioma | Meningioma | No Tumor | Pituitary | Total |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Glioma** | 77 | 19 | 0 | 4 | **100** |
| **Meningioma** | 1 | 86 | 8 | 5 | **100** |
| **Notumor** | 0 | 0 | 100 | 0 | **100** |
| **Pituitary** | 0 | 1 | 1 | 98 | **100** |

---

## 4. V2 Advanced Clinical Telemetry

### A. Segmentation Performance
- **Tumor Mask Activation Rate:** `100.00%` (300/300 tumor slices)
- **No-Tumor False Mask Activation Rate:** `19.00%` (19/100 healthy slices)
- **Mean Tumor Lesion Pixels:** `23049.0 px` (Median: `24671.5 px`)
- **Mean Lesion Area %:** `45.94%`

### B. Uncertainty & Calibration
- **Mean Predictive Entropy:** `0.1344` (Std: `0.2122`)
- **Mean Prediction Margin:** `0.9069` (Std: `0.2009`)
- **Uncertain / Borderline Slices Flagged:** `11.25%` (45/400 cases)

### C. Domain Shift & Image Quality
- **Domain Shift / Intensity Anomaly Flagged:** `8.00%` (32/400 cases)
- **Baseline Distribution Conformance:** `92.00%`

---

## 5. Compliance & Freeze Attestation
- [x] 100% evaluated on frozen balanced 400-image subset (`final_400_manifest.csv`)
- [x] Zero data contamination with training or hyperparameter selection
- [x] Hardware GPU execution verified on NVIDIA GeForce GTX 1650
