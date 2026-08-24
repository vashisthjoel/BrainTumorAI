# BrainTumorAI — Study-Level V1 vs V2 Validation Report

**Generated:** 2026-08-24 08:00:12  
**Evaluation Scope:** 32 Patient Studies (208 Volumetric MRI Slices)  

---

## 1. Slice-Level vs Study-Level Aggregation Comparison

| Evaluation Level | V1 Accuracy | V1 Macro F1 | V2 Accuracy | V2 Macro F1 | Tumor Sensitivity (V1 -> V2) | Tumor False Negatives (V1 -> V2) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Slice-Level (208 Slices)** | `63.46%` | `0.6035` | `91.83%` | `0.9171` | `71.15% -> 98.08%` | `45 -> 3` |
| **Study-Level (Mean Pooling)** | `65.62%` | `0.6334` | `100.00%` | `1.0000` | `66.67% -> 100.00%` | `8 -> 0` |
| **Study-Level (Lesion-Weighted)** | - | - | `100.00%` | `1.0000` | `100.00%` | `0 / 12` |

---

## 2. Per-Study Diagnostic Detail

| Study ID | Ground Truth | Slices | V1 Study Pred | V2 Mean Pred | V2 Lesion-Weighted Pred | V1 Correct | V2 Correct |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `STUDY-TCIA-GL-01` | **Glioma** | 7 | Glioma | Glioma | Glioma | PASS | PASS |
| `STUDY-TCIA-GL-02` | **Glioma** | 6 | Glioma | Glioma | Glioma | PASS | PASS |
| `STUDY-TCIA-GL-03` | **Glioma** | 7 | Glioma | Glioma | Glioma | PASS | PASS |
| `STUDY-TCIA-GL-04` | **Glioma** | 6 | Glioma | Glioma | Glioma | PASS | PASS |
| `STUDY-TCIA-ME-01` | **Meningioma** | 7 | Notumor | Meningioma | Meningioma | FAIL | PASS |
| `STUDY-TCIA-ME-02` | **Meningioma** | 6 | Meningioma | Meningioma | Meningioma | PASS | PASS |
| `STUDY-TCIA-ME-03` | **Meningioma** | 7 | Meningioma | Meningioma | Meningioma | PASS | PASS |
| `STUDY-TCIA-ME-04` | **Meningioma** | 6 | Glioma | Meningioma | Meningioma | FAIL | PASS |
| `STUDY-TCIA-NO-01` | **Notumor** | 7 | Notumor | Notumor | Notumor | PASS | PASS |
| `STUDY-TCIA-NO-02` | **Notumor** | 6 | Notumor | Notumor | Notumor | PASS | PASS |
| `STUDY-TCIA-NO-03` | **Notumor** | 7 | Notumor | Notumor | Notumor | PASS | PASS |
| `STUDY-TCIA-NO-04` | **Notumor** | 6 | Notumor | Notumor | Notumor | PASS | PASS |
| `STUDY-TCIA-PI-01` | **Pituitary** | 7 | Pituitary | Pituitary | Pituitary | PASS | PASS |
| `STUDY-TCIA-PI-02` | **Pituitary** | 6 | Pituitary | Pituitary | Pituitary | PASS | PASS |
| `STUDY-TCIA-PI-03` | **Pituitary** | 7 | Pituitary | Pituitary | Pituitary | PASS | PASS |
| `STUDY-TCIA-PI-04` | **Pituitary** | 6 | Pituitary | Pituitary | Pituitary | PASS | PASS |
| `STUDY-HMS-GL-01` | **Glioma** | 7 | Notumor | Glioma | Glioma | FAIL | PASS |
| `STUDY-HMS-GL-02` | **Glioma** | 6 | Notumor | Glioma | Glioma | FAIL | PASS |
| `STUDY-HMS-GL-03` | **Glioma** | 7 | Glioma | Glioma | Glioma | PASS | PASS |
| `STUDY-HMS-GL-04` | **Glioma** | 6 | Notumor | Glioma | Glioma | FAIL | PASS |
| `STUDY-HMS-ME-01` | **Meningioma** | 7 | Notumor | Meningioma | Meningioma | FAIL | PASS |
| `STUDY-HMS-ME-02` | **Meningioma** | 6 | Pituitary | Meningioma | Meningioma | FAIL | PASS |
| `STUDY-HMS-ME-03` | **Meningioma** | 7 | Glioma | Meningioma | Meningioma | FAIL | PASS |
| `STUDY-HMS-ME-04` | **Meningioma** | 6 | Notumor | Meningioma | Meningioma | FAIL | PASS |
| `STUDY-HMS-NO-01` | **Notumor** | 7 | Notumor | Notumor | Notumor | PASS | PASS |
| `STUDY-HMS-NO-02` | **Notumor** | 6 | Notumor | Notumor | Notumor | PASS | PASS |
| `STUDY-HMS-NO-03` | **Notumor** | 7 | Notumor | Notumor | Notumor | PASS | PASS |
| `STUDY-HMS-NO-04` | **Notumor** | 6 | Notumor | Notumor | Notumor | PASS | PASS |
| `STUDY-HMS-PI-01` | **Pituitary** | 7 | Notumor | Pituitary | Pituitary | FAIL | PASS |
| `STUDY-HMS-PI-02` | **Pituitary** | 6 | Pituitary | Pituitary | Pituitary | PASS | PASS |
| `STUDY-HMS-PI-03` | **Pituitary** | 7 | Pituitary | Pituitary | Pituitary | PASS | PASS |
| `STUDY-HMS-PI-04` | **Pituitary** | 6 | Notumor | Pituitary | Pituitary | FAIL | PASS |