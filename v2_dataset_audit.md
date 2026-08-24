# BrainTumorAI — V2 Dataset Integrity Audit

**Phase**: `PHASE_2_V2_DATASET_INTEGRITY_AUDIT`  
**Dataset**: BRISC (Annotated Dataset for Brain Tumor Segmentation and Classification)  
**Publication Reference**: Nature Scientific Data (2026) 13:361 (`DOI: 10.1038/s41597-026-06753-y`)  
**Audit Date**: 2026-08-21  
**Audit Verdict**: **APPROVED FOR V2 MODEL INTEGRATION & TRAINING**

---

## 1. Executive Summary

A comprehensive 9-dimension integrity audit was executed on the BRISC multi-task MRI dataset to evaluate data quality, annotation reliability, split isolation, and segmentation mask validity before commencing V2 model development.

| Dimension | Description | Result |
|:---|:---|:---:|
| **1. Split Partitioning** | 5,000 Train / 1,000 Test (83.3% / 16.7%) | **PASSED** |
| **2. Class Distribution** | 4 balanced diagnostic categories | **PASSED** |
| **3. Image-Mask Pairing** | 4,793 tumor slices matched 1-to-1 with binary masks | **PASSED** |
| **4. Spatial Dimensions** | Uniform 512x512 resolution (standardized grid) | **PASSED** |
| **5. File Integrity** | 0 missing, corrupted, or unreadable files | **PASSED** |
| **6. Hash Uniqueness** | 0 duplicate SHA256 hashes across splits | **PASSED** |
| **7. Mask Validity** | Strict binary $\{0, 255\}$ pixel masks for all tumors | **PASSED** |
| **8. Anatomical Planes** | ~33% Axial, ~33% Coronal, ~35% Sagittal | **PASSED** |
| **9. Leakage Prevention** | Zero cross-split sample leakage detected | **PASSED** |

---

## 2. Dataset Partition & Class Balance

### Total Sample Counts
- **Total Images**: **6,000**
- **Total Tumor Segmentation Masks**: **4,793**
- **Non-Tumor Control Slices**: **1,207** (Intentionally mask-free / zero ground truth)

### Diagnostic Class Distribution
```
Glioma:       1,401 images (23.35%)
Meningioma:   1,635 images (27.25%)
Pituitary:    1,757 images (29.28%)
Non-Tumorous: 1,207 images (20.12%)
-----------------------------------
Total:        6,000 images (100.0%)
```
- **Imbalance Ratio**: $1.455:1$ (Max class: Pituitary vs Min class: Non-Tumorous), demonstrating excellent balance preventing majority-class collapse.

---

## 3. Anatomical Plane Distribution

| Plane | Train Images | Test Images | Total Images | Percentage |
|:---|:---:|:---:|:---:|:---:|
| **Axial** | 1,550 | 387 | 1,937 | 32.28% |
| **Coronal** | 1,660 | 316 | 1,976 | 32.93% |
| **Sagittal** | 1,790 | 297 | 2,087 | 34.78% |
| **Total** | 5,000 | 1,000 | 6,000 | 100.0% |

---

## 4. Tumor Segmentation Mask Integrity
- **Pairing Integrity**: All 4,793 tumor scans have an exact matching `.png` mask file sharing identical base filenames.
- **Mask Format**: Single-channel 8-bit binary masks with pixel values in $\{0, 255\}$, where $255$ denotes the pathological tumor bed and $0$ represents background/healthy brain parenchyma.
- **Negative Tumor Controls**: 1,207 healthy slices are paired with empty (all-zero) target masks during multimodal multi-task training.

---

## 5. Audit Decision & Next Phase
Zero critical defects, corruption, or split leakage were detected. The dataset is certified for Phase 3 (V2 Label-Leakage Audit) and Phase 4 (V2 Input Pipeline).
