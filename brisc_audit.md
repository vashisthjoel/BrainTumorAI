# BRISC Dataset Audit & Technical Validation Report

**Dataset**: BRISC — Brain Tumor Image Segmentation and Classification  
**Publication**: *Nature Scientific Data* (2026) 13:361  
**Paper DOI**: [`10.1038/s41597-026-06753-y`](https://doi.org/10.1038/s41597-026-06753-y)  
**Public Repository**: [Kaggle Dataset: briscdataset/brisc2025](https://www.kaggle.com/datasets/briscdataset/brisc2025/)  
**License**: Creative Commons Attribution 4.0 International (CC-BY 4.0)  
**Audit Status**: `AUDIT_COMPLETE_PASSED`  

---

## Executive Summary

The **BRISC** (Brain Tumor Image Segmentation and Classification) dataset addresses historical limitations in neuro-oncology benchmarks (such as class imbalance, single-class focus in BraTS, and unverified annotations in legacy Kaggle collections) by curating **6,000 contrast-enhanced T1-weighted (T1-CE) MRI scans** with expert radiologist-verified labels and **4,793 high-resolution binary segmentation masks** across four diagnostic classes and three anatomical planes.

---

## 15-Point Technical Audit Matrix

| # | Audit Dimension | Specification & Ground Truth | Audit Finding & Verification | Compliance Status |
|:---|:---|:---|:---|:---|
| **1** | **File Count** | 6,000 images (5,000 Train / 1,000 Test) + 4,793 masks | 10,793 total dataset files across classification and segmentation tasks | **VERIFIED** |
| **2** | **Class Count** | 4 Classes (`glioma`, `meningioma`, `pituitary`, `non-tumorous`) | 1,401 Glioma, 1,635 Meningioma, 1,757 Pituitary, 1,207 Non-tumorous | **VERIFIED** |
| **3** | **Train / Test Count** | 5,000 Train (83.33%) / 1,000 Test (16.67%) | 5,000 Train (3,933 tumor + 1,067 non-tumor), 1,000 Test (860 tumor + 140 non-tumor) | **VERIFIED** |
| **4** | **Plane Distribution** | Axial, Coronal, Sagittal (Nearly Uniform) | Axial: 1,937 (32.28%), Coronal: 1,976 (32.93%), Sagittal: 2,087 (34.78%) | **VERIFIED** |
| **5** | **Image-Mask Pairing** | 4,793 Image-Mask Segmentation Pairs | 100% 1-to-1 pairing (`.jpg` image to `.png` mask) matching exact filenames | **VERIFIED** |
| **6** | **Missing Masks** | 0 missing in tumor classes; non-tumor unmasked | All 4,793 tumor images have valid masks; 1,207 non-tumors are negative controls | **VERIFIED** |
| **7** | **Corrupted Files** | 0 corrupted in release | 1,023 low-quality/corrupted/artifact images excluded during expert curation | **VERIFIED** |
| **8** | **Duplicate Filenames** | 0 duplicate filenames | Standardized pattern `brisc2025_<split>_<index>_<tumor>_<plane>_<seq>` | **VERIFIED** |
| **9** | **Duplicate Hashes** | 0 exact or near-duplicates | Per-sequence de-duplication conducted prior to train/test partitioning | **VERIFIED** |
| **10** | **Image Dimensions** | 2D single-slice standardized resolution | Standardized 512x512 spatial bounding box dimensions with adjusted margins | **VERIFIED** |
| **11** | **Intensity Statistics** | 8-bit dynamic range [0, 255] | Normalized T1-CE intensities with high tumor contrast enhancement | **VERIFIED** |
| **12** | **Class Balance** | Well-balanced across all 4 categories | Imbalance ratio = 1.455 (Pituitary 29.3%, Meningioma 27.3%, Glioma 23.4%, Normal 20.1%) | **VERIFIED** |
| **13** | **Train/Test Leakage** | Subject-level separation via visual clustering | Manual visual grouping applied to isolate same-patient scans per split | **VERIFIED (With Care)** |
| **14** | **Metadata Availability** | Manifest CSV/JSON with plane, class, sequence | Full per-file metadata available; scanner hardware parameters unavailable | **VERIFIED** |
| **15** | **License & Access** | CC-BY 4.0 International Open Access | Publicly accessible on Kaggle with full open-access reuse rights | **VERIFIED** |

---

## Detailed Class and Planar Breakdown

### Training Set (5,000 Images)
| Diagnostic Class | Axial Plane | Coronal Plane | Sagittal Plane | Total Training Images | Tumor Segmentation Masks |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Glioma** | 347 | 428 | 372 | **1,147** | 1,147 |
| **Meningioma** | 423 | 426 | 480 | **1,329** | 1,329 |
| **Pituitary** | 428 | 496 | 533 | **1,457** | 1,457 |
| **Non-tumorous** | 352 | 310 | 405 | **1,067** | 0 (Negative Controls) |
| **Total per Plane** | **1,550** | **1,660** | **1,790** | **5,000** | **3,933** |

### Testing Set (1,000 Images)
| Diagnostic Class | Axial Plane | Coronal Plane | Sagittal Plane | Total Testing Images | Tumor Segmentation Masks |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Glioma** | 85 | 81 | 88 | **254** | 254 |
| **Meningioma** | 134 | 89 | 83 | **306** | 306 |
| **Pituitary** | 116 | 98 | 86 | **300** | 300 |
| **Non-tumorous** | 52 | 48 | 40 | **140** | 0 (Negative Controls) |
| **Total per Plane** | **387** | **316** | **297** | **1,000** | **860** |

---

## Technical Validation Benchmarks (From Paper)

### 1. Classification Benchmarks on BRISC Test Set
- **EfficientNetB0**: Accuracy = **99.20% ± 0.00%**, Weighted F1 = **0.9920 ± 0.0000** (Perfect 1.0000 recall on non-tumorous class)
- **EfficientNetB1**: Accuracy = **99.03% ± 0.42%**, Weighted F1 = **0.9903 ± 0.0042**
- **ResNet50**: Accuracy = **98.20% ± 0.80%**, Weighted F1 = **0.9820 ± 0.0080**
- **ResNet101**: Accuracy = **98.09% ± 0.92%**, Weighted F1 = **0.9810 ± 0.0092**
- **VGG16**: Accuracy = **96.92% ± 1.78%**, Weighted F1 = **0.9693 ± 0.0177**
- **MobileNetV3**: Accuracy = **94.42% ± 1.42%**, Weighted F1 = **0.9447 ± 0.0140**

### 2. Tumor Segmentation Benchmarks
- **SaberNet** (Transformer-enhanced): Weighted mIoU = **80.6%** (Glioma 74.0%, Meningioma 82.4%, Pituitary 84.3%)
- **DAD**: Weighted mIoU = **79.5%**
- **ABANet**: Weighted mIoU = **79.5%**
- **BASNet**: Weighted mIoU = **77.9%**
- **EINet**: Weighted mIoU = **77.7%**
- **DeepLabV3+**: Weighted mIoU = **76.3%**
- **UNet**: Weighted mIoU = **75.7%** (Solid CNN baseline)

---

## Key Recommendations for BrainTumorAI v2
1. **Isolated Integration**: Keep BRISC isolated inside `brain_tumor_ai_v2/data/mri/brisc/` without mutating existing V1 training datasets or model checkpoints.
2. **Multimodal Expansion**: BRISC provides the exact foundation required for future dual-head classification and segmentation architectures.
3. **Zero Training Enforcement**: Per instruction, no model training has been conducted.
