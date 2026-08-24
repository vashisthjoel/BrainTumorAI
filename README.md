# BRISC Dataset: Brain Tumor Image Segmentation and Classification

## Overview
- **Title**: BRISC: Annotated Dataset for Brain Tumor Segmentation and Classification
- **Publication**: *Nature Scientific Data* (2026) 13:361
- **DOI**: [10.1038/s41597-026-06753-y](https://doi.org/10.1038/s41597-026-06753-y)
- **Kaggle Repository**: [https://www.kaggle.com/datasets/briscdataset/brisc2025/](https://www.kaggle.com/datasets/briscdataset/brisc2025/)
- **License**: Creative Commons Attribution 4.0 International (CC-BY 4.0)
- **Modality**: T1-weighted Contrast-Enhanced Brain MRI (T1-CE)
- **Total Images**: 6,000 (5,000 Train / 1,000 Test)
- **Segmentation Pairs**: 4,793 pixel-wise image-mask pairs
- **Diagnostic Classes**: 4 (`glioma`, `meningioma`, `pituitary`, `no_tumor` / `non-tumorous`)
- **Imaging Planes**: 3 orthogonal anatomical planes (`axial`, `coronal`, `sagittal`)

## Directory Layout
```
brain_tumor_ai_v2/data/mri/brisc/
├── README.md
├── brisc_audit.md
├── brisc_audit.json
├── brisc_manifest.csv
└── metadata/
    ├── brisc_spec.json
    └── dataset_schema.json
```

## Dataset Tasks
1. **Classification Task**: 6,000 single-slice T1-CE MRI scans partitioned into 5,000 training and 1,000 testing images across 4 diagnostic classes.
2. **Segmentation Task**: 4,793 high-resolution expert-annotated binary masks (Mean Dice 0.924) delineating tumorous regions across all 3 tumor categories.
