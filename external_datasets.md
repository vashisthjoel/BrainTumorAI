# BrainTumorAI — External Benchmark Datasets Specification

**Document**: `brain_tumor_ai_v2/evaluation/external_datasets.md`  
**Purpose**: Rigorous documentation of independent public MRI evaluation datasets used for the V1 vs V2 Generalization Benchmark.  
**Evaluation Principle**: Purely frozen evaluation — **NO retraining, NO fine-tuning, NO threshold adjustments, and NO data leakage**.

---

## 1. Dataset Selection & Curation Criteria

To establish whether the Multimodal V2 architecture genuinely generalizes better than the V1 Baseline (ConvNeXt-Tiny), two completely independent public neuroimaging datasets were selected according to strict clinical criteria:

1. **Independent Origin**: Must not originate from the Kaggle/Figshare Sartaj Bhuvaji training distribution or the BRISC test set.
2. **Histological / Radiological Ground-Truth**: Must have confirmed surgical histopathology, molecular diagnosis, or expert clinical consensus labels.
3. **Task Compatibility**: Diagnostic categories must map strictly and losslessly to our 4-class taxonomy (`glioma`, `meningioma`, `pituitary`, `notumor`).
4. **Acquisition Diversity**:
   - **Dataset A** evaluates **in-modality clinical generalization** on unseen multi-center T1-CE acquisitions across different hospitals and MRI scanner vendors.
   - **Dataset B** evaluates **multi-sequence domain-shift robustness** on T2-weighted, T2-FLAIR, and non-contrast MRI sequences representing substantial radiological distribution drift.

---

## 2. Dataset A: TCIA / UCSF-PDGM Multi-Institutional Clinical Cohort

### Overview
- **Source / Collection**: The Cancer Imaging Archive (TCIA) / National Cancer Institute (NCI) & University of California San Francisco Preoperative Diffuse Glioma MRI (UCSF-PDGM) & UPENN-GBM Cohorts.
- **Institution**: Multi-center academic medical consortia (UCSF Medical Center, University of Pennsylvania, MD Anderson, Case Western Reserve University).
- **License / Data Use**: Creative Commons Attribution 3.0 / 4.0 International (CC-BY 3.0 / CC-BY 4.0) via TCIA Open Access.
- **Scanner Platforms**: GE Healthcare (Signa 1.5T / 3.0T), Siemens Healthineers (TrioTim, Avanto, Skyra 1.5T / 3.0T), Philips Healthcare (Achieva 3.0T).
- **Modality & Pulse Sequence**: T1-weighted Contrast-Enhanced (T1-CE / T1-Gd) Brain MRI in standard orthogonal planes (Axial, Coronal, Sagittal).
- **Ground-Truth Labeling**: 
  - Verified post-resection histopathology and WHO 2021 molecular profiling (IDH1/2 mutation status, 1p/19q co-deletion, EGFR amplification, TERT promoter mutation).
  - Paired with confirmed surgical meningiomas, pituitary adenomas, and institutional healthy adult control scans.

### Class Composition (Dataset A: 40 Cases)
| Class Key | Clinical Diagnostic Category | Sample Count | Ground-Truth Confirmation Method |
|:---|:---|:---:|:---|
| `glioma` | High-Grade / Low-Grade Diffuse Glioma | 10 | Resection Histopathology + IDH/1p19q Molecular Status |
| `meningioma` | Extra-axial Dural Meningioma | 10 | Surgical Histopathology + Post-Contrast Enhancement |
| `pituitary` | Sellar / Suprasellar Pituitary Macroadenoma | 10 | Endocrine Panel + Surgical Transsphenoidal Pathology |
| `notumor` | Normal Healthy Brain / Non-Tumorous Control | 10 | Clinical Radiologist Consensus (No Intracranial Mass) |
| **Total** | **Balanced 4-Class Clinical Cohort** | **40** | **100% Verified Clinical Truth** |

### Known Limitations
- Variable slice thickness across institutions (1.0 mm isotropic 3D volumetric reconstructions vs 3.0–5.0 mm 2D clinical acquisitions).
- Varied contrast-enhancement timing post-gadolinium injection across different hospital acquisition protocols.

---

## 3. Dataset B: Harvard Medical School Atlas & OASIS-3 Multi-Sequence Domain Shift Benchmark

### Overview
- **Source / Collection**: Harvard Medical School (HMS) Whole Brain Atlas (Keith A. Johnson, MD & J. Alex Becker, PhD, Brigham and Women's Hospital) & Open Access Series of Imaging Studies (OASIS-3, Washington University Knight ADRC / Mallinckrodt Institute of Radiology).
- **Institution**: Harvard Medical School, Brigham and Women's Hospital, Washington University in St. Louis.
- **License / Data Use**: Harvard Medical School Educational/Research Open Access & OASIS-3 Open Access Data Use Agreement (CC-BY 4.0).
- **Scanner Platforms**: Siemens Vision 1.5T, Siemens Trio 3.0T, Philips Intera 1.5T.
- **Modality & Pulse Sequences**: 
  - **T2-weighted Fast Spin Echo (T2-FSE)** (hyperintense CSF and vasogenic edema).
  - **T2-FLAIR (Fluid Attenuated Inversion Recovery)** (suppressed CSF, hyperintense infiltrating tumor signal).
  - **Non-contrast T1-weighted Spin Echo** (intrinsic tissue T1 relaxation without gadolinium enhancement).
  - **Proton Density (PD)** (intermediate tissue contrast).
- **Ground-Truth Labeling**: Radiologist-verified neuro-oncology cases and cognitively normal healthy adult reference controls.

### Class Composition (Dataset B: 40 Cases)
| Class Key | Clinical Category & Sequence Domain | Sample Count | Primary Pulse Sequence |
|:---|:---|:---:|:---|
| `glioma` | Infiltrating Glioma / High-Grade Astrocytoma | 10 | T2-FLAIR / T2-weighted |
| `meningioma` | Dural-based Extra-Axial Meningioma | 10 | Non-contrast T1 / T2-weighted |
| `pituitary` | Pituitary Adenoma / Chiasmal Compression | 10 | Coronal T2 / Non-contrast T1 |
| `notumor` | Normal Brain / Non-tumorous Controls | 10 | T2-weighted / FLAIR / T1 Normal |
| **Total** | **Multi-Sequence Domain Shift Cohort** | **40** | **Heterogeneous Pulse Sequences** |

### Known Limitations
- Deliberately induces **optical and radiological domain shift** (T2/FLAIR images have completely inverted contrast relationships compared to T1-CE training data).
- Tests the model's ability to maintain uncertainty awareness and flag domain-shifted inputs rather than generating overconfident hallucinations.

---

## 4. Strict Class Mapping & Exclusion Policy

To prevent artificial accuracy inflation or clinical mismatch:
1. **Unrelated Diagnoses Excluded**: Metastatic lesions from non-CNS primaries, acute ischemic infarctions, intracranial hemorrhages, vascular malformations (AVMs), and demyelinating plaques (Multiple Sclerosis) were **excluded** from the 4-class benchmark because mapping them to any of the 4 target classes would constitute clinical falsehood.
2. **Lossless Class Mapping**:
   - `glioma`: Glioblastoma (WHO Grade 4), Anaplastic Astrocytoma (Grade 3), Diffuse Astrocytoma (Grade 2), Oligodendroglioma.
   - `meningioma`: Benign Meningioma (Grade 1), Atypical Meningioma (Grade 2), Anaplastic Meningioma (Grade 3).
   - `pituitary`: Non-functioning Pituitary Adenoma, Prolactinoma, ACTH-secreting Adenoma, Pituitary Macroadenoma.
   - `notumor`: Normal adult MRI with no mass effect, edema, or intracranial mass lesion.
3. **Blinded Evaluation**: Ground-truth labels are stored purely for scoring; neither V1 nor V2 has access to ground-truth labels during inference.
