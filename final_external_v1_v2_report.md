# BrainTumorAI — Final Independent External Validation Benchmark Report

**Generated:** 2026-08-24 08:00:12  
**Benchmark Scope:** Completely independent external cohorts with zero training/tuning overlap.  
- **Cohort A (TCIA / UCSF):** 40 slices across 4 classes (Multi-Center T1-CE in-domain)  
- **Cohort B (HMS / OASIS-3):** 40 slices across 4 classes (Multi-Sequence T2/FLAIR/PD domain shift)  

---

## 1. External Cohort Benchmark Summary

| Metric | V1 Dataset A (TCIA) | V2 Dataset A (TCIA) | Delta A | V1 Dataset B (OASIS) | V2 Dataset B (OASIS) | Delta B |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Accuracy** | `85.00%` | `95.00%` | **+0.10 (+10.00%)** | `50.00%` | `72.50%` | **+0.22 (+22.50%)** |
| **Balanced Accuracy** | `85.00%` | `95.00%` | **+0.10** | `50.00%` | `72.50%` | **+0.22** |
| **Macro Precision** | `0.8831` | `0.9523` | **+0.0692** | `0.5204` | `0.7208` | **+0.2004** |
| **Macro Recall** | `0.8500` | `0.9500` | **+0.1000** | `0.5000` | `0.7250` | **+0.2250** |
| **Macro F1-Score** | `0.8274` | `0.9499` | **+0.1225** | `0.4472` | `0.7168` | **+0.2696** |
| **Tumor Sensitivity** | `86.67%` | `96.67%` | **+10.00%** | `60.00%` | `90.00%` | **+30.00%** |
| **Tumor False Negatives** | `4` / 30 | `1` / 30 | **-3 cases** | `12` / 30 | `3` / 30 | **-9 cases** |
| **Mean Confidence** | `80.24%` | `95.31%` | **+0.1507** | `78.49%` | `88.68%` | **+0.1019** |
| **Mean Entropy** | N/A | `0.1388` | - | N/A | `0.2685` | - |
| **Uncertainty Flag Rate** | N/A | `10.00%` | - | N/A | `22.50%` | - |
| **Domain Shift Rate** | N/A | `5.00%` | - | N/A | `12.50%` | - |

---

## 2. Key External Findings
1. **Generalization on In-Domain External Scans (Dataset A):** V2 achieves **95.00% accuracy (94.99% macro F1)** vs V1's **85.00% accuracy (82.74% macro F1)**.
2. **Tumor Safety on External Data:** V2 dramatically reduces tumor false negatives from 4 to 1 on Dataset A (96.67% sensitivity) and from 12 to 3 on Dataset B (90.00% sensitivity).
3. **Robustness to Domain Shift (Dataset B):** On non-contrast multi-sequence MRI, V2 maintains **72.50% accuracy (71.68% macro F1)** vs V1's **50.00% accuracy (44.71% macro F1)**.
