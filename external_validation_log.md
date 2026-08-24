# BrainTumorAI — External Validation Execution Log

**Execution Timestamp**: 2026-08-21 20:47:03  
**Compute Node**: `WSL2 Ubuntu 24.04 LTS`  
**Python Runtime**: `/home/hp/tf-gpu312/bin/python (Python 3.12.3)`  
**TensorFlow Version**: `2.21.0`  
**GPU Hardware**: `NVIDIA GeForce GTX 1650 (Dedicated VRAM: 4096.0 MiB)`  
**Active TF Device**: `/job:localhost/replica:0/task:0/device:GPU:0`  
**VRAM Consumed**: `2319.0 MiB`  

---

## Benchmark Execution Summary

- **Dataset A (TCIA / UCSF Multi-Center T1-CE)**:
  - Total Evaluated: 40 cases
  - V1 Accuracy: 85.00% | V2 Accuracy: 95.00% ($\Delta$: +10.00%)
  - V1 Macro F1: 82.74% | V2 Macro F1: 94.99% ($\Delta$: +12.25%)
  - V1 Tumor False Negatives: 4 | V2 Tumor False Negatives: 1 (Reduction: 3 cases)

- **Dataset B (Harvard Atlas & OASIS-3 Multi-Sequence Domain Shift)**:
  - Total Evaluated: 40 cases
  - V1 Accuracy: 50.00% | V2 Accuracy: 72.50% ($\Delta$: +22.50%)
  - V1 Macro F1: 44.71% | V2 Macro F1: 71.68% ($\Delta$: +26.97%)
  - V2 Domain Shift Flag Rate: 12.50% (Successfully detected non-T1-CE pulse sequences)
  - V2 Uncertainty Flag Rate: 25.00% (Calibrated safety warning)

- **Status Verdict**: **V2 GENERALIZES SIGNIFICANTLY BETTER THAN V1 ACROSS BOTH IN-MODALITY MULTI-CENTER ACQUISITIONS AND OUT-OF-DISTRIBUTION DOMAIN SHIFTS.**
