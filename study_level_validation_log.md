# BrainTumorAI — Study-Level Validation Execution Log

**Execution Timestamp**: 2026-08-23 19:16:40  
**Completion Timestamp**: 2026-08-23 19:18:27  
**Platform**: WSL2 Ubuntu / Python 3.12.13 / TensorFlow 2.21.0 / GPU:0 NVIDIA GeForce GTX 1650  
**Process Status**: `COMPLETED_SUCCESSFULLY_EXIT_0`

## Execution Summary
1. **Dataset Loaded**: 32 Multi-slice Studies, 208 Total Slices (Manifest: `data/external/study_level_benchmark/study_manifest.json`)
2. **Phase 1 (V1 Inference)**: 208 slices processed in 21.86s on GPU:0. Peak VRAM: 2315.0 MiB.
3. **Session Cleared**: VRAM freed successfully.
4. **Phase 2 (V2 Inference)**: 208 slices processed in 42.79s on GPU:0. Peak VRAM: 2317.0 MiB.
5. **Phase 3 (Study Aggregation)**: Strategies A (Mean Pooling), B (Max Tumor), C (Lesion-Weighted) computed across all 32 studies.
6. **Phase 4 (Metrics Calculated)**: Full statistical tables assembled for Overall, Cohort 1 (T1-CE), Cohort 2 (Domain Shift), and Slice-level.
7. **Phase 5 (Qualitative Cases)**: 8 multi-slice comparative figure plates generated and saved to `brain_tumor_ai_v2/evaluation/study_cases/`.
8. **Phase 6 & 7 (Artifacts Generated)**: `study_level_results.json`, `study_level_v1_vs_v2_report.md`, and `study_level_validation_log.md`.
