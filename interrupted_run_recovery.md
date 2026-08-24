# Interrupted Full V1/V2 Evaluation Recovery Report

**Inspection Date:** 2026-08-24  
**Evaluation Scope:** 1,311 MRI slices (`braintumorclassificationpics/Testing`)  
**Target Backend:** Live FastAPI Diagnostic Backend (`/api/v1/predict`, `/api/v2/predict`)  

---

## 1. Executive Recovery Summary

Following an unexpected system shutdown during the full 1,311-image V1 vs V2 evaluation run, a forensic inspection of `brain_tumor_ai_v2/evaluation/` and associated project artifacts was conducted.

| Item | Status / Count | Details |
| :--- | :--- | :--- |
| **Total Test Dataset Target** | **1,311 images** | `glioma` (300), `meningioma` (306), `notumor` (405), `pituitary` (300) |
| **Safely Persisted Successful Records** | **0 images** | No valid completed inferences persisted in CSV or JSON |
| **Incomplete / Failed Records in CSV** | **16 images** | All 16 rows captured connection timeouts during server interruption |
| **Remaining Images to Evaluate** | **1,311 images** | 100% of test dataset requires evaluation |
| **Successful V1 Requests** | **0** | `v1_status = 0`, `v1_prediction = ""` |
| **Successful V2 Requests** | **0** | `v2_status = 0`, `v2_prediction = ""` |
| **Failed Requests** | **32 requests** | 16 V1 + 16 V2 timeout failures across the 16 recorded rows |
| **Exact Last Record in CSV** | `Te-me_0255.jpg` | Row 16 (`meningioma\Te-me_0255.jpg`), Status: Failed (`success=False`) |
| **Exact Last Completed Record** | **None** | No successful predictions persisted on disk |
| **File Integrity / Duplicates** | **No corruption / No duplicates** | CSV is well-formed with 30 columns; all 16 filenames are unique |
| **Resume Capability** | **Requires Clean Restart** | Stale failed rows must be reset; full run from image 1 to 1,311 needed |

---

## 2. Inventory of Files Inspected

### `brain_tumor_ai_v2/evaluation/` Directory Audit

1. **`automated_v1_v2_results.csv` (FOUND — 3,108 bytes)**
   - Contains 1 header row + 16 data rows (17 total non-empty lines).
   - Rows span `Te-me_0240.jpg` through `Te-me_0255.jpg` (dataset indices 541–556).
   - All 16 rows reflect HTTP connection read timeouts (~32,040 ms per endpoint) with `v1_status=0`, `v2_status=0`, and `success=False`.
2. **`automated_v1_v2_results.json` (NOT FOUND)**
   - Does not exist on disk.
   - `automated_test_runner.py` only dumps the JSON payload (line 613) after 100% of image iterations complete.
3. **`automated_v1_v2_report.md` (NOT FOUND)**
   - Does not exist on disk. Generated only at the conclusion of a completed run.
4. **`PIPELINE_STATUS.json` (FOUND — 1,111 bytes)**
   - Present; tracks high-level training/validation pipeline completion through Phase 11 (dated `2026-08-21T10:35:00`).
   - Does **not** contain per-image checkpointing or state for the automated HTTP test runner.
5. **`automated_test_runner.py` (FOUND — 37,806 bytes)**
   - Main evaluation orchestration script.
   - Contains resume parsing logic (`--resume`, default `True`) which reads existing CSV rows and skips records where `is_prev_success` is true.
6. **Partial Result / Progress / Temporary Files**
   - No `.progress`, `.checkpoint`, `.tmp`, or scratch dumps exist in `brain_tumor_ai_v2/evaluation/`.
   - No data leakage or uncommitted partial dumps found.

---

## 3. Forensic Record Inspection

### Breakdown of CSV Rows Persisted

| Row # | Filename | Relative Path | Ground Truth | V1 Status | V1 Pred | V2 Status | V2 Pred | Total Latency | Success |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `Te-me_0240.jpg` | `meningioma\Te-me_0240.jpg` | meningioma | 0 | `""` | 0 | `""` | 64,084.99 ms | **False** |
| 2 | `Te-me_0241.jpg` | `meningioma\Te-me_0241.jpg` | meningioma | 0 | `""` | 0 | `""` | 64,127.48 ms | **False** |
| 3 | `Te-me_0242.jpg` | `meningioma\Te-me_0242.jpg` | meningioma | 0 | `""` | 0 | `""` | 64,090.58 ms | **False** |
| 4 | `Te-me_0243.jpg` | `meningioma\Te-me_0243.jpg` | meningioma | 0 | `""` | 0 | `""` | 64,077.30 ms | **False** |
| 5 | `Te-me_0244.jpg` | `meningioma\Te-me_0244.jpg` | meningioma | 0 | `""` | 0 | `""` | 64,086.41 ms | **False** |
| 6 | `Te-me_0245.jpg` | `meningioma\Te-me_0245.jpg` | meningioma | 0 | `""` | 0 | `""` | 64,088.50 ms | **False** |
| 7 | `Te-me_0246.jpg` | `meningioma\Te-me_0246.jpg` | meningioma | 0 | `""` | 0 | `""` | 64,080.59 ms | **False** |
| 8 | `Te-me_0247.jpg` | `meningioma\Te-me_0247.jpg` | meningioma | 0 | `""` | 0 | `""` | 64,098.10 ms | **False** |
| 9 | `Te-me_0248.jpg` | `meningioma\Te-me_0248.jpg` | meningioma | 0 | `""` | 0 | `""` | 64,117.47 ms | **False** |
| 10 | `Te-me_0249.jpg` | `meningioma\Te-me_0249.jpg` | meningioma | 0 | `""` | 0 | `""` | 64,088.13 ms | **False** |
| 11 | `Te-me_0250.jpg` | `meningioma\Te-me_0250.jpg` | meningioma | 0 | `""` | 0 | `""` | 64,087.16 ms | **False** |
| 12 | `Te-me_0251.jpg` | `meningioma\Te-me_0251.jpg` | meningioma | 0 | `""` | 0 | `""` | 64,090.76 ms | **False** |
| 13 | `Te-me_0252.jpg` | `meningioma\Te-me_0252.jpg` | meningioma | 0 | `""` | 0 | `""` | 64,093.36 ms | **False** |
| 14 | `Te-me_0253.jpg` | `meningioma\Te-me_0253.jpg` | meningioma | 0 | `""` | 0 | `""` | 64,088.50 ms | **False** |
| 15 | `Te-me_0254.jpg` | `meningioma\Te-me_0254.jpg` | meningioma | 0 | `""` | 0 | `""` | 64,075.58 ms | **False** |
| 16 | `Te-me_0255.jpg` | `meningioma\Te-me_0255.jpg` | meningioma | 0 | `""` | 0 | `""` | 64,094.71 ms | **False** |

### Duplicate & Corruption Analysis
- **Duplicate Records:** **0 duplicates**. All 16 records have distinct filenames (`Te-me_0240.jpg` to `Te-me_0255.jpg`).
- **CSV Formatting:** Valid RFC 4180 CSV syntax. No missing delimiters, no unescaped newlines, and no truncated rows.
- **Payload Completeness:** None of the 16 rows contain successful V1 or V2 inferences.

---

## 4. Evaluation Runner Resume Mechanism Assessment

In `automated_test_runner.py`, resume capability is defined as:
```python
is_prev_success = cached.get("success", "False").lower() == "true" and cached.get("v1_prediction") and cached.get("v2_prediction")
```
- **Resume Feasibility:** Because `is_prev_success` is `False` for all 16 existing rows in `automated_v1_v2_results.csv`, running `--resume` would attempt to re-run every single image.
- **Append Behavior Risk:** Because the CSV file currently exists and has rows, running with `--resume` opens the file in append mode (`"a"`). If run as-is, the 16 invalid timeout rows would stay at the top of the CSV, resulting in 16 stale failure rows alongside new rows.
- **Conclusion:** A clean restart of the evaluation runner (resetting `automated_v1_v2_results.csv` with a fresh header) is required to ensure 100% data integrity across all 1,311 images.

---

## 5. Execution Plan (Prepared for Next Step — Awaiting Approval)

> [!IMPORTANT]
> In strict compliance with instructions, **NO evaluation run has been started**, **NO models retrained**, **NO checkpoints modified**, and **NO thresholds changed**.

When authorized to proceed, the execution workflow is as follows:

1. **Step 1: Backend Pre-Flight & Health Verification**
   - Confirm FastAPI backend is online and healthy at `http://localhost:8000/api/health`.
   - Verify GPU allocation and model load status via `GET /api/model-status` (V1 loaded = True, V2 loaded = True, GPU active).
2. **Step 2: Clean CSV Reset**
   - Clear stale timeout rows from `brain_tumor_ai_v2/evaluation/automated_v1_v2_results.csv` and write the standard 30-column header.
3. **Step 3: Launch Full 1,311-Image Automated Evaluation**
   - Execute:
     ```bash
     python brain_tumor_ai_v2/evaluation/automated_test_runner.py --backend-url http://localhost:8000 --dataset-dir braintumorclassificationpics/Testing --output-dir brain_tumor_ai_v2/evaluation
     ```
4. **Step 4: Continuous Incremental Persistence**
   - Each image inference is flushed to `automated_v1_v2_results.csv` immediately upon completion.
5. **Step 5: Final Report & JSON Generation**
   - On completion of all 1,311 images, verify `automated_v1_v2_results.json` and `automated_v1_v2_report.md`.
