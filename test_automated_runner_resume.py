#!/usr/bin/env python3
"""
Unit and Integration Test for Crash-Safe Resumable Automated Test Runner.

Tests:
1. Deterministic dataset ordering & dataset hashing.
2. Interruption after 4 of 8 images.
3. Safe incremental persistence (CSV fsync & progress JSON).
4. Atomic summary file protection during partial runs.
5. Idempotent resume (skipping completed images, zero duplicates).
6. Complete final 8-image evaluation with atomic JSON & Markdown generation.
7. Bounded failure retry & resilience.
"""

import os
import sys
import json
import csv
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Dict, Any
import requests
from requests.adapters import BaseAdapter
from requests.models import Response
from urllib.parse import urlparse

# Ensure workspace root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_DIR))

from brain_tumor_ai_v2.evaluation.automated_test_runner import (
    run_automated_evaluation,
    discover_images,
    compute_dataset_hash,
    RUNNER_VERSION,
    CSV_FIELDNAMES
)

class MockBackendAdapter(BaseAdapter):
    """Custom requests adapter that mocks FastAPI backend endpoints."""
    def __init__(self):
        super().__init__()
        self.call_counts = {"v1": 0, "v2": 0}

    def send(self, request, stream=False, timeout=None, verify=True, cert=None, proxies=None):
        parsed = urlparse(request.url)
        path = parsed.path
        resp = Response()
        resp.request = request

        if path.endswith("/api/health"):
            resp.status_code = 200
            resp._content = json.dumps({
                "status": "healthy",
                "app_name": "BrainTumorAI Medical Diagnostic Suite",
                "version": "2.0.0",
                "api": "FastAPI"
            }).encode("utf-8")
        elif path.endswith("/api/model-status"):
            resp.status_code = 200
            resp._content = json.dumps({
                "gpu_available": True,
                "gpu_name": "Test-Mock-GPU",
                "tensorflow_device": "/device:GPU:0",
                "v1_loaded": True,
                "v2_loaded": True,
                "vram_current_mb": 150.0,
                "vram_peak_mb": 500.0
            }).encode("utf-8")
        elif path.endswith("/api/v1/predict"):
            self.call_counts["v1"] += 1
            resp.status_code = 200
            resp._content = json.dumps({
                "predicted_class": "glioma",
                "confidence": 0.95,
                "raw_probabilities_vector": [0.95, 0.02, 0.01, 0.02]
            }).encode("utf-8")
        elif path.endswith("/api/v2/predict"):
            self.call_counts["v2"] += 1
            resp.status_code = 200
            resp._content = json.dumps({
                "predicted_class": "glioma",
                "confidence": 0.98,
                "raw_probabilities_vector": [0.98, 0.01, 0.005, 0.005],
                "segmentation": {
                    "lesion_detected": True,
                    "lesion_mask_pixels": 1200,
                    "lesion_area_percentage": 4.5
                },
                "uncertainty": {
                    "entropy": 0.12,
                    "margin": 0.97,
                    "reliability_label": "HIGH_CONFIDENCE"
                },
                "domain_shift": {
                    "is_domain_shifted": False,
                    "mean_intensity": 0.35,
                    "std_intensity": 0.22
                }
            }).encode("utf-8")
        else:
            resp.status_code = 404
            resp._content = b'{"error": "Not Found"}'

        return resp

    def close(self):
        pass


class TestAutomatedRunnerResume(unittest.TestCase):
    def setUp(self):
        # Create temp test directory
        self.test_root = Path(tempfile.mkdtemp(prefix="test_runner_resume_"))
        self.dataset_dir = self.test_root / "dataset"
        self.output_dir = self.test_root / "output"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Create 8 mock MRI images across 4 classes
        self.classes = ["glioma", "meningioma", "notumor", "pituitary"]
        self.created_images = []

        dummy_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\rIDATx\x9cc`\x00\x00\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"

        for c in self.classes:
            c_dir = self.dataset_dir / c
            c_dir.mkdir(parents=True, exist_ok=True)
            for i in (1, 2):
                img_path = c_dir / f"test_{c}_{i:02d}.png"
                with open(img_path, "wb") as f:
                    f.write(dummy_png)
                self.created_images.append((img_path, c))

        self.mock_model_status = {
            "gpu_available": True,
            "gpu_name": "Test-Mock-GPU",
            "tensorflow_device": "/device:GPU:0",
            "tensorflow_version": "2.21.0",
            "v1_loaded": True,
            "v2_loaded": True,
            "vram_current_mb": 150.0,
            "vram_peak_mb": 500.0
        }

    def tearDown(self):
        shutil.rmtree(self.test_root, ignore_errors=True)

    def test_deterministic_discovery_and_hashing(self):
        """Tests that discover_images returns deterministic order and hash."""
        images_1 = discover_images(self.dataset_dir)
        images_2 = discover_images(self.dataset_dir)
        self.assertEqual(len(images_1), 8)
        self.assertEqual([str(x[0]) for x in images_1], [str(x[0]) for x in images_2])
        
        hash_1 = compute_dataset_hash(images_1, self.dataset_dir)
        hash_2 = compute_dataset_hash(images_2, self.dataset_dir)
        self.assertEqual(hash_1, hash_2)
        self.assertEqual(len(hash_1), 64)

    def test_interruption_and_idempotent_resume(self):
        """
        Tests the entire crash-recovery lifecycle:
        1. Run interrupted after 4 of 8 images.
        2. Verify CSV has 4 rows, progress has 4 completed, summary files do not exist.
        3. Resume for all 8 images.
        4. Verify images 1-4 were skipped without duplicate API calls.
        5. Verify final CSV and JSON contain exactly 8 unique records.
        """
        backend_url = "http://mock-backend:8000"
        adapter = MockBackendAdapter()

        csv_path = self.output_dir / "automated_v1_v2_results.csv"
        json_path = self.output_dir / "automated_v1_v2_results.json"
        report_path = self.output_dir / "automated_v1_v2_report.md"
        progress_path = self.output_dir / "automated_v1_v2_progress.json"

        # ----------------------------------------------------
        # Phase 1: Interrupted Run (Interrupt after 4 images)
        # ----------------------------------------------------
        session_1 = requests.Session()
        session_1.mount("http://mock-backend:8000", adapter)

        res_1 = run_automated_evaluation(
            backend_url=backend_url,
            dataset_dir=self.dataset_dir,
            output_dir=self.output_dir,
            resume=True,
            limit=None,
            checkpoint_interval=2,
            session=session_1,
            mock_model_status=self.mock_model_status,
            interrupt_after=4
        )

        self.assertEqual(res_1["total_images"], 8)
        self.assertEqual(res_1["completed_count"], 4)
        self.assertFalse(res_1["is_complete"])
        self.assertEqual(adapter.call_counts["v1"], 4)
        self.assertEqual(adapter.call_counts["v2"], 4)

        # Checkpoint files verification
        self.assertTrue(csv_path.exists())
        self.assertTrue(progress_path.exists())
        self.assertFalse(json_path.exists(), "Summary JSON must NOT be created during partial run")
        self.assertFalse(report_path.exists(), "Summary Report must NOT be created during partial run")

        # Inspect CSV lines (1 header + 4 rows = 5 lines)
        with open(csv_path, "r", encoding="utf-8") as f:
            csv_lines = [l.strip() for l in f if l.strip()]
        self.assertEqual(len(csv_lines), 5, f"Expected 5 CSV lines (1 header + 4 rows), got {len(csv_lines)}")

        # Inspect Progress JSON
        with open(progress_path, "r", encoding="utf-8") as f:
            prog_data = json.load(f)
        self.assertEqual(prog_data["completed_count"], 4)
        self.assertEqual(prog_data["total_images"], 8)
        self.assertEqual(prog_data["status"], "INTERRUPTED")
        self.assertEqual(len(prog_data["completed_filenames"]), 4)

        # ----------------------------------------------------
        # Phase 2: Resume Evaluation to Completion
        # ----------------------------------------------------
        session_2 = requests.Session()
        session_2.mount("http://mock-backend:8000", adapter)

        res_2 = run_automated_evaluation(
            backend_url=backend_url,
            dataset_dir=self.dataset_dir,
            output_dir=self.output_dir,
            resume=True,
            limit=None,
            checkpoint_interval=2,
            session=session_2,
            mock_model_status=self.mock_model_status,
            interrupt_after=None
        )

        self.assertEqual(res_2["total_images"], 8)
        self.assertEqual(res_2["completed_count"], 8)
        self.assertTrue(res_2["is_complete"])

        # Crucial Idempotency Verification:
        # Total calls should be exactly 8 (4 from phase 1 + 4 from phase 2).
        # Images 1-4 must NOT have been re-requested!
        self.assertEqual(adapter.call_counts["v1"], 8, f"Expected exactly 8 V1 calls, got {adapter.call_counts['v1']}")
        self.assertEqual(adapter.call_counts["v2"], 8, f"Expected exactly 8 V2 calls, got {adapter.call_counts['v2']}")

        # Verify final CSV
        with open(csv_path, "r", encoding="utf-8") as f:
            final_csv_lines = [l.strip() for l in f if l.strip()]
        self.assertEqual(len(final_csv_lines), 9, f"Expected 9 CSV lines (1 header + 8 rows), got {len(final_csv_lines)}")

        # Verify No Duplicates in CSV
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = list(csv.DictReader(f))
        filenames = [r["filename"] for r in reader]
        self.assertEqual(len(filenames), 8)
        self.assertEqual(len(set(filenames)), 8, "Duplicate filenames found in CSV output!")

        # Verify Atomic Summary Files Generated
        self.assertTrue(json_path.exists(), "Final summary JSON was not created")
        self.assertTrue(report_path.exists(), "Final summary report was not created")

        with open(json_path, "r", encoding="utf-8") as f:
            final_json = json.load(f)
        self.assertEqual(final_json["metadata"]["total_images"], 8)
        self.assertEqual(final_json["metadata"]["successful_requests"], 8)
        self.assertEqual(len(final_json["records"]), 8)

        # Verify Progress File Status
        with open(progress_path, "r", encoding="utf-8") as f:
            final_prog = json.load(f)
        self.assertEqual(final_prog["status"], "COMPLETE")
        self.assertEqual(final_prog["completed_count"], 8)
        self.assertEqual(len(final_prog["completed_filenames"]), 8)

    def test_stale_failure_rows_cleaned_and_retried(self):
        """
        Tests that if stale failed rows exist in CSV (e.g. from previous network timeout),
        the runner sanitizes the CSV on resume, retries the failed images, and produces
        a clean 8-image dataset without stale failure rows.
        """
        backend_url = "http://mock-backend:8000"
        adapter = MockBackendAdapter()

        csv_path = self.output_dir / "automated_v1_v2_results.csv"

        # Pre-seed CSV with 2 stale failed rows
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
            writer.writeheader()
            writer.writerow({
                "filename": "test_glioma_01.png",
                "rel_path": "glioma/test_glioma_01.png",
                "ground_truth": "glioma",
                "v1_status": 0, "v1_latency_ms": 30000.0, "v1_prediction": "", "v1_confidence": 0.0,
                "v1_prob_glioma": 0.0, "v1_prob_meningioma": 0.0, "v1_prob_notumor": 0.0, "v1_prob_pituitary": 0.0,
                "v2_status": 0, "v2_latency_ms": 30000.0, "v2_prediction": "", "v2_confidence": 0.0,
                "v2_prob_glioma": 0.0, "v2_prob_meningioma": 0.0, "v2_prob_notumor": 0.0, "v2_prob_pituitary": 0.0,
                "v2_lesion_detected": False, "v2_lesion_mask_pixels": 0, "v2_lesion_area_pct": 0.0,
                "v2_entropy": 0.0, "v2_margin": 0.0, "v2_reliability": "", "v2_domain_shift": False,
                "v2_mean_intensity": 0.0, "v2_std_intensity": 0.0, "total_latency_ms": 60000.0,
                "success": False
            })

        session = requests.Session()
        session.mount("http://mock-backend:8000", adapter)

        res = run_automated_evaluation(
            backend_url=backend_url,
            dataset_dir=self.dataset_dir,
            output_dir=self.output_dir,
            resume=True,
            limit=None,
            checkpoint_interval=2,
            session=session,
            mock_model_status=self.mock_model_status
        )

        self.assertEqual(res["total_images"], 8)
        self.assertEqual(res["completed_count"], 8)
        self.assertTrue(res["is_complete"])

        # Check that CSV has exactly 1 header + 8 data rows (all successful, no stale failed rows)
        with open(csv_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 8)
        for r in rows:
            self.assertEqual(r["success"].lower(), "true")
            self.assertEqual(r["v1_status"], "200")
            self.assertEqual(r["v2_status"], "200")
            self.assertTrue(bool(r["v1_prediction"]))
            self.assertTrue(bool(r["v2_prediction"]))

if __name__ == "__main__":
    unittest.main()
