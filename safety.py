"""
Safety, Uncertainty, and Domain-Shift Analysis Layer for BrainTumorAI v2.
Performs statistical probability analysis (entropy, margins) and heuristic out-of-distribution (OOD) checks.
DISCLAIMER: These metrics are statistical and heuristic indicators, not clinically validated diagnostic tests.
"""

import math
import os
from typing import Dict, Any, List, Union, Tuple, Optional
import numpy as np
from PIL import Image
import cv2


class ProbabilityAnalyzer:
    """Evaluates prediction uncertainty through probability distribution metrics (entropy, margins, top-k gaps)."""

    def __init__(
        self,
        high_conf_threshold: float = 0.70,
        uncertain_threshold: float = 0.50,
        margin_threshold_high: float = 0.35,
        margin_threshold_low: float = 0.15,
        entropy_threshold_high: float = 0.75,
        entropy_threshold_low: float = 0.55,
    ):
        self.high_conf_threshold = high_conf_threshold
        self.uncertain_threshold = uncertain_threshold
        self.margin_threshold_high = margin_threshold_high
        self.margin_threshold_low = margin_threshold_low
        self.entropy_threshold_high = entropy_threshold_high
        self.entropy_threshold_low = entropy_threshold_low

    def analyze(self, probabilities: Dict[str, float]) -> Dict[str, Any]:
        """Analyzes a 4-class probability distribution.

        Returns:
        {
          "top1_class": "glioma",
          "top1_probability": 0.85,
          "top2_class": "meningioma",
          "top2_probability": 0.10,
          "probability_margin": 0.75,
          "entropy": 0.45,
          "normalized_entropy": 0.32,
          "uncertainty_status": "HIGH_CONFIDENCE_STATISTICAL" | "LOW_CONFIDENCE_STATISTICAL" | "UNCERTAIN_STATISTICAL",
          "flags": [...],
          "disclaimer": "..."
        }
        """
        if not probabilities:
            return {
                "top1_class": None,
                "top1_probability": 0.0,
                "top2_class": None,
                "top2_probability": 0.0,
                "probability_margin": 0.0,
                "entropy": 0.0,
                "normalized_entropy": 0.0,
                "uncertainty_status": "UNCERTAIN_STATISTICAL",
                "flags": ["EMPTY_PROBABILITIES"],
                "disclaimer": "Statistical probability analysis only. Not a clinically validated diagnostic metric."
            }

        # Sort classes by descending probability
        sorted_probs: List[Tuple[str, float]] = sorted(
            probabilities.items(), key=lambda item: item[1], reverse=True
        )

        top1_cls, top1_prob = sorted_probs[0]
        top2_cls, top2_prob = sorted_probs[1] if len(sorted_probs) > 1 else ("none", 0.0)
        margin = top1_prob - top2_prob

        # Shannon Entropy H(P) = -sum(p_i * ln(p_i))
        num_classes = len(probabilities)
        entropy = 0.0
        for _, p in sorted_probs:
            if p > 1e-12:
                entropy -= p * math.log(p)

        # Max entropy for N classes is ln(N)
        max_entropy = math.log(num_classes) if num_classes > 1 else 1.0
        normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0.0

        flags: List[str] = []
        if top1_prob < self.uncertain_threshold:
            flags.append("LOW_TOP1_CONFIDENCE")
        if margin < self.margin_threshold_low:
            flags.append("NARROW_TOP1_TOP2_MARGIN")
        if normalized_entropy > self.entropy_threshold_high:
            flags.append("HIGH_DISTRIBUTION_ENTROPY")

        # Determine statistical uncertainty label
        if (
            top1_prob >= self.high_conf_threshold
            and margin >= self.margin_threshold_high
            and normalized_entropy <= self.entropy_threshold_low
        ):
            status = "HIGH_CONFIDENCE_STATISTICAL"
        elif (
            top1_prob < self.uncertain_threshold
            or margin < self.margin_threshold_low
            or normalized_entropy > self.entropy_threshold_high
        ):
            status = "UNCERTAIN_STATISTICAL"
        else:
            status = "LOW_CONFIDENCE_STATISTICAL"

        return {
            "top1_class": top1_cls,
            "top1_probability": round(float(top1_prob), 4),
            "top2_class": top2_cls,
            "top2_probability": round(float(top2_prob), 4),
            "probability_margin": round(float(margin), 4),
            "entropy": round(float(entropy), 4),
            "normalized_entropy": round(float(normalized_entropy), 4),
            "uncertainty_status": status,
            "flags": flags,
            "disclaimer": "Statistical probability analysis only. Not a clinically validated diagnostic metric."
        }


class DomainShiftDetector:
    """Evaluates low-level image intensity, resolution, and geometry statistics to detect possible domain shift or OOD input."""

    def __init__(
        self,
        min_aspect_ratio: float = 0.5,
        max_aspect_ratio: float = 2.0,
        min_std: float = 10.0,
        min_dynamic_range: float = 30.0,
        min_mean: float = 10.0,
        max_mean: float = 225.0,
        min_bg_ratio: float = 0.02,
        max_bg_ratio: float = 0.95,
    ):
        self.min_aspect_ratio = min_aspect_ratio
        self.max_aspect_ratio = max_aspect_ratio
        self.min_std = min_std
        self.min_dynamic_range = min_dynamic_range
        self.min_mean = min_mean
        self.max_mean = max_mean
        self.min_bg_ratio = min_bg_ratio
        self.max_bg_ratio = max_bg_ratio

    def _load_image_array(self, image_input: Union[str, np.ndarray, Image.Image]) -> Tuple[Optional[np.ndarray], Tuple[int, int]]:
        """Extract raw image array and original (width, height) resolution."""
        try:
            if isinstance(image_input, str):
                if not os.path.exists(image_input):
                    return None, (0, 0)
                pil_img = Image.open(image_input)
                orig_size = pil_img.size  # (width, height)
                img_arr = np.array(pil_img.convert("L"), dtype=np.float32)
                return img_arr, orig_size
            elif isinstance(image_input, Image.Image):
                orig_size = image_input.size
                img_arr = np.array(image_input.convert("L"), dtype=np.float32)
                return img_arr, orig_size
            elif isinstance(image_input, np.ndarray):
                h, w = image_input.shape[:2]
                orig_size = (w, h)
                if image_input.ndim == 3:
                    img_arr = cv2.cvtColor(image_input.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
                else:
                    img_arr = image_input.astype(np.float32)
                return img_arr, orig_size
            else:
                pil_img = Image.open(image_input).convert("L")
                return np.array(pil_img, dtype=np.float32), pil_img.size
        except Exception:
            return None, (0, 0)

    def detect(self, image_input: Union[str, np.ndarray, Image.Image]) -> Dict[str, Any]:
        """Calculates image geometry, luminance, and contrast statistics to flag domain shift.

        Returns:
        {
          "domain_shift_status": "IN_DISTRIBUTION_LIKE" | "POSSIBLE_DOMAIN_SHIFT" | "UNKNOWN",
          "metrics": {
              "resolution": (w, h),
              "aspect_ratio": 1.0,
              "pixel_mean": 65.2,
              "pixel_std": 42.1,
              "pixel_min": 0.0,
              "pixel_max": 255.0,
              "dynamic_range": 255.0,
              "background_ratio": 0.35,
              "saturation_ratio": 0.01
          },
          "flags": [...],
          "disclaimer": "..."
        }
        """
        img_arr, (w, h) = self._load_image_array(image_input)

        if img_arr is None or w == 0 or h == 0:
            return {
                "domain_shift_status": "UNKNOWN",
                "metrics": {},
                "flags": ["FAILED_TO_LOAD_IMAGE"],
                "disclaimer": "Heuristic domain-shift indicator. Not a clinically validated OOD detector."
            }

        aspect_ratio = float(w) / float(h)
        pixel_mean = float(np.mean(img_arr))
        pixel_std = float(np.std(img_arr))
        pixel_min = float(np.min(img_arr))
        pixel_max = float(np.max(img_arr))
        dynamic_range = pixel_max - pixel_min

        total_pixels = float(img_arr.size)
        # Background pixels (air margin surrounding skull in brain MRI, typically intensity < 15)
        bg_pixels = float(np.sum(img_arr < 15.0))
        bg_ratio = bg_pixels / total_pixels if total_pixels > 0 else 0.0

        # Saturation pixels (clipping / overexposure, intensity > 250)
        sat_pixels = float(np.sum(img_arr > 250.0))
        sat_ratio = sat_pixels / total_pixels if total_pixels > 0 else 0.0

        flags: List[str] = []
        if aspect_ratio < self.min_aspect_ratio or aspect_ratio > self.max_aspect_ratio:
            flags.append(f"EXTREME_ASPECT_RATIO ({aspect_ratio:.2f})")
        if pixel_std < self.min_std or dynamic_range < self.min_dynamic_range:
            flags.append("LOW_CONTRAST_OR_BLANK_IMAGE")
        if pixel_mean < self.min_mean:
            flags.append("EXTREMELY_DARK_IMAGE")
        if pixel_mean > self.max_mean:
            flags.append("OVEREXPOSED_BRIGHT_IMAGE")
        if bg_ratio < self.min_bg_ratio:
            flags.append("MISSING_SKULL_BACKGROUND_MARGIN")
        if bg_ratio > self.max_bg_ratio:
            flags.append("OVERLY_EMPTY_BACKGROUND")
        if sat_ratio > 0.35:
            flags.append("HIGH_PIXEL_SATURATION")

        status = "POSSIBLE_DOMAIN_SHIFT" if len(flags) > 0 else "IN_DISTRIBUTION_LIKE"

        return {
            "domain_shift_status": status,
            "metrics": {
                "resolution": (w, h),
                "aspect_ratio": round(aspect_ratio, 3),
                "pixel_mean": round(pixel_mean, 2),
                "pixel_std": round(pixel_std, 2),
                "pixel_min": round(pixel_min, 2),
                "pixel_max": round(pixel_max, 2),
                "dynamic_range": round(dynamic_range, 2),
                "background_ratio": round(bg_ratio, 3),
                "saturation_ratio": round(sat_ratio, 3),
            },
            "flags": flags,
            "disclaimer": "Heuristic domain-shift indicator. Not a clinically validated OOD detector."
        }
