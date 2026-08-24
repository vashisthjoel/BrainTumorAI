"""
CLI Demo for BrainTumorAI v2 Multimodal Inference, Safety Screening & Knowledge Retrieval.

Usage:
  python -m brain_tumor_ai_v2.inference.demo path/to/mri_image.jpg
  python -m brain_tumor_ai_v2.inference.demo path/to/mri_image.jpg --sequence T1-CE
  python -m brain_tumor_ai_v2.inference.demo path/to/mri_image.jpg --json
"""

import argparse
import json
import sys
import os
import numpy as np

# Ensure package roots are in sys.path
script_dir = os.path.dirname(os.path.abspath(__file__))
pkg_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
if pkg_root not in sys.path:
    sys.path.insert(0, pkg_root)

from brain_tumor_ai_v2.inference.pipeline import BrainTumorInferencePipeline


def format_demo_output(image_path: str, result: dict):
    """Format full multimodal diagnostic output including safety metrics into clear terminal display."""
    print("\n" + "=" * 80)
    print(" BRAINTUMORAI v2 MULTIMODAL DIAGNOSTIC & KNOWLEDGE INFERENCE SUITE")
    print("=" * 80)
    print(f"Input Image: {image_path}")
    print(f"Model: {result['model_info']['checkpoint']} | Compute Device: {result['model_info']['device']}")
    print("-" * 80)

    # 1. Prediction & Confidence
    pred = result["prediction"]
    conf = result["confidence"] * 100.0
    print(f"\n[1] PREDICTION: >>> {pred.upper()} <<< (Confidence: {conf:.2f}%)")

    # 2. Class Probabilities
    print("\n[2] CLASS PROBABILITIES:")
    print("-" * 40)
    for cls_name, prob in result["probabilities"].items():
        bar_len = int(prob * 30)
        bar = "#" * bar_len + "-" * (30 - bar_len)
        print(f"  {cls_name.capitalize():<12} : {prob * 100:>6.2f}%  [{bar}]")

    # 3. Uncertainty & Statistical Analysis
    pa = result.get("probability_analysis", {})
    print("\n[3] STATISTICAL UNCERTAINTY ANALYSIS:")
    print("-" * 80)
    print(f"  Uncertainty Status   : [{result.get('uncertainty_status', 'UNKNOWN')}]")
    print(f"  Probability Margin   : {pa.get('probability_margin', 0.0):.4f} (Top-1 vs Top-2 gap)")
    print(f"  Shannon Entropy      : {pa.get('entropy', 0.0):.4f} (Normalized: {pa.get('normalized_entropy', 0.0):.4f})")
    if pa.get("flags"):
        print(f"  Uncertainty Flags    : {', '.join(pa['flags'])}")
    else:
        print("  Uncertainty Flags    : None (Clear class separation)")
    print(f"  Disclaimer           : {pa.get('disclaimer', '')}")

    # 4. Domain Shift & OOD Signal
    ood = result.get("ood_analysis", {})
    metrics = ood.get("metrics", {})
    print("\n[4] DOMAIN SHIFT / OUT-OF-DISTRIBUTION (OOD) SCREENING:")
    print("-" * 80)
    print(f"  Domain Shift Status  : [{result.get('domain_shift_status', 'UNKNOWN')}]")
    if metrics:
        res_str = f"{metrics.get('resolution', (0,0))[0]}x{metrics.get('resolution', (0,0))[1]}"
        print(f"  Resolution & Aspect  : {res_str} (Aspect Ratio: {metrics.get('aspect_ratio', 0.0):.2f})")
        print(f"  Luminance Mean / Std : Mean: {metrics.get('pixel_mean', 0.0):.1f} | Std: {metrics.get('pixel_std', 0.0):.1f}")
        print(f"  Background Ratio     : {metrics.get('background_ratio', 0.0) * 100:.1f}% background margin")
    if ood.get("flags"):
        print(f"  Anomaly Flags        : {', '.join(ood['flags'])}")
    else:
        print("  Anomaly Flags        : None (Image intensity & geometry match MRI standards)")
    print(f"  Disclaimer           : {ood.get('disclaimer', '')}")

    # 5. Grad-CAM Visual Attention
    print("\n[5] GRAD-CAM VISUAL ATTENTION MAP:")
    print("-" * 80)
    if result.get("gradcam_path"):
        print(f"  Grad-CAM Artifact    : {result['gradcam_path']}")
        print(f"  Status               : Visual heatmap and overlay generated and saved.")
    else:
        print("  Grad-CAM Artifact    : Not generated or skipped.")

    # 6. Top Medical Knowledge
    print("\n[6] TOP MEDICAL KNOWLEDGE (Retrieved from Authoritative Guidelines):")
    print("-" * 80)
    for i, ks in enumerate(result["medical_context"], 1):
        print(f"\n  {i}. CONCEPT: {ks['concept'].upper()}")
        print(f"     Evidence Type: {ks.get('evidence_type') or 'N/A'} (Year: {ks.get('publication_year') or 'N/A'})")
        print(f"     Core Statement: {ks['statement']}")
        if ks.get("key_features", {}).get("t1_ce"):
            print(f"     T1-CE Pattern: {ks['key_features']['t1_ce']}")
        if ks.get("key_features", {}).get("flair"):
            print(f"     FLAIR / Edema: {ks['key_features']['flair']}")
        if ks.get("key_features", {}).get("treatment"):
            print(f"     Treatment Standard: {ks['key_features']['treatment']}")
        print(f"     Source Provenance: [{ks.get('source_id')}] - {ks.get('citation')}")
        if ks.get("url"):
            print(f"     Direct Link: {ks['url']}")

    # 7. Top Research Papers
    print("\n[7] TOP RESEARCH PAPERS (Peer-Reviewed Literature):")
    print("-" * 80)
    for i, pr in enumerate(result["research_papers"], 1):
        authors_short = pr["authors"][0] if pr.get("authors") else "Unknown"
        if pr.get("authors") and len(pr["authors"]) > 1:
            authors_short += " et al."
        print(f"\n  {i}. [{pr.get('paper_id')}] {pr.get('title')}")
        print(f"     Authors: {authors_short} ({pr.get('year') or 'N/A'}) | Venue: {pr.get('journal') or 'N/A'}")
        if pr.get("key_findings"):
            first_f = pr["key_findings"][0] if isinstance(pr["key_findings"], list) else pr["key_findings"]
            print(f"     Key Takeaway: {first_f}")
        if pr.get("doi"):
            print(f"     DOI: {pr['doi']}")
        if pr.get("url"):
            print(f"     Article URL: {pr['url']}")
        print(f"     Bibliographic Citation: {pr.get('citation')}")

    # 8. Authoritative Sources
    print("\n[8] AUTHORITATIVE SOURCES (Institutions & Consensus Bodies):")
    print("-" * 80)
    for i, src in enumerate(result["sources"], 1):
        print(f"  {i}. [{src['source_id']}] {src['organization']} - {src['title']}")
        print(f"     Classification: {src['source_type']} | Authority Level: {src.get('authority_level') or 'Standard'}")
        if src.get("url"):
            print(f"     Portal URL: {src['url']}")

    # 9. Limitations
    print("\n[9] CLINICAL & RADIOLOGICAL LIMITATIONS:")
    print("-" * 80)
    for i, lim in enumerate(result["limitations"], 1):
        print(f"  * {lim}")

    print("\n" + "=" * 80 + "\n")


def main():
    parser = argparse.ArgumentParser(description="BrainTumorAI v2 Multimodal Inference & Safety Demo")
    parser.add_argument("image_path", type=str, help="Path to input brain MRI image")
    parser.add_argument("--sequence", type=str, default=None, help="MRI Sequence (e.g. T1, T1-CE, T2, FLAIR)")
    parser.add_argument("--modality", type=str, default="MRI", help="Modality (default: MRI)")
    parser.add_argument("--no_gradcam", action="store_true", help="Disable Grad-CAM heatmap generation")
    parser.add_argument("--json", action="store_true", help="Print response as formatted JSON")

    args = parser.parse_args()

    if not os.path.exists(args.image_path):
        print(f"[ERROR] Specified image path does not exist: {args.image_path}", file=sys.stderr)
        sys.exit(1)

    pipeline = BrainTumorInferencePipeline()
    result = pipeline.analyze(
        image_input=args.image_path,
        modality=args.modality,
        sequence=args.sequence,
        generate_gradcam=not args.no_gradcam,
    )

    if args.json:
        # Convert any non-serializable objects (like numpy types)
        def _json_serial(obj):
            if isinstance(obj, (np.integer, int)):
                return int(obj)
            elif isinstance(obj, (np.floating, float)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return str(obj)

        print(json.dumps(result, indent=2, default=_json_serial))
    else:
        format_demo_output(args.image_path, result)


if __name__ == "__main__":
    main()
