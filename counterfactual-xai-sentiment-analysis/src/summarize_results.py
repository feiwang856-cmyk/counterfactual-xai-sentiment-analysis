from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results_csv", type=Path)
    parser.add_argument("--output-json", type=Path, default=Path("artifacts/summary.json"))
    args = parser.parse_args()

    df = pd.read_csv(args.results_csv)
    summary = {
        "pairs": int(len(df)),
        "sentiment_flip_rate": float(df["sentiment_flipped"].mean()),
        "mean_original_confidence": float(df["original_confidence"].mean()),
        "mean_counterfactual_confidence": float(df["counterfactual_confidence"].mean()),
        "lime_modified_term_detection": float(df["lime_modified_term_detected"].mean()),
        "occlusion_modified_term_detection": float(df["occlusion_modified_term_detected"].mean()),
        "method_detection_agreement": float(
            (df["lime_modified_term_detected"] == df["occlusion_modified_term_detected"]).mean()
        ),
        "mean_lime_internal_overlap": float(df["lime_internal_overlap"].mean()),
        "mean_occlusion_internal_overlap": float(df["occlusion_internal_overlap"].mean()),
        "mean_cross_method_original_overlap": float(df["cross_method_original_overlap"].mean()),
        "mean_lime_seconds_per_pair": float(df["lime_seconds"].mean()),
        "mean_occlusion_seconds_per_pair": float(df["occlusion_seconds"].mean()),
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
