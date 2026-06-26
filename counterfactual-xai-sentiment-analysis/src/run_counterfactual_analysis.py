from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from lime_explainer import LimeSentimentExplainer
from metrics import jaccard_overlap, modified_term_detected
from occlusion_explainer import MaskOcclusionExplainer
from predictor import SentimentPredictor


REQUIRED_COLUMNS = {
    "pair_id",
    "original_text",
    "counterfactual_text",
    "modified_original",
    "modified_counterfactual",
}


def tokens(result: dict) -> list[str]:
    return [item["token"] for item in result["top_tokens"]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--pairs-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, default=Path("artifacts/counterfactual_results.csv"))
    parser.add_argument("--lime-samples", type=int, default=1000)
    parser.add_argument("--lime-top-k", type=int, default=5)
    parser.add_argument("--occlusion-top-k", type=int, default=3)
    args = parser.parse_args()

    pairs = pd.read_csv(args.pairs_csv)
    missing = REQUIRED_COLUMNS - set(pairs.columns)
    if missing:
        raise ValueError(f"Missing counterfactual columns: {sorted(missing)}")

    predictor = SentimentPredictor(args.model_dir)
    lime = LimeSentimentExplainer(predictor)
    occlusion = MaskOcclusionExplainer(predictor)

    rows = []
    for row in pairs.itertuples(index=False):
        original_lime = lime.explain(row.original_text, args.lime_samples, args.lime_top_k)
        counterfactual_lime = lime.explain(
            row.counterfactual_text, args.lime_samples, args.lime_top_k
        )
        original_occ = occlusion.explain(row.original_text, args.occlusion_top_k)
        counterfactual_occ = occlusion.explain(row.counterfactual_text, args.occlusion_top_k)

        lime_original_tokens = tokens(original_lime)
        lime_counterfactual_tokens = tokens(counterfactual_lime)
        occ_original_tokens = tokens(original_occ)
        occ_counterfactual_tokens = tokens(counterfactual_occ)

        rows.append({
            "pair_id": row.pair_id,
            "original_prediction": original_lime["predicted_class"],
            "counterfactual_prediction": counterfactual_lime["predicted_class"],
            "sentiment_flipped": original_lime["predicted_class"] != counterfactual_lime["predicted_class"],
            "original_confidence": original_lime["confidence"],
            "counterfactual_confidence": counterfactual_lime["confidence"],
            "confidence_change": counterfactual_lime["confidence"] - original_lime["confidence"],
            "lime_original_tokens": json.dumps(lime_original_tokens),
            "lime_counterfactual_tokens": json.dumps(lime_counterfactual_tokens),
            "occlusion_original_tokens": json.dumps(occ_original_tokens),
            "occlusion_counterfactual_tokens": json.dumps(occ_counterfactual_tokens),
            "lime_internal_overlap": jaccard_overlap(
                lime_original_tokens, lime_counterfactual_tokens
            ),
            "occlusion_internal_overlap": jaccard_overlap(
                occ_original_tokens, occ_counterfactual_tokens
            ),
            "cross_method_original_overlap": jaccard_overlap(
                lime_original_tokens, occ_original_tokens
            ),
            "lime_modified_term_detected": modified_term_detected(
                lime_original_tokens + lime_counterfactual_tokens,
                row.modified_original,
                row.modified_counterfactual,
            ),
            "occlusion_modified_term_detected": modified_term_detected(
                occ_original_tokens + occ_counterfactual_tokens,
                row.modified_original,
                row.modified_counterfactual,
            ),
            "lime_seconds": original_lime["elapsed_seconds"] + counterfactual_lime["elapsed_seconds"],
            "occlusion_seconds": original_occ["elapsed_seconds"] + counterfactual_occ["elapsed_seconds"],
        })

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_csv, index=False)
    print(f"Wrote {len(rows)} pair-level results to {args.output_csv}")


if __name__ == "__main__":
    main()
