from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def profile(path: Path, split: str) -> tuple[dict, list[dict]]:
    df = pd.read_csv(path)
    required = {"textID", "text", "sentiment"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")

    lengths = df["text"].fillna("").astype(str).str.len()
    overview = {
        "split": split,
        "rows": len(df),
        "missing_text": int(df["text"].isna().sum()),
        "duplicate_texts": int(df.duplicated(subset=["text"]).sum()),
        "mean_text_length_chars": float(lengths.mean()),
        "median_text_length_chars": float(lengths.median()),
        "max_text_length_chars": int(lengths.max()),
    }

    counts = df["sentiment"].value_counts().sort_index()
    labels = [
        {
            "split": split,
            "sentiment": label,
            "count": int(count),
            "percentage": float(count / len(df)),
        }
        for label, count in counts.items()
    ]
    return overview, labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--test-csv", type=Path, default=Path("data/raw/test.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/data_profile"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    profiles, labels = [], []
    for split, path in [("train", args.train_csv), ("test", args.test_csv)]:
        overview, split_labels = profile(path, split)
        profiles.append(overview)
        labels.extend(split_labels)

    pd.DataFrame(profiles).to_csv(args.output_dir / "dataset_profile.csv", index=False)
    pd.DataFrame(labels).to_csv(args.output_dir / "label_distribution.csv", index=False)
    print(f"Wrote profiles to {args.output_dir}")


if __name__ == "__main__":
    main()
