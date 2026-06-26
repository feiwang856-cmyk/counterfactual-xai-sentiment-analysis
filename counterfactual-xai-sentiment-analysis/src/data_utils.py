from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split


LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {value: key for key, value in LABEL2ID.items()}


def load_sentiment_csv(path: str | Path, require_selected_text: bool = False) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)
    required = {"textID", "text", "sentiment"}
    if require_selected_text:
        required.add("selected_text")
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")

    df = df.dropna(subset=["text", "sentiment"]).copy()
    df["text"] = df["text"].astype(str)
    df["sentiment"] = df["sentiment"].astype(str).str.lower()

    unknown = sorted(set(df["sentiment"]) - set(LABEL2ID))
    if unknown:
        raise ValueError(f"Unknown sentiment labels: {unknown}")

    df["label"] = df["sentiment"].map(LABEL2ID)
    return df.reset_index(drop=True)


def stratified_split(
    df: pd.DataFrame,
    validation_size: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_df, validation_df = train_test_split(
        df,
        test_size=validation_size,
        random_state=seed,
        stratify=df["label"],
    )
    return train_df.reset_index(drop=True), validation_df.reset_index(drop=True)
