from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class SentimentPredictor:
    def __init__(self, model_dir: str | Path, max_length: int = 128):
        self.model_dir = str(model_dir)
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
        self.model.eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    @torch.inference_mode()
    def predict_proba(self, texts: Iterable[str]) -> np.ndarray:
        texts = list(texts)
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        logits = self.model(**encoded).logits
        return torch.softmax(logits, dim=-1).cpu().numpy()

    def predict_label(self, text: str) -> tuple[int, float]:
        probabilities = self.predict_proba([text])[0]
        label_id = int(np.argmax(probabilities))
        return label_id, float(probabilities[label_id])
