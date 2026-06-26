from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch


@dataclass
class TokenAttribution:
    token: str
    token_id: int
    position: int
    score: float


class MaskOcclusionExplainer:
    """Token occlusion attribution using the model's mask token.

    This reconstructs the method described in the report. It is an
    occlusion-based attribution method, not the standard SHAP library.
    """

    def __init__(self, predictor):
        self.predictor = predictor
        self.tokenizer = predictor.tokenizer
        self.model = predictor.model
        self.device = predictor.device
        if self.tokenizer.mask_token_id is None:
            raise ValueError("The tokenizer does not define a mask token.")

    @torch.inference_mode()
    def explain(self, text: str, top_k: int = 3) -> dict:
        start = perf_counter()
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.predictor.max_length,
            return_tensors="pt",
        ).to(self.device)

        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        base_logits = self.model(**encoded).logits
        base_probs = torch.softmax(base_logits, dim=-1)[0]
        predicted_class = int(base_probs.argmax().item())

        special_ids = set(self.tokenizer.all_special_ids)
        candidates = [
            position
            for position, token_id in enumerate(input_ids[0].tolist())
            if token_id not in special_ids
        ]

        attributions = []
        for position in candidates:
            masked_ids = input_ids.clone()
            original_id = int(masked_ids[0, position].item())
            masked_ids[0, position] = self.tokenizer.mask_token_id
            masked_logits = self.model(
                input_ids=masked_ids,
                attention_mask=attention_mask,
            ).logits
            masked_probs = torch.softmax(masked_logits, dim=-1)[0]
            score = float((base_probs[predicted_class] - masked_probs[predicted_class]).item())
            token = self.tokenizer.convert_ids_to_tokens(original_id)
            attributions.append(
                TokenAttribution(token, original_id, position, score)
            )

        ranked = sorted(attributions, key=lambda item: abs(item.score), reverse=True)
        return {
            "predicted_class": predicted_class,
            "confidence": float(base_probs[predicted_class].item()),
            "top_tokens": [
                {"token": item.token, "score": item.score, "position": item.position}
                for item in ranked[:top_k]
            ],
            "elapsed_seconds": perf_counter() - start,
        }
