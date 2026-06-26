from __future__ import annotations

from time import perf_counter

from lime.lime_text import LimeTextExplainer


class LimeSentimentExplainer:
    def __init__(
        self,
        predictor,
        class_names=("negative", "neutral", "positive"),
        random_state: int = 42,
    ):
        self.predictor = predictor
        self.explainer = LimeTextExplainer(
            class_names=list(class_names),
            bow=False,
            random_state=random_state,
            distance_metric="cosine",
        )

    def explain(self, text: str, num_samples: int = 1000, top_k: int = 5) -> dict:
        start = perf_counter()
        label_id, confidence = self.predictor.predict_label(text)
        explanation = self.explainer.explain_instance(
            text,
            self.predictor.predict_proba,
            labels=[label_id],
            num_features=top_k,
            num_samples=num_samples,
        )
        features = explanation.as_list(label=label_id)
        return {
            "predicted_class": label_id,
            "confidence": confidence,
            "top_tokens": [
                {"token": token, "score": float(score)}
                for token, score in features
            ],
            "elapsed_seconds": perf_counter() - start,
        }
