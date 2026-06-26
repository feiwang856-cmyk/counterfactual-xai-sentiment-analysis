from __future__ import annotations

import re
from collections.abc import Iterable


def normalize_token(token: str) -> str:
    token = token.replace("▁", "").replace("Ġ", "").strip().lower()
    token = re.sub(r"^[^\w]+|[^\w]+$", "", token)
    return token


def normalized_feature_set(tokens: Iterable[str]) -> set[str]:
    normalized = {normalize_token(token) for token in tokens}
    return {token for token in normalized if token}


def jaccard_overlap(tokens_a: Iterable[str], tokens_b: Iterable[str]) -> float:
    a = normalized_feature_set(tokens_a)
    b = normalized_feature_set(tokens_b)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def modified_term_detected(
    top_tokens: Iterable[str],
    original_term: str,
    counterfactual_term: str,
) -> bool:
    features = normalized_feature_set(top_tokens)
    targets = normalized_feature_set([original_term, counterfactual_term])
    return bool(features & targets)
