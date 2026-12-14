"""Semantic routing stage: embed examples once, match by cosine similarity.

Bring any embedder: a callable list[str] -> list[list[float]]. That can be
a local model (bge, sentence-transformers), an API, or a fake in tests --
the framework never imports a provider SDK.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

from ...models import Candidate, RecognitionRequest
from ...taxonomy import Taxonomy
from ..base import StageResult

EmbedFn = Callable[[list[str]], list[list[float]]]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class EmbeddingRecognizer:
    name = "embedding"

    def __init__(self, embed: EmbedFn, top_k: int = 5):
        self._embed = embed
        self.top_k = top_k
        self._index: list[tuple[str, str, list[float]]] = []  # intent, text, vec
        self._indexed_for: Optional[int] = None  # id(taxonomy) cache key

    def _build_index(self, taxonomy: Taxonomy) -> None:
        texts: list[str] = []
        owners: list[tuple[str, str]] = []
        for spec in taxonomy.all():
            seeds = spec.examples or ([spec.description] if spec.description else [])
            for seed in seeds:
                owners.append((spec.name, seed))
                texts.append(seed)
        vectors = self._embed(texts) if texts else []
        self._index = [(name, text, vec) for (name, text), vec in zip(owners, vectors)]
        self._indexed_for = id(taxonomy)

    def recognize(self, request: RecognitionRequest, taxonomy: Taxonomy) -> StageResult:
        if self._indexed_for != id(taxonomy):
            self._build_index(taxonomy)
        if not self._index:
            return StageResult()

        query_vec = self._embed([request.text])[0]
        best_per_intent: dict[str, Candidate] = {}
        for intent, seed, vec in self._index:
            score = _cosine(query_vec, vec)
            # Raw cosine as a 0..1 ranking score. NOTE: this is not a
            # calibrated probability -- the same cosine means different
            # things for different embedders. Calibrate thresholds on your
            # own labeled set (see evaluation module).
            confidence = max(0.0, min(1.0, score))
            current = best_per_intent.get(intent)
            if current is None or confidence > current.confidence:
                best_per_intent[intent] = Candidate(
                    intent, round(confidence, 4), self.name, f"nearest: {seed}"
                )

        candidates = sorted(
            best_per_intent.values(), key=lambda c: c.confidence, reverse=True
        )[: self.top_k]
        return StageResult(candidates=candidates)
