"""Optional recognizer plugins -- NOT part of the v0.1 core.

Import explicitly, e.g.:

    from intentkit.recognizers.plugins import EmbeddingRecognizer

Embedding / decision-model / cascade backends live here until evaluation
data from a reference scenario shows the core (rule + LLM) is not enough
(DESIGN-v1 §4).
"""
from .bm25 import BM25Recognizer
from .cascade import CascadeRecognizer, Stage
from .decision import DecisionModelRecognizer, make_http_decision_client
from .embedding import EmbeddingRecognizer
from .fusion import FusionRecognizer
from .setfit import (
    SetFitRecognizer, WordPieceTokenizer, build_manifest,
    toolset_hash, write_artifact)

__all__ = [
    "BM25Recognizer",
    "CascadeRecognizer",
    "Stage",
    "DecisionModelRecognizer",
    "make_http_decision_client",
    "EmbeddingRecognizer",
    "FusionRecognizer",
    "SetFitRecognizer",
    "WordPieceTokenizer",
    "build_manifest",
    "toolset_hash",
    "write_artifact",
]
