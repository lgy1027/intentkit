"""Step 2 coarse retrieval: embedding Top-K (Step B/C 定稿).

Bring any embedder: a callable list[str] -> list[list[float]]. That
can be a local model (bge-small-zh ONNX / sentence-transformers), an
API the caller chose, or a fake in tests -- the framework never
imports a provider SDK and the default package stays zero-dependency.
numpy is used opportunistically when the caller environment has it
(seed vectors as one L2-normalized contiguous float32 matrix, one
matmul per query); without numpy the same scores are computed by a
pure-Python loop, so online and offline (calibration) inference are
the same code path either way.

Contract (plugins/common.py): scope cropped to allowed_intents
before Top-K truncation; thresholds are this plugin's own (cosine
is not comparable to BM25/probability scores) and surface as the
three-state ``decision``; the index is keyed by seed-content
fingerprint and swapped atomically; per-call state never lands on
``self``.

Threshold defaults are the Step C bge-small-zh calibration point
(precision ~0.95档: direct >= 0.80, margin >= 0.05, direct share
29.9% on the synthetic calibration set; gray floor 0.70 --
lower scores still provide a bounded ranking for LLM review).
Other embedders MUST
recalibrate (examples/calibrate_step_b.py) -- cosine scales differ.
"""
from __future__ import annotations

import math
import threading
import weakref
from operator import mul
from typing import Callable, Optional

from ...models import Candidate, RecognitionRequest
from ...taxonomy import Taxonomy
from ..base import LOW_CONFIDENCE, StageResult
from .common import (
    clean_query, expand_answers, scoped_specs,
    seed_fingerprint, seed_texts, three_state)

# Bump when clean_query()/seed_texts() semantics change: part of
# the index fingerprint context.
TOKENIZER_VERSION = "embedding-seeds-v1"

EmbedFn = Callable[[list[str]], list[list[float]]]

try:  # optional acceleration only; never a hard dependency
    import numpy as _np
except Exception:  # pragma: no cover - exercised by absence
    _np = None


def _finite_vec(vec) -> tuple:
    """Fail-closed vector sanitation: any non-finite component
    makes the whole vector zero (score 0), never NaN-as-1.0."""
    try:
        out = tuple(float(v) for v in vec)
    except (TypeError, ValueError):
        return ()
    if not out or not all(math.isfinite(v) for v in out):
        return tuple(0.0 for _ in out)
    return out


def _normalized(vec) -> tuple:
    vec = _finite_vec(vec)
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0 or not math.isfinite(norm):
        return tuple(0.0 for _ in vec)
    return tuple(v / norm for v in vec)


class _Index:
    """Immutable seed index: parallel names/seeds plus either a
    contiguous float32 matrix (numpy present) or normalized tuples.
    Swapped as ONE reference so concurrent readers never tear."""

    __slots__ = ("names", "seeds", "matrix", "vectors", "complete")

    def __init__(self, pairs, by_text):
        self.complete = all(text in by_text for _, text in pairs)
        pairs = [pair for pair in pairs if pair[1] in by_text]
        vectors = [by_text[text] for _, text in pairs]
        self.names = tuple(name for name, _seed in pairs)
        self.seeds = tuple(seed for _name, seed in pairs)
        self.matrix = None
        self.vectors = None
        if _np is not None and vectors:
            self.matrix = _np.ascontiguousarray(vectors, dtype=_np.float32)
        else:
            self.vectors = tuple(vectors)

    def scores(self, query_vec, rows):
        """Cosine of the (normalized) query against seed rows."""
        if self.matrix is not None:
            q = _np.asarray(query_vec, dtype=_np.float32)
            if len(rows) == self.matrix.shape[0]:
                # Full scope (the common case): one matmul, no
                # fancy-index copy of the seed matrix.
                return (self.matrix @ q).tolist()
            return (self.matrix[rows] @ q).tolist()
        return [sum(map(mul, query_vec, self.vectors[i]))
                for i in rows]


class EmbeddingRecognizer:
    name = "embedding"

    def __init__(self, embed: EmbedFn, top_k: int = 8,
                 direct_threshold: float = 0.80,
                 gray_threshold: float = 0.70,
                 direct_margin: float = 0.05):
        self._embed = embed
        self.top_k = max(1, int(top_k))
        self.direct_threshold = direct_threshold
        self.gray_threshold = gray_threshold
        self.direct_margin = direct_margin
        # (fingerprint, _Index) -- replaced as ONE reference
        # assignment so concurrent readers always see a consistent
        # index, never a half-built one.
        self._index: Optional[tuple[str, _Index]] = None
        # 快照释放后索引随之释放。构建锁不阻塞已有快照的读取。
        self._indexes = weakref.WeakKeyDictionary()
        self._build_lock = threading.Lock()
        self._encoder = embed

    @property
    def bounded_top_k(self) -> int:
        """Low absolute cosine still yields an ordered retrieval shortlist."""
        return self.top_k

    def _context(self) -> tuple:
        # Embedder identity: swapping the embed function must
        # never serve vectors from the previous model.
        return ("embedding", TOKENIZER_VERSION, id(self._embed),
                self.top_k, self.direct_threshold,
                self.gray_threshold, self.direct_margin)

    def _index_for(self, taxonomy: Taxonomy, *, strict: bool = False) -> _Index:
        key = (taxonomy.version_counter, self._context())
        cached = self._indexes.get(taxonomy)
        if cached and cached[0] == key and (not strict or cached[1].complete):
            return cached[1]
        with self._build_lock:
            cached = self._indexes.get(taxonomy)
            if cached and cached[0] == key and (not strict or cached[1].complete):
                return cached[1]
            if self._encoder is not self._embed:
                self._indexes.clear()
                self._index = None
                self._encoder = self._embed
            index = self._build(taxonomy, strict)
            self._indexes[taxonomy] = (key, index)
            return index

    def prepare(self, taxonomy: Taxonomy) -> None:
        """发布前准备索引，不允许缺失或无效的工具向量。"""
        self._index_for(taxonomy, strict=True)

    def _build(self, taxonomy: Taxonomy, strict: bool) -> _Index:
        pairs: list[tuple[str, str]] = []
        for spec in taxonomy.all():
            for seed in seed_texts(spec):
                pairs.append((spec.name, seed))
        fingerprint = seed_fingerprint(pairs, self._context())
        current = self._index
        if current is not None and current[0] == fingerprint and current[1].complete:
            return current[1]
        # 复用已归一化的行。保留原始排列和重复文本对应的各个工具。
        wanted = dict.fromkeys(text for _, text in pairs)
        by_text = {}
        previous = [current[1]] if current else []
        previous.extend(index for _, index in self._indexes.values() if not current or index is not current[1])
        for old in previous:
            rows = old.matrix if old.matrix is not None else old.vectors
            for i, text in enumerate(old.seeds):
                if text in wanted and text not in by_text:
                    by_text[text] = rows[i]
            if len(by_text) == len(wanted):
                break
        missing = [text for text in wanted if text not in by_text]
        if missing:
            vectors = self._embed(missing)
            fresh = {text: row for text, vector in zip(missing, vectors, strict=True)
                     if any(row := _finite_vec(vector))}
            if _np is not None and fresh:
                mat = _np.asarray(list(fresh.values()), dtype=_np.float32)
                norms = _np.linalg.norm(mat, axis=1, keepdims=True)
                if not _np.all(_np.isfinite(norms) & (norms > 0)):
                    raise ValueError("invalid seed vector norm")
                by_text.update(zip(fresh, mat / norms, strict=True))
            else:
                by_text.update((text, _normalized(row)) for text, row in fresh.items())
        if len({len(v) for v in by_text.values()}) > 1:
            raise ValueError("inconsistent embedding dimensions")
        index = _Index(pairs, by_text)
        if strict and not index.complete:
            raise ValueError("invalid seed vectors")
        self._index = (fingerprint, index)  # atomic swap
        return index

    def recognize(self, request: RecognitionRequest,
                  taxonomy: Taxonomy) -> StageResult:
        index = self._index_for(taxonomy)
        allowed = {s.name for s in scoped_specs(request, taxonomy)}
        rows = [i for i, name in enumerate(index.names)
                if name in allowed]
        if not rows:
            return StageResult(decision=LOW_CONFIDENCE)
        # Colloquial denoise before embedding: filler
        # affixes carry no intent signal.
        query_vec = _normalized(
            self._embed([clean_query(request.text)])[0])
        if not any(query_vec):
            return StageResult(decision=LOW_CONFIDENCE)
        scores = index.scores(query_vec, rows)
        best: dict[str, Candidate] = {}
        for row, score in zip(rows, scores, strict=False):
            intent = index.names[row]
            # Raw cosine kept on the candidate for trace/calibration;
            # it is a ranking score, not a calibrated probability.
            # Non-finite cosine is a fault: drop it, never clamp
            # NaN into 1.0 (max/min with NaN yields the bound).
            score = float(score)
            if not math.isfinite(score):
                continue
            score = max(0.0, min(1.0, score))
            current = best.get(intent)
            if current is None or score > current.confidence:
                best[intent] = Candidate(
                    intent, round(score, 4), self.name,
                    f"nearest: {index.seeds[row]}")
        ranked = sorted(best.values(),
                        key=lambda c: c.confidence, reverse=True)
        candidates = ranked[: self.top_k]
        top = candidates[0].confidence if candidates else 0.0
        second = ranked[1].confidence if len(ranked) > 1 else 0.0
        decision = three_state(
            top, second,
            direct_threshold=self.direct_threshold,
            gray_threshold=self.gray_threshold,
            direct_margin=self.direct_margin)
        return StageResult(
            candidates=candidates, decision=decision,
            answers=expand_answers(
                [(c.intent, c.confidence) for c in ranked],
                self.top_k, self.gray_threshold))
