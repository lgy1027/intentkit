"""Step 2 coarse retrieval: zero-dependency BM25 (Step B 定稿).

The no-model default coarse stage: pure standard library, in-process,
microseconds-to-milliseconds. Lexical matching is steady on exact
terms / tool names and cold starts, but it cannot judge semantics --
so by contract this plugin NEVER direct-hits a tool. It narrows
the scope to a gray_zone Top-K for the LLM, admits low_confidence
(LLM sees full scope), or -- when lexical overlap is exactly zero --
direct-hits UNKNOWN so pure chitchat skips the classification LLM
(``unknown_direct_max_score=None`` disables that gate). (No RRF hybrid in phase one:
single-plugin baselines first, fusion only if data demands it.)

Tokenization: ASCII words + CJK character 2-grams (a lone CJK char
falls back to a unigram). One document per intent: name + label +
description + keywords + examples.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Optional

from ...models import Candidate, RecognitionRequest
from ...taxonomy import UNKNOWN, Taxonomy
from ..base import DIRECT_HIT, GRAY_ZONE, LOW_CONFIDENCE, StageResult
from .common import expand_answers, scoped_specs, seed_fingerprint

_ASCII_WORD = re.compile(r"[a-z0-9]+")
_CJK_RUN = re.compile(r"[一-鿿]+")


def tokenize(text: str) -> list[str]:
    text = (text or "").lower()
    tokens = _ASCII_WORD.findall(text)
    for run in _CJK_RUN.findall(text):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    return tokens


class BM25Recognizer:
    name = "bm25"

    def __init__(self, top_k: int = 8, k1: float = 1.5,
                 b: float = 0.75, gray_min_score: float = 1.0,
                 unknown_direct_max_score: Optional[float] = 0.0):
        self.top_k = max(1, int(top_k))
        self.k1 = k1
        self.b = b
        # Raw BM25 score floor for gray_zone; below it the lexical
        # signal is noise and the LLM should see the full scope.
        self.gray_min_score = gray_min_score
        # Top raw score at/below this = no lexical evidence for any
        # tool: return UNKNOWN + DIRECT_HIT (engine short-circuits
        # to fallback, skipping Step 4). Default 0.0 = zero overlap
        # only; raising it trades chitchat savings for false rejects
        # and must be calibrated on real logs, not guessed.
        self.unknown_direct_max_score = unknown_direct_max_score
        # (fingerprint, docs, idf, avgdl) atomic-swap like embedding.
        self._index: Optional[tuple] = None

    def _index_for(self, taxonomy: Taxonomy) -> tuple:
        pairs: list[tuple[str, str]] = []
        for spec in taxonomy.all():
            doc = " ".join(p for p in (
                spec.name, spec.display_name or "",
                spec.description or "",
                " ".join(spec.keywords), " ".join(spec.examples),
            ) if p)
            pairs.append((spec.name, doc))
        fingerprint = seed_fingerprint(pairs)
        current = self._index
        if current is not None and current[0] == fingerprint:
            return current
        docs = {name: Counter(tokenize(doc)) for name, doc in pairs}
        df: Counter = Counter()
        for counts in docs.values():
            df.update(counts.keys())
        n = max(len(docs), 1)
        idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5))
               for t, c in df.items()}
        avgdl = (sum(sum(c.values()) for c in docs.values()) / n
                 if docs else 0.0)
        index = (fingerprint, docs, idf, avgdl)
        self._index = index  # atomic swap
        return index

    def recognize(self, request: RecognitionRequest,
                  taxonomy: Taxonomy) -> StageResult:
        _fp, docs, idf, avgdl = self._index_for(taxonomy)
        allowed = {s.name for s in scoped_specs(request, taxonomy)}
        query = Counter(tokenize(request.text))
        if not query or not allowed:
            return StageResult(decision=LOW_CONFIDENCE)
        scored: list[tuple[str, float]] = []
        for name in allowed:
            counts = docs.get(name)
            if not counts:
                continue
            dl = sum(counts.values()) or 1
            score = 0.0
            for term, qtf in query.items():
                tf = counts.get(term, 0)
                if not tf:
                    continue
                denom = tf + self.k1 * (
                    1 - self.b + self.b * dl / (avgdl or 1))
                score += idf.get(term, 0.0) * tf * (self.k1 + 1) \
                    / denom * min(qtf, 2)
            if score > 0:
                scored.append((name, score))
        scored.sort(key=lambda kv: kv[1], reverse=True)
        top_score = scored[0][1] if scored else 0.0
        # Candidate confidence carries the raw BM25 score squashed
        # to 0..1 for the shared Candidate shape; the raw score
        # stays in evidence for trace/calibration. It is NOT a
        # probability and must never be compared to other plugins.
        candidates = [
            Candidate(name, round(score / (score + 5.0), 4), self.name,
                      f"bm25={score:.3f}")
            for name, score in scored[: self.top_k]
        ]
        if (self.unknown_direct_max_score is not None
                and top_score <= self.unknown_direct_max_score):
            return StageResult(
                candidates=[Candidate(UNKNOWN, 0.9, self.name,
                                      f"bm25={top_score:.3f}")],
                decision=DIRECT_HIT)
        decision = GRAY_ZONE if top_score >= self.gray_min_score \
            else LOW_CONFIDENCE
        return StageResult(
            candidates=candidates, decision=decision,
            answers=expand_answers(
                scored, self.top_k, self.gray_min_score))
