"""Step 2 coarse retrieval: zero-dependency BM25 (Step B 定稿).

The no-model default coarse stage: pure standard library, in-process,
microseconds-to-milliseconds. Lexical matching is steady on exact
terms / tool names and cold starts, but it cannot judge semantics --
so by contract this plugin NEVER direct-hits a tool. It narrows
the scope to a gray_zone Top-K for the LLM, admits low_confidence
(LLM sees full scope), or -- when lexical overlap is exactly zero --
direct-hits UNKNOWN so pure chitchat skips the classification LLM
(``unknown_direct_max_score=None`` disables that gate) -- unless a
query character hits a host-declared anchor (display name / keyword /
enum alias): entity-heavy short commands (novel city / song names)
destroy every bigram around the entity, so bigram-zero alone is not
evidence of chitchat; one anchor character downgrades the verdict to
low_confidence and the LLM decides. The verdict also requires
anchor coverage: at least ``unknown_anchor_coverage_min`` of the
scoped tools must declare anchor vocabulary in the query's script,
and no uncovered tool may be medium/high risk. An imported
skeleton (description only, no display name / keywords yet)
cannot positively exclude its tools, so zero overlap there is
absence of evidence, not chitchat -- but one skeleton in a large
toolset must not disable the gate for the whole scope either.
Coverage and the uncovered tool names ride in answers/trace so
shadow data can price the gate and tune the threshold.
(No RRF hybrid in phase one: single-plugin baselines first, fusion
only if data demands it.)

Tokenization: ASCII words + CJK character 2-grams (a lone CJK char
falls back to a unigram). One document per intent: name + label +
description + keywords + examples.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Optional

from ...models import AUTHORITY_VETO, Candidate, RecognitionRequest
from ...taxonomy import UNKNOWN, Taxonomy
from ..base import DIRECT_HIT, GRAY_ZONE, LOW_CONFIDENCE, StageResult
from .common import (
    TaxonomyIndexCache, expand_answers, scoped_specs,
    seed_fingerprint)

# Bump when tokenize() changes: it is part of the index
# fingerprint context, so old indexes never false-hit.
TOKENIZER_VERSION = "bm25-tokenize-v2"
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
                 unknown_direct_max_score: Optional[float] = 0.0,
                 unknown_anchor_coverage_min: float = 0.9):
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
        # Minimum share of scoped tools declaring anchor
        # vocabulary in the query's script before zero overlap
        # may positively judge chitchat. 1.0 = every tool must
        # be anchored (one imported skeleton disables the gate
        # scope-wide); the default tolerates a small uncovered
        # tail of low-risk tools. Tune on shadow coverage
        # telemetry, not by guess.
        self.unknown_anchor_coverage_min = min(
            1.0, max(0.0, float(unknown_anchor_coverage_min)))
        # (fingerprint, docs, idf, avgdl, anchors) atomic-swap
        # like embedding. The fingerprint cache skips re-joining
        # and re-hashing every tool text per request while the
        # taxonomy version is unchanged.
        self._index: Optional[tuple] = None
        self._cache = TaxonomyIndexCache()

    def _context(self) -> tuple:
        return ("bm25", TOKENIZER_VERSION, self.top_k, self.k1,
                self.b, self.gray_min_score,
                self.unknown_direct_max_score,
                self.unknown_anchor_coverage_min)

    def prepare(self, taxonomy: Taxonomy) -> None:
        self._index_for(taxonomy)

    def _index_for(self, taxonomy: Taxonomy) -> tuple:
        cached = self._cache.lookup(taxonomy, self._context())
        if cached is not None:
            return cached
        pairs: list[tuple[str, str]] = []
        anchor_pairs: list[tuple[str, str]] = []
        for spec in taxonomy.all():
            doc = " ".join(p for p in (
                spec.name, spec.display_name or "",
                spec.description or "",
                " ".join(spec.keywords), " ".join(spec.examples),
            ) if p)
            pairs.append((spec.name, doc))
            # Anchor vocabulary: host-declared surface forms only
            # (display name / keywords / enum aliases). Description
            # and examples are prose -- their common characters
            # would make almost any chitchat "anchored"; slot
            # labels/units likewise carry function characters.
            anchor = " ".join(p for p in (
                spec.display_name or "",
                " ".join(spec.keywords),
                " ".join(
                    alias
                    for slot in spec.slots
                    for aliases in (slot.choice_aliases or {}).values()
                    for alias in aliases),
            ) if p)
            anchor_pairs.append((spec.name, anchor))
        fingerprint = seed_fingerprint(
            pairs + anchor_pairs, self._context())
        current = self._index
        if current is not None and current[0] == fingerprint:
            self._cache.store(taxonomy, self._context(), current)
            return current
        docs = {name: Counter(tokenize(doc)) for name, doc in pairs}
        # Precompute per-document weights once. Queries only visit postings
        # for their terms, with the same corpus-wide IDF as the linear scan.
        df: Counter = Counter()
        for counts in docs.values():
            df.update(counts.keys())
        n = max(len(docs), 1)
        avgdl = sum(sum(c.values()) for c in docs.values()) / n or 1.0
        idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5))
               for t, c in df.items()}
        postings: dict[str, list[tuple[str, float]]] = {}
        for name, terms in docs.items():
            norm = self.k1 * (1 - self.b + self.b * sum(terms.values()) / avgdl)
            for term, tf in terms.items():
                weight = idf[term] * tf * (self.k1 + 1) / (tf + norm)
                postings.setdefault(term, []).append((name, weight))
        anchors = {
            name: (
                {ch for ch in anchor if "一" <= ch <= "鿿"},
                set(_ASCII_WORD.findall(anchor.lower())),
            )
            for name, anchor in anchor_pairs
        }
        index = (fingerprint, postings, anchors)
        self._index = index  # atomic swap
        self._cache.store(taxonomy, self._context(), index)
        return index

    def recognize(self, request: RecognitionRequest,
                  taxonomy: Taxonomy) -> StageResult:
        _fp, postings, anchors = self._index_for(taxonomy)
        allowed = (set(request.allowed_intents) if request.allowed_intents is not None
                   else None)
        query = Counter(tokenize(request.text))
        if not query or not anchors or (allowed is not None and not allowed):
            return StageResult(decision=LOW_CONFIDENCE)
        scores: dict[str, float] = {}
        for term, qtf in query.items():
            for name, weight in postings.get(term, ()):
                if allowed is None or name in allowed:
                    scores[name] = scores.get(name, 0.0) + weight * min(qtf, 2)
        scored = list(scores.items())
        scored.sort(key=lambda kv: (-kv[1], kv[0]))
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
            # Anchor guard: one query character from a declared
            # anchor (see _index_for) is enough to distrust the
            # zero-bigram verdict -- short commands whose entity
            # is not in any example lose every bigram, but the
            # verb/noun anchor character survives. Downgrade to
            # low_confidence (LLM sees full scope); never direct.
            query_chars = {ch for ch in request.text
                           if "一" <= ch <= "鿿"}
            query_words = set(_ASCII_WORD.findall(
                request.text.lower()))
            scoped = scoped_specs(request, taxonomy)
            if not scoped:
                return StageResult(decision=LOW_CONFIDENCE)
            risk_by_name = {s.name: s.risk for s in scoped}
            allowed = set(risk_by_name)
            anchored = any(
                query_chars & anchors.get(name, (set(), set()))[0]
                or query_words & anchors.get(name, (set(), set()))[1]
                for name in allowed)
            # Coverage: positively excluding the scoped tools
            # requires anchor vocabulary in the query's script.
            # Ratio gate, not all-or-nothing: one unanchored
            # imported skeleton must not disable chitchat
            # short-circuit for a whole large toolset, but an
            # uncovered medium/high-risk tool always blocks --
            # false-rejecting it costs more than one LLM call.
            uncovered = sorted(
                name for name in allowed
                if not ((not query_chars
                         or anchors.get(name, (set(), set()))[0])
                        and (not query_words
                             or anchors.get(name, (set(), set()))[1])))
            coverage = (1.0 - len(uncovered) / len(allowed)
                        if allowed else 0.0)
            covered = (
                coverage >= self.unknown_anchor_coverage_min
                and all(risk_by_name.get(name, "low") == "low"
                        for name in uncovered))
            telemetry = {
                "anchor_coverage": round(coverage, 4),
                "anchor_uncovered": uncovered,
            }
            if not anchored and covered:
                return StageResult(
                    candidates=[Candidate(UNKNOWN, 0.9, self.name,
                                          f"bm25={top_score:.3f}",
                                          authority=AUTHORITY_VETO,
                                          authority_reason="bm25_unknown_direct")],
                    decision=DIRECT_HIT,
                    answers=telemetry)
            return StageResult(
                decision=LOW_CONFIDENCE,
                answers={"unknown_anchor_guard": True, **telemetry})
        decision = GRAY_ZONE if top_score >= self.gray_min_score \
            else LOW_CONFIDENCE
        # A spoken label may lose its bigrams to ASR while the rest of
        # the query still matches generic prose. Use only spare seats.
        if decision == GRAY_ZONE and len(candidates) < self.top_k and scores:
            chars = {ch for ch in request.text if "一" <= ch <= "鿿"}
            rescue = []
            for name, (anchor, _) in anchors.items():
                if name in scores or (allowed is not None and name not in allowed):
                    continue
                overlap = len(chars & anchor)
                if overlap >= 2 and overlap * 2 >= len(anchor):
                    rescue.append((-overlap, name))
            for _, name in sorted(rescue)[:self.top_k - len(candidates)]:
                candidates.append(Candidate(name, 0.0, self.name, "anchor overlap"))
        return StageResult(
            candidates=candidates, decision=decision,
            answers=expand_answers(
                scored, self.top_k, self.gray_min_score))
