"""Shared Step 2 coarse-plugin contract helpers (Step B 定稿).

Contract every coarse plugin (embedding / BM25 / decision model /
BERT classifier) must honour:

1. Scope before truncation: candidates are cropped to
   ``request.allowed_intents`` BEFORE Top-K truncation, so a legal
   intent ranked 6th is never filtered away by the engine guard.
   (The engine still post-filters as a safety net and warns.)
2. Three-state conclusion: the plugin owns its thresholds (raw
   scores are incomparable across plugins) and returns
   ``decision`` = direct_hit / gray_zone / low_confidence on the
   StageResult, keeping raw scores on candidates for trace and
   offline calibration.
3. Stateless per call: no per-call state on ``self``; extra
   answers travel in ``StageResult.answers``. Index swaps are a
   single atomic reference assignment.
4. Failure = exception: the engine catches plugin errors and
   downgrades to low_confidence. Rankers exposing bounded_top_k
   retain their cap even on failure. An empty shortlist without
   a rule nominee falls back without a model call.
5. Expand tail (P1 none_of_above): alongside the Top-K candidates
   the plugin returns ``answers["expand"]`` = Rank K+1..2K with
   raw scores plus its OWN ``min_score`` bar for Rank K+1 (scores
   are incomparable across plugins, so the bar travels with the
   tail). The engine expands at most once, only when the Step 4
   LLM explicitly answers none_of_above on the Top-K subset and
   Rank K+1 clears the bar; the incremental call sees only the
   tail. No tail (<= K ranked) means no expansion.
"""
from __future__ import annotations

import hashlib
import math
import weakref
from typing import Optional

from ...language import clean_query  # noqa: F401  (re-export)
from ...models import IntentSpec, RecognitionRequest
from ...taxonomy import Taxonomy
from ..base import DIRECT_HIT, GRAY_ZONE, LOW_CONFIDENCE

# clean_query lives in intentkit.language (single source for
# control-language definitions) and is re-exported here for the
# coarse plugins. Denoising isolation contract: cleaned text is
# matching input ONLY (embedding / SetFit encoding). Control
# decisions -- confirm gate, consult gate, reference/escape
# detection -- always read the raw text, because denoising
# strips exactly the interrogative/reference markers
# （可以吗/那个） those gates look for.


def scoped_specs(request: RecognitionRequest,
                 taxonomy: Taxonomy) -> list[IntentSpec]:
    """Taxonomy cropped to the request whitelist (contract #1)."""
    return [s for s in taxonomy.all() if request.allows(s.name)]


def seed_texts(spec: IntentSpec) -> list[str]:
    """Index seeds for one intent: ALL thick-definition material --
    every example plus description and keywords (2026-12-21 funnel
    hardening: the coarse index must eat the generated examples,
    not just the raw description, or colloquial phrasing never
    reaches Top-K). Name/display fallback keeps a bare imported
    tool findable."""
    seeds = [e for e in spec.examples if e and e.strip()]
    if spec.description and spec.description.strip():
        seeds.append(spec.description.strip())
    seeds.extend(k for k in spec.keywords if k and k.strip())
    if seeds:
        return seeds
    fallback = " ".join(
        p for p in (spec.name, spec.display_name or "") if p).strip()
    return [fallback] if fallback else []


def seed_fingerprint(pairs: list[tuple[str, str]],
                     context: tuple = ()) -> str:
    """Content fingerprint of (intent, seed) pairs -- the index
    cache key. Deliberately NOT id(taxonomy) (id reuse after hot
    reload can false-hit a stale index) and NOT schema_hash /
    registry_version (examples change without changing either
    reliably, and plugins must not couple to registry internals).

    ``context`` carries everything else the index depends on --
    tokenizer version and plugin parameters -- so a tokenizer or
    parameter change can never false-hit an index built under
    different rules. Fields are length-prefixed: seed text may
    contain any separator character without boundary collisions.
    """
    digest = hashlib.sha256()
    for field in context:
        raw = repr(field).encode("utf-8")
        digest.update(str(len(raw)).encode("ascii"))
        digest.update(b":")
        digest.update(raw)
    for name, seed in pairs:
        for field in (name, seed):
            raw = field.encode("utf-8")
            digest.update(str(len(raw)).encode("ascii"))
            digest.update(b":")
            digest.update(raw)
    return digest.hexdigest()


class TaxonomyIndexCache:
    """Single-entry cache for a taxonomy-derived index/fingerprint.

    Recomputing the content fingerprint joins and hashes every
    tool text on every request (62% of BM25 hot path at 500
    tools). This cache skips that while the taxonomy is unchanged:
    the key is (weakref identity, version_counter, name, version,
    spec object identities, plugin context). Weakref identity --
    never bare id() -- so a released taxonomy can never false-hit
    a new one reusing its id. register/remove/touch bump
    version_counter and invalidate; in-place spec mutation must
    call taxonomy.touch() (the documented contract). The content
    fingerprint itself is still computed on every rebuild and
    covers the full tool text, so a rebuild can never serve an
    index built from different text under the same key context.
    """

    __slots__ = ("_entry",)

    def __init__(self):
        # (weakref, key, value) swapped as one reference.
        self._entry = None

    @staticmethod
    def _key(taxonomy: Taxonomy, context: tuple) -> tuple:
        return (
            taxonomy.version_counter,
            taxonomy.name,
            taxonomy.version,
            tuple(id(spec) for spec in taxonomy.all()),
            context,
        )

    def lookup(self, taxonomy: Taxonomy, context: tuple):
        entry = self._entry
        if entry is None:
            return None
        ref, key, value = entry
        if ref() is taxonomy and key == self._key(taxonomy, context):
            return value
        return None

    def store(self, taxonomy: Taxonomy, context: tuple, value) -> None:
        self._entry = (
            weakref.ref(taxonomy),
            self._key(taxonomy, context),
            value,
        )


def three_state(top_score: float, second_score: float, *,
                direct_threshold: float, gray_threshold: float,
                direct_margin: float) -> str:
    """Plugin-side three-state call from its own raw scores.

    Fail-closed: a non-finite score is a plugin fault, never a
    direct hit (max/min clamping would launder NaN into 1.0)."""
    if not (math.isfinite(top_score) and math.isfinite(second_score)
            and math.isfinite(direct_threshold)
            and math.isfinite(gray_threshold)
            and math.isfinite(direct_margin)):
        return LOW_CONFIDENCE
    if top_score >= direct_threshold and \
            top_score - second_score >= direct_margin:
        return DIRECT_HIT
    if top_score >= gray_threshold:
        return GRAY_ZONE
    return LOW_CONFIDENCE


def expand_answers(ranked_pairs, top_k: int, min_score: float,
                   visible: Optional[int] = None) -> dict:
    """answers["expand"] payload: Rank top_k+1 .. 2*top_k (the
    next bucket, default Top-8 -> Rank 9-16; never a full-scope
    fallback) with raw plugin scores, plus the plugin-owned bar
    Rank top_k+1 must clear for the engine to spend the one
    incremental LLM call. ``ranked_pairs`` is the full
    scope-cropped ranking as (intent, raw_score) pairs."""
    # ``visible`` = ranked tools actually shown in the Top-K pool.
    # When UNKNOWN occupies a pool seat (decision model), fewer
    # than top_k ranked tools are visible and the tail must start
    # right after them -- starting at top_k would skip the
    # rank-visible+1 tool into neither pool nor tail.
    start = top_k if visible is None else max(0, min(visible, top_k))
    tail = [
        {"intent": name, "score": round(float(score), 6)}
        for name, score in ranked_pairs[start:start + top_k]
        if isinstance(score, (int, float)) and math.isfinite(score)
    ]
    bar = float(min_score) if isinstance(min_score, (int, float)) \
        and math.isfinite(min_score) else 1.0
    return {"expand": {"tail": tail, "min_score": bar}}
