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
   downgrades to low_confidence (Step 4 LLM, full scope). A
   coarse-stage fault must never become a recognition failure.
5. Expand tail (P1 none_of_above): alongside the Top-K candidates
   the plugin returns ``answers["expand"]`` = Rank K+1..K+5 with
   raw scores plus its OWN ``min_score`` bar for Rank K+1 (scores
   are incomparable across plugins, so the bar travels with the
   tail). The engine expands at most once, only when the Step 4
   LLM explicitly answers none_of_above on the Top-K subset and
   Rank K+1 clears the bar; the incremental call sees only the
   tail. No tail (<= K ranked) means no expansion.
"""
from __future__ import annotations

import hashlib
import re

from ...models import IntentSpec, RecognitionRequest
from ...taxonomy import Taxonomy
from ..base import DIRECT_HIT, GRAY_ZONE, LOW_CONFIDENCE


# Colloquial filler stripped before embedding (P0 lightweight):
# greetings / politeness shells carry no intent signal and pull
# the query vector toward generic seeds. Only affixes are
# stripped, iteratively, and only while a real remainder stays.
_QUERY_PREFIXES = (
    "你好你好", "您好您好", "你好呀", "你好啊", "您好", "你好",
    "请问一下", "请问下", "请问", "麻烦帮我看看", "麻烦帮我看一下", "麻烦你帮我", "麻烦帮我",
    "麻烦你", "麻烦", "帮我看看", "帮我看一下", "帮我查一下",
    "帮我查查", "帮我", "我想问一下", "我想问下", "问一下",
    "那个", "就是", "嗯", "啊", "诶", "哎",
)
_QUERY_SUFFIXES = (
    "谢谢你", "谢谢", "麻烦了", "可以吗", "行吗", "好吗",
    "好不好", "行不行", "吧", "啊", "呀", "呢", "哦", "哈",
)
_AFFIX_SEP = " ，,。！？!?、~～·…:：;；"


def clean_query(text: str) -> str:
    """Strip colloquial prefix/suffix filler for embedding.
    Returns the original text when stripping would leave
    fewer than 2 meaningful characters."""
    cleaned = (text or "").strip()
    changed = True
    while changed and len(cleaned) > 2:
        changed = False
        for prefix in _QUERY_PREFIXES:
            if cleaned.startswith(prefix):
                rest = cleaned[len(prefix):].strip(_AFFIX_SEP)
                if len(rest) >= 2:
                    cleaned, changed = rest, True
                break
        if changed:
            continue
        for suffix in _QUERY_SUFFIXES:
            if cleaned.endswith(suffix):
                rest = cleaned[:-len(suffix)].strip(_AFFIX_SEP)
                if len(rest) >= 2:
                    cleaned, changed = rest, True
                break
    return cleaned or (text or "")


def scoped_specs(request: RecognitionRequest,
                 taxonomy: Taxonomy) -> list[IntentSpec]:
    """Taxonomy cropped to the request whitelist (contract #1)."""
    return [s for s in taxonomy.all() if request.allows(s.name)]


def seed_texts(spec: IntentSpec) -> list[str]:
    """Index seeds for one intent: examples when present, else
    name + description so a bare imported tool is still findable."""
    seeds = [e for e in spec.examples if e and e.strip()]
    if seeds:
        return seeds
    fallback = " ".join(
        p for p in (spec.name, spec.display_name or "",
                    spec.description or "") if p).strip()
    return [fallback] if fallback else []


def seed_fingerprint(pairs: list[tuple[str, str]]) -> str:
    """Content fingerprint of (intent, seed) pairs -- the index
    cache key. Deliberately NOT id(taxonomy) (id reuse after hot
    reload can false-hit a stale index) and NOT schema_hash /
    registry_version (examples change without changing either
    reliably, and plugins must not couple to registry internals).
    """
    joined = "\0".join(f"{name}\0{seed}" for name, seed in pairs)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def three_state(top_score: float, second_score: float, *,
                direct_threshold: float, gray_threshold: float,
                direct_margin: float) -> str:
    """Plugin-side three-state call from its own raw scores."""
    if top_score >= direct_threshold and \
            top_score - second_score >= direct_margin:
        return DIRECT_HIT
    if top_score >= gray_threshold:
        return GRAY_ZONE
    return LOW_CONFIDENCE


def expand_answers(ranked_pairs, top_k: int, min_score: float) -> dict:
    """answers["expand"] payload: Rank top_k+1 .. top_k+5 (the
    default Top-5 -> Rank 6-10) with raw plugin scores, plus the
    plugin-owned bar Rank top_k+1 must clear for the engine to
    spend the one incremental LLM call. ``ranked_pairs`` is the
    full scope-cropped ranking as (intent, raw_score) pairs."""
    tail = [
        {"intent": name, "score": round(float(score), 6)}
        for name, score in ranked_pairs[top_k:top_k + 5]
    ]
    return {"expand": {"tail": tail, "min_score": float(min_score)}}
