"""Deterministic stage: keywords / regex / exact example match.

Handles the high-frequency, fixed-phrasing head of traffic at ~zero cost,
and anything that must never be left to a model (commands, IDs, buttons
already encoded as text, etc.).

Per-intent fast-path levels (IntentSpec.rule_fast_path; default
"exact", Gemini design gate 2026-12-21): "exact" directs ONLY on
a whole-utterance verbatim example; keyword / example-substring /
pattern hits score capped and merely boost the intent into the
LLM Top-K pool (engine force-include, LLM may veto). "guarded"
never directs, boost only. "full" (True) is host-explicit opt-in:
multi-keyword hits may direct, a single keyword still only boosts
(SINGLE_KEYWORD_CAP). "off" (False) never matches here (control
plane confirm/cancel/negation lives outside this stage; the
residual probe still sees examples/keywords as signals).

Negation (audit #5): a substring hit inside a negated clause ("我不要
退款") must not fast-path to execute. When every match for an intent is
preceded, within the same clause, by a negation marker, the candidate
is capped below the clarify bar: the engine then defers to the main
backend, and rule-only mode falls back instead of executing. Markers
inside the matched span itself don't count, so intents whose own
phrasing contains a negation word ("取消订单", "别放了", "订单不要了")
are not hurt -- only a negation *before* the match negates it.

Group narrowing (validation fix #4, opt-in ``group_narrowing``,
default off): on very large taxonomies the per-intent substring
scans dominate rule-stage cost. When enabled, only intents in the
top groups by keyword affinity are fully scored -- plus any intent
with an exact-example or pattern hit, which are never narrowed
away. An intent reachable only by an example substring in a
non-top group can be missed; that recall/compute trade is the
caller's explicit choice, so the default path is unchanged.
"""
from __future__ import annotations

import re
import threading

from ..feedback import record_gate, set_rule_hit_kind
from ..groups import resolve_groups
from ..language import is_negated_before
from ..models import Candidate, IntentSpec, RecognitionRequest
from ..slots import compile_pattern
from ..taxonomy import Taxonomy
from .base import StageResult

# Score for a negated rule hit: below DecisionPolicy.clarify_threshold
# (0.45) so it can never execute or even clarify on its own.
NEGATED_SCORE = 0.44

# Guarded/exact tier cap. Deliberately BELOW the default
# accept_confidence (0.90) and structurally never accepted
# (accepts() rejects guarded evidence outright, whatever bar a
# caller configures): graded material cross-fired in self-check,
# so it may claim/clarify/execute in rule-only mode but must
# never skip main-backend review when one is configured. The
# 0.01 gap is the design, not dead code.
GUARDED_CAP = 0.89

# Single-keyword hard cap: below the default policy execute bar
# (0.75), above the clarify bar (0.45). One keyword mention --
# including inside narrative/complaint sentences ("退款怎么还没
# 到") -- is a hint that may push the intent into the gray zone
# for backend confirmation or a clarify question, never a
# direct execute. Structural guarantee, not margin luck: the
# score itself cannot cross the execute line, and accepts()
# additionally refuses single-keyword evidence at any bar.
# Two or more keywords, an example substring, a pattern or an
# exact example are stronger evidence and score above this.
SINGLE_KEYWORD_CAP = 0.74

# Guarded single-keyword scores: a 3+ char verb phrase is specific
# enough to claim the intent at single-keyword strength (capped
# by SINGLE_KEYWORD_CAP like every lone keyword). A lone 2-char
# stem -- exactly what near-synonym intents share, often a mined
# noun (订单/发票) -- may claim a low/medium-risk intent at
# clarify strength (asking is cheap, and it is the only signal
# colloquial short sayings carry), but for a high-risk intent it
# is hint-only below the clarify bar: weak shared stems must not
# claim payments/unlocks/deletes, the main backend (or a
# stronger second signal) decides those.
GUARDED_KEYWORD_SCORE = SINGLE_KEYWORD_CAP
GUARDED_KEYWORD_SHORT_SCORE = 0.72
GUARDED_KEYWORD_HINT_SCORE = 0.44

# Shared-stem demotion (all tiers): a lone keyword that is
# substring-related to the keywords/examples of at least this many
# other intents is a domain stem （订单/取消/附近 in a 40-intent
# set), not an intent signal -- IDF-style specificity. Its lone hit
# is hint-only; a second keyword or example/pattern evidence still
# claims normally. This is what keeps revived guarded/full intents
# from claiming unknown/near-domain traffic on a shared noun.
SHARED_STEM_MIN_DF = 4
SHARED_STEM_HINT_SCORE = 0.44

# Negation definitions live in intentkit.language (single
# source shared with the residual probe; semantic negation and
# control stop words are separate lists there). Alias kept for
# readability at the call sites below.
_is_negated = is_negated_before


def evidence_hit_kind(evidence: str) -> str:
    """Classify a rule candidate's evidence for the shadow
    observation field / structural accepts() guard:
    exact (exact example / pattern / example substring),
    multi_kw, single_kw, or none."""
    ev = evidence or ""
    if ev.startswith("negated: "):
        ev = ev[len("negated: "):]
    for tier in ("guarded ", "exact "):
        if ev.startswith(tier) and not ev.startswith("exact example"):
            ev = ev[len(tier):]
            break
    if ev.startswith(("exact example", "example substring",
                      "pattern:")):
        return "exact"
    if ev.startswith("keywords:"):
        words = [w for w in ev[len("keywords:"):].split(",")
                 if w.strip()]
        # "(shared-stem df=N)" rides on the last word, not a
        # keyword of its own.
        return "multi_kw" if len(words) >= 2 else "single_kw"
    return "none"


def is_strong_hit(candidate) -> bool:
    """Internal "strong different-intent signal" test for probe /
    switch decisions. Historically proxied by confidence >= 0.86
    (the old one-keyword score); since a lone keyword is capped
    at SINGLE_KEYWORD_CAP for execution purposes, the score no
    longer encodes signal strength -- the evidence kind does.
    A capped, unguarded single keyword is a strong *signal*
    (it may switch/split/probe) while remaining unable to
    execute on its own. Guarded and negated hits never count.
    """
    if candidate is None:
        return False
    if candidate.confidence >= 0.86:
        return True
    evidence = candidate.evidence or ""
    return (candidate.confidence >= SINGLE_KEYWORD_CAP
            and evidence_hit_kind(evidence) == "single_kw"
            and not evidence.startswith(("guarded ", "negated: ")))


class _SpecIndex:
    """Precomputed per-spec matching data (audit #15): exact-example
    set, substring-eligible examples, lowercased keywords, and each
    keyword's cross-intent document frequency (shared-stem check).
    Matching semantics are identical to scanning the raw spec
    fields, plus the shared-stem demotion."""

    __slots__ = ("spec", "exact", "substring_examples", "keywords",
                 "keyword_df")

    def __init__(self, spec: IntentSpec, all_specs: list[IntentSpec]):
        self.spec = spec
        self.exact = frozenset(spec.examples)
        self.substring_examples = [e for e in spec.examples if len(e) >= 2]
        self.keywords = [(k, k.lower()) for k in spec.keywords]
        self.keyword_df = {}
        for keyword in spec.keywords:
            self.keyword_df[keyword] = sum(
                1 for other in all_specs
                if other.name != spec.name and (
                    any(keyword in k or k in keyword
                        for k in other.keywords)
                    or any(keyword in e for e in other.examples)))


class RuleRecognizer:
    """Default FastPathRecognizer: deterministic keyword/example stage.

    ``accept_confidence`` / ``accept_margin`` are the fast-path
    acceptance bar (placeholder, uncalibrated -- set from a labeled
    set). They live on the recognizer, not the Engine, so swapping
    the fast-path implementation swaps its acceptance semantics too.
    """

    name = "rule"
    # Marker the Engine uses to recognise a fast-path recognizer
    # passed as the main recognizer (no concrete-class isinstance).
    is_fast_path = True

    def __init__(
        self,
        accept_confidence: float = 0.90,
        accept_margin: float = 0.08,
        group_narrowing: bool = False,
        group_narrowing_top_groups: int = 3,
        keyword_direct: bool = False,
    ) -> None:
        self.accept_confidence = accept_confidence
        self.accept_margin = accept_margin
        # Recall-boost mode (2026-12-21, default): fuzzy keyword /
        # example-substring hits never accept (skip the backend);
        # the engine force-includes them in the LLM Top-K pool
        # where the LLM can veto. Only exact-example / pattern
        # hits direct. Hosts that calibrated keyword direct may
        # restore it with keyword_direct=True (Engine:
        # rule_keyword_direct=True).
        self.keyword_direct = keyword_direct
        self.group_narrowing = group_narrowing
        self.group_narrowing_top_groups = max(
            1, int(group_narrowing_top_groups))
        # Single-entry index cache keyed on taxonomy identity +
        # version_counter (register() invalidates). Lock-guarded;
        # the index itself is immutable once built.
        self._index_key: tuple | None = None
        self._index: list[_SpecIndex] = []
        self._index_lock = threading.Lock()
        self._groups_key: tuple | None = None
        self._groups: list = []

    def _indexed(self, taxonomy: Taxonomy) -> list[_SpecIndex]:
        key = (id(taxonomy), getattr(taxonomy, "version_counter", None))
        with self._index_lock:
            if self._index_key == key:
                return self._index
        # "off" intents route through the main backend only; their
        # weak rules must not misfire. (The residual probe still
        # sees their examples/keywords as signals, so a second
        # request is detected and clarified / LLM-recognized rather
        # than silently dropped.) Guarded/exact intents stay in the
        # index with restricted scoring (see recognize()).
        all_specs = taxonomy.all()
        index = [
            _SpecIndex(spec, all_specs) for spec in all_specs
            if spec.fast_path_level != "off"
        ]
        with self._index_lock:
            self._index_key = key
            self._index = index
        return index

    def _narrowed(
        self, entries: list[_SpecIndex], taxonomy: Taxonomy,
        text: str, lowered: str,
    ) -> list[_SpecIndex]:
        """Opt-in group narrowing: fully score only the top groups
        by keyword affinity, plus exact-example / pattern hits
        anywhere. No keyword signal at all -> score everything
        (narrowing must never turn a miss into a blind spot)."""
        if not self.group_narrowing or len(entries) <= 16:
            return entries
        key = (id(taxonomy), getattr(taxonomy, "version_counter", None))
        with self._index_lock:
            if self._groups_key != key:
                self._groups = resolve_groups(taxonomy)
                self._groups_key = key
            groups = self._groups
        if len(groups) < 3:
            return entries
        group_of = {
            name: group.name
            for group in groups for name in group.intents
        }
        affinity: dict[str, int] = {}
        always: set[str] = set()
        for entry in entries:
            spec = entry.spec
            if text in entry.exact or any(
                    compile_pattern(p, re.IGNORECASE).search(text)
                    for p in spec.patterns):
                always.add(spec.name)
            if spec.fast_path_level == "exact":
                continue
            hits = sum(
                1 for _k, k_lower in entry.keywords
                if k_lower in lowered)
            if hits:
                group = group_of.get(spec.name)
                if group is not None:
                    affinity[group] = affinity.get(group, 0) + hits
        if not affinity:
            return entries
        top_groups = {
            name for name, _ in sorted(
                affinity.items(), key=lambda kv: -kv[1]
            )[: self.group_narrowing_top_groups]
        }
        return [
            entry for entry in entries
            if entry.spec.name in always
            or group_of.get(entry.spec.name) in top_groups
        ]

    def recognize(self, request: RecognitionRequest, taxonomy: Taxonomy) -> StageResult:
        text = request.text.strip()
        lowered = text.lower()
        candidates: list[Candidate] = []

        for entry in self._narrowed(
                self._indexed(taxonomy), taxonomy, text, lowered):
            spec = entry.spec
            if not request.allows(spec.name):
                continue
            level = spec.fast_path_level
            # (score, evidence, match_start or None if negation-exempt)
            hits: list[tuple[float, str, int | None]] = []
            if text in entry.exact:
                # Authored exact utterance: never negation-checked.
                # full/exact direct on it; guarded material cross-
                # fired in self-check, capped for backend review.
                score = GUARDED_CAP if level == "guarded" else 1.0
                hits.append((score, "exact example", None))
            else:
                for example in entry.substring_examples:
                    idx = text.find(example)
                    if idx >= 0:
                        score = GUARDED_CAP if level == "guarded" else 0.96
                        hits.append((score, "example substring", idx))
                        break
            for pattern in spec.patterns:
                m = compile_pattern(pattern, re.IGNORECASE).search(text)
                if m:
                    score = GUARDED_CAP if level == "guarded" else 0.98
                    hits.append((score, f"pattern: {pattern}", m.start()))
            if True:
                keyword_hits = []
                for keyword, keyword_lower in entry.keywords:
                    idx = lowered.find(keyword_lower)
                    if idx >= 0:
                        keyword_hits.append((keyword, idx))
                if keyword_hits:
                    if level in ("full", "exact"):
                        # One keyword hit is a hint, hard-capped
                        # below the execute bar (SINGLE_KEYWORD_CAP);
                        # two or more clear the fast-path bar.
                        # Exact/pattern hits score higher still.
                        score = SINGLE_KEYWORD_CAP \
                            if len(keyword_hits) == 1 else min(
                                0.86 + 0.05 * (len(keyword_hits) - 1),
                                0.95)
                    elif len(keyword_hits) == 1:
                        if len(keyword_hits[0][0]) >= 3:
                            score = GUARDED_KEYWORD_SCORE
                        elif spec.risk == "high":
                            score = GUARDED_KEYWORD_HINT_SCORE
                        else:
                            score = GUARDED_KEYWORD_SHORT_SCORE
                    else:
                        score = min(
                            0.87 + 0.01 * (len(keyword_hits) - 2),
                            GUARDED_CAP)
                    evidence = "keywords: " + ",".join(
                        k for k, _ in keyword_hits)
                    if level != "full":
                        evidence = f"{level} {evidence}"
                    if len(keyword_hits) == 1:
                        df = entry.keyword_df.get(
                            keyword_hits[0][0], 0)
                        if df >= SHARED_STEM_MIN_DF:
                            score = min(score, SHARED_STEM_HINT_SCORE)
                            evidence += f" (shared-stem df={df})"
                    # The keyword evidence is negated only if every
                    # keyword occurrence is; one clean occurrence
                    # keeps it alive.
                    clean = [i for _, i in keyword_hits
                             if not _is_negated(text, i)]
                    hits.append((
                        score, evidence,
                        clean[0] if clean else keyword_hits[0][1]))

            if not hits:
                continue
            live = [
                (score, evidence)
                for score, evidence, start in hits
                if start is None or not _is_negated(text, start)
            ]
            if live:
                best, evidence = max(live)
                if level != "full" and not evidence.startswith(level):
                    evidence = f"{level} {evidence}"
            else:
                best = NEGATED_SCORE
                evidence = "negated: " + max(hits)[1]
            candidates.append(Candidate(spec.name, best, self.name, evidence))

        stage = StageResult(candidates=candidates)
        # Shadow observation field: how the top rule candidate
        # matched (last rule stage of the turn wins).
        top = stage.top()
        set_rule_hit_kind(
            evidence_hit_kind(top.evidence) if top else "none")
        if top is not None \
                and evidence_hit_kind(top.evidence) == "single_kw" \
                and top.confidence == SINGLE_KEYWORD_CAP:
            # Shadow observation: the lone-keyword cap actually
            # bound the top candidate this turn (it would have
            # scored above the execute bar uncapped).
            record_gate("single_kw_capped")
        return stage


    def accepts(self, stage: StageResult) -> bool:
        """FastPathRecognizer contract: is this stage result decisive
        enough that the main backend must not be woken?

        Direct rights by evidence (2026-12-21): whole-utterance
        exact example (full/exact tier) directs; pattern and
        multi-keyword direct only for host-explicit "full" tier
        (unprefixed evidence) or keyword_direct=True; single
        keyword, example-substring, guarded and exact-tier fuzzy
        hits never direct -- they boost into the LLM pool."""
        top = stage.top()
        if top is None:
            return False
        ev = top.evidence or ""
        if ev.startswith("guarded ") or ev.startswith("negated:"):
            return False
        kind = evidence_hit_kind(ev)
        if kind == "single_kw":
            return False
        if ev in ("exact example", "exact exact example"):
            pass  # full/exact verbatim: direct-eligible
        elif ev.startswith("pattern:"):
            pass  # full-tier pattern (tier-prefixed capped below)
        elif kind == "multi_kw" and ev.startswith("keywords:"):
            pass  # full-tier multi-keyword (host-explicit)
        elif self.keyword_direct and kind in ("multi_kw", "exact"):
            pass  # host restored fuzzy direct (substring etc.)
        else:
            return False
        return (
            top.confidence >= self.accept_confidence
            and stage.margin() >= self.accept_margin
        )
