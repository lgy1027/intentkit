"""Deterministic stage: keywords / regex / exact example match.

Handles the high-frequency, fixed-phrasing head of traffic at ~zero cost,
and anything that must never be left to a model (commands, IDs, buttons
already encoded as text, etc.).

Per-intent fast-path levels (IntentSpec.rule_fast_path, assigned by
the enrichment gate): "full" (True) scores as always; "guarded"
material cross-fired in self-check, so only strong evidence counts
and every score is capped at GUARDED_CAP -- below the default
accept bar, so a guarded top candidate never skips the main
backend, while rule-only mode can still execute/clarify on it; a
single 2-char keyword claims at clarify strength only for
low/medium risk (hint-only for high risk: 2-char stems are exactly
what near-synonym intents share). "exact"
material only fires on a verbatim example or a validated pattern.
"off" (False) never matches here (the residual probe still sees
its examples/keywords as second-request signals).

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

from ..groups import resolve_groups
from ..models import Candidate, IntentSpec, RecognitionRequest
from ..slots import compile_pattern
from ..taxonomy import Taxonomy
from .base import StageResult

# Score for a negated rule hit: below DecisionPolicy.clarify_threshold
# (0.45) so it can never execute or even clarify on its own.
NEGATED_SCORE = 0.44

# Guarded/exact tier cap: below the default accept_confidence (0.90)
# so graded material can claim/clarify/execute in rule-only mode but
# never skips main-backend review when one is configured.
GUARDED_CAP = 0.89
# Guarded single-keyword scores: a 3+ char verb phrase is specific
# enough to claim the intent (clarify/execute bars still apply).
# A lone 2-char stem -- exactly what near-synonym intents share,
# often a mined noun (订单/发票) -- may claim a low/medium-risk
# intent at clarify strength (asking is cheap, and it is the only
# signal colloquial short sayings carry), but for a high-risk
# intent it is hint-only below the clarify bar: weak shared stems
# must not claim payments/unlocks/deletes, the main backend (or a
# stronger second signal) decides those.
GUARDED_KEYWORD_SCORE = 0.85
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

_CLAUSE_SPLIT = re.compile(r"[，。；;！？!?、\n]")
# Words containing 不/没 that are not negations; stripped before checking.
_NOT_NEGATION = (
    "不错", "不过", "不但", "不光", "不止", "不仅", "不管", "不论",
    "不然", "不如", "不妨", "不禁", "不由", "不愧", "不免", "不至于",
    "没关系", "没事", "没错", "没问题", "没什么", "没准",
)
_NEGATION = re.compile(
    r"(不要|不想|不用|不许|不准|别再|别|勿|禁止|取消|撤销|停止|不|没)"
)


def _is_negated(text: str, match_start: int) -> bool:
    """True if a negation marker appears shortly before the match,
    within the same clause (so "不是要退款，是查订单" negates 退款
    but not 订单)."""
    clause_start = 0
    for m in _CLAUSE_SPLIT.finditer(text, 0, match_start):
        clause_start = m.end()
    prefix = text[clause_start:match_start][-8:]
    for word in _NOT_NEGATION:
        prefix = prefix.replace(word, "")
    return bool(_NEGATION.search(prefix))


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
    ) -> None:
        self.accept_confidence = accept_confidence
        self.accept_margin = accept_margin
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
                # Graded tiers cap even this below the accept bar:
                # the material as a whole cross-fired in self-check,
                # so the main backend still reviews it.
                score = 1.0 if level == "full" else GUARDED_CAP
                hits.append((score, "exact example", None))
            elif level != "exact":
                for example in entry.substring_examples:
                    idx = text.find(example)
                    if idx >= 0:
                        score = 0.96 if level == "full" else GUARDED_CAP
                        hits.append((score, "example substring", idx))
                        break
            for pattern in spec.patterns:
                m = compile_pattern(pattern, re.IGNORECASE).search(text)
                if m:
                    score = 0.98 if level == "full" else GUARDED_CAP
                    hits.append((score, f"pattern: {pattern}", m.start()))
            if level != "exact":
                keyword_hits = []
                for keyword, keyword_lower in entry.keywords:
                    idx = lowered.find(keyword_lower)
                    if idx >= 0:
                        keyword_hits.append((keyword, idx))
                if keyword_hits:
                    if level == "full":
                        # One keyword hit is a hint (0.86); two or
                        # more clear the fast-path bar. Exact/pattern
                        # hits score higher still.
                        score = min(
                            0.86 + 0.05 * (len(keyword_hits) - 1), 0.95)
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

        return StageResult(candidates=candidates)


    def accepts(self, stage: StageResult) -> bool:
        """FastPathRecognizer contract: is this stage result decisive
        enough that the main backend must not be woken?"""
        top = stage.top()
        return (
            top is not None
            and top.confidence >= self.accept_confidence
            and stage.margin() >= self.accept_margin
        )
