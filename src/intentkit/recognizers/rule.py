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
plane confirm/cancel/negation lives outside this stage).

Negation (audit #5): a substring hit inside a negated clause ("我不要
退款") must not fast-path to execute. When every match for an intent is
preceded, within the same clause, by a negation marker, the candidate
is capped below the clarify bar: the engine then defers to the main
backend, and rule-only mode falls back instead of executing. Markers
inside the matched span itself don't count, so intents whose own
phrasing contains a negation word ("取消订单", "别放了", "订单不要了")
are not hurt -- only a negation *before* the match negates it.

"""
from __future__ import annotations

import hashlib
import re
import threading
from collections import deque

from ..feedback import record_gate, set_rule_hit_kind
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

# Negation definitions live in intentkit.language (semantic
# negation and control stop words are separate lists there).
# Alias kept for readability at the call sites below.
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


def _all_keyword_df(all_specs: list[IntentSpec]) -> list[dict]:
    """Cross-intent document frequency per keyword, for all specs.

    Definition (unchanged): df(spec, keyword) counts OTHER specs
    (different name) where the keyword occurs in one of their
    keywords/examples, or one of their keywords occurs inside it.

    The naive form is O(specs^2 x keywords x examples) substring
    scans -- 2.4s cold at 500 tools. This computes the same sets
    with one Aho-Corasick automaton over the distinct keywords:
    scanning every keyword/example text once yields, per keyword,
    the specs whose texts contain it; scanning each keyword once
    yields the specs owning a keyword contained in it. Union
    minus same-name specs is exactly the definition, including
    empty keywords ("" occurs in any text; only "" occurs in "").
    """
    patterns: list[str] = []
    pattern_id: dict[str, int] = {}
    # Spec sets are int bitmasks: union/count stay fast when a
    # shared stem is owned by hundreds of specs.
    owners: list[int] = []          # pattern -> owning spec mask
    empty_owners = 0                # specs owning the "" keyword
    specs_with_text = 0             # specs with any keyword/example
    for i, spec in enumerate(all_specs):
        bit = 1 << i
        if spec.keywords or spec.examples:
            specs_with_text |= bit
        for keyword in spec.keywords:
            if keyword == "":
                empty_owners |= bit
                continue
            pid = pattern_id.get(keyword)
            if pid is None:
                pid = len(patterns)
                pattern_id[keyword] = pid
                patterns.append(keyword)
                owners.append(0)
            owners[pid] |= bit

    # Aho-Corasick build: children / fail / output pattern ids.
    children: list[dict] = [{}]
    fail = [0]
    output: list[list] = [[]]
    for pid, pattern in enumerate(patterns):
        node = 0
        for ch in pattern:
            nxt = children[node].get(ch)
            if nxt is None:
                nxt = len(children)
                children[node][ch] = nxt
                children.append({})
                fail.append(0)
                output.append([])
            node = nxt
        output[node].append(pid)
    queue = deque()
    for nxt in children[0].values():
        queue.append(nxt)
    while queue:
        node = queue.popleft()
        for ch, nxt in children[node].items():
            state = fail[node]
            while state and ch not in children[state]:
                state = fail[state]
            fail[nxt] = children[state].get(ch, 0)
            output[nxt] = output[nxt] + output[fail[nxt]]
            queue.append(nxt)

    def scan(text: str, matched: set) -> None:
        state = 0
        for ch in text:
            nxt = children[state].get(ch)
            while nxt is None and state:
                state = fail[state]
                nxt = children[state].get(ch)
            state = nxt or 0
            if output[state]:
                matched.update(output[state])

    # pattern_matches[pid]: keywords occurring inside this keyword.
    # Scanning a spec's own keyword texts would recompute exactly
    # this, so occurs_in reuses it instead of rescanning.
    pattern_matches: list[set] = []
    for pattern in patterns:
        matched: set = set()
        scan(pattern, matched)
        pattern_matches.append(matched)
    # contained[pid]: specs owning a keyword that occurs inside
    # this keyword ("" keyword owners count for every keyword).
    contained: list[int] = []
    for matched in pattern_matches:
        specs_hit = empty_owners
        for pid in matched:
            specs_hit |= owners[pid]
        contained.append(specs_hit)
    # occurs_in[pid]: specs whose keyword/example text contains it.
    occurs_in: list[int] = [0] * len(patterns)
    for pid, matched in enumerate(pattern_matches):
        for qid in matched:
            occurs_in[qid] |= owners[pid]
    for i, spec in enumerate(all_specs):
        seen: set = set()
        for text in spec.examples:
            if text:
                scan(text, seen)
        bit = 1 << i
        for pid in seen:
            occurs_in[pid] |= bit

    same_name: dict[str, int] = {}
    for i, spec in enumerate(all_specs):
        same_name[spec.name] = same_name.get(spec.name, 0) | (1 << i)
    result: list[dict] = []
    for _i, spec in enumerate(all_specs):
        excluded = same_name[spec.name]
        df: dict[str, int] = {}
        for keyword in spec.keywords:
            if keyword == "":
                mask = specs_with_text | empty_owners
            else:
                pid = pattern_id[keyword]
                mask = occurs_in[pid] | contained[pid]
            df[keyword] = (mask & ~excluded).bit_count()
        result.append(df)
    return result


class _SpecIndex:
    """Precomputed per-spec matching data (audit #15): exact-example
    set, substring-eligible examples, lowercased keywords, and each
    keyword's cross-intent document frequency (shared-stem check).
    Matching semantics are identical to scanning the raw spec
    fields, plus the shared-stem demotion."""

    __slots__ = ("spec", "exact", "substring_examples", "keywords",
                 "keyword_df")

    def __init__(self, spec: IntentSpec, all_specs: list[IntentSpec],
                 keyword_df: dict | None = None):
        self.spec = spec
        self.exact = frozenset(spec.examples)
        self.substring_examples = [e for e in spec.examples if len(e) >= 2]
        # Dedup exact repeats and drop empty keywords: ["退款",
        # "退款"] must not count as multi-keyword evidence, and
        # "" matches every utterance (guard-bypass audit).
        seen_kw: set[str] = set()
        self.keywords = []
        for k in spec.keywords:
            if not k or not k.strip() or k.lower() in seen_kw:
                continue
            seen_kw.add(k.lower())
            self.keywords.append((k, k.lower()))
        if keyword_df is None:
            # Standalone construction: same definition, one spec.
            keyword_df = {}
            for keyword in spec.keywords:
                keyword_df[keyword] = sum(
                    1 for other in all_specs
                    if other.name != spec.name and (
                        any(keyword in k or k in keyword
                            for k in other.keywords)
                        or any(keyword in e for e in other.examples)))
        self.keyword_df = keyword_df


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
        # Single-entry index cache keyed on a content fingerprint
        # of the rule material (高7: id(taxonomy) is reused after a
        # taxonomy is released, so an identity key can false-hit a
        # stale index for a different taxonomy; in-place mutation
        # without touch() was the same hole). Lock-guarded; the
        # index itself is immutable once built.
        self._index_key: str | None = None
        self._index: list[_SpecIndex] = []
        self._index_lock = threading.Lock()

    @staticmethod
    def _fingerprint(all_specs: list[IntentSpec]) -> str:
        """Content fingerprint of everything recognize() reads from
        a spec (name/level/risk/examples/keywords/patterns), same
        shape as plugins.common.seed_fingerprint."""
        parts = []
        for spec in all_specs:
            parts.append("\0".join((
                spec.name, spec.fast_path_level, spec.risk,
                "\x01".join(spec.examples),
                "\x01".join(spec.keywords),
                "\x01".join(spec.patterns),
            )))
        return hashlib.sha256(
            "\x02".join(parts).encode("utf-8")).hexdigest()

    def _indexed(self, taxonomy: Taxonomy) -> list[_SpecIndex]:
        all_specs = taxonomy.all()
        key = self._fingerprint(all_specs)
        with self._index_lock:
            if self._index_key == key:
                return self._index
        # "off" intents route through the main backend only; their
        # weak rules must not misfire. Guarded/exact intents stay
        # in the index with restricted scoring (see recognize()).
        dfs = _all_keyword_df(all_specs)
        index = [
            _SpecIndex(spec, all_specs, dfs[i])
            for i, spec in enumerate(all_specs)
            if spec.fast_path_level != "off"
        ]
        with self._index_lock:
            self._index_key = key
            self._index = index
        return index

    def recognize(self, request: RecognitionRequest, taxonomy: Taxonomy) -> StageResult:
        text = request.text.strip()
        lowered = text.lower()
        candidates: list[Candidate] = []

        for entry in self._indexed(taxonomy):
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
                raw_hits = []
                for keyword, keyword_lower in entry.keywords:
                    idx = lowered.find(keyword_lower)
                    if idx >= 0:
                        raw_hits.append((keyword, idx))
                # Nested/overlapping hits are one piece of
                # evidence: ["退款", "退"] on "退款" is a single
                # keyword mention, not multi (longest span wins).
                keyword_hits = []
                for keyword, idx in sorted(
                        raw_hits, key=lambda h: -len(h[0])):
                    span = (idx, idx + len(keyword))
                    if any(span[0] < k_idx + len(k)
                           and k_idx < span[1]
                           for k, k_idx in keyword_hits):
                        continue
                    keyword_hits.append((keyword, idx))
                keyword_hits.sort(key=lambda h: h[1])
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
