"""Recognizer protocol: the only contract a new backend must satisfy.

Threading: recognize() may be called concurrently on one recognizer
instance (the engine does this when shared across threads), so
implementations must not stash per-call state on ``self`` -- return it
in the StageResult (candidates / slots / trace) instead. The same
holds for recognize_async() under concurrent tasks on one event loop:
no per-call state on ``self``, and never block the loop -- await real
async I/O or offload sync work (the engine runs sync segments on a
bounded thread pool, ``Engine(async_max_workers=...)``).

Timeout semantics: a Python thread cannot be killed, so the engine
does not pretend to. On deadline expiry it sets the turn's
cooperative cancellation flag (``cancel_requested()`` -- long sync
plugins should poll it and bail out), discards the late result
unconditionally (expiry, never executed), and skips queued work
whose turn already timed out. A plugin that ignores the flag keeps
its pool slot until it returns; hard isolation is a host deployment
choice (process pool), not something the framework fakes.

A recognizer reads the request + taxonomy and returns ranked candidates
(and optionally slots it extracted). It does NOT decide the final action;
that is the policy's job. This split is what makes backends swappable.
"""
from __future__ import annotations

import asyncio
import contextvars
import copy
import math
import threading
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, runtime_checkable

from ..models import (
    AUTHORITY_LEVELS,
    AUTHORITY_NOMINATE_ONLY,
    Candidate,
    RecognitionRequest,
    TraceStep,
    downgrade_authority,
)
from ..taxonomy import Taxonomy


def prepare_plugins(taxonomy: Taxonomy, plugins) -> None:
    """仅准备显式支持索引预建的插件。"""
    for plugin in plugins:
        prepare = getattr(plugin, "prepare", None)
        if callable(prepare):
            prepare(taxonomy)

# Per-turn cooperative cancellation + bounded sync executor,
# installed by Engine.recognize_async (contextvars, so concurrent
# turns on one loop each see their own flag; the Event object is
# shared with the worker thread via the copied context).
_CANCEL_EVENT: contextvars.ContextVar = contextvars.ContextVar(
    "intentkit_cancel_event", default=None)
_SYNC_EXECUTOR: contextvars.ContextVar = contextvars.ContextVar(
    "intentkit_sync_executor", default=None)


def cancel_requested() -> bool:
    """True once this turn's deadline expired / task was cancelled.

    Long-running sync plugins (coarse retriever, fast path, sync
    chat_fn) should poll this and return early; the engine has
    already degraded the turn and will discard any late result."""
    event = _CANCEL_EVENT.get()
    return bool(event is not None and event.is_set())


def current_cancel_event() -> Optional[threading.Event]:
    return _CANCEL_EVENT.get()


def _install_turn_async(event, executor):
    return (_CANCEL_EVENT.set(event), _SYNC_EXECUTOR.set(executor))


def _reset_turn_async(tokens) -> None:
    _CANCEL_EVENT.reset(tokens[0])
    _SYNC_EXECUTOR.reset(tokens[1])


async def offload_sync(fn, *args, allow_cancelled: bool = False):
    """Run sync ``fn`` on the turn's bounded pool (engine-installed)
    or the default executor outside a turn. Queued work whose turn
    already timed out is skipped, never run late -- unless
    ``allow_cancelled`` (the deterministic degrade/finalize that
    runs *because* the backend timed out, in bounded grace)."""
    def guarded():
        if cancel_requested() and not allow_cancelled:
            return None
        return fn(*args)
    ctx = contextvars.copy_context()
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        _SYNC_EXECUTOR.get(), ctx.run, guarded)


def _copy_slots(slots: Any) -> dict:
    if not isinstance(slots, dict):
        return {}
    try:
        return copy.deepcopy(slots)
    except Exception:
        return dict(slots)


def copy_candidate(cand: Candidate) -> Candidate:
    """Independent copy handed to plugin code: mutating it (veto ->
    direct, confidence, slots) cannot rewrite the engine's own
    candidate -- the guard-bypass audit's mutate hole."""
    return Candidate(
        intent=cand.intent, confidence=cand.confidence,
        source=cand.source, evidence=cand.evidence,
        slots=_copy_slots(cand.slots), authority=cand.authority,
        authority_reason=cand.authority_reason)


def copy_candidates(candidates: list[Candidate]) -> list[Candidate]:
    return [copy_candidate(c) for c in candidates]


def copy_stage(stage: StageResult) -> StageResult:
    return StageResult(
        candidates=copy_candidates(stage.candidates),
        decision=stage.decision,
        answers=_copy_slots(stage.answers),
        slots=_copy_slots(stage.slots),
        slots_raw=_copy_slots(stage.slots_raw),
        trace=list(stage.trace), multi=stage.multi,
        extracts_slots=stage.extracts_slots is True,
        intents=_copy_parts(stage.intents, None),
        refs=_copy_slots(stage.refs))


def normalize_candidates(candidates: Any) -> list[Candidate]:
    """Defensive normalization for backend output (audit #13): backends
    are not trusted to return sorted, deduplicated, finite scores.
    Drops malformed entries, keeps the best score per intent, sorts
    descending. Applied to every StageResult at construction."""
    best: dict[str, Candidate] = {}
    if not isinstance(candidates, (list, tuple)):
        return []
    for cand in candidates:
        if not isinstance(cand, Candidate):
            continue
        if not isinstance(cand.intent, str) or not cand.intent:
            continue
        conf = cand.confidence
        if isinstance(conf, bool) or not isinstance(conf, (int, float)):
            continue
        if not math.isfinite(conf) or conf < 0.0 or conf > 1.0:
            # Fail-closed: invalid scores are dropped, never
            # clamped into a high-confidence candidate.
            continue
        cand = Candidate(
            intent=cand.intent,
            confidence=float(conf),
            source=cand.source if isinstance(cand.source, str) else "",
            evidence=cand.evidence if isinstance(cand.evidence, str) else "",
            slots=_copy_slots(cand.slots),
            # Unspecified (None) stays unspecified for the engine
            # grant decision; an invalid value is explicit junk and
            # caps at nominate_only, never upgrades.
            authority=(cand.authority
                       if cand.authority is None
                       or cand.authority in AUTHORITY_LEVELS
                       else AUTHORITY_NOMINATE_ONLY),
            authority_reason=(cand.authority_reason
                              if isinstance(cand.authority_reason, str) else ""),
        )
        prev = best.get(cand.intent)
        if prev is None or cand.confidence > prev.confidence:
            best[cand.intent] = cand
    return sorted(best.values(), key=lambda c: c.confidence, reverse=True)


# Step 2 coarse-retrieval three-state conclusion (Step B 定稿).
# Scores are NOT comparable across plugins (cosine vs probability vs
# BM25), so thresholds belong to the plugin and the engine only
# branches on this conclusion -- never on the raw score.
DIRECT_HIT = "direct_hit"          # plugin is sure: skip the LLM
GRAY_ZONE = "gray_zone"            # LLM disambiguates within Top-K
LOW_CONFIDENCE = "low_confidence"  # no trust: LLM sees full scope
STAGE_DECISIONS = (DIRECT_HIT, GRAY_ZONE, LOW_CONFIDENCE)


def _copy_parts(parts: Any, limit: Optional[int]) -> list[dict]:
    # Preserve original positions for 1-based references even when malformed.
    if not isinstance(parts, list):
        return []
    return [_copy_slots(part) for part in parts[:limit]]


@dataclass
class StageResult:
    candidates: list[Candidate] = field(default_factory=list)
    # Three-state conclusion for Step 2 coarse plugins; None for
    # ordinary recognizers (rule / LLM / decision-as-main). The
    # engine may only downgrade it (direct -> gray -> low), never
    # upgrade: a plugin that said gray never becomes a direct hit.
    decision: Optional[str] = None
    # Extra per-call answers (decision-model extra questions etc.).
    # Travels with the result; plugins must not stash it on self.
    answers: dict[str, Any] = field(default_factory=dict)
    slots: dict[str, Any] = field(default_factory=dict)
    # Raw wording behind typed slot values, when the backend supplies
    # it.
    # The engine grounds the raw fragment against the user text.
    slots_raw: dict[str, Any] = field(default_factory=dict)
    # Per-call trace steps travel WITH the result. The old
    # recognizer.last_trace shared attribute crossed traces between
    # concurrent calls on one engine; there is no shared state now.
    trace: list[TraceStep] = field(default_factory=list)
    # True when backend detects multiple distinct intents in one utterance.
    multi: bool = False
    # A mixed cascade must distinguish a classifier-only result from
    # an extractor that deliberately returned no semantic fields.
    extracts_slots: bool = False
    # Ordered semantic proposals, distinct from ranked tool candidates.
    # {intent, text, confidence, slots, refs}. No execution authority.
    intents: list[dict] = field(default_factory=list)
    refs: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.candidates = normalize_candidates(self.candidates)
        if self.decision not in STAGE_DECISIONS:
            self.decision = None
        if not isinstance(self.answers, dict):
            self.answers = {}
        if not isinstance(self.slots, dict):
            self.slots = {}
        if not isinstance(self.slots_raw, dict):
            self.slots_raw = {}
        if not isinstance(self.trace, list):
            self.trace = []
        self.trace = [t for t in self.trace if isinstance(t, TraceStep)]
        if not isinstance(self.intents, list):
            self.intents = []
        if not isinstance(self.refs, dict):
            self.refs = {}
        self.multi = bool(self.multi or self.intents)

    def top(self) -> Candidate | None:
        return self.candidates[0] if self.candidates else None

    def margin(self) -> float:
        if len(self.candidates) < 2:
            return 1.0
        return self.candidates[0].confidence - self.candidates[1].confidence


DEFAULT_MAX_STAGE_CANDIDATES = 16


def validate_stage_result(
    stage: Any, max_candidates: int = DEFAULT_MAX_STAGE_CANDIDATES,
) -> Optional[StageResult]:
    """Unified plugin-boundary gate for every recognizer stage.

    Returns a rebuilt StageResult (candidates re-normalized and
    capped, dict fields copied) or None when the plugin returned
    junk (non-StageResult). Rebuilding matters: a plugin that
    mutates ``stage.candidates`` after construction bypasses
    ``__post_init__`` normalization, so construction-time checks
    alone let NaN candidates through. The cap keeps the funnel
    constant-size: a coarse plugin returning the whole taxonomy
    must not stuff every tool into the LLM prompt."""
    if not isinstance(stage, StageResult):
        return None
    cap = max(1, int(max_candidates))
    return StageResult(
        candidates=normalize_candidates(stage.candidates)[:cap],
        decision=stage.decision,
        answers=_copy_slots(stage.answers),
        slots=_copy_slots(stage.slots),
        slots_raw=_copy_slots(stage.slots_raw),
        trace=list(stage.trace) if isinstance(stage.trace, list) else [],
        multi=bool(stage.multi),
        extracts_slots=stage.extracts_slots is True,
        intents=_copy_parts(stage.intents, cap),
        refs=_copy_slots(stage.refs),
    )


@runtime_checkable
class Recognizer(Protocol):
    name: str

    def recognize(
        self, request: RecognitionRequest, taxonomy: Taxonomy
    ) -> StageResult:
        ...


@runtime_checkable
class AsyncRecognizer(Protocol):
    """Optional async face of a backend. The engine's recognize_async
    prefers recognize_async() when a recognizer provides it; a plain
    sync Recognizer still works there -- the engine offloads its
    recognize() to a thread so the event loop never blocks."""

    name: str

    async def recognize_async(
        self, request: RecognitionRequest, taxonomy: Taxonomy
    ) -> StageResult:
        ...


@runtime_checkable
class FastPathRecognizer(Protocol):
    """Deterministic first stage (rule recognizer by default).

    The Engine depends on this protocol only -- never on a concrete
    fast-path class -- so a small-model classifier or any cheap
    decisive stage can replace the rule recognizer, and
    ``Engine(fast_path=None)`` disables the stage entirely.
    ``accepts`` is the acceptance decision: True means the stage result
    is decisive and the main backend must not be woken. Acceptance
    semantics (thresholds) belong to the implementation.
    """

    name: str
    # Marker: a fast-path recognizer passed as the main recognizer
    # is adopted as the fast path instead of running twice.
    is_fast_path: bool

    def recognize(
        self, request: RecognitionRequest, taxonomy: Taxonomy
    ) -> StageResult:
        ...

    def accepts(self, stage: StageResult) -> bool:
        ...


def validate_calibrated_candidates(
    original: list[Candidate], out: Any,
) -> Optional[list[Candidate]]:
    """Same-set + authority-monotonic gate for calibrator output.

    A calibrator may only rewrite confidences: the intent set must
    be identical (no swaps, additions, drops, or duplicates), scores
    finite in [0, 1], and authority may only stay or weaken --
    including veto -> unspecified, which the host grant would
    otherwise re-stamp direct. Source/evidence/slots are taken from
    the original candidate, never from calibrator output. Returns
    None on any violation; the caller voids the calibration and
    caps authority (fail-closed)."""
    if not isinstance(out, (list, tuple)) or len(out) != len(original):
        return None
    by_intent: dict[str, Candidate] = {}
    for cand in original:
        if cand.intent in by_intent:
            return None
        by_intent[cand.intent] = cand
    seen: set[str] = set()
    result: list[Candidate] = []
    for cand in out:
        if not isinstance(cand, Candidate) or cand.intent in seen:
            return None
        orig = by_intent.get(cand.intent)
        if orig is None:
            return None
        seen.add(cand.intent)
        conf = cand.confidence
        if isinstance(conf, bool) or not isinstance(conf, (int, float)) \
                or not math.isfinite(float(conf)) \
                or not 0.0 <= float(conf) <= 1.0:
            return None
        if orig.authority is None and cand.authority is None:
            authority = None
            reason = orig.authority_reason
        else:
            authority = downgrade_authority(cand.authority, orig.authority)
            reason = (orig.authority_reason
                      if authority == orig.authority
                      else "calibrator_authority_capped"
                      if authority != cand.authority
                      else cand.authority_reason
                      if isinstance(cand.authority_reason, str) else "")
        result.append(Candidate(
            intent=orig.intent, confidence=float(conf),
            source=orig.source, evidence=orig.evidence,
            slots=_copy_slots(orig.slots), authority=authority,
            authority_reason=reason))
    return result


@runtime_checkable
class Calibrator(Protocol):
    """Confidence calibration applied before the policy decides.

    PlattCalibrator (intentkit.tools.calibration) is the default
    implementation; isotonic / temperature variants only need this
    shape. ``describe`` is optional -- when present it feeds the
    calibration trace step verbatim. Output must keep the same
    intent set and may only weaken authority; anything else is
    voided by validate_calibrated_candidates (fail-closed).
    """

    def apply(self, candidates: list[Candidate]) -> list[Candidate]:
        ...
