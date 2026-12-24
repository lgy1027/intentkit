"""Recognizer protocol: the only contract a new backend must satisfy.

Threading: recognize() may be called concurrently on one recognizer
instance (the engine does this when shared across threads), so
implementations must not stash per-call state on ``self`` -- return it
in the StageResult (candidates / slots / trace) instead. The same
holds for recognize_async() under concurrent tasks on one event loop:
no per-call state on ``self``, and never block the loop -- await real
async I/O or offload sync work with asyncio.to_thread.

A recognizer reads the request + taxonomy and returns ranked candidates
(and optionally slots it extracted). It does NOT decide the final action;
that is the policy's job. This split is what makes backends swappable.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, runtime_checkable

from ..models import (
    AUTHORITY_LEVELS,
    AUTHORITY_NOMINATE_ONLY,
    Candidate,
    RecognitionRequest,
    TraceStep,
)
from ..taxonomy import Taxonomy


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
            slots=cand.slots if isinstance(cand.slots, dict) else {},
            # Unspecified (None) stays unspecified for the engine
            # grant decision; an invalid value is explicit junk and
            # caps at nominate_only, never upgrades (P0-A).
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
    # it (LLM {"raw": "明天下午三点", "value": "2026-12-14T15:00"}).
    # The engine grounds the raw fragment against the user text.
    slots_raw: dict[str, Any] = field(default_factory=dict)
    # Per-call trace steps travel WITH the result (audit #15). The old
    # recognizer.last_trace shared attribute crossed traces between
    # concurrent calls on one engine; there is no shared state now.
    trace: list[TraceStep] = field(default_factory=list)
    # True when backend detects multiple distinct intents in one utterance.
    multi: bool = False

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
        self.multi = bool(self.multi)

    def top(self) -> Candidate | None:
        return self.candidates[0] if self.candidates else None

    def margin(self) -> float:
        if len(self.candidates) < 2:
            return 1.0
        return self.candidates[0].confidence - self.candidates[1].confidence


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


@runtime_checkable
class Calibrator(Protocol):
    """Confidence calibration applied before the policy decides.

    PlattCalibrator (intentkit.tools.calibration) is the default
    implementation; isotonic / temperature variants only need this
    shape. ``describe`` is optional -- when present it feeds the
    calibration trace step verbatim.
    """

    def apply(self, candidates: list[Candidate]) -> list[Candidate]:
        ...
