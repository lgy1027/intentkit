"""Cascade: cheap stages first, expensive stage only for the long tail.

Two kinds of stage share one chain:

- Three-state coarse plugins (``decision`` set): thresholds belong to
  the plugin, raw scores are incomparable across plugins, so the
  cascade never re-judges a raw score against ``accept_confidence``.
  A tool ``direct_hit`` stops the chain and passes through as-is.
  An UNKNOWN ``direct_hit`` (chitchat verdict) does not stop a chain
  that still has stages: lexical zero-overlap must not block a
  semantic plugin from rescuing a short command, so the verdict is
  held pending and stands only if no later stage finds a tool.
  ``gray_zone`` runs the next stage and supersedes earlier
  conclusions. ``low_confidence`` means "this stage cannot narrow"
  -- it never erases an earlier gray Top-K (that narrowing is the
  funnel) and its diagnostic candidates (e.g. a shadow router's)
  never leak into routing over an earlier conclusion.
- Ordinary recognizers (``decision=None``): legacy accept bar --
  clear ``accept_confidence`` + ``accept_margin`` and we stop, miss
  it and the next stage runs.

Session isolation between stages: each stage receives its own
deep copy of the request (a stage mutating state/history/metadata
cannot pollute the next stage or the caller), and ``slots`` /
``slots_raw`` belong to the stage whose candidate conclusion
stands -- when a later stage supersedes the candidates, its
slots replace the earlier stage's instead of merging, so slots
extracted under one intent never feed another stage's tool.
``answers`` still merge (expand tail / extra questions are funnel
guidance, not session state) and ``multi`` is OR-ed; a preserved
conclusion keeps its own expand tail rather than a later
low-confidence stage's. A gray/direct stage's candidates supersede
earlier ones even when empty: the decision and its candidate set
are one conclusion, and pairing a later ``direct_hit`` with an
earlier stage's Top-K would let the engine direct-hit a tool the
deciding plugin never named. An ordinary stage with no candidates
keeps the earlier candidates.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass

from ...models import Candidate, RecognitionRequest, TraceStep
from ...taxonomy import UNKNOWN, Taxonomy
from ..base import (
    DIRECT_HIT, LOW_CONFIDENCE, Recognizer, StageResult,
    validate_stage_result)


@dataclass
class Stage:
    recognizer: Recognizer
    # Legacy accept bar, ordinary (decision=None) stages only.
    accept_confidence: float = 0.85
    accept_margin: float = 0.10


class CascadeRecognizer:
    name = "cascade"

    def __init__(self, stages: list[Stage]):
        if not stages:
            raise ValueError("cascade needs at least one stage")
        self.stages = stages

    def recognize(self, request: RecognitionRequest, taxonomy: Taxonomy) -> StageResult:
        # Trace is per-call, carried in the StageResult:
        # no shared mutable state, safe under concurrent recognize().
        trace: list[TraceStep] = []
        candidates: list[Candidate] = []
        decision = None
        answers: dict = {}
        slots: dict = {}
        slots_raw: dict = {}
        multi = False
        refs: dict = {}
        parts: list[dict] = []
        extracts_slots = False

        def build() -> StageResult:
            return StageResult(
                candidates=candidates, decision=decision,
                answers=answers, slots=slots, slots_raw=slots_raw,
                trace=trace, multi=multi, extracts_slots=extracts_slots, intents=parts, refs=refs,
            )

        # Held UNKNOWN direct-hit awaiting later stages (see the
        # module docstring): (candidates, slots, slots_raw).
        pending_unknown = None
        for index, stage in enumerate(self.stages):
            start = time.perf_counter()
            try:
                result = validate_stage_result(
                    stage.recognizer.recognize(
                        _isolated_request(request), taxonomy))
            except Exception:
                result = None
            if result is None:
                # Junk/exploding stage: empty stage, chain continues
                # (a later stage may still decide).
                trace.append(TraceStep(
                    stage=getattr(stage.recognizer, "name", "stage"),
                    detail="junk/error stage -> empty",
                    latency_ms=round((time.perf_counter() - start) * 1000, 2)))
                continue
            latency = (time.perf_counter() - start) * 1000
            top = result.top()
            trace.append(
                TraceStep(
                    stage=stage.recognizer.name,
                    detail=(
                        f"top={top.intent} conf={top.confidence:.3f} "
                        f"margin={result.margin():.3f} "
                        f"decision={result.decision}"
                        if top else
                        f"no candidates decision={result.decision}"
                    ),
                    latency_ms=round(latency, 2),
                )
            )
            trace.extend(result.trace)
            multi = multi or result.multi
            if result.multi and request.metadata.get("_escalate_multi"):
                # An explicit compound verdict supersedes earlier single-tool
                # guesses. Never merge argument maps across stages.
                result.trace = trace
                return result

            if (result.decision == DIRECT_HIT and top is not None
                    and top.intent == UNKNOWN
                    and index < len(self.stages) - 1):
                # Chitchat verdict held pending: a later semantic
                # stage may still rescue a short command the
                # lexical stage could not see.
                pending_unknown = (
                    result.candidates, dict(result.slots),
                    dict(result.slots_raw))
                candidates, decision = [], None
                slots, slots_raw, refs, parts = {}, {}, {}, []
                extracts_slots = False
                answers = {**answers, **result.answers}
                trace.append(TraceStep(
                    stage=stage.recognizer.name,
                    detail="unknown direct held pending later stages"))
                continue

            if result.decision == LOW_CONFIDENCE and (
                    candidates or decision is not None
                    or pending_unknown is not None):
                # "Cannot narrow" never erases an earlier
                # conclusion, and shadow/diagnostic candidates do
                # not leak into routing. Answers merge except the
                # expand tail, which belongs to the standing
                # conclusion's ranking.
                merged = {**answers, **result.answers}
                if "expand" in answers:
                    merged["expand"] = answers["expand"]
                answers = merged
                trace.append(TraceStep(
                    stage=stage.recognizer.name,
                    detail="low_confidence: earlier conclusion stands"))
                continue

            if result.candidates or result.decision is not None:
                # A later stage only runs because earlier ones were
                # not decisive, so its judgment supersedes theirs --
                # including a gray stage's empty candidate set.
                # Slots are part of that conclusion: replace, never
                # merge across the stage boundary (session
                # isolation).
                candidates = result.candidates
                slots = dict(result.slots)
                slots_raw = dict(result.slots_raw)
                refs, parts = result.refs, result.intents
                extracts_slots = (result.extracts_slots
                                  or getattr(stage.recognizer, "extracts_slots", False) is True)
                pending_unknown = None
            if result.decision is not None:
                decision = result.decision
            answers = {**answers, **result.answers}

            if result.decision == DIRECT_HIT:
                return build()
            if result.decision is not None:
                continue  # gray / low: next stage may do better
            if (
                top
                and top.confidence >= stage.accept_confidence
                and result.margin() >= stage.accept_margin
            ):
                return build()

        if pending_unknown is not None and not candidates \
                and decision is None:
            candidates, slots, slots_raw = pending_unknown
            decision = DIRECT_HIT
        return build()


def _isolated_request(request: RecognitionRequest) -> RecognitionRequest:
    """Per-stage deep copy: stage code is plugin code, and a
    mutation of state/history/metadata must not leak into the
    next stage's session or back to the caller."""
    return RecognitionRequest(
        text=request.text,
        history=copy.deepcopy(request.history),
        state=copy.deepcopy(request.state),
        metadata=copy.deepcopy(request.metadata),
        allowed_intents=request.allowed_intents,
    )
