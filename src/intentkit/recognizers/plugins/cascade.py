"""Cascade: cheap stages first, expensive stage only for the long tail.

Two kinds of stage share one chain:

- Three-state coarse plugins (``decision`` set): thresholds belong to
  the plugin, raw scores are incomparable across plugins, so the
  cascade never re-judges a raw score against ``accept_confidence``.
  ``direct_hit`` stops the chain and passes through as-is;
  ``gray_zone`` / ``low_confidence`` run the next stage when there is
  one, and the final result carries the last decision any stage made.
- Ordinary recognizers (``decision=None``): legacy accept bar --
  clear ``accept_confidence`` + ``accept_margin`` and we stop, miss
  it and the next stage runs.

``slots`` / ``answers`` / ``slots_raw`` merge across stages (later
stage wins per key) and ``multi`` is OR-ed, so nothing a stage
reported is dropped -- including a stage with no candidates but a
decision and/or answers (e.g. BM25 low_confidence + expand tail).
A decision stage's candidates supersede earlier ones even when
empty: the decision and its candidate set are one conclusion, and
pairing a later ``direct_hit`` with an earlier stage's Top-K would
let the engine direct-hit a tool the deciding plugin never named.
An ordinary stage with no candidates keeps the earlier candidates.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from ...models import RecognitionRequest, TraceStep
from ...taxonomy import Taxonomy
from ..base import DIRECT_HIT, Recognizer, StageResult, validate_stage_result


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
        # Trace is per-call, carried in the StageResult (audit #15):
        # no shared mutable state, safe under concurrent recognize().
        trace: list[TraceStep] = []
        candidates = []
        decision = None
        answers: dict = {}
        slots: dict = {}
        slots_raw: dict = {}
        multi = False

        def build() -> StageResult:
            return StageResult(
                candidates=candidates, decision=decision,
                answers=answers, slots=slots, slots_raw=slots_raw,
                trace=trace, multi=multi,
            )

        for stage in self.stages:
            start = time.perf_counter()
            try:
                result = validate_stage_result(
                    stage.recognizer.recognize(request, taxonomy))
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

            if result.candidates or result.decision is not None:
                # A later stage only runs because earlier ones were
                # not decisive, so its judgment supersedes theirs --
                # including an explicit "unknown" and including a
                # decision stage's empty candidate set.
                candidates = result.candidates
            if result.decision is not None:
                decision = result.decision
            answers = {**answers, **result.answers}
            slots = {**slots, **result.slots}
            slots_raw = {**slots_raw, **result.slots_raw}
            multi = multi or result.multi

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

        return build()
