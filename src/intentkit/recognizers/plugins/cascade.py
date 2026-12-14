"""Cascade: cheap stages first, expensive stage only for the long tail.

Each stage has an accept bar (confidence + margin). Clear it and we stop;
miss it and the next stage runs. If no stage clears its bar, the best
result seen so far wins and the policy decides clarify vs fallback.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from ...models import RecognitionRequest, TraceStep
from ...taxonomy import Taxonomy
from ..base import Recognizer, StageResult


@dataclass
class Stage:
    recognizer: Recognizer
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
        best = StageResult()

        for stage in self.stages:
            start = time.perf_counter()
            result = stage.recognizer.recognize(request, taxonomy)
            latency = (time.perf_counter() - start) * 1000
            top = result.top()
            trace.append(
                TraceStep(
                    stage=stage.recognizer.name,
                    detail=(
                        f"top={top.intent} conf={top.confidence:.3f} "
                        f"margin={result.margin():.3f}"
                        if top else "no candidates"
                    ),
                    latency_ms=round(latency, 2),
                )
            )
            if result.candidates:
                # A later stage only runs because earlier ones were not
                # confident enough, so its judgment supersedes theirs --
                # including an explicit "unknown". Slots merge across stages.
                merged = {**best.slots, **result.slots}
                best = StageResult(
                    candidates=result.candidates, slots=merged,
                    trace=trace + list(result.trace),
                )
            elif result.slots:
                best.slots = {**result.slots, **best.slots}
                best.trace = trace + list(result.trace)
            else:
                best.trace = trace + list(result.trace)

            if (
                top
                and top.confidence >= stage.accept_confidence
                and result.margin() >= stage.accept_margin
            ):
                return best

        return best
