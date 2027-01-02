"""默认独立判断。input_scope="previous" 只允许在前一有效候选集内重排。

review_only 用于粗筛，保留候选并交主后端复核。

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
from dataclasses import dataclass, replace

from ...models import (
    AUTHORITY_NOMINATE_ONLY, AUTHORITY_VETO, Candidate, RecognitionRequest, TraceStep,
    downgrade_authority,
)
from ...taxonomy import UNKNOWN, Taxonomy
from ..base import (
    DEFAULT_MAX_STAGE_CANDIDATES, DIRECT_HIT, GRAY_ZONE, LOW_CONFIDENCE, Recognizer, StageResult,
    prepare_plugins, validate_stage_result)


@dataclass
class Stage:
    """all 使用原请求范围，previous 只对上游有效候选重排。"""
    recognizer: Recognizer
    # Legacy accept bar, ordinary (decision=None) stages only.
    accept_confidence: float = 0.85
    accept_margin: float = 0.10
    input_scope: str = "all"

    def __post_init__(self):
        if self.input_scope not in ("all", "previous"):
            raise ValueError("input_scope must be 'all' or 'previous'")


class CascadeRecognizer:
    name = "cascade"

    def __init__(self, stages: list[Stage], *, review_only: bool = False):
        if not stages:
            raise ValueError("cascade needs at least one stage")
        if stages[0].input_scope == "previous":
            raise ValueError("first stage has no previous candidates")
        self.stages = stages
        self.review_only = review_only
        self.bounded_top_k = (DEFAULT_MAX_STAGE_CANDIDATES
                              if any(s.input_scope == "previous" for s in stages) else None)

    def prepare(self, taxonomy: Taxonomy) -> None:
        prepare_plugins(taxonomy, (s.recognizer for s in self.stages))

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
            if self.bounded_top_k:
                # 旧阶段的扩容尾部不能重新引入精排范围外的工具。
                answers.pop("expand", None)
            if self.review_only:
                nominations = [
                    replace(c, authority=downgrade_authority(c.authority, AUTHORITY_NOMINATE_ONLY), slots={},
                            authority_reason="cascade_review")
                    for c in candidates if c.authority != AUTHORITY_VETO
                    and c.intent in taxonomy and request.allows(c.intent)
                ] if decision != LOW_CONFIDENCE else []
                return StageResult(candidates=nominations, trace=trace,
                                   decision=GRAY_ZONE if nominations else LOW_CONFIDENCE)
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
            req = _isolated_request(request)
            scope = taxonomy
            narrowed = stage.input_scope == "previous"
            feeds_next = (index + 1 < len(self.stages)
                          and self.stages[index + 1].input_scope == "previous")
            if narrowed:
                names = tuple(c.intent for c in candidates
                              if c.authority != AUTHORITY_VETO and c.intent in taxonomy
                              and request.allows(c.intent))
                if not names:
                    trace.append(TraceStep("cascade", "empty previous scope"))
                    continue
                req.allowed_intents = names
                scope = Taxonomy.from_dict({"name": taxonomy.name, "version": taxonomy.version,
                                            "intents": [taxonomy.get(n).to_dict() for n in names]})
            try:
                result = validate_stage_result(
                    stage.recognizer.recognize(req, scope))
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
            if narrowed:
                # 只接受上轮范围内的结果，禁止把越界首选的分数或参数移给次选。
                if (result.decision == LOW_CONFIDENCE or not result.top()
                        or result.top().intent not in names):
                    trace.append(TraceStep("cascade", "rerank unavailable; kept previous"))
                    continue
                caps = {c.intent: c.authority for c in candidates if c.authority}
                result.candidates = [
                    replace(c, authority=downgrade_authority(c.authority, caps[c.intent]))
                    if c.intent in caps and caps[c.intent] != "direct" else c
                    for c in result.candidates if c.intent in names
                ]
                # 保留原始序号，避免跨项引用错位。
                result.intents = [p if p.get("intent") in names else {} for p in result.intents]
                result.decision = result.decision or GRAY_ZONE
                if result.top().authority == AUTHORITY_NOMINATE_ONLY:
                    result.decision = GRAY_ZONE
            if feeds_next and result.decision == LOW_CONFIDENCE:
                if not getattr(stage.recognizer, "bounded_top_k", None):
                    continue
                result.decision = GRAY_ZONE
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
            if result.multi and request.metadata.get("_escalate_multi") and not self.review_only:
                # An explicit compound verdict supersedes earlier single-tool
                # guesses. Never merge argument maps across stages.
                result.trace = trace
                return result

            if (result.decision == DIRECT_HIT and top is not None
                    and top.intent == UNKNOWN
                    and index < len(self.stages) - 1 and not feeds_next):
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

            if feeds_next:
                continue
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
