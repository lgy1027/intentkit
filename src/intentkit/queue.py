"""Multi-intent queue manager: compound result assembly + queue turns.

Extracted from Engine (architecture audit). Owns the queue namespace
of session state (state["queue"]): serialization, blocker delivery,
whole-queue cancel, dependency fill, and folding a blocking item's
single-intent result back into the queue. It does not recognize
anything itself -- ``compound_result_gen`` / ``turn_gen`` yield
("single", text, history, state, metadata) jobs that the Engine
drives through its single-intent pipeline, sync or async, so one
implementation serves both paths.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Callable

from .context import cancel_kind
from .models import (
    Action,
    RecognitionResult,
    SubIntentResult,
    TraceStep,
)
from .multi import has_dependency_marker, segment_valid, weak_split_ok
from .policy import DecisionPolicy
from .slots import extract_slots_detailed, missing_required, validate_slots
from .taxonomy import Taxonomy


class QueueManager:
    def __init__(
        self,
        taxonomy: Taxonomy,
        now_fn: Callable[[], datetime],
        policy: DecisionPolicy | None = None,
    ):
        self.taxonomy = taxonomy
        self.now_fn = now_fn
        # Same policy instance as the engine, so the high-risk
        # always-confirm switch applies identically in the queue.
        self.policy = policy or DecisionPolicy()

    def compound_result_gen(self, text, entries, strong, history, state,
                         metadata, probe_notes=None) -> RecognitionResult:
        """Accept the split, or fall back to single recognition.
        Strong splits keep failed segments as explicit unfulfilled
        items; weak splits were already all-validated per segment."""
        if len(entries) < 2:
            if not entries:
                return (yield ("single", text, history, state, metadata))
            result = entries[0][1]
            if probe_notes:
                result.trace = list(result.trace) + [
                    TraceStep("residual_probe",
                              f"{n['evidence']!r} -> {n['signal_intent']}: "
                              f"{n['outcome']}")
                    for n in probe_notes]
                result.metadata = {**(result.metadata or {}),
                                   "residual_probe": probe_notes}
            return result
        if not any(segment_valid(r) for _p, r in entries):
            return (yield ("single", text, history, state, metadata))
        if not strong and not weak_split_ok(self.taxonomy,
                [p for p, _r in entries], [r for _p, r in entries]):
            return (yield ("single", text, history, state, metadata))
        base = uuid.uuid4().hex[:6]
        items = []
        for i, (segment, result) in enumerate(entries):
            if not segment_valid(result) and i > 0 \
                    and has_dependency_marker(segment) \
                    and items[i - 1][0].intent:
                # Slot-dependency segment: inherits the prerequisite
                # intent; its missing slots wait for that result.
                prev = items[i - 1][0]
                spec = self.taxonomy.get(prev.intent)
                extracted = {}
                if spec is not None:
                    extracted = {
                        n: v for n, (v, _r, _s) in
                        extract_slots_detailed(
                            spec, segment, self.now_fn()).items()}
                missing = missing_required(spec, extracted) if spec else []
                sub = SubIntentResult(
                    id=f"{base}-{i + 1}", text=segment, intent=prev.intent,
                    confidence=prev.confidence, action=Action.CLARIFY,
                    slots=extracted, missing_slots=missing,
                    depends_on=prev.id, pending_slots=list(missing),
                )
                flow = {
                    "active_intent": prev.intent, "slots": extracted,
                    "missing_slots": missing,
                    "awaiting_slot": missing[0] if missing else None,
                    "confidence": prev.confidence, "attempts": 0,
                }
                items.append((sub, flow))
                continue
            sub = SubIntentResult(
                id=f"{base}-{i + 1}", text=segment, intent=result.intent,
                confidence=result.confidence, action=result.action,
                slots=result.slots, slots_raw=result.slots_raw,
                missing_slots=result.missing_slots,
                clarify_question=result.clarify_question,
            )
            if i > 0 and result.missing_slots \
                    and has_dependency_marker(segment):
                sub.depends_on = items[i - 1][0].id
                sub.pending_slots = list(result.missing_slots)
            flow = result.next_state
            spec = self.taxonomy.get(sub.intent)
            if spec is not None and sub.action == Action.EXECUTE \
                    and self.policy.needs_confirm(spec, sub.confidence):
                sub.action = Action.CONFIRM
                sub.clarify_question = f"确认要执行「{spec.label}」吗?"
                flow = {"pending_confirm": {
                    "intent": sub.intent, "slots": sub.slots,
                    "confidence": sub.confidence}}
            items.append((sub, flow))
        items = self._inherit_across_items(items)
        trace = [TraceStep(
            "multi", f"split into {len(items)} segments: "
            + ", ".join(s.intent or "unknown" for s, _f in items))]
        trace += [
            TraceStep("residual_probe",
                      f"{n['evidence']!r} -> {n['signal_intent']}: "
                      f"{n['outcome']}")
            for n in (probe_notes or [])]
        return self.queue_result(
            items, trace, completed=[],
            metadata_extra=({"residual_probe": probe_notes}
                            if probe_notes else None))

    # ---------------------------------------------------------- queue
    @staticmethod
    def _serialize_item(sub: SubIntentResult, flow_state: dict) -> dict:
        return {**sub.to_dict(), "flow_state": flow_state or {}}

    @staticmethod
    def _deserialize_queue(state: dict):
        queue = state.get("queue") or {}
        items = []
        for raw in queue.get("items") or []:
            if not isinstance(raw, dict) or not raw.get("id"):
                continue
            flow = raw.get("flow_state")
            items.append((SubIntentResult.from_dict(raw),
                          flow if isinstance(flow, dict) else {}))
        completed = queue.get("completed")
        return items, completed if isinstance(completed, list) else []

    def queue_result(self, items, trace, completed,
                      metadata_extra=None) -> RecognitionResult:
        """Deliver items up to the first blocker (clarify/confirm/
        human); the rest ride in next_state["queue"]."""
        blocker = next(
            (i for i, (s, _f) in enumerate(items)
             if s.action in (Action.CLARIFY, Action.CONFIRM, Action.HUMAN)),
            None)
        # All sub-intents are visible upfront (the caller sees the
        # whole plan and every unfulfilled item); only EXECUTE items
        # BEFORE the blocker may run now.
        visible = items
        remaining = items[blocker:] if blocker is not None else []
        done_ids = completed + [s.id for s, _f in items[:blocker]] \
            if blocker is not None else completed + [s.id for s, _f in items]
        first = visible[0][0]
        if blocker is not None:
            action = items[blocker][0].action
            question = items[blocker][0].clarify_question
            if question and blocker > 0:
                spec = self.taxonomy.get(items[blocker][0].intent)
                label = spec.label if spec else items[blocker][0].intent
                if label and label not in question:
                    question = f"关于「{label}」:{question}"
            next_state = {"queue": {
                "items": [self._serialize_item(s, f) for s, f in remaining],
                "completed": done_ids,
            }}
        else:
            action = Action.EXECUTE if any(
                s.action == Action.EXECUTE for s, _f in visible) \
                else Action.FALLBACK
            question = None
            last = next((s for s, _f in reversed(visible)
                         if s.action == Action.EXECUTE), None)
            next_state = ({"last_intent": last.intent,
                           "last_slots": last.slots,
                           "last_confidence": last.confidence}
                          if last else {})
        metadata = {
            "queue_completed": done_ids,
            "unfulfilled": [s.id for s, _f in visible
                            if s.action == Action.FALLBACK],
        }
        if metadata_extra:
            metadata.update(metadata_extra)
        return RecognitionResult(
            intent=first.intent, confidence=first.confidence,
            action=action, slots=first.slots, slots_raw=first.slots_raw,
            missing_slots=(items[blocker][0].missing_slots
                           if blocker is not None else first.missing_slots),
            intents=[s for s, _f in visible],
            clarify_question=question, source="multi",
            next_state=next_state, trace=trace, metadata=metadata,
        )

    def _inherit_across_items(self, items):
        """Slot inheritance across queue items by name: a later
        item missing a required slot an earlier item already
        established （这单评价五星 -> order_id from the invoice item)
        inherits it instead of re-asking. Completing an item this
        way re-enters the same action rules: high-risk confirms,
        confident low-risk executes, otherwise it stays clarify
        with its collecting flow updated."""
        pool: dict = {}
        out = []
        for sub, flow in items:
            if sub.missing_slots and pool:
                spec = self.taxonomy.get(sub.intent)
                inherited = {
                    n: pool[n] for n in sub.missing_slots if n in pool}
                if spec is not None and inherited:
                    sub.slots = validate_slots(
                        spec, {**sub.slots, **inherited})
                    sub.missing_slots = missing_required(spec, sub.slots)
                    sub.pending_slots = [
                        n for n in sub.pending_slots if n not in sub.slots]
                    if not sub.missing_slots \
                            and sub.action == Action.CLARIFY:
                        if self.policy.needs_confirm(spec, sub.confidence):
                            sub.action = Action.CONFIRM
                            sub.clarify_question = \
                                f"确认要执行「{spec.label}」吗?"
                            flow = {"pending_confirm": {
                                "intent": sub.intent, "slots": sub.slots,
                                "confidence": sub.confidence}}
                        elif sub.confidence >= \
                                self.policy.execute_threshold:
                            sub.action = Action.EXECUTE
                            sub.clarify_question = None
                            flow = {"last_intent": sub.intent,
                                    "last_slots": sub.slots,
                                    "last_confidence": sub.confidence}
                    elif sub.missing_slots and isinstance(flow, dict) \
                            and flow.get("active_intent") == sub.intent:
                        flow = {**flow, "slots": sub.slots,
                                "missing_slots": sub.missing_slots,
                                "awaiting_slot": sub.missing_slots[0]}
            pool.update(sub.slots or {})
            out.append((sub, flow))
        return out

    def precheck(self, text, state, metadata):
        """Whole-queue cancel + dependency fill. Returns a finished
        result, or (items, completed) to continue processing."""
        items, completed = self._deserialize_queue(state)
        if not items:
            return None, items, completed
        if cancel_kind(text) == "cancel":
            for sub, _f in items:
                sub.action = Action.FALLBACK
                sub.clarify_question = None
            result = RecognitionResult(
                intent=None, confidence=0.95, action=Action.FALLBACK,
                intents=[s for s, _f in items], source="multi",
                next_state={},
                trace=[TraceStep("multi", "whole queue cancelled")],
                metadata={"cancelled_queue": [s.id for s, _f in items],
                          "queue_completed": completed,
                          "unfulfilled": [s.id for s, _f in items]},
            )
            return result, items, completed
        fill = (metadata or {}).get("queue_fill")
        if isinstance(fill, dict):
            for sub, _f in items:
                values = fill.get(sub.id)
                if isinstance(values, dict) and values:
                    sub.slots = {**sub.slots, **values}
                    sub.missing_slots = [m for m in sub.missing_slots
                                         if m not in sub.slots]
                    sub.pending_slots = [m for m in sub.pending_slots
                                         if m not in sub.slots]
                    if not sub.missing_slots \
                            and sub.action == Action.CLARIFY:
                        spec = self.taxonomy.get(sub.intent)
                        if spec is not None and self.policy.needs_confirm(
                                spec, sub.confidence):
                            sub.action = Action.CONFIRM
                            sub.clarify_question = \
                                f"确认要执行「{spec.label}」吗?"
                        else:
                            sub.action = Action.EXECUTE
                            sub.clarify_question = None
        if not text.strip():
            # Dependency fill (or a bare resume): advance without
            # consuming a user utterance.
            return self.queue_result(
                items, [TraceStep("multi", "queue resumed")], completed), \
                items, completed
        return None, items, completed

    def turn_finish(self, items, completed, single, trace):
        """Fold the single-intent result for the blocking item back
        into the queue: resolved/cancelled -> advance; still blocked
        -> stay; a different intent -> topic switch, queue dropped
        explicitly (never silently)."""
        current, _flow = items[0]
        clarify_options = []
        flow = items[0][1]
        pending = flow.get("pending_clarify") if isinstance(flow, dict) else None
        if isinstance(pending, dict):
            clarify_options = [c.get("intent") for c in
                               pending.get("candidates") or []
                               if isinstance(c, dict)]
        cancelled = (single.metadata or {}).get("cancelled_intent")
        if cancelled == current.intent or (
                single.intent is None and single.action == Action.FALLBACK
                and single.source == "state"):
            # Confirm denied / flow abandoned: only this item dies.
            current.action = Action.FALLBACK
            current.clarify_question = None
            trace.append(TraceStep(
                "multi", f"{current.id} cancelled, queue continues"))
            return self.queue_result(items, trace, completed)
        if single.intent == current.intent \
                or single.intent in clarify_options:
            updated = SubIntentResult(
                id=current.id, text=current.text, intent=single.intent,
                confidence=single.confidence, action=single.action,
                slots=single.slots, slots_raw=single.slots_raw,
                missing_slots=single.missing_slots,
                clarify_question=single.clarify_question,
                depends_on=current.depends_on,
                pending_slots=[m for m in current.pending_slots
                               if m not in single.slots],
            )
            return self.queue_result(
                self._inherit_across_items(
                    [(updated, single.next_state)] + items[1:]),
                trace, completed)
        if single.intent is None and single.action == Action.FALLBACK:
            # Reply not understood and not an answer: stay on the
            # blocker and re-ask rather than dropping the queue.
            trace.append(TraceStep("multi", "reply not an answer; re-ask"))
            return self.queue_result(items, trace, completed)
        single.metadata = {**(single.metadata or {}),
                           "dropped_queue": [s.id for s, _f in items],
                           "queue_completed": completed}
        return single

    def turn_gen(self, text, history, state, metadata):
        """One queue turn. Yields a ("single", ...) job for the
        blocking item; returns the folded queue result."""
        result, items, completed = self.precheck(text, state, metadata)
        if result is not None:
            return result
        if not items:
            return (yield ("single", text, history, {}, metadata))
        single = yield ("single", text, history, items[0][1], metadata)
        return self.turn_finish(
            items, completed, single,
            [TraceStep("multi", f"queue turn on {items[0][0].id}")])
