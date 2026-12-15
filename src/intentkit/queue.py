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

import re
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

# Hard cap on queued sub-intents. Beyond this the compound request
# is more than one user turn can safely carry: overflow items are
# returned as explicit unfulfilled FALLBACK entries, never queued
# silently and never executed.
MAX_QUEUE_DEPTH = 3
_BLOCKERS = (Action.CLARIFY, Action.CONFIRM, Action.HUMAN)
# Utterances that signal the in-flight item finished / move on.
_PROGRESSION = re.compile(
    r"(看完了|查完了|好了|完成了|接下来|下一个|继续|也[^，。；;]{0,6}了|"
    r"已[^，。；;]{0,6}|呢[？?]?$)")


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
                         metadata, probe_notes=None,
                         whole_result=None) -> RecognitionResult:
        """Accept the split, or fall back to single recognition.
        Strong splits keep failed segments as explicit unfulfilled
        items; weak splits were already all-validated per segment.
        Whole-first callers pass ``whole_result`` so a rejected
        split reuses it instead of re-recognizing the utterance."""
        if len(entries) < 2:
            if not entries:
                if whole_result is not None:
                    return whole_result
                return (yield ("single", text, history, state, metadata))
            result = entries[0][1]
            # Compound margin exemption, unsplit form: the whole
            # utterance clarified only because Top-2 are close, and
            # the runner-up's own keyword/example evidence is in the
            # text -- that is a second request, not ambiguity.
            # Queue [head execute/confirm, runner clarify]; a
            # runner-up with no textual evidence still clarifies.
            if result.action == Action.CLARIFY \
                    and not result.missing_slots \
                    and result.intent \
                    and result.confidence \
                    >= self.policy.execute_threshold \
                    and self.policy.is_ambiguous(result.candidates):
                ranked = [c for c in result.candidates
                          if c.intent and c.intent != "unknown"]
                if len(ranked) >= 2 \
                        and ranked[0].intent == result.intent \
                        and ranked[1].intent != result.intent:
                    runner_spec = self.taxonomy.get(ranked[1].intent)
                    head_spec0 = self.taxonomy.get(result.intent)
                    head_surface = set(
                        [head_spec0.label] + list(head_spec0.keywords)
                        + list(head_spec0.examples)) \
                        if head_spec0 else set()
                    evidence = [
                        w for w in ([runner_spec.label]
                                    + list(runner_spec.keywords)
                                    + list(runner_spec.examples))
                        if w and len(w) >= 2 and w in text
                        and w not in head_surface] \
                        if runner_spec else []
                    if not evidence and runner_spec:
                        # Bigram evidence: "这单评价五星" shares
                        # 评价 with submit_review's surface even
                        # though no full keyword appears verbatim.
                        surface = "".join(
                            [runner_spec.label]
                            + list(runner_spec.keywords)
                            + list(runner_spec.examples))
                        head_text = "".join(head_surface)
                        bigrams = {
                            surface[i:i + 2]
                            for i in range(len(surface) - 1)
                            if surface[i:i + 2] in text
                            and surface[i:i + 2] not in head_text}
                        if len(bigrams) >= 2:
                            evidence = sorted(bigrams)
                    if evidence:
                        head_spec = self.taxonomy.get(result.intent)
                        head_action = Action.CONFIRM if (
                            head_spec is not None
                            and self.policy.needs_confirm(
                                head_spec, result.confidence)) \
                            else Action.EXECUTE
                        base = uuid.uuid4().hex[:6]
                        head = SubIntentResult(
                            id=f"{base}-1", text=text,
                            intent=result.intent,
                            confidence=result.confidence,
                            action=head_action, slots=result.slots,
                            slots_raw=result.slots_raw,
                            missing_slots=[],
                            clarify_question=(
                                f"确认要执行「{head_spec.label}」吗?"
                                if head_action == Action.CONFIRM
                                and head_spec else None))
                        head_flow = {"pending_confirm": {
                            "intent": result.intent,
                            "slots": result.slots,
                            "confidence": result.confidence}} \
                            if head_action == Action.CONFIRM else {
                            "last_intent": result.intent,
                            "last_slots": result.slots,
                            "last_confidence": result.confidence}
                        runner_slots = {}
                        if runner_spec is not None:
                            runner_slots = {
                                n: v for n, (v, _r, _s) in
                                extract_slots_detailed(
                                    runner_spec, text,
                                    self.now_fn()).items()}
                            for slot in runner_spec.required_slots():
                                if slot.name not in runner_slots \
                                        and slot.name in result.slots:
                                    runner_slots[slot.name] = \
                                        result.slots[slot.name]
                            from .slots import validate_slots as _vs
                            runner_slots = _vs(
                                runner_spec, runner_slots)
                        runner_missing = missing_required(
                            runner_spec, runner_slots) \
                            if runner_spec else []
                        runner = SubIntentResult(
                            id=f"{base}-2", text=text,
                            intent=ranked[1].intent,
                            confidence=ranked[1].confidence,
                            action=Action.CLARIFY,
                            slots=runner_slots,
                            missing_slots=runner_missing,
                            clarify_question=(
                                f"你是不是还想{runner_spec.label}?"
                                if runner_spec else None))
                        runner_flow = {"pending_clarify": {
                            "candidates": [{
                                "intent": ranked[1].intent,
                                "confidence": ranked[1].confidence,
                                "slots": runner_slots}],
                            "text": text},
                            "clarify_candidates": [{
                                "intent": ranked[1].intent,
                                "confidence": ranked[1].confidence,
                                "slots": runner_slots}],
                            "clarify_origin_text": text}
                        trace = [TraceStep(
                            "multi",
                            "margin exemption: runner-up "
                            f"{ranked[1].intent} evidence "
                            f"{evidence[0]!r} in text -> queued")]
                        allowed = (metadata or {}).get(
                            "allowed_intents")
                        return self.queue_result(
                            [(head, head_flow),
                             (runner, runner_flow)],
                            trace, completed=[],
                            allowed=set(allowed) if isinstance(
                                allowed, (list, tuple)) else None)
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
            if whole_result is not None:
                return whole_result
            return (yield ("single", text, history, state, metadata))
        if not strong and not weak_split_ok(self.taxonomy,
                [p for p, _r in entries], [r for _p, r in entries]):
            if whole_result is not None:
                return whole_result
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
        items = self._margin_exemption(items, entries)
        items = self._inherit_across_items(
            items, state=state, metadata=metadata)
        overflow_ids = []
        if len(items) > MAX_QUEUE_DEPTH:
            overflow = items[MAX_QUEUE_DEPTH:]
            items = items[:MAX_QUEUE_DEPTH]
            for sub, _flow in overflow:
                sub.action = Action.FALLBACK
                sub.status = "fallback"
                sub.clarify_question = None
                overflow_ids.append(sub.id)
            items = items + overflow
        trace = [TraceStep(
            "multi", f"split into {len(items)} segments: "
            + ", ".join(s.intent or "unknown" for s, _f in items))]
        trace += [
            TraceStep("residual_probe",
                      f"{n['evidence']!r} -> {n['signal_intent']}: "
                      f"{n['outcome']}")
            for n in (probe_notes or [])]
        extra = {}
        if probe_notes:
            extra["residual_probe"] = probe_notes
        if overflow_ids:
            extra["queue_overflow"] = overflow_ids
        allowed = (metadata or {}).get("allowed_intents")
        return self.queue_result(
            items, trace, completed=[],
            metadata_extra=extra or None,
            allowed=set(allowed)
            if isinstance(allowed, (list, tuple)) else None)

    # ---------------------------------------------------------- queue
    @staticmethod
    def _serialize_item(sub: SubIntentResult, flow_state: dict) -> dict:
        return {**sub.to_dict(), "flow_state": flow_state or {}}

    @staticmethod
    def _deserialize_queue(state: dict):
        queue = state.get("queue") or {}
        items = []
        for raw in (queue.get("items") or [])[:MAX_QUEUE_DEPTH]:
            if not isinstance(raw, dict) or not raw.get("id"):
                continue
            flow = raw.get("flow_state")
            items.append((SubIntentResult.from_dict(raw),
                          flow if isinstance(flow, dict) else {}))
        completed = queue.get("completed")
        in_flight = queue.get("in_flight")
        return (items,
                completed if isinstance(completed, list) else [],
                in_flight if isinstance(in_flight, list) else [])

    @staticmethod
    def _apply_allowed(items, allowed) -> list[str]:
        """Demote disallowed queue items to explicit fallback.
        Returns revoked intent names. A revoked item is never
        delivered as execute/confirm/clarify and never rides in
        state as a pending flow."""
        revoked = []
        if allowed is None:
            return revoked
        for sub, _flow in items:
            if sub.intent and sub.intent not in allowed \
                    and sub.action != Action.FALLBACK:
                revoked.append(sub.intent)
                sub.action = Action.FALLBACK
                sub.status = "fallback"
                sub.clarify_question = None
        return revoked

    def queue_result(self, items, trace, completed,
                      metadata_extra=None, top_index=0,
                      in_flight=None, allowed=None) -> RecognitionResult:
        """Deliver the queue head; gate ONLY on queue[0].

        Head-independent gating (multi-turn attribution): a low-risk
        EXECUTE head must not be reported as confirm/clarify merely
        because a later item blocks -- the caller runs the head now
        and the blocker question is asked when it becomes the head.
        EXECUTE items delivered before the first blocker are marked
        in_flight (delivered, completion not yet signalled) and ride
        in state until the caller signals queue_done / progression;
        the remaining depth is exposed in state and metadata.
        ``top_index`` is the item the top-level intent/action describe:
        0 for a fresh compound, the next pending item after a queue
        turn resolves the previous head.
        """
        # Depth cap on what may ride in state (visible overflow was
        # already demoted to fallback by compound_result_gen).
        revoked = self._apply_allowed(items, allowed)
        if revoked:
            trace = list(trace) + [TraceStep(
                "allowed_intents",
                f"revoked queued intent(s): {revoked}")]
            metadata_extra = {
                **(metadata_extra or {}),
                "allowed_intents_revoked": revoked}
        visible = items
        blocker = next(
            (i for i, (s, _f) in enumerate(visible)
             if s.action in _BLOCKERS), None)
        delivered = visible if blocker is None else visible[:blocker]
        remaining = [] if blocker is None else visible[blocker:]
        remaining = remaining[:MAX_QUEUE_DEPTH]
        flight = list(in_flight or [])
        for sub, _f in delivered:
            if sub.action == Action.EXECUTE:
                sub.status = "in_flight"
                if sub.id not in flight:
                    flight.append(sub.id)
            elif sub.action == Action.FALLBACK:
                sub.status = "fallback"
        for sub, _f in remaining:
            if sub.status not in ("in_flight", "fallback"):
                sub.status = "pending"
        done_ids = list(completed)
        top_index = max(0, min(top_index, len(visible) - 1)) if visible else 0
        first = visible[top_index][0] if visible else SubIntentResult(id="main")
        action = first.action
        question = first.clarify_question \
            if action in _BLOCKERS else None
        if question and top_index > 0:
            spec = self.taxonomy.get(first.intent)
            label = spec.label if spec else first.intent
            if label and label not in question:
                question = f"关于「{label}」:{question}"
        last = next((s for s, _f in reversed(visible)
                     if s.action == Action.EXECUTE), None)
        next_state: dict[str, Any] = {}
        if last is not None:
            next_state.update({
                "last_intent": last.intent, "last_slots": last.slots,
                "last_confidence": last.confidence})
        if remaining or flight:
            next_state["queue"] = {
                "items": [self._serialize_item(s, f) for s, f in remaining],
                "completed": done_ids,
                "in_flight": flight,
                "remaining": len(remaining),
                "depth": len(remaining) + len(flight),
            }
        metadata = {
            "queue_completed": done_ids,
            "queue_in_flight": flight,
            "queue_remaining": len(remaining),
            "queue_depth": len(remaining) + len(flight),
            "unfulfilled": [s.id for s, _f in visible
                            if s.action == Action.FALLBACK],
        }
        if metadata_extra:
            metadata.update(metadata_extra)
        return RecognitionResult(
            intent=first.intent, confidence=first.confidence,
            action=action, slots=first.slots, slots_raw=first.slots_raw,
            missing_slots=first.missing_slots,
            intents=[s for s, _f in visible],
            clarify_question=question, source="multi",
            next_state=next_state, trace=trace, metadata=metadata,
        )

    # Slot-name families for cross-clause shared entities: the
    # first clause establishes 明天/北京， the second clause's tool
    # calls the same entity start_date/to_city. Conservative,
    # direction-aware families only (origin never fills
    # destination); inheritance requires a unique pool value.
    _SLOT_FAMILIES = (
        frozenset({"date", "start_date", "depart_date",
                   "travel_date", "check_in_date", "begin_date",
                   "service_date"}),
        frozenset({"time", "start_time", "depart_time",
                   "departure_time"}),
        frozenset({"to_city", "destination", "destination_city",
                   "arrival_city", "city"}),
        frozenset({"from_city", "origin", "origin_city",
                   "departure_city"}),
        frozenset({"amount", "money", "price", "total_amount"}),
        frozenset({"order_id", "order_no", "order_number"}),
        frozenset({"document_id", "title", "keyword", "file_name"}),
    )

    def _margin_exemption(self, items, entries):
        """Compound margin exemption (v0.4.1): once a split is
        accepted, the head item must not be clarify-blocked merely
        because its Top-2 competitor is the queue's own second
        request -- that competitor is already queued, it is not
        ambiguity evidence. Exemption is narrow: only when the
        runner-up intent sits in queue[1:], slots are complete,
        and absolute confidence clears the execute bar. A third
        party outside the queue still clarifies; high-risk heads
        still confirm (needs_confirm untouched)."""
        if len(items) < 2:
            return items
        later_intents = {s.intent for s, _f in items[1:] if s.intent}
        out = []
        for i, (sub, flow) in enumerate(items):
            result = entries[i][1] if i < len(entries) else None
            candidates = list(getattr(result, "candidates", []) or [])
            ranked = [c for c in candidates
                      if c.intent and c.intent != "unknown"]
            if sub.action == Action.CLARIFY \
                    and not sub.missing_slots \
                    and len(ranked) >= 2 \
                    and ranked[0].intent == sub.intent \
                    and ranked[1].intent in later_intents \
                    and ranked[1].intent != sub.intent \
                    and self.policy.is_ambiguous(candidates) \
                    and sub.confidence \
                    >= self.policy.execute_threshold:
                spec = self.taxonomy.get(sub.intent)
                if spec is not None and self.policy.needs_confirm(
                        spec, sub.confidence):
                    sub.action = Action.CONFIRM
                    sub.clarify_question = \
                        f"确认要执行「{spec.label}」吗?"
                    flow = {"pending_confirm": {
                        "intent": sub.intent, "slots": sub.slots,
                        "confidence": sub.confidence}}
                else:
                    sub.action = Action.EXECUTE
                    sub.clarify_question = None
                    flow = {"last_intent": sub.intent,
                            "last_slots": sub.slots,
                            "last_confidence": sub.confidence}
            out.append((sub, flow))
        return out

    def _inherit_across_items(self, items, state=None, metadata=None):
        """Slot inheritance across queue items: a later item
        missing a required slot an earlier item already established
        （这单评价五星 -> order_id from the invoice item) inherits it
        instead of re-asking. Three sources, in order: same slot
        name, same slot-name family （明天/北京 shared across
        clauses under different parameter names), and extraction
        from earlier segment wording with this item's slot
        definitions (the shared entity was said once, in clause
        one). Completing an item this way re-enters the same
        action rules: high-risk confirms, confident low-risk
        executes, otherwise it stays clarify with its collecting
        flow updated."""
        # Unified pool order (v0.4.1): item's own extraction >
        # earlier queue items (compound-shared, updated below) >
        # recent_entities (seeded here, lowest).
        pool: dict = {}
        if isinstance(state, dict):
            for entity in state.get("recent_entities") or []:
                if isinstance(entity, dict) and entity.get("type"):
                    pool[entity["type"]] = entity.get("value")
        supplied = (metadata or {}).get("context_entities") \
            if isinstance(metadata, dict) else None
        if isinstance(supplied, list):
            for entity in supplied:
                if isinstance(entity, dict) and entity.get("type"):
                    pool[entity["type"]] = entity.get("value")
        prior_texts: list[str] = []
        out = []
        for sub, flow in items:
            if sub.missing_slots and (pool or prior_texts):
                spec = self.taxonomy.get(sub.intent)
                inherited = {
                    n: pool[n] for n in sub.missing_slots if n in pool}
                if spec is not None:
                    for name in sub.missing_slots:
                        if name in inherited:
                            continue
                        family = next(
                            (f for f in self._SLOT_FAMILIES
                             if name in f), None)
                        if family:
                            values = {pool[n] for n in family
                                      if n in pool}
                            if len(values) == 1:
                                inherited[name] = values.pop()
                    still = [n for n in sub.missing_slots
                             if n not in inherited]
                    if still and prior_texts:
                        detailed = extract_slots_detailed(
                            spec, "，".join(prior_texts),
                            self.now_fn())
                        for name in still:
                            if name in detailed:
                                inherited[name] = detailed[name][0]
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
            if sub.text:
                prior_texts.append(sub.text)
            out.append((sub, flow))
        return out

    def precheck(self, text, state, metadata):
        """Whole-queue cancel, dependency fill, completion signals.

        Advance signals are explicit: ``metadata["queue_done"]``
        (ids the caller finished), ``metadata["queue_advance"]``
        (truthy: in-flight items are done), an empty-text resume
        with queue_fill, or a progression utterance ("看完了" /
        "接下来呢") when only in-flight items remain. Returns a
        finished result, or (items, completed, in_flight) to
        continue processing the head item."""
        items, completed, in_flight = self._deserialize_queue(state)
        if not items and not in_flight:
            return None, items, completed, in_flight
        metadata = metadata or {}
        done_signal = metadata.get("queue_done")
        if isinstance(done_signal, (list, tuple, set)):
            finished = [i for i in done_signal if i in in_flight]
            in_flight = [i for i in in_flight if i not in finished]
            completed = completed + [i for i in finished
                                     if i not in completed]
        elif metadata.get("queue_advance"):
            completed = completed + [i for i in in_flight
                                     if i not in completed]
            in_flight = []
        allowed = metadata.get("allowed_intents")
        allowed_set = set(allowed) if isinstance(
            allowed, (list, tuple)) else None
        revoked = self._apply_allowed(items, allowed_set)
        if revoked:
            # Head (or a later item) fell out of the whitelist:
            # surface the revocation explicitly and point the top
            # level at the next still-allowed pending item. The
            # utterance is not applied to a different item.
            next_index = next(
                (i for i, (sub, _f) in enumerate(items)
                 if sub.action != Action.FALLBACK), 0)
            return self.queue_result(
                items,
                [TraceStep("allowed_intents",
                           f"revoked queued intent(s): {revoked}")],
                completed, top_index=next_index,
                in_flight=in_flight,
                allowed=allowed_set), items, completed, in_flight
        if cancel_kind(text) == "cancel":
            for sub, _f in items:
                sub.action = Action.FALLBACK
                sub.status = "fallback"
                sub.clarify_question = None
            result = RecognitionResult(
                intent=None, confidence=0.95, action=Action.FALLBACK,
                intents=[s for s, _f in items], source="multi",
                next_state={},
                trace=[TraceStep("multi", "whole queue cancelled")],
                metadata={"cancelled_queue": [s.id for s, _f in items],
                          "queue_completed": completed,
                          "queue_in_flight": [],
                          "queue_remaining": 0,
                          "unfulfilled": [s.id for s, _f in items]},
            )
            return result, items, completed, in_flight
        fill = metadata.get("queue_fill")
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
            # Dependency fill / completion signal / bare resume:
            # advance without consuming a user utterance.
            return self.queue_result(
                items, [TraceStep("multi", "queue resumed")], completed,
                in_flight=in_flight), items, completed, in_flight
        if not items and in_flight:
            # Only delivered EXECUTE items remain. A progression
            # utterance acknowledges them; anything else is a fresh
            # request and the in-flight bookkeeping is dropped
            # explicitly in metadata by the caller-visible result.
            if _PROGRESSION.search(text):
                last_intent = state.get("last_intent")
                spec = self.taxonomy.get(last_intent)
                sub = SubIntentResult(
                    id=in_flight[-1], text=text, intent=last_intent,
                    confidence=0.95, action=Action.EXECUTE,
                    slots=state.get("last_slots") or {},
                    status="completed")
                result = RecognitionResult(
                    intent=last_intent, confidence=0.95,
                    action=Action.EXECUTE, slots=sub.slots,
                    intents=[sub], source="multi",
                    next_state={
                        "last_intent": last_intent,
                        "last_slots": sub.slots,
                        "last_confidence": 0.95} if spec else {},
                    trace=[TraceStep(
                        "multi", "in-flight queue acknowledged")],
                    metadata={
                        "queue_completed": completed + in_flight,
                        "queue_in_flight": [], "queue_remaining": 0,
                        "unfulfilled": []})
                return result, items, completed, in_flight
            return None, [], completed, []
        return None, items, completed, in_flight

    def turn_finish(self, items, completed, single, trace,
                    in_flight=None, allowed=None):
        """Fold the single-intent result for the head item back into
        the queue: resolved/cancelled -> advance (top-level describes
        the next pending item); still blocked -> stay on the head; a
        different intent -> topic switch, queue dropped explicitly
        (never silently)."""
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
            # Confirm denied / flow abandoned: only this item dies,
            # the queue advances to the next pending item.
            current.action = Action.FALLBACK
            current.status = "fallback"
            current.clarify_question = None
            trace.append(TraceStep(
                "multi", f"{current.id} cancelled, queue continues"))
            return self.queue_result(
                items, trace, completed,
                top_index=1 if len(items) > 1 else 0,
                in_flight=in_flight, allowed=allowed)
        # Margin exemption on a queue turn too: the head's runner-up
        # is already queued behind it, not ambiguity evidence.
        if single.action == Action.CLARIFY \
                and not single.missing_slots \
                and single.intent in {s.intent for s, _f in items}:
            ranked = [c for c in single.candidates
                      if c.intent and c.intent != "unknown"]
            later = {s.intent for s, _f in items if s.intent}
            if len(ranked) >= 2 \
                    and ranked[1].intent in later \
                    and ranked[1].intent != single.intent \
                    and self.policy.is_ambiguous(single.candidates) \
                    and single.confidence \
                    >= self.policy.execute_threshold:
                spec = self.taxonomy.get(single.intent)
                if spec is not None and self.policy.needs_confirm(
                        spec, single.confidence):
                    single.action = Action.CONFIRM
                    single.clarify_question = \
                        f"确认要执行「{spec.label}」吗?"
                    single.next_state = {"pending_confirm": {
                        "intent": single.intent,
                        "slots": single.slots,
                        "confidence": single.confidence}}
                else:
                    single.action = Action.EXECUTE
                    single.clarify_question = None
        if single.intent == current.intent \
                or single.intent in clarify_options:
            # Queue-shared slots survive a progression turn that
            # restates the intent without its values ("消息发了，
            # 设提醒吧"): merge the head's established slots under
            # this turn's, recompute missing, and re-enter policy.
            if single.intent == current.intent and current.slots:
                from .slots import missing_required as _missing_req
                merged = {**current.slots, **single.slots}
                spec = self.taxonomy.get(single.intent)
                if spec is not None and merged != single.slots:
                    single.slots = merged
                    single.missing_slots = _missing_req(spec, merged)
                    if not single.missing_slots \
                            and single.action == Action.CLARIFY \
                            and single.confidence \
                            >= self.policy.execute_threshold:
                        if self.policy.needs_confirm(
                                spec, single.confidence):
                            single.action = Action.CONFIRM
                            single.next_state = {"pending_confirm": {
                                "intent": single.intent,
                                "slots": single.slots,
                                "confidence": single.confidence}}
                        else:
                            single.action = Action.EXECUTE
                        single.clarify_question = None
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
            resolved = single.action == Action.EXECUTE
            return self.queue_result(
                self._inherit_across_items(
                    [(updated, single.next_state)] + items[1:]),
                trace, completed,
                top_index=1 if resolved and len(items) > 1 else 0,
                in_flight=in_flight, allowed=allowed)
        if single.intent is None and single.action == Action.FALLBACK:
            # Reply not understood and not an answer: stay on the
            # head and re-ask rather than dropping the queue.
            trace.append(TraceStep("multi", "reply not an answer; re-ask"))
            return self.queue_result(items, trace, completed,
                                     in_flight=in_flight,
                                     allowed=allowed)
        single.metadata = {**(single.metadata or {}),
                           "dropped_queue": [s.id for s, _f in items],
                           "queue_completed": completed,
                           "queue_remaining": 0}
        return single

    def turn_gen(self, text, history, state, metadata):
        """One queue turn. Yields a ("single", ...) job for the head
        item; returns the folded queue result."""
        result, items, completed, in_flight = self.precheck(
            text, state, metadata)
        if result is not None:
            return result
        if not items:
            return (yield ("single", text, history, {}, metadata))
        single = yield ("single", text, history, items[0][1], metadata)
        allowed = (metadata or {}).get("allowed_intents")
        return self.turn_finish(
            items, completed, single,
            [TraceStep("multi", f"queue turn on {items[0][0].id}")],
            in_flight=in_flight,
            allowed=set(allowed)
            if isinstance(allowed, (list, tuple)) else None)
