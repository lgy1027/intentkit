"""Residual probe: connector-less compound detection.

Signal scanning lives in multi.py; this component owns the probe
decision logic -- when to probe, split validation, and the
clarify/confirm downgrade when a strong signal's split fails
validation (never a silent execute). Extracted from Engine
(architecture audit); the Engine only drives ``expand_gen`` yields
through its single-intent pipeline, sync or async.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Callable, Optional

from .models import (
    Action,
    Candidate,
    RecognitionResult,
    SubIntentResult,
    TraceStep,
)
from .multi import (
    ResidualSignal,
    find_residual_signals,
    segment_request_like,
    segment_valid,
)
from .policy import DecisionPolicy
from .slots import (
    compile_pattern,
    extract_slots_detailed,
    missing_required,
    normalize_slots,
    validate_slots,
)
from .taxonomy import Taxonomy


class ResidualProbe:
    def __init__(
        self,
        taxonomy: Taxonomy,
        policy: DecisionPolicy,
        now_fn: Callable[[], datetime],
    ):
        self.taxonomy = taxonomy
        self.policy = policy
        self.now_fn = now_fn

    def applies(self, text, result) -> bool:
        if len(text.strip()) < 6 or not result.intent:
            return False
        if result.action == Action.EXECUTE:
            return True
        if result.action == Action.CLARIFY \
                and self.policy.is_ambiguous(result.candidates):
            # Ambiguity may really be two requests. But if a required
            # free-text slot is missing, the residual is probably its
            # value -- do not eat it.
            spec = self.taxonomy.get(result.intent)
            if spec is not None and any(
                    s.required and s.free_text
                    and s.name in result.missing_slots for s in spec.slots):
                return False
            return True
        return False

    def _covered_spans(self, text, result):
        """(covered_spans, primary_match_start): primary intent match
        spans (first occurrence per evidence) + slot value spans."""
        spec = self.taxonomy.get(result.intent)
        if spec is None:
            return [], None
        match_spans: list[tuple[int, int]] = []
        lowered = text.lower()
        for example in spec.examples:
            idx = lowered.find(example.lower()) if example else -1
            if idx >= 0:
                match_spans.append((idx, idx + len(example)))
                break
        for pattern in spec.patterns or []:
            m = compile_pattern(pattern, re.IGNORECASE).search(text)
            if m:
                match_spans.append(m.span())
        keyword_spans = []
        for keyword in spec.keywords:
            idx = lowered.find(keyword.lower()) if keyword else -1
            if idx >= 0:
                keyword_spans.append((idx, idx + len(keyword)))
        # Cover only keyword occurrences that belong to the primary
        # match itself (overlap the example/pattern span, or the
        # earliest keyword). Covering every keyword's first occurrence
        # would hide a repeated same-intent request （打开空调把灯关掉：
        # 关掉 is a home_switch keyword, but it is the SECOND request).
        earliest = min(keyword_spans, default=None)
        for span in keyword_spans:
            if span == earliest or any(
                    span[0] < end and start < span[1]
                    for start, end in match_spans):
                match_spans.append(span)
        covered = list(match_spans)
        detailed = extract_slots_detailed(spec, text, self.now_fn())
        covered.extend(span for _v, _r, span in detailed.values())
        for value in list(result.slots.values()) + \
                list(result.slots_raw.values()):
            if isinstance(value, str) and len(value) >= 2:
                idx = text.find(value)
                if idx >= 0:
                    covered.append((idx, idx + len(value)))
        primary_start = min((s for s, _e in match_spans), default=None)
        return covered, primary_start

    def signals(self, text, result) -> list[ResidualSignal]:
        if not self.applies(text, result):
            return []
        covered, primary_start = self._covered_spans(text, result)
        return find_residual_signals(
            text, self.taxonomy.all(), result.intent, covered,
            primary_start)

    def _residual_request_like(self, segment, signal) -> bool:
        return self._segment_request_like(segment, signal.intent)

    def _segment_request_like(self, segment, intent) -> bool:
        return segment_request_like(self.taxonomy, segment, intent)

    def _accept_split(self, signal, left_text, right_text,
                               left, right, primary_intent) -> bool:
        if not segment_valid(left) or not segment_valid(right):
            return False
        if primary_intent not in (left.intent, right.intent):
            return False
        residual_text, residual = (
            (right_text, right) if signal.side == "after"
            else (left_text, left))
        if residual.intent != signal.intent:
            return False
        # Rule-segment confidence bar: a lone noun keyword (0.86 is
        # the one-keyword hint; below that is not a request signal).
        # Backend (LLM) segments use the clarify bar instead.
        bar = 0.85 if residual.source == "rule" else 0.60
        if residual.confidence < bar:
            return False
        if not self._residual_request_like(residual_text, signal):
            return False
        # Both sides must read as requests: a narrative object clause
        # ("投诉配送员态度不好" = complain ABOUT the courier) is one
        # request, not complaint + logistics.
        primary_text, primary_result = (
            (left_text, left) if signal.side == "after"
            else (right_text, right))
        if not self._segment_request_like(
                primary_text, primary_result.intent):
            return False
        if left_text.rstrip().endswith(("和", "与", "及", "的", "把")):
            return False
        if left.intent == right.intent and left.slots == right.slots:
            return False
        return True

    def _synthetic_entry(self, signal, segment_text, other):
        """Strong signal, split validation failed: queue an explicit
        clarify/confirm item for the suspected second request.
        Slots are extracted from the segment and inherited by name
        from the primary result （这单 -> its order_id)."""
        spec = self.taxonomy.get(signal.intent)
        label = spec.label if spec else signal.intent
        slots: dict[str, Any] = {}
        if spec is not None:
            detailed = extract_slots_detailed(
                spec, segment_text, self.now_fn())
            slots = {n: v for n, (v, _r, _s) in detailed.items()}
            for slot in spec.required_slots():
                if slot.name not in slots and slot.name in other.slots:
                    slots[slot.name] = other.slots[slot.name]
            slots = validate_slots(spec, slots)
            slots, _raw, _failed = normalize_slots(
                spec, slots, self.now_fn())
        missing = missing_required(spec, slots) if spec else []
        confidence = 0.60
        if spec is not None and not missing \
                and self.policy.needs_confirm(spec, confidence):
            action = Action.CONFIRM
            question = f"你是不是还想{label}?确认要执行「{label}」吗?"
            next_state = {"pending_confirm": {
                "intent": signal.intent, "slots": slots,
                "confidence": confidence}}
        else:
            action = Action.CLARIFY
            question = f"你是不是还想{label}?"
            next_state = {"pending_clarify": {
                "candidates": [{
                    "intent": signal.intent,
                    "confidence": confidence, "slots": slots}],
                "text": segment_text}}
        note = {
            "signal_intent": signal.intent, "evidence": signal.evidence,
            "kind": signal.kind, "split_at": signal.split_at,
            "outcome": action.value,
        }
        result = RecognitionResult(
            intent=signal.intent, confidence=confidence, action=action,
            candidates=[Candidate(signal.intent, confidence,
                                  "residual_probe", signal.evidence)],
            slots=slots, missing_slots=missing,
            intents=[SubIntentResult(
                id="main", text=segment_text, intent=signal.intent,
                confidence=confidence, action=action, slots=slots,
                missing_slots=missing, clarify_question=question)],
            clarify_question=question, source="residual_probe",
            next_state=next_state,
            trace=[TraceStep(
                "residual_probe",
                f"strong signal {signal.evidence!r} -> {signal.intent}; "
                f"split validation failed, downgraded to {action.value}")],
            metadata={"residual_probe": note},
        )
        return (segment_text, result), note

    def _downgrade_entries(self, part, result, signal, left_text,
                           right_text, left, right, notes):
        """Queue [primary, suspected-second] (speaking order) instead
        of silently executing only the primary."""
        residual_text = right_text if signal.side == "after" else left_text
        primary_text = left_text if signal.side == "after" else right_text
        if not signal.strong or len(residual_text.strip()) < 3 or \
                not self._residual_request_like(residual_text, signal) or \
                not self._segment_request_like(primary_text, result.intent):
            return None
        synthetic, note = self._synthetic_entry(
            signal, residual_text, result)
        notes.append(note)
        if signal.side == "after":
            primary_entry = (left_text, left) \
                if left.intent == result.intent else (part, result)
            return [primary_entry, synthetic]
        primary_entry = (right_text, right) \
            if right.intent == result.intent else (part, result)
        return [synthetic, primary_entry]

    def expand_gen(self, part, result, probe, depth, notes):
        """Generator: yields segment text to recognize, receives the
        single-intent result. Sync/async drivers in the Engine fulfil
        the yields, so one implementation serves both paths."""
        if not probe or depth >= 2:
            return [(part, result)]
        signals = self.signals(part, result)
        if not signals:
            return [(part, result)]
        downgrade = None
        for signal in signals[:4]:
            left_text = part[:signal.split_at].strip(" ，,。；;")
            right_text = part[signal.split_at:].strip(" ，,。；;")
            if len(left_text) < 2 or len(right_text) < 2:
                continue
            left = yield left_text
            right = yield right_text
            if self._accept_split(
                    signal, left_text, right_text, left, right,
                    result.intent):
                notes.append({
                    "signal_intent": signal.intent,
                    "evidence": signal.evidence, "kind": signal.kind,
                    "split_at": signal.split_at, "outcome": "split"})
                left_entries = yield from self.expand_gen(
                    left_text, left, probe, depth + 1, notes)
                right_entries = yield from self.expand_gen(
                    right_text, right, probe, depth + 1, notes)
                return left_entries + right_entries
            if downgrade is None:
                downgrade = (signal, left_text, right_text, left, right)
        if downgrade is not None:
            entries = self._downgrade_entries(
                part, result, *downgrade, notes)
            if entries is not None:
                return entries
        notes.append({
            "signal_intent": signals[0].intent,
            "evidence": signals[0].evidence, "kind": signals[0].kind,
            "split_at": signals[0].split_at, "outcome": "rejected"})
        return [(part, result)]
