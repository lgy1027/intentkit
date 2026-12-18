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
from .recognizers.rule import is_strong_hit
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
        if len(text.strip()) < 5 or not result.intent:
            return False
        if result.action in (Action.EXECUTE, Action.CONFIRM):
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

    def signals(self, text, result, allowed=None) -> list[ResidualSignal]:
        """Tightened trigger (P95 B): a confident execute/confirm
        only probes on strong signals (example/pattern/verb keyword
        /stem, strength>=2) -- a lone noun keyword in the residual
        is usually the primary request's object, and trialling it
        cost a full segment recognition. Weak signals still probe
        an ambiguous clarify, where the "ambiguity" may really be
        two requests. Signals are deduped by split point."""
        if not self.applies(text, result):
            return []
        covered, primary_start = self._covered_spans(text, result)
        specs = self.taxonomy.all()
        if allowed is not None:
            specs = [spec for spec in specs if spec.name in allowed]
        found = find_residual_signals(
            text, specs, result.intent, covered, primary_start)
        if result.action in (Action.EXECUTE, Action.CONFIRM):
            # A capped single keyword scores far below a multi-
            # keyword primary, so the whole-utterance margin no
            # longer flags ambiguity -- but the second intent is
            # still sitting in the candidate list. Probe weak
            # signals whose intent already surfaced as a strong
            # evidence hit, or the second request drops silently
            # （查一下上海天气播报新闻）.
            by_intent = {c.intent: c for c in result.candidates}
            found = [s for s in found if s.strong
                     or is_strong_hit(by_intent.get(s.intent))]
        best: dict[int, ResidualSignal] = {}
        for sig in found:
            left = text[:sig.split_at].strip(" ，,。；;")
            right = text[sig.split_at:].strip(" ，,。；;")
            if len(left) < 2 or len(right) < 3:
                continue
            residual = right if sig.side == "after" else left
            if sig.kind not in ("example", "stem") and not \
                    self._residual_request_like(residual, sig):
                # Slot fragment / noun mention ("订单CD223344"):
                # trialling it spent a segment recognition only to
                # reject it in validation (P95 tail).
                continue
            if sig.split_at not in best or \
                    sig.strength > best[sig.split_at].strength:
                best[sig.split_at] = sig
        return sorted(best.values(),
                      key=lambda s: (-s.strength, s.split_at))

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
        # Rule-segment signal bar: a lone keyword is a request
        # signal for split validation (is_strong_hit reads the
        # evidence kind; its capped score only bars execution).
        # Backend (LLM) segments use the clarify bar instead.
        if residual.source == "rule":
            top = residual.candidates[0] if residual.candidates else None
            if not is_strong_hit(top):
                return False
        elif residual.confidence < 0.60:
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

    def expand_gen(self, part, result, probe, depth, notes, allowed=None):
        """Generator: yields segment text to recognize, receives the
        single-intent result. Sync/async drivers in the Engine fulfil
        the yields, so one implementation serves both paths.

        Whole-first (P95 B): ``result`` already recognized the whole
        utterance, so only the uncovered segment is recognized --
        the residual segment when the whole picked the primary
        intent, or the primary segment when the whole picked the
        signal intent. At most two signals are trialled."""
        if not probe or depth >= 2:
            return [(part, result)]
        signals = self.signals(part, result, allowed)
        if not signals:
            return [(part, result)]
        downgrade = None
        for signal in signals[:2]:
            left_text = part[:signal.split_at].strip(" ，,。；;")
            right_text = part[signal.split_at:].strip(" ，,。；;")
            if len(left_text) < 2 or len(right_text) < 2:
                continue
            residual_is_right = signal.side == "after"
            if result.intent == signal.intent:
                # Whole picked the signal intent; its slots belong
                # to whichever side it matched (for a same-intent
                # compound, the primary side). Recognize the
                # residual segment and assign the whole result to
                # the primary side; validation still requires the
                # residual to confirm the signal intent.
                segment_result = yield right_text
                left, right = (result, segment_result) \
                    if residual_is_right else (result, segment_result)
            else:
                uncovered = right_text if residual_is_right else left_text
                segment_result = yield uncovered
                left, right = (result, segment_result) \
                    if residual_is_right else (segment_result, result)
            if self._accept_split(
                    signal, left_text, right_text, left, right,
                    result.intent):
                notes.append({
                    "signal_intent": signal.intent,
                    "evidence": signal.evidence, "kind": signal.kind,
                    "split_at": signal.split_at, "outcome": "split"})
                # Only the freshly recognized segment may hide a
                # further request; the whole-mapped side re-probing
                # re-fires the same signal (duplicate trial).
                if segment_result is left:
                    left_entries = yield from self.expand_gen(
                        left_text, left, probe, depth + 1, notes, allowed)
                    return left_entries + [(right_text, right)]
                right_entries = yield from self.expand_gen(
                    right_text, right, probe, depth + 1, notes, allowed)
                return [(left_text, left)] + right_entries
            if downgrade is None and result.intent != signal.intent:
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
