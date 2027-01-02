"""Generic dispatch: intent -> handler (agent, tool, workflow...).

This is the integration point for any agent system: register one handler
per intent, or one fallback handler for unknown/clarify traffic.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable, Optional

from ..models import (
    AUTHORITY_NOMINATE_ONLY, AUTHORITY_VETO, Action, Candidate,
    RecognitionResult, SubIntentResult)

Handler = Callable[[RecognitionResult, Any], Any]


class Dispatcher:
    def __init__(
        self,
        handlers: Optional[dict[str, Handler]] = None,
        fallback: Optional[Handler] = None,
        clarify: Optional[Handler] = None,
        escalate: Optional[Handler] = None,
    ):
        self.handlers = handlers or {}
        self.fallback = fallback
        self.clarify = clarify
        self.escalate = escalate

    def register(self, intent: str, handler: Handler) -> Handler:
        self.handlers[intent] = handler
        return handler

    def dispatch(self, result: RecognitionResult, context: Any = None) -> Any:
        if result.action == Action.ESCALATE:
            # Refuse execution: an escalate result never runs an
            # intent handler, even if mutated to carry an intent
            # and slots after recognize(). The planner/fallback
            # handler receives a whitelisted copy (no intent, no
            # slots, non-veto nominations only, escalate_reason
            # metadata only).
            safe = _escalate_whitelist(result)
            if self.escalate:
                return self.escalate(safe, context)
            if self.fallback:
                return self.fallback(safe, context)
            raise LookupError("no escalate/fallback handler for action=Action.ESCALATE")
        if result.action in (Action.CLARIFY, Action.CONFIRM) and self.clarify:
            return self.clarify(result, context)
        # Re-check at dispatch time (TOCTOU): the result may have
        # been mutated since recognize() returned it. Only a result
        # that still says EXECUTE, with a non-empty intent and dict
        # slots, may run a handler -- a FALLBACK/HUMAN result can
        # carry an intent name and must never execute it, and a
        # slots value swapped for a non-dict must not reach a tool.
        if result.action == Action.EXECUTE and result.intent \
                and isinstance(result.slots, dict) \
                and result.intent in self.handlers:
            return self.handlers[result.intent](result, context)
        if self.fallback:
            return self.fallback(result, context)
        raise LookupError(f"no handler for intent={result.intent!r} action={result.action}")

    def dispatch_all(self, result: RecognitionResult, context: Any = None):
        """Dispatch a single-intent result.

        Returns one pair per turn. For ESCALATE the planner receives the
        complete list once, and no individual intent handler runs."""
        if result.action == Action.ESCALATE:
            # No executable sub-intent on the escalate path.
            sub = SubIntentResult(id="turn-1", action=Action.ESCALATE)
        elif result.intents and result.intents[0].action == result.action:
            sub = result.intents[0]
        else:
            sub = SubIntentResult(
                id="turn-1", action=result.action, intent=result.intent,
                confidence=result.confidence, slots=result.slots, slots_raw=result.slots_raw,
                slot_sources=result.slot_sources, missing_slots=result.missing_slots,
                clarify_question=result.clarify_question,
            )
        return [(sub, self.dispatch(result, context))]


def _escalate_whitelist(result: RecognitionResult) -> RecognitionResult:
    """Planner-facing copy of an ESCALATE result, fields whitelisted.

    Candidates keep intent/confidence/source/evidence only:
    slots are stripped (ungrounded on this path), vetoed
    candidates are dropped, authority is capped at
    nominate_only so nothing here can be executed as-is."""
    candidates = []
    for c in result.candidates or []:
        if not isinstance(c, Candidate) or not c.intent:
            continue
        if c.authority == AUTHORITY_VETO:
            continue
        candidates.append(Candidate(
            c.intent, c.confidence, c.source, c.evidence,
            authority=AUTHORITY_NOMINATE_ONLY,
            authority_reason="escalate_handoff"))
    admitted = {c.intent for c in candidates}
    parts = [deepcopy(part) for part in result.intents
             if isinstance(part, SubIntentResult) and part.intent in admitted
             and part.action in (Action.ESCALATE, Action.CLARIFY, Action.CONFIRM)]
    metadata = {}
    reason = (result.metadata or {}).get("escalate_reason")
    if isinstance(reason, str):
        metadata["escalate_reason"] = reason
    return RecognitionResult(
        intent=None,
        confidence=result.confidence,
        action=Action.ESCALATE,
        candidates=candidates, intents=parts,
        source=result.source,
        trace=list(result.trace or []),
        metadata=metadata,
        turn_id=result.turn_id,
    )
