"""Generic dispatch: intent -> handler (agent, tool, workflow...).

This is the integration point for any agent system: register one handler
per intent, or one fallback handler for unknown/clarify traffic.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

from ..models import Action, RecognitionResult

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
            if self.escalate:
                return self.escalate(result, context)
            if self.fallback:
                return self.fallback(result, context)
            raise LookupError("no escalate/fallback handler for action=Action.ESCALATE")
        if result.action in (Action.CLARIFY, Action.CONFIRM) and self.clarify:
            return self.clarify(result, context)
        # Only EXECUTE may run a handler: a FALLBACK/HUMAN result can
        # carry an intent name (cancelled/unfulfilled queue item) and
        # must never execute it.
        if result.action == Action.EXECUTE and result.intent \
                and result.intent in self.handlers:
            return self.handlers[result.intent](result, context)
        if self.fallback:
            return self.fallback(result, context)
        raise LookupError(f"no handler for intent={result.intent!r} action={result.action}")

    def dispatch_all(self, result: RecognitionResult, context: Any = None):
        """Dispatch a compound result's sub-intents in queue order.

        Returns [(sub_intent, handler_return), ...]. EXECUTE items run
        their handler; the first CLARIFY/CONFIRM item goes to the
        clarify handler and dispatch stops there (later items wait in
        the queue state); FALLBACK items go to the fallback handler as
        explicit unfulfilled requests and dispatch continues past them.
        Single-intent results behave like dispatch()."""
        outcomes = []
        for sub in result.intents or []:
            view = RecognitionResult(
                intent=sub.intent, confidence=sub.confidence,
                action=sub.action, slots=sub.slots,
                slots_raw=sub.slots_raw, missing_slots=sub.missing_slots,
                intents=[sub], clarify_question=sub.clarify_question,
                next_state=result.next_state, metadata=result.metadata,
            )
            if sub.action == Action.ESCALATE:
                if self.escalate:
                    outcomes.append((sub, self.escalate(view, context)))
                elif self.fallback:
                    outcomes.append((sub, self.fallback(view, context)))
                else:
                    raise LookupError("no escalate/fallback handler for action=Action.ESCALATE")
                break
            if sub.action in (Action.CLARIFY, Action.CONFIRM):
                if self.clarify:
                    outcomes.append((sub, self.clarify(view, context)))
                break
            if sub.action == Action.EXECUTE and sub.intent \
                    and sub.intent in self.handlers:
                outcomes.append((sub, self.handlers[sub.intent](view, context)))
            elif self.fallback:
                outcomes.append((sub, self.fallback(view, context)))
            else:
                raise LookupError(
                    f"no handler for intent={sub.intent!r} action={sub.action}")
        return outcomes
