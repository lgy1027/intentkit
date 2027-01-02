"""LangGraph-shaped adapter without importing LangGraph.

    graph.add_node("triage", make_triage_node(engine))
    graph.add_conditional_edges("triage", make_router({
        "refund": "refund_agent", "order_status": "order_agent",
    }, default="general_agent"))

Async graphs use make_async_triage_node(engine) instead: the node is a
coroutine function over Engine.recognize_async, so a model-backed
backend never blocks LangGraph's event loop.

State convention: reads state["messages"][-1] (str or {"content": ...})
or state["text"]; writes intent/confidence/action/slots back into state,
so the decision is visible in checkpoints and traces.
"""
from __future__ import annotations

from typing import Awaitable, Callable, Optional

from ..engine import Engine
from ..models import RecognitionResult


def _last_text(state: dict) -> str:
    if state.get("text"):
        return str(state["text"])
    messages = state.get("messages") or []
    if not messages:
        return ""
    last = messages[-1]
    if isinstance(last, str):
        return last
    if isinstance(last, dict):
        return str(last.get("content", ""))
    return str(getattr(last, "content", ""))


def _result_update(result: RecognitionResult) -> dict:
    return {
        "intent": result.intent,
        "intent_confidence": result.confidence,
        "intent_action": result.action.value,
        "slots": result.slots,
        "candidates": [c.to_dict() for c in result.candidates],
        "intents": [s.to_dict() for s in result.intents],
        "missing_slots": result.missing_slots,
        "clarify_question": result.clarify_question,
        # Persist for the next turn's slot filling / confirmation.
        "intent_state": result.next_state,
    }


def make_triage_node(engine: Engine) -> Callable[[dict], dict]:
    def triage(state: dict) -> dict:
        result = engine.recognize(
            _last_text(state),
            state=state.get("intent_state") or {},
        )
        return _result_update(result)

    return triage


def make_async_triage_node(
    engine: Engine, timeout: Optional[float] = None
) -> Callable[[dict], Awaitable[dict]]:
    """Async node for LangGraph's async runtime (ainvoke / astream).
    ``timeout`` is the per-turn total budget; on timeout the node
    still returns a decision from rule candidates (see
    Engine.recognize_async)."""
    async def triage(state: dict) -> dict:
        result = await engine.recognize_async(
            _last_text(state),
            state=state.get("intent_state") or {},
            timeout=timeout,
        )
        return _result_update(result)

    return triage


def make_router(
    mapping: dict[str, str], default: str = "fallback"
) -> Callable[[dict], str]:
    """Conditional-edge function: pure, reads state, returns node name."""
    def route(state: dict) -> str:
        # Only an explicit execute may route to a tool node. State
        # is checkpoint-merged host data: a residual intent with a
        # fallback/human/missing action must never reach execution
        # (fail-closed to __fallback__ / default).
        action = state.get("intent_action")
        if action == "execute":
            return mapping.get(state.get("intent") or "", default)
        if action == "escalate":
            return mapping.get("__escalate__", mapping.get("__fallback__", default))
        if action in ("clarify", "confirm"):
            return mapping.get(
                "__clarify__", mapping.get("__fallback__", default))
        if action == "human":
            return mapping.get(
                "__human__", mapping.get("__fallback__", default))
        return mapping.get("__fallback__", default)

    return route
