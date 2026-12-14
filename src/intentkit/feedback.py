"""Recognition logging + outcome feedback: the runtime half of the
log-feedback loop (docs in README "日志回流闭环").

The core only defines the contract -- a ``log_sink`` callback the
Engine invokes with one JSON-ready dict per recognition, plus
``Engine.report_outcome`` for caller-reported outcomes. Where
entries go (file, queue, database) is the caller's choice;
``intentkit.tools.feedback.JsonlLogSink`` is the ready-made JSONL
file sink, and the same tools module turns logs back into
evaluation samples and enrich example candidates.

Privacy: logging is OFF by default. Entries contain the user's raw
utterance and slot values, so enabling a sink is a data-retention
decision the caller must make explicitly. ``mask_fn`` rewrites
text/slot strings before they reach the sink. The state HMAC
signature (``_sig``) is never logged.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Optional, Protocol, runtime_checkable

from .models import RecognitionResult

# Entry kinds written to the sink. One stream, two record types,
# joined offline on ``id`` / ``log_id``.
LOG_KIND_RECOGNITION = "recognition"
LOG_KIND_FEEDBACK = "feedback"


class Outcome(str, Enum):
    """What happened after a recognition, as reported by the caller.

    The framework does not guess these from the next utterance:
    cancel / confirm-rejection / topic-switch are only visible to
    whoever owns the conversation loop, so that layer (or an
    adapter) reports them via ``Engine.report_outcome``.
    """

    EXECUTED = "executed"                # handler ran, user satisfied
    CONFIRM_REJECTED = "confirm_rejected"  # user said no to a confirm
    CANCELLED = "cancelled"              # user cancelled the flow
    CLARIFY_ANSWERED = "clarify_answered"  # user answered the clarify
    TOPIC_SWITCHED = "topic_switched"    # user abandoned / switched topic
    HUMAN_TRANSFERRED = "human_transferred"
    USER_CORRECTED = "user_corrected"    # user corrected the intent
    RESTATED = "restated"                # user rephrased after fallback


@runtime_checkable
class LogSink(Protocol):
    """Receives one JSON-ready dict per recognition / feedback.

    Implementations must be thread-safe if the Engine serves
    concurrent calls. Exceptions raised by a sink are swallowed by
    the Engine: logging must never break a recognition turn.
    """

    def __call__(self, entry: dict[str, Any]) -> None: ...


# Rewrites a raw string (utterance, slot value, ...) before logging.
MaskFn = Callable[[str], str]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_safe(value: Any) -> Any:
    """Deep-copy into JSON-serializable data; non-serializable leaves
    become their repr instead of crashing the log path."""
    try:
        return json.loads(json.dumps(value, ensure_ascii=False))
    except (TypeError, ValueError):
        if isinstance(value, dict):
            return {str(k): _json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [_json_safe(v) for v in value]
        return repr(value)


def _mask_value(value: Any, mask_fn: Optional[MaskFn]) -> Any:
    if mask_fn is None:
        return value
    if isinstance(value, str):
        try:
            return mask_fn(value)
        except Exception:
            # A broken mask must fail closed, not leak the raw text.
            return "[mask-error]"
    if isinstance(value, dict):
        return {k: _mask_value(v, mask_fn) for k, v in value.items()}
    if isinstance(value, list):
        return [_mask_value(v, mask_fn) for v in value]
    return value


def summarize_state(state: Any) -> dict[str, Any]:
    """Privacy-light digest of incoming state: shape and pending
    intent names only -- no slot values, never the ``_sig``."""
    if not isinstance(state, dict) or not state:
        return {}
    context = state.get("context")
    context = context if isinstance(context, dict) else {}
    summary: dict[str, Any] = {"v": state.get("v")}
    summary["context_keys"] = sorted(context)
    for key in ("active_intent", "awaiting_slot", "last_intent"):
        if context.get(key) is not None:
            summary[key] = context[key]
    pending_confirm = context.get("pending_confirm")
    if isinstance(pending_confirm, dict):
        summary["pending_confirm_intent"] = pending_confirm.get("intent")
    pending_clarify = context.get("pending_clarify")
    if isinstance(pending_clarify, dict):
        summary["pending_clarify_intents"] = [
            c.get("intent") for c in pending_clarify.get("candidates", [])
            if isinstance(c, dict)
        ]
    queue = state.get("queue")
    if isinstance(queue, dict) and isinstance(queue.get("items"), list):
        summary["queue_intents"] = [
            item.get("intent") for item in queue["items"]
            if isinstance(item, dict)
        ]
    return summary


def sanitized_state(state: Any, mask_fn: Optional[MaskFn]) -> dict[str, Any]:
    """Incoming state as logged for offline replay: deep-copied,
    ``_sig`` stripped, string values masked when a mask is set."""
    if not isinstance(state, dict) or not state:
        return {}
    body = {k: v for k, v in state.items() if k != "_sig"}
    return _mask_value(_json_safe(body), mask_fn)


def build_log_entry(
    *,
    text: str,
    state: Any,
    metadata: Optional[dict[str, Any]],
    result: RecognitionResult,
    latency_ms: float,
    mask_fn: Optional[MaskFn] = None,
    namespace: Optional[str] = None,
) -> dict[str, Any]:
    """One recognition log entry (JSON-ready). ``id`` is what the
    caller passes back to ``Engine.report_outcome``; the Engine also
    stamps it into ``result.metadata["log_id"]``."""
    entry: dict[str, Any] = {
        "kind": LOG_KIND_RECOGNITION,
        # Forced namespace tag: log-feedback streams of different
        # namespaces must never mix (enrich backfill is per-space).
        "namespace": namespace or "default",
        "id": uuid.uuid4().hex,
        "ts": _now_iso(),
        "text": _mask_value(text, mask_fn),
        "state_summary": summarize_state(state),
        "state": sanitized_state(state, mask_fn),
        "result": {
            "intent": result.intent,
            "action": result.action.value,
            "confidence": result.confidence,
            "source": result.source,
            "slots": _mask_value(_json_safe(result.slots), mask_fn),
            "slots_raw": _mask_value(_json_safe(result.slots_raw), mask_fn),
            "missing_slots": list(result.missing_slots),
            "clarify_question": _mask_value(
                result.clarify_question, mask_fn),
            "candidates": [
                {
                    "intent": c.intent,
                    "confidence": c.confidence,
                    "source": c.source,
                    "evidence": _mask_value(c.evidence, mask_fn),
                }
                for c in result.candidates
            ],
            "intents": [
                {
                    "id": s.id,
                    "text": _mask_value(s.text, mask_fn),
                    "intent": s.intent,
                    "action": s.action.value,
                    "confidence": s.confidence,
                    "slots": _mask_value(_json_safe(s.slots), mask_fn),
                    "missing_slots": list(s.missing_slots),
                    "depends_on": s.depends_on,
                }
                for s in result.intents
            ],
        },
        "trace": [
            {"stage": t.stage, "detail": t.detail,
             "latency_ms": t.latency_ms}
            for t in result.trace
        ],
        "latency_ms": round(latency_ms, 3),
    }
    # Session correlation lets the offline tool spot
    # fallback-then-restate sequences; only carried when the caller
    # put it in metadata (we never invent identity).
    if isinstance(metadata, dict) and metadata.get("session_id") is not None:
        entry["session_id"] = str(metadata["session_id"])
    return entry


def build_feedback_entry(
    *,
    log_id: str,
    outcome: Outcome,
    correct_intent: Optional[str] = None,
    note: Optional[str] = None,
    namespace: Optional[str] = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "kind": LOG_KIND_FEEDBACK,
        "id": uuid.uuid4().hex,
        "log_id": log_id,
        "ts": _now_iso(),
        "outcome": outcome.value,
        "namespace": namespace or "default",
    }
    if correct_intent is not None:
        entry["correct_intent"] = correct_intent
    if note is not None:
        entry["note"] = note
    return entry
