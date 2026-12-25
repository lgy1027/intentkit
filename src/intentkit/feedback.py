"""Recognition logging + outcome feedback: the runtime half of the
log-feedback loop (docs in README "日志回流闭环").

The core only defines the contract -- a ``log_sink`` callback the
Engine invokes with one JSON-ready dict per recognition, plus
``Engine.report_outcome`` for caller-reported outcomes. Where
entries go (file, queue, database) is the caller's choice;
``intentkit.tools.feedback.JsonlLogSink`` is the ready-made JSONL
file sink, and the same tools module turns logs back into
evaluation samples and enrich example candidates.

Privacy: logging is OFF by default, and masked by default when on.
Enabling a sink is a data-retention decision the caller must make
explicitly; entries then carry utterance/slot strings rewritten by
``default_mask`` unless the host passes its own ``mask_fn`` -- raw
retention requires the explicit opt-in ``mask_fn=False``. The
state HMAC signature (``_sig``) is never logged.
"""
from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import os
import queue
import re
import threading
import uuid
from pathlib import Path
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Optional, Protocol, runtime_checkable

from .language import clean_query
from .models import RecognitionResult

# Entry kinds written to the sink. One stream, two record types,
# joined offline on ``id`` / ``log_id``.
LOG_KIND_RECOGNITION = "recognition"
LOG_KIND_FEEDBACK = "feedback"
LOG_KIND_ROUTER = "router_decision"

# Per-turn correlation id: the Engine sets it before recognition
# starts, so the router_decision logged mid-turn and the
# recognition logged after it carry the same ``turn_id`` and join
# exactly offline (feedback already joins via ``log_id``).
# ContextVar: concurrent turns (threads / asyncio tasks) each see
# their own value.
_TURN_ID: "contextvars.ContextVar[Optional[str]]" = \
    contextvars.ContextVar("intentkit_turn_id", default=None)


# New turn ids carry this prefix so report_outcome can tell a
# misplaced turn_id (passed positionally as log_id) from a legacy
# log_id -- both used to be bare uuid hex, indistinguishable, and
# the misplaced form silently lost the feedback join.
TURN_ID_PREFIX = "turn_"


def begin_turn() -> "contextvars.Token[Optional[str]]":
    """Start a log-correlation turn; returns the reset token.
    Also resets the per-turn observation bag below."""
    _GATES_FIRED.set([])
    _RULE_HIT_KIND.set(None)
    return _TURN_ID.set(TURN_ID_PREFIX + uuid.uuid4().hex)


def end_turn(token: "contextvars.Token[Optional[str]]") -> None:
    _TURN_ID.reset(token)


def current_turn_id() -> Optional[str]:
    return _TURN_ID.get()


# Per-turn observation bag for the shadow first-week audit
# fields: which internal heuristics fired (gates_fired) and how
# the rule stage's top candidate matched (rule_hit_kind). Light
# labels only, recorded at the decision points and read back by
# the log-entry builders; recording outside a turn (no
# begin_turn) is a no-op so library callers that never log pay
# nothing. Segment-parallel turns share the caller's context
# copy, so labels from worker threads may not all land -- the
# fields are sampling evidence, not accounting.
_GATES_FIRED: "contextvars.ContextVar[Optional[list]]" = \
    contextvars.ContextVar("intentkit_gates_fired", default=None)
_RULE_HIT_KIND: "contextvars.ContextVar[Optional[str]]" = \
    contextvars.ContextVar("intentkit_rule_hit_kind", default=None)

RULE_HIT_KINDS = ("none", "exact", "multi_kw", "single_kw")


def record_gate(label: str) -> None:
    """Note that an internal heuristic gate fired this turn."""
    gates = _GATES_FIRED.get()
    if gates is not None and label not in gates:
        gates.append(label)


def current_gates() -> list:
    return list(_GATES_FIRED.get() or [])


def set_rule_hit_kind(kind: Optional[str]) -> None:
    if kind in RULE_HIT_KINDS:
        _RULE_HIT_KIND.set(kind)


def current_rule_hit_kind() -> Optional[str]:
    return _RULE_HIT_KIND.get()


def _observation_fields(text: str) -> dict[str, Any]:
    """Shadow-audit observation fields for one log entry.
    ``denoised_changed`` tells offline review whether query
    denoising would have altered this text (control decisions
    always read the raw text; this only measures exposure)."""
    raw = text or ""
    return {
        "raw_len": len(raw),
        "denoised_changed": clean_query(raw) != raw.strip(),
        "rule_hit_kind": current_rule_hit_kind() or "none",
        "gates_fired": current_gates(),
    }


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

# default_mask patterns, most specific first. Typed placeholders
# keep the slot's presence/type visible for offline annotation
# (the annotator can tell a phone/order slot existed) while the
# value itself is unrecoverable -- such rows still count for
# tool-hit (intent/action) review, not for slot-exact gold.
# Bounded quantifiers throughout: unbounded [\w.+-]+@... is
# quadratic on long word-char runs (50k chars -> seconds), and
# default_mask caps input length before any pattern runs.
_MASK_MAX_CHARS = 8192
_MASK_PATTERNS = (
    # email / url (query strings routinely carry tokens)
    (re.compile(r"[\w.+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63}){1,4}"),
     "[email]"),
    (re.compile(r"https?://\S{1,2048}"), "[url]"),
    # scheme-less www URL (bare domains without www/path survive:
    # they are usually mentions, not token carriers)
    (re.compile(r"www\.[\w-]{1,63}(?:\.[\w-]{1,63}){1,4}"
                r"(?:/\S{0,2048})?"), "[url]"),
    # CN resident id: 17 digits + check char (before phone/long-run)
    (re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"), "[id]"),
    # CN mobile, optional +86 and space/dash/dot grouping
    (re.compile(r"(?<!\d)(?:\+?86[ .-]?)?1[3-9]\d(?:[ .-]?\d){8}"
                r"(?!\d)"), "[phone]"),
    # CN landline with area code (010-12345678)
    (re.compile(r"(?<!\d)0\d{2,3}[- ]\d{7,8}(?!\d)"), "[phone]"),
    # alphanumeric id token carrying >=6 digits (order/ticket ids);
    # short codes like flight CA1832 survive
    (re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{1,4}[-_]?\d{6,}"
                r"(?![A-Za-z0-9])"), "[id]"),
    # grouped long number (bank card 6222 0212 3456 7890,
    # dotted 6222.0212.3456.7890)
    (re.compile(r"(?<!\d)\d{4}(?:[ .-]\d{4}){2,3}(?!\d)"),
     "[number]"),
    # any remaining long digit run (bank card, landline, long
    # account/amount): >=7 contiguous digits. Short numbers --
    # quantities, times, separated dates (2026-12-24) -- survive,
    # so slot completeness stays annotatable for those.
    (re.compile(r"(?<!\d)\d{7,}(?!\d)"), "[number]"),
)


def default_mask(text: str) -> str:
    """Conservative regex ``mask_fn`` floor for shadow logging.

    Masks email, URL, CN resident id, CN mobile, alphanumeric
    ids with >=6 digits, and digit runs >=7, as typed
    placeholders (``[phone]`` / ``[id]`` / ...). This is a
    floor, not a compliance guarantee: names, addresses and
    other free-text identifiers are not regex-detectable, so
    hosts with those in traffic must wrap/extend it. Masking
    runs before the sink on text, slots, state, trace detail
    and feedback notes; a host mask that must preserve a slot
    value for annotation should keep its format (e.g. last 4)
    deliberately, not drop masking."""
    out = text or ""
    truncated = len(out) > _MASK_MAX_CHARS
    if truncated:
        # Length cap: shadow rows are utterances/slot values, not
        # documents. The tail is dropped, never logged unmasked.
        out = out[:_MASK_MAX_CHARS]
    for pattern, placeholder in _MASK_PATTERNS:
        out = pattern.sub(placeholder, out)
    if truncated:
        out += "[truncated]"
    return out


def resolve_mask_fn(mask_fn: Any) -> Optional[MaskFn]:
    """Normalize a host ``mask_fn`` argument to the internal form.

    ``None`` (the default) -> ``default_mask``: turning a sink on
    must not silently retain raw utterances. ``False`` -> ``None``
    internally, i.e. raw retention, only on explicit opt-in. A
    callable passes through. Anything else is a host bug and
    raises instead of guessing."""
    if mask_fn is None:
        return default_mask
    if mask_fn is False:
        return None
    if callable(mask_fn):
        return mask_fn
    raise TypeError(
        "mask_fn must be None (default_mask), False (raw, explicit "
        f"opt-in) or a callable, got {type(mask_fn).__name__}")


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


def _mask_session_id(session_id: Any,
                     mask_fn: Optional[MaskFn]) -> str:
    """Session ids correlate offline sequences but are identity:
    with a mask set, log a stable hash (correlation preserved,
    raw id unrecoverable); without, keep the host's value."""
    raw = str(session_id)
    if mask_fn is None:
        return raw
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"sess:{digest[:16]}"


def _mask_value(value: Any, mask_fn: Optional[MaskFn]) -> Any:
    if mask_fn is None:
        return value
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        # Numeric slots (phone as int, long id) bypassed the
        # string mask entirely. Run the mask over the decimal
        # form; unchanged short quantities stay numeric for
        # slot annotation, masked ones become the placeholder.
        try:
            masked = mask_fn(repr(value))
        except Exception:
            return "[mask-error]"
        return value if masked == repr(value) else masked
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
    mask_fn: Optional[MaskFn] = default_mask,
    namespace: Optional[str] = None,
    turn_id: Optional[str] = None,
) -> dict[str, Any]:
    """One recognition log entry (JSON-ready). ``id`` is what the
    caller passes back to ``Engine.report_outcome``; the Engine also
    stamps it into ``result.metadata["log_id"]``. ``turn_id``
    correlates with the same turn's ``router_decision`` entry;
    ``expanded`` is the structured none_of_above-expansion flag
    (derived here, once, so offline tools never parse trace
    strings)."""
    entry: dict[str, Any] = {
        "kind": LOG_KIND_RECOGNITION,
        "turn_id": turn_id or current_turn_id(),
        **_observation_fields(text),
        "expanded": any("expanded=true" in (t.detail or "")
                        for t in result.trace),
        # Structured cost field for report llm_calls_per_turn;
        # absent on legacy logs (never inferred from trace).
        "llm_calls": result.metadata.get("llm_calls"),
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
                }
                for s in result.intents
            ],
        },
        # Trace detail can embed raw slot values (e.g. slot
        # normalization failures quote the value): mask it too,
        # or mask_fn is bypassed through the trace.
        "trace": [
            {"stage": t.stage,
             "detail": _mask_value(t.detail, mask_fn),
             "latency_ms": t.latency_ms}
            for t in result.trace
        ],
        "latency_ms": round(latency_ms, 3),
    }
    # Session correlation lets the offline tool spot
    # fallback-then-restate sequences; only carried when the caller
    # put it in metadata (we never invent identity).
    if isinstance(metadata, dict) and metadata.get("session_id") is not None:
        entry["session_id"] = _mask_session_id(
            metadata["session_id"], mask_fn)
    return entry


def build_feedback_entry(
    *,
    log_id: Optional[str] = None,
    outcome: Outcome,
    correct_intent: Optional[str] = None,
    note: Optional[str] = None,
    namespace: Optional[str] = None,
    turn_id: Optional[str] = None,
    mask_fn: Optional[MaskFn] = default_mask,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "kind": LOG_KIND_FEEDBACK,
        "id": uuid.uuid4().hex,
        "log_id": log_id,
        # Turn correlation, when the host persisted
        # ``result.turn_id`` and reports the outcome in a later
        # turn (the ContextVar has long moved on by then, so this
        # is never filled from ``current_turn_id()`` -- a feedback
        # record must not claim the reporting turn). Offline join
        # prefers turn_id, falls back to log_id.
        "turn_id": turn_id,
        "ts": _now_iso(),
        "outcome": outcome.value,
        "namespace": namespace or "default",
    }
    if correct_intent is not None:
        entry["correct_intent"] = correct_intent
    if note is not None:
        # Free-text note: same masking as utterance/slots.
        entry["note"] = _mask_value(note, mask_fn)
    return entry


def build_router_log_entry(
    *,
    text: str,
    decision: str,
    candidates: list[dict[str, Any]],
    router_mode: str,
    model_version: Optional[str] = None,
    toolset_hash: Optional[str] = None,
    manifest_toolset_hash: Optional[str] = None,
    hash_match: Optional[bool] = None,
    status: str = "ok",
    raw_decision: Optional[str] = None,
    top1_risk: Optional[str] = None,
    turn_id: Optional[str] = None,
    latency_ms: float = 0.0,
    namespace: Optional[str] = None,
    session_id: Optional[str] = None,
    mask_fn: Optional[MaskFn] = default_mask,
    error: Optional[str] = None,
) -> dict[str, Any]:
    """One Step 2 router decision for the real-log reflux loop
    (Step 4 定稿). Offline, join on ``id`` with the recognition /
    feedback entries to label gray-zone and false-direct samples:
    ``final_intent`` / ``outcome`` are filled by that join, never
    guessed here. Text is masked by ``default_mask`` unless the
    caller passes ``mask_fn=None`` (raw, explicit opt-in -- the
    Engine/SetFit ``mask_fn=False`` form resolves to this)."""
    top = candidates[0] if candidates else None
    second = candidates[1] if len(candidates) > 1 else None
    entry: dict[str, Any] = {
        "kind": LOG_KIND_ROUTER,
        "id": uuid.uuid4().hex,
        "turn_id": turn_id or current_turn_id(),
        **_observation_fields(text),
        "ts": _now_iso(),
        "namespace": namespace or "default",
        "text": _mask_value(text, mask_fn),
        "router_mode": router_mode,
        "model_version": model_version,
        "toolset_hash": toolset_hash,
        "manifest_toolset_hash": manifest_toolset_hash,
        "hash_match": hash_match,
        "status": status,
        "decision": decision,
        # Raw three-state verdict before shadow/hash-drift
        # downgrades: in shadow mode ``decision`` is forced to
        # low_confidence, so without this the offline report
        # cannot measure direct precision at all.
        "raw_decision": raw_decision,
        "candidates": [
            {"intent": c.get("intent"),
             "confidence": c.get("confidence")} for c in candidates],
        "top1": top.get("intent") if top else None,
        # Risk tier of top1 at decision time (taxonomy may change
        # later; the log freezes the tier the verdict was made
        # under, so offline high-risk accounting cannot drift).
        "top1_risk": top1_risk,
        "top1_confidence": top.get("confidence") if top else None,
        "margin": (round(top["confidence"] - second["confidence"], 6)
                   if top and second else None),
        "latency_ms": round(float(latency_ms), 3),
        "final_intent": None,
        "outcome": None,
    }
    if session_id is not None:
        entry["session_id"] = _mask_session_id(session_id, mask_fn)
    if error:
        entry["error"] = _mask_value(error, mask_fn)
    return entry


_log = logging.getLogger("intentkit.feedback")


class AsyncJsonlLogSink:
    """Non-blocking JSONL sink for the reflux hook (Step 4 定稿).

    ``__call__`` only enqueues (bounded queue; overflow drops and
    counts in ``dropped_count`` -- telemetry must never stall or
    OOM the recognition path); a daemon writer thread appends
    lines and flushes per batch. ``close()`` drains. No fsync:
    this is training telemetry, not a ledger. Contains raw text
    unless the producer masked it -- same retention warning as
    JsonlLogSink.

    Rotation: when the file would exceed ``max_bytes`` (default
    32 MiB; ``None`` disables), the writer rolls it to
    ``<path>.1`` .. ``<path>.<backups>`` before writing the next
    batch, so a week of shadow traffic cannot grow one file
    without bound. Queue overflow and write failures increment
    ``dropped_count`` and log a warning -- drops are never
    silent. (``dropped`` remains as a read alias.)
    """

    def __init__(self, path, max_queue: int = 10000,
                 max_bytes: Optional[int] = 32 * 1024 * 1024,
                 backups: int = 5):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue(
            maxsize=max(1, int(max_queue)))
        self._max_bytes = max_bytes
        self._backups = max(0, int(backups))
        self._dropped = 0
        self._lock = threading.Lock()
        self._closed = False
        self._thread = threading.Thread(
            target=self._writer, name="intentkit-log-sink",
            daemon=True)
        self._thread.start()

    @property
    def dropped_count(self) -> int:
        with self._lock:
            return self._dropped

    @property
    def dropped(self) -> int:
        return self.dropped_count

    def _count_dropped(self, n: int, why: str) -> None:
        with self._lock:
            self._dropped += n
            total = self._dropped
        _log.warning("AsyncJsonlLogSink dropped %d log line(s) "
                     "(%s); total dropped=%d path=%s",
                     n, why, total, self.path)

    def __call__(self, entry: dict[str, Any]) -> None:
        try:
            line = json.dumps(entry, ensure_ascii=False)
        except (TypeError, ValueError):
            line = json.dumps(_json_safe(entry), ensure_ascii=False)
        with self._lock:
            closed = self._closed
        if closed:
            self._count_dropped(1, "sink closed")
            return
        try:
            self._queue.put_nowait(line)
        except queue.Full:
            self._count_dropped(1, "queue full")

    def _rotate(self) -> None:
        if self._backups == 0:
            self.path.unlink(missing_ok=True)
            return
        for i in range(self._backups, 0, -1):
            src = self.path if i == 1 else Path(
                f"{self.path}.{i - 1}")
            dst = Path(f"{self.path}.{i}")
            if src.exists():
                os.replace(src, dst)

    def _writer(self) -> None:
        fh = None
        size = 0
        try:
            while True:
                line = self._queue.get()
                if line is None:
                    self._queue.task_done()
                    break
                batch = [line]
                stop = False
                while True:
                    try:
                        nxt = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is None:
                        stop = True
                        self._queue.task_done()
                        break
                    batch.append(nxt)
                    self._queue.task_done()
                try:
                    if fh is None:
                        fh = open(self.path, "a", encoding="utf-8")
                        size = self.path.stat().st_size
                    for line in batch:
                        payload = line + "\n"
                        nbytes = len(payload.encode("utf-8"))
                        if self._max_bytes and size > 0 and \
                                size + nbytes > self._max_bytes:
                            fh.close()
                            fh = None
                            self._rotate()
                            fh = open(self.path, "a",
                                      encoding="utf-8")
                            size = 0
                        fh.write(payload)
                        size += nbytes
                    fh.flush()
                except OSError as exc:
                    self._count_dropped(
                        len(batch), f"write failed: {exc}")
                    if fh is not None:
                        try:
                            fh.close()
                        except OSError:
                            pass
                        fh = None
                self._queue.task_done()
                if stop:
                    break
        finally:
            if fh is not None:
                fh.close()

    def close(self, timeout: float = 5.0) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        try:
            self._queue.put(None, timeout=timeout)
        except queue.Full:
            return
        self._thread.join(timeout=timeout)

    def __enter__(self) -> "AsyncJsonlLogSink":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
