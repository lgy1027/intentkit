"""Build turn results and the next conversation context before sealing."""
from __future__ import annotations

import hashlib
import math
import secrets
from typing import Any, Optional

from .models import (
    Action,
    Candidate,
    IntentSpec,
    RecognitionResult,
    SubIntentResult,
    TraceStep,
)


def safe_attempts(value: Any, default: int = 0) -> int:
    # Defense in depth behind SessionState.parse: NaN/inf/negative
    # attempts must neither crash (int(inf) OverflowError) nor
    # clarify forever.
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value):
        return default
    return max(0, int(value))


def finite_timestamp(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value):
        return None
    return float(value)


INHERITABLE_TTL_SECONDS = 300.0


def collect_inheritable(
    spec: Optional[IntentSpec],
    slots: dict[str, Any],
    prior_state: Optional[dict[str, Any]] = None,
    now_ts: Optional[float] = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if spec is None:
        return out
    if (isinstance(prior_state, dict)
            and prior_state.get("last_intent") == spec.name
            and isinstance(prior_state.get("inheritable_slots"), dict)):
        ts = finite_timestamp(prior_state.get("inheritable_ts"))
        if now_ts is None or (ts is not None and 0.0 <= (now_ts - ts) <= INHERITABLE_TTL_SECONDS):
            out.update(prior_state["inheritable_slots"])
    for sl in spec.slots:
        if sl.inheritable and sl.name in slots and slots[sl.name] is not None:
            out[sl.name] = slots[sl.name]
    return out


def apply_inheritable(
    spec: IntentSpec,
    slots: dict[str, Any],
    prior_state: Optional[dict[str, Any]] = None,
    now_ts: Optional[float] = None,
) -> tuple[dict[str, Any], list[str]]:
    if not isinstance(prior_state, dict):
        return slots, []
    if prior_state.get("last_intent") != spec.name:
        return slots, []
    ts = finite_timestamp(prior_state.get("inheritable_ts"))
    if ts is None or now_ts is None:
        return slots, []
    age = now_ts - ts
    if age < 0.0 or age > INHERITABLE_TTL_SECONDS:
        return slots, []
    inh = prior_state.get("inheritable_slots")
    if not isinstance(inh, dict) or not inh:
        return slots, []
    out = dict(slots)
    inherited: list[str] = []
    for sl in spec.slots:
        if sl.inheritable and sl.name not in out and sl.name in inh and inh[sl.name] is not None:
            out[sl.name] = inh[sl.name]
            inherited.append(sl.name)
    return out, inherited


def build_slot_ledger(
    spec: Optional[IntentSpec],
    slots: dict[str, Any],
    sources: dict[str, Any],
    status: str,
    now_ts: Optional[float] = None,
) -> dict[str, Any]:
    """Minimal inheritance ledger (3+1): one entry per filled slot
    with value/evidence/source/status; relative entries also carry
    base/delta/resolved. This is the baseline a later "再加两个"
    resolves against -- without it the delta has nothing to add to."""
    if spec is None or not slots:
        return {}
    entries: dict[str, Any] = {}
    for name, value in slots.items():
        src = sources.get(name) if isinstance(sources, dict) else None
        src = src if isinstance(src, dict) else {}
        entry: dict[str, Any] = {
            "value": value,
            "evidence": src.get("raw_span", ""),
            "source": src.get("source", "unknown"),
            "status": status,
        }
        for key in ("base", "delta", "resolved"):
            if key in src:
                entry[key] = src[key]
        entries[name] = entry
    # No timestamp in the ledger: next_state must stay
    # deterministic for sync/async parity; freshness rides the
    # state envelope expiry / inheritable_ts.
    return {"intent": spec.name, "slots": entries}


def slot_question(spec: IntentSpec, missing: list[str]) -> str:
    for slot in spec.slots:
        if slot.name == missing[0] and slot.prompt:
            return slot.prompt
    for slot in spec.slots:
        if slot.name == missing[0] and slot.choices:
            options = "/".join(slot.choice_label(c) for c in slot.choices[:10])
            return f"还需要补充:{slot.name}（可选:{options}）"
    return f"还需要补充:{'、'.join(missing)}"


def build_result(
    *,
    spec: Optional[IntentSpec],
    confidence: float,
    action: Action,
    candidates: list[Candidate],
    slots: dict[str, Any],
    missing: list[str],
    question: Optional[str],
    source: str,
    trace: list[TraceStep],
    prior_state: Optional[dict[str, Any]] = None,
    metadata: Optional[dict[str, Any]] = None,
    clarify_text: str = "",
    clarify_options: Optional[list[str]] = None,
    slots_raw: Optional[dict[str, str]] = None,
    slot_sources: Optional[dict[str, Any]] = None,
    now_ts: Optional[float] = None,
) -> RecognitionResult:
    """Assemble a RecognitionResult + clean next_state."""
    intent = spec.name if spec and action not in (Action.FALLBACK, Action.HUMAN) else None
    merged_sources: dict[str, Any] = {}
    if isinstance(prior_state, dict) and isinstance(prior_state.get("slot_sources"), dict):
        merged_sources.update({
            k: v for k, v in prior_state["slot_sources"].items()
            if k in (slots or {}) and isinstance(v, dict)
        })
    if isinstance(slot_sources, dict):
        merged_sources.update({
            k: v for k, v in slot_sources.items()
            if k in (slots or {}) and isinstance(v, dict)
        })

    inh = (
        collect_inheritable(spec, slots, prior_state, now_ts=now_ts)
        if spec and action in (Action.EXECUTE, Action.CONFIRM, Action.CLARIFY)
        else {}
    )
    # Transition invariants: origin_text is written once by
    # the turn that opened the pending state and never overwritten
    # by follow-up replies; pending_confirm carries an absolute
    # expiry that re-asking does not slide.
    prior = prior_state if isinstance(prior_state, dict) else {}
    prior_pending = prior.get("pending_confirm")
    prior_pending = prior_pending if isinstance(prior_pending, dict) else {}
    same_pending = spec is not None and (
        prior.get("active_intent") == spec.name
        or prior_pending.get("intent") == spec.name)
    # Same chain: lineage/attempts carry only within one
    # pending chain -- same spec, or a disambiguation option of
    # that clarify (forked picks must still share one lineage).
    # A new intent starts a fresh chain: inheriting the old
    # lineage would derive an already-consumed confirm_id and
    # block a legitimate confirm; inheriting attempts would
    # exhaust a fresh clarify.
    prior_options = prior.get("clarify_options")
    same_chain = same_pending or spec is not None and isinstance(
        prior_options, list) and spec.name in prior_options
    prior_origin = prior.get("origin_text") or prior_pending.get(
        "origin_text", "")
    origin_text = (prior_origin if same_chain and prior_origin
                   else clarify_text or prior_origin)
    ledger_status = {
        Action.EXECUTE: "filled",
        Action.CONFIRM: "pending_confirm",
        Action.CLARIFY: "pending",
    }.get(action, "pending")
    ledger = build_slot_ledger(spec, slots, merged_sources, ledger_status, now_ts)
    # Pending lineage: one clarify->confirm chain = one lineage.
    # Forked copies of a clarify state share the lineage, and the
    # confirm_id is derived from it deterministically, so forks
    # cannot mint distinct confirm ids and double-execute; the
    # replay guard consumes the shared id once (boundary 2).
    lineage_id = ((prior.get("lineage_id")
                   or prior_pending.get("lineage_id"))
                  if same_chain else None)
    if not isinstance(lineage_id, str) or not lineage_id:
        lineage_id = None
    next_state: dict[str, Any] = {}
    if action == Action.CONFIRM and spec:
        lineage_id = lineage_id or secrets.token_hex(16)
        confirm_id = (prior_pending.get("confirm_id")
                      if same_pending else None) or hashlib.sha256(
                          f"confirm:{lineage_id}".encode()).hexdigest()[:32]
        next_state = {
            "pending_confirm": {
                "confirm_id": confirm_id,
                "lineage_id": lineage_id,
                "intent": spec.name,
                "slots": dict(slots),
                "confidence": float(confidence),
                "slot_sources": merged_sources,
                "origin_text": origin_text,
            },
            "slot_sources": merged_sources,
        }
    elif action == Action.EXECUTE and spec:
        next_state = {"last_intent": spec.name}
    elif action == Action.CLARIFY and spec:
        kind = "disambiguation" if clarify_options else ("slot_fill" if missing else "intent_confirmation")
        prior_attempts = (safe_attempts(prior_state.get("attempts"), 0)
                          if prior_state and same_chain else 0)
        option_authorities = {
            c.intent: c.authority for c in candidates
            if c.authority is not None
        }
        # Carry authority from prior clarify state when this turn
        # re-asks without fresh candidates.
        if not option_authorities and same_chain and isinstance(
                prior.get("clarify_option_authorities"), dict):
            option_authorities = dict(prior["clarify_option_authorities"])
        next_state = {
            "active_intent": spec.name,
            "lineage_id": lineage_id or secrets.token_hex(16),
            "clarify_kind": kind,
            **({"clarify_options": clarify_options} if clarify_options else {}),
            **({"clarify_option_authorities": option_authorities}
               if option_authorities else {}),
            "slots": dict(slots),
            "missing_slots": list(missing),
            "awaiting_slot": missing[0] if kind == "slot_fill" else None,
            "origin_text": origin_text,
            "confidence": float(confidence),
            "slot_sources": merged_sources,
            "attempts": prior_attempts,
        }
    if ledger and next_state:
        next_state["slot_ledger"] = ledger
    if inh and next_state:
        next_state["inheritable_slots"] = inh
        if now_ts is not None:
            next_state["inheritable_ts"] = float(now_ts)

    meta = dict(metadata or {})
    if merged_sources:
        meta["slot_sources"] = merged_sources
    if action == Action.CONFIRM and spec:
        meta["confirm_display"] = {
            "intent": spec.label,
            "slots": {
                k: {
                    "value": v,
                    "source": (merged_sources.get(k) or {}).get("source", "unknown"),
                }
                for k, v in (slots or {}).items()
            },
        }

    sub = SubIntentResult(
        id="turn-1",
        text=clarify_text or (prior_state or {}).get("origin_text", ""),
        intent=intent,
        confidence=float(confidence),
        action=action,
        slots=dict(slots),
        slots_raw=dict(slots_raw or {}),
        slot_sources=merged_sources,
        missing_slots=list(missing),
        clarify_question=question,
    )
    return RecognitionResult(
        intent=intent,
        confidence=float(confidence),
        action=action,
        slots=dict(slots),
        slots_raw=dict(slots_raw or {}),
        slot_sources=merged_sources,
        missing_slots=list(missing),
        clarify_question=question,
        candidates=candidates,
        intents=[sub],
        next_state=next_state,
        source=source,
        trace=trace,
        metadata=meta,
    )
