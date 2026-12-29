"""Candidate authority transformations and the final execution check."""
from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Callable, Optional

from .models import (
    AUTHORITY_DIRECT,
    AUTHORITY_NEEDS_REVIEW,
    AUTHORITY_VETO,
    Action,
    Candidate,
    RecognitionRequest,
    RecognitionResult,
    TraceStep,
    downgrade_authority,
)
from .policy import DecisionPolicy, confirm_question
from .result import build_result, slot_question
from .slots import missing_required, validate_slots
from .taxonomy import NONE_OF_ABOVE, UNKNOWN, Taxonomy


def stamp_direct(candidates: list[Candidate], reason: str,
                  expected: Optional[str] = None) -> list[Candidate]:
    """Grant direct authority to the top real candidate only.

    Called solely on paths that already earned it: rule
    accepts() and coarse plugin direct_hit. Every other
    candidate keeps its (default nominate_only) authority."""
    out = []
    stamped = False
    for c in candidates:
        # Explicit nominate/needs_review/veto is never upgraded,
        # even on a direct path -- the contradiction resolves
        # conservatively in policy.
        if not stamped and c.intent not in (UNKNOWN, NONE_OF_ABOVE) \
                and (expected is None or c.intent == expected) \
                and c.authority in (None, AUTHORITY_DIRECT):
            c = Candidate(
                c.intent, c.confidence, c.source, c.evidence,
                slots=dict(c.slots), authority=AUTHORITY_DIRECT,
                authority_reason=reason)
            stamped = True
        out.append(c)
    return out


def cap_authority(candidates: list[Candidate], cap: str,
                   reason: str) -> list[Candidate]:
    """Downgrade-only cap (backend failure / budget): weak
    evidence may ask, never execute."""
    return [
        Candidate(
            c.intent, c.confidence, c.source, c.evidence,
            slots=dict(c.slots),
            authority=downgrade_authority(c.authority, cap),
            authority_reason=(reason if downgrade_authority(c.authority, cap) != c.authority
                              else c.authority_reason))
        for c in candidates
    ]


def grant_unspecified(candidates: list[Candidate],
                       reason: str) -> list[Candidate]:
    """Host-installation grant: only the backend's top real
    candidate may be granted direct; runners-up keep their
    authority so filtering the top cannot promote them.
    Explicit nominate_only/needs_review/veto is preserved."""
    out = []
    granted = False
    for c in candidates:
        if not granted and c.intent not in (UNKNOWN, NONE_OF_ABOVE):
            granted = True
            if c.authority is None:
                c = Candidate(
                    c.intent, c.confidence, c.source, c.evidence,
                    slots=dict(c.slots), authority=AUTHORITY_DIRECT,
                    authority_reason=reason)
        out.append(c)
    return out


def authorize_final(
    req: RecognitionRequest, result: RecognitionResult,
    prior_flat: dict[str, Any], *, taxonomy: Taxonomy,
    policy: DecisionPolicy, now_fn: Callable[[], datetime],
) -> RecognitionResult:
    """Single final authorization choke point (audit 2026-12-24).

    Every pipeline path -- context, rule, coarse, LLM, slot
    fill, disambiguation -- passes here before sealing.
    Authority is monotonic: transformations may only keep or
    lower it, so an EXECUTE whose candidate is not direct is
    downgraded here however it was produced. Fail-closed on
    invalid confidence, disallowed intent, missing required
    slots, and ungrounded required enum/bool slots."""
    if result.action not in (Action.EXECUTE, Action.CONFIRM):
        return result
    spec = taxonomy.get(result.intent) if result.intent else None
    cand = next((c for c in result.candidates
                 if c.intent == result.intent), None)
    authority = cand.authority if cand is not None else None

    def downgrade(action, question, reason, missing=None):
        trace = [*result.trace,
                 TraceStep("authorize", f"{reason} -> {action.value}")]
        return build_result(
            spec=spec if action != policy.fallback_action else None,
            confidence=result.confidence
            if math.isfinite(result.confidence) else 0.0,
            action=action, candidates=result.candidates,
            slots=result.slots if spec is not None else {},
            missing=missing or [], question=question,
            source=result.source, trace=trace,
            prior_state=prior_flat, clarify_text=req.text,
            slots_raw=result.slots_raw,
            slot_sources=result.slot_sources,
            now_ts=now_fn().timestamp(),
            metadata={"authorize_downgrade": reason})

    if spec is None or not req.allows(spec.name):
        return downgrade(policy.fallback_action, None,
                         "intent unavailable/disallowed")
    if not math.isfinite(result.confidence) \
            or not 0.0 <= result.confidence <= 1.0:
        return downgrade(policy.fallback_action, None,
                         "invalid confidence")
    if authority == AUTHORITY_VETO:
        return downgrade(policy.fallback_action, None,
                         "veto authority")
    clean = validate_slots(spec, result.slots)
    missing = missing_required(spec, clean)
    # Required enum/bool slots need a recorded source
    # (rule/llm-grounded/inherited/user); a value with no
    # provenance is a hallucination until proven otherwise.
    for sl in spec.required_slots():
        if (sl.choices or sl.type == "boolean") \
                and sl.name in clean and sl.name not in missing:
            src = (result.slot_sources or {}).get(sl.name)
            prior_slots: dict[str, Any] = {}
            for key in ("slots", "pending_confirm", "inheritable_slots"):
                val = prior_flat.get(key)
                if isinstance(val, dict):
                    prior = val.get("slots") if key == "pending_confirm" else val
                    if isinstance(prior, dict):
                        prior_slots.update(prior)
            has_source = (isinstance(src, dict)
                          and bool(src.get("source"))) \
                or sl.name in prior_slots
            is_default = (sl.allow_default
                          and clean.get(sl.name) == sl.default)
            if not has_source and not is_default:
                missing.append(sl.name)
    if missing:
        return downgrade(Action.CLARIFY,
                         slot_question(spec, missing),
                         "missing/ungrounded required slots",
                         missing=missing)
    if result.action == Action.CONFIRM:
        return result
    # EXECUTE from here: only direct authority may execute.
    if authority == AUTHORITY_NEEDS_REVIEW:
        return downgrade(Action.CONFIRM,
                         confirm_question(spec, result.slots),
                         "needs_review authority")
    if authority != AUTHORITY_DIRECT:
        return downgrade(Action.CLARIFY,
                         f"你是想「{spec.label}」吗?",
                         "non-direct authority")
    prior_pending = (prior_flat.get("pending_confirm") or {})
    confirmed = prior_pending.get("intent") == spec.name
    if not confirmed and policy.needs_confirm(
            spec, result.confidence):
        return downgrade(Action.CONFIRM,
                         confirm_question(spec, result.slots),
                         "high-risk confirm owed")
    return result
