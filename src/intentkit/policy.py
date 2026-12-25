"""Decision policy: candidates + slots + risk -> action (DESIGN-v1 §5).

Pure function, kept separate from recognizers so the same recognizer stack
can serve a voice assistant (clarify liberally) and a vertical agent
(fallback to human) with different bars.

NOTE: the default thresholds are placeholders, NOT calibrated values.
Backend scores are raw (rule score / cosine / LLM self-report are not the
same quantity); set real bars from a labeled set via the evaluate module.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .models import (
    AUTHORITY_NEEDS_REVIEW,
    AUTHORITY_DIRECT,
    AUTHORITY_VETO,
    Action,
    Candidate,
    IntentSpec,
)
from .taxonomy import NONE_OF_ABOVE, UNKNOWN


def confirm_question(spec: IntentSpec, slots: Optional[dict] = None) -> str:
    """Confirm question carrying the slot values being confirmed.

    A bare "确认要执行「转账」吗?" asks the user to approve values
    they cannot see; the display must show what will execute
    (display_name labels, declared slot order). Hosts may reword
    but must keep the values (docs/USAGE.md)."""
    parts = []
    for slot in spec.slots:
        if slots and slot.name in slots and slots[slot.name] is not None:
            parts.append(f"{slot.display_name or slot.name}：{slots[slot.name]}")
    detail = f"（{'，'.join(parts)}）" if parts else ""
    return f"确认要执行「{spec.label}」{detail}吗?"


@dataclass
class DecisionPolicy:
    execute_threshold: float = 0.75    # >= -> execute (if slots complete)
    clarify_threshold: float = 0.45    # >= -> clarify/confirm, below -> fallback
    margin_threshold: float = 0.08     # top1-top2 gap required to not clarify
    # High-risk intents ALWAYS confirm by default, however confident
    # the recognizer is (eight-scenario validation 2026-12-13: high
    # confidence direct-execute was the single biggest multi-turn
    # failure -- confirm_reject scripts all derailed because the
    # confirm question was never asked). Confidence measures "did we
    # understand", not "may we act": payments/deletes/sends need the
    # user's explicit yes. Set False to restore the legacy bar below
    # (confirm only under high_risk_threshold) for deployments whose
    # high-risk actions are pre-authorized some other way. Every path
    # that can produce an execute (policy, slot-fill completion,
    # compound queue, residual probe, change-of-mind) consults
    # needs_confirm() so the switch is consistent everywhere.
    high_risk_always_confirm: bool = True
    high_risk_threshold: float = 0.92  # legacy bar when always-confirm is off
    # What unknown / too-low-confidence becomes: FALLBACK, or HUMAN for
    # vertical scenarios that hand off to a person.
    fallback_action: Action = Action.FALLBACK

    def needs_confirm(self, spec: Optional[IntentSpec],
                      confidence: float = 1.0) -> bool:
        """Single source of truth for the high-risk confirm rule.

        True when executing ``spec`` at ``confidence`` must be preceded
        by an explicit user confirmation. Callers that assemble an
        execute outside decide() (queue advancement, dependency fill,
        residual-probe synthetic items, slot-fill completion) must
        downgrade to CONFIRM when this returns True."""
        if spec is None or spec.risk != "high":
            return False
        if self.high_risk_always_confirm:
            return True
        return confidence < self.high_risk_threshold

    def is_ambiguous(self, candidates: list[Candidate]) -> bool:
        """Top two real intents too close to call (audit #9: the engine
        uses this to save disambiguation state and to ask about the
        ambiguity before asking about missing slots)."""
        ranked = [c for c in candidates
                  if c.intent not in (UNKNOWN, NONE_OF_ABOVE)
                  and c.authority != AUTHORITY_VETO]
        if len(ranked) < 2:
            return False
        top = ranked[0]
        if top.confidence < self.clarify_threshold:
            return False
        gap = top.confidence - ranked[1].confidence
        return gap < self.margin_threshold and top.confidence < 0.95

    def decide(
        self,
        candidates: list[Candidate],
        spec: Optional[IntentSpec],
        missing_slots: list[str],
        labels: Optional[dict[str, str]] = None,
        slots: Optional[dict] = None,
    ) -> tuple[Action, Optional[str], list[str]]:
        """Returns (action, clarify_question, selected_intents).

        ``labels`` maps intent name -> user-facing display_name for
        questions (audit #17); names without a label fall back to the
        internal intent name. ``spec``'s own label is used for the top
        intent when no mapping entry exists.

        ``spec`` is the spec of the best non-unknown candidate. An
        ``unknown`` candidate ranked first does not automatically veto
        it (audit #13): unknown only wins when it beats the best real
        intent by at least the margin threshold; a near-tie adopts the
        real intent and lets the normal bars decide."""
        ranked = [c for c in candidates if c.intent not in (UNKNOWN, NONE_OF_ABOVE)]
        if not ranked or spec is None:
            return self.fallback_action, None, []

        top = ranked[0]
        selected = [top.intent]
        labels = labels or {}

        def label(intent: str) -> str:
            if intent in labels:
                return labels[intent]
            return spec.label if spec is not None and intent == spec.name else intent

        unknown_conf = max(
            (c.confidence for c in candidates if c.intent in (UNKNOWN, NONE_OF_ABOVE)),
            default=None,
        )
        if (
            unknown_conf is not None
            and unknown_conf - top.confidence >= self.margin_threshold
        ):
            return self.fallback_action, None, []

        if top.confidence < self.clarify_threshold:
            return self.fallback_action, None, []

        # Authority cap BEFORE ambiguity: a vetoed candidate must
        # never reach the user as a disambiguation option (picking
        # it from a menu would launder veto into execute).
        if top.authority == AUTHORITY_VETO:
            return self.fallback_action, None, []

        # Ambiguous: runner-up too close -> let the user disambiguate.
        # Vetoed runners-up are not options.
        eligible = [c for c in ranked if c.authority != AUTHORITY_VETO]
        if len(eligible) >= 2 and self.is_ambiguous(candidates):
            q = f"你是想「{label(eligible[0].intent)}」，还是「{label(eligible[1].intent)}」?"
            return Action.CLARIFY, q, selected
        if missing_slots:
            names = "、".join(missing_slots)
            return Action.CLARIFY, f"还需要补充:{names}", selected
        if top.authority != AUTHORITY_DIRECT and top.authority != AUTHORITY_NEEDS_REVIEW:
            # nominate_only or unspecified: may only ask.
            return Action.CLARIFY, f"你是想「{label(top.intent)}」吗?", selected
        if top.authority == AUTHORITY_NEEDS_REVIEW:
            return Action.CONFIRM, confirm_question(spec, slots), selected

        if self.needs_confirm(spec, top.confidence):
            return Action.CONFIRM, confirm_question(spec, slots), selected

        if top.confidence >= self.execute_threshold:
            return Action.EXECUTE, None, selected

        return Action.CLARIFY, f"你是想「{label(top.intent)}」吗?", selected
