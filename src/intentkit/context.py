"""Minimal turn-level context handler: slot-filling (clarify) & confirm gate.

Handles only what belongs in an intent-recognition middleware:
1. ``pending_confirm``: strict confirmation / rejection / cancellation / escape.
2. ``clarify_kind``: disambiguation, intent confirmation or slot filling.

Complex multi-turn DM (queues, dependency graphs, cross-turn entity history,
topic-suspend stacks) is deliberately left to the host agent.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Optional

from .language import classify_confirm_reply, is_cancel
from .models import (
    Action,
    Candidate,
    IntentSpec,
    RecognitionRequest,
    RecognitionResult,
    SubIntentResult,
    TraceStep,
)
from .policy import DecisionPolicy
from .normalize import find_date, find_time
from .slots import (
    extract_slots_detailed,
    ground_backend_slots,
    missing_required,
    validate_slots,
)


def apply_defaults(spec: IntentSpec, slots: dict[str, Any]) -> dict[str, Any]:
    out = dict(slots)
    for slot in spec.slots:
        if slot.name not in out and slot.allow_default and slot.default is not None:
            out[slot.name] = slot.default
    return out


def slot_raw_strings(detailed: dict[str, tuple[Any, Any, Any]]) -> dict[str, str]:
    return {
        k: str(raw) for k, (val, raw, _span) in detailed.items()
        if raw is not None and raw != val
    }
from .taxonomy import Taxonomy

DEFAULT_STATE_CONFIDENCE = 0.85


def _safe_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_confidence(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return DEFAULT_STATE_CONFIDENCE
    v = float(value)
    return v if 0.0 <= v <= 1.0 else DEFAULT_STATE_CONFIDENCE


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
        ts = prior_state.get("inheritable_ts")
        if now_ts is None or (isinstance(ts, (int, float)) and 0.0 <= (now_ts - float(ts)) <= INHERITABLE_TTL_SECONDS):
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
    ts = prior_state.get("inheritable_ts")
    if not isinstance(ts, (int, float)) or now_ts is None:
        return slots, []
    age = now_ts - float(ts)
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
    next_state: dict[str, Any] = {}
    if action == Action.CONFIRM and spec:
        next_state = {
            "pending_confirm": {
                "intent": spec.name,
                "slots": dict(slots),
                "confidence": float(confidence),
                "slot_sources": merged_sources,
            },
            "slot_sources": merged_sources,
        }
    elif action == Action.EXECUTE and spec:
        next_state = {"last_intent": spec.name}
    elif action == Action.CLARIFY and spec:
        kind = "disambiguation" if clarify_options else ("slot_fill" if missing else "intent_confirmation")
        prior_attempts = _safe_int(prior_state.get("attempts"), 0) if prior_state else 0
        next_state = {
            "active_intent": spec.name,
            "clarify_kind": kind,
            **({"clarify_options": clarify_options} if clarify_options else {}),
            "slots": dict(slots),
            "missing_slots": list(missing),
            "awaiting_slot": missing[0] if kind == "slot_fill" else None,
            "origin_text": clarify_text or (prior_state or {}).get("origin_text", ""),
            "confidence": float(confidence),
            "slot_sources": merged_sources,
            "attempts": prior_attempts,
        }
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


@dataclass
class PendingFill:
    """Per-turn rule matches for one fixed tool, before optional backend IO."""
    spec: IntentSpec
    now: datetime
    detailed: dict[str, tuple[Any, Any, tuple[int, int]]]
    targets: list[str]
    reply: Optional[str]


def _plain_reply(text: str) -> Optional[str]:
    """Conservative whole-value fallback for an explicitly requested free-text field."""
    value = text.strip().rstrip("。！!")
    if not re.fullmatch(r"[\w .'-]{1,32}", value):
        return None
    if not value.startswith(("就选", "就用", "选")) and classify_confirm_reply(value, strict=False):
        return None
    if re.search(r"到|然后|同时|以及|还有|帮我|我要|^取消|^算了", value):
        return None
    value = re.sub(r"^(?:就选|就用|选|用|是)(?=.)", "", value).strip()
    return re.sub(r"(?<=.)[吧啊呀呢哦]$", "", value).strip() or None


class ContextHandler:
    """Step 0: resolve pending_confirm or pending_clarify before new recognition."""

    def __init__(
        self,
        taxonomy: Taxonomy,
        policy: DecisionPolicy,
        *,
        fast_path: Any = None,
        max_clarify_attempts: int = 2,
        topic_switch_threshold: float = 0.85,
        now_fn: Optional[Callable[[], datetime]] = None,
    ):
        self.taxonomy = taxonomy
        self.policy = policy
        self.fast_path = fast_path
        self.max_clarify_attempts = max(1, int(max_clarify_attempts))
        self.topic_switch_threshold = float(topic_switch_threshold)
        self.now_fn = now_fn or datetime.now

    def _escape_intent(self, text: str, request: RecognitionRequest, exclude: Optional[str] = None) -> Optional[str]:
        """Detect a clear high-confidence switch to another allowed intent via fast_path."""
        if self.fast_path is None:
            return None
        stage = self.fast_path.recognize(request, self.taxonomy)
        # An explicit topic change plus a new rule candidate is enough to
        # leave slot filling. The normal pipeline still decides the action.
        if (request.state.get("clarify_kind") == "slot_fill"
                and text.lstrip().startswith(("另外", "换个话题", "还有件事", "还有一件事"))):
            top = stage.top()
            if (top and top.intent != exclude and request.allows(top.intent)
                    and top.confidence >= self.policy.clarify_threshold):
                return top.intent
        for c in stage.candidates:
            if c.intent != exclude and c.confidence >= self.topic_switch_threshold and request.allows(c.intent):
                return c.intent
        return None

    def handle(
        self,
        request: RecognitionRequest,
        state: dict[str, Any],
    ) -> Optional[RecognitionResult | PendingFill]:
        if not state:
            return None
        if isinstance(state.get("pending_confirm"), dict) and state["pending_confirm"]:
            return self._handle_confirm(request, state)
        if isinstance(state.get("active_intent"), str) and state["active_intent"]:
            if state["clarify_kind"] == "slot_fill":
                return self._prepare_slot_fill(request, state)
            return self._handle_choice(request, state)
        return None

    def _handle_confirm(self, request: RecognitionRequest, state: dict[str, Any]) -> Optional[RecognitionResult]:
        pending = state["pending_confirm"]
        intent_name = pending.get("intent")
        spec = self.taxonomy.get(intent_name) if isinstance(intent_name, str) else None
        if spec is None or not request.allows(spec.name):
            return build_result(
                spec=None, confidence=0.0, action=self.policy.fallback_action,
                candidates=[], slots={}, missing=[], question=None,
                source="context", trace=[TraceStep("context", "pending confirm intent unavailable")],
                prior_state=state, clarify_text=request.text,
            )

        raw_slots = pending.get("slots") if isinstance(pending.get("slots"), dict) else {}
        slots = validate_slots(spec, apply_defaults(spec, raw_slots))
        missing = missing_required(spec, slots)
        conf = _safe_confidence(pending.get("confidence"))
        sources = pending.get("slot_sources") if isinstance(pending.get("slot_sources"), dict) else {}

        reply = classify_confirm_reply(request.text, strict=(spec.risk == "high"))
        if reply == "confirm":
            if missing:
                q = slot_question(spec, missing)
                return build_result(
                    spec=spec, confidence=conf, action=Action.CLARIFY,
                    candidates=[Candidate(spec.name, conf, "context", "missing slot before confirm")],
                    slots=slots, missing=missing, question=q, source="context",
                    trace=[TraceStep("context", f"confirm blocked: missing {missing}")],
                    prior_state=state, clarify_text=request.text, slot_sources=sources,
                )
            return build_result(
                spec=spec, confidence=max(conf, 0.95), action=Action.EXECUTE,
                candidates=[Candidate(spec.name, max(conf, 0.95), "context", "user confirmed")],
                slots=slots, missing=[], question=None, source="context",
                trace=[TraceStep("context", f"confirmed -> execute {spec.name}")],
                prior_state=state, clarify_text=request.text, slot_sources=sources,
                now_ts=self.now_fn().timestamp(),
            )

        if reply in ("reject", "cancel"):
            return build_result(
                spec=None, confidence=0.95, action=self.policy.fallback_action,
                candidates=[], slots={}, missing=[], question=None, source="context",
                trace=[TraceStep("context", f"pending confirm {reply}")],
                prior_state=state, clarify_text=request.text,
                metadata={"cancelled_intent": spec.name} if reply == "cancel" else {"confirm_rejected": spec.name},
            )

        if self._escape_intent(request.text, request, exclude=spec.name):
            return None  # Escape hatch: clear confirm and re-enter pipeline

        q = f"请明确回复「确认」以执行「{spec.label}」，或回复「取消」"
        return build_result(
            spec=spec, confidence=conf, action=Action.CONFIRM,
            candidates=[Candidate(spec.name, conf, "context", "awaiting explicit confirm")],
            slots=slots, missing=missing, question=q, source="context",
            trace=[TraceStep("context", "unclear confirm reply -> re-ask")],
            prior_state=state, clarify_text=request.text, slot_sources=sources,
        )

    def _handle_choice(self, request: RecognitionRequest, state: dict[str, Any]) -> Optional[RecognitionResult]:
        names = state.get("clarify_options", [state["active_intent"]])
        specs = [self.taxonomy.get(name) for name in names]
        reply = classify_confirm_reply(request.text, strict=False)
        attempts = _safe_int(state.get("attempts")) + 1

        def stop(reason: str) -> RecognitionResult:
            return build_result(
                spec=None, confidence=0.0, action=self.policy.fallback_action,
                candidates=[], slots={}, missing=[], question=None, source="context",
                trace=[TraceStep("context", reason)], clarify_text=request.text,
            )

        if any(not spec or not request.allows(spec.name) for spec in specs):
            return stop("clarification unavailable")
        if reply in ("reject", "cancel"):
            return stop("clarification rejected")

        answer = request.text.strip().strip("。.!！").casefold()
        matches = [spec for spec in specs if answer in (spec.name.casefold(), spec.label.casefold())]
        selected = matches[0] if len(matches) == 1 else None
        if len(specs) == 2:
            question = f"你是想「{specs[0].label}」，还是「{specs[1].label}」?"
            if answer in ("1", "一", "第一个", "第一项", "前者", "first", "first one"):
                selected = specs[0]
            elif answer in ("2", "二", "第二个", "第二项", "后者", "second", "second one"):
                selected = specs[1]
        else:
            question = f"你是想「{specs[0].label}」吗?"
            if reply == "confirm":
                selected = specs[0]

        if selected is None:
            switch = self._escape_intent(request.text, request, exclude=names[0])
            if switch and switch not in names:
                return None
            if attempts > self.max_clarify_attempts:
                return stop("clarification attempts exhausted")
            return build_result(
                spec=specs[0], confidence=_safe_confidence(state.get("confidence")),
                action=Action.CLARIFY, candidates=[], slots=state.get("slots") or {},
                missing=state.get("missing_slots") or [], question=question, source="context",
                trace=[TraceStep("context", "awaiting explicit choice")],
                prior_state={**state, "attempts": attempts}, clarify_options=state.get("clarify_options"),
            )

        # Only the first candidate owns the stored slots. Re-extract for a different schema.
        now = self.now_fn()
        if selected.name == names[0]:
            slots = state.get("slots") or {}
            sources = state.get("slot_sources") or {}
        else:
            detailed = extract_slots_detailed(selected, state.get("origin_text") or "", now)
            slots = {k: v for k, (v, _, _) in detailed.items()}
            sources = {k: {"source": "rule", "raw_span": raw} for k, (_, raw, _) in detailed.items()}
        slots = validate_slots(selected, apply_defaults(selected, slots))
        missing = missing_required(selected, slots)
        if missing:
            action, question = Action.CLARIFY, slot_question(selected, missing)
        elif self.policy.needs_confirm(selected, 1.0):
            action, question = Action.CONFIRM, f"确认要执行「{selected.label}」吗?"
        else:
            action, question = Action.EXECUTE, None
        return build_result(
            spec=selected, confidence=1.0, action=action,
            candidates=[Candidate(selected.name, 1.0, "context")],
            slots=slots, missing=missing, question=question, source="context",
            trace=[TraceStep("context", f"selected {selected.name}")],
            clarify_text=state.get("origin_text") or request.text, slot_sources=sources,
            now_ts=now.timestamp(),
        )

    def _prepare_slot_fill(
        self, request: RecognitionRequest, state: dict[str, Any],
    ) -> Optional[RecognitionResult | PendingFill]:
        intent_name = state["active_intent"]
        spec = self.taxonomy.get(intent_name)
        if spec is None or not request.allows(spec.name):
            return None

        if is_cancel(request.text):
            return build_result(
                spec=None, confidence=0.95, action=self.policy.fallback_action,
                candidates=[], slots={}, missing=[], question=None, source="context",
                trace=[TraceStep("context", f"cancelled {spec.name}")],
                prior_state=state, clarify_text=request.text,
                metadata={"cancelled_intent": spec.name},
            )

        if self._escape_intent(request.text, request, exclude=spec.name):
            return None  # Escape hatch: clear clarify and re-enter pipeline

        prior_slots = dict(state.get("slots") or {})
        awaiting = state["awaiting_slot"]
        slot_spec = next((s for s in spec.slots if s.name == awaiting), None)
        if slot_spec is None or awaiting in prior_slots:
            return build_result(
                spec=None, confidence=0.0, action=self.policy.fallback_action,
                candidates=[], slots={}, missing=[], question=None, source="context",
                trace=[TraceStep("context", "invalid pending slot")],
            )
        now = self.now_fn()
        detailed = extract_slots_detailed(spec, request.text, now, awaiting_slot=awaiting)
        # One literal can match multiple fields of the same type (e.g. two dates).
        # Leave the assignment to the fixed-tool extractor or the next question.
        counts = Counter(span for _, _, span in detailed.values())
        # A schema default has no user source and may be replaced by this reply.
        prior_sources = state.get("slot_sources") or {}
        fixed = set(prior_slots) - {
            s.name for s in spec.slots if s.allow_default and s.default is not None
            and s.name not in prior_sources and prior_slots.get(s.name) == s.default
        }
        detailed = {k: item for k, item in detailed.items()
                    if counts[item[2]] == 1 and k not in fixed}
        if awaiting in detailed and re.match(
            r"^(?:查一下|查查|帮我查|帮我找|我要|我想|请帮我)", request.text.strip()
        ) and not any(label and label in request.text for label in (awaiting, slot_spec.display_name)):
            detailed.pop(awaiting)
        targets = [s.name for s in spec.slots if s.name not in fixed and s.name not in detailed]
        if any(str(raw).strip() == request.text.strip() for _, raw, _ in detailed.values()):
            targets = []  # An exact rule answer needs no backend call.
        reply = None
        if (not detailed and slot_spec.free_text and slot_spec.type == "string"
                and not slot_spec.pattern and not slot_spec.choices):
            reply = _plain_reply(request.text)
            if reply:
                # A reply that IS a temporal expression is not a
                # free-text entity ("明天呢" is not a city); a
                # longer reply containing one ("明天见") is content.
                core = reply.rstrip("呢吧啊呀哦")
                fd = find_date(core, now.date())
                ft = find_time(core)
                spans = [x[1] for x in (fd, ft) if x]
                if spans and min(a for a, _ in spans) == 0 and \
                        max(b for _, b in spans) >= len(core):
                    reply = None
            if reply and re.fullmatch(r"[\u4e00-\u9fff]{1,4}|[A-Za-z0-9_-]{1,24}", reply):
                targets = []
        return PendingFill(spec, now, detailed, targets, reply)

    def finish_slot_fill(
        self, request: RecognitionRequest, fill: PendingFill,
        backend: Optional[tuple[dict, dict]] = None,
    ) -> RecognitionResult:
        spec, now, detailed = fill.spec, fill.now, fill.detailed
        state = request.state
        awaiting = state["awaiting_slot"]
        prior_slots = state.get("slots") or {}
        prior_sources = state.get("slot_sources") or {}
        new_slots = {k: v for k, (v, _r, _s) in detailed.items()}
        new_raw = slot_raw_strings(detailed)
        new_sources = {
            k: {"source": "rule", "raw_span": raw}
            for k, (_v, raw, _span) in detailed.items()
        }

        if backend is not None:
            values, raw = backend
            grounded, fragments, _ = ground_backend_slots(
                spec, values, raw, request.text, now, awaiting_slot=awaiting)
            for name, value in grounded.items():
                if name not in fill.targets:
                    continue
                new_slots[name] = value
                fragment = fragments.get(name, value)
                new_sources[name] = {"source": "llm", "raw_span": fragment}
                if fragment != value:
                    new_raw[name] = fragment
        if not new_slots and fill.reply:
            new_slots[awaiting] = fill.reply
            new_raw[awaiting] = fill.reply
            new_sources[awaiting] = {"source": "user_clarify", "raw_span": fill.reply}

        merged = validate_slots(spec, apply_defaults(spec, {**prior_slots, **new_slots}))
        merged_sources = {**prior_sources, **new_sources}
        missing = missing_required(spec, merged)
        conf = _safe_confidence(state.get("confidence"))

        if not missing:
            if self.policy.needs_confirm(spec, conf):
                q = f"确认要执行「{spec.label}」吗?"
                return build_result(
                    spec=spec, confidence=conf, action=Action.CONFIRM,
                    candidates=[Candidate(spec.name, conf, "context", "slots filled, high risk confirm")],
                    slots=merged, missing=[], question=q, source="context",
                    trace=[TraceStep("context", f"slots filled -> confirm {spec.name}")],
                    prior_state=state, clarify_text=request.text,
                    slots_raw=new_raw, slot_sources=merged_sources,
                    now_ts=now.timestamp(),
                )
            return build_result(
                spec=spec, confidence=max(conf, 0.9), action=Action.EXECUTE,
                candidates=[Candidate(spec.name, max(conf, 0.9), "context", "slots filled")],
                slots=merged, missing=[], question=None, source="context",
                trace=[TraceStep("context", f"slots filled -> execute {spec.name}")],
                prior_state=state, clarify_text=request.text,
                slots_raw=new_raw, slot_sources=merged_sources,
                now_ts=now.timestamp(),
            )

        progress = any(k in merged and merged[k] != prior_slots.get(k) for k in new_slots)
        attempts = 0 if progress else _safe_int(state.get("attempts"), 0) + 1
        if attempts > self.max_clarify_attempts:
            return build_result(
                spec=None, confidence=0.0, action=self.policy.fallback_action,
                candidates=[], slots={}, missing=[], question=None, source="context",
                trace=[TraceStep("context", f"max clarify attempts ({attempts}) reached")],
                prior_state=state, clarify_text=request.text,
                metadata={"abandoned_intent": spec.name},
            )

        q = slot_question(spec, missing)
        updated_prior = {**state, "attempts": attempts}
        return build_result(
            spec=spec, confidence=conf, action=Action.CLARIFY,
            candidates=[Candidate(spec.name, conf, "context", "still missing slots")],
            slots=merged, missing=missing, question=q, source="context",
            trace=[TraceStep("context", f"still missing {missing}, attempt={attempts}")],
            prior_state=updated_prior, clarify_text=request.text,
            slots_raw=new_raw, slot_sources=merged_sources,
        )
