"""Minimal turn-level context handler: slot-filling (clarify) & confirm gate.

Handles only what belongs in an intent-recognition middleware:
1. ``pending_confirm``: strict confirmation / rejection / cancellation / escape.
2. ``clarify_kind``: disambiguation, intent confirmation or slot filling.

Complex multi-turn DM (queues, dependency graphs, cross-turn entity history,
topic-suspend stacks) is deliberately left to the host agent.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Optional

from .grounding import ground_backend_slots
from .language import (
    classify_confirm_reply,
    is_cancel,
    negation_scopes_mention,
    parse_relative_delta,
    replacement_marker_negated,
)
from .models import (
    AUTHORITY_DIRECT,
    AUTHORITY_NEEDS_REVIEW,
    AUTHORITY_VETO,
    Action,
    Candidate,
    IntentSpec,
    RecognitionRequest,
    RecognitionResult,
    TraceStep,
)
from .normalize import find_date, find_time
from .policy import DecisionPolicy, confirm_question
from .result import build_result, finite_timestamp, safe_attempts, slot_question
from .slots import (
    extract_slots_detailed,
    has_correction,
    missing_required,
    slot_raw_strings,
    slot_source,
    validate_slots,
)
from .taxonomy import Taxonomy

DEFAULT_STATE_CONFIDENCE = 0.85


def _safe_confidence(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return DEFAULT_STATE_CONFIDENCE
    v = float(value)
    return v if 0.0 <= v <= 1.0 else DEFAULT_STATE_CONFIDENCE


def _ledger_base(spec: IntentSpec, name: str,
                 prior_state: Optional[dict[str, Any]]) -> Any:
    if not isinstance(prior_state, dict):
        return None
    ledger = prior_state.get("slot_ledger")
    if isinstance(ledger, dict) and ledger.get("intent") == spec.name:
        entry = (ledger.get("slots") or {}).get(name)
        if isinstance(entry, dict) and isinstance(entry.get("value"), (int, float)) \
                and not isinstance(entry.get("value"), bool):
            return entry["value"]
    if prior_state.get("active_intent") == spec.name:
        value = (prior_state.get("slots") or {}).get(name)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return value
    if prior_state.get("last_intent") == spec.name:
        value = (prior_state.get("inheritable_slots") or {}).get(name)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return value
    return None


_TOTAL_RE = re.compile(
    r"(?:一共|总共|合计|共计)\s*"
    r"(\d+(?:\.\d+)?[万亿]?|[零〇一二两三四五六七八九十百千万亿点]+)")
_MONEY_UNITS = ("美元", "欧元", "日元", "港币", "元", "块", "¥", "￥", "$")
_CORRECTED_TOTAL_RE = re.compile(
    r"(改成|换成|改为|换到)\s*"
    r"(\d+(?:\.\d+)?[万亿]?|[零〇一二两三四五六七八九十百千万亿点]+)")


def _total_anchored(spec: IntentSpec, slot, text: str,
                    start: int, end: int) -> bool:
    """kind=total anchor check: the total must belong to this
    slot -- declared unit right after the number, a money suffix
    only for money slots, or the slot label next to it. An
    unanchored total ("一共五百元" for a party-size slot) never
    wins over delta arithmetic (72f724a audit H3)."""
    suffix = text[end:end + 4]
    if slot.unit and slot.unit in suffix[:3]:
        return True
    siblings = [s.unit for s in spec.slots
                if s.name != slot.name and s.unit]
    if any(suffix.startswith(u) for u in siblings):
        return False
    if suffix.startswith(_MONEY_UNITS):
        return slot.type == "money"
    if slot.type == "money":
        return False
    labels = [x for x in (slot.description, slot.display_name) if x]
    head = text[max(0, start - 8):start]
    if any(head.endswith(x) or suffix.startswith(x) for x in labels):
        return True
    # No declared unit: a unit-like suffix （个人/小时/位） anchors
    # it to a quantity; a bare number with no suffix is unanchored.
    return bool(re.match(r"[个位名人次件份张台辆小时分钟秒天日周月年"
                         r"公里千米米公斤斤克%％]", suffix))


def _explicit_total(spec: IntentSpec, slot, text: str):
    """Last valid explicit total for ``slot`` as (value, fragment)
    or None. Negated totals ("不要一共五个人") and superseded
    totals ("一共五个人改成三个人" -> corrected 3) are validated
    through the same negation/correction semantics as slots."""
    from .normalize import parse_chinese_number

    text = text or ""
    valid = None
    for m in _TOTAL_RE.finditer(text):
        if negation_scopes_mention(text, m.start()):
            continue
        if not _total_anchored(spec, slot, text, m.start(), m.end()):
            continue
        # Corrected total: X改成Y right after the total -- Y is
        # the total now, X must not win.
        cm = _CORRECTED_TOTAL_RE.match(text, m.end())
        # Allow a unit between total number and marker
        # ("一共五个人改成三个人").
        if cm is None:
            unit_gap = re.match(r"[个位名人次件份张台辆]{0,2}", text[m.end():])
            cm = _CORRECTED_TOTAL_RE.match(
                text, m.end() + (unit_gap.end() if unit_gap else 0))
        if cm is not None and not replacement_marker_negated(
                text, cm.start()):
            corrected = parse_chinese_number(cm.group(2))
            if corrected is not None and math.isfinite(corrected) \
                    and _total_anchored(spec, slot, text,
                                        cm.start(), cm.end()):
                valid = (corrected, text[m.start():cm.end()])
                continue
            continue  # superseded, Y unanchored: total is dead
        total = parse_chinese_number(m.group(1))
        if total is not None and math.isfinite(total):
            valid = (total, m.group(0))
    return valid


def resolve_relative_slots(
    spec: IntentSpec,
    text: str,
    slots: dict[str, Any],
    sources: dict[str, Any],
    prior_state: Optional[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve a relative-quantity delta against the ledger baseline.

    "再加两个人" with baseline 3 -> 5 (base/delta/resolved recorded
    in the slot source). No baseline: the delta number must not
    masquerade as the absolute value, so a slot bound to exactly
    the delta is dropped back to missing and the flow clarifies.
    Ambiguous multi-numeric schemas are left untouched."""
    parsed = parse_relative_delta(text)
    if parsed is None:
        return slots, sources
    delta, fragment = parsed
    numeric = [sl for sl in spec.slots
               if sl.type in ("integer", "number", "money")]
    if not numeric:
        return slots, sources
    if len(numeric) == 1:
        targets = numeric
    else:
        targets = [sl for sl in numeric
                   if isinstance(slots.get(sl.name), (int, float))
                   and float(slots[sl.name]) == abs(delta)]
        if len(targets) != 1:
            return slots, sources
    slot = targets[0]
    out_slots, out_sources = dict(slots), dict(sources)
    # Semantic matrix: a validated explicit total ("一共五个人",
    # kind=total) is the absolute value and wins over delta
    # arithmetic -- resolving base+delta over it double-counts
    # (4 + 2 != stated 5). Unanchored/negated/superseded totals
    # do not (see _explicit_total).
    explicit = _explicit_total(spec, slot, text or "")
    if explicit is not None:
        total, fragment_total = explicit
        if slot.type == "integer" or float(total).is_integer():
            total = int(total)
        out_slots[slot.name] = total
        out_sources[slot.name] = {
            "source": "explicit_total", "kind": "total",
            "raw_span": fragment_total, "resolved": total}
        return out_slots, out_sources
    base = _ledger_base(spec, slot.name, prior_state)
    if base is None:
        if isinstance(out_slots.get(slot.name), (int, float)) \
                and float(out_slots[slot.name]) == abs(delta):
            out_slots.pop(slot.name, None)
            out_sources.pop(slot.name, None)
        return out_slots, out_sources
    resolved = float(base) + delta
    if not math.isfinite(resolved) or abs(resolved) > 1e15 \
            or (resolved < 0 and slot.type in ("integer", "number")):
        # Precision-destroying magnitude: drop back to missing
        # and clarify instead of filling an unrepresentable value.
        out_slots.pop(slot.name, None)
        out_sources.pop(slot.name, None)
        return out_slots, out_sources
    if slot.type == "integer" or float(resolved).is_integer():
        resolved = int(resolved)
    out_slots[slot.name] = resolved
    out_sources[slot.name] = {
        "source": "relative", "raw_span": fragment,
        "base": base, "delta": delta, "resolved": resolved,
    }
    return out_slots, out_sources


@dataclass
class PendingFill:
    """Per-turn rule matches for one fixed tool, before optional backend IO."""
    spec: IntentSpec
    now: datetime
    detailed: dict[str, tuple[Any, Any, tuple[int, int]]]
    targets: list[str]
    reply: Optional[str]
    # Non-pure-value reply (去深圳/回深圳/我想去深圳玩): the whole
    # reply must not bind as the value. Only a grounded backend
    # extract binds; backend failure/empty/no-backend clarifies
    # instead of binding the dirty whole.
    reply_needs_backend: bool = False


# Closed-class interjections: finite set, safe to strip
# deterministically (A). Open-class residue (prepositions,
# verb remnants, possessive suffix) is never stripped by table --
# it marks the reply for LLM fill instead (B), because the table
# would grow into maintaining a language and mis-strip entities
# that legitimately contain those characters.
_CLOSED_FILLER_PREFIX = ("那个", "嗯", "啊", "哦", "呃")


def _strip_closed_fillers(value: str) -> str:
    changed = True
    while changed and len(value) > 1:
        changed = False
        for prefix in _CLOSED_FILLER_PREFIX:
            if value.startswith(prefix) and len(value) > len(prefix):
                value = value[len(prefix):].strip()
                changed = True
                break
    # Trailing particle strips only off a >=2-char remainder:
    # "晴天吧" -> 晴天, but "酒吧" is a value, not 酒 + 吧.
    return re.sub(r"(?<=..)[吧啊呀呢哦]$", "", value).strip()


# Whitelist for direct binding a focused free-text reply without a
# backend call. Inverted from the old filler-marker blacklist
#: a reply direct-binds only when shaped
# like a pure value -- an ASCII phrase, or a Han noun phrase with
# no sentence-function character (particle/pronoun/directional
# residue) and no possessive trailing 的. Long noun phrases
# (内蒙古自治区/上海科技有限公司/周杰伦的晴天) are values; sentences
# (回深圳/深圳了/我想去深圳玩) route to grounded LLM fill and
# clarify when the backend returns nothing. A false route costs
# one call; a false direct bind is a mis-execution.
_SENTENCE_CHARS = frozenset("了哈吧啊哦嗯呢吗么着过地得那这我你他她想请帮"
                            "去到从在就回往飞向朝换打开放关听看查订买吃喝"
                            "玩走唱说写读")


def _pure_value_reply(value: str) -> bool:
    if re.fullmatch(r"[A-Za-z0-9_-]+(?: [A-Za-z0-9_-]+)*", value):
        return len(value) <= 32
    if not re.fullmatch(r"[\u4e00-\u9fff]{1,16}", value):
        return False
    if value.endswith("的"):
        return False
    return not any(ch in _SENTENCE_CHARS for ch in value)


def _plain_reply(text: str) -> Optional[str]:
    """Conservative whole-value fallback for an explicitly requested free-text field."""
    value = _strip_closed_fillers(text.strip().rstrip("。！!"))
    if value in _CLOSED_FILLER_PREFIX:
        return None  # A bare interjection is not a value.
    if not re.fullmatch(r"[\w .'-]{1,32}", value):
        return None
    if not value.startswith(("就选", "就用", "选")) and classify_confirm_reply(value, strict=False):
        return None
    # Internal 到 is a route phrase （北京到上海）, not a value;
    # leading 到 is filler residue handled by LLM fill.
    if re.search(r".到|然后|同时|以及|还有|帮我|我要|^取消|^算了", value):
        return None
    value = re.sub(r"^(?:就选|就用|选|用|是)(?=.)", "", value).strip()
    return _strip_closed_fillers(value) or None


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
        state_now_fn: Callable[[], float] = time.time,
    ):
        self.taxonomy = taxonomy
        self.policy = policy
        self.fast_path = fast_path
        self.max_clarify_attempts = max(1, int(max_clarify_attempts))
        self.topic_switch_threshold = float(topic_switch_threshold)
        self.now_fn = now_fn or datetime.now
        self.state_now_fn = state_now_fn

    def _matched_intent(self, text: str, request: RecognitionRequest, current: str) -> Optional[str]:
        """Prefer a clear topic switch, otherwise detect a restated request."""
        if self.fast_path is None:
            return None
        try:
            from .recognizers.base import validate_stage_result
            stage = validate_stage_result(
                self.fast_path.recognize(request, self.taxonomy))
        except Exception:
            return None
        if stage is None:
            return None
        # An explicit topic change plus a new rule candidate is enough to
        # leave slot filling. The normal pipeline still decides the action.
        if (request.state.get("clarify_kind") == "slot_fill"
                and text.lstrip().startswith(("另外", "换个话题", "还有件事", "还有一件事"))):
            top = stage.top()
            if (top and top.intent != current and request.allows(top.intent)
                    and top.confidence >= self.policy.clarify_threshold):
                return top.intent
        matched = None
        for c in stage.candidates:
            if c.confidence < self.topic_switch_threshold or not request.allows(c.intent):
                continue
            if c.intent != current:
                return c.intent
            matched = current
        return matched

    def handle(
        self,
        request: RecognitionRequest,
        state: dict[str, Any],
    ) -> Optional[RecognitionResult | PendingFill]:
        if not state:
            return None
        if isinstance(state.get("pending_confirm"), dict) and state["pending_confirm"]:
            result = self._handle_confirm(request, state)
            # Only unchanged re-asks consume the budget. Corrections reset it.
            if (result is not None and result.action == Action.CONFIRM
                    and result.slots == state["pending_confirm"].get("slots", {})):
                attempts = safe_attempts(state.get("attempts")) + 1
                if attempts > self.max_clarify_attempts:
                    request.state = {}
                    return None
                result.next_state["attempts"] = attempts
            return result
        if isinstance(state.get("active_intent"), str) and state["active_intent"]:
            if state.get("clarify_kind") == "slot_fill":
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

        # Present-but-non-finite expiry (NaN/inf/junk) is expired,
        # never immortal; absent expiry is the legacy hand-built
        # shape and stays governed by the envelope TTL.
        expires_at = finite_timestamp(pending.get("expires_at"))
        if ("expires_at" in pending and expires_at is None) or (
                expires_at is not None
                and self.state_now_fn() >= expires_at):
            # Absolute expiry: a stale confirm must not execute,
            # however explicit the late "确认" is.
            return build_result(
                spec=None, confidence=0.0, action=self.policy.fallback_action,
                candidates=[], slots={}, missing=[], question=None,
                source="context",
                trace=[TraceStep("context", "pending confirm expired")],
                prior_state=state, clarify_text=request.text,
                metadata={"confirm_expired": spec.name},
            )

        # A business request such as 取消提醒 can contain a rejection marker.
        matched = None if is_cancel(request.text) else self._matched_intent(request.text, request, spec.name)
        if matched and matched != spec.name:
            return None

        raw_slots = pending.get("slots") if isinstance(pending.get("slots"), dict) else {}
        slots = validate_slots(spec, raw_slots)
        missing = missing_required(spec, slots)
        conf = _safe_confidence(pending.get("confidence"))
        sources = pending.get("slot_sources") if isinstance(pending.get("slot_sources"), dict) else {}

        # Correction during pending_confirm (boundary 3): never
        # ignore it and execute stale slots. Adopt extracted slot
        # changes, revoke this confirm and re-ask; an unparseable
        # correction is explicitly re-asked, not silently dropped.
        reply = classify_confirm_reply(request.text, strict=(spec.risk == "high"))
        correction = has_correction(request.text) or re.search(r"不对|改一下|换一个", request.text)
        # A bare replacement or a restated request needs a fresh confirmation.
        # Incidental values in unrelated questions must not change the order.
        text = request.text.strip().strip("。！!")
        detailed = (extract_slots_detailed(spec, text, self.now_fn())
                    if correction or reply not in ("reject", "cancel") else {})
        changed = {}
        for key, (value, raw, _) in detailed.items():
            if slots.get(key) == value:
                continue
            bare_value = reply is None and str(raw) == text
            with_confirmation = reply == "confirm" and str(raw) != text
            if correction or (key in slots and (matched or bare_value or with_confirmation)):
                changed[key] = value
        if (correction or changed) and not is_cancel(request.text):
            if changed:
                merged = validate_slots(spec, {**slots, **changed})
                new_sources = {**sources, **{
                    k: {"source": "user_correction",
                        "raw_span": detailed[k][1]} for k in changed}}
                new_missing = missing_required(spec, merged)
                if new_missing:
                    return build_result(
                        spec=spec, confidence=conf, action=Action.CLARIFY,
                        candidates=[Candidate(spec.name, conf, "context",
                                              "correction adopted, slots missing")],
                        slots=merged, missing=new_missing,
                        question=slot_question(spec, new_missing),
                        source="context",
                        trace=[TraceStep("context",
                                         f"confirm correction adopted {changed} -> clarify")],
                        prior_state=state, clarify_text=request.text,
                        slot_sources=new_sources,
                        now_ts=self.now_fn().timestamp())
                return build_result(
                    spec=spec, confidence=conf, action=Action.CONFIRM,
                    candidates=[Candidate(spec.name, conf, "context",
                                          "correction adopted, re-confirm owed")],
                    slots=merged, missing=[],
                    question="已按修正更新，" + confirm_question(spec, merged),
                    source="context",
                    trace=[TraceStep("context",
                                     f"confirm correction adopted {changed} -> re-confirm")],
                    prior_state=state, clarify_text=request.text,
                    slot_sources=new_sources,
                    now_ts=self.now_fn().timestamp())
            if reply in ("reject", "cancel") \
                    and not re.search(r"改|换|纠正|更正", request.text):
                pass  # Plain denial ("不要") falls through to reject.
            else:
                return build_result(
                    spec=spec, confidence=conf, action=Action.CONFIRM,
                    candidates=[Candidate(spec.name, conf, "context",
                                          "correction not understood")],
                    slots=slots, missing=missing,
                    question=f"没听清要改什么，请说明修正内容，或回复「确认」执行「{spec.label}」，或回复「取消」",
                    source="context",
                    trace=[TraceStep("context",
                                     "confirm correction unparsed -> explicit re-ask")],
                    prior_state=state, clarify_text=request.text,
                    slot_sources=sources, now_ts=self.now_fn().timestamp())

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
                candidates=[Candidate(spec.name, max(conf, 0.95), "context", "user confirmed", authority=AUTHORITY_DIRECT, authority_reason="user_confirmed")],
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

        q = f"请明确回复「确认」以执行「{spec.label}」，或回复「取消」"
        return build_result(
            spec=spec, confidence=conf, action=Action.CONFIRM,
            candidates=[Candidate(spec.name, conf, "context", "awaiting explicit confirm")],
            slots=slots, missing=missing, question=q, source="context",
            trace=[TraceStep("context", "unclear confirm reply -> re-ask")],
            prior_state=state, clarify_text=request.text, slot_sources=sources,
            now_ts=self.now_fn().timestamp(),
        )

    def _handle_choice(self, request: RecognitionRequest, state: dict[str, Any]) -> Optional[RecognitionResult]:
        names = state.get("clarify_options", [state["active_intent"]])
        reply = classify_confirm_reply(request.text, strict=False)
        attempts = safe_attempts(state.get("attempts")) + 1

        def stop(reason: str) -> RecognitionResult:
            return build_result(
                spec=None, confidence=0.0, action=self.policy.fallback_action,
                candidates=[], slots={}, missing=[], question=None, source="context",
                trace=[TraceStep("context", reason)], clarify_text=request.text,
            )

        specs = []
        for name in names:
            option = self.taxonomy.get(name)
            if option is None or not request.allows(option.name):
                return stop("clarification unavailable")
            specs.append(option)
        if not specs:
            return stop("clarification unavailable")
        if is_cancel(request.text):
            return stop("clarification rejected")

        answer = request.text.strip().strip("。.!！").casefold()
        matches = [spec for spec in specs if answer in (spec.name.casefold(), spec.label.casefold())]
        question: Optional[str]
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
            else:
                # Reaffirming / refilling the slot value ("晴天" /
                # "稻香") answers the nomination just as surely as
                # "是的": a pure-value reply that extracts to the
                # stored slots (or updates them) selects the intent
                # instead of looping the same clarify. The extracted
                # raw must cover the reply -- a longer sentence that
                # merely mentions a value is not a reaffirmation.
                detailed = extract_slots_detailed(
                    specs[0], request.text, self.now_fn())
                stripped = request.text.strip().strip("。.!！")
                if detailed and all(
                        stripped == str(raw).strip()
                        or stripped == str(value).strip()
                        for value, raw, _span in detailed.values()):
                    selected = specs[0]
                    refill = {k: v for k, (v, _r, _s)
                              in detailed.items()}
                    state = {**state, "slots": {
                        **(state.get("slots") or {}), **refill}}

        # "确认告警" looks affirmative but can be a standalone command.
        if selected is None or reply is not None:
            switch = self._matched_intent(request.text, request, names[0])
            # A complete request can name another option. Keep review/veto binding.
            authority = (state.get("clarify_option_authorities") or {}).get(switch)
            if switch and switch != names[0] and authority not in (AUTHORITY_VETO, AUTHORITY_NEEDS_REVIEW):
                return None
        if reply in ("reject", "cancel"):
            return stop("clarification rejected")
        if selected is None:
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
            origin = state.get("origin_text") or ""
            sources = {k: slot_source(origin, raw, span) for k, (_, raw, span) in detailed.items()}
        slots = validate_slots(selected, slots)
        missing = missing_required(selected, slots)
        # Authority is monotonic: picking from a menu is new
        # evidence for nominate_only, but veto is terminal and
        # needs_review still owes an explicit confirm.
        authorities = state.get("clarify_option_authorities") or {}
        selected_authority = authorities.get(selected.name)
        if selected_authority == AUTHORITY_VETO:
            return stop("vetoed option selected")
        if missing:
            action, question = Action.CLARIFY, slot_question(selected, missing)
        elif selected_authority == AUTHORITY_NEEDS_REVIEW \
                or self.policy.needs_confirm(selected, 1.0):
            action, question = Action.CONFIRM, confirm_question(selected, slots)
        else:
            action, question = Action.EXECUTE, None
        cand_authority = (AUTHORITY_NEEDS_REVIEW
                          if selected_authority == AUTHORITY_NEEDS_REVIEW
                          else AUTHORITY_DIRECT)
        return build_result(
            spec=selected, confidence=1.0, action=action,
            candidates=[Candidate(selected.name, 1.0, "context", authority=cand_authority, authority_reason="user_selected")],
            slots=slots, missing=missing, question=question, source="context",
            trace=[TraceStep("context", f"selected {selected.name}")],
            prior_state=state,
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

        matched = self._matched_intent(request.text, request, spec.name)
        if matched and matched != spec.name:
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
        # The extractor already resolves shared spans in favor of the awaited
        # field and drops ambiguous values. Keep current evidence over old slots.
        # A schema default has no user source and may be replaced by this reply.
        prior_sources = state.get("slot_sources") or {}
        fixed = set(prior_slots) - {
            s.name for s in spec.slots if s.allow_default and s.default is not None
            and s.name not in prior_sources and prior_slots.get(s.name) == s.default
        }
        # Only explicit corrections let the backend revisit filled fields.
        if has_correction(request.text):
            fixed = set()
        elif matched != spec.name:
            # A short answer belongs to the open fields. Do not reinterpret an
            # incidental date or number as a correction of a previous answer.
            detailed = {k: item for k, item in detailed.items() if k not in fixed}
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
                temporal_slot = any(
                    marker in (awaiting + (slot_spec.display_name or ""))
                    for marker in ("time", "date", "时间", "日期"))
                if spans and not temporal_slot and \
                        min(a for a, _ in spans) == 0 and \
                        max(b for _, b in spans) >= len(core):
                    reply = None
            # An explicit selection prefix ("就选算了") declares the
            # remainder is the value, even when it is shaped like
            # a control word or sentence fragment.
            explicit = bool(reply and re.match(
                r"^(?:就选|就用|选)", request.text.strip()))
            if not explicit and reply in ("谢谢", "再见", "暂停"):
                reply = None
                targets = []
            if reply and (explicit or _pure_value_reply(reply)):
                # Whitelist pure value binds directly, no backend
                # call. Anything else keeps its targets so LLM
                # fill extracts the grounded value instead.
                targets = []
            reply_needs_backend = bool(
                reply and not explicit and not _pure_value_reply(reply))
        else:
            reply_needs_backend = False
        return PendingFill(spec, now, detailed, targets, reply,
                           reply_needs_backend=reply_needs_backend)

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
            k: slot_source(request.text, raw, span)
            for k, (_v, raw, span) in detailed.items()
        }

        if backend is not None:
            values, raw = backend
            grounded, fragments, _ = ground_backend_slots(
                spec, values, raw, request.text, now, awaiting_slot=awaiting,
                confirm_money=spec.risk == "high" and self.policy.needs_confirm(spec, 1.0))
            for name, value in grounded.items():
                if name not in fill.targets:
                    continue
                new_slots[name] = value
                fragment = fragments.get(name, value)
                if name == awaiting:
                    # Ledger evidence is the raw reply; the slot
                    # value is the grounded extract from it.
                    fragment = request.text.strip()
                new_sources[name] = {"source": "llm", "raw_span": fragment}
                if fragment != value:
                    new_raw[name] = fragment
        # Whole-reply fallback binds only a whitelist pure value.
        # A non-pure reply whose backend extract failed, came back
        # empty/ungrounded, or has no backend at all clarifies --
        # binding the dirty whole ("我想去深圳玩" as destination)
        # is the fail-open this guards.
        if not new_slots and fill.reply and not fill.reply_needs_backend:
            new_slots[awaiting] = fill.reply
            new_raw[awaiting] = request.text.strip()
            new_sources[awaiting] = {
                "source": "user_clarify",
                "raw_span": request.text.strip()}

        merged_raw, merged_sources = resolve_relative_slots(
            spec, request.text, {**prior_slots, **new_slots},
            {**prior_sources, **new_sources}, state)
        merged = validate_slots(spec, merged_raw)
        missing = missing_required(spec, merged)
        conf = _safe_confidence(state.get("confidence"))

        if not missing:
            authorities = state.get("clarify_option_authorities") or {}
            fill_authority = authorities.get(spec.name)
            if fill_authority == AUTHORITY_VETO:
                return build_result(
                    spec=None, confidence=0.0,
                    action=self.policy.fallback_action,
                    candidates=[], slots={}, missing=[], question=None,
                    source="context",
                    trace=[TraceStep("context", "vetoed intent slot-filled")],
                    prior_state=state, clarify_text=request.text)
            if fill_authority == AUTHORITY_NEEDS_REVIEW \
                    or self.policy.needs_confirm(spec, conf):
                q = confirm_question(spec, merged)
                return build_result(
                    spec=spec, confidence=conf, action=Action.CONFIRM,
                    candidates=[Candidate(spec.name, conf, "context", "slots filled, confirm owed", authority=fill_authority)],
                    slots=merged, missing=[], question=q, source="context",
                    trace=[TraceStep("context", f"slots filled -> confirm {spec.name}")],
                    prior_state=state, clarify_text=request.text,
                    slots_raw=new_raw, slot_sources=merged_sources,
                    now_ts=now.timestamp(),
                )
            return build_result(
                spec=spec, confidence=max(conf, 0.9), action=Action.EXECUTE,
                candidates=[Candidate(spec.name, max(conf, 0.9), "context", "slots filled", authority=AUTHORITY_DIRECT, authority_reason="slots_filled")],
                slots=merged, missing=[], question=None, source="context",
                trace=[TraceStep("context", f"slots filled -> execute {spec.name}")],
                prior_state=state, clarify_text=request.text,
                slots_raw=new_raw, slot_sources=merged_sources,
                now_ts=now.timestamp(),
            )

        progress = any(k in merged and merged[k] != prior_slots.get(k) for k in new_slots)
        attempts = 0 if progress else safe_attempts(state.get("attempts"), 0) + 1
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
