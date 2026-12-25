"""Minimal turn-level context handler: slot-filling (clarify) & confirm gate.

Handles only what belongs in an intent-recognition middleware:
1. ``pending_confirm``: strict confirmation / rejection / cancellation / escape.
2. ``clarify_kind``: disambiguation, intent confirmation or slot filling.

Complex multi-turn DM (queues, dependency graphs, cross-turn entity history,
topic-suspend stacks) is deliberately left to the host agent.
"""
from __future__ import annotations

import hashlib
import math
import re
import secrets
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Optional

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
    SubIntentResult,
    TraceStep,
)
from .policy import DecisionPolicy, confirm_question
from .normalize import find_date, find_time
from .slots import (
    extract_slots_detailed,
    ground_backend_slots,
    has_correction,
    missing_required,
    slot_source,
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
    # Defense in depth behind SessionState.parse: NaN/inf/negative
    # attempts must neither crash (int(inf) OverflowError) nor
    # clarify forever.
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value):
        return default
    return max(0, int(value))


def _finite_ts(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value):
        return None
    return float(value)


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
        ts = _finite_ts(prior_state.get("inheritable_ts"))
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
    ts = _finite_ts(prior_state.get("inheritable_ts"))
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



PENDING_CONFIRM_TTL_SECONDS = 300.0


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
    # Transition invariants (P0-A): origin_text is written once by
    # the turn that opened the pending state and never overwritten
    # by follow-up replies; pending_confirm carries an absolute
    # expiry that re-asking does not slide.
    prior = prior_state if isinstance(prior_state, dict) else {}
    prior_pending = prior.get("pending_confirm")
    prior_pending = prior_pending if isinstance(prior_pending, dict) else {}
    same_pending = bool(spec) and (
        prior.get("active_intent") == spec.name
        or prior_pending.get("intent") == spec.name)
    # Same chain (高4): lineage/attempts carry only within one
    # pending chain -- same spec, or a disambiguation option of
    # that clarify (forked picks must still share one lineage).
    # A new intent starts a fresh chain: inheriting the old
    # lineage would derive an already-consumed confirm_id and
    # block a legitimate confirm; inheriting attempts would
    # exhaust a fresh clarify.
    prior_options = prior.get("clarify_options")
    same_chain = same_pending or bool(spec) and isinstance(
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
        expires_at = _finite_ts(prior_pending.get("expires_at")) \
            if same_pending else None
        if expires_at is None and now_ts is not None:
            expires_at = float(now_ts) + PENDING_CONFIRM_TTL_SECONDS
        next_state = {
            "pending_confirm": {
                "confirm_id": confirm_id,
                "lineage_id": lineage_id,
                "intent": spec.name,
                "slots": dict(slots),
                "confidence": float(confidence),
                "slot_sources": merged_sources,
                "origin_text": origin_text,
                **({"expires_at": float(expires_at)}
                   if expires_at is not None else {}),
            },
            "slot_sources": merged_sources,
        }
    elif action == Action.EXECUTE and spec:
        next_state = {"last_intent": spec.name}
    elif action == Action.CLARIFY and spec:
        kind = "disambiguation" if clarify_options else ("slot_fill" if missing else "intent_confirmation")
        prior_attempts = (_safe_int(prior_state.get("attempts"), 0)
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
    # instead of binding the dirty whole (fail-open audit group).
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
# (audit 18b9d7e high 5/6): a reply direct-binds only when shaped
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
        expires_at = _finite_ts(pending.get("expires_at"))
        if ("expires_at" in pending and expires_at is None) or (
                expires_at is not None
                and self.now_fn().timestamp() > expires_at):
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

        raw_slots = pending.get("slots") if isinstance(pending.get("slots"), dict) else {}
        slots = validate_slots(spec, apply_defaults(spec, raw_slots))
        missing = missing_required(spec, slots)
        conf = _safe_confidence(pending.get("confidence"))
        sources = pending.get("slot_sources") if isinstance(pending.get("slot_sources"), dict) else {}

        # Correction during pending_confirm (boundary 3): never
        # ignore it and execute stale slots. Adopt extracted slot
        # changes, revoke this confirm and re-ask; an unparseable
        # correction is explicitly re-asked, not silently dropped.
        if (has_correction(request.text)
                or re.search(r"不对|改一下|换一个", request.text)) \
                and not is_cancel(request.text):
            detailed = extract_slots_detailed(spec, request.text, self.now_fn())
            changed = {k: v for k, (v, _r, _s) in detailed.items()
                       if slots.get(k) != v}
            if changed:
                merged = validate_slots(spec, apply_defaults(
                    spec, {**slots, **changed}))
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
            if classify_confirm_reply(request.text,
                                      strict=(spec.risk == "high")) \
                    in ("reject", "cancel") \
                    and not re.search(r"改|换|纠正|更正", request.text):
                pass  # Plain denial ("不要") falls through to reject.
            elif self._escape_intent(request.text, request, exclude=spec.name):
                return None  # Intent correction: re-enter routing.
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

        if self._escape_intent(request.text, request, exclude=spec.name):
            return None  # Escape hatch: clear confirm and re-enter pipeline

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
            origin = state.get("origin_text") or ""
            sources = {k: slot_source(origin, raw, span) for k, (_, raw, span) in detailed.items()}
        slots = validate_slots(selected, apply_defaults(selected, slots))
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
        # Explicit correction replaces frozen prior values; without
        # a correction marker prior slots stay fixed.
        if has_correction(request.text):
            fixed = set()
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
                spec, values, raw, request.text, now, awaiting_slot=awaiting)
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
        merged = validate_slots(spec, apply_defaults(spec, merged_raw))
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
