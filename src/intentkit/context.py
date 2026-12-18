"""Context layer: Step 0 of the pipeline (docs/PIPELINE.md, ADR-13).

Session short-circuit + scope filtering + escape hatch: waiting
states resolve deterministically here, and an explicit cancel /
new-intent lead-in escapes the pending flow instead of being
swallowed as a slot value.

Runs before any recognizer and handles everything that needs conversation
state:

  1. confirmation replies   ("好" / "确认下单" / "算了" after a confirm)
  2. disambiguation replies ("第一个" / "就订第一家" / "前者" after an
                             ambiguity question, or a slot value that
                             answers the top candidate's missing slot)
  3. pending slot filling   (the reply IS the missing value -- including
                             free-text slots like a song name, and mixed
                             typed+free-text replies like "客厅26度")
  4. cancel / topic switch  (breaking out of a pending flow; cancel
                             phrasing wins over free-text slot filling)
  5. change of mind         ("改成24度" / "换成牛肉面" after execute,
                             confirm or clarify: inherit the previous
                             intent + slots, update only changed slots,
                             high-risk re-confirms)
  6. suspended flows        (a topic switch out of a collecting/confirm
                             flow suspends it; "好，提醒定明天9点"
                             resumes it instead of losing the slots)

The framework is stateless: the caller persists ``result.next_state`` and
passes it back as ``state`` next turn. State shapes are in DESIGN-v1 §2.
Because state round-trips through the caller it is untrusted input
(audit #1): pending_confirm is re-validated before executing, and the
engine can HMAC-sign state (Engine(state_secret=...)).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Optional

from .models import (
    Action,
    Candidate,
    IntentSpec,
    RecognitionRequest,
    RecognitionResult,
    SubIntentResult,
    TraceStep,
)
from .feedback import record_gate
from .language import (
    CONTROL_CANCEL_PHRASES,
    CONTROL_ESCAPE_PHRASES,
    NEGATION_LEAD_RE,
    REQUEST_LEAD_PHRASES,
    STRONG_CANCEL_RE,
)
from .policy import DecisionPolicy
from .recognizers.base import StageResult
from .recognizers.rule import (
    SINGLE_KEYWORD_CAP, evidence_hit_kind, is_strong_hit)
from .normalize import extract_typed, normalize_value
from .slots import (
    extract_slots_detailed,
    ground_backend_slots,
    hard_validate_value,
    missing_required,
    normalize_slots,
    validate_slots,
)
from .taxonomy import NONE_OF_ABOVE, UNKNOWN, Taxonomy

# Control-plane cancel phrases: single source in
# intentkit.language (semantic negation is a separate list
# there; the two jobs must not be conflated).
CANCEL_PHRASES = CONTROL_CANCEL_PHRASES
# Confirmation replies are matched against the pending intent, never as
# bare substrings (audit #2): "好像不要了" / "可以取消吗" must never
# confirm, and "确认取消" affirms a pending cancel_* intent but denies
# a pending refund. See _is_affirm / _is_deny.
AFFIRM_PHRASES = frozenset({
    "好", "好的", "好啊", "嗯", "嗯嗯", "可以", "确认", "确认执行",
    "就这个", "就这样", "就它", "对", "对的", "行", "是的", "没错",
    "没问题", "同意", "ok", "yes", "订吧", "下单吧", "提交吧",
    "确认下单", "就订吧", "执行吧", "开始吧", "就这样订", "就这个订",
})
DENY_PHRASES = frozenset({
    "不", "不要", "不行", "不是", "换一个", "算了", "取消", "不用了",
    "不要了", "没事了", "不确认", "不同意", "拒绝", "不要执行",
    "拒绝执行", "先不要了", "no",
})
# Denial markers checked before affirmation, as substrings: a reply that
# hedges ("好贵啊算了") is a no, never a yes.
_DENY_MARKERS = (
    "不要", "不行", "不是", "算了", "不用了", "不确认", "不同意",
    "拒绝", "先别", "先停下", "停下吧", "留着吧", "还是留着",
    "保留吧", "点错了", "确认错了", "搞错了", "我还要",
)
_PUNCT = re.compile(r"[\s，。！？!?、,.~～·…]+")
# Prefixes stripped when capturing a free-text slot value
_VALUE_PREFIX = re.compile(
    r"^(就听|我想听|想听|放一首|来一首|播放|换成|改成|就要|就吃|"
    r"就订|就买|就挂|派给|分享给|发给|给|放|听|吃|点|订|买|就|是)\s*")
_VALUE_SUFFIX = re.compile(r"(吧|啊|呀|。|！|!)+$")
# Filler words allowed around a structured slot value ("订单号是AB123456").
# Command verbs （查/订/退...) are deliberately absent: their presence means
# the reply is a new command that merely contains a value (audit #4).
_FILLER = (
    "订单号", "单号", "号码", "我的订单", "我的", "订单", "这个", "那个",
    "帮我", "麻烦", "我想", "我要", "我是", "就选", "选择", "请", "选",
    "用", "成", "为", "是", "的", "了", "吧", "啊", "呀", "嗯", "呢",
    "号", "我", "就",
)
# Confidence assumed for collecting states that carry none
# (malformed state). Below the high-risk bar on purpose:
# completing such a flow confirms instead of executing blind.
DEFAULT_STATE_CONFIDENCE = 0.85

# Change-of-mind markers. The segment after the LAST marker is where
# the new parameter values live ("不去机场了，改去火车站": extracting
# from the whole reply would re-find the old destination).
_CHANGE_MARKERS = (
    "改成", "改为", "换成", "改到", "改去", "改买", "改看", "改订",
    "改发", "改派", "扩到", "调到", "调成", "还是", "改", "换",
)
_CHANGE_HINT = re.compile(
    r"(改成|改为|换成|改到|改去|改买|改看|改订|改发|改派|扩到|调到|"
    r"调成|不对|等一下|等等|还是|不够|太久|太晒|没空|"
    r"[改换](?=[\u4e00-\u9fff]))")
# Negation/cancel lead-ins that may precede a change or a new command
# ("算了换成牛肉面" / "别重启了，先看日志" / "先别删，分享给李四").
# Defined in intentkit.language alongside the lists it is built
# from; alias kept for the call sites below.
_NEGATION_LEAD = NEGATION_LEAD_RE
# Topic-switch lead-ins while a flow is pending ("先查一下…" / "对了…").
_TOPIC_LEAD = re.compile(
    r"^\s*(先等一下|先等等|等一下|等等|等下|对了|顺便问下|顺便|"
    r"先不说这个|先停一下|话说|先)")
# Step 0 escape hatch lead-ins: while collecting slots, an explicit
# pause / cancel / topic lead-in plus a strong different-intent
# probe hit escapes the pending flow (suspend + fresh recognition)
# before heuristic filling can swallow the new command as a value
# ("先等一下,明天北京天气怎么样" filled remind_at; "算了发消息吧"
# filled subject). Pure cancel stays with cancel_kind / adjudication.
_ESCAPE_LEAD = re.compile(
    r"^\s*(先等一下|先等等|等一下|等等|等下|先别|算了|对了|"
    r"顺便问下|顺便|另外|先不说这个|先停一下)")
# Reference markers: the reply points at the previous turn's entity.
_REFERENCE_HINT = re.compile(
    r"(它|那个|这个|刚才|第一|第二|第三|最便宜|这家|那家|这班|那班|"
    r"这张|那张|这份|那份|这首|那首|就订|就买|就挂|就选)")
# Resume markers for a suspended flow.
_RESUME_LEAD = re.compile(
    r"^\s*(好|好的|那|继续|回到刚才|刚才那个|说回)[，,]?\s*")
# Ordinal answer to a disambiguation question, with any measure word:
# 第一个 / 第一家 / 第一款 / 第一条 / 第一班 / 就订第一家 / 第二个订单.
_ORDINAL = re.compile(r"第([一二三四五六七八九十\d]+)[个家款条班位张份台首项种]")
_CN_ORDINAL = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
               "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
# Verbs that affirm the pending action generically after 确认
# ("确认下单" / "确认订" / "确认提交"). 取消/删除 are deliberately
# absent: they affirm only when they are part of the pending intent
# itself ("确认取消" for cancel_order, denial for apply_refund).
_AFFIRM_VERBS = ("执行", "下单", "订", "提交", "支付", "付款", "开始")
# Leading verbs stripped from a residual free-text value.
_RESIDUAL_LEAD = re.compile(
    r"^(就订|就买|就挂|就选|派给|分享给|发给|改到|改去|去|到|给|"
    r"订|买|发|看|存|还|转|挂|吃|点|住|坐|约|是|为|就|先|"
    r"入住|出发|的|\s)+")
_RESIDUAL_TAIL = re.compile(
    r"(入住|出发|附近的|分钟|小时|秒钟|块钱|的|吧|了|啊|呀|度|到|元|块|就行|就好)+$")


def _normalize_reply(text: str) -> str:
    return _PUNCT.sub("", text.strip().lower())


_CANCEL_TRAILING = ("谢谢", "吧", "啊", "呀", "了", "呢")
_CANCEL_PREFIX = re.compile(
    r"^\s*(" + "|".join(CANCEL_PHRASES) + r")\s*[，,。！!；;、]\s*(.+)$",
    re.DOTALL,
)


def cancel_kind(text: str) -> Optional[str]:
    """Public boundary for queue handling in the engine.

    Classify a reply while collecting slots (audit #16).

    Returns "cancel" for a whole-sentence cancel, "switch" for a
    cancel prefix followed by a new command, else None. Substring
    matching is deliberately NOT used: while awaiting a free-text
    value, a song called 《算了》 ("就听算了") is a value, not a
    cancellation. Only a reply that IS a cancel phrase (modulo
    punctuation/trailing particles, or several cancel phrases in a
    row) cancels; "算了，取消订单" is cancel+command and the new
    command is recognized fresh, intact -- the remainder is never
    carved up by deleting cancel words inside it.
    """
    reply = _normalize_reply(text)
    if not reply:
        return None
    core = reply
    changed = True
    while changed:
        changed = False
        for tail in _CANCEL_TRAILING:
            if core.endswith(tail) and len(core) > len(tail):
                # Only strip when what remains is itself a cancel phrase,
                # so values ending in 吧/了 are untouched.
                if core[: -len(tail)] in CANCEL_PHRASES:
                    core = core[: -len(tail)]
                    changed = True
    if core in CANCEL_PHRASES:
        return "cancel"
    # Several cancel phrases in a row: "算了不听了" / "算了不用了"
    rest = reply
    while rest:
        hit = next((p for p in CANCEL_PHRASES if rest.startswith(p)), None)
        if hit is None:
            break
        rest = rest[len(hit):]
    else:
        return "cancel"
    m = _CANCEL_PREFIX.match(text.strip())
    if m and len(_normalize_reply(m.group(2))) >= 2:
        # If the remainder is itself only cancel phrases, it is a
        # plain cancel, not a switch.
        if cancel_kind(m.group(2)) == "cancel":
            return "cancel"
        return "switch"
    return None


def _spec_words(spec: IntentSpec) -> list[str]:
    """Words that name the pending action itself: label + keywords.
    Used to tell "确认取消" (affirm cancel_order) from "确认取消"
    (deny apply_refund), and "别删" (deny delete_*) from a free-text
    value that merely starts with 别."""
    words = [spec.label] if spec.label else []
    words += [k for k in spec.keywords if len(k) >= 2]
    return words


# Interrogative shape on the RAW reply: question punctuation or
# a question tail word. Checked on raw text, never denoised --
# clean_query strips 可以吗/呢, which would bypass this gate.
_INTERROGATIVE_TAIL = ("是不是", "对吗", "可以吗", "吗", "么", "呢")


def _is_interrogative(text: str) -> bool:
    raw = (text or "").strip()
    if "?" in raw or "？" in raw:
        return True
    core = raw.rstrip("。！!~～·… ")
    return core.endswith(_INTERROGATIVE_TAIL)


def _affirm_blocked(text: str, spec: IntentSpec) -> Optional[str]:
    """Why an affirm-shaped reply must NOT confirm a high-risk
    pending action, or None. The confirm gate is the last line
    for high-risk execution, so it reads the raw reply: an
    interrogative ("确认下单吗？") is a question, not a yes; a
    bare 好 is as often acknowledgement/filler as consent.
    Low/medium risk is untouched (asking again there costs more
    than it saves)."""
    if spec.risk != "high":
        return None
    if _normalize_reply(text) == "好":
        return "bare_ack"
    if _is_interrogative(text):
        # Affirm-shaped question （确认下单吗？/确认吗/可以吗/好吗）:
        # strip the interrogative tail and see if what remains
        # would have affirmed. Re-asking preserves the pending
        # confirm instead of dropping the flow to fallback.
        core = _normalize_reply(text)
        for tail in ("是不是", "可以吗", "对吗", "吗", "么", "呢"):
            if core.endswith(tail) and len(core) > len(tail):
                core = core[:-len(tail)]
                break
        if core in AFFIRM_PHRASES or core in ("是", "对", "行") \
                or core.startswith("确认") \
                or _is_affirm(text, spec, _high_risk_guard=False):
            return "interrogative"
    return None


def _is_affirm(text: str, spec: IntentSpec,
               _high_risk_guard: bool = True) -> bool:
    """Does this reply affirm the pending confirmation for ``spec``?

    Beyond the exact set: 确认+verb where the verb is generic
    （下单/订/提交/执行/支付） or part of the pending intent's own
    label/keywords （确认取消 for cancel_*, 确认删除 for delete_*,
    确认回滚/确认轮换/确认挂号）, deictic affirmations
    ("对，就这个，订" / "没错，就这样订" / "确认，就这班"), bare
    action verbs in confirm context ("订吧" / "下单吧" / "提交吧"),
    and affirm-plus-next-instruction in a compound queue
    ("确认下单，账也记上" / "机票确认，酒店接着订"). Denial markers
    veto everything except an explicit 确认+own-verb."""
    reply = _normalize_reply(text)
    if not reply:
        return False
    if _high_risk_guard and spec.risk == "high":
        # Confirm-gate hardening: interrogative shape or a bare
        # 好 never confirms a high-risk action (see
        # _affirm_blocked; the confirm handler re-asks instead).
        if reply == "好" or _is_interrogative(text):
            return False
    if reply in AFFIRM_PHRASES:
        return True
    own = _spec_words(spec)
    if reply.startswith("确认") and len(reply) > 2:
        rest = reply[2:]
        if rest.startswith(("就这个", "就这样", "就它", "就这")):
            return True
        if any(rest.startswith(v) for v in _AFFIRM_VERBS):
            return True
        # 确认取消 / 确认删除 / 确认回滚…: the verb must belong to
        # the pending intent, otherwise it negates it (audit #2).
        if any(rest.startswith(w) or w.startswith(rest[:2])
               for w in own if len(w) >= 2):
            return True
        if any(kw in rest for kw in spec.keywords if len(kw) >= 2):
            return True
        return False
    if any(m in reply for m in _DENY_MARKERS):
        return False
    # 对，就这个，订 / 没错，就这样订 / 好，就它
    if re.fullmatch(
            r"(对|没错|是的|好|嗯|可以)"
            r"(就这个|就这样|就它|就这班|就这家|就这份|就后天|就明天|就它了)?"
            r"(订|下单|提交|吧|了)*", reply):
        return True
    # 机票确认，酒店接着订 / 门票确认，提醒也设上 (queue progression)
    m = re.match(r"^[^确认]{1,6}确认(.+)?$", reply)
    if m and not reply.startswith(("我", "先", "别", "不")):
        return True
    # Bare action verb in confirm context: 订吧 / 发吧 / 买吧.
    # Generic verbs always affirm; others must name the pending
    # action （挂吧 only for a booking intent, etc.).
    m = re.fullmatch(r"(就)?([\u4e00-\u9fff]{1,2})(吧|了)", reply)
    if m:
        verb = m.group(2)
        if verb in ("订", "下单", "提交", "执行", "开始"):
            return True
        if any(verb in w for w in own):
            return True
    return False


def _is_deny(text: str, spec: IntentSpec, *, loose: bool = True) -> bool:
    """Does this reply reject/cancel the pending flow for ``spec``?

    Covers whole-sentence denials, denial markers, and negated-action
    phrasing: 不订了 / 先不买了 / 别删了 / 先别付 / 不要赎回 /
    等等还是留着吧 / 金额不对先停下. With ``loose=False`` (collecting
    a free-text slot) a bare 别X/不X only counts when X names the
    pending action, so a value like 《别问我》 is not swallowed as a
    cancellation -- but explicit cancel phrasing （算了/不用了/先别…)
    always wins over slot filling."""
    reply = _normalize_reply(text)
    if not reply:
        return False
    if reply in DENY_PHRASES or cancel_kind(text) == "cancel":
        return True
    if any(m in reply for m in _DENY_MARKERS):
        return True
    own = _spec_words(spec)
    # 先别付 / 等一下先别交 / 材料还没齐先别提交
    if re.search(r"(先别|别再)([\u4e00-\u9fff]{1,3})", reply):
        verb = re.search(r"(先别|别再)([\u4e00-\u9fff]{1,3})", reply).group(2)
        if loose or any(verb[:1] in w or verb in w for w in own):
            return True
    # 先不买了 / 先不批 / 先不申请了
    if re.search(r"先不[\u4e00-\u9fff]{1,3}(了|$)", reply):
        return True
    # 不订了 / 不买了 / 不删了 / 不取消了 / 不重置了 (clause-initial)
    for clause in re.split(r"[，。；;！？!?、,]", text):
        c = _normalize_reply(clause)
        m = re.match(r"^不([\u4e00-\u9fff]{1,3})了$", c)
        if m:
            verb = m.group(1)
            if loose or any(verb[:1] in w or verb in w for w in own):
                return True
        # 别删 / 别取消 / 别发了 (clause-initial)
        m = re.match(r"^别([\u4e00-\u9fff]{1,3})(了)?$", c)
        if m:
            verb = m.group(1)
            if loose or any(verb[:1] in w or verb in w for w in own):
                return True
        # 不要赎回 / 不要解锁 / 不要执行
        m = re.match(r"^不要([\u4e00-\u9fff]{1,3})$", c)
        if m:
            verb = m.group(1)
            if loose or any(verb[:1] in w or verb in w for w in own):
                return True
    # 取消转账 / 取消赎回 / 取消订单吧，家里还有: 取消 + the pending
    # action's own noun/verb cancels the flow (but 取消订单 as a fresh
    # command while collecting a song is a topic switch, handled by
    # the probe before this is consulted in collecting).
    if reply.startswith("取消") and len(reply) > 2:
        rest = reply[2:].rstrip("吧了")
        if any(rest in w or w in rest or rest[:2] in w for w in own):
            return True
        if loose and len(rest) <= 4:
            return True
    return False


def _change_segment(text: str) -> Optional[str]:
    """Text after the last change-of-mind marker, or None."""
    best_idx, best_marker = -1, None
    for marker in _CHANGE_MARKERS:
        idx = text.rfind(marker)
        if idx > best_idx:
            best_idx, best_marker = idx, marker
    if best_marker is None:
        return None
    segment = text[best_idx + len(best_marker):].strip(" ，,。；;")
    return segment or None


_VAGUE_PATTERNS = (
    re.compile(
        r"^\s*(帮我|请|麻烦)?(订|查|发|约|处理|买|还|卖掉|卖|放|关掉|关|"
        r"打开|调|定|看看|看|找找|找|搜|转|交|办|预约|申请|退)"
        r"(一下|一点|个|点)?(那个|这个|它|一下|东西|那笔钱|那个药|这个药|"
        r"时间|订单|温度)?"
        r"\s*[吧啊呀。！!？?]*$"),
    re.compile(r"^\s*(把)?(那个|这个|它)(打开|关掉|关了|调一下|处理一下|删掉|取消掉)\s*$"),
    re.compile(r"^\s*定个(时间|一下)\s*$"),
    re.compile(r"^\s*(给|帮我给)[\u4e00-\u9fff]{2,4}(发|寄|打)(一下|个)?\s*$"),
    re.compile(r"^\s*(帮我)?(看看|看一下)(这个|那个)[\u4e00-\u9fff]{1,3}\s*$"),
    re.compile(r"^\s*我(不舒服|难受|头疼|头痛|发烧|咳嗽|肚子疼|胃疼)\s*$"),
)


def vague_request(text: str) -> bool:
    """A request-shaped utterance with no identifiable object
    ("帮我订一下" / "查一下" / "把那个打开" / "定个时间"): the right
    action is clarify, not fallback -- the user clearly wants the
    system to do something, we just cannot tell what. Chitchat and
    knowledge questions do not match (no generic action verb +
    vague/absent object)."""
    stripped = text.strip()
    if not stripped or len(stripped) > 14:
        return False
    return any(p.match(stripped) for p in _VAGUE_PATTERNS)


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
    if not math.isfinite(value):
        return DEFAULT_STATE_CONFIDENCE
    return max(0.0, min(1.0, float(value)))


def slot_question(spec: IntentSpec, missing: list[str]) -> str:
    for slot in spec.slots:
        if slot.name == missing[0] and slot.prompt:
            return slot.prompt
    # Enum miss: ask with the options (Step C clarify carries the
    # choices so the short answer can land on one).
    for slot in spec.slots:
        if slot.name == missing[0] and slot.choices:
            options = "/".join(
                slot.choice_label(c) for c in slot.choices[:10])
            return f"还需要补充:{slot.name}（可选:{options}）"
    return f"还需要补充:{'、'.join(missing)}"


def build_result(
    *, spec, confidence, action, candidates, slots, missing,
    question, source, trace, prior_state, metadata=None,
    clarify_candidates=None, clarify_text="", slots_raw=None,
    slot_sources=None,
) -> RecognitionResult:
    """Assemble a result + next_state per the contract (DESIGN-v1 §2).

    The originating confidence is stored in collecting/confirm state so
    completing a flow can re-enter the policy with it (audit #3) instead
    of executing unconditionally. An ambiguity clarify that also has
    missing slots carries BOTH pending_clarify (so "第二个" can pick
    the runner-up) and the top candidate's collecting state (so a slot
    value reply -- "订单NP445566" -- fills the top candidate instead
    of being recognized fresh and hijacked by another intent)."""
    intent = spec.name if spec and action not in (Action.FALLBACK, Action.HUMAN) else None
    # Slot provenance (P0): explicit sources win; sources carried
    # in prior state survive for slots still present.
    merged_sources: dict[str, Any] = {}
    if isinstance(prior_state, dict) and isinstance(
            prior_state.get("slot_sources"), dict):
        merged_sources.update({
            k: v for k, v in prior_state["slot_sources"].items()
            if k in (slots or {}) and isinstance(v, dict)})
    if isinstance(slot_sources, dict):
        merged_sources.update({
            k: v for k, v in slot_sources.items()
            if k in (slots or {}) and isinstance(v, dict)})
    next_state: dict[str, Any] = {}
    # Bounded clarify candidates (v0.4.1): kept as their own state
    # key alongside pending_clarify so the short-answer path can
    # filter by allowed_intents first and resolve against the set
    # even when no single intent was claimed (vague/low-confidence
    # clarify with intent=None). Envelope TTL/schema_hash/HMAC in
    # state.py protect them like every other context key.
    bounded_candidates = [
        c for c in (clarify_candidates or [])
        if isinstance(c, dict) and isinstance(c.get("intent"), str)
    ][:5]
    if action == Action.CLARIFY and bounded_candidates:
        next_state = {
            "pending_clarify": {
                "candidates": bounded_candidates,
                "text": clarify_text,
            },
            "clarify_candidates": bounded_candidates,
            "clarify_origin_text": clarify_text,
        }
        if intent and missing:
            next_state.update({
                "active_intent": intent,
                "slots": slots,
                "missing_slots": missing,
                "awaiting_slot": missing[0],
                "origin_text": clarify_text,
                "confidence": confidence,
                "slot_sources": merged_sources,
                "attempts": _safe_int(prior_state.get("attempts"))
                if isinstance(prior_state, dict)
                and prior_state.get("active_intent") == intent else 0,
            })
    elif action == Action.CLARIFY and not intent and clarify_text:
        # Vague/low-confidence clarify with no candidates: keep the
        # origin so the short answer can be merged with it.
        next_state = {
            "clarify_origin_text": clarify_text,
            "awaiting_clarification": True,
        }
    elif intent and action == Action.CLARIFY and missing:
        next_state = {
            "active_intent": intent,
            "slots": slots,
            "missing_slots": missing,
            "awaiting_slot": missing[0],
            "origin_text": clarify_text,
            "confidence": confidence,
            "slot_sources": merged_sources,
            "attempts": _safe_int(prior_state.get("attempts"))
            if isinstance(prior_state, dict)
            and prior_state.get("active_intent") == intent else 0,
        }
    elif intent and action == Action.CONFIRM:
        next_state = {
            "pending_confirm": {
                "intent": intent, "slots": slots, "confidence": confidence,
                "slot_sources": merged_sources,
            },
            "slot_sources": merged_sources,
        }
    elif intent and action == Action.EXECUTE:
        # last_* is the inheritance source for change-of-mind and
        # reference turns ("改成24度" / "把它调暗一点").
        next_state = {
            "last_intent": intent, "last_slots": slots,
            "last_confidence": confidence,
        }
    return RecognitionResult(
        intent=intent,
        confidence=confidence,
        action=action,
        candidates=candidates,
        slots=slots,
        slots_raw=slots_raw or {},
        slot_sources=merged_sources,
        missing_slots=missing,
        intents=[SubIntentResult(
            id="main", text=clarify_text, intent=intent,
            confidence=confidence, action=action, slots=slots,
            slots_raw=slots_raw or {}, slot_sources=merged_sources,
            missing_slots=missing,
            clarify_question=question,
        )],
        clarify_question=question,
        source=source,
        next_state=next_state,
        trace=trace,
        metadata=metadata or {},
    )


@dataclass
class PendingAdjudicationRequest:
    """Yielded by the context generator when heuristic pending
    handling is not decisive: the driver asks the main backend for
    a four-state verdict (FILL_OR_CORRECT / CANCEL / SWITCH_INTENT /
    CANCEL_AND_SWITCH) and sends the verdict dict (or None) back."""

    request: RecognitionRequest
    pending: dict


@dataclass
class ContextOutcome:
    """Either a finished result, or fall through to recognition --
    possibly with a precomputed stage result (topic-switch probe)
    and/or a suspended flow to attach to the fresh result's state."""

    result: Optional[RecognitionResult] = None
    precomputed: Optional[StageResult] = None
    suspended: Optional[dict] = None
    trace: list = None  # Step 0 notes (escape hatch) for the result


class ContextHandler:
    def __init__(
        self,
        taxonomy: Taxonomy,
        probe: Callable[[RecognitionRequest], StageResult],
        max_clarify_attempts: int = 2,
        topic_switch_threshold: float = 0.85,
        policy: Optional[DecisionPolicy] = None,
        now_fn: Optional[Callable[[], Any]] = None,
        probe_is_backend: bool = False,
        adjudicator: Optional[Callable] = None,
        async_adjudicator: Optional[Callable] = None,
        # Domain-independent control escape phrases (language.py);
        # hosts may inject their own tuple. Business verbs do NOT
        # belong here -- new-command recognition probes the
        # taxonomy itself (_new_action_signal).
        escape_phrases: Optional[tuple] = None,
    ):
        self.taxonomy = taxonomy
        # Reference clock for relative date/time slot normalization;
        # Engine injects its now_fn so evaluation can pin "now".
        self.now_fn = now_fn
        # probe runs the recognizer pipeline; only used to tell a free-text
        # slot value apart from a clear new command.
        self.probe = probe
        self.max_clarify_attempts = max_clarify_attempts
        self.topic_switch_threshold = topic_switch_threshold
        self.policy = policy or DecisionPolicy()
        # When the probe is the main backend (opt-in), its topic
        # switch verdict overrides the value-shaped guard below:
        # the caller explicitly paid for a model decision.
        self.probe_is_backend = probe_is_backend
        # Four-state pending adjudicator (main backend); None means
        # heuristic-only with conservative no-swallow degradation.
        self.adjudicator = adjudicator
        self.async_adjudicator = async_adjudicator
        self.escape_phrases = tuple(
            escape_phrases) if escape_phrases is not None \
            else CONTROL_ESCAPE_PHRASES
        # Taxonomy word index for the new-action probe, built
        # lazily and keyed on taxonomy identity + version.
        self._word_index_key: Optional[tuple] = None
        self._word_index: dict = {}

    def _now(self):
        return self.now_fn() if self.now_fn is not None else None

    def _taxonomy_words(self) -> dict:
        """word -> {intent names} from every spec's keywords and
        examples: the lightweight taxonomy probe that replaced
        the framework business-verb table. A reply carrying
        another intent's own keyword/example is a new-command
        signal in ANY domain, including ones the framework has
        never seen -- the taxonomy is the configuration."""
        key = (id(self.taxonomy),
               getattr(self.taxonomy, "version_counter", None))
        if self._word_index_key != key:
            index: dict[str, set] = {}
            for spec in self.taxonomy.all():
                for word in (*spec.keywords, *spec.examples):
                    if word and len(word) >= 2:
                        index.setdefault(word, set()).add(spec.name)
            self._word_index = index
            self._word_index_key = key
        return self._word_index

    def _new_action_layer(self, text, exclude=None, *,
                          include_control: bool = True,
                          include_request_lead: bool = True):
        """Which layer carries the new-command signal, or None.

        Three layers, no business verbs: (1) ``escape_keyword``
        -- a control escape phrase （算了/换一个/另外...,
        injectable); (2) ``escape_lead_in`` -- a request lead-in
        （帮我/我想/我要）; (3) ``escape_taxonomy_probe`` -- a
        keyword or example of some OTHER intent appearing
        verbatim. ``exclude`` is an intent name or iterable of
        names whose own words do not count. Strong-cancel
        handling passes include_control=False (the abort words
        are already accounted for; a following request lead-in
        still counts); entity correction passes both False
        (taxonomy layer only, "帮我改成后天" is still a
        correction). The layer name doubles as the gates_fired
        label recorded when the signal actually escapes the
        pending flow (see _record_escape)."""
        if include_control and any(
                p in text for p in self.escape_phrases
                if p not in REQUEST_LEAD_PHRASES):
            return "escape_keyword"
        if include_request_lead and any(
                p in text for p in REQUEST_LEAD_PHRASES):
            return "escape_lead_in"
        excluded = {exclude} if isinstance(exclude, str) \
            else set(exclude or ())
        for word, names in self._taxonomy_words().items():
            if word in text and names - excluded:
                return "escape_taxonomy_probe"
        return None

    def _new_action_signal(self, text, exclude=None, *,
                           include_control: bool = True,
                           include_request_lead: bool = True) -> bool:
        """Does this reply carry a new-command signal?
        (Layer detail: _new_action_layer.)"""
        return self._new_action_layer(
            text, exclude=exclude, include_control=include_control,
            include_request_lead=include_request_lead) is not None

    @staticmethod
    def _record_escape(layer: str) -> None:
        """Shadow observation: the pending flow actually escaped
        (fresh / switch / suspend), tagged by which layer
        carried the signal, plus the pending_escape_probe
        umbrella for grouping."""
        record_gate("pending_escape_probe")
        record_gate(layer)

    def _escape_lead(self, text) -> bool:
        """Reply opens with a pause/cancel/topic lead-in: the
        built-in lead shapes or a host-injected escape phrase."""
        if _ESCAPE_LEAD.search(text):
            return True
        stripped = text.lstrip()
        return any(p and stripped.startswith(p)
                   for p in self.escape_phrases)

    def _clean(self, spec, slots) -> tuple[dict, dict]:
        """Validate + normalize typed slots coming from state or a
        fill. State normally carries normalized values already;
        normalization is idempotent, so raw wording ("明天") in
        state is normalized here too."""
        clean = validate_slots(spec, slots if isinstance(slots, dict) else {})
        normalized, raw, _failed = normalize_slots(spec, clean, self._now())
        return normalized, raw

    def handle(self, request: RecognitionRequest) -> ContextOutcome:
        gen = self._handle_gen(request)
        try:
            yielded = next(gen)
        except StopIteration as done:
            return done.value
        while True:
            if isinstance(yielded, PendingAdjudicationRequest):
                verdict = None
                if self.adjudicator is not None:
                    try:
                        verdict = self.adjudicator(
                            yielded.request, yielded.pending)
                    except Exception:
                        verdict = None
                answer = verdict
            else:
                answer = self.probe(yielded)
            try:
                yielded = gen.send(answer)
            except StopIteration as done:
                return done.value

    async def handle_async(
        self, request: RecognitionRequest, async_probe
    ) -> ContextOutcome:
        """Same state machine as handle(); the topic-switch probe is
        awaited instead of called, so a backend probe on the async
        path never blocks the event loop. Cancellation propagates."""
        gen = self._handle_gen(request)
        try:
            yielded = next(gen)
        except StopIteration as done:
            return done.value
        while True:
            if isinstance(yielded, PendingAdjudicationRequest):
                verdict = None
                if self.async_adjudicator is not None:
                    verdict = await self.async_adjudicator(
                        yielded.request, yielded.pending)
                elif self.adjudicator is not None:
                    import asyncio as _asyncio
                    try:
                        verdict = await _asyncio.to_thread(
                            self.adjudicator,
                            yielded.request, yielded.pending)
                    except Exception:
                        verdict = None
                answer = verdict
            else:
                answer = await async_probe(yielded)
            try:
                yielded = gen.send(answer)
            except StopIteration as done:
                return done.value

    def _handle_gen(self, request: RecognitionRequest):
        """Generator form of the context check: yields the request
        exactly once if (and only if) the probe is needed, and
        expects the probe StageResult sent back. Sync and async
        drivers above share this one implementation so the two
        paths cannot drift."""
        state = request.state if isinstance(request.state, dict) else {}
        text = request.text
        if request.allowed_intents is not None:
            # Whitelist revocation: a flow whose intent fell out of
            # the allowed set (role downgrade mid-conversation)
            # must not confirm, fill, resume or change-of-mind.
            # Strip it and recognize the reply fresh.
            state = dict(state)
            request.state = state
            pending = state.get("pending_confirm")
            if isinstance(pending, dict) and not request.allows(
                    pending.get("intent")):
                state.pop("pending_confirm", None)
            if state.get("active_intent") and not request.allows(
                    state.get("active_intent")):
                for key in ("active_intent", "slots", "missing_slots",
                            "awaiting_slot", "confidence", "attempts",
                            "origin_text", "pending_clarify",
                            "clarify_candidates",
                            "clarify_origin_text",
                            "awaiting_clarification"):
                    state.pop(key, None)
            clarify = state.get("pending_clarify")
            if isinstance(clarify, dict) \
                    and isinstance(clarify.get("candidates"), list):
                kept = [
                    c for c in clarify["candidates"]
                    if isinstance(c, dict)
                    and request.allows(c.get("intent"))]
                if kept:
                    state["pending_clarify"] = {
                        **clarify, "candidates": kept}
                else:
                    state.pop("pending_clarify", None)
            # Clarify candidates: whitelist filter FIRST, before any
            # short-answer resolution reads them (v0.4.1).
            raw_candidates = state.get("clarify_candidates")
            if isinstance(raw_candidates, list):
                kept_candidates = [
                    c for c in raw_candidates[:5]
                    if isinstance(c, dict)
                    and request.allows(c.get("intent"))]
                if kept_candidates:
                    state["clarify_candidates"] = kept_candidates
                else:
                    state.pop("clarify_candidates", None)
                    state.pop("clarify_origin_text", None)
            suspended = state.get("suspended")
            if isinstance(suspended, dict):
                sp = suspended.get("pending_confirm")
                suspended_intent = suspended.get("active_intent") or (
                    sp.get("intent") if isinstance(sp, dict) else None)
                if suspended_intent and not request.allows(
                        suspended_intent):
                    state.pop("suspended", None)
            if state.get("last_intent") and not request.allows(
                    state.get("last_intent")):
                state.pop("last_intent", None)
                state.pop("last_slots", None)
        # One probe per distinct text per turn: clarify may probe for
        # a switch and then fall through to collecting, which must
        # reuse the same stage instead of yielding a second time.
        cache: dict[str, StageResult] = {}

        # Step 0 escape hatch (ADR-13): collecting + explicit
        # pause/cancel/topic lead-in + strong different-intent
        # probe hit -> suspend the pending flow and recognize the
        # new command fresh. Deterministic (fast-path probe, no
        # LLM); weak/absent probe hits fall through to the normal
        # collecting adjudication below, never swallow silently.
        active = state.get("active_intent")
        if active and not state.get("pending_confirm") \
                and self._escape_lead(text) \
                and cancel_kind(text) != "cancel":
            stage = yield from self._probe_once(cache, request)
            top = self._probe_top(stage, exclude=active, text=text)
            if top is not None and request.allows(top.intent):
                # Layer tag: a control escape phrase opening the
                # reply （没事了/换一个） is the keyword layer; a
                # topic/pause lead shape （另外/对了/等一下） is
                # the lead-in layer.
                stripped = text.lstrip()
                topic_lead = stripped.startswith((
                    "另外", "顺便", "对了", "等一下", "等等", "等下",
                    "先等一下", "先等等", "先不说这个", "先停一下"))
                self._record_escape(
                    "escape_keyword" if not topic_lead and any(
                        stripped.startswith(p)
                        for p in self.escape_phrases
                        if p not in REQUEST_LEAD_PHRASES)
                    else "escape_lead_in")
                spec = self.taxonomy.get(active)
                prior_slots, _raw = self._clean(
                    spec, state.get("slots") or {}) if spec else ({}, {})
                suspended = self._suspend_collecting(
                    state, spec, prior_slots,
                    missing_required(spec, prior_slots),
                    _safe_confidence(state.get("confidence"))) \
                    if spec is not None else None
                cleared = dict(state)
                for key in ("active_intent", "slots", "missing_slots",
                            "awaiting_slot", "confidence", "attempts",
                            "origin_text", "pending_clarify",
                            "clarify_candidates",
                            "clarify_origin_text",
                            "awaiting_clarification"):
                    cleared.pop(key, None)
                request.state = cleared
                # No precomputed stage: the new command re-enters
                # the full pipeline (Step 1/2/4) so slot filling
                # gets the backend, not just the rule probe.
                return ContextOutcome(
                    suspended=suspended,
                    trace=[TraceStep(
                        "step0",
                        f"escape hatch: {active} suspended, "
                        f"new intent {top.intent}")])

        # 1. Answering a confirmation question
        pending = state.get("pending_confirm")
        if isinstance(pending, dict) and pending:
            outcome = yield from self._handle_confirm_gen(
                pending, text, state, request, cache)
            if outcome is not None:
                return outcome
            # Not an answer (or invalid pending): drop it and keep
            # going -- a collecting flow underneath may still be live.

        # 2. Answering a disambiguation question
        clarify = state.get("pending_clarify")
        if not (isinstance(clarify, dict) and clarify) \
                and isinstance(state.get("clarify_candidates"), list) \
                and state["clarify_candidates"]:
            clarify = {
                "candidates": state["clarify_candidates"][:5],
                "text": state.get("clarify_origin_text") or "",
            }
        if isinstance(clarify, dict) and clarify:
            outcome = yield from self._handle_clarify_gen(
                clarify, text, state, request, cache)
            if outcome is not None:
                return outcome
            # Not an answer: if the ambiguity also carried the top
            # candidate's collecting state, the reply may be its
            # slot value -- fall through to collecting below.

        # 2.5 Explicit resume of a suspended flow preempts a
        # different collecting flow ("好,提醒定明天9点" while the
        # weather topic is collecting city): resume lead-in or the
        # suspended intent's own keyword, absent from the active
        # intent's keywords. This is explicit resumption, not
        # topic-switch slot leakage.
        suspended_early = state.get("suspended")
        if isinstance(suspended_early, dict) and suspended_early \
                and state.get("active_intent"):
            suspended_spec = self.taxonomy.get(
                suspended_early.get("active_intent"))
            active_spec = self.taxonomy.get(state.get("active_intent"))
            if suspended_spec is not None \
                    and suspended_spec.name != state.get("active_intent"):
                own_keyword = any(
                    len(kw) >= 2 and kw in text
                    for kw in suspended_spec.keywords)
                active_keyword = active_spec is not None and any(
                    len(kw) >= 2 and kw in text
                    for kw in active_spec.keywords)
                if own_keyword and not active_keyword:
                    outcome = yield from self._handle_suspended_gen(
                        suspended_early, text, state, request, cache)
                    if outcome is not None:
                        return outcome

        # 3. Inside a flow collecting slots
        if state.get("active_intent"):
            return (yield from self._handle_collecting(
                state, text, request, cache))

        # 4. A suspended flow (topic switch earlier) being resumed
        suspended = state.get("suspended")
        if isinstance(suspended, dict) and suspended:
            outcome = yield from self._handle_suspended_gen(
                suspended, text, state, request, cache)
            if outcome is not None:
                return outcome

        # 5. Change of mind / reference after an executed intent
        if state.get("last_intent"):
            outcome = yield from self._handle_last_gen(
                state, text, request, cache)
            if outcome is not None:
                return outcome

        return ContextOutcome()

    def _probe_once(self, cache, request):
        """Yield for the probe at most once per text; later handlers
        in the same turn reuse the cached stage."""
        if cache is None:
            cache = {}
        if request.text in cache:
            return cache[request.text]
        stage = yield request
        cache[request.text] = stage
        return stage

    # ------------------------------------------------- shared decisions
    def _probe_top(self, stage: StageResult, exclude: Optional[str],
                   text: str = ""):
        """Strong different-intent probe hit, or None. The bar is
        deliberately high: this decides that a reply inside a pending
        flow is really a new command (switch/change target), so a
        tie among keyword hints must not hijack the flow."""
        top = stage.top() if stage else None
        if top is None or top.intent in (exclude, UNKNOWN, NONE_OF_ABOVE):
            return None
        if top.confidence < 0.86:
            # A lone keyword now scores at the structural cap
            # (SINGLE_KEYWORD_CAP, below the execute bar) -- the
            # score no longer encodes "strong probe hit", the
            # evidence kind does. Accept a capped single keyword
            # only with a clear margin: a tie among keyword hints
            # still must not hijack the flow.
            if evidence_hit_kind(top.evidence) != "single_kw" \
                    or top.confidence < SINGLE_KEYWORD_CAP \
                    or stage.margin() < 0.05:
                return None
            return top
        if stage.margin() < 0.05 and top.confidence < 0.95:
            # Tie among keyword hints: trust it only when a long
            # (specific) keyword/example of the top intent appears
            # verbatim in the reply ("发消息" / "分享给" / "收件人").
            evidence = top.evidence or ""
            words = []
            if evidence.startswith("keywords:"):
                words = [w.strip() for w in
                         evidence[len("keywords:"):].split(",")]
            if not any(len(w) >= 3 and w in text for w in words):
                return None
        return top

    def _switch_result(self, top: Candidate, text: str, prior_slots: dict,
                       state: dict, detail: str,
                       force: bool = False) -> Optional[RecognitionResult]:
        """New intent mid-flow （别重启了，先看日志 / 算了发消息吧）:
        recognize it with slots inherited by name from the prior flow
        （订单号/服务名 carry over) plus whatever the reply itself
        extracts. Returns None when the new intent still lacks
        required slots that inheritance cannot fill and the reply is
        not value-dominated -- then fresh recognition (with engine
        slot inheritance) decides instead."""
        spec = self.taxonomy.get(top.intent)
        if spec is None:
            return None
        detailed = extract_slots_detailed(spec, text, self._now())
        extracted = {n: v for n, (v, _r, _s) in detailed.items()}
        inherited = {
            s.name: prior_slots[s.name]
            for s in spec.required_slots()
            if s.name in prior_slots and s.name not in extracted
        }
        slots = {**inherited, **extracted}
        slots, slots_raw = self._clean(spec, slots)
        missing = missing_required(spec, slots)
        if missing:
            # Mixed fill from the reply itself ("订锦江宾馆明天入住"
            # -> hotel_name + check_in).
            fills, fill_raw = self._mixed_fills(spec, slots, missing, text)
            if fills:
                slots = {**slots, **fills}
                slots, raw2 = self._clean(spec, slots)
                slots_raw = {**slots_raw, **raw2, **fill_raw}
                missing = missing_required(spec, slots)
        if missing and not inherited and not force:
            return None
        return self._decide_filled(
            spec, slots, top.confidence, state,
            detail=f"{detail}: switch to {spec.name}",
            slots_raw=slots_raw)

    def _change_result(self, spec: IntentSpec, prior_slots: dict,
                       confidence: float, text: str, state: dict,
                       detail: str) -> Optional[RecognitionResult]:
        """Change of mind on the same intent: inherit prior slots,
        update only the changed ones, re-enter the policy (high-risk
        re-confirms -- the user changed the deal, the old yes does
        not cover the new parameters)."""
        fills, fill_raw = self._extract_change_fills(spec, prior_slots, text)
        if not fills:
            return None
        slots = {**prior_slots, **fills}
        slots, raw = self._clean(spec, slots)
        return self._decide_filled(
            spec, slots, confidence, state,
            detail=f"{detail}: changed {sorted(fills)} for {spec.name}",
            slots_raw={**raw, **fill_raw}, text=text)


    # ------------------------------------------ pending adjudication
    # New-command recognition probes the taxonomy itself
    # (_new_action_signal): the old framework business-verb
    # table （挂号/开票/冻结/投诉...) went blind outside the
    # validation domains and swallowed out-of-table commands
    # as slot values.
    # Strong cancel control words: preempt heuristic filling
    # entirely and go straight to four-state adjudication
    # (blind d03: 算了别登记了，他改期了 was swallowed as a
    # visitor_name fill and executed). Single source in
    # intentkit.language.
    _STRONG_CANCEL = STRONG_CANCEL_RE

    @classmethod
    def _strong_cancel(cls, text: str) -> bool:
        return bool(cls._STRONG_CANCEL.search(text))

    def _pending_features(self, text, strong_other=None,
                          exclude: Optional[str] = None) -> bool:
        """Change / cancel / new-action markers: the reply may not
        be a plain slot value, so heuristic filling must not swallow
        it without adjudication."""
        return bool(
            _CHANGE_HINT.search(text) or _NEGATION_LEAD.search(text)
            or _TOPIC_LEAD.search(text)
            or self._strong_cancel(text)
            or self._new_action_signal(text, exclude=exclude)
            # Label-write phrasing names a different slot than the
            # awaiting one （抬头写星辰科技 while awaiting bill_id
            # is the invoice intent surfacing, not a bill id).
            or re.search(r"(抬头|标题|主题|内容|备注|收件人)(写|是|为|:|：)",
                         text)
            or strong_other is not None)

    def _fill_candidate(self, spec, prior_slots, missing, awaiting,
                        slot_spec, text):
        """Heuristic fill candidate + residual coverage ratio.

        Coverage = share of the compact reply accounted for by the
        extracted values. The fast path requires short input, no
        change/new-action features, a deterministic hit on a missing
        slot, and coverage > 60% (Gemini-aligned gate); anything
        else goes to four-state adjudication instead of swallowing
        the sentence as a value."""
        compact = _PUNCT.sub("", text)
        fills, fill_raw = self._mixed_fills(
            spec, prior_slots, missing, text)
        kind = "mixed"
        if not fills and slot_spec is not None \
                and slot_spec.type not in ("string", "enum"):
            value, ok = normalize_value(
                slot_spec.type, text.strip(), self._now())
            if ok:
                fills = {awaiting: value}
                fill_raw = ({awaiting: text.strip()}
                            if value != text.strip() else {})
                kind = "typed"
        if not fills and slot_spec is not None \
                and slot_spec.type == "string" and (
                    slot_spec.name in ("time", "datetime", "date",
                                       "start_time", "end_time",
                                       "remind_at")
                    or "时间" in (slot_spec.description or "")
                    or "日期" in (slot_spec.description or "")):
            for temporal in ("datetime", "time", "date"):
                found = extract_typed(temporal, text, self._now())
                if found is not None:
                    fills = {awaiting: found[0]}
                    fill_raw = {awaiting: found[1]}
                    kind = "temporal"
                    break
        if not fills and slot_spec is not None and slot_spec.free_text \
                and not slot_spec.pattern:
            value = _VALUE_SUFFIX.sub(
                "", _VALUE_PREFIX.sub("", text)).strip()
            # Full-Utterance Guard: a free-text value that is
            # essentially the whole reply (>80%) yet carries
            # negation / imperative / transition / verb structure
            # is a command, not a value -- never silently adopt
            # it; adjudication decides.
            compact_text = _PUNCT.sub("", text)
            if value and len(_PUNCT.sub("", value)) \
                    > 0.80 * max(len(compact_text), 1) \
                    and (self._strong_cancel(text)
                         or _CHANGE_HINT.search(text)
                         or _TOPIC_LEAD.search(text)
                         or self._new_action_signal(
                             text, exclude=spec.name)):
                value = ""
            if value:
                fills = {awaiting: value}
                fill_raw = {}
                kind = "free_text"
        if not fills:
            return {}, {}, 0.0, kind
        detailed = extract_slots_detailed(spec, text, self._now())
        covered = 0
        for name, value in fills.items():
            if name in detailed:
                start, end = detailed[name][2]
                covered += max(end - start, 0)
            elif name in fill_raw:
                covered += len(_PUNCT.sub("", str(fill_raw[name])))
            else:
                covered += len(_PUNCT.sub("", str(value)))
        coverage = min(1.0, covered / max(len(compact), 1))
        return fills, fill_raw, coverage, kind

    def _fast_fill_ok(self, text, fills, missing, coverage,
                      strong_other=None, exclude=None) -> bool:
        """Heuristic direct fill is only for verbless short
        answers: <=8 compact chars, slot coverage >70%, no
        action/transition/cancel features. Everything else is
        four-state adjudication's call, not the heuristic's."""
        compact = _PUNCT.sub("", text)
        if fills and coverage > 0.70 and len(compact) > 8:
            record_gate("pending_len_gate")
        return bool(
            fills
            and any(name in missing for name in fills)
            and len(compact) <= 8
            and coverage > 0.70
            and not self._pending_features(
                text, strong_other, exclude=exclude))

    def _adjudicate_gen(self, request, spec, prior_slots, missing,
                        state, kind):
        """Yield a four-state adjudication request; returns the
        validated verdict dict or None."""
        if self.adjudicator is None and self.async_adjudicator is None:
            return None
        pending = {
            "kind": kind,
            "intent": spec.name,
            "slots": prior_slots,
            "missing_slots": list(missing),
            "origin_text": state.get("origin_text") or "",
            "recent_entities": state.get("recent_entities") or [],
        }
        verdict = yield PendingAdjudicationRequest(request, pending)
        if not isinstance(verdict, dict):
            return None
        if verdict.get("verdict") not in (
                "FILL_OR_CORRECT", "CANCEL", "SWITCH_INTENT",
                "CANCEL_AND_SWITCH"):
            return None
        confidence = verdict.get("confidence")
        if isinstance(confidence, (int, float)) \
                and not isinstance(confidence, bool) \
                and confidence < 0.40:
            return None
        return verdict

    def _related_intent(self, spec, markers):
        """Explicit cancel/modify intent for the same object:
        name carries the verb and shares an object token or a
        keyword with the pending intent."""
        tokens = {t for t in spec.name.split("_") if len(t) > 2}
        for cand in self.taxonomy.all():
            if cand.name == spec.name:
                continue
            if not any(cand.name.startswith(m + "_")
                       or (cand.description or "").startswith(m)
                       for m in markers):
                continue
            cand_tokens = {t for t in cand.name.split("_")
                           if len(t) > 2}
            if tokens & cand_tokens or set(cand.keywords) & set(
                    spec.keywords):
                return cand
        return None

    def _apply_verdict(self, verdict, spec, prior_slots, prior_raw,
                       confidence, text, state, request):
        """Apply a four-state verdict. Returns ContextOutcome or
        None (verdict unusable -> conservative heuristic path)."""
        kind = verdict["verdict"]
        if kind == "CANCEL":
            # If the taxonomy declares an explicit cancel intent
            # for this object （取消访客预约 for register_visitor),
            # cancelling is that intent, not a bare fallback.
            target = self._related_intent(spec, ("cancel", "取消"))
            # Only a low-risk cancel intent absorbs a pending
            # abandonment; high-risk cancel_X targets an existing
            # booking, abandoning an uncompleted flow is a bare
            # cancel (own-set gold), not a cancel order.
            if target is not None and target.risk != "high" \
                    and request.allows(target.name):
                slots = {s.name: prior_slots[s.name]
                         for s in target.slots
                         if s.name in prior_slots}
                return ContextOutcome(result=self._decide_filled(
                    target, slots, confidence, state,
                    detail=f"pending adjudication CANCEL -> "
                           f"{target.name}"))
            return ContextOutcome(result=self._cancelled(spec.name))
        origin = state.get("origin_text") or ""
        combined = (origin + " " + text).strip()
        if kind == "FILL_OR_CORRECT":
            grounded, grounded_raw, _dropped = ground_backend_slots(
                spec, verdict.get("slots") or {},
                verdict.get("slots_raw") or {}, combined, self._now())
            slots = validate_slots(
                spec, {**prior_slots, **grounded})
            slots, raw = self._clean(spec, slots)
            return ContextOutcome(result=self._decide_filled(
                spec, slots, confidence, state,
                detail=f"pending adjudication FILL_OR_CORRECT "
                       f"for {spec.name}",
                slots_raw={**prior_raw, **grounded_raw, **raw},
                explicit=True))
        # SWITCH_INTENT / CANCEL_AND_SWITCH
        target = self.taxonomy.get(verdict.get("intent"))
        if target is None or not request.allows(target.name):
            return None
        detailed = extract_slots_detailed(target, text, self._now())
        extracted = {n: v for n, (v, _r, _s) in detailed.items()}
        grounded, grounded_raw, _dropped = ground_backend_slots(
            target, verdict.get("slots") or {},
            verdict.get("slots_raw") or {}, combined, self._now())
        inherited = {
            s.name: prior_slots[s.name]
            for s in target.required_slots()
            if s.name in prior_slots}
        entity_pool = {}
        for entity in state.get("recent_entities") or []:
            if isinstance(entity, dict) and entity.get("type"):
                entity_pool[entity["type"]] = entity.get("value")
        inherited.update({
            s.name: entity_pool[s.name]
            for s in target.required_slots()
            if s.name in entity_pool and s.name not in inherited})
        slots = validate_slots(target, {
            **inherited, **extracted, **grounded})
        slots, raw = self._clean(target, slots)
        result = self._decide_filled(
            target, slots,
            max(confidence, float(verdict.get("confidence") or 0.9)),
            state,
            detail=f"pending adjudication {kind}: "
                   f"{spec.name} -> {target.name}",
            slots_raw={**grounded_raw, **raw})
        if kind == "CANCEL_AND_SWITCH":
            result.metadata = {**result.metadata,
                               "cancelled_intent": spec.name}
        else:
            # SWITCH suspends the pending flow for later resume.
            missing = missing_required(spec, prior_slots)
            result.next_state = {
                **result.next_state,
                "suspended": self._suspend_collecting(
                    state, spec, prior_slots, missing, confidence)}
        return ContextOutcome(result=result)

    # ------------------------------------- P1 same-type entity correction
    # Strong new-intent action signal: a correction carrying
    # another intent's taxonomy keyword/example is a new
    # command, not a bare entity swap (_new_action_signal with
    # include_control=False). Politeness / change markers
    # （帮我/改成/换成） deliberately do not count -- "帮我改成
    # 后天" is still a correction.

    @staticmethod
    def _slot_type_key(slot) -> tuple:
        """Type identity for same-type ambiguity: two date slots
        collide, a date and a money slot never do; enum slots
        collide only on the same choice set, pattern slots on the
        same pattern."""
        if slot.choices:
            return ("enum", tuple(slot.choices))
        if slot.type == "string" and slot.pattern:
            return ("pattern", slot.pattern)
        return (slot.type,)

    @staticmethod
    def _type_locked(slot) -> bool:
        """Strong type lock: the value's shape alone identifies the
        slot class (typed / enum / pattern). Plain free-text string
        slots are NOT locked -- a bare noun could belong anywhere,
        so they keep the existing change/adjudication paths."""
        return slot.type != "string" or bool(slot.choices) \
            or bool(slot.pattern)

    def _entity_correction(self, spec, prior_slots, text, state,
                           confidence, *, confirm=False):
        """Same-type entity correction in an active pending /
        pending-confirm flow （后天 / 不是明天，是后天 / 200块 while
        another slot is awaited). Deterministic, zero LLM, and
        deliberately narrow -- ALL must hold:

        - no strong new-intent action signal, no cancel/deny/topic
          lead-in (those keep their existing paths);
        - the reply extracts a type-locked value for an ALREADY
          FILLED slot, different from the current value, hard-valid,
          and dominating the reply (or behind an explicit
          correction marker);
        - no MISSING slot shares that type (then the value is that
          slot's fill, not a correction);
        - exactly one filled slot of that type is in play, or the
          reply names it （结束日期改成后天）: single-slot atomic
          overwrite, other slots untouched;
        - multiple filled same-type slots with no marker -> clarify
          which one, overwrite nothing.

        Returns ContextOutcome or None (fall through unchanged)."""
        if self._strong_cancel(text) or cancel_kind(text) is not None \
                or _TOPIC_LEAD.search(text) \
                or self._new_action_signal(
                    text, exclude=spec.name, include_control=False,
                    include_request_lead=False):
            return None
        # Correction segment: extract from after the marker so the
        # negated old value ("不是明天，是后天") is not re-found.
        # An explicit correction marker also exempts the deny guard
        # below: "不是100，是200" corrects, it does not deny.
        source, marked = text, False
        segment = _change_segment(text)
        if segment:
            source, marked = segment, True
        else:
            m = re.search(r"(?:不是|不对|错了)[^，。；;]*[，,]?\s*"
                          r"(?:而是|是)\s*(.+)$", text)
            if m:
                source, marked = m.group(1), True
        if _normalize_reply(text) in AFFIRM_PHRASES \
                or (not marked and _is_deny(text, spec, loose=False)):
            return None
        detailed = extract_slots_detailed(spec, source, self._now())
        declared = {s.name: s for s in spec.slots}
        missing = missing_required(spec, prior_slots)
        missing_types = {self._slot_type_key(declared[n])
                         for n in missing if n in declared}
        compact = _PUNCT.sub("", source)
        candidates = []  # (slot, value, raw, span)
        for name, (value, raw, span) in detailed.items():
            slot = declared.get(name)
            if slot is None or name not in prior_slots:
                continue
            if prior_slots[name] == value or not self._type_locked(slot):
                continue
            if self._slot_type_key(slot) in missing_types:
                continue  # value fills the missing same-type slot
            if not hard_validate_value(slot, value, self._now()):
                continue
            covered = max(span[1] - span[0], 0) if span else 0
            if not marked and covered < 0.6 * max(len(compact), 1):
                continue  # entity does not dominate: not a bare swap
            candidates.append((slot, value, raw, span))
        if not candidates:
            return None
        # Group by type: same-type candidates are one ambiguous
        # entity; different types in one reply is a multi-slot
        # change -- not atomic-single, existing paths decide.
        by_type: dict[tuple, list] = {}
        for cand in candidates:
            by_type.setdefault(
                self._slot_type_key(cand[0]), []).append(cand)
        if len(by_type) > 1:
            return None
        group = next(iter(by_type.values()))
        # Same-type filled slots the extractor did not surface
        # (e.g. pattern variants) still count for ambiguity.
        type_key = self._slot_type_key(group[0][0])
        same_type_filled = [
            s for s in spec.slots
            if s.name in prior_slots and self._type_locked(s)
            and self._slot_type_key(s) == type_key]
        named = [c for c in group
                 if (c[0].display_name and c[0].display_name in text)
                 or c[0].name in text]
        if len(same_type_filled) > 1 and len(named) != 1:
            labels = "还是".join(
                f"「{s.display_name or s.name}」"
                for s in same_type_filled)
            result = build_result(
                spec=spec, confidence=confidence,
                action=Action.CLARIFY,
                candidates=[Candidate(
                    spec.name, confidence, "state",
                    "same-type correction ambiguous")],
                slots=dict(prior_slots), missing=missing,
                question=f"你说的是{labels}？",
                source="state",
                trace=[TraceStep(
                    "context",
                    "slot_overwrite_ambiguous "
                    f"{[s.name for s in same_type_filled]}: "
                    "clarify, nothing overwritten")],
                prior_state=state,
                clarify_text=state.get("origin_text") or ""
                if isinstance(state, dict) else "")
            if confirm:
                # Keep the confirm alive under the question.
                result.next_state = {
                    "pending_confirm": {
                        "intent": spec.name,
                        "slots": dict(prior_slots),
                        "confidence": confidence}}
            elif not missing:
                result.next_state = {
                    "active_intent": spec.name,
                    "slots": dict(prior_slots),
                    "missing_slots": [],
                    "awaiting_slot": None,
                    "confidence": confidence}
            return ContextOutcome(result=result)
        slot, value, raw, span = named[0] if named else group[0]
        old = prior_slots[slot.name]
        slots = {**prior_slots, slot.name: value}
        slots, clean_raw = self._clean(spec, slots)
        if slots.get(slot.name) != value:
            return None  # validation rejected: never half-apply
        detail = (f"slot_overwritten {slot.name}: {old!r} -> "
                  f"{value!r} for {spec.name}")
        if confirm and not missing_required(spec, slots):
            # Corrected at confirm: the old yes does not cover the
            # new value -- re-confirm, never execute directly.
            result = build_result(
                spec=spec, confidence=confidence,
                action=Action.CONFIRM,
                candidates=[Candidate(spec.name, confidence,
                                      "state", detail)],
                slots=slots, missing=[],
                question=f"确认要执行「{spec.label}」吗?",
                source="state",
                trace=[TraceStep("context", detail)],
                prior_state=state)
        else:
            result = self._decide_filled(
                spec, slots, confidence, state, detail=detail,
                slots_raw=clean_raw, explicit=True)
            result.trace.insert(0, TraceStep("context", detail))
        # Provenance: user-stated correction, span in the reply.
        idx = text.find(str(raw)) if raw else -1
        source_entry = {
            "source": "user_clarify",
            "raw_span": [idx, idx + len(str(raw))] if idx >= 0
            else (list(span) if span else None)}
        result.slot_sources = {
            **result.slot_sources, slot.name: source_entry}
        if result.intents:
            result.intents[0].slot_sources = dict(result.slot_sources)
        return ContextOutcome(result=result)

    # ---------------------------------------------------------- confirm
    def _handle_confirm_gen(self, pending, text, state, request, cache):
        spec = self.taxonomy.get(pending.get("intent"))
        if spec is None:
            return None
        prior_slots, prior_raw = self._clean(spec, pending.get("slots") or {})
        confidence = _safe_confidence(pending.get("confidence"))
        reply = _normalize_reply(text)

        # High-risk confirm hardening: an interrogative
        # ("确认下单吗？") or bare 好 is not consent. Re-ask
        # explicitly and keep the pending confirm alive instead
        # of executing or dropping the flow.
        blocked = _affirm_blocked(text, spec)
        if blocked is not None:
            record_gate("confirm_interrogative_blocked"
                        if blocked == "interrogative"
                        else "confirm_bare_ack_blocked")
            return ContextOutcome(result=build_result(
                spec=spec, confidence=confidence,
                action=Action.CONFIRM,
                candidates=[Candidate(
                    spec.name, confidence, "state",
                    f"confirm blocked: {blocked}")],
                slots=prior_slots, slots_raw=prior_raw, missing=[],
                question=f"确认要执行「{spec.label}」吗?"
                         "请明确回复「确认」或「取消」",
                source="state",
                trace=[TraceStep(
                    "context",
                    f"confirm_{blocked}_blocked {spec.name}: "
                    "re-ask, pending kept")],
                prior_state=state))
        # Pure affirmation first: "确认取消" for a cancel intent is
        # an affirmation, not a denial, and must not reach the
        # change/switch probe.
        if _is_affirm(text, spec) and not _CHANGE_HINT.search(text):
            return ContextOutcome(result=self._confirmed(
                spec, prior_slots, prior_raw, state))

        # Same-type entity correction at confirm （后天 / 200块）:
        # deterministic single-slot overwrite + re-confirm, before
        # adjudication/probe spend anything on it.
        corrected = self._entity_correction(
            spec, prior_slots, text, state, confidence, confirm=True)
        if corrected is not None:
            return corrected

        # Change / switch / topic / deny all need the probe to tell
        # "算了换成牛肉面" (change) from "算了不订了" (deny) from
        # "先查一下版本" (topic switch, suspend the confirm).
        # Impure confirm replies (change/switch/cancel+command)
        # go to four-state adjudication when a backend is present;
        # pure affirm/deny never pay for it.
        if (self.adjudicator is not None
                or self.async_adjudicator is not None) \
                and cancel_kind(text) != "cancel" \
                and _normalize_reply(text) not in DENY_PHRASES \
                and self._pending_features(text, exclude=spec.name):
            verdict = yield from self._adjudicate_gen(
                request, spec, prior_slots,
                missing_required(spec, prior_slots), state,
                kind="confirm")
            if verdict is not None:
                outcome = self._apply_verdict(
                    verdict, spec, prior_slots, prior_raw, confidence,
                    text, state, request)
                if outcome is not None:
                    return outcome
        needs_probe = bool(
            _CHANGE_HINT.search(text) or _NEGATION_LEAD.search(text)
            or _TOPIC_LEAD.search(text) or _is_deny(text, spec)
            or _REFERENCE_HINT.search(text))
        stage = (yield from self._probe_once(cache, request)) \
            if needs_probe else StageResult()
        top = self._probe_top(stage, exclude=spec.name, text=text)

        # 1. Change of mind on the same intent （改成转3000 /
        #    等一下改成后天去杭州 / 算了换成牛肉面）.
        if _CHANGE_HINT.search(text) and top is None:
            changed = self._change_result(
                spec, prior_slots, confidence, text, state,
                detail="change of mind at confirm")
            if changed is not None:
                return ContextOutcome(result=changed)
        # 2. Switch to a different intent with slot inheritance
        #    （别重启了先看日志 / 先别删分享给李四 / 算了发消息吧）.
        if top is not None and (_NEGATION_LEAD.search(text)
                                or _CHANGE_HINT.search(text)):
            switched = self._switch_result(
                top, text, prior_slots, state,
                detail="change of mind at confirm")
            if switched is not None:
                return ContextOutcome(result=switched)
        # 3. Denial / cancel: state cleaned, nothing executes.
        if _is_deny(text, spec):
            return ContextOutcome(result=self._cancelled(spec.name))
        # 4. Affirmation with trailing instruction etc.
        if _is_affirm(text, spec):
            return ContextOutcome(result=self._confirmed(
                spec, prior_slots, prior_raw, state))
        # 5. Topic switch: a clear new command while awaiting
        #    confirmation suspends the confirm instead of dropping
        #    it （部署确认中先查版本）.
        if top is not None and top.confidence >= self.topic_switch_threshold:
            return ContextOutcome(
                precomputed=stage,
                suspended={"kind": "confirm", "pending_confirm": pending,
                           "turns": 0})
        # 6. A slot value differing from the pending one is a change
        #    even without a marker （先发 staging 验证）.
        changed = self._change_result(
            spec, prior_slots, confidence, text, state,
            detail="parameter change at confirm")
        if changed is not None and _TOPIC_LEAD.search(text):
            return ContextOutcome(result=changed)
        return None  # not an answer; recognize fresh

    def _confirmed(self, spec, slots, slots_raw, state) -> RecognitionResult:
        # Re-validate before executing (audit #1): state is untrusted,
        # so intent-in-taxonomy is not enough -- required slots must be
        # present and every value must pass validation. An incomplete
        # pending confirm never executes; it re-asks for the slots.
        if missing_required(spec, slots):
            return self._decide_filled(
                spec, slots, DEFAULT_STATE_CONFIDENCE, state,
                detail=f"confirmed {spec.name} but slots incomplete",
                slots_raw=slots_raw)
        return build_result(
            spec=spec, confidence=0.98, action=Action.EXECUTE,
            candidates=[Candidate(spec.name, 0.98, "state", "confirmed")],
            slots=slots, slots_raw=slots_raw, missing=[],
            question=None, source="state",
            trace=[TraceStep("context", f"confirmed {spec.name}")],
            prior_state=state,
        )

    # --------------------------------------------------------- clarify
    def _handle_clarify_gen(self, clarify, text, state, request, cache):
        raw = clarify.get("candidates")
        if not isinstance(raw, list) or not raw:
            return None
        options = []
        for item in raw[:5]:
            if not isinstance(item, dict):
                continue
            # Whitelist first: a revoked candidate is unreachable
            # even if state still carries it.
            if not request.allows(item.get("intent")):
                continue
            spec = self.taxonomy.get(item.get("intent"))
            if spec is not None:
                options.append((spec, item))
        if not options:
            return None
        reply = _normalize_reply(text)
        # A collecting flow underneath owns cancel/switch/slot-fill;
        # this handler then only resolves explicit disambiguation
        # picks (ordinal/label/keyword) and otherwise falls through.
        collecting_underneath = bool(state.get("active_intent"))

        # Cancel/deny wins over disambiguation, unless the reply is a
        # change/switch （算了发消息吧 while clarifying send_email).
        if not collecting_underneath \
                and _is_deny(text, options[0][0]) \
                and not _CHANGE_HINT.search(text):
            # A strong different intent in the reply means switch,
            # not cancel -- but only probe when a negation lead-in
            # suggests there is more than a bare denial.
            if _NEGATION_LEAD.search(text) and len(reply) > 4:
                stage = yield from self._probe_once(cache, request)
                top = self._probe_top(stage, exclude=options[0][0].name, text=text)
                if top is not None:
                    prior = options[0][1].get("slots") or {}
                    switched = self._switch_result(
                        top, text, prior if isinstance(prior, dict) else {},
                        state, detail="switch at clarify")
                    if switched is not None:
                        return ContextOutcome(result=switched)
            return ContextOutcome(result=self._cancelled(options[0][0].name))

        # Negation lead-in + a different strong intent is a switch,
        # not a disambiguation answer ("算了发消息吧…" while
        # clarifying send_email must not pick reschedule_meeting
        # just because the reply mentions 会议）.
        if not collecting_underneath \
                and _NEGATION_LEAD.search(text) and len(reply) > 4:
            stage = yield from self._probe_once(cache, request)
            option_names = {spec.name for spec, _i in options}
            top = self._probe_top(stage, exclude=options[0][0].name,
                                  text=text)
            if top is not None and top.intent not in option_names:
                prior = options[0][1].get("slots") or {}
                switched = self._switch_result(
                    top, text, prior if isinstance(prior, dict) else {},
                    state, detail="switch at clarify", force=True)
                if switched is not None:
                    return ContextOutcome(result=switched)
            # Top may be an option mentioned in the reason clause
            # ("算了发消息吧，告诉张三会议改到…"): a non-option
            # candidate whose long keyword sits in the first clause
            # is the real switch target.
            first_clause = re.split(r"[，,；;]", text)[0]
            for cand in stage.candidates:
                if cand.intent in option_names or cand.intent == UNKNOWN \
                        or not is_strong_hit(cand):
                    continue
                evidence = cand.evidence or ""
                words = [w.strip() for w in
                         evidence[len("keywords:"):].split(",")] \
                    if evidence.startswith("keywords:") else []
                if any(len(w) >= 3 and w in first_clause for w in words):
                    prior = options[0][1].get("slots") or {}
                    switched = self._switch_result(
                        cand, text,
                        prior if isinstance(prior, dict) else {},
                        state, detail="switch at clarify", force=True)
                    if switched is not None:
                        return ContextOutcome(result=switched)
                    break

        chosen = None
        # Explicit intent name / label.
        for spec, item in options:
            if reply == spec.name.lower() \
                    or reply == _normalize_reply(spec.label):
                chosen = (spec, item)
                break
        # Keyword mention: "订机票" picks book_flight over
        # search_flights; "发消息" picks send_message. Longest
        # verbatim keyword/label/example match wins, must be unique.
        if chosen is None and len(options) >= 2:
            scored = []
            for spec, item in options:
                best = 0
                for word in [spec.label, *spec.keywords, *spec.examples]:
                    if word and len(word) >= 2 and word in text:
                        best = max(best, len(word))
                scored.append((best, spec, item))
            scored.sort(key=lambda x: -x[0])
            if scored[0][0] >= 2 and scored[0][0] > scored[1][0]:
                chosen = (scored[0][1], scored[0][2])
        # Ordinal with any measure word: 第一个/第一家/第二款/就订第一家.
        # The ordinal refers to the item the user saw; when the reply
        # also carries an action verb matching one candidate
        # ("就订第一家" -> book_hotel, not search_hotels), the verb
        # candidate wins over position.
        if chosen is None:
            m = _ORDINAL.search(text)
            index = None
            if m:
                token = m.group(1)
                index = int(token) if token.isdigit() \
                    else _CN_ORDINAL.get(token)
            elif re.search(r"(前者)", reply):
                index = 1
            elif re.search(r"(后者)", reply):
                index = 2
            elif re.fullmatch(r"[12一二]", reply):
                index = int(reply) if reply.isdigit() \
                    else _CN_ORDINAL.get(reply)
            if index is not None:
                verb_pick = None
                for spec, item in options:
                    if any(len(kw) >= 2 and kw in text
                           for kw in spec.keywords) or any(
                            verb in text and verb in spec.label
                            for verb in "订买挂选退删发派分享"):
                        verb_pick = (spec, item)
                        break
                if verb_pick is not None and len(options) >= 2 \
                        and verb_pick[0] is not options[0][0]:
                    chosen = verb_pick
                elif 1 <= index <= len(options):
                    chosen = options[index - 1]
                elif verb_pick is not None:
                    chosen = verb_pick
        # Deictic affirmation: 就这个/就它 picks the top candidate;
        # a bare affirmation answers a single-candidate clarify.
        if chosen is None and reply in AFFIRM_PHRASES:
            chosen = options[0]
        # Short slot-shaped answer ("客厅灯" / "电视" / "ALT-1001"):
        # exactly one candidate whose missing slot this reply fills
        # (deterministic extraction / mixed fill) is the pick. Not
        # when a collecting flow sits underneath (it owns slot
        # filling, incl. free-text values) and not on a change-of-
        # mind marker (that path below owns it).
        collecting_underneath = bool(state.get("active_intent"))
        if chosen is None and not collecting_underneath \
                and not _CHANGE_HINT.search(text) \
                and len(_PUNCT.sub("", text)) <= 24:
            fillable = []
            for spec, item in options:
                prior, _r = self._clean(spec, item.get("slots") or {})
                cand_missing = missing_required(spec, prior)
                if not cand_missing:
                    continue
                fills, _fr = self._mixed_fills(
                    spec, prior, cand_missing, text)
                if fills and any(n in cand_missing for n in fills):
                    fillable.append((spec, item))
            if len(fillable) == 1:
                chosen = fillable[0]
        # Merged re-probe: origin + short answer recognized together
        # ("帮我订票" + "机票" / "把那个打开" + "电视"). Rule probe
        # only -- no extra LLM call. The pick must land inside the
        # candidate set; anything else is a fresh request.
        if chosen is None and not collecting_underneath \
                and not _CHANGE_HINT.search(text) \
                and len(_PUNCT.sub("", text)) <= 16:
            origin = clarify.get("text") or state.get(
                "clarify_origin_text") or ""
            if origin and origin != text:
                # Candidate scoring on origin+answer surface overlap
                # ("把那个打开"+"客厅" -> turn_on_light): unique best
                # bigram overlap with label/keywords/examples wins.
                merged_text = _PUNCT.sub("", origin + text)
                scored = []
                for spec, item in options:
                    surface = "".join(
                        [spec.label, *spec.keywords, *spec.examples])
                    bigrams = {surface[i:i + 2]
                               for i in range(len(surface) - 1)}
                    score = sum(1 for b in bigrams if b in merged_text)
                    scored.append((score, spec, item))
                scored.sort(key=lambda x: -x[0])
                if scored and scored[0][0] >= 2 and (
                        len(scored) == 1
                        or scored[0][0] > scored[1][0]):
                    chosen = (scored[0][1], scored[0][2])
                if chosen is None:
                    merged = RecognitionRequest(
                        text=f"{origin} {text}",
                        history=request.history,
                        state={}, metadata=request.metadata,
                        allowed_intents=request.allowed_intents)
                    stage = yield from self._probe_once(cache, merged)
                    top = stage.top() if stage else None
                    if top is not None and is_strong_hit(top):
                        for spec, item in options:
                            if spec.name == top.intent:
                                chosen = (spec, item)
                                break
        if chosen is None:
            # Change of mind against the top candidate ("改成6000吧"
            # after a set/query budget ambiguity): inherit its slots.
            if _CHANGE_HINT.search(text):
                spec0, item0 = options[0]
                prior0, _r0 = self._clean(spec0, item0.get("slots") or {})
                changed = self._change_result(
                    spec0, prior0,
                    _safe_confidence(item0.get("confidence")),
                    text, state, detail="change at clarify")
                if changed is not None:
                    return ContextOutcome(result=changed)
            return None  # not an answer; collecting/fresh may handle it
        spec, item = chosen
        slots, slots_raw = self._clean(spec, item.get("slots") or {})
        # Slots stated in the origin utterance ("给张三发一下" ->
        # recipient) ride into the chosen intent under the answer's
        # own fills.
        origin_text = clarify.get("text") or state.get(
            "clarify_origin_text") or ""
        if origin_text and origin_text != text:
            origin_slots, _oraw = self._clean(spec, {
                n: v for n, (v, _r, _s) in extract_slots_detailed(
                    spec, origin_text, self._now()).items()})
            slots = {**origin_slots, **slots}
        # The answer may also carry slot values, mixed typed+free
        # ("就订第一家，明天入住" / "沪深300基金买5000" / "给张三，
        # 主题是…"): mixed-fill the chosen intent's missing slots.
        missing = missing_required(spec, slots)
        if missing:
            fills, fill_raw = self._mixed_fills(spec, slots, missing, text)
            if not fills:
                # Explicit disambiguation answer carrying one free
                # value ("布洛芬的说明书，一天吃几次"): residual
                # assignment is safe here, the user is answering us.
                declared = {s.name: s for s in spec.slots}
                free_missing = [
                    n for n in missing
                    if declared[n].free_text
                    and declared[n].type == "string"]
                if free_missing:
                    fills = self._residual_fills(
                        spec, free_missing, text, [])
                    fill_raw = {}
            if fills:
                slots = {**slots, **fills}
                slots, raw2 = self._clean(spec, slots)
                slots_raw = {**slots_raw, **raw2, **fill_raw}
        confidence = _safe_confidence(item.get("confidence"))
        return ContextOutcome(result=self._decide_filled(
            spec, slots, confidence, state,
            detail=f"disambiguated to {spec.name}", slots_raw=slots_raw,
            explicit="disambiguated",
        ))

    # ------------------------------------------------------ suspended
    def _handle_suspended_gen(self, suspended, text, state, request, cache):
        """Resume a flow suspended by a topic switch. Only explicit
        resume phrasing, the suspended intent's own keywords, or a
        slot fill for it counts -- anything else is a fresh request
        and the suspension simply expires."""
        kind = suspended.get("kind")
        if kind == "collecting":
            flow = {k: suspended.get(k) for k in (
                "active_intent", "slots", "missing_slots",
                "awaiting_slot", "confidence", "attempts")}
            spec = self.taxonomy.get(flow.get("active_intent"))
            if spec is None:
                return None
            resume_text = _RESUME_LEAD.sub("", text).strip(" ，,")
            keyword_hit = any(
                len(kw) >= 2 and kw in text for kw in spec.keywords)
            detailed = extract_slots_detailed(spec, resume_text, self._now())
            missing = missing_required(
                spec, self._clean(spec, flow.get("slots") or {})[0])
            fills_missing = any(n in missing for n in detailed)
            if not (_RESUME_LEAD.search(text) or keyword_hit
                    or fills_missing):
                return None
            # Replay as a collecting turn on the suspended flow.
            sub_request = RecognitionRequest(
                text=resume_text or text, history=request.history,
                state=flow, metadata=request.metadata)
            outcome = yield from self._handle_collecting(
                flow, resume_text or text, sub_request, cache)
            return outcome
        if kind == "confirm":
            pending = suspended.get("pending_confirm")
            if not isinstance(pending, dict):
                return None
            spec = self.taxonomy.get(pending.get("intent"))
            if spec is None:
                return None
            if not (_RESUME_LEAD.search(text)
                    or _is_affirm(text, spec) or _is_deny(text, spec)):
                return None
            resume_text = _RESUME_LEAD.sub("", text).strip(" ，,") or text
            sub_request = RecognitionRequest(
                text=resume_text, history=request.history,
                state={"pending_confirm": pending},
                metadata=request.metadata)
            return (yield from self._handle_confirm_gen(
                pending, resume_text, {"pending_confirm": pending},
                sub_request, cache))
        return None

    # ------------------------------------------------- last (executed)
    def _handle_last_gen(self, state, text, request, cache):
        """Change of mind / reference after an executed intent.
        Gated on change/reference/negation markers so an ordinary new
        command never pays for (or is hijacked by) this path."""
        spec = self.taxonomy.get(state.get("last_intent"))
        if spec is None:
            return None
        # Strong cancel after execute preempts change-of-mind
        # filling (d03: 算了别登记了 must not rewrite
        # visitor_name and re-execute the registration).
        _cancel_target = self._related_intent(spec, ("cancel", "取消"))
        new_action = self._new_action_signal(
            text,
            exclude={spec.name,
                     _cancel_target.name if _cancel_target else ""},
            include_control=False)
        if self._strong_cancel(text) and not new_action:
            target = self._related_intent(spec, ("cancel", "取消"))
            if target is not None and request.allows(target.name):
                prior, _r = self._clean(
                    spec, state.get("last_slots") or {})
                slots = {s.name: prior[s.name] for s in target.slots
                         if s.name in prior}
                if not missing_required(target, slots):
                    return ContextOutcome(result=self._decide_filled(
                        target, slots,
                        _safe_confidence(state.get("last_confidence")),
                        state,
                        detail=f"strong cancel after execute -> "
                               f"{target.name}"))
                # Target id not in prior slots: probe/fresh
                # recognition may extract it from the utterance.
                return None
            return ContextOutcome(result=self._cancelled(spec.name))
        # Bare entity supplement after execute （车牌沪C66666
        # completing the goods pass): fills an empty slot of the
        # just-executed intent instead of fresh-recognizing.
        prior_check, _r = self._clean(
            spec, state.get("last_slots") or {})
        supplement = {
            n: v for n, (v, _r, _s) in extract_slots_detailed(
                spec, text, self._now()).items()
            if n not in prior_check}
        bare_entity = len(_PUNCT.sub("", text)) <= 16 \
            and not self._new_action_signal(text, exclude=spec.name) \
            and not _CHANGE_HINT.search(text) \
            and not re.search(r"(订|买|查|去|看|帮|要|给|发)", text)
        if supplement and bare_entity:
            return ContextOutcome(result=self._decide_filled(
                spec, {**prior_check, **supplement},
                _safe_confidence(state.get("last_confidence")),
                state,
                detail=f"entity supplement for {spec.name}: "
                       f"{sorted(supplement)}"))
        if bare_entity:
            for entry in reversed(state.get("recent_executed")
                                  or []):
                if not isinstance(entry, dict):
                    continue
                cand = self.taxonomy.get(entry.get("intent"))
                if cand is None or cand.name == spec.name:
                    continue
                cand_prior, _r = self._clean(
                    cand, entry.get("slots") or {})
                cand_fill = {
                    n: v for n, (v, _rw, _s) in
                    extract_slots_detailed(
                        cand, text, self._now()).items()
                    if n not in cand_prior}
                if cand_fill:
                    return ContextOutcome(result=self._decide_filled(
                        cand, {**cand_prior, **cand_fill},
                        _safe_confidence(
                            state.get("last_confidence")),
                        state,
                        detail=f"entity supplement for recent "
                               f"{cand.name}: {sorted(cand_fill)}"))
        affirm_lead = bool(re.match(
            r"^\s*(对的|对|好的|好|嗯|是的|没错)[，,。！! ]", text)) \
            and not self._new_action_signal(text, exclude=spec.name) \
            and len(_PUNCT.sub("", text)) <= 12
        if not (_CHANGE_HINT.search(text) or _REFERENCE_HINT.search(text)
                or _NEGATION_LEAD.search(text) or affirm_lead):
            return None
        prior_slots, _raw = self._clean(spec, state.get("last_slots") or {})
        confidence = _safe_confidence(state.get("last_confidence"))
        if affirm_lead and not _CHANGE_HINT.search(text) \
                and not _NEGATION_LEAD.search(text):
            # Affirmation right after execute ("对的，尽快来") is
            # progression on the same intent, not a new urge/query
            # intent the probe may surface.
            return ContextOutcome(result=self._decide_filled(
                spec, prior_slots, confidence, state,
                detail=f"affirmation after execute {spec.name}"))
        # Pure cancel of the just-executed thing with no new command
        # is a fresh recognition concern (cancel_timer etc. may be a
        # real intent); only negation+change is handled here.
        stage = yield from self._probe_once(cache, request)
        top = self._probe_top(stage, exclude=spec.name, text=text)
        if top is not None and (_NEGATION_LEAD.search(text)
                                or _CHANGE_HINT.search(text)
                                or _REFERENCE_HINT.search(text)):
            switched = self._switch_result(
                top, text, prior_slots, state,
                detail="change/reference after execute",
                # An explicit change marker aimed at a modify-like
                # intent clarifies for its id instead of silently
                # re-executing the old intent with new parameters.
                force=bool(_CHANGE_HINT.search(text)))
            if switched is not None:
                return ContextOutcome(result=switched)
        if _CHANGE_HINT.search(text):
            # Explicit modify intent for this object wins over
            # re-executing the old intent with new parameters,
            # even when the probe ranked it below the switch bar.
            modify = self._related_intent(spec, ("modify", "修改"))
            if modify is not None and request.allows(modify.name):
                switched = self._switch_result(
                    Candidate(modify.name, confidence, "context"),
                    text, prior_slots, state,
                    detail="change after execute -> modify intent",
                    force=True)
                if switched is not None:
                    return ContextOutcome(result=switched)
            changed = self._change_result(
                spec, prior_slots, confidence, text, state,
                detail="change of mind after execute")
            if changed is not None:
                return ContextOutcome(result=changed)
        # Progression statement about the just-executed intent
        # ("灯也关了" / "窗帘已关，接下来呢"): confirm it as done
        # with inherited slots instead of falling back.
        top_same = stage.top() if stage else None
        if top_same is not None and top_same.intent == spec.name \
                and is_strong_hit(top_same) \
                and re.search(r"(也|已|接下来|呢|好了)", text):
            return ContextOutcome(result=self._decide_filled(
                spec, prior_slots, confidence, state,
                detail=f"progression reference to {spec.name}"))
        # Reference with a differing slot value but no marker verb:
        # "温度调到24" is caught by _CHANGE_HINT （调到）; "开一半就行"
        # is a different intent (probe/switch above) or fresh.
        return None

    # ------------------------------------------------------ collecting
    def _handle_collecting(self, state, text, request, cache=None) -> ContextOutcome:
        spec = self.taxonomy.get(state.get("active_intent"))
        if spec is None:
            return ContextOutcome()
        prior_slots, prior_raw = self._clean(spec, state.get("slots") or {})
        missing = missing_required(spec, prior_slots)
        if not missing:
            # Still collecting an optional slot the caller asked about
            # (e.g. invoice title): treat it as the pending fill.
            awaiting_opt = state.get("awaiting_slot")
            if (
                isinstance(awaiting_opt, str)
                and awaiting_opt not in prior_slots
                and any(s.name == awaiting_opt for s in spec.slots)
            ):
                missing = [awaiting_opt]
            else:
                return ContextOutcome()
        confidence = _safe_confidence(state.get("confidence"))
        awaiting = state.get("awaiting_slot")
        if not isinstance(awaiting, str) or awaiting in prior_slots \
                or awaiting not in missing:
            awaiting = missing[0]
        slot_spec = next((s for s in spec.slots if s.name == awaiting), None)

        # Cancel priority: explicit cancel phrasing is never swallowed
        # as a free-text slot value ("不用了，已经交了" while awaiting
        # a title cancels; "就听算了" is a song, not a cancel).
        value_lead = bool(re.match(
            r"^\s*(就听|我想听|想听|放一首|来一首|播放|就吃|吃|点份|点个)",
            text)) and slot_spec is not None and slot_spec.free_text
        if cancel_kind(text) == "cancel":
            return ContextOutcome(result=self._cancelled(spec.name))

        # Control-word preemption: strong cancel phrasing never
        # reaches heuristic extraction. Four-state adjudication
        # distinguishes explanatory cancel (CANCEL: 算了别登记了，
        # 他改期了) from cancel+new-request (CANCEL_AND_SWITCH);
        # without an adjudicator, degrade conservatively to
        # cancel / fresh recognition -- never a slot fill.
        if not value_lead and self._strong_cancel(text):
            if self.adjudicator is not None \
                    or self.async_adjudicator is not None:
                verdict = yield from self._adjudicate_gen(
                    request, spec, prior_slots, missing, state,
                    kind="collecting")
                if verdict is not None:
                    outcome = self._apply_verdict(
                        verdict, spec, prior_slots, prior_raw,
                        confidence, text, state, request)
                    if outcome is not None:
                        return outcome
            layer = self._new_action_layer(
                text, exclude=spec.name, include_control=False)
            if layer is not None:
                self._record_escape(layer)
                return ContextOutcome()  # fresh, pending dropped
            # Explanatory residual （已经交了/他改期了） is a plain
            # cancel even though cancel_kind reads it as switch.
            return ContextOutcome(result=self._cancelled(spec.name))

        # Same-type entity correction while collecting: a bare
        # type-locked entity for an already-filled slot (no missing
        # slot of that type, no strong new-action signal) overwrites
        # that one slot atomically instead of being swallowed as
        # the awaiting slot's value or sent to adjudication.
        corrected = self._entity_correction(
            spec, prior_slots, text, state, confidence)
        if corrected is not None:
            return corrected

        # Clarify direct-through (P0 lightweight): exactly one
        # missing slot + deterministic rule fill (only that slot)
        # + hard validation + no cancel/deny/change/switch/
        # new-action markers -> fill immediately, skipping probe
        # and LLM adjudication. Any marker falls back below.
        # probe_with_backend opt-in keeps its probe semantics.
        if len(missing) == 1 \
                and len(_PUNCT.sub("", text)) > 32:
            record_gate("pending_len_gate")
        if len(missing) == 1 and slot_spec is not None \
                and not self.probe_is_backend \
                and not self._pending_features(text, exclude=spec.name) \
                and _normalize_reply(text) not in AFFIRM_PHRASES \
                and not _is_affirm(text, spec) \
                and not _is_deny(text, spec, loose=False) \
                and len(_PUNCT.sub("", text)) <= 32:
            fills, fill_raw, coverage, _kind = \
                self._fill_candidate(
                    spec, prior_slots, missing, awaiting,
                    slot_spec, text)
            if set(fills) == {awaiting} and coverage >= 0.60 \
                    and hard_validate_value(
                        slot_spec, fills[awaiting], self._now()):
                detailed = extract_slots_detailed(
                    spec, text, self._now())
                span = detailed[awaiting][2] \
                    if awaiting in detailed else None
                if span is None:
                    frag = str(fill_raw.get(
                        awaiting, fills[awaiting]))
                    idx = text.find(frag)
                    span = (idx, idx + len(frag)) if idx >= 0 else None
                result = self._filled(
                    spec, prior_slots, fills, state, confidence,
                    slots_raw={**prior_raw, **fill_raw})
                result.slot_sources = {
                    **result.slot_sources,
                    awaiting: {"source": "user_clarify",
                               "raw_span": list(span)
                               if span else None}}
                if result.intents:
                    result.intents[0].slot_sources = \
                        dict(result.slot_sources)
                result.trace.insert(0, TraceStep(
                    "context",
                    f"clarify direct-through fill {awaiting} "
                    "(single missing + rule hit + hard-valid)"))
                return ContextOutcome(result=result)

        # Probe before filling (audit #4): a clear new command breaks
        # out instead of being swallowed as a value.
        stage = yield from self._probe_once(cache, request)
        top = stage.top()
        topic_top = None
        # A short value-shaped reply for a free-text slot is a fill,
        # not a topic switch, even if a stray keyword matches some
        # other intent ("orders 库" while awaiting a database name).
        value_shaped = (
            not self.probe_is_backend
            and slot_spec is not None and slot_spec.free_text
            and len(text.strip()) <= 20
            and not re.search(
                r"(帮我|我要|我想|请|查|订|退|放|打开|关掉|调|发|提醒|"
                r"取消|改|换|搜|转|打|听|看|买|卖|交|办|预约|申请|"
                r"删除|分享|挂|吃|点)", text))
        if (
            top is not None
            and top.intent not in (spec.name, UNKNOWN)
            and top.confidence >= self.topic_switch_threshold
            and stage.margin() >= 0.10
            and not value_shaped
        ):
            topic_top = top

        # Pending adjudication gate (Gemini-aligned): heuristic
        # filling fast-paths only on short, feature-free replies
        # whose extracted values cover >60% of the text. Everything
        # else -- change/cancel/new-action markers, long replies,
        # low coverage, no deterministic hit -- goes to the main
        # backend's four-state verdict instead of being swallowed
        # as a slot value or a bare cancel. Cancel shortcuts above
        # already required purity (residual zero after stripping).
        strong_other = self._probe_top(stage, exclude=spec.name, text=text)
        fills, fill_raw, coverage, _kind = self._fill_candidate(
            spec, prior_slots, missing, awaiting, slot_spec, text)
        if (value_lead and fills
                and len(_PUNCT.sub("", text)) <= 24) or \
                self._fast_fill_ok(text, fills, missing, coverage,
                                   strong_other, exclude=spec.name):
            return ContextOutcome(result=self._filled(
                spec, prior_slots, fills, state, confidence,
                slots_raw={**prior_raw, **fill_raw}))
        if self.adjudicator is not None \
                or self.async_adjudicator is not None:
            verdict = yield from self._adjudicate_gen(
                request, spec, prior_slots, missing, state,
                kind="collecting")
            if verdict is not None:
                outcome = self._apply_verdict(
                    verdict, spec, prior_slots, prior_raw, confidence,
                    text, state, request)
                if outcome is not None:
                    return outcome
            # Verdict unavailable/unusable: fall through to the
            # conservative heuristic path below (no free-text
            # swallowing of feature-bearing replies).

        # Change / switch: "地址不用改了，改收件人电话138…" /
        # "算了发消息吧" / "不查了，订单…直接取消".
        if _CHANGE_HINT.search(text) or _NEGATION_LEAD.search(text):
            if strong_other is not None:
                switched = self._switch_result(
                    strong_other, text, prior_slots, state,
                    detail="change/switch while collecting")
                if switched is not None:
                    self._record_escape(
                        self._new_action_layer(
                            text, exclude=spec.name,
                            include_control=False)
                        or "escape_taxonomy_probe")
                    return ContextOutcome(result=switched)
                # Strong other intent we cannot complete here. A
                # denial lead-in without an explicit new command
                # ("不用订了，改线上会了") is a cancel, not a switch;
                # an explicit command ("算了，我要退款" / "不查了，
                # 订单直接取消") goes fresh with slot inheritance.
                if _is_deny(text, spec, loose=False) and not re.search(
                        r"(我要|帮我|直接|请帮|麻烦)", text) \
                        and not any(
                            self._new_action_signal(
                                c, exclude=spec.name,
                                include_control=False)
                            for c in re.split(r"[，,；;]", text)[1:]):
                    # Cancel purity (same rule as the denial path
                    # below): a residual clause carrying a new
                    # command ("不听了，寄快递") must not be
                    # swallowed by the cancel -- it falls through
                    # to the fresh-recognition escape below.
                    return ContextOutcome(
                        result=self._cancelled(spec.name))
                if _NEGATION_LEAD.search(text) or topic_top is not None:
                    self._record_escape("escape_lead_in")
                    return ContextOutcome(
                        precomputed=stage if topic_top else None,
                        suspended=self._suspend_collecting(
                            state, spec, prior_slots, missing, confidence)
                        if topic_top else None)
            elif _CHANGE_HINT.search(text):
                # A change marker buried inside content for the
                # awaiting free-text slot ("会议改到下午三点" as an
                # email body) is the value, not a change of mind.
                # Only a leading marker (start / after punctuation /
                # after a negation lead-in) or a typed value change
                # counts while collecting.
                segment = _change_segment(text) or ""
                marker_at = len(text) - len(segment)
                prefix = text[:marker_at].rstrip(" ，,。；;")
                leading = (
                    not prefix
                    or prefix.endswith(("等一下", "等等", "不对", "算了",
                                        "先", "了"))
                    or text[:marker_at].rstrip().endswith(
                        ("，", ",", "。", "；", ";")))
                fills, _fr = self._extract_change_fills(
                    spec, prior_slots, text)
                typed_change = any(
                    next((sl for sl in spec.slots if sl.name == n), None)
                    is not None
                    and next(sl for sl in spec.slots
                             if sl.name == n).type != "string"
                    for n in fills)
                if leading or typed_change:
                    changed = self._change_result(
                        spec, prior_slots, confidence, text, state,
                        detail="change while collecting")
                    if changed is not None:
                        return ContextOutcome(result=changed)

        # Denial/cancel with a reason tail ("不用预约了，师傅已经
        # 联系我了" / "不请了，项目赶进度") cancels the flow; it is
        # not a slot value and not a topic switch.
        if not value_lead and _is_deny(text, spec, loose=False):
            # Cancel purity: a denial carrying a new command in its
            # residual clause must not short-circuit to cancel when
            # no adjudicator resolved it -- recognize fresh with the
            # pending flow suspended instead of swallowing it.
            clauses = [c for c in re.split(r"[，,；;]", text) if c.strip()]
            residual_command = any(
                self._new_action_signal(
                    c, exclude=spec.name, include_control=False)
                for c in clauses[1:])
            if residual_command and strong_other is not None:
                self._record_escape("escape_taxonomy_probe")
                return ContextOutcome(
                    precomputed=stage,
                    suspended=self._suspend_collecting(
                        state, spec, prior_slots, missing, confidence))
            return ContextOutcome(result=self._cancelled(spec.name))
        if cancel_kind(text) == "switch":
            # "算了，我要退款": abandon the pending flow, recognize
            # the whole reply fresh and intact (audit #16).
            self._record_escape("escape_keyword")
            return ContextOutcome()

        # Topic-lead switch: "对了，我积分还有多少" / "先问下，运费
        # 谁出" / "先不说这个，电视打开" -- an explicit topic lead
        # plus a question/command for another intent breaks out even
        # when rule candidates tie (margin guard above is for
        # unmarked switches).
        if topic_top is None and _TOPIC_LEAD.search(text) \
                and top is not None \
                and top.intent not in (spec.name, UNKNOWN) \
                and is_strong_hit(top) \
                and re.search(r"(多少|谁|啥|什么|怎么样|吗|查|看|打开|"
                              r"关|放|问|哪|几)", text):
            topic_top = top
        # Topic switch: suspend the collecting flow so a later
        # "好，提醒定明天9点" can resume it with slots intact.
        if topic_top is not None:
            self._record_escape(
                "escape_lead_in" if _TOPIC_LEAD.search(text)
                else "escape_taxonomy_probe")
            return ContextOutcome(
                precomputed=stage,
                suspended=self._suspend_collecting(
                    state, spec, prior_slots, missing, confidence))

        # Reference fill from result entities: "把这个金额还了" /
        # "用它换保温杯" -- a missing slot whose name matches a
        # recent entity type (or a known synonym) takes its value.
        # Read-only mapping; entities are host projections, never
        # raw tool returns (state.normalize_context_entities).
        if _REFERENCE_HINT.search(text):
            entity_fills = self._entity_fills(state, missing)
            if entity_fills:
                return ContextOutcome(result=self._filled(
                    spec, prior_slots, entity_fills, state, confidence,
                    slots_raw=prior_raw))

        # Heuristic fill (candidate computed at the gate above).
        # Without an adjudicator, degradation is conservative: a
        # feature-bearing or long reply is never swallowed whole as
        # a free-text value; structured fills that complete the
        # missing slots still land.
        if fills:
            if _kind == "free_text" and not value_lead \
                    and len(_PUNCT.sub("", text)) > 24:
                record_gate("pending_len_gate")
            swallow_risk = (
                _kind == "free_text" and not value_lead
                and (self._pending_features(
                        text, strong_other, exclude=spec.name)
                     or len(_PUNCT.sub("", text)) > 24
                     or coverage <= 0.60))
            if not swallow_risk:
                return ContextOutcome(result=self._filled(
                    spec, prior_slots, fills, state, confidence,
                    slots_raw={**prior_raw, **fill_raw}))

        # Could not fill: re-ask a bounded number of times, then give up
        attempts = _safe_int(state.get("attempts")) + 1
        if attempts > self.max_clarify_attempts:
            return ContextOutcome(result=RecognitionResult(
                intent=None, confidence=0.0, action=Action.FALLBACK,
                source="state", next_state={},
                trace=[TraceStep("context", f"gave up collecting {awaiting}")],
                metadata={"abandoned_intent": spec.name},
            ))
        return ContextOutcome(result=build_result(
            spec=spec, confidence=confidence, action=Action.CLARIFY,
            candidates=[Candidate(spec.name, confidence, "state", "awaiting slot")],
            slots=prior_slots, slots_raw=prior_raw, missing=missing,
            question=slot_question(spec, missing), source="state",
            trace=[TraceStep("context", f"still awaiting {awaiting}, attempt {attempts}")],
            prior_state={**state, "attempts": attempts},
        ))

    @staticmethod
    def _entity_fills(state, missing) -> dict:
        entities = state.get("recent_entities") \
            if isinstance(state, dict) else None
        if not isinstance(entities, list):
            return {}
        synonyms = {
            "amount": ("amount", "money", "balance", "bill_amount",
                       "total", "price"),
            "order_id": ("order_id", "order", "order_no"),
            "item": ("item", "product", "goods", "gift"),
            "bill_type": ("bill_type", "bill", "utility"),
            "points": ("points", "point", "score"),
        }
        by_type = {}
        for entity in entities:
            if isinstance(entity, dict) and entity.get("type"):
                by_type[entity["type"]] = entity.get("value")
        fills = {}
        for name in missing:
            for alias in synonyms.get(name, (name,)):
                if alias in by_type and by_type[alias] not in (None, ""):
                    fills[name] = by_type[alias]
                    break
        return fills

    @staticmethod
    def _suspend_collecting(state, spec, slots, missing, confidence) -> dict:
        return {
            "kind": "collecting",
            "active_intent": spec.name,
            "slots": slots,
            "missing_slots": missing,
            "awaiting_slot": missing[0] if missing else None,
            "confidence": confidence,
            "attempts": _safe_int(state.get("attempts")),
            "turns": 0,
        }

    # ------------------------------------------- slot extraction helpers
    def _dedupe_extracted(self, spec, detailed, prior_slots):
        """Several slots of the same type extract the same span
        (check_in/check_out both find 明天）: keep one, preferring a
        slot already present in prior state, then required, then
        spec order. Also drop number/money extractions that are
        really a duration/quantity phrase when a free-text slot can
        take the whole phrase ("改成存三年" is term=三年， not
        amount=3)."""
        declared = {s.name: s for s in spec.slots}
        order = {s.name: i for i, s in enumerate(spec.slots)}
        has_free = any(s.free_text and s.type == "string"
                       for s in spec.slots)
        items = []
        for name, (value, raw, span) in detailed.items():
            slot = declared.get(name)
            if slot is None:
                continue
            if has_free and slot.type in ("number", "money") \
                    and isinstance(raw, str) \
                    and re.fullmatch(r"[一二三四五六七八九十两]+", raw):
                # Pure Chinese numeral: 三年/五天/一盒 are phrases for
                # the free-text slot, not an amount. 三千/五万 carry
                # a magnitude unit and stay amounts.
                continue
            items.append((name, value, raw, span))
        by_span: dict[tuple, list] = {}
        for item in items:
            by_span.setdefault(item[3], []).append(item)
        kept = {}
        for span, group in by_span.items():
            if len(group) == 1:
                kept[group[0][0]] = group[0][1:]
                continue
            def rank(item):
                name = item[0]
                slot = declared[name]
                return (name not in prior_slots, not slot.required,
                        order[name])
            best = min(group, key=rank)
            kept[best[0]] = best[1:]
        return kept  # name -> (value, raw, span)

    @staticmethod
    def _residual(text: str, spans: list[tuple[int, int]]) -> str:
        chars = list(text)
        for start, end in spans:
            for i in range(max(start, 0), min(end, len(chars))):
                chars[i] = " "
        residual = _PUNCT.sub("", "".join(chars))
        for filler in _FILLER:
            residual = residual.replace(filler, "")
        return residual

    # Segment that is only a slot label ("手机" next to a masked
    # phone number) is not a value for the next free slot.
    _LABEL_ONLY = frozenset({
        "手机", "电话", "手机号", "工号", "车牌", "车牌号", "抬头",
        "工单号", "订单号", "单号", "姓名", "名字", "地址", "时间",
        "日期", "金额", "部门", "位置", "地点",
    })

    @staticmethod
    def _clean_residual_value(segment: str) -> str:
        value = segment.strip(" ，,。；;、")
        if value in ContextHandler._LABEL_ONLY:
            return ""
        value = re.sub(r"^(叫|名字是|我是|姓名是|他叫|她叫)", "", value)
        if value in ("找我的", "找我", "找本人"):
            return "我"
        if value in ("那个", "这个", "一下", "那个吧", "这个吧",
                     "就那个", "就这个"):
            return ""
        value = _RESIDUAL_LEAD.sub("", value)
        value = _RESIDUAL_TAIL.sub("", value)
        value = _VALUE_SUFFIX.sub("", value).strip(" ，,。；;、")
        # Leading measure word left by a quantity extraction
        # ("一盒氯雷他定" -> quantity span covers 一， residual 盒氯雷他定）.
        value = re.sub(r"^[盒个张份台条本次件](?=[\u4e00-\u9fff]{2,})", "", value)
        return value.strip()

    def _mixed_fills(self, spec, prior_slots, missing, text):
        """Fill missing slots from one reply that mixes structured
        values with free text. Returns (fills, fills_raw); empty when
        the reply does not look like a slot answer at all (the caller
        then tries whole-reply fills / re-asks).

        Acceptance guards (audit #4): a structured value embedded in
        a new command ("查一下123456号航班") must not fill the slot --
        when structured extraction completes every missing slot, the
        residual must not be command-like; when it only partially
        fills, the residual must be short or become a free-text
        value."""
        detailed = extract_slots_detailed(spec, text, self._now())
        extracted = self._dedupe_extracted(spec, detailed, prior_slots)
        structured = {
            name: value for name, (value, _r, _s) in extracted.items()
            if name in missing and name not in prior_slots
        }
        structured = validate_slots(spec, structured)
        spans = [extracted[n][2] for n in structured if n in extracted]
        # Spans of optional structured values also leave the residual
        # ("牛肉面，微辣" / "小龙坎，明晚六点半四个人").
        optional_spans = [
            span for name, (_v, _r, span) in extracted.items()
            if name not in structured and name not in prior_slots
        ]
        remaining = [n for n in missing if n not in structured]
        declared = {s.name: s for s in spec.slots}
        fills = dict(structured)
        fill_raw = {
            n: extracted[n][1] for n in structured
            if n in extracted and extracted[n][1] != structured[n]
        }

        if remaining:
            # Temporal string slots ("time" HH:MM) from a mixed
            # reply ("明天7点闹钟"): typed extraction, formatted
            # to the slot's pattern.
            for name in list(remaining):
                slot = declared[name]
                if slot.type == "string" and name in (
                        "time", "datetime", "date", "start_time",
                        "remind_time", "remind_at", "start_at"):
                    found = extract_typed(
                        "datetime", text, self._now())
                    value = found[0] if found else None
                    if value:
                        if slot.pattern and ":" in slot.pattern:
                            value = str(value)[-5:]
                        fills[name] = value
                        remaining.remove(name)
            free_remaining = [
                n for n in remaining
                if declared[n].free_text and declared[n].type == "string"
            ]
            # Residual assignment only makes sense alongside a
            # structured value, or for several free slots at once
            # (labelled/route segments). A lone free-text reply is
            # the whole-reply fill below, which strips value
            # prefixes properly ("就听周杰伦的晴天").
            if free_remaining and (structured or optional_spans
                                   or len(free_remaining) > 1):
                residual_fills = self._residual_fills(
                    spec, free_remaining, text, spans + optional_spans)
                fills.update(residual_fills)
                remaining = [n for n in remaining if n not in fills]
            # Enum remaining: a choice synonym is not guessed; the
            # structured extraction already checked exact choices.

        if not fills:
            return {}, {}
        # Optional structured values extracted from the same reply
        # ride along ("北京明天的" -> city + date).
        optional_fills = validate_slots(spec, {
            name: value for name, (value, _r, _s) in extracted.items()
            if name not in missing and name not in prior_slots
            and name not in fills
        })
        residual = self._residual(text, spans + optional_spans)
        if not remaining:
            # Complete: accept unless the leftover reads as a command
            # the value was embedded in (hijack guard).
            # Hijack guard applies to pattern/ID slots embedded in a
            # command ("查一下123456号航班"); a typed value with a
            # verb around it ("沪深300基金买5000") is normal phrasing.
            pattern_fill = any(
                declared[n].pattern and declared[n].type == "string"
                for n in structured)
            if structured and pattern_fill \
                    and len(fills) == len(structured) \
                    and not self._value_dominates(
                        text, {n: (extracted[n][0], extracted[n][2])
                               for n in structured if n in extracted}, structured) \
                    and self._command_like_residual(residual):
                return {}, {}
            return validate_slots(
                spec, {**optional_fills, **fills}), fill_raw
        # Partial fill: accept when the reply is value-shaped --
        # structured value dominates, or a free-text residual was
        # claimed, or the leftover is short.
        if structured and (self._value_dominates(
                text, {n: (extracted[n][0], extracted[n][2])
                       for n in structured if n in extracted}, structured)
                or len(residual) <= 6
                or any(n not in structured for n in fills)):
            return validate_slots(
                spec, {**optional_fills, **fills}), fill_raw
        if any(n not in structured for n in fills):
            return validate_slots(
                spec, {**optional_fills, **fills}), fill_raw
        return {}, {}

    @staticmethod
    def _command_like_residual(residual: str) -> bool:
        if len(residual) <= 2:
            return False
        return bool(re.search(
            r"(查|订|退|放|打开|关掉|调|发|提醒|取消|改|换|搜|转|打|"
            r"听|看|买|卖|交|办|预约|申请|删除|分享|挂|航班|机票|酒店)",
            residual))

    def _residual_fills(self, spec, free_remaining, text, spans):
        """Assign residual text to free-text missing slots.

        One slot: the cleaned residual ("客厅26度" -> 客厅，
        "明天去上海的" -> 上海 via the 到 rule, "转5000给张三" ->
        张三）. Several slots: labelled segments first
        ("主题是项目延期说明"), then segment order
        ("给张三，主题是…"), then 从X到Y / X到Y route splitting
        ("广州到西安" -> from/to)."""
        declared = {s.name: s for s in spec.slots}
        # Blank out structured spans, keep segment structure.
        chars = list(text)
        for start, end in spans:
            for i in range(max(start, 0), min(end, len(chars))):
                chars[i] = " "
        blanked = "".join(chars)
        segments = [s.strip() for s in re.split(r"[，,；;、]", blanked)]
        segments = [s for s in segments if _PUNCT.sub("", s)]
        fills: dict[str, Any] = {}

        # Route splitting: 从春熙路到成都东站 / 广州到西安 / 北京到上海.
        joined = "".join(segments)
        route = re.match(r"^(?:从)?(.+?)到(.+)$", joined)
        if route and len(free_remaining) >= 1:
            left = self._clean_residual_value(route.group(1))
            right = self._clean_residual_value(route.group(2))
            from_like = [n for n in free_remaining if n.startswith(
                ("from", "origin", "pickup", "start", "departure"))]
            to_like = [n for n in free_remaining if n.startswith(
                ("to", "destination", "dropoff", "end", "arrival", "dest"))]
            if from_like and to_like and left and right:
                return {from_like[0]: left, to_like[0]: right}
            if to_like and right and len(free_remaining) == 1:
                fills[to_like[0]] = right
                # The origin half fills a declared from_* slot too,
                # even when optional ("明天北京到上海").
                for slot in spec.slots:
                    if slot.name.startswith(("from", "origin", "departure")) \
                            and left:
                        fills[slot.name] = left
                        break
                return fills

        if len(free_remaining) == 1:
            # First segment that is not pure filler/verb.
            for segment in segments:
                value = self._clean_residual_value(segment)
                # Labelled value for this slot: 主题是X / 收件人：X
                label = re.match(r"^[^：:是]{1,6}[：:是](.+)$", segment)
                slot = declared[free_remaining[0]]
                if label and slot.description and \
                        segment.split("是")[0].split("：")[0] in slot.description:
                    value = self._clean_residual_value(label.group(1))
                if value and len(value) <= 40:
                    return {free_remaining[0]: value}
            return {}

        # Several free slots: labelled segments, then order.
        unassigned = list(free_remaining)
        leftover_segments = []
        for segment in segments:
            label = re.match(r"^([^：:是]{1,6})[：:是](.+)$", segment)
            matched = None
            if label:
                for name in unassigned:
                    desc = declared[name].description or ""
                    if label.group(1) in desc or desc.startswith(label.group(1)):
                        matched = name
                        break
            if matched:
                value = self._clean_residual_value(label.group(2))
                if value:
                    fills[matched] = value
                    unassigned.remove(matched)
                    continue
            leftover_segments.append(segment)
        for segment, name in zip(leftover_segments, unassigned):
            value = self._clean_residual_value(segment)
            if value and len(value) <= 40:
                fills[name] = value
        return fills

    def _extract_change_fills(self, spec, prior_slots, text):
        """Changed slot values from a change-of-mind reply. Extracts
        from the segment after the last change marker so old values
        mentioned in the negation clause ("不去机场了，改去火车站")
        do not overwrite; falls back to the whole reply when the
        segment yields nothing ("先发 staging 验证")."""
        segment = _change_segment(text)
        candidates = [segment] if segment else []
        candidates.append(text)
        declared = {s.name: s for s in spec.slots}
        for source in candidates:
            if not source:
                continue
            detailed = extract_slots_detailed(spec, source, self._now())
            extracted = self._dedupe_extracted(spec, detailed, prior_slots)
            fills = {}
            spans = []
            for name, (value, _raw, span) in extracted.items():
                if prior_slots.get(name) == value:
                    continue
                # Optional slots only change when already present;
                # a stray typed value must not invent optional slots.
                if not declared[name].required and name not in prior_slots:
                    continue
                fills[name] = value
                spans.append(span)
            fills = validate_slots(spec, fills)
            # Residual free-text change ("换成牛肉面" / "改去火车站" /
            # "改成一盒氯雷他定"): first clause of the segment only,
            # so a reason tail ("改成病假吧，我感冒了") is not a value.
            free_candidates = [
                s.name for s in spec.slots
                if s.free_text and s.type == "string"
                and s.name not in fills
                and (s.required or s.name in prior_slots)
            ]
            if free_candidates and segment:
                first_clause = re.split(r"[，,；;]", segment)[0]
                clause_spans = [
                    (s, e) for (s, e) in spans if e <= len(first_clause)]
                residual = self._residual_fills(
                    spec, free_candidates[:1], first_clause, clause_spans)
                for name, value in residual.items():
                    # "还是留着吧" is a denial, not a new dish.
                    if value.startswith(("留着", "保留", "算了", "不用",
                                         "不要", "没事")):
                        continue
                    if prior_slots.get(name) != value and value:
                        fills[name] = value
            if fills:
                fill_raw = {
                    n: extracted[n][1] for n in fills
                    if n in extracted and extracted[n][1] != fills[n]
                }
                return validate_slots(spec, fills), fill_raw
        return {}, {}

    @staticmethod
    def _value_dominates(text, extracted, new_fills) -> bool:
        """True if, after removing the matched values and filler words,
        little command-like content remains in the reply."""
        chars = list(text)
        for name in new_fills:
            if name not in extracted:
                # Default-filled slot (validate_slots): no span in
                # the reply, nothing to blank out.
                continue
            _value, (start, end) = extracted[name]
            for i in range(start, min(end, len(chars))):
                chars[i] = " "
        residual = _PUNCT.sub("", "".join(chars))
        for filler in _FILLER:
            residual = residual.replace(filler, "")
        if len(residual) <= 2:
            return True
        compact = _PUNCT.sub("", text)
        return len(residual) <= 0.35 * max(len(compact), 1)

    # ------------------------------------------------------------ fill
    def _filled(self, spec, prior, new_fills, state, confidence,
                slots_raw=None) -> RecognitionResult:
        # A fill landing on an already-filled slot while another
        # required slot is still missing is usually the missing
        # slot's value mis-assigned ("改到上海市…100号" -> order_id
        # while new_address is missing): remap it to the unique
        # missing free-text slot instead of overwriting the prior.
        missing_before = missing_required(spec, prior)
        declared = {s.name: s for s in spec.slots}
        new_fills = dict(new_fills)
        for name in list(new_fills):
            slot = declared.get(name)
            pattern_mismatch = bool(
                slot is not None and slot.pattern
                and isinstance(new_fills[name], str)
                and not re.search(slot.pattern, new_fills[name]))
            if ((name in prior and prior[name] != new_fills[name])
                    or pattern_mismatch) and missing_before:
                targets = [n for n in missing_before
                           if declared[n].free_text
                           and declared[n].type == "string"
                           and n not in new_fills]
                if len(targets) == 1:
                    new_fills[targets[0]] = new_fills.pop(name)
        slots = {**prior, **new_fills}
        return self._decide_filled(
            spec, slots, confidence, state,
            detail=f"filled {list(new_fills)} for {spec.name}",
            slots_raw=slots_raw, explicit=True,
        )

    def _decide_filled(self, spec, slots, confidence, state, detail,
                       slots_raw=None, explicit=False, text=""):
        """A completed (or disambiguated / changed / switched) flow
        re-enters the policy with its originating confidence (audit
        #3) -- never unconditional execute. High-risk intents confirm
        per policy.needs_confirm (default: always), on every path.

        Explicit-answer re-evaluation (v0.4.1): when the user
        explicitly answered the clarify question / filled the
        missing slot and the slots are now complete, confidence is
        re-estimated from that confirmation + completeness instead
        of inheriting the fuzzy first turn's low score (which used
        to re-clarify "你是想 X 吗" after everything was filled).
        High-risk confirm is unaffected: needs_confirm still gates
        every execute."""
        missing = missing_required(spec, slots)
        # Pattern-mismatched fill while a free slot is missing is
        # that slot's value mis-assigned ("改到上海市…100号" landed
        # in order_id, new_address missing): remap it.
        if missing:
            declared = {s.name: s for s in spec.slots}
            slots = dict(slots)
            for name in list(slots):
                slot = declared.get(name)
                if slot is not None and isinstance(slots[name], str) \
                        and ((slot.pattern and not re.search(
                            slot.pattern, slots[name]))
                             or (name.endswith("_id")
                                 and len(slots[name]) > 6
                                 and re.search(r"[\u4e00-\u9fff]",
                                               slots[name]))):
                    targets = [n for n in missing
                               if declared[n].free_text
                               and declared[n].type == "string"
                               and n not in slots]
                    if len(targets) == 1:
                        slots[targets[0]] = slots.pop(name)
                        missing = missing_required(spec, slots)
        # ID-by-title resolution: a filled title/name/keyword slot
        # locates the object for the host; a missing *_id pattern
        # slot must not block the flow ("删掉项目方案文档").
        if missing and any(slots.get(k) for k in
                           ("title", "name", "keyword")):
            missing = [n for n in missing
                       if not n.endswith("_id")]
        if missing and isinstance(state, dict):
            # Unified bounded inheritance pool (v0.4.1), read order:
            # this turn's extraction (already in slots) > pending
            # filled slots (already in slots) > compound-shared
            # (queue layer) > recent_entities. Same-active-intent
            # last_slots join above entities; a topic switch never
            # inherits another intent's flow slots here.
            inherited = {}
            if state.get("last_intent") == spec.name and isinstance(
                    state.get("last_slots"), dict):
                inherited.update({
                    n: state["last_slots"][n] for n in missing
                    if n in state["last_slots"]})
            for name, value in self._entity_fills(state, missing).items():
                inherited.setdefault(name, value)
            # Values stated in the flow's origin utterance
            # ("订单CD789012帮我改地址" -> order_id) fill missing
            # slots the answer did not restate.
            origin_text = " ".join(filter(None, [
                text, state.get("origin_text") or state.get(
                    "clarify_origin_text") or ""]))
            if origin_text:
                for n, (v, _r, _s) in extract_slots_detailed(
                        spec, origin_text, self._now()).items():
                    if n in missing:
                        inherited.setdefault(n, v)
            if inherited:
                merged, _raw = self._clean(
                    spec, {**inherited, **slots})
                if any(n in merged for n in inherited):
                    slots = merged
                    missing = missing_required(spec, slots)
        if explicit and not missing:
            # A slot fill that leaves declared optional slots empty
            # may still be an incomplete request the gold policy
            # clarifies on ("给张三发封邮件" no content): only
            # disambiguation answers, or fills completing every
            # declared slot, earn the re-evaluation bump.
            optional_unfilled = [
                s.name for s in spec.slots
                if not s.blocking and s.name not in slots
                and s.default is None]
            if explicit == "disambiguated" or not optional_unfilled:
                confidence = max(confidence, 0.88)
        candidates = [Candidate(spec.name, confidence, "state", detail)]
        if missing:
            action, question = Action.CLARIFY, slot_question(spec, missing)
            clarify_candidates = None
        else:
            action, question, _ = self.policy.decide(candidates, spec, [])
            if action == Action.EXECUTE and \
                    self.policy.needs_confirm(spec, confidence):
                action = Action.CONFIRM
                question = f"确认要执行「{spec.label}」吗?"
            clarify_candidates = (
                [{"intent": spec.name, "confidence": confidence, "slots": slots}]
                if action == Action.CLARIFY else None
            )
        return build_result(
            spec=spec, confidence=confidence, action=action,
            candidates=candidates, slots=slots, slots_raw=slots_raw,
            missing=missing, question=question, source="state",
            trace=[TraceStep("context", detail)],
            prior_state={**state, "attempts": 0},
            clarify_candidates=clarify_candidates,
            clarify_text=(state.get("origin_text")
                          if isinstance(state, dict) else "") or "",
        )

    @staticmethod
    def _cancelled(intent: str) -> RecognitionResult:
        # intent=None + metadata.cancelled_intent is the established
        # contract: nothing executes, state is cleaned, and the
        # caller learns what was cancelled from metadata. (Some
        # validation scripts label the cancelled turn with the prior
        # intent instead; see docs/VALIDATION-8-SCENARIOS.md.)
        return RecognitionResult(
            intent=None, confidence=0.95, action=Action.FALLBACK,
            source="state", next_state={},
            intents=[SubIntentResult(
                id="main", intent=None, confidence=0.95,
                action=Action.FALLBACK)],
            trace=[TraceStep("context", f"cancelled {intent}")],
            metadata={"cancelled_intent": intent},
        )
