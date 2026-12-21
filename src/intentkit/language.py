"""Chinese control-language definitions: single source of truth.

Three different jobs used to each keep their own copy of these
word lists (rule recognizer, residual probe, context layer) and
the copies drifted (one negation table contained 取消, the other
did not). Everything language-shaped that more than one layer
needs lives here, split by *job* so the categories cannot be
conflated again:

- **Semantic negation** （不要/别/不是...): negates the action
  that follows it inside a clause. Used to stop a keyword hit
  inside a negated clause from fast-pathing ("我不要退款").
- **Control stop words** （取消/算了/不办了...): the user is
  aborting the pending flow itself. These are conversation
  control, not semantics -- but a control verb in front of an
  object ("取消退款") still negates that object's intent, so
  the before-match check below consults both lists while
  keeping them separately named.
- **Control escape phrases**: domain-independent lead-ins that
  signal "not a plain slot value" while a flow is pending
  （算了/换一个/另外/先帮我...). Deliberately NO business verbs
  （挂号/开票/冻结...): whether a reply is a new command is
  decided by probing the taxonomy itself, not by a framework
  verb table that goes blind outside the validation domains.
  Hosts may inject their own tuple (ContextHandler
  ``escape_phrases=``).
- **Query denoising** (``clean_query``): colloquial affixes
  stripped ONLY for vector/lexical matching input. Control
  decisions (confirm gate, consult gate, reference/escape
  detection) must always read the raw text: denoising strips
  exactly the interrogative/reference markers those gates
  look for （可以吗/那个）, so feeding them cleaned text would
  silently bypass them.
"""
from __future__ import annotations

import re
from typing import Optional

# Words containing 不/没 that are not negations; stripped before
# checking so "不错/没问题" never negates what follows.
PSEUDO_NEGATION_WORDS = (
    "不错", "不过", "不但", "不光", "不止", "不仅", "不管", "不论",
    "不然", "不如", "不妨", "不禁", "不由", "不愧", "不免", "不至于",
    "没关系", "没事", "没错", "没问题", "没什么", "没准",
)

# Semantic negation markers (negate the following action).
SEMANTIC_NEGATION_RE = re.compile(
    r"(不要|不想|不用|不许|不准|别再|别|勿|禁止|不|没)")

# Control stop verbs that take an object: abort the named
# thing. Kept apart from semantic negation -- 取消 is an
# instruction to stop, not a truth-value flip -- but consulted
# by the before-match check because "取消退款" must not claim
# 退款. Pure flow-abort phrases （算了/不办了） are deliberately
# absent: "算了发消息吧" abandons the old flow and STARTS
# 发消息， it does not negate it.
CONTROL_STOP_RE = re.compile(r"(取消|撤销|停止)")

_CLAUSE_SPLIT = re.compile(r"[，。；;！？!?、\n]")


def is_negated_before(text: str, match_start: int) -> bool:
    """True if a negation/control-stop marker appears shortly
    before the match, within the same clause (so "不是要退款，
    是查订单" negates 退款 but not 订单）. The single definition
    shared by the rule recognizer and the residual probe."""
    clause_start = 0
    for m in _CLAUSE_SPLIT.finditer(text, 0, match_start):
        clause_start = m.end()
    prefix = text[clause_start:match_start][-8:]
    for word in PSEUDO_NEGATION_WORDS:
        prefix = prefix.replace(word, "")
    return bool(SEMANTIC_NEGATION_RE.search(prefix)
                or CONTROL_STOP_RE.search(prefix))


# Whole-reply cancel phrases (control plane): a reply that IS one
# of these (modulo punctuation/trailing particles) cancels the
# pending flow. Substring matching is deliberately not used by
# the caller, so a song called 《算了》 stays a value.
CONTROL_CANCEL_PHRASES = (
    "算了", "取消", "不用了", "不要了", "没事了", "不听了", "不查了",
    "不办了")

# Strong-cancel pattern: preempts heuristic slot filling entirely
# and goes to adjudication / conservative cancel (blind d03:
# 算了别登记了，他改期了 was swallowed as a visitor_name fill).
STRONG_CANCEL_RE = re.compile(
    r"(算了|不用[^，。；;]{0,6}了|别[^，。；;]{0,8}了|取消|"
    r"不要了|不用了|先别|别再)")

# Negation/cancel lead-ins that may precede a change or a new
# command ("算了换成牛肉面" / "别重启了，先看日志"). Position-
# anchored control shape, built from the two lists above plus
# the 先别/先不 lead forms.
NEGATION_LEAD_RE = re.compile(
    r"^\s*(等一下|等等|等下|先等一下|先等等)?[，,]?\s*"
    r"(算了|先别|别|先不|不用了|不要了|不用|不要|不[^，。；;]{1,6}了|"
    r"取消吧|取消|先停下|停下)")

# Domain-independent escape / request lead-ins: while collecting
# slots, a reply carrying one of these is not a plain value.
# 15 phrases, no business verbs -- new-command recognition is
# the taxonomy probe's job (ContextHandler._new_action_signal).
CONTROL_ESCAPE_PHRASES = (
    "算了", "取消", "不用了", "不要了", "没事了", "换一个",
    "先帮我", "帮我", "我想", "我要", "另外", "先别",
    "停一下", "等一下", "顺便",
)

# Pure negation command (2026-12-21): the whole utterance only
# negates an action ("不用调音量啦，现在的声音听着刚刚好") and
# carries no replacement command. The negation suppresses the
# negated intent in the rule layer, but a sibling intent sharing
# the noun （查音量状态） could still score on the clean tail and
# execute -- the engine's fallthrough guard uses this shape check
# to land such turns on unknown instead. A replacement/alternative
# marker anywhere after the negation ("不用A，改成B" / "别重启了，
# 先看日志" / "不是退款，是查订单") disqualifies: that is a real
# new command and must recognize normally. Idioms where the
# negation word is not negating an action （别忘了/不用谢/不要紧）
# are excluded up front.
_PURE_NEGATION_RE = re.compile(
    r"^\s*(我|你|请|麻烦你|麻烦)?\s*"
    r"(不用|不要|无需|无须|不许|不准|别再|别|禁止|勿)"
    r"(?P<rest>.+)$")
_NEGATION_IDIOM_RE = re.compile(
    r"^\s*(我|你|请|麻烦你|麻烦)?\s*"
    r"(别忘了|别忘记|别担心|别客气|不用谢|不要紧|别紧张|别着急)")
_ALTERNATIVE_MARKER_RE = re.compile(
    r"(改成|换成|换一个|而是|[，,]是|帮我|我要|我想|给我|"
    r"先(看|查|听|放|播|开|关|调|发|订|买|处理|确认))")


def pure_negation_span(text: str) -> Optional[str]:
    """The negated clause of a pure negation command, or None.

    Returns the text after the negation marker up to the first
    clause boundary (where the negated action's keywords live),
    so callers can check whether some *other* intent was the one
    being negated. None when the utterance is not a pure negation
    command or carries a replacement command."""
    text = (text or "").strip()
    if not text or _NEGATION_IDIOM_RE.match(text):
        return None
    match = _PURE_NEGATION_RE.match(text)
    if not match:
        return None
    rest = match.group("rest")
    if _ALTERNATIVE_MARKER_RE.search(rest):
        return None
    return _CLAUSE_SPLIT.split(rest, maxsplit=1)[0]


# Request lead-ins, the subset of the escape phrases that ask
# for something new rather than aborting/switching topic.
# Strong-cancel handling counts these as a following command
# while ignoring the abort words themselves.
REQUEST_LEAD_PHRASES = ("先帮我", "帮我", "我想", "我要")

# ------------------------------------------------------ query denoising
# Colloquial filler stripped before embedding/SetFit encoding
# ONLY (see module docstring: never feed cleaned text to a
# control decision). Greetings / politeness shells carry no
# intent signal and pull the query vector toward generic seeds.
# Only affixes are stripped, iteratively, and only while a real
# remainder stays.
_QUERY_PREFIXES = (
    "你好你好", "您好您好", "你好呀", "你好啊", "您好", "你好",
    "请问一下", "请问下", "请问", "麻烦帮我看看", "麻烦帮我看一下", "麻烦你帮我", "麻烦帮我",
    "麻烦你", "麻烦", "帮我看看", "帮我看一下", "帮我查一下",
    "帮我查查", "帮我", "我想问一下", "我想问下", "问一下",
    "那个", "就是", "嗯", "啊", "诶", "哎",
)
_QUERY_SUFFIXES = (
    "谢谢你", "谢谢", "麻烦了", "可以吗", "行吗", "好吗",
    "好不好", "行不行", "吧", "啊", "呀", "呢", "哦", "哈",
)
_AFFIX_SEP = " ，,。！？!?、~～·…:：;；"


def clean_query(text: str) -> str:
    """Strip colloquial prefix/suffix filler for vector/lexical
    matching input. Returns the original text when stripping
    would leave fewer than 2 meaningful characters.

    Matching input only: control-plane decisions (confirm /
    consult / reference / escape) must read the raw text."""
    cleaned = (text or "").strip()
    changed = True
    while changed and len(cleaned) > 2:
        changed = False
        for prefix in _QUERY_PREFIXES:
            if cleaned.startswith(prefix):
                rest = cleaned[len(prefix):].strip(_AFFIX_SEP)
                if len(rest) >= 2:
                    cleaned, changed = rest, True
                break
        if changed:
            continue
        for suffix in _QUERY_SUFFIXES:
            if cleaned.endswith(suffix):
                rest = cleaned[:-len(suffix)].strip(_AFFIX_SEP)
                if len(rest) >= 2:
                    cleaned, changed = rest, True
                break
    return cleaned or (text or "")
