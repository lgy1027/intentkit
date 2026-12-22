"""Chinese control-language helpers: single source of truth.

Keeps only deterministic, domain-independent control phrases:
- Clause-scoped negation (``is_negated_before``)
- Explicit confirm / reject / cancel classification (``classify_confirm_reply``)
- Retrieval-only query denoising (``clean_query``)

Control-plane checks always read raw user text; ``clean_query`` is
strictly for vector/lexical matching input.
"""
from __future__ import annotations

import re
from typing import Optional

PSEUDO_NEGATION_WORDS = (
    "不错", "不过", "不但", "不光", "不止", "不仅", "不管", "不论",
    "不然", "不如", "不妨", "不禁", "不由", "不愧", "不免", "不至于",
    "没关系", "没事", "没错", "没问题", "没什么", "没准",
)

SEMANTIC_NEGATION_RE = re.compile(
    r"(不要|不想|不用|不许|不准|别再|别|勿|禁止|不|没)")
CONTROL_STOP_RE = re.compile(r"(取消|撤销|停止)")
_CLAUSE_SPLIT = re.compile(r"[，。；;！？!?、\n]")

CONTROL_CANCEL_PHRASES = frozenset({
    "算了", "算了吧", "取消", "不用了", "不要了", "没事了", "不听了", "不查了", "不办了",
})

_EXPLICIT_CONFIRM_WORDS = frozenset({
    "确认", "确定", "是的", "对", "对的", "好啊", "好的", "可以", "行",
    "嗯", "恩", "没问题", "同意", "执行", "继续", "就这个", "yes", "ok", "okay", "confirm",
})
_EXPLICIT_REJECT_WORDS = frozenset({
    "不", "不要", "不用", "不行", "不对", "不是", "拒绝", "别", "停止", "no", "cancel",
})
_INTERROGATIVE_RE = re.compile(r"([吗呢么？?]|是不是|行不行|好不好|可不可以)")
_NEGATIVE_CONFIRM_RE = re.compile(r"(不要|别|不|勿)\s*(确认|执行|继续|提交)")
_STRIP_PUNCT = " \t\r\n，,。！？!?~～·…:：;；"


def is_negated_before(text: str, match_start: int) -> bool:
    """True if a negation/control-stop marker precedes ``match_start`` in the same clause."""
    clause_start = 0
    for m in _CLAUSE_SPLIT.finditer(text, 0, match_start):
        clause_start = m.end()
    prefix = text[clause_start:match_start][-8:]
    for word in PSEUDO_NEGATION_WORDS:
        prefix = prefix.replace(word, "")
    return bool(SEMANTIC_NEGATION_RE.search(prefix) or CONTROL_STOP_RE.search(prefix))


def is_cancel(text: str) -> bool:
    """True when the whole reply is a pure cancellation phrase."""
    cleaned = (text or "").strip().strip(_STRIP_PUNCT).lower()
    return cleaned in CONTROL_CANCEL_PHRASES


def classify_confirm_reply(text: str, *, strict: bool = True) -> Optional[str]:
    """Classify a reply to a confirmation prompt: 'confirm' | 'reject' | 'cancel' | None.

    When ``strict=True`` (used for high-risk confirmations), interrogatives
    ('确认吗？') and bare single-char '好' are rejected so accidental taps do
    not execute irreversible actions.
    """
    raw = (text or "").strip()
    if not raw:
        return None
    if is_cancel(raw) or (len(raw) <= 8 and raw.strip(_STRIP_PUNCT).endswith(("算了", "不要了", "不用了"))):
        return "cancel"
    if _NEGATIVE_CONFIRM_RE.search(raw):
        return "reject"
    if _INTERROGATIVE_RE.search(raw):
        return None
    if CONTROL_STOP_RE.search(raw):
        return "reject"
    norm = raw.strip(_STRIP_PUNCT).lower()
    if norm in _EXPLICIT_REJECT_WORDS:
        return "reject"
    if strict and norm == "好":
        return None
    if norm in _EXPLICIT_CONFIRM_WORDS or any(
        norm.startswith(w) and len(norm) <= len(w) + 4
        for w in ("确认", "确定", "好的确认", "是的")
    ):
        return "confirm"
    if not strict and norm == "好":
        return "confirm"
    return None


_QUERY_PREFIXES = (
    "你好呀", "你好啊", "您好", "你好", "请问一下", "请问下", "请问",
    "麻烦帮我看看", "麻烦帮我看一下", "麻烦你帮我", "麻烦帮我", "麻烦你", "麻烦",
    "帮我看看", "帮我看一下", "帮我查一下", "帮我查查", "帮我",
    "我想问一下", "我想问下", "问一下", "那个", "就是",
)
_QUERY_SUFFIXES = (
    "谢谢你", "谢谢", "麻烦了", "可以吗", "行吗", "好吗",
    "好不好", "行不行", "吧", "啊", "呀", "呢", "哦", "哈",
)
_AFFIX_SEP = " ，,。！？!?、~～·…:：;；"


def clean_query(text: str) -> str:
    """Strip colloquial affixes for vector/lexical retrieval only."""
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
