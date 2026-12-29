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

# Mask only the internal negator of an A-not-A question. Keep offsets
# stable so nearby genuine negation still applies to the right mention.
_POLAR_QUESTION = re.compile(r"有没有|能不能|可不可以|是不是")


def _question_scope(prefix: str) -> str:
    return _POLAR_QUESTION.sub(lambda m: "·" * len(m[0]), prefix)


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
# Negation/reject markers anywhere in a confirm reply veto a
# confirm reading, whatever the word order: "确定不要" /
# "确认错了" / "是的不要" start with a confirm word but mean
# no. Scanned before the confirm-prefix match (P0: high-risk
# confirm must never execute on a negated reply).
_REJECT_MARKER_RE = re.compile(r"(不要|不用|(?<!特)(?<!分)别|错了|不对|不是|不行|拒绝)")
_STRIP_PUNCT = " \t\r\n，,。！？!?~～·…:：;；"


def is_negated_before(text: str, match_start: int, *, tight: bool = False) -> bool:
    """True if a negation/control-stop marker precedes ``match_start`` in the same clause.

    ``tight`` is for slot mentions: only a semantic negation ending
    within two characters of the mention binds it ("不要去北京",
    "不要查AB123"). Control-stop verbs （取消/撤销/停止） are the
    action itself, not a negation of their object ("取消订单AB123"
    must still bind order_id), and a distant negation belongs to
    another phrase ("不想要了帮我退掉CD998877", "不对不对是去深圳").
    """
    clause_start = 0
    for m in _CLAUSE_SPLIT.finditer(text, 0, match_start):
        clause_start = m.end()
    prefix = _question_scope(text[clause_start:match_start])[-8:]
    for word in PSEUDO_NEGATION_WORDS:
        prefix = prefix.replace(word, "")
    if tight:
        return any(
            len(prefix) - m.end() <= 2
            for m in SEMANTIC_NEGATION_RE.finditer(prefix)
        )
    return bool(SEMANTIC_NEGATION_RE.search(prefix) or CONTROL_STOP_RE.search(prefix))


# Unified negation scope: one mechanism for
# every slot type. A negation governs coordinated mentions in its
# clause ("不要明天和后天" negates both dates, not just enum
# choices) until a reassertion marker re-opens it
# ("不要经济舱要商务舱", "不是明天是后天"). A reassertion that
# itself sits right after the negation is part of the negated
# phrase, not a re-opening ("不要换成商务舱", "不是要再加两个人"
# stay negated).
_NEG_SCOPE_RE = re.compile(
    r"(不要|不想|不用|不许|不准|别再|别|勿|禁止|不是|不|没)")
_REASSERT_RE = re.compile(
    r"(改成|换成|改为|换到|纠正|更正|就要|要|选|是)")
_REPLACE_MARKERS = ("改成", "换成", "改为", "换到")
_NEGATED_MARKER_RE = re.compile(
    r"(不要|不想|不用|别再|别|勿|禁止|不是|不|没)\s*$")


def _negation_matches(prefix: str):
    """Real negation matches in a clause prefix, skipping pseudo
    negations （不错/没问题） and 别 inside 特别/分别."""
    for m in _NEG_SCOPE_RE.finditer(prefix):
        rest = prefix[m.start():]
        if any(rest.startswith(w) for w in PSEUDO_NEGATION_WORDS):
            continue
        if m.group(0) == "别" and m.start() > 0 \
                and prefix[m.start() - 1] in "特分":
            continue
        yield m


def replacement_marker_negated(text: str, marker_start: int) -> bool:
    """True when a 改成/换成 marker is itself negated
    ("不要改成5个人"): the replacement must not trigger."""
    return bool(_NEGATED_MARKER_RE.search(text[max(0, marker_start - 4):marker_start]))


def negation_scopes_mention(
    text: str, idx: int, *, wide: bool = False
) -> bool:
    """True if the mention at ``idx`` is under negation scope.

    ``wide`` is for boolean switch words ("不要把灯打开" negates
    打开 across the object phrase); slot mentions use tight
    proximity plus coordinated scope. Control-stop verbs
    （取消/撤销） are the action, not a negation of their object.
    """
    text = text or ""
    # Replacement target right after a marker is asserted, unless
    # the marker itself is negated.
    for marker in _REPLACE_MARKERS:
        if text[max(0, idx - len(marker)):idx] == marker:
            return replacement_marker_negated(text, idx - len(marker))
    clause_start = 0
    for m in _CLAUSE_SPLIT.finditer(text, 0, idx):
        clause_start = m.end()
    prefix = _question_scope(text[clause_start:idx])
    negs = list(_negation_matches(prefix))
    if negs:
        between = prefix[negs[-1].end():]
        # Valid reassertion: a marker after at least the first
        # coordinated item ("不要经济舱要商务舱"). A marker at
        # position 0 belongs to the negated phrase itself.
        for rm in _REASSERT_RE.finditer(between):
            if rm.start() > 0:
                return False
        if re.search(r"(和|或|及|、)", between) or len(between) <= 2:
            return True
    return is_negated_before(text, idx, tight=not wide)


def is_cancel(text: str) -> bool:
    """True when the whole reply is a pure cancellation phrase."""
    cleaned = (text or "").strip().strip(_STRIP_PUNCT).lower()
    return cleaned in CONTROL_CANCEL_PHRASES


# Weak affirmations: acknowledgement noises, not an explicit yes.
# Low-risk flows may accept them; high-risk confirm (strict) must
# re-ask -- locked eval: "嗯" confirming high-risk was the single
# biggest mis-execution slice (5/510).
WEAK_AFFIRM_WORDS = frozenset({"嗯", "恩", "嗯嗯", "恩恩", "好"})


def classify_confirm_reply(text: str, *, strict: bool = True) -> Optional[str]:
    """Classify a reply to a confirmation prompt: 'confirm' | 'reject' | 'cancel' | None.

    When ``strict=True`` (used for high-risk confirmations), interrogatives
    ('确认吗？') and weak affirmations ('嗯'/'好') are rejected so an
    acknowledgement noise does not execute irreversible actions;
    the caller re-asks and keeps the pending state.
    """
    raw = (text or "").strip()
    if not raw:
        return None
    if is_cancel(raw) or (len(raw) <= 8 and raw.strip(_STRIP_PUNCT).endswith(("算了", "不要了", "不用了"))):
        return "cancel"
    if _NEGATIVE_CONFIRM_RE.search(raw) or _REJECT_MARKER_RE.search(raw):
        return "reject"
    if _INTERROGATIVE_RE.search(raw):
        return None
    if CONTROL_STOP_RE.search(raw):
        return "reject"
    norm = raw.strip(_STRIP_PUNCT).lower()
    if norm in _EXPLICIT_REJECT_WORDS:
        return "reject"
    if strict and norm in WEAK_AFFIRM_WORDS:
        return None
    if norm in _EXPLICIT_CONFIRM_WORDS or any(
        norm.startswith(w) and len(norm) <= len(w) + 4
        for w in ("确认", "确定", "好的确认", "是的")
    ):
        return "confirm"
    if not strict and norm == "好":
        return "confirm"
    return None


def clean_query(text: str) -> str:
    """Retrieval-only normalization: whitespace/punctuation only.

    Colloquial affix stripping was removed in the language-layer
    shrink: prefix/suffix word lists are open-world language rules
    that drift per scenario. Semantic/lexical retrievers handle
    politeness affixes themselves; control decisions read raw text.
    """
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    return cleaned.strip(" ，,。！？!?、~～·…:：;；") or cleaned


# Relative-quantity delta: "再加两个人" / "多加2个" / "减少三人" /
# "少两个人". This is a delta against a baseline, never an
# absolute value -- binding the delta number itself as the slot
# value was a locked-eval mis-execution slice. "加到5个" is an
# absolute target, not a delta, and is excluded.
_RELATIVE_DELTA_RE = re.compile(
    r"(再加|多加|加上|增加|(?<!参)加|(?<![最至])多|再来|添)"
    r"(?!到)\s*(\d+(?:\.\d+)?[万亿]?|[零〇一二两三四五六七八九十百千万亿点]+)"
    r"|(减少|减去|少了|(?<![最至])少|减)"
    r"(?!到)\s*(\d+(?:\.\d+)?[万亿]?|[零〇一二两三四五六七八九十百千万亿点]+)"
)
# Comparison contexts are bounds, not deltas: "至少/最多/最少/至多/
# 不少于/不多于/超过/少于 N" and "N 以上/以下" state a limit the
# absolute value must satisfy; resolving them against a baseline
# (至少5人 -> base-5) corrupts the slot. The lookbehinds above
# cover 最/至 directly before 多/少; the scan below skips any
# remaining match whose number is bound by a comparison suffix.
_COMPARISON_SUFFIX_RE = re.compile(r"\s*(以上|以下|以内|以外|起)")
_MAX_DELTA = 1e15


def parse_relative_delta(text: str) -> Optional[tuple[float, str]]:
    """(signed_delta, raw_fragment) or None.

    Negated deltas do not count ("不是再加两个人" is not +2);
    multiple deltas net out ("再加两个人，减一个人" is +1, not
    the first delta alone); a correction supersedes earlier
    deltas ("再加两个人改成再加三个人" is +3). Callers resolve
    against a ledger baseline and clarify when there is none --
    the delta must never be bound as an absolute slot value."""
    from .normalize import parse_chinese_number

    text = text or ""
    deltas: list[tuple[float, str, int]] = []
    for m in _RELATIVE_DELTA_RE.finditer(text):
        if _COMPARISON_SUFFIX_RE.match(text, m.end()):
            continue
        if negation_scopes_mention(text, m.start()):
            continue
        if m.group(2) is not None:
            sign, num = 1.0, m.group(2)
        else:
            sign, num = -1.0, m.group(4)
        value = parse_chinese_number(num)
        if value is None or value == 0 or abs(value) > _MAX_DELTA:
            continue
        deltas.append((sign * value, m.group(0), m.start()))
    if not deltas:
        return None
    # Correction: a replacement marker紧随 before a later delta
    # supersedes everything before it.
    for i in range(1, len(deltas)):
        start = deltas[i][2]
        for marker in _REPLACE_MARKERS:
            if text[max(0, start - len(marker)):start] == marker \
                    and not replacement_marker_negated(
                        text, start - len(marker)):
                deltas = deltas[i:]
                break
    net = sum(d for d, _f, _s in deltas)
    if abs(net) > _MAX_DELTA:
        return None
    return net, "+".join(f for _d, f, _s in deltas)
