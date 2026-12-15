"""Compound-utterance splitting for multi-intent requests.

Route: split + queue (docs/MULTI-INTENT.md). This module only proposes
segmentations; the engine validates each segment by recognizing it --
a segment that recognizes as nothing invalidates a weak split, so a
bad split falls back to single-intent recognition instead of inventing
requests. Over-splitting is the failure mode to avoid: "查一下天气和
新闻" (one request, conjoined objects) must stay one request, so 和
is deliberately NOT a connector.

Connector strength:
  strong （顺便/另外/还有/然后/接着/同时/；) -- an explicit second
    request marker; a segment that fails recognition stays in the
    queue as an explicit unfulfilled (fallback) item.
  weak （再/并且/逗号+动词短语) -- ambiguous with ordinary phrasing;
    the split is accepted only if EVERY segment recognizes.

Residual probe: connector-less compounds ("查订单AB123456把这单退了")
never reach the splitter, so the second request used to be dropped
silently behind a rule fast-path execute. After a single-intent hit
that would execute (or an ambiguous clarify, where the "ambiguity"
may really be two requests), the engine scans the text NOT covered
by the primary match/slots for another intent's strong signal
(example / verb keyword / pattern / imperative verb stem). A signal
proposes a split point; the engine validates by recognizing both
segments. Validation failure on a strong signal downgrades to an
explicit clarify/confirm queue item -- never a silent execute.
Guards against over-splitting: conjoined objects （天气和新闻）,
negated signals, signals inside slot values or modifying a noun
（退款的订单）, noun keywords used as the primary verb's object
（看看退款政策）, and narrative clauses （配送员把包裹弄丢了，我要投诉）.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional

from .models import IntentSpec
from .slots import compile_pattern

MAX_SEGMENTS = 4

_STRONG = re.compile(r"(?:顺便|另外|还有|然后|接着|同时|；|;)")
# Weak: 再 (but not 再见/再说/再来一次-style continuations handled by
# validation), 并且, or a comma starting a new verb phrase.
_WEAK = re.compile(
    r"(?:并且|再(?=[帮请把查订退放开关调发提醒取消改换切暂停播报翻译总结分析写读搜转打听]))"
    r"|[，,](?=(?:帮我|请|把|查|订(?!单)|退|放|开|关|调|发|提醒|取消|改|换|切|"
    r"暂停|播报|翻译|总结|分析|写|读|搜|转|投诉|开发票|定个|设个|这单|评价|看看))"
)
# Conditional dependency is planning, not recognition: never split.
_CONDITIONAL = re.compile(r"(如果|要是|假如|万一|若是)")
# Anaphoric markers: the segment refers to a previous segment's result
# ("订最便宜的那班"), i.e. slot dependency on the prerequisite.
DEPENDENCY_MARKERS = (
    "那班", "那个", "那张", "那首", "那家", "那份", "它", "最便宜",
    "刚才", "上面", "前面", "这个航班", "这班",
)
_STRIP = " ，,。！？!?；;、~～"


def _clean(segment: str) -> str:
    return segment.strip(_STRIP).strip()


def split_strong(text: str) -> list[str]:
    """Split on strong connectors only. Returns [text] when none."""
    parts = [_clean(p) for p in _STRONG.split(text)]
    parts = [p for p in parts if len(p) >= 2]
    return parts if len(parts) >= 2 else [text.strip()]


def split_weak(segment: str) -> list[str]:
    """Split one segment on weak connectors. Returns [segment] when
    no plausible weak boundary exists."""
    parts = [_clean(p) for p in _WEAK.split(segment)]
    parts = [p for p in parts if len(p) >= 2]
    return parts if len(parts) >= 2 else [segment]


def has_strong_connector(text: str) -> bool:
    return bool(_STRONG.search(text))


def is_conditional(text: str) -> bool:
    return bool(_CONDITIONAL.search(text))


def has_dependency_marker(segment: str) -> bool:
    return any(m in segment for m in DEPENDENCY_MARKERS)


# ------------------------------------------------------- residual probe
# Verb-initial keywords/examples are request signals; noun keywords
# （天气/新闻/日历/物流） are only usable when the residual segment is
# itself request-like (starts with an imperative), which keeps
# conjoined objects and narrative mentions from splitting.
_VERB_INITIAL = set(
    "查订退放开关调发提取消改换切暂停播翻译总结分析写读搜转投诉定设听看"
    "告诉通知安排预约买支付删除发送申请检查设置创建生成来去拿给帮请"
    "打开关闭开发票转人工提醒"
)
_IMPERATIVE_PREFIXES = (
    "请帮我", "帮我", "麻烦你", "麻烦", "给我", "替我", "我要", "我想",
    "申请", "请", "把",
)
_REQUEST_STARTERS = _IMPERATIVE_PREFIXES + (
    "查一下", "查", "订", "退", "放", "打开", "关掉", "关闭", "开", "关",
    "调", "发", "提醒", "取消", "改", "换", "切", "暂停", "播报", "翻译",
    "总结", "分析", "写", "读", "搜", "转", "投诉", "定个", "定", "设个",
    "设", "听", "看", "告诉", "通知", "安排", "预约", "开发票", "转人工",
    "来一首", "放一首", "播放", "来点", "找", "交", "记录", "分享",
    "部署", "备份", "触发", "挂", "还", "买", "存", "冻结", "点",
)
# A signal directly after one of these is usually the primary verb's
# object ("看看退款政策"), not a second request -- unless the signal
# is example-level or carries its own imperative prefix.
_OBJECT_VERB_TAIL = re.compile(
    r"(看看|看一下|查看|了解一下|查一下|搜一下|搜索|总结一下|翻译一下|"
    r"分析一下|读一下|打开|关于)$"
)
_NEGATION = re.compile(r"(不要|不想|不用|不许|不准|别再|别|勿|禁止|撤销|停止|不|没)")
_NOT_NEGATION = (
    "不错", "不过", "不但", "不光", "不止", "不仅", "不管", "不论",
    "不然", "不如", "不妨", "不禁", "不由", "不愧", "不免", "不至于",
    "没关系", "没事", "没错", "没问题", "没什么", "没准",
)
_CLAUSE_SPLIT = re.compile(r"[，。；;！？!?、\n]")
# Imperative verb-stem shape: 把这单退了 / 帮我把这个取消掉. The stem
# char is mapped to intents whose keyword/example starts with it, so
# phrasings the taxonomy never listed verbatim ("退了" vs 退款/退货/
# 退掉） still surface as a signal instead of vanishing.
_STEM_IMPERATIVE = re.compile(
    r"(把|帮我|请|给我|麻烦|替我)([^，。；;！？!?]{0,8}?)(.)(了|掉|吧|一下|好)(?=$|[，。；;！？!?])"
)
_STATEMENT_MARKERS = ("还没", "已经", "怎么", "为什么", "什么时候", "是不是", "难道")


@dataclass
class ResidualSignal:
    """A proposed second request hiding in the residual text."""
    intent: str
    split_at: int            # where to cut the utterance
    signal_start: int
    signal_end: int
    evidence: str            # matched phrase / pattern / stem
    kind: str                # example | keyword | pattern | stem
    strength: int            # 3 example/pattern, 2 verb keyword/stem, 1 noun keyword
    side: str                # "after": signal in right segment; "before": in left

    @property
    def strong(self) -> bool:
        """Strong enough that validation failure must still surface as
        an explicit clarify/confirm instead of a silent execute."""
        return self.strength >= 2


def _overlaps(span: tuple[int, int], spans: Iterable[tuple[int, int]]) -> bool:
    return any(span[0] < end and start < span[1] for start, end in spans)


def _negated(text: str, match_start: int) -> bool:
    clause_start = 0
    for m in _CLAUSE_SPLIT.finditer(text, 0, match_start):
        clause_start = m.end()
    prefix = text[clause_start:match_start][-8:]
    for word in _NOT_NEGATION:
        prefix = prefix.replace(word, "")
    return bool(_NEGATION.search(prefix))


def _extend_left_imperative(text: str, start: int) -> int:
    """Pull the split point left over an imperative prefix (and an
    anaphoric object) so the right segment keeps its 把/帮我/这单."""
    head = text[:start]
    m = re.search(
        r"(请帮我|帮我|麻烦你|麻烦|给我|替我|我要|我想|申请|请|把)"
        r"(这单|这个|那个|这封|这份|这张|这首|它)?$",
        head,
    )
    if m:
        return m.start()
    # 把-object-verb: the signal keyword sits after the object
    # ("把这封邮件发了" -- keyword 邮件发), cut at 把 instead.
    m = re.search(r"把[^，。；;！？!?]{0,5}$", head)
    return m.start() if m else start


def request_like(segment: str) -> bool:
    """Does this segment read as a request (vs a narrative clause or
    a bare noun phrase)?"""
    seg = segment.strip(_STRIP).strip()
    if len(seg) < 2:
        return False
    if seg.startswith(("订单", "订号")):
        # Slot fragment ("订单CD223344"), not the verb 订.
        return False
    if any(marker in seg for marker in _STATEMENT_MARKERS) and \
            not seg.startswith(_IMPERATIVE_PREFIXES):
        return False
    return seg.startswith(_REQUEST_STARTERS)


def find_residual_signals(
    text: str,
    specs: Iterable[IntentSpec],
    primary_intent: Optional[str],
    covered_spans: Iterable[tuple[int, int]],
    primary_match_start: Optional[int],
) -> list[ResidualSignal]:
    """Scan residual (uncovered) text for another intent's signal.

    ``covered_spans`` are the primary intent's match + slot spans;
    a signal overlapping them is part of the primary request (or a
    slot value) and is ignored. Same-intent second occurrences are
    kept (打开空调把灯关掉 is two home_switch requests)."""
    covered = list(covered_spans)
    specs = list(specs)
    signals: list[ResidualSignal] = []
    lowered = text.lower()

    def consider(spec: IntentSpec, start: int, end: int, evidence: str,
                 kind: str, strength: int) -> None:
        if end - start < 1 or start < 0:
            return
        if _overlaps((start, end), covered):
            return
        if _negated(text, start):
            return
        # Conjoined object / alternative: 天气和新闻, 退款或换货.
        if start > 0 and text[start - 1] in "和与及、或":
            return
        # Modifier of a following noun: 退款的订单.
        if end < len(text) and text[end] == "的" and kind in ("keyword", "stem"):
            return
        # Signal as the primary verb's object: 看看退款政策. Example-
        # level signals and imperative-carrying segments are exempt.
        split_after = _extend_left_imperative(text, start)
        if kind == "keyword" and split_after == start and \
                _OBJECT_VERB_TAIL.search(text[:start]):
            return
        if 2 <= split_after <= len(text) - 2:
            signals.append(ResidualSignal(
                intent=spec.name, split_at=split_after,
                signal_start=start, signal_end=end, evidence=evidence,
                kind=kind, strength=strength, side="after"))
        # Residual before the primary request: split where the
        # primary segment begins, signal lives in the left segment.
        if primary_match_start is not None:
            split_before = _extend_left_imperative(text, primary_match_start)
            if end <= split_before and 2 <= split_before <= len(text) - 2 \
                    and split_before != split_after:
                signals.append(ResidualSignal(
                    intent=spec.name, split_at=split_before,
                    signal_start=start, signal_end=end, evidence=evidence,
                    kind=kind, strength=strength, side="before"))

    for spec in specs:
        for example in spec.examples:
            if len(example) < 2:
                continue
            start = 0
            while True:
                idx = lowered.find(example.lower(), start)
                if idx < 0:
                    break
                consider(spec, idx, idx + len(example), example, "example", 3)
                start = idx + 1
        for keyword in spec.keywords:
            if len(keyword) < 2:
                continue
            strength = 2 if keyword[0] in _VERB_INITIAL else 1
            start = 0
            while True:
                idx = lowered.find(keyword.lower(), start)
                if idx < 0:
                    break
                consider(spec, idx, idx + len(keyword), keyword,
                         "keyword", strength)
                start = idx + 1
        for pattern in spec.patterns or []:
            for m in compile_pattern(pattern, re.IGNORECASE).finditer(text):
                if m.end() > m.start():
                    consider(spec, m.start(), m.end(),
                             f"pattern: {pattern}", "pattern", 3)

    # Imperative verb stems, only where no phrase signal already
    # covers the same intent near the same place.
    stem_specs: dict[str, list[IntentSpec]] = {}
    for spec in specs:
        stems = {p[0] for p in (*spec.keywords, *spec.examples) if p}
        for stem in stems:
            if stem in _VERB_INITIAL:
                stem_specs.setdefault(stem, []).append(spec)
    for m in _STEM_IMPERATIVE.finditer(text):
        stem = m.group(3)
        candidates = stem_specs.get(stem) or []
        if len(candidates) != 1:
            continue  # ambiguous stem: phrase signals must decide
        spec = candidates[0]
        start = m.start(3)
        if any(s.intent == spec.name and abs(s.signal_start - start) <= 4
               for s in signals):
            continue
        consider(spec, start, start + 1, f"stem: {stem}{m.group(4)}",
                 "stem", 2)

    # Dedupe (same intent + split point: keep the strongest), then
    # order by strength, then by split position.
    best: dict[tuple[str, int], ResidualSignal] = {}
    for sig in signals:
        key = (sig.intent, sig.split_at)
        if key not in best or sig.strength > best[key].strength:
            best[key] = sig
    return sorted(best.values(),
                  key=lambda s: (-s.strength, s.split_at, s.intent))


# ------------------------------------------------------ segment checks
# Shared by the splitter validation (engine), the residual probe and
# the queue manager -- one definition so the three cannot drift.

def segment_valid(result) -> bool:
    """A segment counts as a recognized request (not fallback noise)."""
    from .models import Action

    return bool(result.intent) and result.action != Action.FALLBACK \
        and result.confidence >= 0.45


def segment_request_like(taxonomy, segment: str, intent) -> bool:
    """Request-shaped segment, or a verbatim example of the intent."""
    seg = segment.strip(" ，,。！？!?；;、")
    if request_like(seg):
        return True
    spec = taxonomy.get(intent)
    return bool(spec) and any(
        example and example in seg for example in spec.examples)


def weak_split_ok(taxonomy, parts, results) -> bool:
    """Every weak-split segment must recognize as a request -- except
    a dependency segment ("订最便宜的那班") after a valid one: it
    inherits the prerequisite's intent and queues behind it."""
    for i, (part, result) in enumerate(zip(parts, results)):
        if segment_valid(result) and \
                segment_request_like(taxonomy, part, result.intent):
            continue
        if segment_valid(result):
            # Narrative clause, not a request ("退款还没到账，
            # 查一下订单" is one request with a preamble).
            return False
        if i > 0 and has_dependency_marker(part) and \
                segment_valid(results[i - 1]):
            continue
        return False
    return True
