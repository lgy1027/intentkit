"""Slot extraction. Regex/choice based in core; LLM recognizer can also
return slots, which are merged and validated here.

Trust boundary (audit 2026-12-13 #6/#7): patterns come from taxonomy
config and slot values may come from an LLM, so both are treated as
untrusted input -- patterns are compiled once and cached (compile
errors surface at taxonomy load, see taxonomy.register), and slot
values must be plain scalars to survive validation.
"""
from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Any, Optional

from datetime import datetime

from .models import IntentSpec
from .normalize import extract_typed, find_date, find_time, normalize_value

# Nested quantifiers like (a+)+$ are the classic catastrophic-
# backtracking shape. Python's re has no timeout, so reject the shape
# at load time instead of discovering it as a production DoS.
_NESTED_QUANTIFIER = re.compile(r"\([^()]*[+*][^()]*\)\s*(?:[+*]|\{\d)")


@lru_cache(maxsize=512)
def compile_pattern(pattern: str, flags: int = 0) -> "re.Pattern[str]":
    return re.compile(pattern, flags)


def check_pattern(pattern: str, owner: str) -> None:
    """Validate a taxonomy regex at load time; raise ValueError naming
    the owning intent/slot so a bad pattern fails fast, not per-request."""
    if not isinstance(pattern, str) or not pattern:
        raise ValueError(f"{owner}: pattern must be a non-empty string")
    if _NESTED_QUANTIFIER.search(pattern):
        raise ValueError(
            f"{owner}: pattern {pattern!r} has a nested quantifier "
            "(catastrophic-backtracking / ReDoS risk); rewrite it"
        )
    try:
        compile_pattern(pattern)
    except re.error as exc:
        raise ValueError(f"{owner}: invalid pattern {pattern!r}: {exc}") from exc


# ------------------------------------------------------- protected spans
# High-specificity entities whose interior digits/letters must never
# be re-sliced into other slots (blind test: plate 沪A12345 ->
# duration_months=12345, ticket WO9900 -> score=9900). Extraction
# masks these intervals first; ordinary numbers are only read from
# the unconsumed residual. A slot that IS the entity (plate/phone/
# ticket/id-like name, or a pattern matching the whole span) may
# still claim it.
_PROTECTED_RES = (
    # mainland plate: province char + letter + 5-6 alnum
    re.compile(r"[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼]"
               r"[A-Z][A-Z0-9]{4,6}"),
    re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),                 # mobile
    re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),              # email
    re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{1,4}-?\d{3,}(?![A-Za-z0-9])"),
    re.compile(r"(?<![A-Za-z0-9])\d{6,}(?![A-Za-z0-9])"),     # long id
)
_ENTITY_SLOT_HINT = re.compile(
    r"(plate|phone|mobile|email|ticket|order|booking|invoice|"
    r"permit|card|_id$|^id$|_no$|code|account)")


def protected_spans(
    text: str, now: Optional[datetime] = None
) -> list[tuple[int, int]]:
    """Intervals consumed by high-specificity entities + date/time
    expressions, merged and sorted."""
    spans: list[tuple[int, int]] = []
    for pattern in _PROTECTED_RES:
        spans.extend(m.span() for m in pattern.finditer(text))
    now = now or datetime.now()
    found_date = find_date(text, now.date())
    if found_date:
        spans.append(found_date[1])
    found_time = find_time(text)
    if found_time:
        spans.append(found_time[1])
    spans.sort()
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _mask_spans(text: str, spans: list[tuple[int, int]]) -> str:
    chars = list(text)
    for start, end in spans:
        for i in range(max(start, 0), min(end, len(chars))):
            chars[i] = " "
    return "".join(chars)


def _inside_protected(
    span: tuple[int, int], protected: list[tuple[int, int]]
) -> bool:
    """True when span sits strictly inside a protected interval
    (a substring slice), not when it claims the whole entity."""
    return any(p[0] <= span[0] and span[1] <= p[1]
               and span != p for p in protected)


def _crosses_alnum_boundary(text: str, span: tuple[int, int]) -> bool:
    """source_span anti-slicing: an alphanumeric value whose span
    touches more alphanumerics on either side was cut out of a
    longer code (9900 out of WO9900, 工单WO out of 工单WO9900)."""
    start, end = span
    if start >= end:
        return False
    frag = text[start:end]
    if not any(ch.isascii() and ch.isalnum() for ch in frag):
        return False
    before = text[start - 1] if start > 0 else ""
    after = text[end] if end < len(text) else ""
    return bool((before.isascii() and before.isalnum())
                or (after.isascii() and after.isalnum()))


# Unit -> slot families allowed to claim "number+unit". A number
# carrying a unit only fills a slot of the matching family when
# the spec declares such a slot at all (8个人 -> capacity, never
# duration_minutes; 包3个月 -> duration_months).
_UNIT_FAMILIES = (
    (("分钟", "小时", "秒钟", "秒"),
     ("duration", "minutes", "hours", "seconds", "length", "time")),
    (("个月", "月"),
     ("month", "duration", "term", "valid")),
    (("天", "日"),
     ("day", "duration", "valid", "term", "nights")),
    (("年",),
     ("year", "duration", "valid", "term")),
    (("个人", "人", "位"),
     ("capacity", "attendees", "people", "person", "count",
      "quantity", "guests", "passengers", "seats")),
    (("元", "块钱", "块"),
     ("amount", "fee", "price", "money", "cost", "total", "balance")),
    (("分",),
     ("score", "rating", "points", "grade")),
    (("层", "楼"),
     ("floor", "level")),
    (("个", "件", "张", "份", "台", "条", "本", "次"),
     ("count", "quantity", "number", "amount")),
)
_MEASURE_AFTER = re.compile(
    r"^(个人|分钟|小时|个月|秒钟|块钱|人|位|月|天|年|元|块|分|层|楼|"
    r"个|件|张|份|台|条|本|次|岁|号|度|米|公里|斤|克)")


def _unit_affinity_ok(spec: IntentSpec, slot, text: str,
                      span: tuple[int, int]) -> bool:
    """Reject a number+unit extraction for a slot of the wrong
    family. Specific units （人/分钟/个月/块/分） mismatch is
    intrinsic -- 8个人 is never a duration, declared alternative
    or not. Generic counters （个/件/张） only reject when the
    spec declares a right-family slot."""
    tail = text[span[1]:span[1] + 3]
    for units, family in _UNIT_FAMILIES:
        hit = next((u for u in units if tail.startswith(u)), None)
        if hit is None:
            continue
        # 分钟 is duration, not score: longest unit wins above.
        def in_family(s) -> bool:
            return any(f in s.name for f in family)
        if in_family(slot):
            return True
        if family[0] == "count":
            return not any(in_family(s) for s in spec.slots)
        return False
    return True


def _bare_number_ok(spec: IntentSpec, slot, text: str,
                    span: tuple[int, int], raw: str) -> bool:
    """Bare Arabic digits need a measure word, a money/verb
    context, the slot's own label nearby, or a whole-reply
    single-slot answer. Otherwise digits embedded in codes,
    addresses and names leak into numeric slots."""
    if not re.fullmatch(r"\d+(?:\.\d+)?", raw or ""):
        return True  # Chinese numerals / 万亿 forms carry their unit
    compact = re.sub(r"[\s，。！？!?、,.]", "", text)
    if compact == raw:
        return True  # the reply IS the number
    tail = text[span[1]:span[1] + 3]
    if tail[:1] in ("号", "室", "栋", "楼", "层") and not any(
            f in slot.name for f in ("room", "floor", "building",
                                     "level")):
        return False  # identifier number, not a quantity
    if _MEASURE_AFTER.match(tail):
        return True
    head = text[max(0, span[0] - 6):span[0]]
    if re.search(r"[¥￥$]|买|转|还|交|付|存|取|借|充|缴|换|美元|欧元|日元|港币",
                 head + tail):
        return True
    labels = [slot.description or "", slot.display_name or "",
              slot.name]
    if any(label and len(label) >= 2 and label in head
           for label in labels):
        return True
    # Single numeric slot in the spec + short reply: the digits
    # have exactly one place to go （打5分 handled by measure;
    # "5000" style answers to an amount question).
    numeric = [s for s in spec.slots
               if s.type in ("number", "integer", "money")]
    if len(numeric) == 1 and len(compact) <= len(raw) + 2:
        return True
    return False


def is_scalar(value: Any) -> bool:
    """Slot values that may cross the trust boundary: plain JSON scalars,
    finite, non-empty. Nested dicts/lists from an LLM are dropped."""
    if isinstance(value, bool):
        return True
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, str):
        return bool(value.strip())
    return False


def extract_slots(
    spec: IntentSpec, text: str, now: Optional[datetime] = None
) -> dict[str, Any]:
    return {name: value for name, (value, _raw, _span) in
            extract_slots_detailed(spec, text, now).items()}


def extract_slots_with_spans(
    spec: IntentSpec, text: str, now: Optional[datetime] = None
) -> dict[str, tuple[Any, tuple[int, int]]]:
    """Like extract_slots, but also returns where each value was found.
    The context layer uses the spans to tell "the reply IS the value"
    apart from "a value happens to appear inside a new command"."""
    return {name: (value, span) for name, (value, _raw, span) in
            extract_slots_detailed(spec, text, now).items()}


def extract_slots_detailed(
    spec: IntentSpec, text: str, now: Optional[datetime] = None
) -> dict[str, tuple[Any, Any, tuple[int, int]]]:
    """{slot: (normalized_value, raw_fragment, span)}.

    Priority per slot: hand-written pattern, then choices, then the
    type extractor for typed slots. A pattern hit on a typed slot is
    normalized; if normalization fails, the type extractor gets a
    chance to find a well-formed value elsewhere in the text (a loose
    pattern like ``(下午|晚上)`` capturing only the period word)."""
    found: dict[str, tuple[Any, Any, tuple[int, int]]] = {}
    protected = protected_spans(text, now)
    masked = _mask_spans(text, protected)
    # Protected entities fill their matching entity slot whole
    # （车牌沪C66666 -> vehicle_plate), never sliced.
    _entity_kind = (
        (re.compile(r"plate|license", re.I), _PROTECTED_RES[0]),
        (re.compile(r"phone|mobile|tel", re.I), _PROTECTED_RES[1]),
        (re.compile(r"email|mail", re.I), _PROTECTED_RES[2]),
    )
    for slot in spec.slots:
        for name_re, value_re in _entity_kind:
            if name_re.search(slot.name):
                m = value_re.search(text)
                if m:
                    found[slot.name] = (m.group(0), m.group(0),
                                        m.span())
                break
    for slot in spec.slots:
        if slot.name in found:
            continue
        raw: Optional[str] = None
        span: Optional[tuple[int, int]] = None
        entity_slot = bool(_ENTITY_SLOT_HINT.search(slot.name))
        if slot.pattern:
            # Schema patterns may be anchored (^...$): extraction
            # searches inside an utterance, so anchors come off
            # here; validate_slots still enforces the full form.
            pattern = slot.pattern
            if pattern.startswith("^") and pattern.endswith("$"):
                pattern = pattern[1:-1]
            # \b does not fire between a CJK char and ASCII
            # (文档DOC602): extraction searches inside an
            # utterance, word boundaries only hurt here.
            pattern = pattern.replace(r"\b", "")
            m = compile_pattern(pattern).search(text)
            if m:
                named = m.groupdict().get(slot.name)
                if named:
                    group: Optional[int | str] = slot.name
                    value = named
                elif m.groups():
                    group = 1
                    value = m.group(1)
                else:
                    group = 0
                    value = m.group(0)
                if value:
                    raw, span = value.strip(), m.span(group)
                    # Span masking / anti-slicing: a hit strictly
                    # inside a protected entity, or cut across an
                    # alphanumeric boundary, is pollution unless
                    # this slot IS that entity.
                    if not entity_slot and (
                            _inside_protected(span, protected)
                            or _crosses_alnum_boundary(text, span)):
                        raw, span = None, None
                    elif slot.type in ("number", "integer", "money") \
                            and span is not None \
                            and not re.search(
                                r"[\u4e00-\u9fffA-Za-z]",
                                re.sub(r"\([^)]*\)", "", pattern)) \
                            and (not _unit_affinity_ok(
                                    spec, slot, text, span)
                                or not _bare_number_ok(
                                    spec, slot, text, span, raw)):
                        # Generic (\d+) patterns get the gates; a
                        # pattern carrying its own literal context
                        # （调到(\d+)) is already specific.
                        raw, span = None, None
        if raw is None and slot.type == "string" and not slot.choices \
                and spec.risk == "low":
            # Description exemplars are declared surface values.
            # Low-risk only: completing a medium/high intent from
            # an exemplar would bypass the confidence/confirm
            # path the gold behaviour expects (activate_scene).
            # (房间/区域，如客厅、卧室、厨房): deterministic
            # extraction, same spirit as enum aliases.
            desc = slot.description or ""
            if "如" in desc:
                tail = desc.split("如", 1)[1].strip(" :：'‘’\"")
                for token in re.split(r"[、,，/；;]", tail):
                    token = token.strip(" '‘’\"")
                    if len(token) >= 2 and token in text:
                        idx = text.find(token)
                        found[slot.name] = (
                            token, token, (idx, idx + len(token)))
                        raw = token
                        break
                if raw is not None:
                    continue
            # Generic ID token for *_id slots without a pattern
            # (订单CD789012 -> order_id): pattern-ID category.
            if _ENTITY_SLOT_HINT.search(slot.name):
                m = re.search(
                    r"(?<![A-Za-z0-9])[A-Za-z]{1,4}-?\d{4,}"
                    r"(?![A-Za-z0-9])", text)
                if m:
                    found[slot.name] = (m.group(0), m.group(0),
                                        m.span())
                    continue
        if raw is None and slot.type == "boolean" and sum(
                1 for s in spec.slots if s.type == "boolean") == 1:
            # Single boolean switch slot (Step C rule extraction):
            # explicit switch words only, one polarity present.
            # Two boolean slots would need disambiguation -- not
            # done here (left to clarify / single-schema fill).
            on = next((w for w in ("开启", "打开", "启用", "允许")
                       if w in text), None)
            off = next((w for w in ("关闭", "关掉", "关上", "禁用",
                                     "禁止", "不允许")
                        if w in text), None)
            if bool(on) != bool(off):
                word = on or off
                idx = text.find(word)
                found[slot.name] = (bool(on), word,
                                    (idx, idx + len(word)))
                continue
        if raw is None and slot.choices:
            # Codes and their bilingual aliases are both surface
            # forms; longest first so 经济舱 wins over a shorter
            # overlapping alias. The stored value is always the
            # canonical code, the raw fragment what the user said.
            surfaces = []
            for choice in slot.choices:
                surfaces.append((choice, choice))
                for alias in (slot.choice_aliases or {}).get(choice, []):
                    surfaces.append((alias, choice))
            surfaces.sort(key=lambda item: -len(item[0]))
            lowered = text.lower()
            for surface, code in surfaces:
                idx = lowered.find(surface.lower())
                if idx >= 0:
                    found[slot.name] = (
                        code, text[idx:idx + len(surface)],
                        (idx, idx + len(surface)))
                    raw = code
                    break
            if raw is not None:
                continue
        if raw is not None:
            if slot.choices:
                code = slot.canonical_choice(raw)
                if code is not None:
                    found[slot.name] = (code, raw, span)  # type: ignore[arg-type]
                    continue
            normalized, ok = normalize_value(slot.type, raw, now)
            if ok:
                found[slot.name] = (normalized, raw, span)  # type: ignore[arg-type]
                continue
            # Pattern/choice hit that does not normalize: keep it only
            # if the type extractor cannot do better.
            typed = _typed_masked(spec, slot, text, masked, now) \
                if slot.type not in ("string", "enum") else None
            if typed is not None:
                found[slot.name] = typed
            else:
                found[slot.name] = (raw, raw, span)  # type: ignore[arg-type]
            continue
        if slot.type not in ("string", "enum"):
            typed = _typed_masked(spec, slot, text, masked, now)
            if typed is not None:
                found[slot.name] = typed
    # Schema constraints filter at extraction too: an out-of-range
    # value is missing, not a fill.
    return {
        name: item for name, item in found.items()
        if _constraint_ok(
            next(s for s in spec.slots if s.name == name), item[0])
    }


def _typed_masked(spec, slot, text, masked, now):
    """Typed extraction on the protected-masked residual for
    numeric slots (date/time slots claim their own spans), plus
    unit-affinity and bare-number gates."""
    source = masked if slot.type in ("number", "integer", "money") \
        else text
    typed = extract_typed(slot.type, source, now)
    if typed is None:
        return None
    _value, raw, span = typed
    if slot.type in ("number", "integer", "money"):
        if not _unit_affinity_ok(spec, slot, text, span):
            return None
        if not _bare_number_ok(spec, slot, text, span, str(raw)):
            return None
    return typed


def _constraint_ok(slot, value: Any) -> bool:
    """Schema type/range/length/pattern gate. Illegal values are
    dropped back to missing by callers."""
    if isinstance(value, bool):
        return slot.type == "boolean" or slot.type == "string"
    # Type mismatches alone do not drop: normalization failure
    # keeps the user's value with a trace (established contract).
    # Only declared range/length/anchored-pattern constraints
    # gate here; numeric strings coerce for the range check.
    if slot.type in ("integer", "number", "money") \
            and isinstance(value, str):
        try:
            value = float(value.replace(",", ""))
        except ValueError:
            return slot.minimum is None and slot.maximum is None
    if isinstance(value, (int, float)):
        if slot.minimum is not None and value < slot.minimum:
            return False
        if slot.maximum is not None and value > slot.maximum:
            return False
    if isinstance(value, str):
        if slot.min_length is not None \
                and len(value) < slot.min_length:
            return False
        if slot.max_length is not None \
                and len(value) > slot.max_length:
            return False
        # Only anchored (JSON-Schema style) patterns gate here:
        # unanchored patterns are extraction regexes (often
        # enrich-generated, e.g. ticket \\d{6,12}) and enforcing
        # them as value validators would drop legitimate values
        # the extractor/LLM found by other means.
        if slot.pattern and slot.pattern.startswith("^") \
                and slot.pattern.endswith("$"):
            try:
                if not re.fullmatch(slot.pattern, value):
                    return False
            except re.error:
                pass
    return True


def normalize_slots(
    spec: IntentSpec,
    slots: dict[str, Any],
    now: Optional[datetime] = None,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Normalize typed values in a slot dict.

    Returns (slots, slots_raw, failed): slots_raw holds the original
    wording only where normalization changed the value; failed lists
    typed slots whose value could not be normalized (kept as-is)."""
    declared = {s.name: s for s in spec.slots}
    out: dict[str, Any] = {}
    raw_changed: dict[str, Any] = {}
    failed: list[str] = []
    for name, value in slots.items():
        slot = declared.get(name)
        if slot is not None and slot.choices:
            code = slot.canonical_choice(value)
            out[name] = code if code is not None else value
            if code is not None and code != value:
                raw_changed[name] = value
            continue
        if slot is None or slot.type in ("string", "enum"):
            out[name] = value
            continue
        normalized, ok = normalize_value(slot.type, value, now)
        out[name] = normalized
        if not ok:
            failed.append(name)
        elif normalized != value or type(normalized) is not type(value):
            raw_changed[name] = value
    return out, raw_changed, failed


def validate_slots(spec: IntentSpec, slots: dict[str, Any]) -> dict[str, Any]:
    """Drop slots that are not declared, not plain scalars, empty, or
    outside allowed choices. Enum aliases normalize to their code
    here (校验前归一), and schema defaults fill absent defaulted
    slots. (Pattern/grounding checks for backend-supplied values
    live in ground_backend_slots below.)"""
    declared = {s.name: s for s in spec.slots}
    clean: dict[str, Any] = {}
    if not isinstance(slots, dict):
        slots = {}
    for name, value in slots.items():
        slot = declared.get(name)
        if slot is None or not is_scalar(value):
            continue
        if slot.choices:
            code = slot.canonical_choice(value)
            if code is None:
                continue
            clean[name] = code
            continue
        value = value.strip() if isinstance(value, str) else value
        if not _constraint_ok(slot, value):
            continue
        clean[name] = value
    for slot in spec.slots:
        # P0: schema default counts as filled only on explicit
        # allow_default opt-in (importer sets it for defaults
        # declared in the tool schema itself).
        if slot.name not in clean and slot.default is not None \
                and slot.allow_default:
            if slot.choices:
                code = slot.canonical_choice(slot.default)
                if code is not None:
                    clean[slot.name] = code
            elif is_scalar(slot.default):
                clean[slot.name] = slot.default
    return clean


def hard_validate_value(slot, value: Any,
                        now: Optional[datetime] = None) -> bool:
    """Strict gate for LLM-filled values (P0): pattern / enum /
    type / range / length must ALL hold, unlike _constraint_ok
    which deliberately tolerates type mismatches for rule/state
    values. A failing LLM fill is dropped back to missing and
    the flow clarifies -- never executed on a guessed value."""
    if value is None or not is_scalar(value):
        return False
    if isinstance(value, str) and not value.strip():
        return False
    if slot.choices:
        return slot.canonical_choice(value) is not None
    if slot.pattern and isinstance(value, str):
        pattern = slot.pattern
        anchored = pattern.startswith("^") and pattern.endswith("$")
        try:
            ok = bool(re.fullmatch(pattern, value.strip())) \
                if anchored else bool(
                    re.fullmatch(pattern.replace(r"\b", ""),
                                 value.strip()))
        except re.error:
            ok = True  # broken pattern is a config error, not user's
        if not ok:
            # Extraction-style patterns with literal context
            # （调到(\d+)) describe the utterance, not the value;
            # only enforce when the pattern is value-shaped.
            if anchored or not re.search(
                    r"[\u4e00-\u9fffA-Za-z]",
                    re.sub(r"\\.|\(.*?\)|\[.*?\]", "", pattern)):
                return False
    slot_type = slot.type or "string"
    if slot_type == "boolean":
        if not isinstance(value, bool):
            _v, ok = normalize_value("boolean", value, now)
            if not ok:
                return False
    elif slot_type in ("integer", "number", "money",
                       "date", "time", "datetime"):
        _v, ok = normalize_value(slot_type, value, now)
        if not ok:
            return False
    elif slot_type == "enum":
        if not isinstance(value, str):
            return False
    elif not isinstance(value, (str, int, float)):
        return False
    return _constraint_ok(slot, value)


def validate_llm_fill(spec: IntentSpec, filled: dict[str, Any],
                      now: Optional[datetime] = None
                      ) -> tuple[dict[str, Any], list[str]]:
    """Hard-validate a single-schema LLM fill: returns
    (kept, dropped_names). Only declared slots survive."""
    declared = {s.name: s for s in spec.slots}
    kept: dict[str, Any] = {}
    dropped: list[str] = []
    for name, value in (filled or {}).items():
        slot = declared.get(name)
        if slot is None or not hard_validate_value(slot, value, now):
            dropped.append(name)
        else:
            kept[name] = value
    return kept, dropped


def missing_required(spec: IntentSpec, slots: dict[str, Any]) -> list[str]:
    return [s.name for s in spec.required_slots() if s.name not in slots]


def ground_backend_slots(
    spec: IntentSpec, backend_slots: dict[str, Any],
    backend_raw: dict[str, Any], text: str,
    now: Optional[datetime] = None,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Grounding check for backend-supplied slot values (audit #7).

    Returns (kept, kept_raw, dropped_names); the caller traces drops.
    a value the user never said must not satisfy a required slot.

    - raw/value pairs (typed slots): the raw fragment must appear
      in the text; the engine re-normalizes from raw when it can
      (its own parser beats the model's arithmetic), else keeps
      the backend value now that its source is grounded.
    - typed values without raw: kept when the value appears in the
      text, or when the type extractor finds the same normalized
      value in the text (明天下午三点 -> ISO the model computed).
    - choices slots: validate_slots already enforces membership.
    - pattern slots: value must appear in the text OR match the
      slot pattern.
    - free-text / plain slots: value must appear in the text
      (whitespace-insensitive). Booleans are exempt (no textual form).
    """
    declared = {s.name: s for s in spec.slots}
    compact_text = re.sub(r"\s+", "", text).lower()
    protected = protected_spans(text, now)

    def in_text(fragment: Any) -> bool:
        compact = re.sub(r"\s+", "", str(fragment)).lower()
        return bool(compact) and compact in compact_text

    def sliced(slot, fragment: Any) -> bool:
        """Backend value cut out of a protected entity / across an
        alphanumeric boundary (score=9900 from WO9900, ticket=工单WO).
        Entity slots claiming the whole span are exempt."""
        if _ENTITY_SLOT_HINT.search(slot.name):
            return False
        frag = str(fragment).strip()
        if not frag:
            return False
        # A Chinese-bearing value （沪深300基金） is a name, not an
        # alphanumeric slice.
        if len(frag) >= 4 and re.search(r"[\u4e00-\u9fff]", frag):
            return False
        idx = text.find(frag)
        if idx < 0:
            return False
        span = (idx, idx + len(frag))
        return (_inside_protected(span, protected)
                or _crosses_alnum_boundary(text, span))

    kept: dict[str, Any] = {}
    kept_raw: dict[str, Any] = {}
    dropped: list[str] = []
    for name, value in (backend_slots or {}).items():
        slot = declared.get(name)
        if slot is None:
            continue
        raw = (backend_raw or {}).get(name)
        if sliced(slot, raw if raw is not None else value) \
                or not _constraint_ok(slot, value):
            dropped.append(name)
            continue
        # Backend numeric values obey the same unit affinity as
        # extraction (8个人 is capacity, not duration_minutes).
        if slot.type in ("number", "integer", "money"):
            frag = str(raw if raw is not None else value)
            at = text.find(frag)
            # Raw may carry its own unit (8个人): judge affinity
            # on the number inside the fragment, not after it.
            num = re.search(r"\d+(?:\.\d+)?", frag)
            if at >= 0 and num is not None and not _unit_affinity_ok(
                    spec, slot, text,
                    (at + num.start(), at + num.end())):
                dropped.append(name)
                continue
        if raw is not None and in_text(raw):
            if slot.choices:
                code = slot.canonical_choice(value) \
                    or slot.canonical_choice(raw)
                kept[name] = code if code is not None else value
            elif slot.type not in ("string", "enum"):
                normalized, ok = normalize_value(
                    slot.type, raw, now)
                kept[name] = normalized if ok else value
            else:
                kept[name] = value
            kept_raw[name] = raw
            continue
        if isinstance(value, bool) or slot.choices:
            if slot.choices:
                code = slot.canonical_choice(value)
                kept[name] = code if code is not None else value
            else:
                kept[name] = value
            continue
        if in_text(value):
            kept[name] = value
            continue
        if slot.type not in ("string", "enum"):
            typed = _typed_masked(
                spec, slot, text, _mask_spans(text, protected), now)
            normalized, ok = normalize_value(
                slot.type, value, now)
            if typed is not None and ok and typed[0] == normalized:
                kept[name] = normalized
                kept_raw[name] = typed[1]
                continue
        if slot.pattern and compile_pattern(slot.pattern).search(str(value)):
            kept[name] = value
            continue
        dropped.append(name)
    return kept, kept_raw, dropped

