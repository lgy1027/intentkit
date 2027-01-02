"""Extract and validate typed values against a slot schema."""
from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any, Optional

from .language import negation_scopes_mention, replacement_marker_negated
from .models import IntentSpec
from .normalize import (
    NUMBER_TOKEN,
    extract_typed,
    find_date,
    find_time,
    normalize_value,
)
from .patterns import compile_pattern

# Explicit correction markers: the user's latest stated value wins
# over rule/prior values.
_REPLACEMENT = r"改成|改为|换成|换到|纠正|更正|算了还是|不对[，,、\s]*"
CORRECTION_RE = re.compile(rf"(不要|不是|别|{_REPLACEMENT})")


def _strip_word_boundaries(pattern: str) -> str:
    """Remove \\b assertions outside character classes.

    Extraction searches inside an utterance where \\b does not
    fire between CJK and ASCII, so boundary assertions only hurt;
    but inside [...] \\b is the backspace character, and deleting
    it corrupts a legal pattern (``[\\b]`` -> unterminated set,
    runtime crash on a load-validated taxonomy)."""
    out = []
    i = 0
    in_class = False
    while i < len(pattern):
        ch = pattern[i]
        if ch == "\\" and i + 1 < len(pattern):
            nxt = pattern[i + 1]
            if nxt == "b" and not in_class:
                i += 2
                continue
            out.append(pattern[i:i + 2])
            i += 2
            continue
        if ch == "[" and not in_class:
            in_class = True
        elif ch == "]" and in_class:
            in_class = False
        out.append(ch)
        i += 1
    return "".join(out)


def has_correction(text: str) -> bool:
    return bool(CORRECTION_RE.search(text or ""))


# Replacement markers: X改成Y -- Y is the value, X is discarded.
# Negation-only markers (不要/不是) already exclude X by negation
# scope, so they need no pick logic here.
_REPLACE_RE = re.compile(rf"({_REPLACEMENT})")


CLAUSE_BOUNDARY_RE = re.compile(r"[，。；;！？!?\n]")
# Gap allowed between a replacement marker and its target value:
# function words only. A content gap ("改成商务舱后天") means the
# marker is correcting some other slot, not this one.
_CORRECTION_GAP_RE = re.compile(
    r"^(?:的|了|到|为|是|就|嗯|啊|吧|新|一共|总共|合计|共计)*$")


def correction_pick(candidates, text: str, span_of):
    """Pick among same-slot mentions in one utterance.

    Default first-wins. X改成Y binds Y only when Y紧随 the marker
    in the marker's clause ("明天改成后天", "订票明天出发，改成
    后天") -- a marker correcting another slot in another clause
    must not hijack this slot's later mention ("订票明天出发，
    改成商务舱，后天回程" keeps date=明天; 72f724a audit H2).
    A negated marker ("不要改成5个人") never triggers. When a
    marker sits in the same clause as both mentions but Y does
    not紧随 it, which slot it corrects is uncertain: return
    None so the slot drops back to clarify instead of guessing.
    A marker with no mention before it ("改成后天") replaces a
    prior-turn value, not a mention here."""
    if len(candidates) < 2:
        return candidates[0] if candidates else None
    picked = None
    uncertain = False
    for m in _REPLACE_RE.finditer(text):
        if replacement_marker_negated(text, m.start()):
            continue
        before = [c for c in candidates if span_of(c)[1] <= m.start()]
        after = [c for c in candidates if span_of(c)[0] >= m.end()]
        if not before or not after:
            continue
        target = after[0]
        gap = text[m.end():span_of(target)[0]]
        if CLAUSE_BOUNDARY_RE.search(gap):
            continue  # Y in another clause: marker is not for Y
        if _CORRECTION_GAP_RE.match(gap):
            picked = target
            uncertain = False
        elif not CLAUSE_BOUNDARY_RE.search(
                text[span_of(before[-1])[1]:m.start()]):
            uncertain = True
    if picked is not None:
        return picked
    return None if uncertain else candidates[0]


def slot_source(text: str, raw: Any, span: tuple[int, int]) -> dict:
    """Ledger source for a rule-extracted mention: a value stated
    after a replacement marker is a user correction, recorded as
    such instead of plain rule extraction."""
    for m in _REPLACE_RE.finditer(text or ""):
        if m.start() > 0 and m.end() <= span[0] \
                and not replacement_marker_negated(text, m.start()) \
                and _CORRECTION_GAP_RE.match(text[m.end():span[0]]):
            return {"source": "user_correction", "raw_span": raw}
    return {"source": "rule", "raw_span": raw}


def mention_negated(text: str, idx: int, *, tight: bool = True) -> bool:
    """Negated mention via the unified negation scope in
    ``language.negation_scopes_mention`` -- coordinated scope
    ("不要明天和后天") and reassertion ("不是明天是后天") are
    shared by every slot type, not just enum (72f724a audit H1).
    Boolean switch words pass ``tight=False`` (wide) because
    "不要把灯打开" negates 打开 across the object phrase."""
    return negation_scopes_mention(text, idx, wide=not tight)


# ------------------------------------------------------- protected spans
# High-specificity entities whose interior digits/letters must never
# be re-sliced into other slots (blind test: plate 沪A12345 ->
# duration_months=12345, ticket WO9900 -> score=9900). Extraction
# masks these intervals first; ordinary numbers are only read from
# the unconsumed residual. A declared pattern may claim a whole
# entity. Protected spans never assign a value to a slot.
_PROTECTED_RES = (
    # mainland plate: province char + letter + 5-6 alnum
    re.compile(r"[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼]"
               r"[A-Z][A-Z0-9]{4,6}"),
    re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),                 # mobile
    re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),              # email
    re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{1,4}-?\d{3,}(?![A-Za-z0-9])"),
    re.compile(r"(?<![A-Za-z0-9])\d{6,}(?![A-Za-z0-9])"),     # long id
)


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


def mask_spans(text: str, spans: list[tuple[int, int]]) -> str:
    chars = list(text)
    for start, end in spans:
        for i in range(max(start, 0), min(end, len(chars))):
            chars[i] = " "
    return "".join(chars)


def inside_protected(
    span: tuple[int, int], protected: list[tuple[int, int]]
) -> bool:
    """True when span sits strictly inside a protected interval
    (a substring slice), not when it claims the whole entity."""
    return any(p[0] <= span[0] and span[1] <= p[1]
               and span != p for p in protected)


def crosses_alnum_boundary(text: str, span: tuple[int, int]) -> bool:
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


def bare_number_ok(slot, text: str, span: tuple[int, int],
                    awaiting_slot: Optional[str],
                    spec: Optional[IntentSpec] = None) -> bool:
    """Bind an unqualified number only with evidence from the schema or prompt.

    Evidence, in order: the schema-declared ``unit`` follows the
    number (and no sibling slot's unit does); money symbols; the
    focused slot-fill prompt is awaiting exactly this slot and the
    reply carries a single number; the reply is only the number;
    or the slot label precedes it. A multi-number reply to a
    focused prompt ("2小时，8个人" while awaiting party size)
    gives no per-number evidence without declared units, so it
    binds nothing here and falls to the LLM fill / next clarify
    instead of taking the first number. There is deliberately no
    built-in measure-word table -- units are schema data, not
    framework language rules."""
    head = text[:span[0]].rstrip()
    tail = text[span[1]:].lstrip()

    def matches_unit(unit: str) -> bool:
        # Optional Chinese classifier before a declared measure. Match
        # siblings with identical rules so the classifier cannot flip roles.
        return tail.startswith(unit) or (
            tail.startswith("个") and tail[1:].lstrip().startswith(unit))

    if spec is not None:
        sibling_units = [s.unit for s in spec.slots
                         if s.name != slot.name and s.unit]
        if any(matches_unit(u) for u in sibling_units):
            return False
    if slot.unit and matches_unit(slot.unit):
        return True
    if slot.type == "money" and (head.endswith(("￥", "¥", "$"))
                                 or tail.startswith(("元", "块", "美元", "欧元", "日元", "港币"))):
        return True
    if slot.name == awaiting_slot and \
            len(NUMBER_TOKEN.findall(text)) == 1:
        return True
    if not head and not tail.strip("。，！？,.!?"):
        return True
    prefix = head.rstrip(" ：:为是共约")
    return any(label and prefix.endswith(label) for label in (slot.description, slot.display_name))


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


# Parallel alternatives ("经济舱和商务舱都可以" / "明天或后天") name
# two values for one slot without choosing between them. Binding
# either by mention order is a coin flip dressed as extraction, so
# an ambiguous slot drops back to clarify -- for rule extraction
# and backend values alike. A later explicit selection ("选广州")
# or correction resolves the ambiguity and is not affected.
ALTERNATIVE_RE = re.compile(
    r"(都可以|都行|任选|随便|或者|(?<!算了)还是|或(?!许))")
SELECTION_RE = re.compile(r"(选|就要|决定|定为|改成|改为|换成|换到)")


def slot_mentions(slot, spec, text, now):
    """(value, span) for every un-negated mention of one slot."""
    mentions = []
    if slot.choices:
        surfaces = []
        for choice in slot.choices:
            surfaces.append((choice, choice))
            for alias in (slot.choice_aliases or {}).get(choice, []):
                surfaces.append((alias, choice))
        surfaces.sort(key=lambda item: -len(item[0]))
        lowered = text.lower()
        hits = []
        for surface, code in surfaces:
            start = 0
            while True:
                idx = lowered.find(surface.lower(), start)
                if idx < 0:
                    break
                if not mention_negated(text, idx):
                    hits.append((idx, code, surface))
                start = idx + len(surface)
        hits.sort(key=lambda h: (h[0], -len(h[2])))
        for idx, code, surface in hits:
            if mentions and idx < mentions[-1][1][1]:
                continue  # overlapping surface: longest already kept
            mentions.append((code, (idx, idx + len(surface))))
        return mentions
    if slot.pattern:
        pattern = slot.pattern
        if pattern.startswith("^") and pattern.endswith("$"):
            pattern = pattern[1:-1]
        pattern = _strip_word_boundaries(pattern)
        protected = protected_spans(text, now)
        for m in compile_pattern(pattern).finditer(text):
            named = m.groupdict().get(slot.name)
            if named:
                group, value = slot.name, named
            elif m.groups():
                group, value = 1, m.group(1)
            else:
                group, value = 0, m.group(0)
            if not value:
                continue
            span = m.span(group)
            if (inside_protected(span, protected)
                    or crosses_alnum_boundary(text, span)
                    or mention_negated(text, span[0])):
                continue
            mentions.append((value.strip(), span))
        return mentions
    if slot.type == "boolean":
        for words, polarity in (
                (("开启", "打开", "启用", "允许"), True),
                (("关闭", "关掉", "关上", "禁用", "禁止"), False)):
            for word in words:
                start = 0
                while True:
                    idx = text.find(word, start)
                    if idx < 0:
                        break
                    negated = mention_negated(text, idx, tight=False)
                    mentions.append(
                        (polarity != negated, (idx, idx + len(word))))
                    start = idx + len(word)
        return sorted(mentions, key=lambda item: item[1][0])
    if slot.type in ("number", "integer", "money"):
        masked = mask_spans(text, protected_spans(text, now))
        for m in NUMBER_TOKEN.finditer(masked):
            if mention_negated(text, m.start()):
                continue
            value, ok = normalize_value(slot.type, m.group(), now)
            if ok and bare_number_ok(slot, text, m.span(), None, spec):
                mentions.append((value, m.span()))
        return mentions
    if slot.type in ("date", "time", "datetime"):
        offset = 0
        while offset < len(text):
            typed = extract_typed(slot.type, text[offset:], now)
            if typed is None:
                break
            value, _raw, span = typed
            span = (span[0] + offset, span[1] + offset)
            if span[1] <= offset:
                break
            if not mention_negated(text, span[0]):
                mentions.append((value, span))
            offset = span[1]
    return mentions


def ambiguous_slots(spec: IntentSpec, text: str,
                    now: Optional[datetime] = None) -> set[str]:
    """Slots with two distinct values offered as alternatives in
    one clause and no later explicit selection. Empty unless an
    alternative marker is present, so the common path pays one
    regex scan only."""
    text = text or ""
    if not ALTERNATIVE_RE.search(text):
        return set()
    clauses = []
    start = 0
    for m in CLAUSE_BOUNDARY_RE.finditer(text):
        clauses.append((start, m.start()))
        start = m.end()
    clauses.append((start, len(text)))
    ambiguous = set()
    for slot in spec.slots:
        mentions = slot_mentions(slot, spec, text, now)
        if len({value for value, _span in mentions}) < 2:
            continue
        for clause_start, clause_end in clauses:
            clause = text[clause_start:clause_end]
            if not ALTERNATIVE_RE.search(clause):
                continue
            in_clause = [value for value, span in mentions
                         if clause_start <= span[0] < clause_end]
            if len(set(in_clause)) < 2:
                continue
            # A selection after this clause that names a value of
            # this slot resolves the alternative ("深圳或广州，
            # 选广州"); without one the slot stays ambiguous.
            resolved = False
            for marker in SELECTION_RE.finditer(text, clause_end):
                if any(0 <= span[0] - marker.end() <= 6
                       for _value, span in mentions):
                    resolved = True
                    break
            if not resolved:
                ambiguous.add(slot.name)
            break
    return ambiguous


def slot_raw_strings(detailed: dict[str, tuple[Any, Any, Any]]) -> dict[str, str]:
    return {
        k: str(raw) for k, (val, raw, _span) in detailed.items()
        if raw is not None and raw != val
    }


def extract_slots(
    spec: IntentSpec, text: str, now: Optional[datetime] = None
) -> dict[str, Any]:
    return {name: value for name, (value, _raw, _span) in
            extract_slots_detailed(spec, text, now).items()}


def extract_slots_detailed(
    spec: IntentSpec, text: str, now: Optional[datetime] = None,
    *, awaiting_slot: Optional[str] = None,
    exclude: frozenset[str] = frozenset(),
) -> dict[str, tuple[Any, Any, tuple[int, int]]]:
    """{slot: (normalized_value, raw_fragment, span)}.

    Explicit patterns take precedence. Without a pattern, use declared
    choices or a type extractor. A parameter name never selects a parser.
    """
    found: dict[str, tuple[Any, Any, tuple[int, int]]] = {}
    protected = protected_spans(text, now)
    masked = mask_spans(text, protected)
    for slot in spec.slots:
        if slot.name in exclude:
            continue
        raw: Optional[str] = None
        span: Optional[tuple[int, int]] = None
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
            pattern = _strip_word_boundaries(pattern)
            # Scan every match position: a negated/protected first
            # match ("不要查AB123456，查CD654321") must not hide a
            # later valid one; a correction ("AB123456改成CD654321")
            # binds the replacement, not the first mention.
            pattern_candidates = []
            for m in compile_pattern(pattern).finditer(text):
                named = m.groupdict().get(slot.name)
                if named:
                    group: int | str = slot.name
                    value = named
                elif m.groups():
                    group = 1
                    value = m.group(1)
                else:
                    group = 0
                    value = m.group(0)
                if not value:
                    continue
                cand_raw, cand_span = value.strip(), m.span(group)
                if (inside_protected(cand_span, protected)
                        or crosses_alnum_boundary(text, cand_span)
                        or mention_negated(text, cand_span[0])):
                    continue
                if (slot.type in ("number", "integer", "money")
                        and m.group(0).strip() == cand_raw
                        and not bare_number_ok(slot, text, cand_span, awaiting_slot, spec)):
                    # A pattern matching only digits gives no binding evidence.
                    continue
                pattern_candidates.append((cand_raw, cand_span))
            if pattern_candidates:
                picked = correction_pick(
                    pattern_candidates, text, lambda c: c[1])
                if picked is not None:
                    raw, span = picked
        if raw is None and slot.pattern:
            # A reply may use a relative date while the tool expects ISO text.
            # Only accept the normalized form if it satisfies the declared pattern.
            if awaiting_slot and slot.type in ("date", "time", "datetime"):
                typed = extract_typed(slot.type, text, now)
                if typed and compile_pattern(slot.pattern).fullmatch(typed[0]):
                    found[slot.name] = typed
            continue
        if raw is None and slot.type == "boolean" and sum(
                1 for s in spec.slots if s.type == "boolean") == 1:
            # Single boolean switch slot: explicit switch words
            # with polarity flipped by a preceding negation
            # ("不要开启" -> False, never True). Conflicting
            # polarities bind only when a negation/correction is
            # present, and then the last mention wins.
            occurrences = []
            for words, polarity in (
                    (("开启", "打开", "启用", "允许"), True),
                    (("关闭", "关掉", "关上", "禁用", "禁止"), False)):
                for word in words:
                    start = 0
                    while True:
                        idx = text.find(word, start)
                        if idx < 0:
                            break
                        negated = mention_negated(text, idx, tight=False)
                        occurrences.append(
                            (idx, polarity != negated, word, negated))
                        start = idx + len(word)
            # "不允许" contains 允许 negated -> False via the flip.
            occurrences.sort()
            if occurrences:
                values = {v for _i, v, _w, _n in occurrences}
                if len(values) == 1:
                    idx, value, word, _n = occurrences[0]
                    found[slot.name] = (value, word,
                                        (idx, idx + len(word)))
                    continue
                if any(n for _i, _v, _w, n in occurrences) \
                        or has_correction(text):
                    idx, value, word, _n = occurrences[-1]
                    found[slot.name] = (value, word,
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
            # All occurrences, negated mentions excluded: in
            # "不要去北京，去上海" 北京 is the rejected value and
            # must never bind. Distinct surviving codes resolve
            # to the last mention (correction convention).
            hits = []
            for surface, code in surfaces:
                start = 0
                while True:
                    idx = lowered.find(surface.lower(), start)
                    if idx < 0:
                        break
                    if not mention_negated(text, idx):
                        hits.append((idx, code, surface))
                    start = idx + len(surface)
            # Overlapping surfaces at one position: longest wins.
            hits.sort(key=lambda h: (h[0], -len(h[2])))
            deduped: list[tuple[int, str, str]] = []
            for hit in hits:
                if deduped and hit[0] < deduped[-1][0] + len(deduped[-1][2]):
                    continue
                deduped.append(hit)
            if deduped:
                idx, code, surface = deduped[-1]
                found[slot.name] = (
                    code, text[idx:idx + len(surface)],
                    (idx, idx + len(surface)))
                continue
        if raw is not None and span is not None:
            if slot.choices:
                choice_code = slot.canonical_choice(raw)
                if choice_code is not None:
                    found[slot.name] = (choice_code, raw, span)
                    continue
            normalized, ok = normalize_value(slot.type, raw, now)
            if ok:
                found[slot.name] = (normalized, raw, span)
                continue
            # A failed conversion must not satisfy a typed parameter.
            continue
        if slot.type not in ("string", "enum"):
            typed = typed_masked(slot, text, masked, now, awaiting_slot, spec)
            if typed is not None:
                found[slot.name] = typed
    if not found:
        return {}
    # Negated mentions never bind (boolean polarity already
    # flipped above): "不是明天" must not fill date=明天.
    slot_types = {s.name: s.type for s in spec.slots}
    found = {
        name: item for name, item in found.items()
        if slot_types.get(name) == "boolean"
        or not mention_negated(text, item[2][0])
    }
    # Same-type conflict guard: one literal span claimed by two
    # slots (two dates, two numbers) cannot be assigned by rules.
    # Drop the whole conflicting group -- the single-schema LLM
    # fill or the next clarify question decides -- unless the
    # focused prompt is awaiting one of them.
    span_owners: dict[tuple[int, int], list[str]] = {}
    for name, (_v, _r, span) in found.items():
        span_owners.setdefault(span, []).append(name)
    for _span, owners in span_owners.items():
        if len(owners) > 1:
            keep = awaiting_slot if awaiting_slot in owners else None
            for name in owners:
                if name != keep:
                    found.pop(name, None)
    # Parallel alternatives bind neither value (see
    # ambiguous_slots): the slot reads as missing and clarifies.
    ambiguous = ambiguous_slots(spec, text, now)
    # Schema constraints filter at extraction too: an out-of-range
    # value is missing, not a fill.
    return {
        name: item for name, item in found.items()
        if name not in ambiguous and _constraint_ok(
            next(s for s in spec.slots if s.name == name), item[0])
    }


def typed_masked(slot, text, masked, now, awaiting_slot=None, spec=None):
    """Typed extraction on the protected-masked residual for
    numeric slots (date/time slots claim their own spans), plus
    a bare-number gate."""
    source = masked if slot.type in ("number", "integer", "money") \
        else text
    if slot.type in ("number", "integer", "money"):
        # Scan every number token: with same-type siblings the
        # anchored one (unit/label) may not be the first number;
        # a correction ("3个人改成5个人") binds the replacement.
        candidates = []
        for m in NUMBER_TOKEN.finditer(source):
            if mention_negated(text, m.start()):
                continue
            value, ok = normalize_value(slot.type, m.group(), now)
            if ok and bare_number_ok(slot, text, m.span(),
                                      awaiting_slot, spec):
                candidates.append((value, m.group(), m.span()))
        picked = correction_pick(candidates, text, lambda c: c[2])
        # Repeated measures can describe different roles. Without an
        # explicit replacement, leave assignment to the semantic backend.
        if (picked and slot.type != "money" and slot.unit
                and len({c[0] for c in candidates}) > 1
                and slot_source(text, picked[1], picked[2])["source"] != "user_correction"):
            return None
        return picked
    # Date/time/datetime: skip negated mentions ("不是明天是后天"
    # -> 后天); a correction ("明天改成后天") binds the replacement
    # instead of the first surviving mention.
    candidates = []
    offset = 0
    while offset < len(source):
        typed = extract_typed(slot.type, source[offset:], now)
        if typed is None:
            break
        value, raw, span = typed
        span = (span[0] + offset, span[1] + offset)
        if span[1] <= offset:
            break
        if not mention_negated(text, span[0]):
            candidates.append((value, raw, span))
        offset = span[1]
    return correction_pick(candidates, text, lambda c: c[2])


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


def validate_slots(spec: IntentSpec, slots: dict[str, Any]) -> dict[str, Any]:
    """Drop slots that are not declared, not plain scalars, empty, or
    outside allowed choices. Enum aliases normalize to their code
    here (校验前归一), and schema defaults fill absent defaulted
    slots. (Pattern/grounding checks for backend-supplied values
    live in grounding.ground_backend_slots.)"""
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
        # schema default counts as filled only on explicit
        # allow_default opt-in (importer sets it for defaults
        # declared in the tool schema itself).
        if slot.name not in clean and slot.default is not None \
                and slot.allow_default:
            if slot.choices:
                code = slot.canonical_choice(slot.default)
                if code is not None:
                    clean[slot.name] = code
            elif is_scalar(slot.default):
                value = slot.default.strip() if isinstance(slot.default, str) else slot.default
                if _constraint_ok(slot, value):
                    clean[slot.name] = value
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
                    re.fullmatch(_strip_word_boundaries(pattern),
                                 value.strip()))
        except re.error:
            ok = True  # broken pattern is a config error, not user's
        if not ok:
            # Extraction-style patterns with literal context
            # OUTSIDE a capture group （调到(\d+)) describe the
            # utterance, not the value; only those are exempt.
            # A pattern with no capture group (DOC-\d+) is
            # value-shaped: its literal prefix is part of the
            # value contract, and XYZ-123 must not pass it.
            outside_group = re.sub(
                r"\\.|\((?:\?P<[^>]+>|\?[:=!]|\?<[=!])?.*?\)|\[.*?\]",
                "", pattern)
            has_capture = bool(re.search(
                r"(?<!\\)\((?!\?[:=!]|\?<[=!])", pattern))
            if anchored or not has_capture or not re.search(
                    r"[\u4e00-\u9fffA-Za-z]", outside_group):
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


def missing_required(spec: IntentSpec, slots: dict[str, Any]) -> list[str]:
    missing = [s.name for s in spec.required_slots() if s.name not in slots]
    # Sufficiency contract: a filled slot whose
    # declared companions are all absent is not executable --
    # clarify for a companion instead of executing thin
    # (reminder content with no time/location). Host declares,
    # framework enforces; no length/thinness guessing.
    for s in spec.slots:
        companions = getattr(s, "requires_any_of", None) or []
        if companions and s.name in slots and not any(
                c in slots for c in companions):
            for c in companions:
                if c not in missing:
                    missing.append(c)
    # Deterministic thin-value floor: a semantic required string
    # slot whose value is exactly one of the tool's own trigger
    # keywords/examples carries zero information beyond the
    # trigger itself (content="开会" from "提醒我开会" when 开会
    # is a keyword) -- treat as missing, clarify. Only this
    # exact-equality shape; short-but-real values pass.
    triggers = {t.strip() for t in
                list(spec.keywords or []) + list(spec.examples or [])
                if isinstance(t, str) and t.strip()}
    for s in spec.required_slots():
        v = slots.get(s.name)
        if (isinstance(v, str) and s.type == "string"
                and s.free_text and not s.pattern and not s.choices
                and v.strip() in triggers
                and s.name not in missing):
            missing.append(s.name)
            # Remove the thin value: clarify state must not carry
            # a filled awaiting_slot, or the refill reply is
            # rejected as invalid pending slot.
            del slots[s.name]
    return missing
