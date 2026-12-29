"""Check model-proposed slot values against the original utterance."""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Optional

from .models import IntentSpec
from .normalize import NUMBER_TOKEN, find_date, find_time, normalize_value
from .slots import (
    ALTERNATIVE_RE,
    CLAUSE_BOUNDARY_RE,
    SELECTION_RE,
    ambiguous_slots,
    bare_number_ok,
    correction_pick,
    crosses_alnum_boundary,
    hard_validate_value,
    inside_protected,
    is_scalar,
    mask_spans,
    mention_negated,
    protected_spans,
    slot_mentions,
    slot_source,
    typed_masked,
)


def parse_slot_values(raw_slots: Any) -> tuple[dict, dict]:
    """Read scalar or {raw, value} slots from either response shape."""
    slots: dict = {}
    slots_raw: dict = {}
    if isinstance(raw_slots, dict):
        for key, value in raw_slots.items():
            if not isinstance(key, str):
                continue
            if isinstance(value, dict):
                # Typed slot {"raw": 原话片段, "value": 规范化值}.
                # Both must be plain scalars; anything else is
                # dropped whole.
                raw_frag, inner = value.get("raw"), value.get("value")
                if is_scalar(inner) and isinstance(raw_frag, str) \
                        and raw_frag.strip():
                    slots[key] = inner.strip() \
                        if isinstance(inner, str) else inner
                    slots_raw[key] = raw_frag.strip()
                continue
            if is_scalar(value):
                slots[key] = value.strip() if isinstance(value, str) else value
    return slots, slots_raw


def ground_backend_slots(
    spec: IntentSpec, backend_slots: dict[str, Any],
    backend_raw: dict[str, Any], text: str,
    now: Optional[datetime] = None, *, awaiting_slot: Optional[str] = None,
    confirm_money: bool = False,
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
    - choices slots: code/alias surface form must appear
      un-negated in the text (membership alone is not grounding),
      and a raw fragment must canonicalize to the same code.
    - booleans: polarity evidence matching the value is required
      (switch word with negation flip, raw yes/no, or an awaited
      whole-reply yes/no).
    - a matching pattern alone is not evidence of a user-provided value.
    - free-text / plain slots: value must appear in the text
      (whitespace-insensitive).
    """
    declared = {s.name: s for s in spec.slots}
    compact_text = re.sub(r"\s+", "", text).lower()
    protected = protected_spans(text, now)
    # Parallel alternatives: a backend pick between two offered
    # values is still a guess, however well grounded each side is.
    ambiguous = ambiguous_slots(spec, text, now)

    def alternative_unresolved(slot, value, raw) -> bool:
        """Free-text value offered as one side of an alternative
        ("去深圳或广州都可以") with no later selection of it.
        Mentions cannot be enumerated for a patternless string
        slot, so the value's own clause carries the evidence."""
        if slot.choices or slot.type not in ("string", "enum"):
            return False
        frag = str(raw if raw is not None else value).strip()
        if not frag:
            return False
        alternative = ALTERNATIVE_RE.search(text)
        if alternative and re.search(
                SELECTION_RE.pattern + r"\s*" + re.escape(frag),
                text[alternative.end():], re.IGNORECASE):
            return False  # selected by name after the alternative
        start = 0
        while True:
            idx = text.lower().find(frag.lower(), start)
            if idx < 0:
                return False
            start = idx + len(frag)
            if mention_negated(text, idx):
                continue
            clause_start = max(
                (m.end() for m in CLAUSE_BOUNDARY_RE.finditer(
                    text, 0, idx)), default=0)
            boundary = CLAUSE_BOUNDARY_RE.search(text, idx)
            clause_end = boundary.start() if boundary else len(text)
            clause = text[clause_start:clause_end]
            markers = [m for m in ALTERNATIVE_RE.finditer(clause)
                       if not (idx - clause_start <= m.start()
                               < idx - clause_start + len(frag))]
            if markers:
                return True

    def in_text(fragment: Any) -> bool:
        compact = re.sub(r"\s+", "", str(fragment)).lower()
        return bool(compact) and compact in compact_text

    # Compact-text index -> original-text index, so a whitespace-
    # insensitive match can still be checked for a negated mention.
    _compact_index = [i for i, ch in enumerate(text)
                      if not ch.isspace()]

    def in_text_unnegated(fragment: Any) -> bool:
        """Fragment occurs in the text at least once un-negated.
        Membership alone is not grounding for plain/string slots
        either: "不要去北京" must not ground city=北京 (the enum
        path already required this; string/typed paths did not)."""
        compact = re.sub(r"\s+", "", str(fragment)).lower()
        if not compact:
            return False
        start = 0
        while True:
            idx = compact_text.find(compact, start)
            if idx < 0:
                return False
            orig = _compact_index[idx] if idx < len(_compact_index) \
                else len(text)
            if not mention_negated(text, orig):
                return True
            start = idx + len(compact)

    def sliced(fragment: Any) -> bool:
        """Backend value cut out of a protected entity / across an
        alphanumeric boundary (score=9900 from WO9900, ticket=工单WO).
        Whole entities are allowed regardless of parameter name."""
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
        # Single CJK char cut out of a longer word （京 from 北京）:
        # adjacent CJK on either side means it was sliced, not
        # said as a value. A bare one-char reply still grounds.
        if len(frag) == 1 and re.search(r"[\u4e00-\u9fff]", frag):
            before = text[idx - 1] if idx > 0 else ""
            after = text[idx + 1] if idx + 1 < len(text) else ""
            if re.search(r"[\u4e00-\u9fff]", before + after):
                return True
        span = (idx, idx + len(frag))
        return (inside_protected(span, protected)
                or crosses_alnum_boundary(text, span))

    def enum_grounded(slot, value: Any, raw: Any) -> bool:
        """Choice membership is not grounding: the code or one of
        its aliases must appear (un-negated) in the text, or the
        raw fragment in the text must canonicalize to the value."""
        code = slot.canonical_choice(value)
        if code is None:
            return False
        if raw is not None and slot.canonical_choice(raw) == code:
            # Raw shortcut must check negation scope too: raw
            # "经济舱" inside "不要经济舱" is rejected evidence,
            # not grounding.
            frag = str(raw).strip().lower()
            start = 0
            while frag:
                idx = text.lower().find(frag, start)
                if idx < 0:
                    break
                if not mention_negated(text, idx):
                    return True
                start = idx + len(frag)
        surfaces = [code, *(slot.choice_aliases or {}).get(code, [])]
        lowered = text.lower()
        for surface in surfaces:
            start = 0
            while True:
                idx = lowered.find(str(surface).lower(), start)
                if idx < 0:
                    break
                if not mention_negated(text, idx):
                    return True
                start = idx + len(str(surface))
        return False

    def bool_grounded(value: Any, raw: Any,
                      awaiting: Optional[str], name: str) -> bool:
        """A boolean needs polarity evidence matching its value:
        a switch word (negation flips it), a raw fragment that
        parses to the value, or -- only when this slot is being
        awaited -- a whole-reply yes/no."""
        if not isinstance(value, bool):
            parsed, ok = normalize_value("boolean", value, now)
            if not ok:
                return False
            value = parsed
        if raw is not None and in_text(raw):
            parsed, ok = normalize_value("boolean", raw, now)
            if ok:
                # Raw "需要" inside "不需要餐食" is evidence for
                # False, not True: negation flips raw polarity.
                frag = str(raw).strip()
                start = 0
                while frag:
                    idx = text.find(frag, start)
                    if idx < 0:
                        break
                    negated = mention_negated(text, idx, tight=False)
                    if (parsed != negated) == value:
                        return True
                    start = idx + len(frag)
        for words, polarity in (
                (("开启", "打开", "启用", "允许"), True),
                (("关闭", "关掉", "关上", "禁用", "禁止"), False)):
            for word in words:
                start = 0
                while True:
                    idx = text.find(word, start)
                    if idx < 0:
                        break
                    if (polarity != mention_negated(text, idx, tight=False)) == value:
                        return True
                    start = idx + len(word)
        if awaiting == name:
            parsed, ok = normalize_value("boolean", text.strip(), now)
            return bool(ok and parsed == value)
        return False

    kept: dict[str, Any] = {}
    kept_raw: dict[str, Any] = {}
    dropped: list[str] = []
    for name, value in (backend_slots or {}).items():
        slot = declared.get(name)
        if slot is None:
            continue
        raw = (backend_raw or {}).get(name)
        if name in ambiguous \
                or alternative_unresolved(slot, value, raw):
            dropped.append(name)
            continue
        if sliced(raw if raw is not None else value) \
                or not hard_validate_value(slot, value, now):
            dropped.append(name)
            continue
        if slot.type in ("integer", "number", "money"):
            # Schema conflict guard: a backend echo of a number may
            # not bypass the binding-evidence gate. With a sibling
            # numeric slot present, an unanchored number (no unit /
            # label / money symbol) is ambiguous by construction.
            # The focused prompt counts as evidence only for a
            # single-number reply (see bare_number_ok), so a
            # multi-number reply cannot smuggle a misbinding in
            # through the LLM fill either.
            number = normalize_value(slot.type, value, now)[0]
            siblings = [s for s in spec.slots if s.name != name
                        and s.type in ("integer", "number", "money")]
            # A single, verbatim amount followed by a recipient phrase can
            # be shown for explicit confirmation. Never infer a currency
            # from an unrelated count, identifier, or a second number.
            tokens = list(NUMBER_TOKEN.finditer(text))
            review_amount = (
                confirm_money and spec.risk == "high" and slot.type == "money"
                and not siblings and len(tokens) == 1 and tokens[0].group() == raw
                and in_text_unnegated(raw)
                and normalize_value("money", raw, now) == (number, True)
                and re.match(r"\s*(?:给|至|到|to\b)", text[tokens[0].end():], re.I)
            )
            if (slot.type != "money" and slot.unit and not slot.pattern
                    and len(tokens) > 1):
                mentions = slot_mentions(slot, spec, text, now)
                if len({v for v, _ in mentions}) > 1:
                    chosen = correction_pick(mentions, text, lambda c: c[1])
                    if chosen and slot_source(text, "", chosen[1])["source"] == "user_correction":
                        if number != chosen[0]:
                            dropped.append(name)
                            continue
                    elif not (spec.risk == "low" and isinstance(raw, str)
                              and raw.strip().endswith(slot.unit) and in_text_unnegated(raw)):
                        dropped.append(name)
                        continue
            if not review_amount and any(
                    normalize_value(slot.type, m.group(), now)[0] == number
                    and not bare_number_ok(slot, text, m.span(), awaiting_slot, spec)
                    and (siblings or text[m.end():].strip("。，！？,.!?"))
                    for m in tokens):
                dropped.append(name)
                continue
        if slot.type in ("string", "enum") and not slot.choices \
                and slot.inheritable:
            # A date/time expression is not an inheritable entity:
            # "明天呢" must not fill city=明天 over the inherited
            # value. Strong-format spans belong to typed slots;
            # ordinary free-text (content/time_text) is untouched.
            frag = str(raw if raw is not None else value).strip()
            core = frag.rstrip("呢吧啊呀哦")
            fd = find_date(core, (now or datetime.now()).date())
            ft = find_time(core)
            spans = [x[1] for x in (fd, ft) if x]
            if spans and min(a for a, _ in spans) == 0 and \
                    max(b for _, b in spans) >= len(core):
                dropped.append(name)
                continue
        if raw is not None and in_text_unnegated(raw):
            if slot.choices:
                # Raw/value must agree: raw=经济舱 cannot ground
                # value=business.
                if not enum_grounded(slot, value, raw):
                    dropped.append(name)
                    continue
                kept[name] = slot.canonical_choice(value)
            elif slot.type == "boolean":
                if not bool_grounded(value, raw, awaiting_slot, name):
                    dropped.append(name)
                    continue
                kept[name] = normalize_value("boolean", value, now)[0]
            elif slot.type not in ("string", "enum"):
                # Reparse the cited quantity, not a different mention in the
                # sentence. The measure belongs to the schema, not a global
                # suffix list. Keep the full raw fragment for provenance.
                literal = raw
                if (slot.type in ("integer", "number") and slot.unit
                        and isinstance(raw, str) and raw.strip().endswith(slot.unit)):
                    quantity = raw.strip().removesuffix(slot.unit).rstrip()
                    literal = quantity.removesuffix("个").rstrip()
                normalized, ok = normalize_value(slot.type, literal, now)
                if ok:
                    kept[name] = normalized
                elif in_text_unnegated(value):
                    # Raw fragment does not parse as the slot type:
                    # trust the backend value only when the value
                    # itself is said in the text, never on an
                    # unparseable raw alone (raw=abc, amount=500).
                    kept[name] = value
                else:
                    dropped.append(name)
                    continue
            elif in_text_unnegated(value) and (
                    str(value).strip() == str(raw).strip()
                    or str(value).strip() in str(raw).strip()):
                # Raw/value must agree: raw=上海 cannot ground
                # value=北京 just because 北京 also appears in the
                # text. The value may be a trimmed sub-span of the
                # raw fragment （去上海 -> 上海）, never a different
                # mention.
                kept[name] = value
            else:
                dropped.append(name)
                continue
            kept_raw[name] = raw
            continue
        if slot.choices:
            if enum_grounded(slot, value, raw):
                kept[name] = slot.canonical_choice(value)
            else:
                dropped.append(name)
            continue
        if slot.type == "boolean" or isinstance(value, bool):
            if bool_grounded(value, raw, awaiting_slot, name):
                kept[name] = normalize_value("boolean", value, now)[0]
            else:
                dropped.append(name)
            continue
        if in_text_unnegated(value):
            kept[name] = value
            continue
        if slot.type not in ("string", "enum"):
            typed = typed_masked(
                slot, text, mask_spans(text, protected), now, awaiting_slot, spec)
            normalized, ok = normalize_value(
                slot.type, value, now)
            if typed is not None and ok and typed[0] == normalized:
                kept[name] = normalized
                kept_raw[name] = typed[1]
                continue
        dropped.append(name)
    # One raw fragment assigned to two slots is an unresolved
    # same-type conflict, not two fills (non-destructive merge:
    # drop both, clarify/LLM decides; awaiting slot keeps its own).
    raw_owners: dict[str, list[str]] = {}
    for name, raw in kept_raw.items():
        raw_owners.setdefault(str(raw), []).append(name)
    for owners in raw_owners.values():
        if len(owners) > 1:
            for name in owners:
                if name != awaiting_slot:
                    kept.pop(name, None)
                    kept_raw.pop(name, None)
                    dropped.append(name)
    return kept, kept_raw, dropped
