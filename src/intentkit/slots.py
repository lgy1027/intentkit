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
from .normalize import extract_typed, normalize_value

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
    for slot in spec.slots:
        raw: Optional[str] = None
        span: Optional[tuple[int, int]] = None
        if slot.pattern:
            m = compile_pattern(slot.pattern).search(text)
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
            typed = extract_typed(slot.type, text, now) \
                if slot.type not in ("string", "enum") else None
            if typed is not None:
                found[slot.name] = typed
            else:
                found[slot.name] = (raw, raw, span)  # type: ignore[arg-type]
            continue
        if slot.type not in ("string", "enum"):
            typed = extract_typed(slot.type, text, now)
            if typed is not None:
                found[slot.name] = typed
    return found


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
        clean[name] = value.strip() if isinstance(value, str) else value
    for slot in spec.slots:
        if slot.name not in clean and slot.default is not None:
            if slot.choices:
                code = slot.canonical_choice(slot.default)
                if code is not None:
                    clean[slot.name] = code
            elif is_scalar(slot.default):
                clean[slot.name] = slot.default
    return clean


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

    def in_text(fragment: Any) -> bool:
        compact = re.sub(r"\s+", "", str(fragment)).lower()
        return bool(compact) and compact in compact_text

    kept: dict[str, Any] = {}
    kept_raw: dict[str, Any] = {}
    dropped: list[str] = []
    for name, value in (backend_slots or {}).items():
        slot = declared.get(name)
        if slot is None:
            continue
        raw = (backend_raw or {}).get(name)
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
            typed = extract_typed(slot.type, text, now)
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

