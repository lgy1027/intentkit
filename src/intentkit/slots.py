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

from .language import negation_scopes_mention, replacement_marker_negated
from .models import IntentSpec
from .normalize import _NUMBER_TOKEN, extract_typed, find_date, find_time, normalize_value

# Explicit correction markers: the user's latest stated value wins
# over rule/prior values (audit 2026-12-24 high-severity #1).
CORRECTION_RE = re.compile(r"(不要|不是|别|改成|改为|换成|换到|纠正|更正)")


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
_REPLACE_RE = re.compile(r"(改成|改为|换成|换到|纠正|更正)")


_CLAUSE_BOUNDARY_RE = re.compile(r"[，。；;！？!?\n]")
# Gap allowed between a replacement marker and its target value:
# function words only. A content gap ("改成商务舱后天") means the
# marker is correcting some other slot, not this one.
_CORRECTION_GAP_RE = re.compile(
    r"^(?:的|了|到|为|是|就|嗯|啊|吧|新|一共|总共|合计|共计)*$")


def _correction_pick(candidates, text: str, span_of):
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
        if _CLAUSE_BOUNDARY_RE.search(gap):
            continue  # Y in another clause: marker is not for Y
        if _CORRECTION_GAP_RE.match(gap):
            picked = target
            uncertain = False
        elif not _CLAUSE_BOUNDARY_RE.search(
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


def _mention_negated(text: str, idx: int, *, tight: bool = True) -> bool:
    """Negated mention via the unified negation scope in
    ``language.negation_scopes_mention`` -- coordinated scope
    ("不要明天和后天") and reassertion ("不是明天是后天") are
    shared by every slot type, not just enum (72f724a audit H1).
    Boolean switch words pass ``tight=False`` (wide) because
    "不要把灯打开" negates 打开 across the object phrase."""
    return negation_scopes_mention(text, idx, wide=not tight)


# Enum mentions use the same unified scope; kept as a named
# alias so choice call sites read as before.
_enum_mention_negated = _mention_negated


# Catastrophic backtracking (ReDoS): Python's re has no timeout, so
# dangerous shapes are rejected at load time instead of being
# discovered as a production DoS. A single regex over the pattern
# text only catches (a+)+; it misses ((a+))+, (a?)+, (a{1,3})+ and
# overlapping alternation under a quantifier, (a|aa)+$ -- the audit
# 2026-12-24 bypass. So walk the parsed AST instead and reject,
# fail-closed:
#   * a repeat (max > 1) whose body contains a non-exact inner
#     repeat (a?, a{1,3}, a+, ...) at any nesting depth;
#   * a repeat whose body contains an alternation with a nullable
#     branch or branches whose first-sets overlap ((a|aa)+,
#     (a+|aa)+); disjoint branches ((foo|bar)+) stay legal;
#   * adjacent repeats with overlapping first-sets (a*a*, .*.*).
# Exact inner repeats ((\d{4}-)+) and unquantified alternation
# ((明天|后天)) are deterministic enough and stay legal.
_NESTED_QUANTIFIER = re.compile(r"\([^()]*[+*][^()]*\)\s*(?:[+*]|\{\d)")
_REPEAT_OPS = frozenset({
    "MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT", "REPEAT",
    "MAX_REPEAT_ONE", "MIN_REPEAT_ONE", "POSSESSIVE_REPEAT_ONE",
    "REPEAT_ONE",
})


def _op_name(op: Any) -> str:
    return getattr(op, "name", None) or str(op)


def _sub_sequences(op: str, arg: Any) -> list:
    """Child node sequences of an AST node (empty for atoms)."""
    if op in _REPEAT_OPS or op in ("ASSERT", "ASSERT_NOT"):
        return [arg[-1]]
    if op == "SUBPATTERN" or op == "ATOMIC_GROUP":
        return [arg[-1]]
    if op == "BRANCH":
        return list(arg[1])
    if op == "GROUPREF_EXISTS":
        return [seq for seq in arg[1:] if seq]
    return []


def _nullable_seq(seq: Any) -> bool:
    return all(_nullable_node(op, arg) for op, arg in seq)


def _nullable_node(op: Any, arg: Any) -> bool:
    name = _op_name(op)
    if name in _REPEAT_OPS:
        return arg[0] == 0 or _nullable_seq(arg[-1])
    if name == "BRANCH":
        return any(_nullable_seq(branch) for branch in arg[1])
    if name in ("SUBPATTERN", "ATOMIC_GROUP"):
        return _nullable_seq(arg[-1])
    if name in ("ASSERT", "ASSERT_NOT", "AT"):
        return True
    return False


def _first_seq(seq: Any) -> list:
    out: list = []
    for op, arg in seq:
        out.extend(_first_node(op, arg))
        if not _nullable_node(op, arg):
            break
    return out


def _first_node(op: Any, arg: Any) -> list:
    name = _op_name(op)
    if name == "LITERAL":
        return [("lit", arg)]
    if name == "NOT_LITERAL":
        return [("notlit", arg)]
    if name in ("ANY", "ANY_ALL"):
        return [("any", None)]
    if name == "IN":
        negated = bool(arg) and _op_name(arg[0][0]) == "NEGATE"
        return [("in", tuple(arg[1:] if negated else arg), negated)]
    if name == "CATEGORY":
        return [("cat", _op_name(arg))]
    if name in _REPEAT_OPS or name in ("SUBPATTERN", "ATOMIC_GROUP"):
        return _first_seq(arg[-1])
    if name == "BRANCH":
        out: list = []
        for branch in arg[1]:
            out.extend(_first_seq(branch))
        return out
    if name in ("ASSERT", "ASSERT_NOT", "AT"):
        return []
    return [("unknown", None)]


def _category_matches(category: str, ch: str) -> Optional[bool]:
    base = category.removeprefix("CATEGORY_")
    for prefix in ("UNI_", "LOCALE_"):
        base = base.removeprefix(prefix)
    if base == "DIGIT":
        return ch.isdigit()
    if base == "NOT_DIGIT":
        return not ch.isdigit()
    if base == "WORD":
        return ch == "_" or ch.isalnum()
    if base == "NOT_WORD":
        return not (ch == "_" or ch.isalnum())
    if base == "SPACE":
        return ch.isspace()
    if base == "NOT_SPACE":
        return not ch.isspace()
    if base == "LINEBREAK":
        return ch in "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"
    if base == "NOT_LINEBREAK":
        return ch not in "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"
    return None


def _in_contains(items: tuple, code: int) -> Optional[bool]:
    """Whether a literal is in a character class; None = unknown."""
    chars = {chr(code), chr(code).lower(), chr(code).upper()}
    for item_op, item_arg in items:
        name = _op_name(item_op)
        if name == "LITERAL" and any(ord(c) == item_arg for c in chars):
            return True
        if name == "RANGE" and any(
                item_arg[0] <= ord(c) <= item_arg[1] for c in chars):
            return True
        if name == "CATEGORY":
            matched = _category_matches(_op_name(item_arg), chr(code))
            if matched:
                return True
            if matched is None:
                return None
        if name not in ("LITERAL", "RANGE", "CATEGORY"):
            return None
    return False


_CATEGORY_DISJOINT = frozenset({
    frozenset(pair) for pair in (
        ("DIGIT", "NOT_DIGIT"), ("WORD", "NOT_WORD"),
        ("SPACE", "NOT_SPACE"), ("DIGIT", "SPACE"),
        ("DIGIT", "NOT_WORD"), ("WORD", "SPACE"),
        ("LINEBREAK", "NOT_LINEBREAK"),
    )})


def _first_overlap(a: tuple, b: tuple) -> bool:
    """Conservative first-set overlap: unknown means overlap."""
    if a[0] == "unknown" or b[0] == "unknown" \
            or a[0] == "any" or b[0] == "any":
        return True
    if a[0] == "lit" and b[0] == "lit":
        return chr(a[1]).casefold() == chr(b[1]).casefold()
    if a[0] == "notlit" or b[0] == "notlit":
        lit, other = (b, a) if a[0] == "notlit" else (a, b)
        return not (lit[0] == "lit" and lit[1] == other[1])
    if a[0] == "cat" and b[0] == "cat":
        bases = {c.removeprefix("CATEGORY_").removeprefix("UNI_")
                 .removeprefix("LOCALE_") for c in (a[1], b[1])}
        return frozenset(bases) not in _CATEGORY_DISJOINT
    if a[0] == "cat" or b[0] == "cat":
        cat, other = (a, b) if a[0] == "cat" else (b, a)
        if other[0] == "lit":
            matched = _category_matches(cat[1], chr(other[1]))
            return matched is not False
        if other[2]:
            return True  # category vs negated class: assume overlap
        for item_op, item_arg in other[1]:
            name = _op_name(item_op)
            if name == "LITERAL":
                if _category_matches(cat[1], chr(item_arg)) is not False:
                    return True
            elif name == "RANGE":
                lo, hi = item_arg
                if hi - lo > 8192:
                    return True
                if any(_category_matches(cat[1], chr(code))
                       for code in range(lo, hi + 1)):
                    return True
            elif name == "CATEGORY":
                if _first_overlap(cat, ("cat", _op_name(item_arg))):
                    return True
            else:
                return True
        return False
    if a[0] == "in" and b[0] == "lit":
        a, b = b, a
    if a[0] == "lit" and b[0] == "in":
        inside = _in_contains(b[1], a[1])
        if inside is None:
            return True
        return inside != b[2]
    # class vs class: compare member-wise via descriptors so
    # [A-Za-z] vs \d and \d vs \s resolve precisely.
    if a[2] or b[2]:
        return True

    def member(op: Any, arg: Any) -> tuple:
        name = _op_name(op)
        if name == "LITERAL":
            return ("lit", arg)
        if name == "CATEGORY":
            return ("cat", _op_name(arg))
        if name == "RANGE":
            return ("in", ((op, arg),), False)
        return ("unknown", None)

    for a_op, a_arg in a[1]:
        for b_op, b_arg in b[1]:
            a_name, b_name = _op_name(a_op), _op_name(b_op)
            if a_name == "RANGE" and b_name == "RANGE":
                if a_arg[0] <= b_arg[1] and b_arg[0] <= a_arg[1]:
                    return True
            elif {a_name, b_name} == {"LITERAL", "RANGE"}:
                code, rng = (a_arg, b_arg) if a_name == "LITERAL" \
                    else (b_arg, a_arg)
                if rng[0] <= code <= rng[1]:
                    return True
            elif _first_overlap(member(a_op, a_arg),
                                member(b_op, b_arg)):
                return True
    return False


def _branch_ambiguous(branches: list) -> bool:
    firsts = []
    for branch in branches:
        if _nullable_seq(branch):
            return True
        firsts.append(_first_seq(branch))
    return any(
        _first_overlap(x, y)
        for i, left in enumerate(firsts) for right in firsts[i + 1:]
        for x in left for y in right)


def _repeat_body_dangerous(seq: Any) -> bool:
    nodes = list(seq)
    for index, (op, arg) in enumerate(nodes):
        name = _op_name(op)
        if name in _REPEAT_OPS and arg[0] != arg[1]:
            # Non-exact inner repeat under a quantifier. Exempt
            # only when a mandatory separator anchors its end
            # ((?:\d{1,3}\.){3}, (\d+-)+): the separator's first-set
            # is disjoint, so chunk boundaries cannot slide.
            following = nodes[index + 1] if index + 1 < len(nodes) else None
            anchored = (
                following is not None
                and not _nullable_node(*following)
                and bool(_first_node(*following))
                and not any(
                    _first_overlap(x, y)
                    for x in _first_node(op, arg)
                    for y in _first_node(*following)))
            if not anchored:
                return True
        if name == "BRANCH" and _branch_ambiguous(arg[1]):
            return True
        if any(_repeat_body_dangerous(child)
               for child in _sub_sequences(name, arg)):
            return True
    return False


def _repeat_atom(op: Any, arg: Any):
    """(min, max, body) if the node is a repeat, unwrapping
    singleton groups: (a*)(a*) is a*a* in a trench coat -- the
    grouped-repeat bypass (audit 高14)."""
    name = _op_name(op)
    if name in _REPEAT_OPS:
        return arg
    if name in ("SUBPATTERN", "ATOMIC_GROUP") \
            and len(arg[-1]) == 1:
        inner_op, inner_arg = arg[-1][0]
        return _repeat_atom(inner_op, inner_arg)
    return None


def _seq_redos_risk(seq: Any) -> bool:
    nodes = list(seq)
    # Overlapping non-exact repeats separated only by nullable
    # nodes partition the same run combinatorially: a*a*,
    # (a*)(a*), (a*)(b*)(a*). A mandatory separator anchors the
    # boundary ((\d+)-(\d+) stays legal).
    atoms = [_repeat_atom(op, arg) for op, arg in nodes]

    def _overlaps(i: int, j: int) -> bool:
        return any(_first_overlap(x, y)
                   for x in _first_node(*nodes[i])
                   for y in _first_node(*nodes[j]))

    def _live(atom) -> bool:
        return atom is not None and atom[0] != atom[1] \
            and atom[1] > 1

    # Adjacent overlapping pair: a*a*, (a*)(a*). Two repeats
    # split by a nullable disjoint separator (\d+\s*\d+) are
    # only quadratic and stay legal; three or more overlapping
    # repeats in one nullable-separated run ((a*)x8) partition
    # combinatorially and are rejected.
    run: list[int] = []
    for i, atom in enumerate(atoms):
        if _live(atom):
            if run and i == run[-1] + 1 and _overlaps(run[-1], i):
                return True
            run.append(i)
            cluster = [k for k in run if _overlaps(k, i)]
            if len(cluster) >= 3:
                return True
        if not _live(atom) and not _nullable_node(*nodes[i]):
            run = []
    for op, arg in nodes:
        name = _op_name(op)
        if name in _REPEAT_OPS and arg[1] > 1 \
                and _repeat_body_dangerous(arg[-1]):
            return True
        if any(_seq_redos_risk(child)
               for child in _sub_sequences(name, arg)):
            return True
    return False


def _load_re_parser():
    """The stdlib regex parser (private API). Isolated so tests
    can simulate it disappearing in a future Python."""
    try:
        from re import _parser as _re_parser
    except ImportError:  # Python 3.10
        import sre_parse as _re_parser  # type: ignore[no-redef]
    return _re_parser


def _is_simple_pattern(pattern: str) -> bool:
    """Conservative shape whitelist used only when the regex
    parser is unavailable: literals, character classes, escapes,
    anchors, unquantified groups/alternation, and quantifiers on
    single atoms. A quantified group, a backreference, or a
    nested quantifier is complex -- without the parser we cannot
    prove it safe, so it is rejected (fail closed)."""
    if _NESTED_QUANTIFIER.search(pattern):
        return False
    i, n = 0, len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "\\":
            # Backreferences (\1) can backtrack catastrophically.
            if i + 1 < n and pattern[i + 1].isdigit():
                return False
            i += 2
            continue
        if ch == "[":
            j = pattern.find("]", i + 1)
            if j < 0:
                return False
            i = j + 1
            continue
        if ch == ")":
            # Quantified group: the classic ReDoS shape.
            if i + 1 < n and pattern[i + 1] in "+*?{":
                return False
            i += 1
            continue
        i += 1
    return True


def _pattern_redos_risk(pattern: str) -> bool:
    try:
        return _seq_redos_risk(_load_re_parser().parse(pattern))
    except RecursionError:
        return True  # too deeply nested to verify: fail closed
    except Exception:
        # Parser unavailable/changed (private API): fail closed.
        # Only simple strong-format shapes pass unverified;
        # anything complex is rejected rather than waved
        # through by a weaker shape check.
        return not _is_simple_pattern(pattern)


@lru_cache(maxsize=512)
def compile_pattern(pattern: str, flags: int = 0) -> "re.Pattern[str]":
    return re.compile(pattern, flags)


def check_pattern(pattern: str, owner: str) -> None:
    """Validate a taxonomy regex at load time; raise ValueError naming
    the owning intent/slot so a bad pattern fails fast, not per-request."""
    if not isinstance(pattern, str) or not pattern:
        raise ValueError(f"{owner}: pattern must be a non-empty string")
    if len(pattern) > 1000:
        # Runtime budget: taxonomy patterns are slot shapes, not
        # documents; a 200k-char pattern costs ~1s just to check.
        raise ValueError(
            f"{owner}: pattern too long ({len(pattern)} > 1000 chars)")
    try:
        compile_pattern(pattern)
    except re.error as exc:
        raise ValueError(f"{owner}: invalid pattern {pattern!r}: {exc}") from exc
    except RecursionError as exc:
        raise ValueError(
            f"{owner}: pattern {pattern!r} is nested too deeply") from exc
    if _pattern_redos_risk(pattern):
        raise ValueError(
            f"{owner}: pattern {pattern!r} risks catastrophic "
            "backtracking (ReDoS: nested quantifier, overlapping "
            "alternation under a quantifier, or adjacent overlapping "
            "repeats); rewrite it"
        )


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


def _bare_number_ok(slot, text: str, span: tuple[int, int],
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
    if spec is not None:
        sibling_units = [s.unit for s in spec.slots
                         if s.name != slot.name and s.unit]
        if any(tail.startswith(u) for u in sibling_units):
            return False
    if slot.unit and tail.startswith(slot.unit):
        return True
    if slot.type == "money" and (head.endswith(("￥", "¥", "$"))
                                 or tail.startswith(("元", "块", "美元", "欧元", "日元", "港币"))):
        return True
    if slot.name == awaiting_slot and \
            len(_NUMBER_TOKEN.findall(text)) == 1:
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
_ALTERNATIVE_RE = re.compile(
    r"(都可以|都行|任选|随便|或者|还是|或(?!许))")
_SELECTION_RE = re.compile(r"(选|就要|决定|定为|改成|改为|换成|换到)")


def _slot_mentions(slot, spec, text, now):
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
                if not _mention_negated(text, idx):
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
            if (_inside_protected(span, protected)
                    or _crosses_alnum_boundary(text, span)
                    or _mention_negated(text, span[0])):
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
                    negated = _mention_negated(text, idx, tight=False)
                    mentions.append(
                        (polarity != negated, (idx, idx + len(word))))
                    start = idx + len(word)
        return sorted(mentions, key=lambda item: item[1][0])
    if slot.type in ("number", "integer", "money"):
        masked = _mask_spans(text, protected_spans(text, now))
        for m in _NUMBER_TOKEN.finditer(masked):
            if _mention_negated(text, m.start()):
                continue
            value, ok = normalize_value(slot.type, m.group(), now)
            if ok and _bare_number_ok(slot, text, m.span(), None, spec):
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
            if not _mention_negated(text, span[0]):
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
    if not _ALTERNATIVE_RE.search(text):
        return set()
    clauses = []
    start = 0
    for m in _CLAUSE_BOUNDARY_RE.finditer(text):
        clauses.append((start, m.start()))
        start = m.end()
    clauses.append((start, len(text)))
    ambiguous = set()
    for slot in spec.slots:
        mentions = _slot_mentions(slot, spec, text, now)
        if len({value for value, _span in mentions}) < 2:
            continue
        for clause_start, clause_end in clauses:
            clause = text[clause_start:clause_end]
            if not _ALTERNATIVE_RE.search(clause):
                continue
            in_clause = [value for value, span in mentions
                         if clause_start <= span[0] < clause_end]
            if len(set(in_clause)) < 2:
                continue
            # A selection after this clause that names a value of
            # this slot resolves the alternative ("深圳或广州，
            # 选广州"); without one the slot stays ambiguous.
            resolved = False
            for marker in _SELECTION_RE.finditer(text, clause_end):
                if any(0 <= span[0] - marker.end() <= 6
                       for _value, span in mentions):
                    resolved = True
                    break
            if not resolved:
                ambiguous.add(slot.name)
            break
    return ambiguous


def extract_slots(
    spec: IntentSpec, text: str, now: Optional[datetime] = None
) -> dict[str, Any]:
    return {name: value for name, (value, _raw, _span) in
            extract_slots_detailed(spec, text, now).items()}


def extract_slots_detailed(
    spec: IntentSpec, text: str, now: Optional[datetime] = None,
    *, awaiting_slot: Optional[str] = None,
) -> dict[str, tuple[Any, Any, tuple[int, int]]]:
    """{slot: (normalized_value, raw_fragment, span)}.

    Explicit patterns take precedence. Without a pattern, use declared
    choices or a type extractor. A parameter name never selects a parser.
    """
    found: dict[str, tuple[Any, Any, tuple[int, int]]] = {}
    protected = protected_spans(text, now)
    masked = _mask_spans(text, protected)
    for slot in spec.slots:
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
                    group: Optional[int | str] = slot.name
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
                if (_inside_protected(cand_span, protected)
                        or _crosses_alnum_boundary(text, cand_span)
                        or _mention_negated(text, cand_span[0])):
                    continue
                if (slot.type in ("number", "integer", "money")
                        and m.group(0).strip() == cand_raw
                        and not _bare_number_ok(slot, text, cand_span, awaiting_slot, spec)):
                    # A pattern matching only digits gives no binding evidence.
                    continue
                pattern_candidates.append((cand_raw, cand_span))
            if pattern_candidates:
                picked = _correction_pick(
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
                        negated = _mention_negated(text, idx, tight=False)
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
                    if not _enum_mention_negated(text, idx):
                        hits.append((idx, code, surface))
                    start = idx + len(surface)
            # Overlapping surfaces at one position: longest wins.
            hits.sort(key=lambda h: (h[0], -len(h[2])))
            deduped = []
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
            # A failed conversion must not satisfy a typed parameter.
            continue
        if slot.type not in ("string", "enum"):
            typed = _typed_masked(slot, text, masked, now, awaiting_slot, spec)
            if typed is not None:
                found[slot.name] = typed
    # Negated mentions never bind (boolean polarity already
    # flipped above): "不是明天" must not fill date=明天.
    slot_types = {s.name: s.type for s in spec.slots}
    found = {
        name: item for name, item in found.items()
        if slot_types.get(name) == "boolean"
        or not _mention_negated(text, item[2][0])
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


def _typed_masked(slot, text, masked, now, awaiting_slot=None, spec=None):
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
        for m in _NUMBER_TOKEN.finditer(source):
            if _mention_negated(text, m.start()):
                continue
            value, ok = normalize_value(slot.type, m.group(), now)
            if ok and _bare_number_ok(slot, text, m.span(),
                                      awaiting_slot, spec):
                candidates.append((value, m.group(), m.span()))
        return _correction_pick(candidates, text, lambda c: c[2])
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
        if not _mention_negated(text, span[0]):
            candidates.append((value, raw, span))
        offset = span[1]
    return _correction_pick(candidates, text, lambda c: c[2])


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
            elif is_scalar(slot.default) and _constraint_ok(
                    slot, slot.default.strip()
                    if isinstance(slot.default, str) else slot.default):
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
    # Sufficiency contract (2026-12-25): a filled slot whose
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


def ground_backend_slots(
    spec: IntentSpec, backend_slots: dict[str, Any],
    backend_raw: dict[str, Any], text: str,
    now: Optional[datetime] = None, *, awaiting_slot: Optional[str] = None,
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
        alternative = _ALTERNATIVE_RE.search(text)
        if alternative and re.search(
                _SELECTION_RE.pattern + r"\s*" + re.escape(frag),
                text[alternative.end():], re.IGNORECASE):
            return False  # selected by name after the alternative
        start = 0
        while True:
            idx = text.lower().find(frag.lower(), start)
            if idx < 0:
                return False
            start = idx + len(frag)
            if _mention_negated(text, idx):
                continue
            clause_start = max(
                (m.end() for m in _CLAUSE_BOUNDARY_RE.finditer(
                    text, 0, idx)), default=0)
            boundary = _CLAUSE_BOUNDARY_RE.search(text, idx)
            clause_end = boundary.start() if boundary else len(text)
            clause = text[clause_start:clause_end]
            markers = [m for m in _ALTERNATIVE_RE.finditer(clause)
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
            if not _mention_negated(text, orig):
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
        return (_inside_protected(span, protected)
                or _crosses_alnum_boundary(text, span))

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
            # not grounding (guard-bypass audit).
            frag = str(raw).strip().lower()
            start = 0
            while frag:
                idx = text.lower().find(frag, start)
                if idx < 0:
                    break
                if not _enum_mention_negated(text, idx):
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
                if not _enum_mention_negated(text, idx):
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
                    negated = _mention_negated(text, idx, tight=False)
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
                    if (polarity != _mention_negated(text, idx, tight=False)) == value:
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
            # single-number reply (see _bare_number_ok), so a
            # multi-number reply cannot smuggle a misbinding in
            # through the LLM fill either.
            number = normalize_value(slot.type, value, now)[0]
            siblings = [s for s in spec.slots if s.name != name
                        and s.type in ("integer", "number", "money")]
            if any(normalize_value(slot.type, m.group(), now)[0] == number
                   and not _bare_number_ok(slot, text, m.span(),
                                           awaiting_slot, spec)
                   and (siblings or text[m.end():].strip("。，！？,.!?"))
                   for m in _NUMBER_TOKEN.finditer(text)):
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
                normalized, ok = normalize_value(
                    slot.type, raw, now)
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
            typed = _typed_masked(
                slot, text, _mask_spans(text, protected), now, awaiting_slot, spec)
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

