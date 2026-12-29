"""Compile and validate taxonomy patterns before use."""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Optional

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
