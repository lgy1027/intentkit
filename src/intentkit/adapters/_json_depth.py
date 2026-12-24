"""JSON nesting-depth guard for wire adapters.

``json.loads`` on deeply nested input raises RecursionError
(~20k levels on CPython 3.12) and a parsed deep structure can
crash later recursive walks (state validation, deepcopy,
serialization). Adapters reject nesting past a generous cap
before parsing / handling: legitimate recognize payloads
(text/state/history) nest a handful of levels.
"""
from __future__ import annotations

from typing import Any

MAX_JSON_DEPTH = 64


def text_depth_exceeded(raw: str | bytes,
                        max_depth: int = MAX_JSON_DEPTH) -> bool:
    """Iterative bracket scan (string/escape aware); no recursion."""
    if isinstance(raw, bytes):
        # Brackets/quotes/backslash are ASCII; latin-1 keeps a
        # 1:1 byte->char map so UTF-8 payload bytes never alias.
        raw = raw.decode("latin-1")
    depth = 0
    in_string = False
    escaped = False
    for ch in raw:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
            if depth > max_depth:
                return True
        elif ch in "}]":
            depth = max(0, depth - 1)
    return False


def value_depth_exceeded(value: Any,
                         max_depth: int = MAX_JSON_DEPTH) -> bool:
    """Iterative depth check for an already-parsed structure."""
    stack: list[tuple[Any, int]] = [(value, 0)]
    while stack:
        node, depth = stack.pop()
        if isinstance(node, dict):
            if depth + 1 > max_depth:
                return True
            stack.extend((v, depth + 1) for v in node.values())
        elif isinstance(node, (list, tuple)):
            if depth + 1 > max_depth:
                return True
            stack.extend((v, depth + 1) for v in node)
    return False
