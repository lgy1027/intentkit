"""Bounded HTTP response reads for the built-in endpoint clients.

A misbehaving or hostile endpoint must not be able to OOM the
host by streaming an unbounded body into ``resp.read()``. Every
built-in client reads through :func:`read_limited` with a cap
sized to its payload: decision-model answers are probabilities
(1 MiB is generous), chat completions may carry long reasoning
or enrichment output (4 MiB).
"""
from __future__ import annotations

DECISION_MAX_RESPONSE_BYTES = 1_048_576
CHAT_MAX_RESPONSE_BYTES = 4_194_304


def read_limited(response, max_bytes: int) -> bytes:
    """Read at most ``max_bytes`` from an HTTP response; raise
    ValueError past the cap instead of buffering the whole body.
    Reads one byte past the cap to detect overflow without
    trusting Content-Length."""
    body = response.read(max_bytes + 1)
    if len(body) > max_bytes:
        raise ValueError(
            f"endpoint response exceeds {max_bytes} bytes; "
            "refusing to buffer it")
    return body
