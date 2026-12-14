"""Session state structure, versioning and signing (architecture audit).

State is the one structure several components read/write -- context
(pending confirm / collecting / clarify), the multi-intent queue,
and the signing layer -- so it gets a single owner here instead of
three-way convention.

Serialized shape (v1, the only shape)::

    {"v": 1,
     "context": {...},   # context-namespace keys (pending_*, active_*,
                         # last_*, slots, attempts, ...)
     "queue": {...},     # queue namespace, only while a compound
                         # request is mid-flight
     "_sig": "..."}      # HMAC, only when a secret is configured

Anything else -- no ``v``, an unrecognized ``v``, unknown top-level
keys, a non-object ``context`` -- is discarded wholesale with a
trace note and treated as empty state. There is no legacy flat
format and no flat mirror; guessing at another layout is how
silent misbehaviour starts.

Empty state stays ``{}`` (no version stamp): it carries nothing to
version, and callers compare against ``{}``.
"""
from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass, field
from typing import Any, Optional, Union

STATE_VERSION = 1

# Keys owned by the queue namespace; everything else flat belongs to
# the context namespace.
_QUEUE_KEY = "queue"
_RESERVED_KEYS = frozenset({"v", "context", "queue", "_sig"})


@dataclass
class SessionState:
    """In-memory session state: two namespaces, one owner each.

    ``context`` is written by the context layer (pending confirm /
    collecting / clarify / last intent); ``queue`` by the
    multi-intent queue manager. Components exchange the flat view
    (:meth:`flat`) internally; serialization partitions it.
    """

    context: dict[str, Any] = field(default_factory=dict)
    queue: Optional[dict[str, Any]] = None

    @classmethod
    def from_flat(cls, flat: dict[str, Any]) -> "SessionState":
        """Partition a flat state dict (component-produced)."""
        context = {
            k: v for k, v in flat.items() if k not in _RESERVED_KEYS
        }
        queue = flat.get(_QUEUE_KEY)
        return cls(
            context=context,
            queue=queue if isinstance(queue, dict) and queue else None,
        )

    def flat(self) -> dict[str, Any]:
        """Flat internal view: context keys + queue when present."""
        out = dict(self.context)
        if self.queue:
            out[_QUEUE_KEY] = self.queue
        return out

    def to_dict(self) -> dict[str, Any]:
        """Serialized v1 shape (see module docstring)."""
        if not self.context and not self.queue:
            return {}
        out: dict[str, Any] = {"v": STATE_VERSION, "context": dict(self.context)}
        if self.queue:
            out[_QUEUE_KEY] = self.queue
        return out

    @classmethod
    def parse(cls, raw: dict[str, Any]) -> tuple["SessionState", Optional[str]]:
        """Parse caller-supplied state. Returns (state, problem):
        problem is None on success, else a short reason the state was
        discarded. Only the v1 namespaced shape is accepted."""
        if not raw:
            return cls(), None
        version = raw.get("v")
        if version != STATE_VERSION:
            return cls(), f"unsupported state version {version!r}"
        unknown = set(raw) - _RESERVED_KEYS
        if unknown:
            return cls(), f"unknown state keys {sorted(unknown)}"
        context = raw.get("context", {})
        if not isinstance(context, dict) or \
                set(context) & _RESERVED_KEYS:
            return cls(), "malformed context namespace"
        queue = raw.get(_QUEUE_KEY)
        if queue is not None and not isinstance(queue, dict):
            return cls(), "malformed queue namespace"
        return cls(
            context=dict(context),
            queue=queue if queue else None,
        ), None


class StateCodec:
    """HMAC signing for state that round-trips through untrusted
    channels (audit #1). Without a secret, state is trusted as-is
    (library embedding, caller keeps it server-side); pending_confirm
    is still re-validated by the context layer either way."""

    def __init__(self, secret: Optional[Union[str, bytes]] = None):
        self._secret: Optional[bytes] = None
        self.set_secret(secret)

    @property
    def secret_set(self) -> bool:
        return self._secret is not None

    def set_secret(self, secret: Optional[Union[str, bytes]]) -> None:
        self._secret = (
            None if not secret
            else secret if isinstance(secret, bytes)
            else str(secret).encode("utf-8")
        )

    def sign(self, state: dict[str, Any]) -> dict[str, Any]:
        if self._secret is None or not state:
            return state
        payload = json.dumps(
            state, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        sig = hmac.new(self._secret, payload, hashlib.sha256).hexdigest()
        return {**state, "_sig": sig}

    def verify(self, state: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        """Returns (state_to_use, signature_ok). With a secret,
        unsigned/tampered non-empty state is discarded wholesale."""
        if self._secret is None or not state:
            return state, True
        sig = state.get("_sig")
        body = {k: v for k, v in state.items() if k != "_sig"}
        if not isinstance(sig, str) or not body:
            return {}, False
        try:
            payload = json.dumps(
                body, ensure_ascii=False, sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        except (TypeError, ValueError):
            return {}, False
        expected = hmac.new(
            self._secret, payload, hashlib.sha256
        ).hexdigest()
        if hmac.compare_digest(sig, expected):
            return body, True
        return {}, False
