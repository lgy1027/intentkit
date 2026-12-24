"""Session state structure, versioning, HMAC signing, and replay protection.

Serialized shape (v1)::

    {"v": 1,
     "ns": "default",
     "schema_hash": "...",
     "snapshot_id": "...",
     "exp": 1700000000.0,
     "nonce": "...",
     "context": {...},
     "_sig": "..."}   # HMAC-SHA256 when state_secret is configured

Empty state stays ``{}``.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
import time
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, Union

STATE_VERSION = 1
ENVELOPE_KEYS = ("ns", "schema_hash", "exp", "nonce", "snapshot_id")
_RESERVED_KEYS = frozenset({"v", "context", "_sig", *ENVELOPE_KEYS})

DEFAULT_NAMESPACE = "default"
DEFAULT_STATE_TTL_SECONDS = 1800.0
DEFAULT_PENDING_CONFIRM_TTL_SECONDS = 300.0

_PLACEHOLDER_SECRETS = frozenset({
    "secret", "changeme", "change-me", "default", "dev", "test",
    "password", "123456", "intentkit", "your-secret-here",
})


@dataclass
class SessionState:
    """In-memory session state: context dict + envelope metadata."""

    context: dict[str, Any] = field(default_factory=dict)
    envelope: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_flat(cls, flat: dict[str, Any]) -> "SessionState":
        context = {k: v for k, v in flat.items() if k not in _RESERVED_KEYS}
        return cls(context=context)

    def flat(self) -> dict[str, Any]:
        return dict(self.context)

    def to_dict(self) -> dict[str, Any]:
        if not self.context:
            return {}
        out: dict[str, Any] = {"v": STATE_VERSION}
        for key in ENVELOPE_KEYS:
            if key in self.envelope:
                out[key] = self.envelope[key]
        out["context"] = dict(self.context)
        return out

    @classmethod
    def parse(cls, raw: dict[str, Any]) -> tuple["SessionState", Optional[str]]:
        if not raw:
            return cls(), None
        version = raw.get("v")
        if version != STATE_VERSION:
            return cls(), f"unsupported state version {version!r}"
        unknown = set(raw) - _RESERVED_KEYS
        if unknown:
            return cls(), f"unknown state keys {sorted(unknown)}"
        context = raw.get("context", {})
        if not isinstance(context, dict) or (set(context) & _RESERVED_KEYS):
            return cls(), "malformed context namespace"

        _str_keys = ("active_intent", "awaiting_slot", "origin_text", "clarify_question", "last_intent")
        _dict_keys = ("slots", "pending_confirm", "slot_sources", "inheritable_slots", "slot_ledger")
        _list_keys = ("missing_slots",)
        _num_keys = ("attempts", "confidence", "inheritable_ts")
        for key in _str_keys:
            if key in context and context[key] is not None and not isinstance(context[key], str):
                return cls(), f"malformed context {key}"
        for key in _dict_keys:
            if key in context and context[key] is not None and not isinstance(context[key], dict):
                return cls(), f"malformed context {key}"
        for key in _list_keys:
            if key in context and context[key] is not None and not isinstance(context[key], list):
                return cls(), f"malformed context {key}"
        for key in _num_keys:
            v = context.get(key)
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))):
                return cls(), f"malformed context {key}"

        if any(k in context for k in ("active_intent", "clarify_kind", "clarify_options", "awaiting_slot")):
            kind = context.get("clarify_kind")
            active = context.get("active_intent")
            options = context.get("clarify_options")
            if not active or context.get("pending_confirm") or kind not in (
                "slot_fill", "disambiguation", "intent_confirmation"
            ):
                return cls(), "invalid clarification"
            if (kind == "slot_fill") != bool(context.get("awaiting_slot")):
                return cls(), "invalid awaiting_slot"
            if kind == "disambiguation":
                if (not isinstance(options, list) or len(options) != 2
                        or not all(isinstance(o, str) and o for o in options)
                        or options[0] != active or options[0] == options[1]):
                    return cls(), "invalid clarification options"
            elif options is not None:
                return cls(), "unexpected clarification options"

        envelope = {k: raw[k] for k in ENVELOPE_KEYS if k in raw}
        return cls(context=dict(context), envelope=envelope), None


def normalize_state_secret(secret: Optional[Union[str, bytes]]) -> Optional[bytes]:
    if secret is None:
        return None
    raw = secret if isinstance(secret, bytes) else str(secret).encode("utf-8")
    if not raw.strip():
        raise ValueError(
            "state_secret is empty: pass a real secret or None "
            "(None disables signing; state must then stay server-side)")
    if raw.decode("utf-8", "ignore").strip().lower() in _PLACEHOLDER_SECRETS:
        warnings.warn(
            "state_secret is a known placeholder value; anyone "
            "can forge signed state. Set a long random secret "
            "(e.g. secrets.token_hex(32)) via environment.",
            UserWarning, stacklevel=3)
    return raw


class StateCodec:
    """HMAC-SHA256 signing for state that round-trips through untrusted channels."""

    def __init__(self, secret: Optional[Union[str, bytes]] = None):
        self._secret: Optional[bytes] = None
        self.set_secret(secret)

    @property
    def secret_set(self) -> bool:
        return self._secret is not None

    def set_secret(self, secret: Optional[Union[str, bytes]]) -> None:
        self._secret = normalize_state_secret(secret)

    def sign(self, state: dict[str, Any]) -> dict[str, Any]:
        if self._secret is None or not state:
            return state
        payload = json.dumps(
            state, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        sig = hmac.new(self._secret, payload, hashlib.sha256).hexdigest()
        return {**state, "_sig": sig}

    def verify(self, state: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        if self._secret is None or not state:
            return state, True
        sig = state.get("_sig")
        body = {k: v for k, v in state.items() if k != "_sig"}
        if not isinstance(sig, str) or not body:
            return {}, False
        try:
            payload = json.dumps(
                body, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            ).encode("utf-8")
        except (TypeError, ValueError):
            return {}, False
        expected = hmac.new(self._secret, payload, hashlib.sha256).hexdigest()
        if hmac.compare_digest(sig, expected):
            return body, True
        return {}, False


def schema_hash(taxonomy: Any) -> str:
    """Hash of the structural contract: intent name + risk + tool
    reference + slot contract (type/required/choices/aliases/
    pattern/default/unit/constraints). Examples/descriptions are
    recognition material, not contract, and stay out -- appending
    examples must not invalidate live sessions; changing what a
    pending confirm would execute must."""
    contract = []
    for spec in sorted(taxonomy.all(), key=lambda s: s.name):
        slots = []
        for slot in sorted(spec.slots, key=lambda s: s.name):
            aliases = getattr(slot, "choice_aliases", None) or {}
            entry = [
                slot.name, slot.type, bool(slot.required),
                bool(slot.soft_required),
                sorted(slot.choices) if slot.choices else None,
                sorted((k, sorted(v)) for k, v in aliases.items())
                if isinstance(aliases, dict) and aliases else None,
                getattr(slot, "pattern", None),
                getattr(slot, "default", None)
                if isinstance(getattr(slot, "default", None),
                              (str, int, float, bool)) else None,
                bool(getattr(slot, "allow_default", False)),
                getattr(slot, "unit", None),
                bool(getattr(slot, "inheritable", False)),
            ]
            constraints = [
                getattr(slot, key, None)
                for key in ("minimum", "maximum", "min_length", "max_length")
            ]
            if any(c is not None for c in constraints):
                entry.append(constraints)
            slots.append(entry)
        contract.append([spec.name, spec.risk, getattr(spec, "tool", None), slots])
    payload = json.dumps(
        contract, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def new_nonce() -> str:
    return secrets.token_hex(16)


def has_pending_confirm(flat: dict[str, Any]) -> bool:
    return isinstance(flat, dict) and isinstance(flat.get("pending_confirm"), dict) and bool(flat["pending_confirm"])


def pending_confirm_intents(flat: dict[str, Any]) -> set[str]:
    if not isinstance(flat, dict):
        return set()
    pending = flat.get("pending_confirm")
    if isinstance(pending, dict) and isinstance(pending.get("intent"), str):
        return {pending["intent"]}
    return set()


class ReplayGuard(Protocol):
    """One-time nonce consumption for high-risk confirm->execute."""

    def consume(self, nonce: str, ttl: float) -> bool:
        ...


class InMemoryReplayGuard:
    """Bounded LRU of consumed nonces with per-nonce expiry (process-local)."""

    def __init__(self, max_entries: int = 10000, now_fn: Any = None):
        self._max = max(1, int(max_entries))
        self._now = now_fn or time.time
        self._seen: "OrderedDict[str, float]" = OrderedDict()
        self._lock = threading.Lock()

    def consume(self, nonce: str, ttl: float) -> bool:
        now = self._now()
        with self._lock:
            expired = [n for n, exp in self._seen.items() if exp <= now]
            for n in expired:
                del self._seen[n]
            if nonce in self._seen:
                return False
            self._seen[nonce] = now + max(0.0, float(ttl))
            while len(self._seen) > self._max:
                self._seen.popitem(last=False)
            return True
