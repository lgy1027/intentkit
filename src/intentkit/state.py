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

import copy
import hashlib
import hmac
import json
import math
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

# State round-trips through untrusted channels, so parse validates
# the full nested shape, not just the top level (audit 2026-12-24:
# nested junk crashed consumers, exp=NaN never expired, negative
# attempts clarified forever). Anything malformed resets the
# session; nothing is coerced. Only keys build_result produces are
# known -- unknown context keys are rejected like unknown
# top-level keys already were.
_CONTEXT_KEYS = frozenset({
    "active_intent", "awaiting_slot", "clarify_kind",
    "clarify_options", "clarify_option_authorities", "confidence",
    "attempts", "lineage_id", "missing_slots", "origin_text",
    "slots", "slot_sources", "slot_ledger", "pending_confirm",
    "last_intent", "inheritable_slots", "inheritable_ts",
})
# Mirrors models.AUTHORITY_LEVELS (kept local: state stays
# importable without the model layer).
_AUTHORITY_LEVELS = frozenset({
    "direct", "nominate_only", "needs_review", "veto",
})
_SOURCE_KEYS = frozenset({"source", "raw_span", "base", "delta", "resolved", "ref"})
_LEDGER_ENTRY_KEYS = frozenset({
    "value", "evidence", "source", "status", "base", "delta", "resolved",
})
_LEDGER_STATUSES = frozenset({"filled", "pending_confirm", "pending"})
_PENDING_KEYS = frozenset({
    "confirm_id", "lineage_id", "intent", "slots", "confidence",
    "slot_sources", "origin_text", "expires_at",
})


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) \
        and not isinstance(value, bool) and math.isfinite(value)


def _is_scalar(value: Any) -> bool:
    """Slot values are plain JSON scalars; NaN/inf are not values."""
    return value is None or isinstance(value, (str, bool)) \
        or _is_finite_number(value)


def _valid_slot_dict(value: Any) -> bool:
    return isinstance(value, dict) and all(
        isinstance(k, str) and _is_scalar(v) for k, v in value.items())


def _valid_slot_sources(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    for name, source in value.items():
        if not isinstance(name, str) or not isinstance(source, dict) \
                or set(source) - _SOURCE_KEYS:
            return False
        if "source" in source and not isinstance(source["source"], str):
            return False
        if "ref" in source and not isinstance(source["ref"], str):
            return False
        if "raw_span" in source and not _is_scalar(source["raw_span"]):
            return False
        if any(k in source and not _is_finite_number(source[k])
               for k in ("base", "delta", "resolved")):
            return False
    return True


def _valid_slot_ledger(value: Any) -> bool:
    if not isinstance(value, dict) or set(value) - {"intent", "slots"}:
        return False
    if not isinstance(value.get("intent"), str) or not value["intent"] \
            or not isinstance(value.get("slots"), dict):
        return False
    for name, entry in value["slots"].items():
        if not isinstance(name, str) or not isinstance(entry, dict) \
                or set(entry) - _LEDGER_ENTRY_KEYS:
            return False
        if "value" in entry and not _is_scalar(entry["value"]):
            return False
        if "evidence" in entry and not _is_scalar(entry["evidence"]):
            return False
        if "source" in entry and not isinstance(entry["source"], str):
            return False
        if "status" in entry and entry["status"] not in _LEDGER_STATUSES:
            return False
        if any(k in entry and not _is_finite_number(entry[k])
               for k in ("base", "delta", "resolved")):
            return False
    return True


def _valid_pending_confirm(value: Any) -> bool:
    if not isinstance(value, dict) or not value \
            or set(value) - _PENDING_KEYS:
        return False
    if not isinstance(value.get("intent"), str) or not value["intent"]:
        return False
    for key in ("confirm_id", "lineage_id", "origin_text"):
        if key in value and not isinstance(value[key], str):
            return False
    if "slots" in value and not _valid_slot_dict(value["slots"]):
        return False
    if "slot_sources" in value \
            and not _valid_slot_sources(value["slot_sources"]):
        return False
    if "confidence" in value and not (
            _is_finite_number(value["confidence"])
            and 0.0 <= value["confidence"] <= 1.0):
        return False
    # NaN/inf expiry would never expire: malformed, not immortal.
    if "expires_at" in value and not _is_finite_number(value["expires_at"]):
        return False
    return True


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
        if type(version) is not int or version != STATE_VERSION:
            return cls(), f"unsupported state version {version!r}"
        unknown = set(raw) - _RESERVED_KEYS
        if unknown:
            return cls(), f"unknown state keys {sorted(unknown, key=repr)}"
        # Envelope: string ids, finite expiry. exp=NaN/inf or a
        # string used to slip past the engine's expiry comparison
        # and live forever.
        for key in ("ns", "schema_hash", "nonce", "snapshot_id"):
            if key in raw and (not isinstance(raw[key], str)
                               or not raw[key]):
                return cls(), f"malformed envelope {key}"
        if "exp" in raw and not _is_finite_number(raw["exp"]):
            return cls(), "malformed envelope exp"
        context = raw.get("context", {})
        if not isinstance(context, dict) or (set(context) & _RESERVED_KEYS):
            return cls(), "malformed context namespace"
        unknown_context = set(context) - _CONTEXT_KEYS
        if unknown_context:
            return cls(), (
                f"unknown context keys {sorted(unknown_context, key=repr)}")

        def malformed(key: str):
            return cls(), f"malformed context {key}"

        for key in ("active_intent", "last_intent", "lineage_id"):
            if key in context and (not isinstance(context[key], str)
                                   or not context[key]):
                return malformed(key)
        if "awaiting_slot" in context and context["awaiting_slot"] is not None \
                and (not isinstance(context["awaiting_slot"], str)
                     or not context["awaiting_slot"]):
            return malformed("awaiting_slot")
        if "origin_text" in context \
                and not isinstance(context["origin_text"], str):
            return malformed("origin_text")
        if "attempts" in context and (type(context["attempts"]) is not int
                                      or context["attempts"] < 0):
            return malformed("attempts")
        if "confidence" in context and not (
                _is_finite_number(context["confidence"])
                and 0.0 <= context["confidence"] <= 1.0):
            return malformed("confidence")
        if "inheritable_ts" in context and not (
                _is_finite_number(context["inheritable_ts"])
                and context["inheritable_ts"] >= 0):
            return malformed("inheritable_ts")
        if "missing_slots" in context and (
                not isinstance(context["missing_slots"], list)
                or not all(isinstance(s, str) and s
                           for s in context["missing_slots"])):
            return malformed("missing_slots")
        for key in ("slots", "inheritable_slots"):
            if key in context and not _valid_slot_dict(context[key]):
                return malformed(key)
        if "slot_sources" in context \
                and not _valid_slot_sources(context["slot_sources"]):
            return malformed("slot_sources")
        if "slot_ledger" in context \
                and not _valid_slot_ledger(context["slot_ledger"]):
            return malformed("slot_ledger")
        if "pending_confirm" in context \
                and not _valid_pending_confirm(context["pending_confirm"]):
            return malformed("pending_confirm")
        if "clarify_option_authorities" in context:
            authorities = context["clarify_option_authorities"]
            if not isinstance(authorities, dict) or not all(
                    isinstance(k, str) and v in _AUTHORITY_LEVELS
                    for k, v in authorities.items()):
                return malformed("clarify_option_authorities")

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


def is_placeholder_secret(secret: Optional[Union[str, bytes]]) -> bool:
    """True for known placeholder values (``secret``/``changeme``/
    ...): signing with one is forgeable by anyone who read the
    docs, so adapters treat it as no secret at all."""
    if secret is None:
        return False
    raw = secret if isinstance(secret, bytes) else str(secret).encode("utf-8")
    return raw.decode("utf-8", "ignore").strip().lower() \
        in _PLACEHOLDER_SECRETS


def normalize_state_secret(secret: Optional[Union[str, bytes]]) -> Optional[bytes]:
    if secret is None:
        return None
    raw = secret if isinstance(secret, bytes) else str(secret).encode("utf-8")
    if not raw.strip():
        raise ValueError(
            "state_secret is empty: pass a real secret or None "
            "(None disables signing; state must then stay server-side)")
    if is_placeholder_secret(raw):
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

    def seal(
        self, flat: dict[str, Any], prior: dict[str, Any], envelope: dict[str, Any],
        *, namespace: str, schema_hash: str, snapshot_id: str,
        now: float, state_ttl: Optional[float], confirm_ttl: Optional[float],
    ) -> dict[str, Any]:
        """Use one absolute deadline and isolate signed data from mutable results."""
        session = SessionState.from_flat(copy.deepcopy(flat))
        session.envelope = {
            "ns": namespace, "schema_hash": schema_hash,
            "snapshot_id": snapshot_id, "nonce": new_nonce(),
        }
        pending = session.context.get("pending_confirm")
        ttl = confirm_ttl if pending else state_ttl
        expires = now + ttl if ttl is not None else None
        lineage = _lineage(flat)
        if lineage and lineage == _lineage(prior):
            # Re-asks cannot extend their parent, even across clarify -> confirm.
            parent = envelope.get("exp")
            if parent is not None:
                expires = parent if expires is None else min(parent, expires)
        if expires is not None:
            session.envelope["exp"] = expires
            if pending:
                pending["expires_at"] = expires
        return self.sign(session.to_dict())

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
    return _contract_hash(taxonomy.all())


def context_schema_hash(taxonomy: Any, context: dict) -> str:
    """仅绑定本轮会话引用的工具，目录中其他工具可独立更新。"""
    names = set(context.get("clarify_options") or [])
    for source, key in ((context, "active_intent"), (context, "last_intent"),
                        (context.get("pending_confirm") or {}, "intent"),
                        (context.get("slot_ledger") or {}, "intent")):
        if source.get(key):
            names.add(source[key])
    specs = [taxonomy.get(name) for name in names]
    if not names or any(spec is None for spec in specs):
        return ""
    return _contract_hash(specs)


def _contract_hash(specs) -> str:
    contract = []
    for spec in sorted(specs, key=lambda s: s.name):
        slots = []
        for slot in sorted(spec.slots, key=lambda s: s.name):
            aliases = getattr(slot, "choice_aliases", None) or {}
            entry = [
                slot.name, slot.type, bool(slot.required),
                bool(slot.soft_required),
                sorted(slot.choices) if slot.choices else None,
                sorted((k, sorted(v)) for k, v in aliases.items())
                if hasattr(aliases, "items") and aliases else None,
                getattr(slot, "pattern", None),
                getattr(slot, "default", None)
                if isinstance(getattr(slot, "default", None),
                              (str, int, float, bool)) else None,
                bool(getattr(slot, "allow_default", False)),
                getattr(slot, "unit", None),
                bool(getattr(slot, "inheritable", False)),
            ]
            if getattr(slot, "free_text", False):
                entry.append("free_text")
            if getattr(slot, "extraction_kind", None) is not None:
                entry.append(slot.extraction_kind)
            if getattr(slot, "requires_any_of", None):
                entry.append(sorted(slot.requires_any_of))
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


def _lineage(flat: dict[str, Any]) -> Optional[str]:
    return flat.get("lineage_id") or (flat.get("pending_confirm") or {}).get("lineage_id")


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

def consume_chain(
    guard: ReplayGuard, intent: str, prior: dict[str, Any], envelope: dict[str, Any],
    *, namespace: str, signed: bool, now: float, state_ttl: Optional[float],
) -> bool:
    """Consume only the pending operation, never an unrelated topic switch."""
    pending = prior.get("pending_confirm") or {}
    confirming = pending.get("intent") == intent
    clarifying = (intent == prior.get("active_intent")
                  or intent in (prior.get("clarify_options") or []))
    if not confirming and not clarifying:
        return True

    ttl = max(1.0, envelope.get("exp", math.inf) - now)
    # A short-lived confirmation may have a longer-lived parent. A sibling
    # can be issued until that parent expires, but cannot outlive it.
    lineage_ttl = max(ttl, state_ttl if state_ttl is not None else math.inf)
    lineage = _lineage(prior)
    if clarifying and not lineage:
        payload = json.dumps(prior, sort_keys=True, default=str).encode()
        lineage = "legacy:" + hashlib.sha256(payload).hexdigest()
    try:
        if confirming:
            if signed and not envelope.get("nonce"):
                return False
            nonce = pending.get("confirm_id") or envelope.get("nonce")
            if nonce and not guard.consume(f"{namespace}:confirm:{nonce}", ttl):
                return False
        return not lineage or bool(guard.consume(f"{namespace}:lineage:{lineage}", lineage_ttl))
    except Exception:
        return False
