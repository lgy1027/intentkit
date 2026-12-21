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
import secrets
import threading
import time
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, Union

STATE_VERSION = 1

# Keys owned by the queue namespace; everything else flat belongs to
# the context namespace.
_QUEUE_KEY = "queue"
ENVELOPE_KEYS = ("ns", "schema_hash", "exp", "nonce", "snapshot_id")
_RESERVED_KEYS = frozenset({"v", "context", "queue", "_sig", *ENVELOPE_KEYS})

DEFAULT_NAMESPACE = "default"
DEFAULT_STATE_TTL_SECONDS = 1800.0
DEFAULT_PENDING_CONFIRM_TTL_SECONDS = 300.0
# Bounded clarify candidate set kept in state so a short answer
# ("客厅灯" / "第二个" / "订机票") can be resolved against the
# candidates the clarify question was about (v0.4.1).
MAX_CLARIFY_CANDIDATES = 5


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
    envelope: dict[str, Any] = field(default_factory=dict)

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
        out: dict[str, Any] = {"v": STATE_VERSION}
        for key in ENVELOPE_KEYS:
            if key in self.envelope:
                out[key] = self.envelope[key]
        out["context"] = dict(self.context)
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
        # Known context keys must carry the types the context layer
        # assumes; a forged/corrupt value (e.g. active_intent as a
        # list) must discard the state, never crash recognize().
        _str_keys = ("active_intent", "last_intent", "awaiting_slot",
                     "origin_text", "clarify_question",
                     "clarify_origin_text",
                     "pending_confirm_intent")
        _dict_keys = ("slots", "last_slots", "pending_confirm",
                      "pending_clarify", "suspended", "slot_sources")
        _list_keys = ("recent_entities", "pending_clarify_intents",
                      "clarify_candidates")
        _num_keys = ("attempts", "confidence", "last_confidence",
                     "last_turn_ts")
        for key in _str_keys:
            if key in context and context[key] is not None and \
                    not isinstance(context[key], str):
                return cls(), f"malformed context {key}"
        for key in _dict_keys:
            if key in context and context[key] is not None and \
                    not isinstance(context[key], dict):
                return cls(), f"malformed context {key}"
        for key in _list_keys:
            if key in context and context[key] is not None and \
                    not isinstance(context[key], list):
                return cls(), f"malformed context {key}"
        for key in _num_keys:
            if key in context and context[key] is not None and \
                    (isinstance(context[key], bool) or
                     not isinstance(context[key], (int, float))):
                return cls(), f"malformed context {key}"
        # Clarify candidates are bounded (v0.4.1): a forged/corrupt
        # oversized list is truncated, never trusted wholesale.
        # They ride inside context, so the envelope TTL/schema_hash
        # and HMAC signature protect them like every other flow key.
        if isinstance(context.get("clarify_candidates"), list):
            context = dict(context)
            context["clarify_candidates"] = [
                c for c in context["clarify_candidates"]
                if isinstance(c, dict)
                and isinstance(c.get("intent"), str)
            ][:MAX_CLARIFY_CANDIDATES]
            if not context["clarify_candidates"]:
                context.pop("clarify_candidates", None)
        queue = raw.get(_QUEUE_KEY)
        if queue is not None and not isinstance(queue, dict):
            return cls(), "malformed queue namespace"
        if isinstance(queue, dict) and "items" in queue and \
                not isinstance(queue["items"], list):
            return cls(), "malformed queue items"
        envelope: dict[str, Any] = {}
        for key in ("ns", "schema_hash", "nonce", "snapshot_id"):
            if key in raw:
                if not isinstance(raw[key], str) or not raw[key]:
                    return cls(), f"malformed envelope {key}"
                envelope[key] = raw[key]
        if "exp" in raw:
            exp = raw["exp"]
            if isinstance(exp, bool) or not isinstance(exp, (int, float)):
                return cls(), "malformed envelope exp"
            envelope["exp"] = float(exp)
        return cls(
            context=dict(context),
            queue=queue if queue else None,
            envelope=envelope,
        ), None


# Placeholder secrets seen in examples/tutorials. Using one is
# equivalent to no signing -- anyone can forge state -- so warn
# loudly instead of silently accepting it as protection.
_PLACEHOLDER_SECRETS = frozenset({
    "secret", "changeme", "change-me", "default", "password",
    "intentkit", "your-secret", "your_secret", "example",
    "test", "demo", "placeholder", "xxx", "123456",
})


def normalize_state_secret(
        secret: Optional[Union[str, bytes]]) -> Optional[bytes]:
    """Validate an explicitly configured HMAC secret.

    ``None`` means "no signing" (library embedding, caller keeps
    state server-side) and stays allowed. An empty/blank secret is
    a configuration error -- it would silently disable signing
    while looking configured -- so it raises. Known placeholder
    values warn strongly."""
    if secret is None:
        return None
    raw = secret if isinstance(secret, bytes) \
        else str(secret).encode("utf-8")
    if not raw.strip():
        raise ValueError(
            "state_secret is empty: pass a real secret or None "
            "(None disables signing; state must then stay "
            "server-side)")
    if raw.decode("utf-8", "ignore").strip().lower() \
            in _PLACEHOLDER_SECRETS:
        warnings.warn(
            "state_secret is a known placeholder value; anyone "
            "can forge signed state. Set a long random secret "
            "(e.g. secrets.token_hex(32)) via environment.",
            UserWarning, stacklevel=3)
    return raw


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



# ------------------------------------------------------- state envelope
def schema_hash(taxonomy: Any) -> str:
    """Hash of the structural contract only: sorted intent name +
    risk + slot name/type/required/soft_required/enum choices.
    Examples, descriptions, keywords, patterns and choice aliases
    are deliberately excluded -- enrich / log-feedback appending
    surface material must not reset live sessions, while a renamed
    intent, a risk change or a slot-contract change must."""
    contract = []
    for spec in sorted(taxonomy.all(), key=lambda s: s.name):
        slots = []
        for slot in sorted(spec.slots, key=lambda s: s.name):
            entry = [
                slot.name, slot.type, bool(slot.required),
                bool(slot.soft_required),
                sorted(slot.choices) if slot.choices else None,
            ]
            constraints = [getattr(slot, key, None) for key in
                           ("minimum", "maximum",
                            "min_length", "max_length")]
            if any(c is not None for c in constraints):
                entry.append(constraints)
            slots.append(entry)
        contract.append([spec.name, spec.risk, slots])
    payload = json.dumps(
        contract, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def new_nonce() -> str:
    return secrets.token_hex(16)


def has_pending_confirm(flat: dict[str, Any]) -> bool:
    """Any outstanding confirmation in the flat state view: top
    level, suspended by a topic switch, or queued behind the head.
    Drives the shorter pending-confirm TTL at issuance."""
    if not isinstance(flat, dict):
        return False
    if isinstance(flat.get("pending_confirm"), dict) \
            and flat["pending_confirm"]:
        return True
    suspended = flat.get("suspended")
    if isinstance(suspended, dict) and isinstance(
            suspended.get("pending_confirm"), dict) \
            and suspended["pending_confirm"]:
        return True
    queue = flat.get(_QUEUE_KEY)
    if isinstance(queue, dict):
        for item in queue.get("items") or []:
            if not isinstance(item, dict):
                continue
            flow = item.get("flow_state")
            if isinstance(flow, dict) and isinstance(
                    flow.get("pending_confirm"), dict) \
                    and flow["pending_confirm"]:
                return True
    return False


def pending_confirm_intents(flat: dict[str, Any]) -> set[str]:
    """Intent names with an outstanding confirmation (same places
    as has_pending_confirm). The replay guard keys on a high-risk
    one of these transitioning to execute."""
    names: set[str] = set()
    if not isinstance(flat, dict):
        return names
    pending = flat.get("pending_confirm")
    if isinstance(pending, dict) and isinstance(
            pending.get("intent"), str):
        names.add(pending["intent"])
    suspended = flat.get("suspended")
    if isinstance(suspended, dict):
        sp = suspended.get("pending_confirm")
        if isinstance(sp, dict) and isinstance(sp.get("intent"), str):
            names.add(sp["intent"])
    queue = flat.get(_QUEUE_KEY)
    if isinstance(queue, dict):
        for item in queue.get("items") or []:
            if not isinstance(item, dict):
                continue
            flow = item.get("flow_state")
            if isinstance(flow, dict):
                fp = flow.get("pending_confirm")
                if isinstance(fp, dict) and isinstance(
                        fp.get("intent"), str):
                    names.add(fp["intent"])
    return names


class ReplayGuard(Protocol):
    """One-time nonce consumption for high-risk confirm->execute.

    ``consume(nonce, ttl)`` returns True the first time a nonce is
    presented (and records it for ``ttl`` seconds -- the state's
    remaining validity), False on replay. Inject a shared-store
    implementation (e.g. Redis SET NX with expiry) for multi-
    process deployments; the default is process-local memory.
    Passing ``replay_guard=None`` to Engine disables the guard:
    protection then degrades to TTL expiry only, and a captured
    confirm state can be replayed until it expires."""

    def consume(self, nonce: str, ttl: float) -> bool:
        ...


class InMemoryReplayGuard:
    """Default ReplayGuard: bounded LRU of consumed nonces with
    per-nonce expiry. Process-local -- a restart forgets consumed
    nonces (the 300s pending-confirm TTL bounds the exposure)."""

    def __init__(self, max_entries: int = 10000,
                 now_fn: Any = None):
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

# ------------------------------------------------------- result entities
# Host tool results / executed slots projected into state for
# reference resolution ("把这个金额还了" / "用它换保温杯"). Only a
# read-only projection crosses into state -- {type, value, display}
# scalars, capped -- never the raw tool return value, which may be
# huge, sensitive, or structured in ways the framework must not parse.
MAX_RECENT_ENTITIES = 10


def normalize_context_entities(raw: Any) -> list[dict[str, Any]]:
    """Validate caller-supplied context/result entities.

    Accepts a list of {"type", "value", "display"?} dicts (display
    defaults to "type:value"). Anything malformed is dropped, never
    guessed at; values must be plain scalars."""
    out: list[dict[str, Any]] = []
    if not isinstance(raw, (list, tuple)):
        return out
    for item in raw:
        if not isinstance(item, dict):
            continue
        etype = item.get("type")
        value = item.get("value")
        if not isinstance(etype, str) or not etype.strip():
            continue
        if isinstance(value, bool) or not isinstance(
                value, (str, int, float)):
            continue
        if isinstance(value, str) and not value.strip():
            continue
        display = item.get("display")
        if not isinstance(display, str) or not display.strip():
            display = f"{etype.strip()}:{value}"
        out.append({
            "type": etype.strip()[:60],
            "value": value.strip() if isinstance(value, str) else value,
            "display": display.strip()[:120],
        })
    return out


def merge_recent_entities(
    prior: Any, new: Any, limit: int = MAX_RECENT_ENTITIES,
) -> list[dict[str, Any]]:
    """FIFO merge of recent entities, newest last, deduped by
    (type, value) keeping the newest occurrence, capped at
    ``limit`` (5-10 by design; default 10)."""
    limit = max(1, min(int(limit), MAX_RECENT_ENTITIES))
    merged: list[dict[str, Any]] = []
    for entity in normalize_context_entities(prior) + \
            normalize_context_entities(new):
        merged = [e for e in merged
                  if not (e["type"] == entity["type"]
                          and e["value"] == entity["value"])]
        merged.append(entity)
    return merged[-limit:]
