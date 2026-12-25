"""Shared state-secret gate for adapters that take ``state`` from
an untrusted channel (WSGI request body, MCP tool argument).

Fail closed: no secret -- or a known placeholder secret, which is
forgeable by anyone who read the docs -- refuses to start unless
the host explicitly passes ``allow_unsigned_state=True`` (local
dev only), which warns loudly instead.

Side effect, deliberately documented: when the engine has no
secret but ``INTENTKIT_STATE_SECRET`` is set in the environment,
the adapter installs it on the passed engine via
``engine.set_state_secret`` -- signing must happen inside the
engine, so there is no way to serve signed state without touching
it. Sharing one engine between an adapter and in-process callers
means the in-process path starts signing too; construct a
dedicated engine (or set the secret yourself first) if that
matters.
"""
from __future__ import annotations

import os
import warnings

from ..engine import Engine
from ..state import is_placeholder_secret


def ensure_adapter_secret(engine: Engine, *, allow_unsigned_state: bool,
                          adapter: str) -> None:
    """Raise ValueError unless state round-tripping through this
    adapter is HMAC-signed with a real secret (or the host
    explicitly opted into unsigned state)."""
    problem = None
    if engine.state_secret_set:
        if engine.state_secret_is_placeholder:
            problem = "the engine's state secret is a known placeholder"
    else:
        env_secret = os.environ.get("INTENTKIT_STATE_SECRET", "")
        if env_secret and not is_placeholder_secret(env_secret):
            engine.set_state_secret(env_secret)
        elif env_secret:
            problem = ("INTENTKIT_STATE_SECRET is a known "
                       "placeholder value")
        else:
            problem = "no state secret is configured"
    if problem is None:
        return
    message = (
        f"intentkit {adapter} adapter: {problem}; client-supplied "
        "state would be trusted as-is and can be forged "
        "(including pending_confirm). Set a long random secret "
        "via Engine(state_secret=...) or INTENTKIT_STATE_SECRET, "
        "or pass allow_unsigned_state=True for local dev only.")
    if not allow_unsigned_state:
        raise ValueError(message)
    warnings.warn(message, UserWarning, stacklevel=3)
