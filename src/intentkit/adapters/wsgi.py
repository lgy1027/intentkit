"""Stdlib WSGI adapter: expose the engine as a tiny HTTP service.

    POST /recognize  {"text": "...", "state": {...}}
    -> RecognitionResult as JSON (including action: execute|clarify|confirm|fallback|human|escalate and candidates)
    GET  /intents    -> taxonomy JSON (for other systems to sync against)

Run with any WSGI server, or wsgiref for local dev. No dependencies.

SECURITY: ``state`` arrives in the request body, i.e. from an untrusted
client. Set INTENTKIT_STATE_SECRET in the server environment (or pass
Engine(state_secret=...)) so next_state is HMAC-signed and forged state
is discarded. Production deployments MUST set it.
"""
from __future__ import annotations

import json
import os
import warnings
from typing import Callable

from ..engine import Engine
from ._json_depth import text_depth_exceeded


def make_wsgi_app(engine: Engine, max_body_bytes: int = 1_048_576) -> Callable:
    if not engine.state_secret_set:
        secret = os.environ.get("INTENTKIT_STATE_SECRET", "")
        if secret:
            engine.set_state_secret(secret)
        else:
            warnings.warn(
                "intentkit adapter serving WITHOUT a state secret: "
                "client-supplied state is trusted as-is and can be "
                "forged. Set INTENTKIT_STATE_SECRET (long random "
                "value) in production.",
                UserWarning, stacklevel=2)
    def app(environ, start_response):
        path = environ.get("PATH_INFO", "/")
        method = environ.get("REQUEST_METHOD", "GET")

        def respond(payload: dict, status: str = "200 OK"):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            start_response(status, [("Content-Type", "application/json; charset=utf-8")])
            return [body]

        if path == "/intents" and method == "GET":
            return respond(engine.taxonomy.to_dict())
        if path == "/recognize" and method == "POST":
            try:
                length = int(environ.get("CONTENT_LENGTH") or 0)
            except (TypeError, ValueError):
                return respond({"error": "invalid content length"},
                               "400 Bad Request")
            if length < 0:
                return respond({"error": "invalid content length"},
                               "400 Bad Request")
            if length > max_body_bytes:
                return respond({"error": "body too large"},
                               "413 Payload Too Large")
            try:
                raw = environ["wsgi.input"].read(length) or b"{}"
                if len(raw) > max_body_bytes:
                    return respond({"error": "body too large"},
                                   "413 Payload Too Large")
                if text_depth_exceeded(raw):
                    return respond({"error": "JSON nested too deeply"},
                                   "400 Bad Request")
                data = json.loads(raw)
            except (ValueError, json.JSONDecodeError, RecursionError):
                return respond({"error": "invalid JSON"}, "400 Bad Request")
            if not isinstance(data, dict) or not isinstance(data.get("text"), str) \
                    or not data["text"].strip():
                return respond({"error": "text is required"}, "400 Bad Request")
            history = data.get("history")
            state = data.get("state")
            if history is not None and not isinstance(history, list):
                return respond({"error": "history must be an array"},
                               "400 Bad Request")
            if state is not None and not isinstance(state, dict):
                return respond({"error": "state must be an object"},
                               "400 Bad Request")
            # Client metadata is untrusted: only the documented
            # session_id passes through. allowed_intents /
            # _escalate_multi / arbitrary keys never reach the
            # engine from the wire.
            metadata = {}
            raw_meta = data.get("metadata")
            if isinstance(raw_meta, dict):
                sid = raw_meta.get("session_id")
                if isinstance(sid, str) and len(sid) <= 128:
                    metadata["session_id"] = sid
            try:
                result = engine.recognize(
                    data["text"], history=history, state=state,
                    metadata=metadata or None,
                )
            except Exception:
                return respond({"error": "internal error"},
                               "500 Internal Server Error")
            return respond(result.to_dict())
        return respond({"error": "not found"}, "404 Not Found")

    return app
