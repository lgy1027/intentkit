"""MCP adapter: expose the engine as a stdio MCP server (optional, not core).

Any MCP client (Hermes, OpenClaw, Claude Code, ...) can register this as a
server and call two tools:

    recognize    {text, state?, history?} -> RecognitionResult JSON
    list_intents {}                       -> taxonomy JSON

This is the *soft* integration: the host model decides whether to call
``recognize`` and whether to follow the result. Hard routing (short-circuit
clarify before the main model, restrict tools on execute) needs the host's
plugin hooks; this adapter exists to validate the intent layer first with
zero host-specific code.

Transport is newline-delimited JSON-RPC 2.0 over stdio, per the MCP stdio
transport. Zero dependencies: the protocol surface we need (initialize,
ping, tools/list, tools/call) is small enough to speak directly.

Run standalone:

    PYTHONPATH=src python3 -m intentkit.adapters.mcp \
        --taxonomy examples/general-agent/intents.json

Rule backend only by default. Set INTENTKIT_LLM_BASE_URL /
INTENTKIT_LLM_API_KEY / INTENTKIT_LLM_MODEL to add any OpenAI-compatible
chat model as the LLM fallback for the gray zone (DeepSeek, Qwen, a
local vLLM/Ollama, ...); the deterministic front layers run first.
The key is read from the environment of the server process, which the MCP
client config controls; it never passes through tool arguments.

SECURITY: ``state`` arrives as a tool argument filled by the host model,
i.e. untrusted. Set INTENTKIT_STATE_SECRET in the server environment so
next_state is HMAC-signed and forged state is discarded. Production
deployments MUST set it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
import urllib.request
from typing import Any, Optional, TextIO

from ..engine import Engine
from ..recognizers import LLMRecognizer
from ..taxonomy import Taxonomy
from ._json_depth import text_depth_exceeded, value_depth_exceeded

PROTOCOL_VERSION = "2024-11-05"
DEFAULT_MAX_LINE_CHARS = 1024 * 1024

TOOLS = [
    {
        "name": "recognize",
        "description": (
            "Recognize the intent of a user utterance against the configured "
            "taxonomy. Returns intent (null = unknown/out of scope), slots, "
            "confidence, and an action: execute / clarify / confirm / "
            "fallback / human / escalate. When action is clarify, ask clarify_question "
            "verbatim and pass next_state back as `state` on the next turn. "
            "When action is escalate, hand off to a slow-path planner using "
            "Top-K `candidates`. Always persist next_state per conversation and "
            "return it unchanged on the following call."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "The user utterance."},
                "state": {
                    "type": "object",
                    "description": "next_state from the previous recognize call.",
                },
                "history": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "Optional recent turns [{role, content}].",
                },
            },
            "required": ["text"],
        },
    },
    {
        "name": "list_intents",
        "description": (
            "List the configured intent taxonomy (names, descriptions, "
            "slots, risk, tool references) so the caller can build its "
            "intent -> tool/agent mapping."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class MCPServer:
    """Transport-agnostic MCP request handler around one Engine."""

    def __init__(self, engine: Engine, name: str = "intentkit", version: str = "0.7.0"):
        if not engine.state_secret_set:
            secret = os.environ.get("INTENTKIT_STATE_SECRET", "")
            if secret:
                engine.set_state_secret(secret)
            else:
                warnings.warn(
                    "intentkit MCP adapter serving WITHOUT a state "
                    "secret: model-supplied state is trusted as-is "
                    "and can be forged. Set INTENTKIT_STATE_SECRET "
                    "(long random value) in production.",
                    UserWarning, stacklevel=2)
        self.engine = engine
        self.name = name
        self.version = version

    def handle(self, message: Any) -> Optional[dict]:
        """Handle one JSON-RPC message; None means notification, no reply.

        Malformed messages (non-dict, non-str method, non-dict
        params, bool id) get a -32600 error when they carry a
        usable id and are dropped otherwise -- a bad line must
        never kill the stdio loop."""
        if not isinstance(message, dict):
            return None
        msg_id = message.get("id")
        if isinstance(msg_id, bool) or not isinstance(
                msg_id, (str, int, float, type(None))):
            return None
        if value_depth_exceeded(message):
            if msg_id is None:
                return None
            return self._error(msg_id, -32600, "message nested too deeply")
        method = message.get("method", "")
        if not isinstance(method, str):
            if msg_id is None:
                return None
            return self._error(msg_id, -32600, "invalid request")
        if msg_id is None or method.startswith("notifications/"):
            return None
        params = message.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return self._error(msg_id, -32600, "invalid params")
        try:
            if method == "initialize":
                result = {
                    "protocolVersion": params.get("protocolVersion", PROTOCOL_VERSION),
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": self.name, "version": self.version},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                result = self._call_tool(params)
            else:
                return self._error(msg_id, -32601, f"method not found: {method}")
        except _ToolError as exc:
            result = {
                "content": [{"type": "text", "text": str(exc)}],
                "isError": True,
            }
        except Exception:
            # Engine/internal failure: generic error, no internal
            # exception text leaked to the client, loop survives.
            return self._error(msg_id, -32603, "internal error")
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    def _call_tool(self, params: dict) -> dict:
        name = params.get("name")
        args = params.get("arguments")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise _ToolError("arguments must be an object")
        if not isinstance(name, str):
            raise _ToolError("tool name must be a string")
        if name == "recognize":
            text = args.get("text")
            if not isinstance(text, str) or not text.strip():
                raise _ToolError("recognize requires a non-empty `text` string")
            history = args.get("history")
            state = args.get("state")
            if history is not None and not isinstance(history, list):
                raise _ToolError("history must be an array")
            if state is not None and not isinstance(state, dict):
                raise _ToolError("state must be an object")
            payload = self.engine.recognize(
                text, history=history, state=state,
            ).to_dict()
        elif name == "list_intents":
            payload = self.engine.taxonomy.to_dict()
        else:
            raise _ToolError(f"unknown tool: {name}")
        return {
            "content": [
                {"type": "text", "text": json.dumps(payload, ensure_ascii=False)}
            ],
            "structuredContent": payload,
            "isError": False,
        }

    @staticmethod
    def _error(msg_id: Any, code: int, text: str) -> dict:
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": code, "message": text},
        }


class _ToolError(Exception):
    pass


def _read_bounded_line(
    stdin: TextIO, max_line_chars: Optional[int],
) -> tuple[Optional[str], bool]:
    """(line, too_large); line None at EOF.

    Reads with an explicit size so one unbounded line cannot
    exhaust memory before any check runs. An oversized line is
    drained in bounded chunks to its newline (never parsed --
    silent truncation would corrupt the JSON), and the caller
    answers with an explicit error instead."""
    if max_line_chars is None:
        line = stdin.readline()
        return (line, False) if line else (None, False)
    chunk = stdin.readline(max_line_chars + 2)
    if not chunk:
        return None, False
    content_len = len(chunk) - (1 if chunk.endswith("\n") else 0)
    if content_len <= max_line_chars:
        return chunk, False
    # Over the cap: drain the rest of this line in bounded reads.
    while not chunk.endswith("\n"):
        chunk = stdin.readline(max_line_chars + 2)
        if not chunk:
            break
    return None, True


def serve_stdio(
    server: MCPServer, stdin: TextIO, stdout: TextIO,
    max_line_chars: Optional[int] = DEFAULT_MAX_LINE_CHARS,
) -> None:
    """Newline-delimited JSON-RPC loop. Logs must never go to stdout.

    ``max_line_chars`` caps one request line (default 1 Mi chars,
    matching the WSGI body cap); an oversized line gets a
    -32600 error with id null and the loop continues with the
    next line. Pass a larger value for hosts with legitimately
    huge tool schemas, or None to disable (trusted transport
    only)."""
    if max_line_chars is not None and int(max_line_chars) < 1:
        raise ValueError("max_line_chars must be >= 1 or None")
    while True:
        raw, too_large = _read_bounded_line(stdin, max_line_chars)
        if too_large:
            stdout.write(json.dumps(
                MCPServer._error(
                    None, -32600,
                    f"request line exceeds {max_line_chars} chars"),
                ensure_ascii=False) + "\n")
            stdout.flush()
            continue
        if raw is None:
            return
        line = raw.strip()
        if not line:
            continue
        if text_depth_exceeded(line):
            stdout.write(json.dumps(
                MCPServer._error(None, -32600, "message nested too deeply"),
                ensure_ascii=False) + "\n")
            stdout.flush()
            continue
        try:
            message = json.loads(line)
        except (json.JSONDecodeError, RecursionError):
            continue  # not ours to answer; a parse error has no id to echo
        try:
            response = server.handle(message)
        except Exception:
            continue  # one bad line never kills the loop
        if response is not None:
            stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            stdout.flush()


def _llm_recognizer_from_env() -> Optional[LLMRecognizer]:
    base_url = os.environ.get("INTENTKIT_LLM_BASE_URL", "").rstrip("/")
    model = os.environ.get("INTENTKIT_LLM_MODEL", "")
    if not base_url or not model:
        return None
    api_key = os.environ.get("INTENTKIT_LLM_API_KEY", "")

    def chat(system_prompt: str, user_prompt: str) -> str:
        body = json.dumps(
            {
                "model": model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
            },
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.loads(response.read())
        return data["choices"][0]["message"]["content"]

    return LLMRecognizer(chat)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="intentkit MCP server (stdio)")
    parser.add_argument("--taxonomy", required=True, help="path to intents.json")
    parser.add_argument("--max-line-chars", type=int,
                        default=DEFAULT_MAX_LINE_CHARS,
                        help="cap on one request line (chars)")
    args = parser.parse_args(argv)
    engine = Engine(
        Taxonomy.load(args.taxonomy),
        recognizer=_llm_recognizer_from_env(),
        state_secret=os.environ.get("INTENTKIT_STATE_SECRET") or None,
    )
    serve_stdio(MCPServer(engine), sys.stdin, sys.stdout,
                max_line_chars=args.max_line_chars)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
