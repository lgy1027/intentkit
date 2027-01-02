"""v0.4 pre-release hardening (Gemini review checklist):
old-state upgrade path, secure defaults, trimmed public API,
version consistency."""
import os
import re
import unittest
import unittest.mock
import warnings
from pathlib import Path

import intentkit
from intentkit import Engine, Taxonomy
from intentkit.adapters import make_wsgi_app
from intentkit.adapters.mcp import MCPServer
from intentkit.state import StateCodec

ROOT = Path(__file__).resolve().parents[1]


def taxonomy():
    return Taxonomy.from_dict({"name": "demo", "intents": [
        {"name": "play_music", "description": "播放歌曲",
         "examples": ["我想听歌"], "keywords": ["听歌"],
         "slots": [{"name": "song", "required": True,
                    "free_text": True, "prompt": "想听什么歌?"}]},
        {"name": "apply_refund", "description": "申请退款",
         "risk": "high", "examples": ["我要退款"],
         "keywords": ["退款"],
         "slots": [{"name": "order_id", "required": True,
                    "pattern": r"[A-Z]{2}\d{6}",
                    "prompt": "请提供订单号"}]},
    ]})


# v0.3-issued state: v1 shape, no envelope keys.
V03_STATE = {"v": 1, "context": {
    "clarify_kind": "slot_fill", "active_intent": "play_music", "slots": {},
    "awaiting_slot": "song", "attempts": 0}}


class TestOldStateUpgrade(unittest.TestCase):
    def test_v03_no_envelope_accepted_without_secret(self):
        r = Engine(taxonomy()).recognize("晴天", state=dict(V03_STATE))
        self.assertEqual(r.intent, "play_music")
        self.assertEqual(r.action.value, "execute")

    def test_v03_signed_same_secret_accepted(self):
        signed = StateCodec("real-secret-value").sign(
            {"v": 1, "context": dict(V03_STATE["context"])})
        engine = Engine(taxonomy(), state_secret="real-secret-value")
        r = engine.recognize("晴天", state=signed)
        self.assertEqual(r.intent, "play_music")
        self.assertEqual(r.action.value, "execute")

    def test_v03_unsigned_rejected_not_raised_when_secret_new(self):
        engine = Engine(taxonomy(), state_secret="real-secret-value")
        r = engine.recognize("晴天", state=dict(V03_STATE))
        self.assertEqual(
            r.metadata.get("state_rejected_reason"),
            "signature_invalid")

    def test_malformed_states_reset_never_raise(self):
        engine = Engine(taxonomy())
        bad_states = [
            {"active_intent": "play_music"},          # flat pre-v1
            {"v": 2, "context": {}},                  # unknown version
            {"v": 1, "context": "x"},
            {"v": 1, "context": {"active_intent": ["x"]}},
            {"v": 1, "context": {"last_intent": {"a": 1}}},
            {"v": 1, "context": {"slots": "x"}},
            {"v": 1, "context": {}, "queue": [1]},
            {"v": 1, "context": {}, "exp": "soon"},
            "garbage", [1, 2], None,
        ]
        for state in bad_states:
            r = engine.recognize("晴天", state=state)
            self.assertIsNotNone(r.action, state)


class TestSecureDefaults(unittest.TestCase):
    def test_empty_secret_raises(self):
        for bad in ("", "   ", b""):
            with self.assertRaises(ValueError):
                Engine(taxonomy(), state_secret=bad)
        engine = Engine(taxonomy())
        with self.assertRaises(ValueError):
            engine.set_state_secret("")

    def test_placeholder_secret_warns(self):
        with self.assertWarns(UserWarning):
            Engine(taxonomy(), state_secret="changeme")

    def test_adapters_refuse_without_secret(self):
        # Fail closed (audit 2026-12-25): warning-only let forged
        # state through in production; explicit opt-in warns.
        env = {k: v for k, v in os.environ.items()
               if k != "INTENTKIT_STATE_SECRET"}
        with unittest.mock.patch.dict(os.environ, env, clear=True):
            with self.assertRaises(ValueError):
                make_wsgi_app(Engine(taxonomy()))
            with self.assertRaises(ValueError):
                MCPServer(Engine(taxonomy()))
            with self.assertWarns(UserWarning):
                make_wsgi_app(Engine(taxonomy()),
                              allow_unsigned_state=True)
            with self.assertWarns(UserWarning):
                MCPServer(Engine(taxonomy()),
                          allow_unsigned_state=True)

    def test_mcp_server_version_matches_package(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            server = MCPServer(Engine(taxonomy()),
                               allow_unsigned_state=True)
        self.assertEqual(server.version, intentkit.__version__)


class TestPublicApi(unittest.TestCase):
    def test_internal_names_not_exported(self):
        for name in ("NamespaceSnapshot", "SessionState",
                     "schema_hash", "IntentGroup",
                     "enrich_cache_key", "ENRICH_PROMPT_VERSION",
                     "RULE_FAST_PATH_LEVELS", "META_ENRICHED_BY"):
            self.assertNotIn(name, intentkit.__all__)
            self.assertFalse(hasattr(intentkit, name), name)

    def test_version_consistent_with_pyproject(self):
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        match = re.search(r'^version = "([^"]+)"', text, re.M)
        self.assertIsNotNone(match)
        self.assertEqual(match.group(1), intentkit.__version__)
        self.assertEqual(intentkit.__version__, "0.7.0")


if __name__ == "__main__":
    unittest.main()
