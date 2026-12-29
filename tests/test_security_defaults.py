"""Security-default regressions (思思 full audit 2026-12-25).

Adapters that take state from an untrusted channel refuse to
start unsigned; logging masks by default; built-in endpoint
clients cap response size; ReDoS screening fails closed when
the private regex parser is unavailable.
"""
import io
import json
import os
import unittest
import urllib.request
import warnings
from unittest import mock

from intentkit import Engine, IntentSpec, Taxonomy
from intentkit._http import read_limited
from intentkit.adapters import make_wsgi_app
from intentkit.adapters.mcp import MCPServer
from intentkit.feedback import build_log_entry, resolve_mask_fn
from intentkit.models import RecognitionResult, Action
import intentkit.patterns as patterns
from intentkit.patterns import check_pattern

TAX = Taxonomy([
    IntentSpec(name="call", display_name="打电话",
               keywords=["打电话"], examples=["打电话"],
               rule_fast_path="full"),
])
REAL_SECRET = "test-only-long-random-secret-0123456789"


def wsgi_call(app, path, method="GET", payload=None):
    body = json.dumps(payload or {}).encode()
    environ = {
        "PATH_INFO": path, "REQUEST_METHOD": method,
        "CONTENT_LENGTH": str(len(body)),
        "wsgi.input": io.BytesIO(body),
    }
    captured = {}
    out = app(environ, lambda status, headers:
              captured.update(status=status))
    return captured["status"], json.loads(b"".join(out))


class TestAdapterSecretGate(unittest.TestCase):
    def setUp(self):
        self._env = mock.patch.dict(os.environ, {}, clear=False)
        self._env.start()
        os.environ.pop("INTENTKIT_STATE_SECRET", None)

    def tearDown(self):
        self._env.stop()

    def test_wsgi_refuses_unsigned(self):
        with self.assertRaises(ValueError):
            make_wsgi_app(Engine(TAX))

    def test_mcp_refuses_unsigned(self):
        with self.assertRaises(ValueError):
            MCPServer(Engine(TAX))

    def test_placeholder_secret_refused(self):
        with self.assertRaises(ValueError):
            make_wsgi_app(Engine(TAX, state_secret="changeme"))
        with mock.patch.dict(
                os.environ, {"INTENTKIT_STATE_SECRET": "secret"}):
            with self.assertRaises(ValueError):
                MCPServer(Engine(TAX))

    def test_allow_unsigned_warns_and_serves(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            app = make_wsgi_app(Engine(TAX),
                                allow_unsigned_state=True)
        self.assertTrue(any("allow_unsigned_state" in str(w.message)
                            for w in caught))
        status, _ = wsgi_call(app, "/recognize", "POST",
                              {"text": "打电话"})
        self.assertEqual(status, "200 OK")

    def test_env_secret_installs_and_serves(self):
        engine = Engine(TAX)
        with mock.patch.dict(
                os.environ,
                {"INTENTKIT_STATE_SECRET": REAL_SECRET}):
            make_wsgi_app(engine)
        self.assertTrue(engine.state_secret_set)

    def test_intents_hidden_by_default(self):
        app = make_wsgi_app(Engine(TAX, state_secret=REAL_SECRET))
        status, _ = wsgi_call(app, "/intents")
        self.assertEqual(status, "404 Not Found")
        app = make_wsgi_app(Engine(TAX, state_secret=REAL_SECRET),
                            expose_intents=True)
        status, payload = wsgi_call(app, "/intents")
        self.assertEqual(status, "200 OK")
        self.assertIn("intents", payload)


class TestMaskByDefault(unittest.TestCase):
    def _log_text(self, **engine_kwargs):
        entries = []
        engine = Engine(TAX, log_sink=entries.append,
                        **engine_kwargs)
        engine.recognize("打电话给13812345678")
        return entries[0]["text"]

    def test_default_masks_phone(self):
        self.assertNotIn("13812345678", self._log_text())

    def test_false_keeps_raw(self):
        self.assertIn("13812345678",
                      self._log_text(mask_fn=False))

    def test_custom_mask_passes_through(self):
        self.assertEqual(
            self._log_text(mask_fn=lambda t: "[x]"), "[x]")

    def test_bad_mask_fn_raises(self):
        with self.assertRaises(TypeError):
            Engine(TAX, mask_fn="nope")
        with self.assertRaises(TypeError):
            resolve_mask_fn(42)

    def test_builder_defaults_masked(self):
        result = RecognitionResult(
            intent="call", confidence=0.9, action=Action.EXECUTE)
        entry = build_log_entry(
            text="打电话给13812345678", state=None, metadata=None,
            result=result, latency_ms=1)
        self.assertNotIn("13812345678", entry["text"])
        raw = build_log_entry(
            text="打电话给13812345678", state=None, metadata=None,
            result=result, latency_ms=1, mask_fn=None)
        self.assertIn("13812345678", raw["text"])


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class TestBoundedReads(unittest.TestCase):
    def test_read_limited_rejects_oversize(self):
        with self.assertRaises(ValueError):
            read_limited(_FakeResponse(b"x" * 100), 10)
        self.assertEqual(
            read_limited(_FakeResponse(b"x" * 10), 10), b"x" * 10)

    def test_decision_client_caps_response(self):
        from intentkit.recognizers.plugins.decision import (
            make_http_decision_client)
        client = make_http_decision_client("http://127.0.0.1:9")
        huge = _FakeResponse(b"x" * (2 * 1024 * 1024))
        with mock.patch.object(urllib.request, "urlopen",
                               return_value=huge):
            with self.assertRaises(ValueError):
                client({}, {})


    def test_oversize_decision_response_degrades_not_crashes(self):
        # Runtime path: a capped-out endpoint must degrade to
        # low_confidence/fallback with trace, never crash
        # recognize() (思思复核 2026-12-25).
        from intentkit.recognizers.plugins.decision import (
            DecisionModelRecognizer, make_http_decision_client)
        tax = Taxonomy([
            IntentSpec(name=f"t{i}", display_name=f"业务{i}",
                       keywords=["业务"], examples=["业务"])
            for i in range(10)])
        huge = _FakeResponse(b"x" * (2 * 1024 * 1024))
        with mock.patch.object(urllib.request, "urlopen",
                               return_value=huge):
            engine = Engine(
                tax,
                coarse_retriever=DecisionModelRecognizer(
                    make_http_decision_client("http://127.0.0.1:9")))
            result = engine.recognize("讲个笑话")
        self.assertEqual(result.action, Action.FALLBACK)
        self.assertTrue(any(
            "low_confidence" in t.detail for t in result.trace))


class TestRedosFailClosed(unittest.TestCase):
    def test_parser_unavailable_rejects_complex(self):
        def boom():
            raise ImportError("parser gone")
        with mock.patch.object(patterns, "_load_re_parser", boom):
            # Simple strong-format shapes still pass.
            check_pattern(r"^[A-Z]+\d+$", "t")
            check_pattern(r"(深圳|广州)", "t")
            # Quantified groups / backrefs cannot be proven
            # safe without the parser: rejected, even shapes
            # the real parser would clear.
            for pattern in (r"(a+)+$", r"(\d+-)+", r"(.+)\1"):
                with self.assertRaises(ValueError, msg=pattern):
                    check_pattern(pattern, "t")
        # With the parser present the anchored shape is fine.
        check_pattern(r"(\d+-)+", "t")


if __name__ == "__main__":
    unittest.main()
