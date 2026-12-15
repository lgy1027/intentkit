"""Decoupling refactor + v0.3.0 compatibility-layer removal:
protocol substitution, strict state format, single Engine
configuration channel, no deprecated names or import shims."""
import subprocess
import sys
import unittest
from pathlib import Path

from intentkit import Action, Candidate, Engine, StageResult, Taxonomy
from intentkit.models import IntentSpec, SlotSpec

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
SRC = Path(__file__).resolve().parent.parent / "src"


def voice_taxonomy():
    return Taxonomy.load(EXAMPLES / "voice-assistant" / "intents.json")


class FakeFastPath:
    """FastPathRecognizer protocol double: accepts everything it sees."""

    name = "fake_fast"
    is_fast_path = True

    def __init__(self, intent="play_news", confidence=0.99, accept=True):
        self.intent = intent
        self.confidence = confidence
        self._accept = accept
        self.calls = 0

    def recognize(self, request, taxonomy):
        self.calls += 1
        return StageResult(candidates=[
            Candidate(self.intent, self.confidence, source=self.name)])

    def accepts(self, stage):
        return self._accept


class CountingBackend:
    name = "counting"

    def __init__(self):
        self.calls = 0

    def recognize(self, request, taxonomy):
        self.calls += 1
        return StageResult(candidates=[
            Candidate("query_weather", 0.99, source=self.name)])


class FastPathProtocolTest(unittest.TestCase):
    def test_fake_fast_path_accepts_backend_never_wakes(self):
        backend = CountingBackend()
        engine = Engine(voice_taxonomy(), recognizer=backend,
                        fast_path=FakeFastPath())
        result = engine.recognize("随便说点什么")
        self.assertEqual(result.intent, "play_news")
        self.assertEqual(backend.calls, 0)

    def test_fake_fast_path_rejects_backend_wakes(self):
        backend = CountingBackend()
        engine = Engine(voice_taxonomy(), recognizer=backend,
                        fast_path=FakeFastPath(accept=False))
        result = engine.recognize("随便说点什么")
        self.assertEqual(result.intent, "query_weather")
        self.assertEqual(backend.calls, 1)

    def test_fast_path_disabled(self):
        backend = CountingBackend()
        engine = Engine(voice_taxonomy(), recognizer=backend,
                        fast_path=None)
        result = engine.recognize("打开空调")
        self.assertEqual(result.intent, "query_weather")
        self.assertEqual(backend.calls, 1)
        self.assertTrue(any(t.stage == "fast_path"
                            and t.detail == "disabled"
                            for t in result.trace))

    def test_fast_path_disabled_no_backend_no_crash(self):
        engine = Engine(voice_taxonomy(), fast_path=None)
        result = engine.recognize("打开空调")
        self.assertIsNone(result.intent)
        self.assertEqual(result.action, Action.FALLBACK)

    def test_no_rule_recognizer_alias(self):
        with self.assertRaises(TypeError):
            Engine(voice_taxonomy(), rule_recognizer=FakeFastPath())
        engine = Engine(voice_taxonomy(), fast_path=FakeFastPath())
        self.assertFalse(hasattr(engine, "rule_recognizer"))
        self.assertFalse(hasattr(engine, "registry"))


class FakeCalibrator:
    """Calibrator protocol double (no describe(): generic trace)."""

    def apply(self, candidates):
        return [Candidate(c.intent, 0.5, source=c.source)
                for c in candidates]


class CalibratorProtocolTest(unittest.TestCase):
    def test_fake_calibrator_injected(self):
        engine = Engine(voice_taxonomy(), calibrator=FakeCalibrator())
        result = engine.recognize("打开空调")
        self.assertEqual(result.confidence, 0.5)
        self.assertTrue(any(t.stage == "calibration"
                            and t.detail == "calibration applied"
                            for t in result.trace))


class EngineKwargsTest(unittest.TestCase):
    """One configuration channel: explicit keyword arguments."""

    def test_kwargs_configure_engine(self):
        engine = Engine(voice_taxonomy(), max_text_chars=9,
                        multi_intent=False)
        self.assertEqual(engine.max_text_chars, 9)
        self.assertFalse(engine.multi_intent)

    def test_unknown_argument_rejected(self):
        with self.assertRaises(TypeError):
            Engine(voice_taxonomy(), rewriter=lambda x: x)
        with self.assertRaises(TypeError):
            Engine(voice_taxonomy(), domain_boost=0.1)
        with self.assertRaises(TypeError):
            Engine(voice_taxonomy(), config=object())


class StateVersionTest(unittest.TestCase):
    def test_new_state_is_versioned_and_namespaced(self):
        engine = Engine(voice_taxonomy())
        result = engine.recognize("我想听歌")
        state = result.next_state
        self.assertEqual(state["v"], 1)
        self.assertEqual(state["context"]["awaiting_slot"], "song")
        # No flat mirror: envelope + context(/queue/_sig) only.
        self.assertEqual(
            set(state),
            {"v", "ns", "schema_hash", "exp", "nonce",
             "snapshot_id", "context"})

    def test_empty_state_stays_empty(self):
        engine = Engine(voice_taxonomy())
        result = engine.recognize("今天天气怎么样啊啊啊")
        if result.action == Action.FALLBACK:
            self.assertEqual(result.next_state, {})

    def test_unversioned_flat_state_discarded(self):
        engine = Engine(voice_taxonomy())
        flat = {
            "active_intent": "play_music",
            "awaiting_slot": "song",
            "slots": {},
            "attempts": 0,
            "confidence": 0.9,
        }
        result = engine.recognize("晴天", state=flat)
        self.assertTrue(any(
            t.stage == "state" and "unsupported state version" in t.detail
            for t in result.trace))
        self.assertNotEqual(result.slots.get("song"), "晴天")

    def test_unknown_version_discarded_with_trace(self):
        engine = Engine(voice_taxonomy())
        forged = {"v": 99, "context": {"awaiting_slot": "song",
                                       "active_intent": "play_music"}}
        result = engine.recognize("晴天", state=forged)
        self.assertTrue(any(
            t.stage == "state" and "unsupported state version" in t.detail
            for t in result.trace))
        # Discarded: not treated as a song slot fill.
        self.assertNotEqual(result.slots.get("song"), "晴天")

    def test_unknown_top_level_state_keys_discarded(self):
        engine = Engine(voice_taxonomy())
        state = {
            "v": 1,
            "context": {"active_intent": "play_music",
                        "awaiting_slot": "song", "slots": {},
                        "attempts": 0, "confidence": 0.9},
            "awaiting_slot": "city",  # flat mirror shape: not accepted
        }
        result = engine.recognize("晴天", state=state)
        self.assertTrue(any(
            t.stage == "state" and "unknown state keys" in t.detail
            for t in result.trace))
        self.assertNotEqual(result.slots.get("song"), "晴天")

    def test_signed_versioned_state_round_trip_and_tamper(self):
        engine = Engine(voice_taxonomy(), state_secret="s3cret")
        first = engine.recognize("我想听歌")
        self.assertIn("_sig", first.next_state)
        second = engine.recognize("晴天", state=first.next_state)
        self.assertEqual(second.slots.get("song"), "晴天")
        tampered = dict(first.next_state)
        tampered["context"] = dict(tampered["context"],
                                   awaiting_slot="city")
        third = engine.recognize("晴天", state=tampered)
        self.assertTrue(any(t.stage == "state" for t in third.trace))
        self.assertNotEqual(third.slots.get("song"), "晴天")


class MetadataExplicitTest(unittest.TestCase):
    def test_metadata_rule_fast_path_is_load_error(self):
        with self.assertRaises(ValueError):
            IntentSpec.from_dict({
                "name": "x", "description": "d",
                "metadata": {"rule_fast_path": False},
            })

    def test_explicit_field_round_trips(self):
        spec = IntentSpec.from_dict({"name": "x", "rule_fast_path": False})
        self.assertIs(spec.rule_fast_path, False)
        self.assertIs(
            IntentSpec.from_dict(spec.to_dict()).rule_fast_path, False)

    def test_rule_fast_path_must_be_bool(self):
        tax = Taxonomy()
        with self.assertRaises(ValueError):
            tax.register(IntentSpec(name="x", rule_fast_path="yes"))


class NoCompatSurfaceTest(unittest.TestCase):
    def test_old_module_paths_gone(self):
        import importlib
        for mod in ("intentkit.enrich", "intentkit.evaluate",
                    "intentkit.calibration", "intentkit.evaluation",
                    "intentkit.registry",
                    "intentkit.recognizers.plugins.frozen"):
            with self.assertRaises(ModuleNotFoundError, msg=mod):
                importlib.import_module(mod)

    def test_old_top_level_names_gone(self):
        import intentkit
        for name in ("EngineConfig", "evaluate", "enrich_taxonomy",
                     "PlattCalibrator", "load_dataset", "SLOT_TYPES",
                     "extract_typed", "normalize_value"):
            self.assertFalse(hasattr(intentkit, name), name)
            self.assertNotIn(name, intentkit.__all__)

    def test_import_intentkit_does_not_load_tools(self):
        code = (
            "import sys, intentkit; "
            "loaded=[m for m in sys.modules if m.startswith("
            "'intentkit.tools')]; "
            "assert not loaded, loaded; print('clean')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"},
            capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("clean", proc.stdout)


if __name__ == "__main__":
    unittest.main()
