"""Step 4: SetFit plugin + artifact package + reflux hook.

Four 定稿 scenarios: hash-match direct / low-confidence gray /
hash-drift degrade / corrupt-model degrade; plus router_mode
off/shadow, scope-before-truncation, deleted-label masking,
artifact round-trip, WordPiece tokenizer, non-blocking JSONL sink.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intentkit import AsyncJsonlLogSink, Engine, IntentSpec, Taxonomy
from intentkit.models import RecognitionRequest, SlotSpec
from intentkit.recognizers.base import (
    DIRECT_HIT, GRAY_ZONE, LOW_CONFIDENCE)
from intentkit.recognizers.plugins import (
    SetFitRecognizer, WordPieceTokenizer, build_manifest,
    toolset_hash, write_artifact)

LABELS = [f"intent_{i}" for i in range(12)]


def make_taxonomy(n=12, description_suffix=""):
    return Taxonomy([IntentSpec(
        name=f"intent_{i}",
        description=f"功能{i}说明{description_suffix}",
        examples=[f"请办理第{i}号业务"],
        slots=[SlotSpec(name="biz_id")]) for i in range(n)])


def make_recognizer(taxonomy, *, vec=None, mode="active", **kw):
    """Injected encoder/head: vec[0] drives intent_1 hard."""
    manifest = build_manifest(
        taxonomy, LABELS, model_version="test-1",
        router_mode=mode, embedding_dim=4)
    head_w = [[0.0] * 12 for _ in range(4)]
    head_w[0][1] = 6.0   # dim0 -> intent_1
    head_w[1][2] = 6.0   # dim1 -> intent_2
    return SetFitRecognizer(
        manifest=manifest,
        encode_fn=lambda text: vec if vec is not None
        else [1.0, 0.0, 0.0, 0.0],
        head_weights=head_w, head_bias=[0.0] * 12, **kw)


class TestFourScenarios(unittest.TestCase):
    def test_hash_match_direct(self):
        tax = make_taxonomy()
        rec = make_recognizer(tax)
        stage = rec.recognize(
            RecognitionRequest(text="办理业务"), tax)
        self.assertEqual(stage.decision, DIRECT_HIT)
        self.assertEqual(stage.candidates[0].intent, "intent_1")
        self.assertGreater(stage.candidates[0].confidence, 0.9)
        info = stage.answers["setfit"]
        self.assertTrue(info["hash_match"])
        self.assertEqual(info["status"], "ok")

    def test_low_confidence_gray_and_low(self):
        tax = make_taxonomy()
        # Split evidence intent_1/intent_2 -> gray (margin ~0).
        rec = make_recognizer(tax, vec=[0.5, 0.5, 0.0, 0.0])
        stage = rec.recognize(RecognitionRequest(text="x"), tax)
        self.assertEqual(stage.decision, GRAY_ZONE)
        # No evidence at all: uniform 1/12 < gray floor -> low.
        rec = make_recognizer(tax, vec=[0.0, 0.0, 0.0, 0.0])
        stage = rec.recognize(RecognitionRequest(text="x"), tax)
        self.assertEqual(stage.decision, LOW_CONFIDENCE)

    def test_hash_drift_degrades_direct_to_gray(self):
        tax = make_taxonomy()
        rec = make_recognizer(tax)
        drifted = make_taxonomy(description_suffix="（改版）")
        stage = rec.recognize(
            RecognitionRequest(text="办理业务"), drifted)
        self.assertEqual(stage.decision, GRAY_ZONE)
        self.assertEqual(stage.answers["setfit"]["raw_decision"],
                         DIRECT_HIT)
        self.assertFalse(stage.answers["setfit"]["hash_match"])
        self.assertEqual(stage.answers["setfit"]["status"],
                         "hash_drift")
        self.assertTrue(stage.candidates)  # Top-K still for LLM

    def test_corrupt_model_degrades_to_gray(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "manifest.json").write_text(
                json.dumps(build_manifest(
                    make_taxonomy(), LABELS, model_version="bad",
                    router_mode="active", embedding_dim=4)),
                encoding="utf-8")
            Path(tmp, "head.bin").write_bytes(b"\x00\x01")  # truncated
            rec = SetFitRecognizer(tmp)
            stage = rec.recognize(
                RecognitionRequest(text="办理业务"), make_taxonomy())
            self.assertEqual(stage.decision, GRAY_ZONE)
            self.assertEqual(stage.candidates, [])
            self.assertEqual(stage.answers["setfit"]["status"],
                             "degraded")
            self.assertIn("error", stage.answers["setfit"])

    def test_encoder_exception_degrades_to_gray(self):
        tax = make_taxonomy()
        manifest = build_manifest(tax, LABELS, model_version="t",
                                  router_mode="active",
                                  embedding_dim=4)

        def boom(text):
            raise RuntimeError("onnx exploded")

        rec = SetFitRecognizer(
            manifest=manifest, encode_fn=boom,
            head_weights=[[0.0] * 12] * 4, head_bias=[0.0] * 12)
        stage = rec.recognize(RecognitionRequest(text="x"), tax)
        self.assertEqual(stage.decision, GRAY_ZONE)
        self.assertEqual(stage.answers["setfit"]["status"], "degraded")


class TestRouterModes(unittest.TestCase):
    def test_off_never_loads_and_returns_low(self):
        rec = SetFitRecognizer("/nonexistent/artifact",
                               router_mode="off")
        stage = rec.recognize(
            RecognitionRequest(text="x"), make_taxonomy())
        self.assertEqual(stage.decision, LOW_CONFIDENCE)
        self.assertEqual(stage.candidates, [])
        self.assertEqual(stage.answers["setfit"]["status"], "off")

    def test_shadow_computes_but_does_not_route(self):
        tax = make_taxonomy()
        entries = []
        rec = make_recognizer(tax, mode="shadow",
                              log_sink=entries.append)
        stage = rec.recognize(
            RecognitionRequest(text="办理业务"), tax)
        self.assertEqual(stage.decision, LOW_CONFIDENCE)
        self.assertEqual(stage.answers["setfit"]["raw_decision"],
                         DIRECT_HIT)
        self.assertEqual(stage.candidates[0].intent, "intent_1")
        self.assertEqual(entries[0]["router_mode"], "shadow")
        self.assertEqual(entries[0]["decision"], LOW_CONFIDENCE)


class TestScopeAndMasking(unittest.TestCase):
    def test_allowed_intents_cropped_before_topk(self):
        tax = make_taxonomy()
        rec = make_recognizer(tax)
        stage = rec.recognize(RecognitionRequest(
            text="x", allowed_intents=("intent_2", "intent_3")), tax)
        self.assertTrue(all(c.intent in ("intent_2", "intent_3")
                            for c in stage.candidates))
        self.assertNotEqual(stage.decision, DIRECT_HIT)

    def test_deleted_label_masked(self):
        tax = make_taxonomy()
        rec = make_recognizer(tax)
        smaller = Taxonomy([s for s in make_taxonomy().all()
                            if s.name != "intent_1"])
        stage = rec.recognize(RecognitionRequest(text="x"), smaller)
        self.assertNotIn("intent_1",
                         [c.intent for c in stage.candidates])


class TestArtifactPackage(unittest.TestCase):
    def test_toolset_hash_contract(self):
        tax = make_taxonomy()
        base = toolset_hash(tax.all())
        # Order-insensitive; examples excluded.
        shuffled = Taxonomy(list(reversed(make_taxonomy().all())))
        self.assertEqual(base, toolset_hash(shuffled.all()))
        changed = make_taxonomy()
        changed.get("intent_1").examples = ["完全不同的说法"]
        self.assertEqual(base, toolset_hash(changed.all()))
        # Description / parameter changes drift the hash.
        self.assertNotEqual(base, toolset_hash(
            make_taxonomy(description_suffix="x").all()))
        renamed = make_taxonomy()
        renamed.get("intent_1").slots = [SlotSpec(name="other_id")]
        self.assertNotEqual(base, toolset_hash(renamed.all()))

    def test_write_and_load_round_trip(self):
        tax = make_taxonomy()
        manifest = build_manifest(tax, LABELS, model_version="rt-1",
                                  router_mode="active",
                                  embedding_dim=4)
        head_w = [[0.0] * 12 for _ in range(4)]
        head_w[0][1] = 6.0
        with tempfile.TemporaryDirectory() as tmp:
            write_artifact(tmp, manifest, head_w, [0.0] * 12)
            saved = json.loads(Path(tmp, "manifest.json").read_text(
                encoding="utf-8"))
            for key in ("schema_version", "model_version",
                        "toolset_hash", "ordered_tool_ids",
                        "thresholds", "router_mode"):
                self.assertIn(key, saved)
            rec = SetFitRecognizer(
                tmp, encode_fn=lambda text: [1.0, 0.0, 0.0, 0.0])
            stage = rec.recognize(
                RecognitionRequest(text="办理业务"), tax)
            self.assertEqual(stage.decision, DIRECT_HIT)
            self.assertEqual(stage.candidates[0].intent, "intent_1")


class TestTokenizer(unittest.TestCase):
    def test_wordpiece_chinese_and_ascii(self):
        vocab = {"[PAD]": 0, "[UNK]": 100, "[CLS]": 101,
                 "[SEP]": 102, "查": 200, "询": 201, "订": 202,
                 "单": 203, "order": 300, "##s": 301, "1": 400,
                 "##2": 401, "##3": 402}
        tok = WordPieceTokenizer(vocab)
        self.assertEqual(tok.encode("查询订单"),
                         [101, 200, 201, 202, 203, 102])
        self.assertEqual(tok.encode("orders 123"),
                         [101, 300, 301, 400, 401, 402, 102])
        self.assertEqual(tok.encode("龘"), [101, 100, 102])


class TestRefluxHook(unittest.TestCase):
    def test_router_log_fields_and_masking(self):
        tax = make_taxonomy()
        entries = []
        rec = make_recognizer(tax, log_sink=entries.append,
                              mask_fn=lambda t: "[masked]")
        rec.recognize(RecognitionRequest(
            text="我的订单号是123", metadata={"session_id": "s1"}), tax)
        (entry,) = entries
        self.assertEqual(entry["kind"], "router_decision")
        self.assertEqual(entry["text"], "[masked]")
        # mask set: session id logged as stable hash only
        self.assertTrue(entry["session_id"].startswith("sess:"))
        self.assertNotIn("s1", entry["session_id"].split(":", 1)[1][:2])
        self.assertEqual(entry["top1"], "intent_1")
        self.assertTrue(entry["hash_match"])
        self.assertIsNone(entry["final_intent"])
        self.assertIsNone(entry["outcome"])
        for key in ("id", "ts", "namespace", "router_mode",
                    "model_version", "toolset_hash",
                    "manifest_toolset_hash", "status", "decision",
                    "candidates", "top1_confidence", "margin",
                    "latency_ms"):
            self.assertIn(key, entry)

    def test_sink_failure_swallowed(self):
        tax = make_taxonomy()

        def bad_sink(entry):
            raise RuntimeError("disk full")

        rec = make_recognizer(tax, log_sink=bad_sink)
        stage = rec.recognize(RecognitionRequest(text="x"), tax)
        self.assertEqual(stage.decision, DIRECT_HIT)

    def test_async_jsonl_sink_nonblocking_and_drains(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "router.jsonl"
            with AsyncJsonlLogSink(path, max_queue=100) as sink:
                for i in range(50):
                    sink({"kind": "router_decision", "i": i})
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 50)
            self.assertEqual(json.loads(lines[-1])["i"], 49)
            self.assertEqual(sink.dropped, 0)


class TestEngineIntegration(unittest.TestCase):
    def test_direct_skips_llm_gray_reviews(self):
        tax = make_taxonomy()
        for spec in tax.all():
            spec.slots = []  # no-slot tools: direct stays zero-LLM
        calls = []

        def llm(system, user):
            calls.append(user)
            return ('{"candidates": [{"intent": "intent_1",'
                    ' "confidence": 0.9}], "slots": {}}')

        from intentkit import LLMRecognizer
        engine = Engine(tax, recognizer=LLMRecognizer(llm),
                        coarse_retriever=make_recognizer(tax))
        result = engine.recognize("请办理业务")
        self.assertEqual(result.intent, "intent_1")
        self.assertEqual(calls, [])  # direct: zero LLM

        engine = Engine(
            tax, recognizer=LLMRecognizer(llm),
            coarse_retriever=make_recognizer(
                tax, vec=[0.5, 0.5, 0.0, 0.0]))
        result = engine.recognize("请办理业务")
        self.assertEqual(result.intent, "intent_1")
        self.assertTrue(calls)  # gray: LLM disambiguates Top-K


if __name__ == "__main__":
    unittest.main()
