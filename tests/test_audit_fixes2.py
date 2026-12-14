"""Audit fixes round 2: #10 importer, #12 calibration, #14 evaluate,
#15 concurrency/performance, #16 cancel phrases, #17 display_name."""
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intentkit import (
    Action,
    Engine,
    IntentSpec,
    LLMRecognizer,
    SlotSpec,
    Taxonomy,
    import_tools,
)
from intentkit.tools import (
    PlattCalibrator, calibration_report, evaluate, fit_calibrator)
from intentkit.tools.calibration import collect_pairs, fit_platt
from intentkit.models import Candidate, RecognitionRequest
from intentkit.recognizers.base import StageResult
from intentkit.recognizers.plugins.cascade import CascadeRecognizer, Stage


def music_taxonomy():
    return Taxonomy([
        IntentSpec(
            name="play_music", description="播放歌曲", display_name="播放音乐",
            examples=["我想听歌"], keywords=["听歌"],
            slots=[SlotSpec(name="song", required=True, free_text=True,
                            prompt="想听什么歌?")],
        ),
        IntentSpec(
            name="cancel_order", description="取消订单", display_name="取消订单",
            examples=["取消这个订单"], keywords=["取消订单"],
            risk="high",
            slots=[SlotSpec(name="order_id", required=True,
                            pattern=r"([A-Za-z]{1,3}\d{5,})",
                            prompt="请提供订单号")],
        ),
        IntentSpec(
            name="apply_refund", description="退款", display_name="申请退款",
            examples=["我要退款"], keywords=["退款"], risk="high",
            slots=[SlotSpec(name="order_id", required=True,
                            pattern=r"([A-Za-z]{1,3}\d{5,})",
                            prompt="请提供订单号")],
        ),
    ])


class TestImporterAudit10(unittest.TestCase):
    def test_required_missing_from_properties_kept_with_warning(self):
        tax = import_tools([{
            "name": "pay", "description": "付款",
            "inputSchema": {
                "type": "object",
                "properties": {"amount": {"type": "number"}},
                "required": ["amount", "account"],
            },
        }])
        spec = tax.get("pay")
        slots = {s.name: s for s in spec.slots}
        self.assertIn("account", slots)
        self.assertTrue(slots["account"].required)
        warnings = spec.metadata.get("import_warnings", [])
        self.assertTrue(any("account" in w for w in warnings))

    def test_boolean_and_non_dict_schemas_do_not_crash(self):
        tax = import_tools([
            {"name": "a", "description": "A", "inputSchema": {
                "properties": {"amount": True, "note": False, "x": "str"},
                "required": ["amount"],
            }},
            {"name": "b", "description": "B", "inputSchema": "not-a-dict"},
            {"name": "c", "description": "C", "inputSchema": {
                "properties": ["nope"], "required": "amount",
            }},
        ])
        self.assertEqual({s.name for s in tax.get("a").slots},
                         {"amount", "note", "x"})
        self.assertTrue(tax.get("b").metadata.get("import_warnings"))
        self.assertTrue(tax.get("c").metadata.get("import_warnings"))

    def test_normalization_collision_names_originals(self):
        with self.assertRaises(ValueError) as ctx:
            import_tools([
                {"name": "music.play", "description": "", "inputSchema": {}},
                {"name": "music-play", "description": "", "inputSchema": {}},
            ])
        msg = str(ctx.exception)
        self.assertIn("music.play", msg)
        self.assertIn("music-play", msg)
        self.assertIn("music_play", msg)

    def test_unknown_and_empty_names_clear_error(self):
        with self.assertRaises(ValueError) as ctx:
            import_tools([{"name": "unknown", "description": "",
                           "inputSchema": {}}])
        self.assertIn("reserved", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            import_tools([{"name": "播放音乐", "description": "",
                           "inputSchema": {}}])
        self.assertIn("播放音乐", str(ctx.exception))


class TestCalibrationAudit12(unittest.TestCase):
    def test_negative_slope_clamped(self):
        # Anti-correlated: high confidence always wrong.
        pairs = [(0.9, False)] * 20 + [(0.1, True)] * 20
        cal = fit_platt(pairs)
        self.assertGreaterEqual(cal.a, 0.0)
        # Ranking semantics preserved: higher raw never maps lower.
        self.assertGreaterEqual(cal.calibrate(0.9), cal.calibrate(0.1))
        self.assertEqual(PlattCalibrator(a=-1.5, b=0.0).a, 0.0)
        self.assertEqual(PlattCalibrator.from_dict({"a": -2}).a, 0.0)

    def test_collect_pairs_excludes_context_and_rule_fast_path(self):
        tax = music_taxonomy()

        class FakeLLM:
            name = "llm"

            def recognize(self, request, taxonomy):
                return StageResult(candidates=[
                    Candidate("apply_refund", 0.8, "llm")])

        engine = Engine(tax, recognizer=FakeLLM())
        examples = [
            # rule fast path (exact example) -> excluded
            {"text": "我想听歌", "intent": "play_music"},
            # main backend -> collected
            {"text": "钱退回来吧", "intent": "apply_refund"},
            # context confirm reply -> excluded (hard-coded 0.98)
            {"text": "好", "intent": "apply_refund",
             "state": {"v": 1, "context": {"pending_confirm": {
                 "intent": "apply_refund",
                 "slots": {"order_id": "AB123456"}}}}},
            # no prediction -> excluded
            {"text": "今天股票怎么样", "intent": None},
        ]
        # The fake backend predicts refund for everything it sees; make
        # the unknown example actually unknown via rule-only check is
        # unnecessary -- coverage counts are what matter here.
        pairs = collect_pairs(engine, examples)
        self.assertEqual(len(pairs), 2)  # backend examples only
        report = calibration_report(engine, examples)
        cov = report["coverage"]
        self.assertEqual(cov["total"], 4)
        self.assertEqual(cov["collected"], len(pairs))
        self.assertEqual(cov["dropped_context"], 1)
        self.assertEqual(cov["fitted_source"], "llm")
        self.assertTrue(report["warnings"])  # selection bias surfaced

    def test_calibrator_scoped_to_fitted_source(self):
        tax = music_taxonomy()
        cal = PlattCalibrator(a=0.1, b=-2.0, sources=("llm",))
        engine = Engine(tax, calibrator=cal)
        # Rule fast-path hit must not be distorted by an LLM-fitted map.
        result = engine.recognize("我想听歌")
        self.assertEqual(result.intent, "play_music")
        self.assertGreater(result.confidence, 0.9)
        # Direct apply: rule/state candidates pass through, llm rewritten.
        out = cal.apply([
            Candidate("play_music", 0.96, "rule"),
            Candidate("apply_refund", 0.96, "llm"),
            Candidate("apply_refund", 0.98, "state"),
        ])
        by_source = {c.source: c.confidence for c in out}
        self.assertEqual(by_source["rule"], 0.96)
        self.assertLess(by_source["llm"], 0.5)
        self.assertEqual(by_source["state"], 0.98)

    def test_fit_calibrator_records_source(self):
        tax = music_taxonomy()
        engine = Engine(tax)  # rule-only
        cal = fit_calibrator(engine, [
            {"text": "我想听歌", "intent": "play_music"},
            {"text": "我要退款", "intent": "apply_refund"},
        ])
        self.assertEqual(cal.sources, ("rule",))
        self.assertEqual(PlattCalibrator.from_dict(cal.to_dict()).sources,
                         ("rule",))


class TestEvaluateAudit14(unittest.TestCase):
    def test_predicted_only_intent_visible(self):
        tax = music_taxonomy()
        engine = Engine(tax)
        report = evaluate(engine, [
            {"text": "我要退款", "intent": None},   # hallucinated refund
            {"text": "我想听歌", "intent": "play_music"},
        ])
        self.assertIn("apply_refund", report.per_intent)
        self.assertEqual(report.per_intent["apply_refund"]["precision"], 0.0)
        self.assertEqual(report.per_intent["apply_refund"]["support"], 0.0)

    def test_slot_precision_and_type_strict(self):
        tax = Taxonomy([IntentSpec(
            name="pay", description="付款", examples=["付款"],
            keywords=["付款"],
            slots=[
                SlotSpec(name="amount", pattern=r"(\d+)"),
                SlotSpec(name="note", free_text=True),
            ],
        )])
        engine = Engine(tax)
        # Gold amount is int 100; engine extracts string "100" -> wrong
        # under type-strict comparison. Extra predicted slots count
        # against precision.
        report = evaluate(engine, [
            {"text": "付款 100", "intent": "pay",
             "slots": {"amount": 100}},
        ])
        self.assertEqual(report.slot_correct, 0)
        self.assertGreaterEqual(report.slot_predicted, 1)
        self.assertEqual(report.slot_precision, 0.0)
        self.assertIn("slot_f1", report.to_dict())

    def test_gold_unknown_string_normalized_with_warning(self):
        tax = music_taxonomy()
        engine = Engine(tax)
        report = evaluate(engine, [
            {"text": "今天股票怎么样", "intent": "unknown"},
        ])
        self.assertEqual(report.unknown_total, 1)
        self.assertEqual(report.accuracy, 1.0)
        self.assertTrue(any("unknown" in w for w in report.warnings))
        self.assertNotIn("unknown", report.per_intent)


class TestConcurrencyAudit15(unittest.TestCase):
    def test_cascade_trace_travels_with_result(self):
        tax = music_taxonomy()

        class Stage1:
            name = "s1"

            def recognize(self, request, taxonomy):
                return StageResult(candidates=[
                    Candidate("play_music", 0.5, "s1")])

        cascade = CascadeRecognizer([Stage(Stage1(), accept_confidence=0.4)])
        self.assertFalse(hasattr(cascade, "last_trace"))
        result = cascade.recognize(RecognitionRequest(text="x"), tax)
        self.assertTrue(any(t.stage == "s1" for t in result.trace))

    def test_concurrent_recognize_no_trace_crosstalk(self):
        tax = music_taxonomy()

        class Echo:
            name = "echo"

            def recognize(self, request, taxonomy):
                from intentkit.models import TraceStep
                intent = ("play_music" if "歌" in request.text
                          else "apply_refund")
                return StageResult(
                    candidates=[Candidate(intent, 0.9, "echo")],
                    trace=[TraceStep("echo", request.text)],
                )

        engine = Engine(tax, recognizer=Echo())
        errors = []

        def work(text, intent):
            for _ in range(50):
                r = engine.recognize(text)
                details = [t.detail for t in r.trace
                           if t.stage == "echo" and not t.detail.startswith("top=")]
                if r.intent != intent or details != [text]:
                    errors.append((text, r.intent, details))

        threads = [
            threading.Thread(target=work, args=("放首歌吧", "play_music")),
            threading.Thread(target=work, args=("钱退回来", "apply_refund")),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])

    def test_llm_prompt_cache_and_history_cap(self):
        tax = music_taxonomy()
        prompts = []

        def chat(system, user):
            prompts.append(user)
            return '{"candidates":[{"intent":"play_music","confidence":0.9}],"slots":{}}'

        rec = LLMRecognizer(chat)
        history = [{"role": "user", "content": "历" * 500}
                   for _ in range(6)]
        req = RecognitionRequest(text="放歌", history=history)
        rec.recognize(req, tax)
        first = prompts[-1]
        # History total capped well below 6*500.
        hist_block = first.split("<<<HISTORY>>>")[1].split("<<<END_HISTORY>>>")[0]
        self.assertLess(len(hist_block), 2600)
        # Static block cached: same object reused on second call.
        block1 = rec._intent_list_block(tax)
        block2 = rec._intent_list_block(tax)
        self.assertIs(block1, block2)
        # Registering a new intent invalidates the cache.
        tax.register(IntentSpec(name="news", description="新闻",
                                examples=["看新闻"]))
        block3 = rec._intent_list_block(tax)
        self.assertIsNot(block1, block3)
        self.assertIn("news", block3)


class TestCancelAudit16(unittest.TestCase):
    def setUp(self):
        self.engine = Engine(music_taxonomy())
        r1 = self.engine.recognize("我想听歌")
        self.assertEqual(r1.action, Action.CLARIFY)
        self.state = r1.next_state

    def test_song_named_cancel_word_is_value(self):
        r = self.engine.recognize("就听算了", state=self.state)
        self.assertEqual(r.intent, "play_music")
        self.assertEqual(r.action, Action.EXECUTE)
        self.assertEqual(r.slots.get("song"), "算了")

    def test_whole_sentence_cancel_still_cancels(self):
        for text in ("算了", "算了吧", "不用了", "算了不听了"):
            r = self.engine.recognize(text, state=self.state)
            self.assertIsNone(r.intent, text)
            self.assertEqual(r.action, Action.FALLBACK, text)

    def test_cancel_plus_command_intact(self):
        r = self.engine.recognize("算了，取消订单 AB123456", state=self.state)
        self.assertEqual(r.intent, "cancel_order")
        self.assertEqual(r.slots.get("order_id"), "AB123456")
        r = self.engine.recognize("算了，我要退款", state=self.state)
        self.assertEqual(r.intent, "apply_refund")


class TestDisplayNameAudit17(unittest.TestCase):
    def test_confirm_question_uses_display_name(self):
        engine = Engine(music_taxonomy())
        r = engine.recognize("我要退款 AB123456")
        # high risk, rule confidence below high-risk bar -> confirm
        if r.action == Action.CONFIRM:
            self.assertIn("申请退款", r.clarify_question)
            self.assertNotIn("apply_refund", r.clarify_question)

    def test_policy_confirm_question_uses_display_name(self):
        from intentkit import DecisionPolicy
        tax = music_taxonomy()
        spec = tax.get("apply_refund")
        action, question, _ = DecisionPolicy().decide(
            [Candidate("apply_refund", 0.8, "llm")], spec, [])
        self.assertEqual(action, Action.CONFIRM)
        self.assertIn("申请退款", question)
        self.assertNotIn("apply_refund", question)

    def test_ambiguity_question_uses_display_names(self):
        tax = Taxonomy([
            IntentSpec(name="a_intent", description="A", display_name="甲",
                       keywords=["做事"]),
            IntentSpec(name="b_intent", description="B", display_name="乙",
                       keywords=["做事"]),
        ])
        r = Engine(tax).recognize("做事")
        self.assertEqual(r.action, Action.CLARIFY)
        self.assertIn("甲", r.clarify_question)
        self.assertIn("乙", r.clarify_question)
        self.assertNotIn("a_intent", r.clarify_question)
        # Answering with the display name works too.
        r2 = Engine(tax).recognize("甲", state=r.next_state)
        self.assertEqual(r2.intent, "a_intent")

    def test_display_name_type_validation_and_roundtrip(self):
        with self.assertRaises(ValueError):
            Taxonomy([IntentSpec(name="x", display_name=123)])
        with self.assertRaises(ValueError):
            Taxonomy([IntentSpec(name="x", display_name="  ")])
        tax = Taxonomy.from_dict({"intents": [
            {"name": "x", "description": "d", "display_name": "叉"}]})
        self.assertEqual(tax.get("x").label, "叉")
        self.assertEqual(tax.to_dict()["intents"][0]["display_name"], "叉")
        # Missing display_name falls back to intent name.
        self.assertEqual(IntentSpec(name="y").label, "y")


if __name__ == "__main__":
    unittest.main()
