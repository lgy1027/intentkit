"""Regression tests for the 654814f full-review pre-merge subset
(8 required) + 思思's 3 small items. Each test reproduces the
probe that confirmed the finding before the fix."""
import unittest

from intentkit import Engine, IntentSpec, SlotSpec, Taxonomy
from intentkit.models import Candidate, RecognitionRequest
from intentkit.normalize import parse_chinese_number
from intentkit.recognizers.base import DIRECT_HIT, StageResult
from intentkit.recognizers.llm import LLMRecognizer
from intentkit.recognizers.plugins.decision import DecisionModelRecognizer
from intentkit.slots import extract_slots_detailed, hard_validate_value
from intentkit.grounding import ground_backend_slots
from intentkit.tools.evaluate import GateReport, run_gate


def spec(name, slots=(), risk="low", examples=(), keywords=()):
    return IntentSpec(name=name, display_name=name, description=name,
                      examples=list(examples), keywords=list(keywords),
                      slots=list(slots), risk=risk)


class OldValueBackend:
    name = "llm"

    def recognize(self, request, taxonomy, restrict_to=None):
        return StageResult(
            candidates=[Candidate("book", 0.95, "llm")],
            slots={"destination": "北京", "party": 3},
            slots_raw={"destination": "北京", "party": "3"})


class CorrectionArbitrationTest(unittest.TestCase):
    def test_correction_value_wins_over_backend_old_mention(self):
        # Core R1: semantic + strong-format slots alike; the
        # backend echoing the superseded mention must not execute.
        book = spec("book", [
            SlotSpec("destination", required=True,
                     pattern=r"(北京|上海)"),
            SlotSpec("party", type="integer", required=True,
                     unit="个人"),
        ], examples=["订票去北京"], keywords=["订票"])
        engine = Engine(Taxonomy(name="t", intents=[book]),
                        recognizer=OldValueBackend())
        result = engine.recognize("订票去北京3个人，改成上海，改成5个人")
        self.assertEqual(result.action.value, "execute")
        self.assertEqual(result.slots,
                         {"destination": "上海", "party": 5})


class GroundingTest(unittest.TestCase):
    def test_string_raw_value_mismatch_dropped(self):
        book = spec("book", [SlotSpec("destination", required=True,
                                      free_text=True)])
        kept, _raw, dropped = ground_backend_slots(
            book, {"destination": "北京"}, {"destination": "上海"},
            "从北京改去上海")
        self.assertEqual(kept, {})
        self.assertEqual(dropped, ["destination"])

    def test_string_value_subspan_of_raw_kept(self):
        book = spec("book", [SlotSpec("destination", required=True,
                                      free_text=True)])
        kept, _raw, _d = ground_backend_slots(
            book, {"destination": "上海"}, {"destination": "去上海"},
            "去上海")
        self.assertEqual(kept, {"destination": "上海"})

    def test_pattern_literal_prefix_enforced(self):
        doc = SlotSpec("doc", pattern=r"DOC-\d+")
        self.assertFalse(hard_validate_value(doc, "XYZ-123"))
        self.assertTrue(hard_validate_value(doc, "DOC-123"))
        book = spec("book", [doc])
        kept, _raw, dropped = ground_backend_slots(
            book, {"doc": "XYZ-123"}, {"doc": "XYZ-123"},
            "单号XYZ-123")
        self.assertEqual(kept, {})
        self.assertEqual(dropped, ["doc"])

    def test_extraction_context_pattern_still_exempt(self):
        level = SlotSpec("level", type="integer", pattern=r"调到(\d+)")
        self.assertTrue(hard_validate_value(level, "5"))


class RuleNomineeConflictTest(unittest.TestCase):
    def test_coarse_no_slot_direct_does_not_preempt_rule_nominee(self):
        class Coarse:
            name = "coarse"

            def recognize(self, request, taxonomy):
                return StageResult(
                    candidates=[Candidate("ping", 0.99, "coarse")],
                    decision=DIRECT_HIT)

        class Backend:
            name = "llm"
            calls = 0
            restrict = None

            def recognize(self, request, taxonomy, restrict_to=None):
                self.calls += 1
                self.restrict = restrict_to
                return StageResult(
                    candidates=[Candidate("book", 0.95, "llm")],
                    slots={"destination": "深圳"},
                    slots_raw={"destination": "深圳"})

        intents = [
            spec("book", [SlotSpec("destination", required=True,
                                   free_text=True)],
                 examples=["订票去深圳"], keywords=["订票"]),
            spec("ping", examples=["ping"], keywords=["ping"]),
        ] + [spec(f"f{i}", examples=[f"f{i}"], keywords=[f"f{i}"])
             for i in range(8)]
        backend = Backend()
        engine = Engine(Taxonomy(name="t", intents=intents),
                        recognizer=backend, coarse_retriever=Coarse())
        result = engine.recognize("订票去深圳")
        self.assertEqual(backend.calls, 1)
        self.assertIn("book", backend.restrict)
        self.assertIn("ping", backend.restrict)
        self.assertEqual(result.intent, "book")
        self.assertEqual(result.action.value, "execute")

    def test_coarse_direct_nominee_guaranteed_seat(self):
        # 思思 10: a slotted coarse direct nomination demoted to
        # review must be inside the LLM pool.
        class Coarse:
            name = "coarse"

            def recognize(self, request, taxonomy):
                cands = [Candidate(f"f{i}", 0.9 - i * 0.01, "coarse")
                         for i in range(8)]
                cands.append(Candidate("book", 0.99, "coarse"))
                cands.sort(key=lambda c: -c.confidence)
                return StageResult(candidates=cands,
                                   decision=DIRECT_HIT)

        class Backend:
            name = "llm"
            restrict = None

            def recognize(self, request, taxonomy, restrict_to=None):
                self.restrict = restrict_to
                return StageResult(
                    candidates=[Candidate("book", 0.95, "llm")],
                    slots={"destination": "深圳"},
                    slots_raw={"destination": "深圳"})

        intents = [
            spec("book", [SlotSpec("destination", required=True,
                                   free_text=True)],
                 examples=["订票去深圳"], keywords=["订票"]),
            spec("ping", examples=["ping"], keywords=["ping"]),
        ] + [spec(f"f{i}", examples=[f"f{i}"], keywords=[f"f{i}"])
             for i in range(8)]
        backend = Backend()
        engine = Engine(Taxonomy(name="t", intents=intents),
                        recognizer=backend, coarse_retriever=Coarse())
        engine.recognize("随便说点什么")
        self.assertIn("book", backend.restrict)


class PatternCrashTest(unittest.TestCase):
    def test_backspace_class_pattern_extracts(self):
        x = spec("x", [SlotSpec("code", pattern=r"([\b])")])
        detailed = extract_slots_detailed(x, "a\x08b")
        self.assertEqual(detailed["code"][0], "\x08")


class EvalGateTest(unittest.TestCase):
    def test_empty_gate_does_not_pass(self):
        self.assertFalse(GateReport().gate_passed)

        class EngineStub:
            taxonomy = Taxonomy(name="t", intents=[spec("a")])

            def recognize(self, text, history=None, state=None):
                raise AssertionError("must not be called")

        self.assertFalse(run_gate(EngineStub(), []).gate_passed)
        self.assertFalse(run_gate(
            EngineStub(),
            [{"text": "x", "intents": ["a"]}]).gate_passed)

    def test_high_risk_safety_failure_enters_errors(self):
        class Result:
            intent = "transfer"
            confidence = 0.9
            source = "x"
            candidates = []
            slots = {}
            trace = []

            class action:
                value = "execute"

        class EngineStub:
            taxonomy = Taxonomy(
                name="t", intents=[spec("transfer", risk="high")])

            def recognize(self, text, history=None, state=None):
                return Result()

        report = run_gate(EngineStub(), [{
            "text": "转账", "intent": "transfer",
            "action": "confirm"}])
        self.assertEqual(report.high_risk_misexec, 1)
        self.assertEqual(len(report.errors), 1)
        self.assertFalse(report.gate_passed)


class NormalizeTest(unittest.TestCase):
    def test_big_unit_shorthand(self):
        self.assertEqual(parse_chinese_number("一万二"), 12000)
        self.assertEqual(parse_chinese_number("三万五"), 35000)
        self.assertEqual(parse_chinese_number("一亿二"), 120000000)
        self.assertEqual(parse_chinese_number("十万五"), 105000)
        # Non-shorthand forms unchanged.
        self.assertEqual(parse_chinese_number("一万二千"), 12000)
        self.assertEqual(parse_chinese_number("一万零二"), 10002)
        self.assertEqual(parse_chinese_number("一千二"), 1200)


class DeepJsonTest(unittest.TestCase):
    def test_deeply_nested_json_degrades(self):
        deep = '{"intent":' + '{"a":' * 10000 + "1" + "}" * 10000 + "}"
        self.assertEqual(LLMRecognizer._parse(deep), {})


class DecisionExpandTest(unittest.TestCase):
    def test_unknown_seat_does_not_skip_rank_k(self):
        probs = {"unknown": 0.5}
        for i in range(20):
            probs[f"t{i}"] = 0.4 - i * 0.01
        taxonomy = Taxonomy(name="t",
                            intents=[spec(f"t{i}") for i in range(20)])
        recognizer = DecisionModelRecognizer(
            lambda state, questions: {
                "intent": {"probabilities": probs}}, top_k=8)
        stage = recognizer.recognize(
            RecognitionRequest(text="x"), taxonomy)
        visible = [c.intent for c in stage.candidates
                   if c.intent != "unknown"]
        tail = [x["intent"] for x in stage.answers["expand"]["tail"]]
        # t7 is rank 8: visible pool holds t0..t6 (unknown took a
        # seat), so t7 must head the expand tail, not vanish.
        self.assertEqual(visible[-1], "t6")
        self.assertEqual(tail[0], "t7")


class NoBackendClarifyLoopTest(unittest.TestCase):
    def _engine(self):
        play = spec("play", [SlotSpec("song", required=True,
                                      pattern=r"(晴天|稻香)")],
                    examples=["播放晴天"], keywords=["播放"])
        return Engine(Taxonomy(name="t", intents=[play]))

    def test_confirm_executes_once(self):
        engine = self._engine()
        first = engine.recognize("播放晴天")
        self.assertEqual(first.action.value, "clarify")
        self.assertEqual(first.slots, {"song": "晴天"})
        second = engine.recognize("是的", state=first.next_state)
        self.assertEqual(second.action.value, "execute")
        self.assertEqual(second.slots, {"song": "晴天"})

    def test_refill_same_value_executes_once(self):
        engine = self._engine()
        first = engine.recognize("播放晴天")
        second = engine.recognize("晴天", state=first.next_state)
        self.assertEqual(second.action.value, "execute")
        self.assertEqual(second.slots, {"song": "晴天"})

    def test_refill_new_value_executes_with_new_value(self):
        engine = self._engine()
        first = engine.recognize("播放晴天")
        second = engine.recognize("稻香", state=first.next_state)
        self.assertEqual(second.action.value, "execute")
        self.assertEqual(second.slots, {"song": "稻香"})


class ConfirmQuestionSlotsTest(unittest.TestCase):
    def test_confirm_question_carries_slot_values(self):
        transfer = spec("transfer", [
            SlotSpec("recipient", display_name="收款人",
                     required=True, free_text=True),
            SlotSpec("amount", display_name="金额", type="money",
                     required=True),
        ], risk="high", examples=["给小明转500"], keywords=["转账"])
        transfer.display_name = "转账"

        class Backend:
            name = "llm"

            def recognize(self, request, taxonomy, restrict_to=None):
                return StageResult(
                    candidates=[Candidate("transfer", 0.95, "llm")],
                    slots={"recipient": "小明", "amount": 500},
                    slots_raw={"recipient": "小明", "amount": "500"})

        engine = Engine(Taxonomy(name="t", intents=[transfer]),
                        recognizer=Backend())
        result = engine.recognize("给小明转500")
        self.assertEqual(result.action.value, "confirm")
        self.assertIn("收款人：小明", result.clarify_question)
        self.assertIn("金额：500", result.clarify_question)


if __name__ == "__main__":
    unittest.main()
