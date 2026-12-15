"""Step A (ADR-13): Step 0 escape hatch + scope, Step 5 gate
trace, retrieval scale switch. Deterministic, no LLM."""
import unittest
from pathlib import Path

from intentkit import Engine, Taxonomy

ROOT = Path(__file__).resolve().parents[1]


def validation_engine(scenario, **kw):
    tax = Taxonomy.load(
        ROOT / "examples" / "validation" / scenario / "intents.json")
    return Engine(tax, **kw)


class EscapeHatchTest(unittest.TestCase):
    def test_pause_lead_escapes_collecting(self):
        # asst-19 regression: weather question filled remind_at.
        engine = validation_engine("assistant")
        r1 = engine.recognize("提醒我交房租")
        self.assertEqual(r1.action.value, "clarify")
        r2 = engine.recognize(
            "先等一下,明天北京天气怎么样", state=r1.next_state)
        self.assertEqual(r2.intent, "get_weather")
        self.assertNotIn("remind_at", r2.slots)
        self.assertTrue(any(
            t.stage == "step0" and "escape hatch" in t.detail
            for t in r2.trace))
        # Old flow suspended, not lost: resume completes it.
        r3 = engine.recognize("好,提醒定明天9点", state=r2.next_state)
        self.assertEqual(r3.intent, "create_reminder")

    def test_cancel_lead_escapes_to_new_intent(self):
        # office-09 regression: send_message swallowed as subject.
        engine = validation_engine("office")
        r1 = engine.recognize("给张三发邮件说会议改期")
        self.assertEqual(r1.intent, "send_email")
        r2 = engine.recognize(
            "算了发消息吧,告诉张三会议改到下午3点",
            state=r1.next_state)
        self.assertEqual(r2.intent, "send_message")
        self.assertNotIn("subject", r2.slots)

    def test_plain_slot_value_not_escaped(self):
        engine = validation_engine("assistant")
        r1 = engine.recognize("提醒我交房租")
        r2 = engine.recognize("明天9点", state=r1.next_state)
        self.assertEqual(r2.intent, "create_reminder")
        self.assertFalse(any(
            "escape hatch" in t.detail for t in r2.trace))


class ScaleSwitchTest(unittest.TestCase):
    def test_retrieval_skipped_at_or_below_10_in_scope(self):
        engine = validation_engine("assistant")
        names = [s.name for s in engine.taxonomy.all()]
        self.assertGreater(len(names), 10)
        self.assertTrue(engine.pipeline_scope()["retrieval_enabled"])
        self.assertFalse(engine.pipeline_scope(
            names[:10])["retrieval_enabled"])
        self.assertTrue(engine.pipeline_scope(
            names[:11])["retrieval_enabled"])

    def test_custom_threshold_and_validation(self):
        engine = validation_engine(
            "assistant", retrieval_min_tools=1000)
        self.assertFalse(engine.pipeline_scope()["retrieval_enabled"])
        with self.assertRaises(ValueError):
            validation_engine("assistant", retrieval_min_tools=0)

    def test_namespace_child_keeps_threshold(self):
        engine = validation_engine(
            "assistant", retrieval_min_tools=1000)
        tax = Taxonomy.load(
            ROOT / "examples" / "validation" / "office"
            / "intents.json")
        engine.load_namespace(tax, namespace="office")
        r = engine.recognize("查一下明天的日程", namespace="office")
        self.assertEqual(
            r.metadata["pipeline"]["retrieval_min_tools"], 1000)
        self.assertFalse(r.metadata["pipeline"]["retrieval_enabled"])


class Step5GateTest(unittest.TestCase):
    def test_gate_trace_and_pipeline_metadata_every_turn(self):
        engine = validation_engine("assistant")
        r = engine.recognize("明天北京天气怎么样")
        self.assertEqual(r.trace[-1].stage, "step5")
        self.assertIn("gate: action=", r.trace[-1].detail)
        pipe = r.metadata["pipeline"]
        self.assertEqual(pipe["scope_tools"], pipe["tools"])
        r2 = engine.recognize(
            "明天北京天气怎么样", allowed_intents=["get_weather"])
        self.assertEqual(r2.metadata["pipeline"]["scope_tools"], 1)
        self.assertFalse(r2.metadata["pipeline"]["retrieval_enabled"])


if __name__ == "__main__":
    unittest.main()
