"""Residual probe: connector-less compounds must not silently drop
the second request (docs/MULTI-INTENT.md)."""
import asyncio
import json
import unittest
from datetime import datetime
from pathlib import Path

from intentkit import Action, Engine, LLMRecognizer, Taxonomy
from intentkit.tools import load_dataset

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
FIXED_NOW = lambda: datetime(2026, 12, 13, 9, 0)

# The six connector-less misses from the compound sets (2 per scene).
MISSES = [
    ("general-agent", "查一下日历提醒我下午三点开会",
     ["check_calendar", "create_reminder"]),
    ("general-agent", "打开 report.md 看看总结一下这篇文章",
     ["read_file", "summarize_text"]),
    ("vertical-service", "查一下我的订单AB123456把这单退了",
     ["query_order", "apply_refund"]),
    ("vertical-service", "查一下物流AB123456帮我开发票AB123456",
     ["query_logistics", "request_invoice"]),
    ("voice-assistant", "打开空调把灯关掉",
     ["home_switch", "home_switch"]),
    ("voice-assistant", "查一下上海天气播报新闻",
     ["query_weather", "play_news"]),
]


def engine(scene, **kw):
    return Engine(Taxonomy.load(EXAMPLES / scene / "intents.json"),
                  now_fn=FIXED_NOW, **kw)


class TestSixMisses(unittest.TestCase):
    def test_all_six_detected(self):
        for scene, text, expected in MISSES:
            with self.subTest(text=text):
                r = engine(scene).recognize(text)
                self.assertEqual([s.intent for s in r.intents], expected)
                # Never a silent single execute.
                self.assertEqual(len(r.intents), 2)
                self.assertIn("residual_probe", r.metadata)

    def test_refund_downgrades_to_confirm_not_execute(self):
        # "退了" is in no keyword/example list; the imperative stem
        # signal surfaces it and high risk confirms separately.
        r = engine("vertical-service").recognize(
            "查一下我的订单AB123456把这单退了")
        self.assertEqual(r.intents[0].action, Action.EXECUTE)
        self.assertEqual(r.intents[1].action, Action.CONFIRM)
        self.assertEqual(r.intents[1].slots.get("order_id"), "AB123456")
        self.assertIn("申请退款", r.intents[1].clarify_question)

    def test_refund_confirm_affirm_and_deny(self):
        eng = engine("vertical-service")
        r = eng.recognize("查一下我的订单AB123456把这单退了")
        r2 = eng.recognize("确认", state=r.next_state)
        self.assertEqual(r2.intents[0].intent, "apply_refund")
        self.assertEqual(r2.intents[0].action, Action.EXECUTE)

        r = eng.recognize("查一下我的订单AB123456把这单退了")
        r2 = eng.recognize("不要", state=r.next_state)
        self.assertEqual(r2.intents[0].intent, "apply_refund")
        self.assertEqual(r2.intents[0].action, Action.FALLBACK)
        self.assertEqual(r2.metadata["unfulfilled"], [r2.intents[0].id])

    def test_clarify_downgrade_when_slots_missing(self):
        # No order id anywhere: clarify ("是不是还想…") instead of
        # executing only the first request.
        r = engine("vertical-service").recognize("这个多少钱把这单退了")
        self.assertEqual([s.intent for s in r.intents],
                         ["product_consult", "apply_refund"])
        self.assertEqual(r.intents[1].action, Action.CLARIFY)
        self.assertIn("是不是还想申请退款", r.intents[1].clarify_question)


class TestCounterexamples(unittest.TestCase):
    """None of these may split into two requests."""

    CASES = [
        # Conjoined objects: one request.
        ("voice-assistant", "查一下天气和新闻"),
        # Signal inside a slot value / pattern span.
        ("voice-assistant", "播放退款的歌"),
        # Negated second request.
        ("vertical-service", "查一下我的订单AB123456不要退款"),
        # Single long request, no second signal.
        ("voice-assistant", "帮我查一下明天上海的天气怎么样"),
        # Keyword as the primary verb's object.
        ("general-agent", "打开 report.md 看看退款政策"),
        # Narrative preamble / object clause, not a second request.
        ("vertical-service", "配送员把包裹弄丢了，我要投诉"),
        ("vertical-service", "投诉配送员态度不好"),
        ("vertical-service", "退款还没到账，查一下我的订单AB123456"),
        # Modifier noun phrase.
        ("vertical-service", "查一下退款的订单AB123456"),
        # Free-text slot value territory: primary is clarifying.
        ("general-agent", "总结一下退款政策这篇文章"),
    ]

    def test_no_mis_split(self):
        for scene, text in self.CASES:
            with self.subTest(text=text):
                r = engine(scene).recognize(text)
                self.assertEqual(len(r.intents), 1, r.intents)

    def test_single_datasets_zero_mis_split(self):
        for scene in ("voice-assistant", "general-agent",
                      "vertical-service"):
            with self.subTest(scene=scene):
                eng = engine(scene)
                for ex in load_dataset(EXAMPLES / scene / "dataset.jsonl"):
                    r = eng.recognize(ex["text"],
                                      history=ex.get("history"),
                                      state=ex.get("state"))
                    # Cancelled flows carry no sub-intents; a
                    # mis-split is strictly more than one.
                    self.assertLessEqual(
                        len(r.intents), 1,
                        f"mis-split single-intent sample: {ex['text']!r}")


class TestSwitchAndState(unittest.TestCase):
    TEXT = "查一下我的订单AB123456把这单退了"

    def test_engine_switch_off(self):
        r = engine("vertical-service", residual_probe=False).recognize(
            self.TEXT)
        self.assertEqual(len(r.intents), 1)
        self.assertEqual(r.action, Action.EXECUTE)

    def test_per_call_switch_off(self):
        r = engine("vertical-service").recognize(
            self.TEXT, residual_probe=False)
        self.assertEqual(len(r.intents), 1)

    def test_signed_state_roundtrip_and_tamper(self):
        eng = engine("vertical-service", state_secret="s3cret")
        r = eng.recognize(self.TEXT)
        self.assertIn("_sig", r.next_state)
        r2 = eng.recognize("确认", state=r.next_state)
        self.assertEqual(r2.intents[0].action, Action.EXECUTE)
        tampered = dict(r.next_state)
        tampered["queue"] = {"items": [], "completed": []}
        r3 = eng.recognize("好", state=tampered)
        self.assertNotEqual(r3.action, Action.EXECUTE)


class TestAsyncAndBackend(unittest.TestCase):
    def test_async_consistent(self):
        async def run(scene, text):
            return await engine(scene).recognize_async(text)

        for scene, text, expected in MISSES:
            with self.subTest(text=text):
                r = asyncio.run(run(scene, text))
                self.assertEqual([s.intent for s in r.intents], expected)

    def test_llm_segment_validation(self):
        # With a main backend, the residual segment is recognized by
        # the backend; a validated split beats the clarify downgrade.
        def chat(system, user):
            if "查一下我的订单" in user:
                return json.dumps({"candidates": [
                    {"intent": "query_order", "confidence": 0.9}],
                    "slots": {}})
            if "把这单退了" in user:
                return json.dumps({"candidates": [
                    {"intent": "apply_refund", "confidence": 0.9}],
                    "slots": {}})
            return json.dumps({"candidates": [
                {"intent": "unknown", "confidence": 0.9}], "slots": {}})

        eng = engine("vertical-service",
                     recognizer=LLMRecognizer(chat))
        r = eng.recognize("查一下我的订单AB123456把这单退了")
        self.assertEqual([s.intent for s in r.intents],
                         ["query_order", "apply_refund"])
        # Whole utterance now goes through the backend (exact-tier
        # default); the validated second segment is high-risk
        # refund, so outcome is confirm rather than split.
        self.assertEqual(r.metadata["residual_probe"][0]["outcome"],
                         "confirm")


if __name__ == "__main__":
    unittest.main()
