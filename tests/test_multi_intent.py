"""Multi-intent compound requests: split + queue (docs/MULTI-INTENT.md)."""
import asyncio
import unittest
from datetime import datetime
from pathlib import Path

from intentkit import Action, Engine, Taxonomy
from intentkit.tools import evaluate, load_dataset
from intentkit.adapters import Dispatcher

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
FIXED_NOW = lambda: datetime(2026, 12, 13, 9, 0)


def engine(scene, **kw):
    return Engine(Taxonomy.load(EXAMPLES / scene / "intents.json"),
                  now_fn=FIXED_NOW, **kw)


class TestSplitting(unittest.TestCase):
    def setUp(self):
        self.voice = engine("voice-assistant")

    def test_strong_connector_split(self):
        # 天气+温度 two keywords: lone keyword segments clarify
        # under the single-keyword cap (test_structural_fixes).
        r = self.voice.recognize("查一下上海天气温度，顺便播报新闻")
        self.assertEqual([s.intent for s in r.intents],
                         ["query_weather", "play_news"])
        self.assertEqual(r.intent, "query_weather")  # first sub-intent
        self.assertEqual(r.action, Action.EXECUTE)
        self.assertTrue(all(s.id for s in r.intents))
        self.assertNotEqual(r.intents[0].id, r.intents[1].id)

    def test_weak_connector_split(self):
        r = self.voice.recognize("把灯关掉，再打开空调")
        self.assertEqual([s.intent for s in r.intents],
                         ["home_switch", "home_switch"])
        self.assertEqual([s.slots["device"] for s in r.intents],
                         ["灯", "空调"])

    def test_no_over_split_conjoined_objects(self):
        # "天气和新闻" is one request with conjoined objects, not two.
        r = self.voice.recognize("查一下天气和新闻")
        self.assertEqual(len(r.intents), 1)

    def test_no_over_split_slot_fragment(self):
        # "，订单 A123" is a slot fragment, not a second request.
        vertical = engine("vertical-service")
        r = vertical.recognize("这个我要退掉，订单 AB123456")
        self.assertEqual(len(r.intents), 1)
        self.assertEqual(r.intent, "apply_refund")

    def test_conditional_not_split(self):
        r = self.voice.recognize("如果明天不下雨就打开空调，顺便播报新闻")
        self.assertEqual(len(r.intents), 1)

    def test_single_intent_unchanged(self):
        r = self.voice.recognize("打开空调")
        self.assertEqual(len(r.intents), 1)
        self.assertEqual(r.intent, "home_switch")
        self.assertEqual(r.action, Action.EXECUTE)
        self.assertEqual(r.next_state["context"].get("last_intent"), "home_switch")

    def test_multi_disabled(self):
        r = self.voice.recognize("查一下上海天气，顺便播报新闻",
                                   multi_intent=False)
        self.assertEqual(len(r.intents), 1)


class TestQueue(unittest.TestCase):
    def setUp(self):
        self.voice = engine("voice-assistant")
        self.general = engine("general-agent")
        self.vertical = engine("vertical-service")

    def test_clarify_blocks_and_resumes(self):
        r = self.general.recognize(
            "查一下日历，顺便订一张明天去北京的机票")
        self.assertEqual([s.intent for s in r.intents],
                         ["check_calendar", "book_flight"])
        # Head executes; tail clarify gates only itself.
        self.assertEqual(r.action, Action.EXECUTE)
        self.assertEqual(r.intents[1].action, Action.CLARIFY)
        self.assertIn("queue", r.next_state)
        r2 = self.general.recognize("上海", state=r.next_state)
        self.assertEqual(r2.intents[0].intent, "book_flight")
        self.assertEqual(r2.intents[0].slots.get("from_city"), "上海")
        # to_city is a free-text slot the rule layer cannot extract
        # from the segment; the queue keeps collecting it.
        self.assertIn("to_city", r2.intents[0].missing_slots)

    def test_partial_failure_explicit(self):
        r = self.voice.recognize("打开空调，顺便帮我做饭")
        self.assertEqual(len(r.intents), 2)
        self.assertIsNone(r.intents[1].intent)
        self.assertEqual(r.intents[1].action, Action.FALLBACK)
        self.assertEqual(r.metadata["unfulfilled"], [r.intents[1].id])
        self.assertEqual(r.action, Action.EXECUTE)  # first still runs

    def test_whole_cancel_cancels_queue(self):
        r = self.general.recognize(
            "查一下日历，顺便订一张明天去北京的机票")
        r2 = self.general.recognize("算了", state=r.next_state)
        self.assertEqual(r2.action, Action.FALLBACK)
        self.assertEqual(r2.next_state, {})
        self.assertEqual(len(r2.metadata["cancelled_queue"]), 1)

    def test_dependency_marked_and_fillable(self):
        r = self.general.recognize("帮我订明天去上海的机票，订最便宜的那班")
        self.assertEqual(len(r.intents), 2)
        dep = r.intents[1]
        self.assertEqual(dep.depends_on, r.intents[0].id)
        self.assertTrue(dep.pending_slots)
        # Caller executes the prerequisite, injects the result slots.
        r2 = self.general.recognize("上海", state=r.next_state)
        # still collecting first item's slots; queue intact
        self.assertIn("queue", r2.next_state)

    def test_queue_fill_advances(self):
        r = self.general.recognize(
            "查一下日历，顺便订一张明天去北京的机票")
        flight_id = r.intents[1].id
        r2 = self.general.recognize(
            "", state=r.next_state,
            metadata={"queue_fill": {flight_id: {"from_city": "上海", "to_city": "北京"}}})
        self.assertEqual(r2.intents[0].intent, "book_flight")
        self.assertIn(r2.intents[0].action,
                      (Action.EXECUTE, Action.CONFIRM))

    def test_signed_queue_state_roundtrip_and_tamper(self):
        eng = engine("vertical-service", state_secret="s3cret")
        r = eng.recognize("查一下我的订单AB123456，顺便申请退货AB123456")
        self.assertIn("_sig", r.next_state)
        r2 = eng.recognize("确认", state=r.next_state)
        self.assertEqual(r2.intents[0].action, Action.EXECUTE)
        tampered = dict(r.next_state)
        tampered["queue"] = {"items": [], "completed": []}
        r3 = eng.recognize("好", state=tampered)
        self.assertNotEqual(r3.action, Action.EXECUTE)


class TestHighRisk(unittest.TestCase):
    def setUp(self):
        self.vertical = engine("vertical-service")

    def test_high_risk_separate_confirm(self):
        r = self.vertical.recognize(
            "查一下我的订单AB123456，顺便申请退货AB123456")
        self.assertEqual(r.intents[0].action, Action.EXECUTE)
        self.assertEqual(r.intents[1].action, Action.CONFIRM)
        # Head-independent gating: the EXECUTE head is the top-level
        # action; the high-risk tail confirms when it becomes head.
        self.assertEqual(r.action, Action.EXECUTE)
        self.assertIsNone(r.clarify_question)
        self.assertIn("退款", r.intents[1].clarify_question)
        self.assertEqual(r.intents[0].status, "in_flight")
        self.assertEqual(r.next_state["queue"]["remaining"], 1)

    def test_confirm_deny_isolated(self):
        r = self.vertical.recognize(
            "查一下我的订单AB123456，顺便申请退货AB123456")
        r2 = self.vertical.recognize("不要", state=r.next_state)
        self.assertEqual(r2.intents[0].intent, "apply_refund")
        self.assertEqual(r2.intents[0].action, Action.FALLBACK)
        self.assertEqual(r2.metadata["unfulfilled"], [r2.intents[0].id])

    def test_confirm_accept_executes_only_that_item(self):
        r = self.vertical.recognize(
            "申请退货AB123456，顺便查一下物流AB123456")
        self.assertEqual(r.action, Action.CONFIRM)
        r2 = self.vertical.recognize("确认", state=r.next_state)
        self.assertEqual([s.intent for s in r2.intents],
                         ["apply_refund", "query_logistics"])
        self.assertEqual(r2.action, Action.EXECUTE)


class TestAsyncAndDispatch(unittest.TestCase):
    def test_async_consistent(self):
        voice = engine("voice-assistant")
        sync = voice.recognize("查一下上海天气，顺便播报新闻")
        async_r = asyncio.run(
            voice.recognize_async("查一下上海天气，顺便播报新闻"))
        self.assertEqual([s.intent for s in sync.intents],
                         [s.intent for s in async_r.intents])
        self.assertEqual(sync.action, async_r.action)

    def test_async_queue_turn(self):
        vertical = engine("vertical-service")

        async def run():
            r = await vertical.recognize_async(
                "查一下我的订单AB123456，顺便申请退货AB123456")
            return await vertical.recognize_async(
                "确认", state=r.next_state)

        r2 = asyncio.run(run())
        self.assertEqual(r2.intents[0].action, Action.EXECUTE)

    def test_dispatch_all_order_and_stop(self):
        voice = engine("voice-assistant")
        calls = []
        dispatcher = Dispatcher(
            handlers={
                "query_weather": lambda r, c: calls.append("weather"),
                "play_music": lambda r, c: calls.append("music"),
            },
            clarify=lambda r, c: calls.append(f"ask:{r.intent}"),
            fallback=lambda r, c: calls.append("fallback"),
        )
        r = voice.recognize("查一下上海天气温度，顺便我想听歌")
        outcomes = dispatcher.dispatch_all(r)
        self.assertEqual(calls, ["weather", "ask:play_music"])
        self.assertEqual(len(outcomes), 2)


class TestMultiEvaluation(unittest.TestCase):
    def test_compound_datasets(self):
        for scene in ("voice-assistant", "general-agent",
                      "vertical-service"):
            with self.subTest(scene=scene):
                eng = engine(scene)
                report = evaluate(
                    eng, load_dataset(EXAMPLES / scene / "dataset_multi.jsonl"))
                self.assertGreaterEqual(report.multi_total, 20)
                self.assertGreater(report.sub_intent_recall, 0.9)
                self.assertEqual(report.high_risk_missed_confirm, 0)


if __name__ == "__main__":
    unittest.main()
