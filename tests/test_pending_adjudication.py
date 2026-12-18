"""Pending adjudication gate, queue head gating, result entities.

Gemini-aligned multi-turn fixes (docs/MULTI-TURN-ATTRIBUTION.md):
heuristic fill fast-path only on short/feature-free/high-coverage
replies, four-state LLM adjudication otherwise, queue[0]-only
gating with depth cap + in_flight, context_entities in state.
"""
import asyncio
import json
import unittest
from datetime import datetime
from pathlib import Path

from intentkit import Action, Engine, LLMRecognizer, Taxonomy
from intentkit.models import IntentSpec, SlotSpec
from intentkit.state import merge_recent_entities

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
FIXED_NOW = lambda: datetime(2026, 12, 13, 9, 0)


def taxonomy():
    tax = Taxonomy()
    tax.register(IntentSpec(
        name="apply_leave", description="提交请假申请", risk="high",
        keywords=["请假"],
        slots=[
            SlotSpec("leave_type", required=True, type="enum",
                     choices=["年假", "病假", "事假"],
                     description="假期类型"),
            SlotSpec("start_date", required=True, type="date",
                     description="开始日期"),
        ]))
    tax.register(IntentSpec(
        name="query_balance", description="查余额",
        keywords=["查余额", "余额"]))
    tax.register(IntentSpec(
        name="play_music", description="播放音乐", keywords=["听歌"],
        slots=[SlotSpec("song", required=True, free_text=True,
                        prompt="想听什么歌?")]))
    tax.register(IntentSpec(
        name="apply_refund", description="申请退款", risk="high",
        keywords=["退款"],
        slots=[SlotSpec("order_id", required=True, free_text=True,
                        pattern=r"[A-Z]{2}\d+")]))
    tax.register(IntentSpec(
        name="query_order", description="查订单", keywords=["查订单"],
        slots=[SlotSpec("order_id", required=True, free_text=True,
                        pattern=r"[A-Z]{2}\d+")]))
    return tax


def fake_chat(verdict):
    """Chat fn: classification prompt -> unknown; pending prompt ->
    the given verdict dict. Records pending calls."""
    calls = {"pending": 0, "classify": 0}

    def chat(system, user):
        if "pending 态裁决器" in system:
            calls["pending"] += 1
            return json.dumps(verdict, ensure_ascii=False)
        calls["classify"] += 1
        if "听歌" in user:
            intent, slots = "play_music", {}
        elif "请年假" in user:
            intent, slots = "apply_leave", {"leave_type": "年假"}
        elif "请病假" in user:
            intent, slots = "apply_leave", {"leave_type": "病假"}
        elif "查订单" in user:
            intent, slots = "query_order", {"order_id": "AB123456"}
        else:
            intent, slots = "unknown", {}
        return json.dumps({"candidates": [
            {"intent": intent, "confidence": 0.95}], "slots": slots},
            ensure_ascii=False)

    chat.calls = calls
    return chat


class TestPendingGate(unittest.TestCase):
    def test_fast_fill_skips_adjudicator(self):
        chat = fake_chat({"verdict": "CANCEL", "confidence": 0.9})
        eng = Engine(taxonomy(), recognizer=LLMRecognizer(chat),
                     now_fn=FIXED_NOW)
        r1 = eng.recognize("我想听歌")
        self.assertEqual(r1.action, Action.CLARIFY)
        r2 = eng.recognize("晴天", state=r1.next_state)
        self.assertEqual(r2.slots.get("song"), "晴天")
        self.assertEqual(chat.calls["pending"], 0)

    def test_low_coverage_fill_adjudicated_with_origin(self):
        # leave_type only appears in the origin utterance; the reply
        # covers start_date at low residual coverage -> adjudication
        # merges origin + reply slots (direct-through needs >=60%
        # coverage, so this still adjudicates).
        chat = fake_chat({
            "verdict": "FILL_OR_CORRECT", "intent": "apply_leave",
            "confidence": 0.95,
            "slots": {"leave_type": "年假",
                      "start_date": {"raw": "明天",
                                     "value": "2026-12-14"}}})
        eng = Engine(taxonomy(), recognizer=LLMRecognizer(chat),
                     now_fn=FIXED_NOW)
        r1 = eng.recognize("我想请年假")
        self.assertEqual(r1.action, Action.CLARIFY)
        r2 = eng.recognize("明天请一天", state=r1.next_state)
        self.assertEqual(chat.calls["pending"], 1)
        self.assertEqual(r2.intent, "apply_leave")
        self.assertEqual(r2.slots.get("leave_type"), "年假")
        self.assertEqual(r2.action, Action.CONFIRM)  # high risk

    def test_cancel_and_switch_not_swallowed(self):
        chat = fake_chat({
            "verdict": "CANCEL_AND_SWITCH", "intent": "query_order",
            "confidence": 0.95, "slots": {"order_id": "AB123456"}})
        eng = Engine(taxonomy(), recognizer=LLMRecognizer(chat),
                     now_fn=FIXED_NOW)
        r1 = eng.recognize("我想听歌")
        r2 = eng.recognize("不听了，查订单AB123456", state=r1.next_state)
        self.assertEqual(r2.intent, "query_order")
        self.assertEqual(r2.metadata.get("cancelled_intent"),
                         "play_music")

    def test_pure_cancel_skips_adjudicator(self):
        chat = fake_chat({"verdict": "SWITCH_INTENT",
                          "intent": "query_order", "confidence": 0.9})
        eng = Engine(taxonomy(), recognizer=LLMRecognizer(chat),
                     now_fn=FIXED_NOW)
        r1 = eng.recognize("我想听歌")
        r2 = eng.recognize("算了", state=r1.next_state)
        self.assertEqual(r2.action, Action.FALLBACK)
        self.assertEqual(chat.calls["pending"], 0)

    def test_no_backend_conservative_no_swallow(self):
        eng = Engine(taxonomy(), now_fn=FIXED_NOW)
        r1 = eng.recognize("我想听歌")
        r2 = eng.recognize("算了不听了，帮我查一下订单AB123456吧",
                           state=r1.next_state)
        # Never fills song with the whole new command.
        self.assertNotEqual(r2.slots.get("song"),
                            "算了不听了，帮我查一下订单AB123456吧")

    def test_async_adjudication(self):
        chat = fake_chat({
            "verdict": "FILL_OR_CORRECT", "intent": "apply_leave",
            "confidence": 0.95,
            "slots": {"leave_type": "病假",
                      "start_date": {"raw": "明天",
                                     "value": "2026-12-14"}}})
        eng = Engine(taxonomy(), recognizer=LLMRecognizer(chat),
                     now_fn=FIXED_NOW)

        async def run():
            r1 = await eng.recognize_async("我想请病假")
            return await eng.recognize_async(
                "明天请一天", state=r1.next_state)

        r2 = asyncio.run(run())
        self.assertEqual(r2.slots.get("leave_type"), "病假")
        self.assertEqual(chat.calls["pending"], 1)


class TestQueueHeadGating(unittest.TestCase):
    def setUp(self):
        self.vertical = Engine(
            Taxonomy.load(EXAMPLES / "vertical-service" / "intents.json"),
            now_fn=FIXED_NOW)

    def test_head_execute_tail_confirm(self):
        r = self.vertical.recognize(
            "查一下我的订单AB123456，顺便申请退货AB123456")
        self.assertEqual(r.action, Action.EXECUTE)
        self.assertEqual(r.intents[0].status, "in_flight")
        self.assertEqual(r.intents[1].action, Action.CONFIRM)
        queue = r.next_state["queue"]
        self.assertEqual(queue["remaining"], 1)
        self.assertEqual(queue["in_flight"], [r.intents[0].id])
        self.assertEqual(r.metadata["queue_remaining"], 1)
        # Confirming the tail advances and executes it.
        r2 = self.vertical.recognize("确认", state=r.next_state)
        self.assertEqual(r2.intent, "apply_refund")
        self.assertEqual(r2.action, Action.EXECUTE)

    def test_depth_cap_overflow_explicit(self):
        voice = Engine(
            Taxonomy.load(EXAMPLES / "voice-assistant" / "intents.json"),
            now_fn=FIXED_NOW)
        r = voice.recognize(
            "查一下上海天气，顺便播报新闻，顺便打开空调，顺便关掉灯")
        self.assertLessEqual(
            r.next_state.get("queue", {}).get("remaining", 0), 3)
        if len(r.intents) > 3:
            self.assertTrue(r.metadata.get("queue_overflow"))
            self.assertEqual(r.intents[3].action, Action.FALLBACK)

    def test_queue_done_signal(self):
        r = self.vertical.recognize(
            "查一下我的订单AB123456，顺便申请退货AB123456")
        r2 = self.vertical.recognize(
            "", state=r.next_state,
            metadata={"queue_done": [r.intents[0].id]})
        self.assertEqual(r2.metadata["queue_in_flight"], [])
        self.assertIn(r.intents[0].id,
                      r2.metadata["queue_completed"])


class TestResultEntities(unittest.TestCase):
    def test_entities_fifo_cap_and_projection(self):
        merged = merge_recent_entities(
            [{"type": "amount", "value": i} for i in range(12)],
            [{"type": "order_id", "value": "AB1",
              "display": "订单AB1"}])
        self.assertEqual(len(merged), 10)
        self.assertEqual(merged[-1]["display"], "订单AB1")
        # Malformed / raw structured returns are dropped.
        self.assertEqual(merge_recent_entities(
            None, [{"type": "x", "value": {"nested": 1}}]), [])

    def test_host_entities_into_state_and_reference_fill(self):
        tax = Taxonomy()
        tax.register(IntentSpec(
            name="repay", description="还款", risk="high",
            keywords=["还了", "还款"],
            slots=[SlotSpec("amount", required=True, type="money")]))
        eng = Engine(tax, now_fn=FIXED_NOW)
        r1 = eng.recognize(
            "把这个金额还了",
            metadata={"context_entities": [
                {"type": "amount", "value": 1234.5,
                 "display": "信用卡账单1234.5"}]})
        # Entity mapping fills the referenced amount; high risk
        # still confirms.
        self.assertEqual(r1.slots.get("amount"), 1234.5)
        self.assertEqual(r1.action, Action.CONFIRM)
        entities = r1.next_state["context"]["recent_entities"]
        self.assertEqual(entities[-1]["type"], "amount")

    def test_executed_slots_become_entities(self):
        eng = Engine(taxonomy(), now_fn=FIXED_NOW)
        # Lone keyword clarifies first (single-keyword cap);
        # affirming executes, and executed slots become entities.
        r = eng.recognize("查订单AB123456")
        self.assertEqual(r.action, Action.CLARIFY)
        r = eng.recognize("好", state=r.next_state)
        self.assertEqual(r.action, Action.EXECUTE)
        entities = r.next_state["context"]["recent_entities"]
        self.assertTrue(any(
            e["type"] == "order_id" and e["value"] == "AB123456"
            for e in entities))


if __name__ == "__main__":
    unittest.main()
