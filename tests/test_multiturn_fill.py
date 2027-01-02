"""Slot replies stay on the selected schema and use at most one fill call."""
import asyncio
import json
import unittest
from datetime import datetime

from intentkit import Action, Engine, IntentSpec, LLMRecognizer, SlotSpec, Taxonomy


def make_engine(recognizer=None, **options):
    return Engine(Taxonomy([
        IntentSpec(name="book", description="预订", risk="high", examples=["预订"],
                   slots=[SlotSpec("origin", required=True, free_text=True),
                          SlotSpec("destination", required=True, free_text=True),
                          SlotSpec("date", type="date", required=True),
                          SlotSpec("note", free_text=True)]),
        IntentSpec(name="other", description="另一工具", examples=["切换任务"]),
    ]), recognizer=recognizer, now_fn=lambda: datetime(2026, 12, 13), **options)


def pending(**prior):
    return {"v": 1, "context": {"active_intent": "book", "clarify_kind": "slot_fill",
                                 "slots": prior, "awaiting_slot": "origin"}}


class MultiTurnFill(unittest.IsolatedAsyncioTestCase):
    def test_one_call_merges_rule_and_semantic_slots_then_confirms(self):
        calls = []

        def chat(system, user):
            calls.append((system, user))
            return json.dumps({"slots": {"origin": "北京", "destination": "上海",
                                         "note": "靠窗", "unknown": "上海",
                                         "date": "1999-01-01"}})

        engine = make_engine(LLMRecognizer(chat))
        initial = engine.recognize("预订")
        self.assertEqual(initial.action, Action.CLARIFY)
        # Slotted tool: rule nominates, one LLM classify call
        # decides (slots-only reply degrades to clarify).
        self.assertEqual(len(calls), 1)
        r = engine.recognize("明天北京到上海，靠窗", state=initial.next_state)
        self.assertEqual(r.action, Action.CONFIRM)
        self.assertEqual(r.slots, {"origin": "北京", "destination": "上海",
                                   "date": "2026-12-14", "note": "靠窗"})
        self.assertEqual(r.metadata["slot_sources"]["date"]["source"], "rule")
        self.assertEqual(r.metadata["slot_sources"]["origin"]["source"], "llm")
        self.assertEqual(engine.recognize("确认", state=r.next_state).action, Action.EXECUTE)
        # One classify (initial) + one single-schema fill (reply).
        self.assertEqual(len(calls), 2)
        self.assertIn("单工具", calls[1][0])
        self.assertNotIn("另一工具", calls[1][1])

    def test_no_reselection_or_overwrite(self):
        class FillOnly:
            def fill_slots(self, req, spec, missing):
                return {"origin": "北京", "destination": "北京", "note": "未提及"}, {}

        r = make_engine(FillOnly()).recognize("我要从北京出发", state=pending(destination="上海"))
        self.assertEqual(r.action, Action.CLARIFY)
        self.assertEqual(r.slots, {"origin": "北京", "destination": "上海"})
        self.assertEqual(r.missing_slots, ["date"])

    def test_cancel_switch_and_exact_rule_skip_fill(self):
        calls = []
        engine = make_engine(LLMRecognizer(lambda *args: calls.append(args)))
        self.assertEqual(engine.recognize("取消", state=pending()).action, Action.FALLBACK)
        self.assertEqual(engine.recognize("切换任务", state=pending()).intent, "other")
        self.assertEqual(engine.recognize("明天", state=pending()).slots, {"date": "2026-12-14"})
        self.assertFalse(calls)

    def test_empty_or_failed_fill_does_not_swallow_reply(self):
        def fail(*args):
            raise RuntimeError("offline")

        for chat in (fail, lambda *_: '{"slots":{}}'):
            r = make_engine(LLMRecognizer(chat)).recognize("北京到上海", state=pending())
            self.assertEqual((r.action, r.slots), (Action.CLARIFY, {}))

    async def test_short_reply_skips_model_in_both_paths(self):
        calls = []
        engine = make_engine(LLMRecognizer(lambda *_: calls.append(1) or "{}"))
        for r in (engine.recognize("北京", state=pending()),
                  await engine.recognize_async("北京", state=pending())):
            self.assertEqual(r.slots, {"origin": "北京"})
            self.assertEqual(r.next_state["context"]["awaiting_slot"], "destination")
        self.assertEqual(calls, [])

    def test_plain_value_survives_empty_or_failed_model(self):
        calls = []

        def chat(*args):
            calls.append(1)
            if len(calls) == 1:
                return "{}"
            raise ValueError("offline")

        engine = make_engine(LLMRecognizer(chat))
        for answer in ("内蒙古自治区", "上海虹桥火车站"):
            result = engine.recognize(answer, state=pending())
            self.assertEqual(result.slots, {"origin": answer})
        # Whitelist pure noun phrases bind directly; the empty/
        # failing model is never consulted (fail-open group).
        self.assertEqual(len(calls), 0)

    def test_rule_only_preserves_simple_answers(self):
        engine = make_engine()
        self.assertEqual(engine.recognize("北京", state=pending()).slots, {"origin": "北京"})
        self.assertEqual(engine.recognize("北京，上海", state=pending()).slots, {})

    def test_normalized_date_and_explicit_value_replace_default(self):
        spec = IntentSpec(name="reserve", slots=[
            SlotSpec("day", required=True, type="date", pattern=r"^\d{4}-\d{2}-\d{2}$"),
            SlotSpec("n", type="integer", pattern=r"(\d+)个人", default=1, allow_default=True),
        ])
        engine = Engine(Taxonomy([spec]), now_fn=lambda: datetime(2026, 12, 13))
        state = {"v": 1, "context": {"active_intent": "reserve", "awaiting_slot": "day",
                                   "clarify_kind": "slot_fill", "slots": {"n": 1}}}
        result = engine.recognize("明天，3个人", state=state)
        self.assertEqual(result.slots, {"day": "2026-12-14", "n": 3})

    def test_explicit_topic_change_leaves_pending_tool(self):
        engine = Engine(Taxonomy([
            IntentSpec(name="book", slots=[SlotSpec("origin", required=True, free_text=True)]),
            IntentSpec(name="other", keywords=["投诉"], description="投诉"),
        ]), recognizer=LLMRecognizer(lambda *_: '{"intent":"other","confidence":0.98}'))
        result = engine.recognize("另外我想投诉", state=pending())
        self.assertEqual(result.intent, "other")
        self.assertEqual(result.slots, {})

    def test_ambiguous_date_does_not_fill_both_parameters(self):
        spec = IntentSpec(name="stay", slots=[
            SlotSpec("arrival", type="date", required=True),
            SlotSpec("departure", type="date", required=True),
        ])
        engine = Engine(Taxonomy([spec]), now_fn=lambda: datetime(2026, 12, 13),
                        recognizer=LLMRecognizer(lambda *_: json.dumps({
                            "slots": {"arrival": {"raw": "明天", "value": "2026-12-14"}}})))
        state = {"v": 1, "context": {"active_intent": "stay", "awaiting_slot": "arrival",
                                   "clarify_kind": "slot_fill", "slots": {}}}
        result = engine.recognize("明天入住", state=state)
        self.assertEqual(result.slots, {"arrival": "2026-12-14"})
        self.assertEqual(result.missing_slots, ["departure"])

    async def test_async_only_backend(self):
        async def chat(system, user):
            return json.dumps({"slots": {"origin": "北京", "destination": "上海"}})

        engine = make_engine(LLMRecognizer(async_chat=chat))
        r = await engine.recognize_async("北京到上海", state=pending(date="2026-12-14"))
        self.assertEqual(r.action, Action.CONFIRM)
        self.assertEqual(r.slots["destination"], "上海")

    async def test_timeout_keeps_rules_and_cancellation_propagates(self):
        async def slow(*args):
            await asyncio.sleep(1)

        async def cancel(*args):
            raise asyncio.CancelledError

        engine = make_engine(LLMRecognizer(async_chat=slow))
        r = await engine.recognize_async("明天北京到上海", state=pending(), timeout=.01)
        self.assertEqual((r.action, r.slots), (Action.CLARIFY, {"date": "2026-12-14"}))
        with self.assertRaises(asyncio.CancelledError):
            await make_engine(LLMRecognizer(async_chat=cancel)).recognize_async("北京到上海", state=pending())
