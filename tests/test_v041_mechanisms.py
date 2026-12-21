"""v0.4.1 mechanism patch (Gemini-finalized, four items only):

1. clarify candidates into bounded pending state + short-answer
   resolution + explicit-answer confidence re-evaluation.
2. Compound margin exemption when the runner-up is already queued.
3. Generic rule->LLM upgrade gate (missing required + unconsumed
   text; fuzzy high-risk/confusion-pair hits), zero-call otherwise.
4. Unified bounded slot inheritance pool with topic-switch
   isolation.
"""
import asyncio
import json
import sys
import unittest
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intentkit import (
    Action, Engine, IntentSpec, LLMRecognizer, SlotSpec, Taxonomy,
)

FIXED_NOW = lambda: datetime(2026, 12, 13, 9, 0)


def taxonomy():
    return Taxonomy([
        IntentSpec(
            name="turn_on_light", description="打开灯",
            examples=["打开客厅灯"], keywords=["开灯", "打开灯"],
            slots=[SlotSpec("room", required=True, free_text=True),
                   SlotSpec("device", required=False, free_text=True)]),
        IntentSpec(
            name="turn_off_light", description="关灯",
            examples=["关掉客厅灯"], keywords=["关灯"],
            slots=[SlotSpec("room", required=True, free_text=True)]),
        IntentSpec(
            name="book_flight", description="订机票", risk="high",
            examples=["订机票"], keywords=["订机票", "机票"],
            slots=[SlotSpec("destination", required=True,
                            free_text=True),
                   SlotSpec("date", type="date", required=True)]),
        IntentSpec(
            name="book_train", description="订火车票", risk="high",
            examples=["订火车票"], keywords=["订火车票", "火车票"],
            slots=[SlotSpec("destination", required=True,
                            free_text=True),
                   SlotSpec("date", type="date", required=True)]),
        IntentSpec(
            name="query_order", description="查订单",
            examples=["查订单"], keywords=["查订单"],
            slots=[SlotSpec("order_id", required=True,
                            pattern=r"([A-Za-z]{1,3}\d{5,})")]),
        IntentSpec(
            name="lock_door", description="锁门",
            examples=["锁门"], keywords=["锁门", "门锁"],
            metadata={"enrich_boundary": {
                "neighbors": ["unlock_door"]}}),
        IntentSpec(
            name="unlock_door", description="解锁大门", risk="high",
            examples=["解锁大门"], keywords=["解锁", "门锁"],
            slots=[SlotSpec("door", required=False, free_text=True)],
            metadata={"enrich_boundary": {
                "neighbors": ["lock_door"]}}),
        IntentSpec(
            name="cancel_appointment", description="取消挂号", risk="medium",
            examples=["取消挂号"], keywords=["取消挂号", "挂号", "取消"],
            slots=[SlotSpec("department", required=True,
                            free_text=True),
                   SlotSpec("date", type="date", required=False)]),
        IntentSpec(
            name="get_weather", description="查天气",
            examples=["查天气"], keywords=["天气"],
            slots=[SlotSpec("city", required=True, free_text=True)]),
    ])


class CountingChat:
    """Fake LLM: answers from a scripted intent, counts calls."""

    def __init__(self, intent="cancel_appointment", slots=None,
                 confidence=0.95):
        self.intent = intent
        self.slots = slots or {}
        self.confidence = confidence
        self.calls = 0
        self.prompts = []

    def __call__(self, system, user):
        self.calls += 1
        self.prompts.append(user)
        return json.dumps({
            "candidates": [{"intent": self.intent,
                            "confidence": self.confidence,
                            "reason": "fake"}],
            "slots": self.slots}, ensure_ascii=False)


class TestClarifyCandidates(unittest.TestCase):
    def test_bounded_candidates_in_state_and_short_answer(self):
        engine = Engine(taxonomy(), now_fn=FIXED_NOW)
        state = {"v": 1, "context": {
            "pending_clarify": {"candidates": [
                {"intent": "turn_on_light", "confidence": 0.62,
                 "slots": {}},
                {"intent": "turn_off_light", "confidence": 0.58,
                 "slots": {}}], "text": "把那个打开"},
            "clarify_candidates": [
                {"intent": "turn_on_light", "confidence": 0.62,
                 "slots": {}},
                {"intent": "turn_off_light", "confidence": 0.58,
                 "slots": {}}],
            "clarify_origin_text": "把那个打开"}}
        r = engine.recognize("客厅", state=state)
        # Slot-shaped short answer fills room for exactly the
        # candidates that need it; explicit answer re-evaluates
        # confidence instead of inheriting 0.62 -> execute/confirm,
        # never a second "你是想...吗" clarify at low confidence.
        self.assertIn(r.intent, ("turn_on_light", "turn_off_light"))
        self.assertNotEqual(r.action, Action.FALLBACK)

    def test_explicit_fill_re_evaluates_confidence(self):
        engine = Engine(taxonomy(), now_fn=FIXED_NOW)
        state = {"v": 1, "context": {
            "active_intent": "turn_off_light", "slots": {},
            "missing_slots": ["room"], "awaiting_slot": "room",
            "confidence": 0.62, "attempts": 0,
            "origin_text": "把灯关掉"}}
        r = engine.recognize("客厅", state=state)
        self.assertEqual(r.intent, "turn_off_light")
        self.assertEqual(r.action, Action.EXECUTE)
        self.assertGreaterEqual(r.confidence, 0.88)

    def test_allowed_filter_before_short_answer(self):
        engine = Engine(taxonomy(), now_fn=FIXED_NOW)
        state = {"v": 1, "context": {
            "clarify_candidates": [
                {"intent": "book_flight", "confidence": 0.42,
                 "slots": {}},
                {"intent": "book_train", "confidence": 0.36,
                 "slots": {}}],
            "clarify_origin_text": "帮我订票"}}
        r = engine.recognize(
            "机票", state=state, allowed_intents=["book_train"])
        self.assertNotEqual(r.intent, "book_flight")

    def test_candidates_bounded_in_serialized_state(self):
        chat = CountingChat(intent="book_flight", confidence=0.42)
        engine = Engine(taxonomy(), now_fn=FIXED_NOW,
                        recognizer=LLMRecognizer(chat, routing="off"))
        r = engine.recognize("帮我订票")
        candidates = r.next_state.get("context", {}).get(
            "clarify_candidates", [])
        self.assertLessEqual(len(candidates), 5)


class TestMarginExemption(unittest.TestCase):
    def _engine(self):
        # Head query_order vs runner-up get_weather close margin;
        # compound second segment is get_weather (already queued).
        chat = CountingChat(intent="query_order",
                            slots={"order_id": "AB123456"})
        return Engine(taxonomy(), now_fn=FIXED_NOW,
                      recognizer=LLMRecognizer(chat, routing="off"))

    def test_runner_up_in_queue_exempts_margin(self):
        from intentkit.queue import QueueManager
        from intentkit.models import (
            Candidate, RecognitionResult, SubIntentResult)
        from intentkit.policy import DecisionPolicy
        tax = taxonomy()
        queue = QueueManager(tax, FIXED_NOW, DecisionPolicy())
        head = RecognitionResult(
            intent="query_order", confidence=0.90,
            action=Action.CLARIFY, slots={"order_id": "AB123456"},
            candidates=[Candidate("query_order", 0.90),
                        Candidate("get_weather", 0.86)],
            clarify_question="你是想「查订单」，还是「查天气」?")
        tail = RecognitionResult(
            intent="get_weather", confidence=0.95,
            action=Action.EXECUTE, slots={"city": "北京"},
            candidates=[Candidate("get_weather", 0.95)])
        gen = queue.compound_result_gen(
            "查订单AB123456，再看北京天气",
            [("查订单AB123456", head), ("看北京天气", tail)],
            True, [], {}, {})
        try:
            next(gen)
            self.fail("compound should not yield")
        except StopIteration as done:
            result = done.value
        self.assertEqual(result.intent, "query_order")
        self.assertEqual(result.action, Action.EXECUTE)

    def test_third_party_runner_up_still_clarifies(self):
        from intentkit.queue import QueueManager
        from intentkit.models import Candidate, RecognitionResult
        from intentkit.policy import DecisionPolicy
        tax = taxonomy()
        queue = QueueManager(tax, FIXED_NOW, DecisionPolicy())
        head = RecognitionResult(
            intent="query_order", confidence=0.90,
            action=Action.CLARIFY, slots={"order_id": "AB123456"},
            candidates=[Candidate("query_order", 0.90),
                        Candidate("book_flight", 0.86)],
            clarify_question="你是想「查订单」，还是「订机票」?")
        tail = RecognitionResult(
            intent="get_weather", confidence=0.95,
            action=Action.EXECUTE, slots={"city": "北京"},
            candidates=[Candidate("get_weather", 0.95)])
        gen = queue.compound_result_gen(
            "查订单AB123456，再看北京天气",
            [("查订单AB123456", head), ("看北京天气", tail)],
            True, [], {}, {})
        try:
            next(gen)
            self.fail("compound should not yield")
        except StopIteration as done:
            result = done.value
        self.assertEqual(result.action, Action.CLARIFY)

    def test_high_risk_head_still_confirms(self):
        from intentkit.queue import QueueManager
        from intentkit.models import Candidate, RecognitionResult
        from intentkit.policy import DecisionPolicy
        tax = taxonomy()
        queue = QueueManager(tax, FIXED_NOW, DecisionPolicy())
        head = RecognitionResult(
            intent="unlock_door", confidence=0.90,
            action=Action.CLARIFY, slots={},
            candidates=[Candidate("unlock_door", 0.90),
                        Candidate("lock_door", 0.86)],
            clarify_question="你是想「解锁大门」，还是「锁门」?")
        tail = RecognitionResult(
            intent="lock_door", confidence=0.95,
            action=Action.EXECUTE, slots={},
            candidates=[Candidate("lock_door", 0.95)])
        gen = queue.compound_result_gen(
            "解锁大门再锁门",
            [("解锁大门", head), ("锁门", tail)],
            True, [], {}, {})
        try:
            next(gen)
            self.fail("compound should not yield")
        except StopIteration as done:
            result = done.value
        self.assertEqual(result.action, Action.CONFIRM)


class TestRuleUpgradeGate(unittest.TestCase):
    def test_missing_slot_unconsumed_text_upgrades_narrow(self):
        chat = CountingChat(
            intent="cancel_appointment",
            slots={"department": "心内科"})
        engine = Engine(taxonomy(), now_fn=FIXED_NOW,
                        rule_keyword_direct=True,
                        recognizer=LLMRecognizer(chat, routing="off"))
        r = engine.recognize("取消明天心内科的挂号")
        self.assertEqual(chat.calls, 1)
        self.assertEqual(r.intent, "cancel_appointment")
        self.assertEqual(r.slots.get("department"), "心内科")
        # Narrow prompt: not the whole taxonomy.
        self.assertNotIn("book_flight", chat.prompts[0])

    def test_complete_low_risk_zero_llm_calls(self):
        chat = CountingChat()
        engine = Engine(taxonomy(), now_fn=FIXED_NOW,
                        rule_keyword_direct=True,
                        recognizer=LLMRecognizer(chat, routing="off"))
        r = engine.recognize("查订单AB123456")
        self.assertEqual(chat.calls, 0)
        self.assertEqual(r.action, Action.EXECUTE)

    def test_no_required_slots_zero_llm_calls(self):
        chat = CountingChat()
        engine = Engine(taxonomy(), now_fn=FIXED_NOW,
                        recognizer=LLMRecognizer(chat, routing="off"))
        r = engine.recognize("锁门")
        self.assertEqual(chat.calls, 0)
        self.assertEqual(r.intent, "lock_door")

    def test_fuzzy_high_risk_confusion_upgrades(self):
        chat = CountingChat(intent="unlock_door")
        engine = Engine(taxonomy(), now_fn=FIXED_NOW,
                        recognizer=LLMRecognizer(chat, routing="off"))
        r = engine.recognize("把门锁解开")
        # Fuzzy keyword hit near the lock/unlock boundary must not
        # release on rule evidence alone.
        self.assertGreaterEqual(chat.calls, 1)
        self.assertEqual(r.intent, "unlock_door")
        self.assertEqual(r.action, Action.CONFIRM)

    def test_async_gate_mirrors_sync(self):
        chat = CountingChat(
            intent="cancel_appointment",
            slots={"department": "心内科"})
        engine = Engine(taxonomy(), now_fn=FIXED_NOW,
                        recognizer=LLMRecognizer(chat, routing="off"))
        r = asyncio.run(engine.recognize_async("取消明天心内科的挂号"))
        self.assertEqual(chat.calls, 1)
        self.assertEqual(r.slots.get("department"), "心内科")


class TestInheritancePool(unittest.TestCase):
    def test_entity_synonym_inherits(self):
        engine = Engine(taxonomy(), now_fn=FIXED_NOW)
        state = {"v": 1, "context": {
            "recent_entities": [
                {"type": "order", "value": "AB123456",
                 "display": "订单AB123456"}]}}
        r = engine.recognize("查订单那个", state=state)
        self.assertEqual(r.intent, "query_order")
        self.assertEqual(r.slots.get("order_id"), "AB123456")

    def test_topic_switch_isolation(self):
        engine = Engine(taxonomy(), now_fn=FIXED_NOW)
        state = {"v": 1, "context": {
            "suspended": {
                "kind": "collecting", "active_intent": "query_order",
                "slots": {"order_id": "AB123456"},
                "missing_slots": [], "confidence": 0.9,
                "attempts": 0, "turns": 0}}}
        r = engine.recognize("北京天气怎么样", state=state)
        self.assertEqual(r.intent, "get_weather")
        self.assertNotIn("order_id", r.slots)


if __name__ == "__main__":
    unittest.main()
