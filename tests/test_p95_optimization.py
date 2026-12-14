"""P95 optimization B+A+D (2026-12-14, Gemini-finalized):
whole-first splitting, parallel segments, tightened unknown /
full-fallback, max_llm_calls hard cap. C/E interface slots only."""
import asyncio
import json
import threading
import time
import unittest
from datetime import datetime
from pathlib import Path

from intentkit import Engine, IntentSpec, LLMRecognizer, Taxonomy
from intentkit.models import RecognitionRequest

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
FIXED_NOW = lambda: datetime(2026, 12, 13, 9, 0)


def big_taxonomy(groups=4, per_group=6):
    return Taxonomy([
        IntentSpec(name=f"domain{g}_action{i}",
                   description=f"领域{g}的第{i}个动作",
                   group=f"domain{g}",
                   keywords=[f"领域{g}词{i}"])
        for g in range(groups) for i in range(per_group)
    ], name="big")


class CountingChat:
    def __init__(self, router=None, classifier=None, delay=0.0):
        self.calls = []
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.router = router or (lambda user: {"groups": [
            {"group": "domain1", "confidence": 0.92}]})
        self.classifier = classifier or (lambda user: {"candidates": [
            {"intent": "domain1_action2", "confidence": 0.95}],
            "slots": {}})
        self.delay = delay

    def __call__(self, system, user):
        kind = "router" if "分组路由器" in system else "classifier"
        with self.lock:
            self.calls.append((kind, user))
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if self.delay:
                time.sleep(self.delay)
            payload = (self.router if kind == "router"
                       else self.classifier)(user)
            return payload if isinstance(payload, str) \
                else json.dumps(payload)
        finally:
            with self.lock:
                self.active -= 1

    @property
    def kinds(self):
        return [c[0] for c in self.calls]


class TestWholeFirst(unittest.TestCase):
    def test_comma_narrative_whole_only_one_call(self):
        # Long comma narrative: whole first, no weak-split trial.
        def classifier(user):
            return {"candidates": [
                {"intent": "remove_from_cart", "confidence": 0.95}],
                "slots": {}}
        chat = CountingChat(classifier=classifier)
        tax = Taxonomy.load(
            EXAMPLES / "validation/ecommerce/intents.json")
        eng = Engine(tax, now_fn=FIXED_NOW,
                     recognizer=LLMRecognizer(chat, routing="off"))
        r = eng.recognize(
            "双十一的时候我囤了好多纸巾洗衣液,购物车里加了一堆东西,"
            "后来发现有几样家里还有存货根本用不完,刚才清理的时候"
            "看到那箱抽纸还在购物车里,帮我把抽纸从购物车删掉吧")
        self.assertEqual(r.intent, "remove_from_cart")
        self.assertEqual(len(r.intents), 1)
        self.assertLessEqual(len(chat.calls), 1)
        self.assertEqual(r.metadata["llm_calls"]["limit"], 3)

    def test_explicit_weak_compound_still_splits(self):
        eng = Engine(
            Taxonomy.load(EXAMPLES / "voice-assistant/intents.json"),
            now_fn=FIXED_NOW)
        r = eng.recognize("把灯关掉，再打开空调")
        self.assertEqual([s.intent for s in r.intents],
                         ["home_switch", "home_switch"])


class TestParallelSegments(unittest.TestCase):
    def test_segments_parallel_and_ordered(self):
        def classifier(user):
            if "播报新闻" in user.split("<<<USER_INPUT>>>")[-1]:
                return {"candidates": [
                    {"intent": "play_news", "confidence": 0.95}],
                    "slots": {}}
            return {"candidates": [
                {"intent": "query_weather", "confidence": 0.95}],
                "slots": {}}
        chat = CountingChat(classifier=classifier, delay=0.25)
        eng = Engine(
            Taxonomy.load(EXAMPLES / "voice-assistant/intents.json"),
            now_fn=FIXED_NOW,
            recognizer=LLMRecognizer(chat, routing="off"),
            fast_path=None)
        start = time.perf_counter()
        r = eng.recognize("查一下上海天气，顺便播报新闻")
        elapsed = time.perf_counter() - start
        self.assertEqual([s.intent for s in r.intents],
                         ["query_weather", "play_news"])
        self.assertGreaterEqual(chat.max_active, 2)
        self.assertLess(elapsed, 0.45)  # serial would be >= 0.5

    def test_async_segments_parallel(self):
        chat = CountingChat(delay=0.05)

        async def async_chat(system, user):
            return chat(system, user)

        eng = Engine(big_taxonomy(),
                     recognizer=LLMRecognizer(async_chat=async_chat))
        r = asyncio.run(eng.recognize_async("请执行领域1词2，顺便领域1词3"))
        self.assertTrue(r.intents)


class TestUnknownTightening(unittest.TestCase):
    def test_router_unknown_chitchat_short_circuits(self):
        chat = CountingChat(router=lambda user: {"groups": [
            {"group": "unknown", "confidence": 0.9}]})
        stage = LLMRecognizer(chat).recognize(
            RecognitionRequest(text="今天心情不错聊聊吧"), big_taxonomy())
        self.assertEqual(chat.kinds, ["router"])  # no full re-check
        self.assertEqual(stage.top().intent, "unknown")

    def test_router_unknown_explicit_action_full_fallback(self):
        chat = CountingChat(router=lambda user: {"groups": [
            {"group": "unknown", "confidence": 0.9}]})
        stage = LLMRecognizer(chat).recognize(
            RecognitionRequest(text="帮我执行领域1词2"), big_taxonomy())
        self.assertEqual(chat.kinds, ["router", "classifier"])
        self.assertEqual(stage.top().intent, "domain1_action2")

    def test_stage2_low_confidence_no_action_no_full(self):
        chat = CountingChat(classifier=lambda user: {"candidates": [
            {"intent": "unknown", "confidence": 0.9}], "slots": {}})
        stage = LLMRecognizer(chat).recognize(
            RecognitionRequest(text="随便聊聊"), big_taxonomy())
        self.assertEqual(chat.kinds, ["router", "classifier"])
        self.assertEqual(stage.top().intent, "unknown")


class TestCallBudget(unittest.TestCase):
    def test_cap_degrades_explicitly(self):
        chat = CountingChat()
        eng = Engine(big_taxonomy(),
                     recognizer=LLMRecognizer(chat),  # routed cap 4
                     max_llm_calls=1)
        r = eng.recognize("请执行领域1词2")
        self.assertEqual(len(chat.calls), 1)  # classify never spent
        self.assertEqual(r.metadata["llm_calls"],
                         {"used": 1, "limit": 1, "exceeded": 1})
        self.assertTrue(any(t.stage == "llm_budget" for t in r.trace))

    def test_default_caps_by_routing(self):
        chat = CountingChat()
        eng = Engine(big_taxonomy(), recognizer=LLMRecognizer(chat))
        r = eng.recognize("请执行领域1词2")
        self.assertEqual(r.metadata["llm_calls"]["limit"], 4)
        chat2 = CountingChat()
        eng2 = Engine(big_taxonomy(),
                      recognizer=LLMRecognizer(chat2, routing="off"))
        r2 = eng2.recognize("请执行领域1词2")
        self.assertEqual(r2.metadata["llm_calls"]["limit"], 3)


class TestInterfaceSlots(unittest.TestCase):
    def test_routing_chat_slot(self):
        routing_calls = []

        def routing_chat(system, user):
            routing_calls.append(system)
            return json.dumps({"groups": [
                {"group": "domain1", "confidence": 0.92}]})

        chat = CountingChat()
        stage = LLMRecognizer(chat, routing_chat=routing_chat).recognize(
            RecognitionRequest(text="请执行领域1词2"), big_taxonomy())
        self.assertEqual(len(routing_calls), 1)
        self.assertEqual(chat.kinds, ["classifier"])
        self.assertEqual(stage.top().intent, "domain1_action2")

    def test_segment_routing_slot_default_off(self):
        # Default: segment calls route like whole calls.
        chat = CountingChat()
        rec = LLMRecognizer(chat)
        rec.recognize(RecognitionRequest(
            text="请执行领域1词2", metadata={"segment": True}),
            big_taxonomy())
        self.assertEqual(chat.kinds, ["router", "classifier"])
        # Slot set: segments go flat, whole still routes.
        chat2 = CountingChat()
        rec2 = LLMRecognizer(chat2, segment_routing="off")
        rec2.recognize(RecognitionRequest(
            text="请执行领域1词2", metadata={"segment": True}),
            big_taxonomy())
        self.assertEqual(chat2.kinds, ["classifier"])
        rec2.recognize(RecognitionRequest(text="请执行领域1词2"),
                       big_taxonomy())
        self.assertEqual(chat2.kinds,
                         ["classifier", "router", "classifier"])


if __name__ == "__main__":
    unittest.main()
