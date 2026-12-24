"""Async API: recognize_async parity, timeout degradation,
cancellation propagation, non-blocking sync chat_fn, concurrent
evaluation, async LangGraph node."""
import asyncio
import json
import sys
import time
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
)
from intentkit.adapters import make_async_triage_node
from intentkit.tools import evaluate, evaluate_async


def make_taxonomy() -> Taxonomy:
    return Taxonomy([
        IntentSpec(
            name="order_status", description="查订单物流",
            examples=["我的订单到哪了"], keywords=["订单", "物流"],
            slots=[SlotSpec("order_id", required=True,
                            pattern=r"([A-Z]\d{3,})")],
        ),
        IntentSpec(
            name="refund", description="退款退货", risk="high",
            examples=["我要退款"], keywords=["退款"],
            slots=[SlotSpec("order_id", required=True,
                            pattern=r"([A-Z]\d{3,})")],
        ),
        IntentSpec(
            name="play_music", description="播放音乐",
            examples=["我想听歌"], keywords=["听歌", "音乐"],
            slots=[SlotSpec("song", description="歌名", required=True,
                            free_text=True, prompt="想听什么歌?")],
        ),
    ])


def fake_payload(intent="play_music", confidence=0.9, slots=None):
    return json.dumps({
        "candidates": [{"intent": intent, "confidence": confidence}],
        "slots": slots or {},
    })


def summary(result):
    # Envelope nonce/exp/_sig and the snapshot last_turn_ts are
    # per-issuance values; parity is about the conversational
    # content they wrap.
    state = {k: v for k, v in result.next_state.items()
             if k not in ("nonce", "exp", "_sig")}
    if isinstance(state.get("context"), dict):
        state["context"] = {
            k: v for k, v in state["context"].items()
            if k not in ("last_turn_ts", "lineage_id")}
        pc = state["context"].get("pending_confirm")
        if isinstance(pc, dict):
            state["context"]["pending_confirm"] = {
                k: v for k, v in pc.items()
                if k not in ("confirm_id", "lineage_id", "expires_at")}
    return (
        result.intent, result.action, result.slots,
        result.missing_slots, state,
    )


class TestAsyncParity(unittest.IsolatedAsyncioTestCase):
    async def test_rule_backend_multi_turn_parity(self):
        sync_engine = Engine(make_taxonomy(), state_secret="s3cret")
        async_engine = Engine(make_taxonomy(), state_secret="s3cret")
        sync_state, async_state = {}, {}
        for text in ["我想听歌", "晴天", "查一下订单 A123", "讲个笑话"]:
            sync_result = sync_engine.recognize(text, state=sync_state)
            async_result = await async_engine.recognize_async(
                text, state=async_state)
            self.assertEqual(summary(sync_result), summary(async_result))
            sync_state, async_state = (
                sync_result.next_state, async_result.next_state)

    async def test_fake_llm_sync_and_async_chat_parity(self):
        def chat(system, user):
            return fake_payload(slots={"song": "晴天"})

        async def async_chat(system, user):
            return fake_payload(slots={"song": "晴天"})

        engines = [
            Engine(make_taxonomy(), recognizer=LLMRecognizer(chat)),
            Engine(make_taxonomy(),
                   recognizer=LLMRecognizer(async_chat=async_chat)),
        ]
        sync_result = engines[0].recognize("来一首晴天吧")
        results = [sync_result] + [
            await e.recognize_async("来一首晴天吧") for e in engines
        ]
        for result in results:
            self.assertEqual(summary(result), summary(sync_result))
        self.assertEqual(sync_result.action, Action.EXECUTE)

    async def test_async_only_recognizer_degrades_on_sync_path(self):
        async def async_chat(system, user):
            return fake_payload()

        recognizer = LLMRecognizer(async_chat=async_chat)
        with self.assertRaises(RuntimeError):
            recognizer.recognize(
                type("R", (), {"text": "x", "history": []})(),
                make_taxonomy())
        engine = Engine(make_taxonomy(), recognizer=recognizer)
        result = engine.recognize("来点音乐")  # backend needed, no crash
        self.assertIn(result.action, (Action.CLARIFY, Action.FALLBACK))

    def test_llm_recognizer_requires_a_chat_fn(self):
        with self.assertRaises(ValueError):
            LLMRecognizer()


class TestAsyncTimeoutAndCancel(unittest.IsolatedAsyncioTestCase):
    async def test_timeout_degrades_to_rule_candidates(self):
        async def slow_chat(system, user):
            await asyncio.sleep(0.5)
            return fake_payload("refund", 0.99, {"order_id": "A123"})

        engine = Engine(make_taxonomy(),
                        recognizer=LLMRecognizer(async_chat=slow_chat))
        start = time.perf_counter()
        result = await engine.recognize_async("订单", timeout=0.05)
        self.assertLess(time.perf_counter() - start, 0.4)
        # Rule candidate survives; the slow backend's refund does not.
        self.assertEqual(result.intent, "order_status")
        self.assertTrue(any(
            "timeout" in step.detail for step in result.trace))

    async def test_engine_default_timeout_and_disable(self):
        async def slow_chat(system, user):
            await asyncio.sleep(0.2)
            return fake_payload(slots={"song": "晴天"})

        engine = Engine(
            make_taxonomy(),
            recognizer=LLMRecognizer(async_chat=slow_chat),
            backend_timeout=0.05,
        )
        timed_out = await engine.recognize_async("来一首晴天吧")
        self.assertTrue(any(
            "timeout" in step.detail for step in timed_out.trace))
        # timeout<=0 disables the engine default for this call.
        completed = await engine.recognize_async(
            "来一首晴天吧", timeout=0)
        self.assertEqual(completed.intent, "play_music")
        self.assertEqual(completed.action, Action.EXECUTE)

    async def test_cancellation_propagates(self):
        cancelled = asyncio.Event()

        async def slow_chat(system, user):
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                cancelled.set()
                raise
            return fake_payload()

        engine = Engine(make_taxonomy(),
                        recognizer=LLMRecognizer(async_chat=slow_chat))
        task = asyncio.create_task(engine.recognize_async("来点音乐"))
        await asyncio.sleep(0.05)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(cancelled.is_set())

    async def test_sync_chat_fn_does_not_block_event_loop(self):
        def slow_sync_chat(system, user):
            time.sleep(0.3)
            return fake_payload(slots={"song": "晴天"})

        engine = Engine(make_taxonomy(),
                        recognizer=LLMRecognizer(slow_sync_chat))
        ticks = 0

        async def heartbeat():
            nonlocal ticks
            while True:
                ticks += 1
                await asyncio.sleep(0.01)

        beat = asyncio.create_task(heartbeat())
        try:
            result = await engine.recognize_async("来一首晴天吧")
        finally:
            beat.cancel()
        self.assertEqual(result.action, Action.EXECUTE)
        # ~30 ticks expected if the loop stayed free during the 0.3s
        # sync call; a blocked loop would leave ticks near 1.
        self.assertGreaterEqual(ticks, 10)


class TestAsyncProbeAndAdapter(unittest.IsolatedAsyncioTestCase):
    async def test_async_triage_node_round_trips_state(self):
        node = make_async_triage_node(Engine(make_taxonomy()))
        update = await node({"messages": [{"content": "我想听歌"}]})
        self.assertEqual(update["intent"], "play_music")
        self.assertEqual(update["intent_action"], "clarify")
        update = await node({
            "messages": [{"content": "晴天"}],
            "intent_state": update["intent_state"],
        })
        self.assertEqual(update["intent_action"], "execute")
        self.assertEqual(update["slots"], {"song": "晴天"})

    async def test_async_none_of_above_tail_expansion(self):
        from intentkit.models import Candidate
        from intentkit.recognizers.base import GRAY_ZONE, StageResult
        from intentkit.taxonomy import NONE_OF_ABOVE

        tax = Taxonomy([
            IntentSpec(name=f"t{i}", description=f"工具{i}")
            for i in range(10)
        ])

        class GrayCoarse:
            name = "coarse"

            def recognize(self, req, taxonomy):
                return StageResult(
                    candidates=[Candidate("t0", 0.6, "coarse")],
                    decision=GRAY_ZONE,
                    answers={"expand": {"tail": [{"intent": "t8", "score": 0.5}, {"intent": "t9", "score": 0.4}], "min_score": 0.3}},
                )

        calls = []

        async def async_chat(system, user):
            calls.append(user)
            if len(calls) == 1:
                return json.dumps({"intent": NONE_OF_ABOVE, "confidence": 0.9, "slots": {}})
            return json.dumps({"intent": "t9", "confidence": 0.95, "slots": {}})

        engine = Engine(
            tax,
            recognizer=LLMRecognizer(async_chat=async_chat),
            coarse_retriever=GrayCoarse(),
        )
        res = await engine.recognize_async("帮我做第九件事")
        self.assertEqual(res.intent, "t9")
        self.assertEqual(len(calls), 2)
        self.assertTrue(any(t.stage == "expand" for t in res.trace))


class TestEvaluateAsync(unittest.IsolatedAsyncioTestCase):
    async def test_concurrency_cap_and_parity(self):
        inflight = 0
        max_inflight = 0

        async def async_chat(system, user):
            nonlocal inflight, max_inflight
            inflight += 1
            max_inflight = max(max_inflight, inflight)
            try:
                await asyncio.sleep(0.05)
                return fake_payload(slots={"song": "晴天"})
            finally:
                inflight -= 1

        engine = Engine(make_taxonomy(),
                        recognizer=LLMRecognizer(async_chat=async_chat))
        examples = [
            {"text": "来一首晴天吧", "intent": "play_music",
             "slots": {"song": "晴天"}}
            for _ in range(8)
        ] + [{"text": "讲个笑话", "intent": None}]
        report = await evaluate_async(engine, examples, concurrency=2)
        self.assertLessEqual(max_inflight, 2)
        self.assertGreaterEqual(max_inflight, 2)  # actually concurrent
        self.assertEqual(report.total, 9)
        self.assertEqual(report.accuracy, 8 / 9)

        sync_report = evaluate(
            Engine(make_taxonomy(), recognizer=LLMRecognizer(
                lambda s, u: fake_payload(slots={"song": "晴天"}))),
            examples,
        )
        self.assertEqual(report.accuracy, sync_report.accuracy)
        self.assertEqual(report.slot_recall, sync_report.slot_recall)
        self.assertEqual(
            report.action_distribution, sync_report.action_distribution)


if __name__ == "__main__":
    unittest.main()
