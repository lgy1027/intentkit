import io
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intentkit import (
    Action,
    Engine,
    IntentSpec,
    LLMRecognizer,
    RuleRecognizer,
    SlotSpec,
    Taxonomy,
)
from intentkit.tools import evaluate, load_dataset
from intentkit.recognizers.plugins import (
    CascadeRecognizer,
    DecisionModelRecognizer,
    EmbeddingRecognizer,
    Stage,
)
from intentkit.adapters import Dispatcher, make_router, make_triage_node, make_wsgi_app


def make_taxonomy() -> Taxonomy:
    return Taxonomy([
        IntentSpec(
            name="order_status", description="查订单物流",
            examples=["我的订单到哪了"], keywords=["订单", "物流"],
            slots=[SlotSpec("order_id", required=True, pattern=r"([A-Z]\d{3,})")],
        ),
        IntentSpec(
            name="refund", description="退款退货", risk="high",
            examples=["我要退款"], keywords=["退款"],
            slots=[SlotSpec("order_id", required=True, pattern=r"([A-Z]\d{3,})")],
        ),
        IntentSpec(
            name="play_music", description="播放音乐", keywords=["听歌", "音乐"],
            examples=["我想听歌"], metadata={"domain": "music"},
            slots=[SlotSpec("song", description="歌名", required=True,
                            free_text=True, prompt="想听什么歌?")],
        ),
        IntentSpec(
            name="book_flight", description="订机票", keywords=["机票"],
            slots=[
                SlotSpec("city", required=True, choices=["北京", "上海"]),
                SlotSpec("date", required=True, pattern=r"(今天|明天|后天)"),
            ],
        ),
    ])


class TestRuleStage(unittest.TestCase):
    def setUp(self):
        self.engine = Engine(make_taxonomy(), RuleRecognizer())

    def test_execute_with_slot(self):
        # Two keywords: a lone keyword is capped below the execute
        # bar and clarifies instead (test_structural_fixes).
        r = self.engine.recognize("查一下订单物流 A123")
        self.assertEqual(r.intent, "order_status")
        self.assertEqual(r.action, Action.EXECUTE)
        self.assertEqual(r.slots["order_id"], "A123")

    def test_missing_slot_clarifies(self):
        r = self.engine.recognize("我要退款")
        self.assertEqual(r.intent, "refund")
        self.assertEqual(r.action, Action.CLARIFY)
        self.assertEqual(r.missing_slots, ["order_id"])

    def test_unknown_fallback(self):
        r = self.engine.recognize("讲个笑话听听")
        self.assertIsNone(r.intent)
        self.assertEqual(r.action, Action.FALLBACK)

    def test_slot_inheritance(self):
        r = self.engine.recognize(
            "明天吧",
            state={"v": 1, "context": {"clarify_kind": "slot_fill", "active_intent": "book_flight", "awaiting_slot": "date", "slots": {"city": "北京"}}},
        )
        self.assertEqual(r.intent, "book_flight")
        self.assertEqual(r.action, Action.EXECUTE)
        self.assertEqual(r.slots, {"city": "北京", "date": "明天"})


class TestContext(unittest.TestCase):
    def setUp(self):
        self.engine = Engine(make_taxonomy(), RuleRecognizer())

    def test_free_text_slot_next_turn(self):
        # "我想听歌" -> clarify -> "晴天" is the song, not a new intent
        r1 = self.engine.recognize("我想听歌")
        self.assertEqual(r1.intent, "play_music")
        self.assertEqual(r1.action, Action.CLARIFY)
        self.assertEqual(r1.clarify_question, "想听什么歌?")
        self.assertEqual(r1.next_state["context"]["awaiting_slot"], "song")

        r2 = self.engine.recognize("晴天", state=r1.next_state)
        self.assertEqual(r2.intent, "play_music")
        self.assertEqual(r2.action, Action.EXECUTE)
        self.assertEqual(r2.slots, {"song": "晴天"})
        self.assertEqual(r2.next_state["context"]["last_intent"], "play_music")

    def test_free_text_prefix_stripped(self):
        r1 = self.engine.recognize("我想听歌")
        r2 = self.engine.recognize("就选周杰伦的晴天吧", state=r1.next_state)
        self.assertEqual(r2.slots, {"song": "周杰伦的晴天"})

    def test_cancel_breaks_out(self):
        r1 = self.engine.recognize("我想听歌")
        r2 = self.engine.recognize("算了", state=r1.next_state)
        self.assertIsNone(r2.intent)
        self.assertEqual(r2.metadata["cancelled_intent"], "play_music")
        self.assertEqual(r2.next_state, {})

    def test_cancel_plus_new_command_switches(self):
        r1 = self.engine.recognize("我想听歌")
        r2 = self.engine.recognize("算了，我要退款", state=r1.next_state)
        self.assertEqual(r2.intent, "refund")

    def test_topic_switch_not_captured_as_value(self):
        r1 = self.engine.recognize("我想听歌")
        r2 = self.engine.recognize("我要退款", state=r1.next_state)
        self.assertEqual(r2.intent, "refund")  # not song="我要退款"

    def test_inheritable_slot_carried_across_turns(self):
        from datetime import datetime, timedelta
        now = [datetime(2026, 12, 22, 10, 0, 0)]
        tax = Taxonomy([
            IntentSpec(
                name="query_news", description="查新闻",
                examples=["查科技新闻", "还有别的吗"], keywords=["新闻", "别的"],
                slots=[SlotSpec(name="topic", required=True, inheritable=True,
                                pattern=r"(科技|财经|体育)", prompt="看哪方面新闻?")],
            ),
            IntentSpec(
                name="summarize_news", description="总结新闻",
                examples=["总结一下"], keywords=["总结"],
                slots=[SlotSpec(name="topic", required=True, inheritable=True,
                                pattern=r"(科技|财经|体育)", prompt="总结哪方面?")],
            ),
        ])
        class Backend:
            name = "fake_llm"
            def recognize(self, request, taxonomy, restrict_to=None):
                from intentkit.models import Candidate
                from intentkit.recognizers.base import StageResult
                intent = ("summarize_news" if "总结" in request.text
                          else "query_news")
                slots = {"topic": "科技"} if "科技" in request.text else {}
                return StageResult(
                    candidates=[Candidate(intent, 0.95, self.name)],
                    slots=slots,
                    slots_raw={k: str(v) for k, v in slots.items()})
        eng = Engine(tax, recognizer=Backend(),
                     now_fn=lambda: now[0])
        r1 = eng.recognize("查科技新闻")
        self.assertEqual(r1.action, Action.EXECUTE)
        self.assertEqual(r1.slots.get("topic"), "科技")
        # Same-intent follow-up within 300s inherits topic
        now[0] += timedelta(seconds=120)
        r2 = eng.recognize("还有别的吗", state=r1.next_state)
        self.assertEqual(r2.intent, "query_news")
        self.assertEqual(r2.action, Action.EXECUTE)
        self.assertEqual(r2.slots.get("topic"), "科技")
        # Cross-intent does NOT inherit by bare slot name
        r_cross = eng.recognize("总结一下", state=r1.next_state)
        self.assertEqual(r_cross.intent, "summarize_news")
        self.assertEqual(r_cross.action, Action.CLARIFY)
        self.assertNotIn("topic", r_cross.slots)
        # Same-intent after >300s expires
        now[0] += timedelta(seconds=301)
        r3 = eng.recognize("还有别的吗", state=r2.next_state)
        self.assertEqual(r3.intent, "query_news")
        self.assertEqual(r3.action, Action.CLARIFY)
        self.assertNotIn("topic", r3.slots)

    def test_confirmation_reply(self):
        state = {"v": 1, "context": {"pending_confirm": {
            "intent": "refund", "slots": {"order_id": "A123"}}}}
        # High-risk: bare "好" no longer confirms; explicit word does.
        r = self.engine.recognize("确认", state=state)
        self.assertEqual((r.intent, r.action), ("refund", Action.EXECUTE))
        r = self.engine.recognize("算了", state=state)
        self.assertIsNone(r.intent)

    def test_clarify_attempts_capped(self):
        # Awaiting a structured slot the user never provides
        state = {"v": 1, "context": {
            "clarify_kind": "slot_fill", "active_intent": "order_status", "slots": {},
            "awaiting_slot": "order_id", "attempts": 0}}
        r = self.engine.recognize("嗯嗯", state=state)
        self.assertEqual(r.action, Action.CLARIFY)
        r = self.engine.recognize("嗯嗯", state=r.next_state)
        self.assertEqual(r.action, Action.CLARIFY)
        r = self.engine.recognize("嗯嗯", state=r.next_state)
        self.assertEqual(r.action, Action.FALLBACK)
        self.assertEqual(r.metadata["abandoned_intent"], "order_status")


class TestCascadeAndLLM(unittest.TestCase):
    def test_llm_only_for_long_tail(self):
        calls = []

        def fake_llm(system, user):
            calls.append(user)
            return json.dumps({
                "candidates": [{"intent": "order_status", "confidence": 0.9,
                                "reason": "包裹"}],
                "slots": {"order_id": "C789"},
            })

        engine = Engine(make_taxonomy(), CascadeRecognizer([
            Stage(RuleRecognizer(), accept_confidence=0.80),
            Stage(LLMRecognizer(fake_llm), accept_confidence=0.0),
        ]))
        r = engine.recognize("查订单物流 A123")   # rule stage accepts
        self.assertEqual(r.source, "rule")
        self.assertEqual(calls, [])               # LLM never called

        r = engine.recognize("我的包裹到哪了")    # falls through to LLM
        self.assertEqual(r.intent, "order_status")
        self.assertNotIn("order_id", r.slots)  # C789 only occurs in the model response.
        self.assertEqual(r.action, Action.CLARIFY)
        self.assertEqual(len(calls), 1)

    def test_llm_hallucinated_label_dropped(self):
        def fake_llm(system, user):
            return json.dumps({
                "candidates": [{"intent": "made_up", "confidence": 0.99}],
                "slots": {},
            })

        engine = Engine(make_taxonomy(), LLMRecognizer(fake_llm))
        r = engine.recognize("随便说点什么")
        self.assertEqual(r.action, Action.FALLBACK)


class TestEmbeddingStage(unittest.TestCase):
    def test_semantic_match(self):
        # Toy embedder: bag-of-chars one-hot over a fixed alphabet
        alphabet = "订单物流退款机票包裹到哪了查"

        def embed(texts):
            return [[float(text.count(ch)) for ch in alphabet] for text in texts]

        engine = Engine(make_taxonomy(), EmbeddingRecognizer(embed))
        r = engine.recognize("订单到哪了")
        self.assertEqual(r.candidates[0].intent, "order_status")


class TestDecisionModelStage(unittest.TestCase):
    def test_jev_laya_shaped_client(self):
        seen = {}

        def fake_client(state, questions):
            seen["state"] = state
            seen["questions"] = questions
            return {
                "intent": {
                    "choice": "refund",
                    "probabilities": {"refund": 0.81, "order_status": 0.12,
                                      "unknown": 0.07},
                    "confidence": 0.76,
                },
                "complexity": {"score": 1.2, "confidence": 0.9},
            }

        recognizer = DecisionModelRecognizer(
            fake_client,
            extra_questions={"complexity": {"type": "score",
                                            "instructions": "复杂度",
                                            "criteria": ["简单", "复杂"]}},
        )
        engine = Engine(make_taxonomy(), recognizer)
        r = engine.recognize("这个我要退掉，订单 A123")
        self.assertEqual(r.intent, "refund")
        self.assertEqual(r.source, "decision")
        self.assertAlmostEqual(r.confidence, 0.81)
        self.assertEqual(r.slots["order_id"], "A123")
        # taxonomy was sent as choice criteria, unknown included
        criteria = seen["questions"]["intent"]["criteria"]
        self.assertIn("unknown", criteria)
        self.assertIn("refund", criteria)
        # Step B: answers travel with StageResult, never on self.
        self.assertFalse(hasattr(recognizer, "last_answers"))
        from intentkit.models import RecognitionRequest
        stage = recognizer.recognize(
            RecognitionRequest(text="退掉"), make_taxonomy())
        self.assertEqual(stage.answers["complexity"]["score"], 1.2)


class TestAdaptersAndEval(unittest.TestCase):
    def setUp(self):
        self.engine = Engine(make_taxonomy(), RuleRecognizer())

    def test_dispatcher(self):
        d = Dispatcher(
            handlers={"order_status": lambda r, ctx: "ok:" + r.slots["order_id"]},
            fallback=lambda r, ctx: "fallback",
        )
        self.assertEqual(d.dispatch(self.engine.recognize("订单物流 A123")), "ok:A123")
        self.assertEqual(d.dispatch(self.engine.recognize("讲笑话")), "fallback")

    def test_langgraph_shape(self):
        node = make_triage_node(self.engine)
        state = node({"messages": [{"role": "user", "content": "查订单物流 A123"}]})
        self.assertEqual(state["intent"], "order_status")
        route = make_router({"order_status": "order_agent"}, default="general")
        self.assertEqual(route(state), "order_agent")

    def test_wsgi(self):
        app = make_wsgi_app(self.engine, allow_unsigned_state=True)
        body = json.dumps({"text": "查订单 A123"}).encode()
        environ = {
            "PATH_INFO": "/recognize", "REQUEST_METHOD": "POST",
            "CONTENT_LENGTH": str(len(body)), "wsgi.input": io.BytesIO(body),
        }
        status = []
        out = b"".join(app(environ, lambda s, h: status.append(s)))
        self.assertEqual(status[0], "200 OK")
        self.assertEqual(json.loads(out)["intent"], "order_status")

    def test_evaluate(self):
        report = evaluate(self.engine, [
            {"text": "查订单 A123", "intent": "order_status"},
            {"text": "我要退款", "intent": "refund"},
            {"text": "讲笑话", "intent": None},
        ])
        self.assertEqual(report.total, 3)
        self.assertEqual(report.accuracy, 1.0)

    def test_taxonomy_roundtrip(self):
        taxonomy = make_taxonomy()
        restored = Taxonomy.from_dict(taxonomy.to_dict())
        self.assertEqual(restored.names(), taxonomy.names())
        self.assertEqual(restored.get("refund").risk, "high")


class TestTaxonomyFormat(unittest.TestCase):
    def test_load_name_version_intents(self):
        tax = Taxonomy.from_dict({
            "name": "voice-assistant", "version": "1",
            "intents": [{"name": "play_music", "description": "播放音乐",
                         "examples": ["我想听歌"], "tool": "music.play"}],
        })
        self.assertEqual((tax.name, tax.version), ("voice-assistant", "1"))
        self.assertEqual(tax.get("play_music").tool, "music.play")
        self.assertEqual(tax.to_dict()["name"], "voice-assistant")

    def test_only_current_format_loads(self):
        # No legacy shapes: bare list and unknown fields are errors.
        with self.assertRaises(ValueError):
            Taxonomy.from_dict([{"name": "a", "description": "甲"}])
        with self.assertRaises(ValueError):
            Taxonomy.from_dict({"intents": [], "extra": 1})
        with self.assertRaises(ValueError):
            Taxonomy.from_dict({"intents": [
                {"name": "a", "description": "甲", "bogus": 1}]})
        with self.assertRaises(ValueError):
            Taxonomy.from_dict({"intents": [{"name": "a", "slots": [
                {"name": "s", "bogus": 1}]}]})
        wrapped = Taxonomy.from_dict(
            {"intents": [{"name": "a", "description": "甲"}]})
        self.assertEqual(wrapped.names(), ["a"])

    def test_validation(self):
        with self.assertRaises(ValueError):
            Taxonomy([IntentSpec(name="x", risk="critical")])
        with self.assertRaises(ValueError):
            Taxonomy([IntentSpec(name="x"), IntentSpec(name="x")])
        warnings = Taxonomy([IntentSpec(name="x")]).validate()
        self.assertTrue(any("description" in w for w in warnings))


class TestFourStepFlow(unittest.TestCase):
    def test_slotted_rule_hit_goes_to_llm(self):
        # Per-scenario split: refund needs order_id, so the rule
        # hit only nominates; the LLM decides + extracts.
        calls = []

        def fake_llm(system, user):
            calls.append(user)
            return json.dumps({"candidates": [{"intent": "refund",
                                               "confidence": 0.9}],
                               "slots": {}})

        engine = Engine(make_taxonomy(), recognizer=LLMRecognizer(fake_llm))
        r = engine.recognize("我要退款")  # exact example -> rule nominates
        self.assertEqual(r.source, "llm")
        self.assertEqual(len(calls), 1)
        self.assertEqual(r.action, Action.CLARIFY)
        self.assertEqual(r.missing_slots, ["order_id"])

    def test_llm_main_when_rule_unsure(self):
        def fake_llm(system, user):
            return json.dumps({
                "candidates": [{"intent": "order_status", "confidence": 0.9}],
                "slots": {"order_id": "C789"},
            })

        engine = Engine(make_taxonomy(), recognizer=LLMRecognizer(fake_llm))
        r = engine.recognize("我的包裹到哪了")
        self.assertEqual((r.intent, r.source), ("order_status", "llm"))
        self.assertEqual([s.stage for s in r.trace],
                         ["rule", "llm", "step5"])
        self.assertNotIn("order_id", r.slots)  # C789 only occurs in the model response.
        self.assertEqual(r.action, Action.CLARIFY)

    def test_rule_only_mode_and_contract_shape(self):
        engine = Engine(make_taxonomy())  # no recognizer -> rule only
        r = engine.recognize("我想听歌", state={})
        d = r.to_dict()
        for key in ("intent", "confidence", "action", "slots", "missing_slots",
                    "clarify_question", "candidates", "next_state", "trace"):
            self.assertIn(key, d)
        self.assertEqual(d["action"], "clarify")

    def test_policy_fallback_to_human(self):
        from intentkit import DecisionPolicy
        engine = Engine(
            make_taxonomy(),
            policy=DecisionPolicy(fallback_action=Action.HUMAN),
        )
        r = engine.recognize("讲个笑话听听")
        self.assertEqual(r.action, Action.HUMAN)
        self.assertIsNone(r.intent)


class TestEvaluateAndReferenceScenario(unittest.TestCase):
    def test_evaluate_metrics(self):
        engine = Engine(make_taxonomy())
        report = evaluate(engine, [
            {"text": "查订单 A123", "intent": "order_status",
             "slots": {"order_id": "A123"}, "action": "execute"},
            {"text": "晴天", "intent": "play_music", "slots": {"song": "晴天"},
             "state": {"v": 1, "context": {"clarify_kind": "slot_fill", "active_intent": "play_music", "awaiting_slot": "song"}}},
            {"text": "讲笑话", "intent": None},
            {"text": "我要退款", "intent": "order_status"},  # deliberate error
        ])
        self.assertEqual(report.total, 4)
        self.assertEqual(report.slot_recall, 1.0)
        self.assertEqual(report.unknown_correct, 1)
        self.assertIn("execute", report.action_distribution)
        self.assertEqual(report.confusions[0][:2], ("order_status", "refund"))
        self.assertIn("accuracy", report.to_dict())

    def test_voice_assistant_reference_scenario(self):
        here = Path(__file__).resolve().parents[1] / "examples" / "voice-assistant"
        taxonomy = Taxonomy.load(here / "intents.json")
        self.assertEqual(taxonomy.name, "voice-assistant")
        self.assertGreaterEqual(len(taxonomy), 8)
        dataset = load_dataset(here / "dataset.jsonl")
        self.assertGreaterEqual(len(dataset), 100)
        self.assertTrue(any(ex.get("state") for ex in dataset))
        self.assertTrue(any(ex.get("intent") is None for ex in dataset))
        report = evaluate(Engine(taxonomy), dataset)
        # Rule-only floor on the synthetic set; see examples README for
        # the real numbers and why they are optimistic.
        self.assertGreater(report.accuracy, 0.85)
        self.assertEqual(report.unknown_correct, report.unknown_total)


class TestEscalateMulti(unittest.TestCase):
    def _setup(self, *, escalate_multi: bool):
        from intentkit.models import Candidate
        from intentkit.recognizers.base import GRAY_ZONE, StageResult

        tax = Taxonomy([
            IntentSpec(name=f"t{i}", description=f"工具{i}")
            for i in range(10)
        ])

        class GrayCoarse:
            name = "coarse"

            def recognize(self, req, taxonomy):
                return StageResult(
                    candidates=[Candidate("t1", 0.7, "coarse"), Candidate("t2", 0.6, "coarse")],
                    decision=GRAY_ZONE,
                )

        prompts = []

        def chat(system, user):
            prompts.append(system)
            return json.dumps({"intent": "t1", "confidence": 0.85, "slots": {}, "multi": True})

        async def async_chat(system, user):
            return chat(system, user)

        eng = Engine(
            tax,
            recognizer=LLMRecognizer(chat=chat, async_chat=async_chat),
            coarse_retriever=GrayCoarse(),
            escalate_multi=escalate_multi,
        )
        return eng, prompts

    def test_escalate_multi_default_off(self):
        eng, prompts = self._setup(escalate_multi=False)
        res = eng.recognize("帮我做第一件和第二件事")
        self.assertEqual(res.action, Action.EXECUTE)
        self.assertEqual(res.intent, "t1")
        self.assertNotIn('"multi": true', prompts[0])

    def test_escalate_multi_on_returns_escalate_and_topk(self):
        import asyncio
        eng, prompts = self._setup(escalate_multi=True)
        res = eng.recognize("帮我做第一件和第二件事")
        self.assertEqual(res.action, Action.ESCALATE)
        self.assertIsNone(res.intent)
        self.assertEqual(res.next_state, {})
        self.assertEqual(res.metadata.get("escalate_reason"), "multi_intent")
        self.assertEqual({c.intent for c in res.candidates}, {"t1", "t2"})
        self.assertIn('"multi": true', prompts[0])

        res_async = asyncio.run(eng.recognize_async("帮我做第一件和第二件事"))
        self.assertEqual(res_async.action, Action.ESCALATE)
        self.assertEqual({c.intent for c in res_async.candidates}, {"t1", "t2"})

    def test_all_adapters_handle_escalate(self):
        from intentkit.adapters import Dispatcher, make_router, make_triage_node, make_wsgi_app
        from intentkit.adapters.mcp import MCPServer

        eng, _ = self._setup(escalate_multi=True)
        res = eng.recognize("帮我做第一件和第二件事")

        # 1. Dispatcher
        d_esc = Dispatcher(escalate=lambda r, c: ("esc", [x.intent for x in r.candidates]))
        self.assertEqual(d_esc.dispatch(res), ("esc", ["t1", "t2"]))
        d_fb = Dispatcher(fallback=lambda r, c: "fb")
        self.assertEqual(d_fb.dispatch(res), "fb")

        [(sub, outcome)] = d_esc.dispatch_all(res)
        self.assertEqual(sub.action, Action.ESCALATE)
        self.assertEqual(outcome, ("esc", ["t1", "t2"]))
        self.assertEqual(d_fb.dispatch_all(res)[0][1], "fb")

        # 2. LangGraph
        node = make_triage_node(eng)
        state = node({"messages": [{"content": "帮我做第一件和第二件事"}]})
        self.assertEqual(state["intent_action"], "escalate")
        self.assertEqual(len(state["candidates"]), 2)
        router = make_router({"__escalate__": "planner_node"})
        self.assertEqual(router(state), "planner_node")

        # 3. MCPServer
        mcp = MCPServer(eng, version="0.7.0", allow_unsigned_state=True)
        reply = mcp.handle({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "recognize", "arguments": {"text": "帮我做第一件和第二件事"}},
        })
        payload = json.loads(reply["result"]["content"][0]["text"])
        self.assertEqual(payload["action"], "escalate")
        self.assertEqual(len(payload["candidates"]), 2)

        # 4. WSGI
        app = make_wsgi_app(eng, allow_unsigned_state=True)
        body = json.dumps({"text": "帮我做第一件和第二件事"}).encode("utf-8")
        status_holder = []
        raw = app({
            "PATH_INFO": "/recognize", "REQUEST_METHOD": "POST",
            "CONTENT_LENGTH": str(len(body)), "wsgi.input": __import__("io").BytesIO(body),
        }, lambda s, h: status_holder.append(s))
        wsgi_payload = json.loads(b"".join(raw).decode("utf-8"))
        self.assertEqual(wsgi_payload["action"], "escalate")
        self.assertEqual(len(wsgi_payload["candidates"]), 2)


if __name__ == "__main__":
    unittest.main()
