"""Li's per-scenario pipeline split (2026-12-25):

1. A tool that needs no parameters: a rule hit executes
   directly, zero LLM.
2. A tool that needs parameters: the front pipeline only
   narrows the tool set; the LLM decides the tool and extracts
   the parameters. A rule hit is a strong nomination that must
   be guaranteed a seat in the LLM's Top-K, never a direct
   execution -- for every slot kind, strong-format included.

Boundaries: Step-0 control turns (confirm/cancel) stay
deterministic; with no LLM backend configured the degrade is
real -- a semantic slot bound by rules alone clarifies
(nomination), never silently executes; strong-format slots
(deterministic parser) may still execute. Nomination evidence
and margin land in trace for replay attribution.
"""
import unittest

from intentkit import Action, Engine, IntentSpec, SlotSpec, Taxonomy
from intentkit.models import Candidate
from intentkit.recognizers.base import DIRECT_HIT, GRAY_ZONE, StageResult


class Backend:
    name = "fake_llm"

    def __init__(self, intent, slots=None):
        self.intent = intent
        self.slots = slots or {}
        self.calls = []
        self.restricts = []

    def recognize(self, request, taxonomy, restrict_to=None):
        self.calls.append(request.text)
        self.restricts.append(
            list(restrict_to) if restrict_to is not None
            else [s.name for s in taxonomy.all()])
        return StageResult(
            candidates=[Candidate(self.intent, 0.95, self.name)],
            slots=dict(self.slots),
            slots_raw={k: str(v) for k, v in self.slots.items()})


class FakeCoarse:
    name = "fake_coarse"

    def __init__(self, candidates, decision=GRAY_ZONE):
        self.candidates = candidates
        self.decision = decision

    def recognize(self, request, taxonomy):
        return StageResult(
            candidates=[Candidate(name, conf, self.name)
                        for name, conf in self.candidates],
            decision=self.decision)


def taxonomy():
    return Taxonomy([
        IntentSpec(name="ping", display_name="打卡",
                   description="打卡签到", examples=["打卡"],
                   keywords=["打卡"], rule_fast_path="full"),
        IntentSpec(
            name="book", display_name="订票", description="预订行程",
            examples=["订票去深圳"], keywords=["订票", "深圳"],
            rule_fast_path="full",
            slots=[SlotSpec("destination", display_name="目的地",
                            required=True, free_text=True,
                            pattern=r"(深圳|广州|北京|上海)")]),
        IntentSpec(name="weather", display_name="查天气",
                   description="查询天气", examples=["深圳天气"],
                   keywords=["天气"], rule_fast_path="full",
                   slots=[SlotSpec("city", display_name="城市",
                                   required=True, free_text=True)]),
        IntentSpec(
            name="pay", display_name="转账", description="转账汇款",
            examples=["转账500元"], keywords=["转账", "500元"],
            rule_fast_path="full", risk="high",
            slots=[SlotSpec("amount", display_name="金额",
                            type="number", required=True,
                            unit="元")]),
        IntentSpec(
            name="alarm", display_name="定闹钟", description="设置闹钟",
            examples=["定闹钟7点"], keywords=["闹钟", "7点"],
            rule_fast_path="full",
            slots=[SlotSpec("time", display_name="时间",
                            type="time", required=True)]),
    ])


def trace_text(result):
    return " | ".join(f"{s.stage}:{s.detail}" for s in result.trace)


class TestParamToolLlmRouting(unittest.TestCase):
    def test_no_slot_tool_rule_hit_executes_zero_llm(self):
        backend = Backend("ping")
        engine = Engine(taxonomy(), recognizer=backend)
        result = engine.recognize("打卡")
        self.assertEqual(result.action, Action.EXECUTE)
        self.assertEqual(result.intent, "ping")
        self.assertEqual(backend.calls, [])

    def test_slotted_tool_rule_hit_must_call_llm(self):
        backend = Backend("book", {"destination": "深圳"})
        engine = Engine(taxonomy(), recognizer=backend)
        result = engine.recognize("订票去深圳")
        self.assertEqual(len(backend.calls), 1)
        self.assertIn("book", backend.restricts[0])
        self.assertEqual(result.action, Action.EXECUTE)
        self.assertEqual(result.intent, "book")
        self.assertEqual(result.slots.get("destination"), "深圳")
        self.assertIn("rule nominate", trace_text(result))
        # Nomination evidence + margin for replay attribution.
        self.assertIn("evidence=", trace_text(result))
        self.assertIn("margin=", trace_text(result))

    def test_strong_format_slot_tool_also_goes_to_llm(self):
        # Li did not carve out strong-format slots: any parameter
        # means the LLM decides + extracts.
        backend = Backend("pay", {"amount": 500})
        engine = Engine(taxonomy(), recognizer=backend)
        result = engine.recognize("转账500元")
        self.assertEqual(len(backend.calls), 1)
        self.assertIn("pay", backend.restricts[0])
        # High risk: LLM extraction still lands in confirm.
        self.assertEqual(result.action, Action.CONFIRM)
        self.assertEqual(result.intent, "pay")

    def test_llm_may_choose_other_tool_over_rule_nominee(self):
        backend = Backend("weather", {"city": "深圳"})
        engine = Engine(taxonomy(), recognizer=backend)
        result = engine.recognize("订票去深圳")
        self.assertEqual(len(backend.calls), 1)
        self.assertIn("book", backend.restricts[0])
        self.assertIn("weather", backend.restricts[0])
        self.assertEqual(result.intent, "weather")
        self.assertEqual(result.action, Action.EXECUTE)
        self.assertEqual(result.slots.get("city"), "深圳")

    def test_rule_nominee_guaranteed_seat_when_topk_full(self):
        backend = Backend("book", {"destination": "深圳"})
        coarse = FakeCoarse([("weather", 0.6), ("ping", 0.5)])
        engine = Engine(taxonomy(), recognizer=backend,
                        coarse_retriever=coarse,
                        retrieval_min_tools=1,
                        max_stage_candidates=2)
        result = engine.recognize("订票去深圳")
        self.assertEqual(len(backend.calls), 1)
        self.assertIn("book", backend.restricts[0])
        self.assertLessEqual(len(backend.restricts[0]), 2)
        self.assertEqual(result.intent, "book")

    def test_coarse_direct_hit_slotted_tool_demoted_to_llm(self):
        backend = Backend("book", {"destination": "深圳"})
        coarse = FakeCoarse([("book", 0.99)], decision=DIRECT_HIT)
        engine = Engine(taxonomy(), recognizer=backend,
                        coarse_retriever=coarse,
                        retrieval_min_tools=1)
        result = engine.recognize("订票去深圳")
        self.assertEqual(len(backend.calls), 1)
        self.assertIn("book", backend.restricts[0])
        self.assertEqual(result.action, Action.EXECUTE)

    def test_coarse_direct_hit_no_slot_tool_still_direct(self):
        backend = Backend("ping")
        coarse = FakeCoarse([("ping", 0.99)], decision=DIRECT_HIT)
        engine = Engine(taxonomy(), recognizer=backend,
                        coarse_retriever=coarse,
                        retrieval_min_tools=1)
        result = engine.recognize("打卡")
        self.assertEqual(backend.calls, [])
        self.assertEqual(result.action, Action.EXECUTE)
        self.assertEqual(result.intent, "ping")

    def test_no_backend_semantic_rule_fill_clarifies_not_executes(self):
        engine = Engine(taxonomy())  # no recognizer configured
        result = engine.recognize("订票去深圳")
        # Real degrade: the rule-bound semantic value is a
        # nomination for the user to confirm, not an execution.
        self.assertEqual(result.action, Action.CLARIFY)
        self.assertEqual(result.intent, "book")
        self.assertEqual(result.slots.get("destination"), "深圳")
        self.assertIn("no-backend", trace_text(result))

    def test_no_backend_strong_format_tool_still_executes(self):
        engine = Engine(taxonomy())
        result = engine.recognize("定闹钟7点")
        self.assertEqual(result.action, Action.EXECUTE)
        self.assertEqual(result.intent, "alarm")
        self.assertIn("time", result.slots)

    def test_no_backend_missing_slot_clarifies(self):
        engine = Engine(taxonomy())
        result = engine.recognize("订票")
        self.assertEqual(result.action, Action.CLARIFY)
        self.assertIn("destination", result.missing_slots)

    def test_confirm_and_cancel_turns_stay_deterministic(self):
        backend = Backend("pay", {"amount": 500})
        engine = Engine(taxonomy(), recognizer=backend)
        first = engine.recognize("转账500元")
        self.assertEqual(first.action, Action.CONFIRM)
        calls_after_first = len(backend.calls)
        confirmed = engine.recognize("确认", state=first.next_state)
        self.assertEqual(confirmed.action, Action.EXECUTE)
        self.assertEqual(confirmed.intent, "pay")
        self.assertEqual(len(backend.calls), calls_after_first)

        backend2 = Backend("pay", {"amount": 500})
        engine2 = Engine(taxonomy(), recognizer=backend2)
        first2 = engine2.recognize("转账500元")
        cancelled = engine2.recognize("取消", state=first2.next_state)
        self.assertNotEqual(cancelled.action, Action.EXECUTE)
        self.assertEqual(len(backend2.calls), 1)


    def test_async_slotted_rule_hit_also_goes_to_llm(self):
        import asyncio
        backend = Backend("book", {"destination": "深圳"})
        engine = Engine(taxonomy(), recognizer=backend)
        result = asyncio.run(engine.recognize_async("订票去深圳"))
        self.assertEqual(len(backend.calls), 1)
        self.assertIn("book", backend.restricts[0])
        self.assertEqual(result.action, Action.EXECUTE)


if __name__ == "__main__":
    unittest.main()


class OptionalSlotsDoNotForceLlm(unittest.TestCase):
    """Li 2026-12-25: optional slots have tool-layer defaults;
    an all-optional tool counts as needing no parameters."""

    def test_all_optional_direct_zero_llm(self):
        tax = Taxonomy([
            IntentSpec(name="news", display_name="看新闻",
                       description="查看新闻", examples=["看新闻"],
                       keywords=["看新闻"], rule_fast_path="full",
                       slots=[SlotSpec("topic", display_name="主题",
                                       required=False, free_text=True)]),
            IntentSpec(name="book", display_name="订票",
                       description="预订行程", examples=["订票"],
                       keywords=["订票"], rule_fast_path="full",
                       slots=[SlotSpec("destination", required=True,
                                       free_text=True)]),
        ])
        backend = Backend("book", {"destination": "深圳"})
        engine = Engine(tax, recognizer=backend)
        result = engine.recognize("看新闻")
        self.assertEqual(result.action, Action.EXECUTE)
        self.assertEqual(result.intent, "news")
        self.assertEqual(backend.calls, [])


class SufficiencyContract(unittest.TestCase):
    def _tax(self):
        return Taxonomy([
            IntentSpec(name="create_reminder", display_name="创建提醒",
                       description="创建提醒", examples=["提醒我开会"],
                       keywords=["提醒", "开会"], rule_fast_path="full",
                       slots=[
                           SlotSpec("content", display_name="内容",
                                    required=True, free_text=True,
                                    requires_any_of=["time", "location"]),
                           SlotSpec("time", display_name="时间",
                                    type="datetime"),
                           SlotSpec("location", display_name="地点",
                                    free_text=True)]),
            IntentSpec(name="ping", display_name="打卡",
                       description="打卡", examples=["打卡"],
                       keywords=["打卡"], rule_fast_path="full")])

    def test_content_without_companion_clarifies(self):
        backend = Backend("create_reminder", {"content": "项目评审"})
        engine = Engine(self._tax(), recognizer=backend)
        r = engine.recognize("提醒我项目评审")
        self.assertEqual(r.action, Action.CLARIFY)

    def test_content_with_companion_executes(self):
        backend = Backend("create_reminder",
                          {"content": "项目评审", "location": "会议室"})
        engine = Engine(self._tax(), recognizer=backend)
        r = engine.recognize("提醒我项目评审在会议室")
        self.assertEqual(r.action, Action.EXECUTE)

    def test_thin_trigger_value_clarifies(self):
        from intentkit.slots import missing_required
        spec = self._tax().get("create_reminder")
        self.assertIn("content", missing_required(
            spec, {"content": "开会", "location": "会议室"}))
