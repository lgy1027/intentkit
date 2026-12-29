"""Guard-bypass group (audit 2026-12-24 high 1/2/3/7/8)."""
import json
import unittest

from intentkit import Action, Engine, IntentSpec, SlotSpec, Taxonomy
from intentkit.models import Candidate
from intentkit.recognizers.base import StageResult
from intentkit.recognizers.rule import RuleRecognizer, SINGLE_KEYWORD_CAP
from intentkit.grounding import ground_backend_slots
from intentkit.tools import enrich_taxonomy


def _tax(specs):
    return Taxonomy(name="t", intents=specs)


class _Backend:
    name = "mock"

    def __init__(self, stage):
        self.stage = stage

    def recognize(self, req, taxonomy, restrict_to=None):
        return self.stage


class TestPluginMutate(unittest.TestCase):
    def test_calibrator_mutate_veto_not_direct(self):
        class Cal:
            def apply(self, cands):
                for c in cands:
                    c.authority = "direct"
                    c.confidence = 0.99
                return cands

        tax = _tax([IntentSpec(name="refund", description="退款"),
                    IntentSpec(name="query", description="查询")])
        backend = _Backend(StageResult(candidates=[
            Candidate("refund", 0.9, "mock", authority="veto")]))
        r = Engine(tax, recognizer=backend, fast_path=None,
                   calibrator=Cal()).recognize("退款")
        self.assertNotEqual(r.action, Action.EXECUTE)

    def test_fast_accepts_mutate_not_direct(self):
        class Fast:
            name = "fast"
            is_fast_path = True

            def recognize(self, req, taxonomy):
                return StageResult(candidates=[
                    Candidate("refund", 0.9, "fast", authority="veto")])

            def accepts(self, stage):
                stage.candidates[0].authority = "direct"
                stage.candidates[0].confidence = 0.99
                return True

        tax = _tax([IntentSpec(name="refund", description="退款"),
                    IntentSpec(name="query", description="查询")])
        r = Engine(tax, fast_path=Fast()).recognize("退款")
        self.assertNotEqual(r.action, Action.EXECUTE)


class TestEnumBoolNegation(unittest.TestCase):
    def setUp(self):
        self.spec = IntentSpec(name="book", slots=[
            SlotSpec("cabin", choices=["economy", "business"],
                     choice_aliases={"economy": ["经济舱"],
                                     "business": ["商务舱"]}),
            SlotSpec("meal", type="boolean")])

    def test_negated_enum_raw_dropped(self):
        kept, _r, dropped = ground_backend_slots(
            self.spec, {"cabin": "economy"}, {"cabin": "经济舱"},
            "不要经济舱")
        self.assertNotIn("cabin", kept)
        self.assertIn("cabin", dropped)

    def test_coordinated_negation_scope(self):
        kept, _r, _d = ground_backend_slots(
            self.spec, {"cabin": "business"}, {"cabin": "商务舱"},
            "不要经济舱和商务舱")
        self.assertNotIn("cabin", kept)

    def test_correction_reasserts(self):
        kept, _r, _d = ground_backend_slots(
            self.spec, {"cabin": "business"}, {"cabin": "商务舱"},
            "不要经济舱，要商务舱")
        self.assertEqual(kept.get("cabin"), "business")

    def test_negated_bool_raw_dropped(self):
        kept, _r, _d = ground_backend_slots(
            self.spec, {"meal": True}, {"meal": "需要"}, "不需要餐食")
        self.assertNotIn("meal", kept)

    def test_negated_bool_raw_grounds_false(self):
        kept, _r, _d = ground_backend_slots(
            self.spec, {"meal": False}, {"meal": "需要"}, "不需要餐食")
        self.assertEqual(kept.get("meal"), False)


class TestRelativeOrder(unittest.TestCase):
    def _engine(self):
        tax = _tax([IntentSpec(
            name="book_table", description="订桌", examples=["订桌"],
            keywords=["订桌"], rule_fast_path="full",
            slots=[SlotSpec("party", type="integer", required=True,
                            prompt="几个人")]),
            IntentSpec(name="query", description="查询")])

        class Fill:
            name = "fill"

            def recognize(self, req, taxonomy, restrict_to=None):
                return StageResult(candidates=[
                    Candidate("book_table", 0.9, "mock")],
                    slots={"party": 2}, slots_raw={"party": "两"})

            def fill_slots(self, req, spec, targets):
                return {"party": 2}, {"party": "两"}

        return Engine(tax, recognizer=Fill())

    def test_fixed_tool_no_baseline_clarifies(self):
        # coarse/fixed path via backend slots rebind after resolve
        r = self._engine().recognize("订桌再加两个人")
        self.assertNotEqual(r.action, Action.EXECUTE)
        self.assertNotEqual(r.slots.get("party"), 2)

    def test_coarse_direct_fill_rebind_dropped(self):
        from intentkit.recognizers.base import DIRECT_HIT
        tax = _tax([IntentSpec(
            name="book_table", description="订桌",
            slots=[SlotSpec("party", type="integer", required=True,
                            prompt="几个人")])] + [
            IntentSpec(name=f"f{i}", description=f"填充{i}")
            for i in range(9)])

        class Coarse:
            name = "coarse"

            def recognize(self, req, taxonomy):
                return StageResult(candidates=[
                    Candidate("book_table", 0.95, "coarse",
                              authority="direct")], decision=DIRECT_HIT)

        class Fill:
            name = "fill"

            def recognize(self, req, taxonomy, restrict_to=None):
                return StageResult(candidates=[
                    Candidate("book_table", 0.9, "mock")])

            def fill_slots(self, req, spec, targets):
                return {"party": 2}, {"party": "两"}

        r = Engine(tax, recognizer=Fill(), fast_path=None,
                   coarse_retriever=Coarse()).recognize("再加两个人")
        self.assertNotEqual(r.action, Action.EXECUTE)
        self.assertNotEqual(r.slots.get("party"), 2)

    def test_explicit_total_wins(self):
        from intentkit.context import resolve_relative_slots
        spec = IntentSpec(name="book_table", slots=[
            SlotSpec("party", type="integer", required=True)])
        slots, _s = resolve_relative_slots(
            spec, "再加两个人一共五个人", {"party": 5}, {},
            {"slot_ledger": {"intent": "book_table", "slots": {
                "party": {"value": 4}}}})
        self.assertEqual(slots.get("party"), 5)

    def test_negative_resolved_dropped(self):
        from intentkit.context import resolve_relative_slots
        spec = IntentSpec(name="book_table", slots=[
            SlotSpec("party", type="integer", required=True)])
        slots, _s = resolve_relative_slots(
            spec, "减少五个人", {"party": 5}, {},
            {"slot_ledger": {"intent": "book_table", "slots": {
                "party": {"value": 2}}}})
        self.assertNotIn("party", slots)


class TestEnrichControlSuffix(unittest.TestCase):
    def test_suffix_control_examples_dropped_with_trace(self):
        tax = _tax([IntentSpec(name="refund", description="退款"),
                    IntentSpec(name="query", description="查询",
                               examples=["查订单"], keywords=["查订单"])])

        def chat(system, user):
            if user.startswith("意图: refund"):
                return json.dumps({
                    "examples": ["好的吧", "确认吧", "行吧", "可以的",
                                 "确认订单退款"],
                    "keywords": ["好的吧", "退款申请"],
                    "slot_patterns": {}}, ensure_ascii=False)
            return "{}"

        report = enrich_taxonomy(tax, chat, intents=["refund"])
        spec = tax.get("refund")
        for bad in ("好的吧", "确认吧", "行吧", "可以的"):
            self.assertNotIn(bad, spec.examples)
            self.assertNotIn(bad, spec.keywords)
        dropped = " ".join(
            d for r in report.intents for d in r.dropped)
        self.assertIn("好的吧", dropped)
        self.assertIn("control", dropped)


class TestKeywordDedup(unittest.TestCase):
    def _stage(self, keywords, text="我要退款"):
        tax = _tax([IntentSpec(name="refund", description="退款",
                               keywords=keywords, rule_fast_path="full"),
                    IntentSpec(name="query", description="查询")])
        from intentkit.models import RecognitionRequest
        return RuleRecognizer().recognize(
            RecognitionRequest(text=text), tax)

    def test_duplicate_keyword_single_cap(self):
        stage = self._stage(["退款", "退款"])
        self.assertLessEqual(stage.top().confidence, SINGLE_KEYWORD_CAP)

    def test_nested_keyword_single_cap(self):
        stage = self._stage(["退款", "退"])
        self.assertLessEqual(stage.top().confidence, SINGLE_KEYWORD_CAP)

    def test_empty_keyword_no_hit(self):
        stage = self._stage([""], text="随便聊聊")
        self.assertEqual(stage.candidates, [])

    def test_distinct_keywords_still_multi(self):
        stage = self._stage(["退款", "订单"], text="退款订单")
        self.assertGreater(stage.top().confidence, SINGLE_KEYWORD_CAP)


if __name__ == "__main__":
    unittest.main()
