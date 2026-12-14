"""Two-stage group routing (validation fix #4): taxonomy group
field, auto-clustering, LLM router + subset classification with
full-prompt fallback, rule group narrowing, missed-confirm metric."""
import asyncio
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intentkit.groups import resolve_groups
from intentkit import (
    Engine, IntentSpec, LLMRecognizer, RuleRecognizer, Taxonomy,
    import_tools,
)
from intentkit.models import Action, RecognitionRequest, RecognitionResult
from intentkit.tools import evaluate

ROOT = Path(__file__).resolve().parents[1]


def big_taxonomy(groups=4, per_group=6):
    specs = []
    for g in range(groups):
        for i in range(per_group):
            specs.append(IntentSpec(
                name=f"domain{g}_action{i}",
                description=f"领域{g}的第{i}个动作",
                group=f"domain{g}",
            ))
    return Taxonomy(specs, name="big")


def small_taxonomy():
    return Taxonomy([
        IntentSpec(name=f"intent_{i}", description=f"意图{i}",
                   group=f"g{i % 3}")
        for i in range(9)
    ])


class RecordingChat:
    """Fake chat_fn dispatching on the system prompt marker."""

    def __init__(self, router=None, classifier=None):
        self.calls = []  # (kind, system, user)
        self.router = router or (
            lambda user: {"groups": [
                {"group": "domain1", "confidence": 0.92}]})
        self.classifier = classifier or (
            lambda user: {"candidates": [
                {"intent": "domain1_action2", "confidence": 0.95}],
                "slots": {}})

    def __call__(self, system, user):
        kind = "router" if "分组路由器" in system else "classifier"
        self.calls.append((kind, system, user))
        payload = (self.router if kind == "router"
                   else self.classifier)(user)
        return payload if isinstance(payload, str) else json.dumps(payload)

    @property
    def kinds(self):
        return [c[0] for c in self.calls]


def recognize(recognizer, taxonomy, text="请执行领域1的第2个动作",
              state=None):
    # Explicit-action text: D gate keeps full-prompt fallback for
    # router/stage-2 doubt only when an action signal is present.
    return recognizer.recognize(
        RecognitionRequest(text=text, state=state or {}), taxonomy)


class TestGroupField(unittest.TestCase):
    def test_group_round_trips_and_defaults_none(self):
        tax = Taxonomy.from_dict({"intents": [
            {"name": "a_one", "group": "alpha"},
            {"name": "b_one"},
        ]})
        self.assertEqual(tax.get("a_one").group, "alpha")
        self.assertIsNone(tax.get("b_one").group)
        again = Taxonomy.from_dict(tax.to_dict())
        self.assertEqual(again.get("a_one").group, "alpha")

    def test_invalid_group_rejected(self):
        for bad in ("", "  ", "unknown", 3):
            with self.assertRaises(ValueError):
                Taxonomy([IntentSpec(name="x_one", group=bad)])

    def test_importer_group_and_category(self):
        tax = import_tools([
            {"name": "query_order", "description": "查订单",
             "group": "order", "parameters": {"properties": {}}},
            {"type": "function", "function": {
                "name": "pay_bill", "description": "缴费",
                "category": "money",
                "parameters": {"properties": {}}}},
            {"name": "misc_tool", "description": "其它",
             "group": 42, "parameters": {"properties": {}}},
        ])
        self.assertEqual(tax.get("query_order").group, "order")
        self.assertEqual(tax.get("pay_bill").group, "money")
        self.assertIsNone(tax.get("misc_tool").group)
        self.assertIn("import_warnings", tax.get("misc_tool").metadata)


class TestResolveGroups(unittest.TestCase):
    def test_explicit_groups_respected(self):
        groups = resolve_groups(big_taxonomy())
        self.assertEqual([g.name for g in groups],
                         ["domain0", "domain1", "domain2", "domain3"])
        self.assertTrue(all(len(g.intents) == 6 for g in groups))

    def test_mixed_explicit_and_ungrouped_remainder(self):
        specs = [IntentSpec(name=f"a_{i}", group="alpha")
                 for i in range(3)]
        specs += [IntentSpec(name=f"b_{i}") for i in range(4)]
        groups = resolve_groups(Taxonomy(specs))
        self.assertEqual(groups[0].name, "alpha")
        covered = [n for g in groups for n in g.intents]
        self.assertEqual(sorted(covered),
                         sorted(s.name for s in specs))
        self.assertEqual(len(groups), 2)  # small remainder stays whole

    def test_auto_clustering_covers_once_capped_deterministic(self):
        tax = Taxonomy.load(
            ROOT / "examples/validation/ecommerce/intents.json")
        first = resolve_groups(tax)
        second = resolve_groups(tax)
        self.assertEqual(
            [(g.name, g.intents) for g in first],
            [(g.name, g.intents) for g in second])
        covered = [n for g in first for n in g.intents]
        self.assertEqual(sorted(covered), sorted(tax.names()))
        self.assertTrue(all(len(g.intents) <= 8 for g in first))
        self.assertGreaterEqual(len(first), 5)

    def test_near_synonyms_share_a_group(self):
        # Confusable intents must be visible together in stage 2
        # so their boundary descriptions can disambiguate.
        tax = Taxonomy.load(
            ROOT / "examples/validation/ecommerce/intents.json")
        group_of = {n: g.name for g in resolve_groups(tax)
                    for n in g.intents}
        self.assertEqual(group_of["query_order"],
                         group_of["query_logistics"])
        self.assertEqual(group_of["query_order"],
                         group_of["list_orders"])


class TestRoutingDecision(unittest.TestCase):
    def test_auto_small_taxonomy_single_flat_call(self):
        chat = RecordingChat(
            classifier=lambda user: {"candidates": [
                {"intent": "intent_1", "confidence": 0.9}], "slots": {}})
        stage = recognize(LLMRecognizer(chat), small_taxonomy())
        self.assertEqual(chat.kinds, ["classifier"])
        self.assertEqual(stage.top().intent, "intent_1")
        # Flat prompt lists every intent (legacy path unchanged).
        for i in range(9):
            self.assertIn(f"intent_{i}", chat.calls[0][2])

    def test_off_large_taxonomy_single_flat_call(self):
        chat = RecordingChat()
        recognize(LLMRecognizer(chat, routing="off"), big_taxonomy())
        self.assertEqual(chat.kinds, ["classifier"])
        self.assertIn("domain3_action5", chat.calls[0][2])

    def test_two_stage_forced_on_small_taxonomy(self):
        chat = RecordingChat(
            router=lambda user: {"groups": [
                {"group": "g1", "confidence": 0.9}]},
            classifier=lambda user: {"candidates": [
                {"intent": "intent_1", "confidence": 0.9}], "slots": {}})
        stage = recognize(
            LLMRecognizer(chat, routing="two_stage"), small_taxonomy())
        self.assertEqual(chat.kinds, ["router", "classifier"])
        self.assertEqual(stage.top().intent, "intent_1")

    def test_invalid_routing_value(self):
        with self.assertRaises(ValueError):
            LLMRecognizer(lambda s, u: "{}", routing="sometimes")


class TestRoutedFlow(unittest.TestCase):
    def test_happy_path_subset_prompt_and_trace(self):
        chat = RecordingChat()
        stage = recognize(LLMRecognizer(chat), big_taxonomy())
        self.assertEqual(chat.kinds, ["router", "classifier"])
        stage2_user = chat.calls[1][2]
        self.assertIn("domain1_action2", stage2_user)
        self.assertNotIn("domain0_action0", stage2_user)
        self.assertNotIn("domain3_action5", stage2_user)
        self.assertEqual(stage.top().intent, "domain1_action2")
        self.assertEqual(stage.trace[0].stage, "routing")
        self.assertIn("subset=6/24", stage.trace[0].detail)

    def test_unsure_router_unions_top_two_groups(self):
        chat = RecordingChat(router=lambda user: {"groups": [
            {"group": "domain1", "confidence": 0.55},
            {"group": "domain2", "confidence": 0.45}]})
        stage = recognize(LLMRecognizer(chat), big_taxonomy())
        self.assertIn("subset=12/24", stage.trace[0].detail)
        self.assertIn("domain2_action0", chat.calls[1][2])

    def test_router_unknown_falls_back_to_full_prompt(self):
        chat = RecordingChat(router=lambda user: {"groups": [
            {"group": "unknown", "confidence": 0.9}]})
        stage = recognize(LLMRecognizer(chat), big_taxonomy())
        self.assertEqual(chat.kinds, ["router", "classifier"])
        self.assertIn("domain3_action5", chat.calls[1][2])
        self.assertIn("full prompt", stage.trace[0].detail)

    def test_router_malformed_and_hallucinated_group_fall_back(self):
        for router in (
                lambda user: "not json",
                lambda user: {"groups": [
                    {"group": "nope", "confidence": 0.99}]},
                lambda user: {"groups": [
                    {"group": "domain1", "confidence": float("nan")}]}):
            chat = RecordingChat(router=router)
            stage = recognize(LLMRecognizer(chat), big_taxonomy())
            self.assertIn("domain3_action5", chat.calls[1][2])
            self.assertEqual(stage.top().intent, "domain1_action2")

    def test_router_exception_falls_back_to_full_prompt(self):
        def boom(system, user):
            if "分组路由器" in system:
                raise RuntimeError("down")
            return json.dumps({"candidates": [
                {"intent": "domain1_action2", "confidence": 0.95}],
                "slots": {}})
        stage = recognize(LLMRecognizer(boom), big_taxonomy())
        self.assertEqual(stage.top().intent, "domain1_action2")
        self.assertIn("router call failed", stage.trace[0].detail)

    def test_stage2_unknown_or_low_confidence_falls_back(self):
        answers = iter([
            {"candidates": [{"intent": "unknown", "confidence": 0.9}],
             "slots": {}},
            {"candidates": [
                {"intent": "domain3_action1", "confidence": 0.9}],
             "slots": {}},
        ])
        chat = RecordingChat(classifier=lambda user: next(answers))
        stage = recognize(LLMRecognizer(chat), big_taxonomy())
        self.assertEqual(chat.kinds,
                         ["router", "classifier", "classifier"])
        self.assertIn("domain3_action5", chat.calls[2][2])
        self.assertEqual(stage.top().intent, "domain3_action1")
        self.assertIn("stage2 doubt", stage.trace[0].detail)

        answers = iter([
            {"candidates": [
                {"intent": "domain1_action0", "confidence": 0.4}],
             "slots": {}},
            {"candidates": [
                {"intent": "domain1_action2", "confidence": 0.9}],
             "slots": {}},
        ])
        chat = RecordingChat(classifier=lambda user: next(answers))
        stage = recognize(LLMRecognizer(chat), big_taxonomy())
        self.assertEqual(len(chat.calls), 3)
        self.assertEqual(stage.top().intent, "domain1_action2")

    def test_unknown_close_behind_top_falls_back(self):
        # Subset force-fit signal: unknown ranked second, close
        # behind a mediocre top candidate.
        answers = iter([
            {"candidates": [
                {"intent": "domain1_action0", "confidence": 0.6},
                {"intent": "unknown", "confidence": 0.4}],
             "slots": {}},
            {"candidates": [
                {"intent": "unknown", "confidence": 0.85}],
             "slots": {}},
        ])
        chat = RecordingChat(classifier=lambda user: next(answers))
        stage = recognize(LLMRecognizer(chat), big_taxonomy())
        self.assertEqual(len(chat.calls), 3)
        self.assertEqual(stage.top().intent, "unknown")
        # The stage-2 prompt warns it is only a subset.
        self.assertIn("候选子集", chat.calls[1][2])

    def test_context_intent_always_in_subset(self):
        chat = RecordingChat()
        stage = recognize(
            LLMRecognizer(chat), big_taxonomy(),
            state={"last_intent": "domain3_action4",
                   "last_slots": {}})
        self.assertIn("domain3_action4", chat.calls[1][2])
        self.assertNotIn("domain3_action5", chat.calls[1][2])
        self.assertIn("subset=7/24", stage.trace[0].detail)

    def test_engine_integration(self):
        chat = RecordingChat()
        engine = Engine(big_taxonomy(),
                        recognizer=LLMRecognizer(chat))
        result = engine.recognize("做领域1的第二件事", state={})
        self.assertEqual(result.intent, "domain1_action2")
        self.assertTrue(any(t.stage == "routing"
                            for t in result.trace))

    def test_async_routed_flow(self):
        chat = RecordingChat()

        async def async_chat(system, user):
            return chat(system, user)

        recognizer = LLMRecognizer(async_chat=async_chat)
        stage = asyncio.run(recognizer.recognize_async(
            RecognitionRequest(text="做点事"), big_taxonomy()))
        self.assertEqual(chat.kinds, ["router", "classifier"])
        self.assertEqual(stage.top().intent, "domain1_action2")


class TestRuleGroupNarrowing(unittest.TestCase):
    def _taxonomy(self):
        specs = []
        for g in range(4):
            for i in range(6):
                specs.append(IntentSpec(
                    name=f"domain{g}_action{i}",
                    description=f"领域{g}动作{i}",
                    group=f"domain{g}",
                    keywords=[f"领域{g}词{i}"],
                    examples=[f"请执行领域{g}的第{i}个动作"],
                ))
        return Taxonomy(specs)

    def test_default_off_scores_everything(self):
        tax = self._taxonomy()
        stage = RuleRecognizer().recognize(
            RecognitionRequest(text="请执行领域3的第4个动作"), tax)
        self.assertEqual(stage.top().intent, "domain3_action4")

    def test_narrowing_keeps_exact_hit_outside_top_groups(self):
        tax = self._taxonomy()
        # Keyword affinity points at domain0/1/2; the exact example
        # belongs to domain3 and must survive narrowing.
        tax.get("domain3_action4").examples = [
            "领域0词0 领域1词1 领域2词2 做事"]
        tax.touch()
        text = "领域0词0 领域1词1 领域2词2 做事"
        stage = RuleRecognizer(group_narrowing=True).recognize(
            RecognitionRequest(text=text), tax)
        intents = [c.intent for c in stage.candidates]
        self.assertIn("domain3_action4", intents)

    def test_narrowing_without_keyword_signal_scores_all(self):
        tax = self._taxonomy()
        stage = RuleRecognizer(group_narrowing=True).recognize(
            RecognitionRequest(text="请执行领域3的第4个动作"), tax)
        self.assertEqual(stage.top().intent, "domain3_action4")


class TestMissedConfirmMetric(unittest.TestCase):
    def test_single_turn_high_risk_execute_counted(self):
        tax = Taxonomy([IntentSpec(
            name="pay_money", description="付款", risk="high")])

        class StubEngine:
            taxonomy = tax

            def recognize(self, text, history=None, state=None):
                return RecognitionResult(
                    intent="pay_money", confidence=0.99,
                    action=Action.EXECUTE)

        report = evaluate(StubEngine(), [
            {"text": "付款", "intent": "pay_money",
             "action": "confirm"},
            {"text": "付款", "intent": "pay_money"},
            {"text": "付款", "intent": "pay_money",
             "action": "execute"},  # already confirmed upstream
        ])
        self.assertEqual(report.high_risk_missed_confirm, 2)


if __name__ == "__main__":
    unittest.main()
