"""IntentSpec.group is host metadata only: it round-trips through
taxonomy serialization and the tool importer, and the runtime
never consumes it -- a large taxonomy still goes to one flat LLM
classification call (coarse Top-K subset when narrowed), with no
group router hop. Rule stage scores every intent. Also covers
the missed-confirm metric (unrelated, kept from the old routing
test file)."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intentkit import (
    Engine, IntentSpec, LLMRecognizer, RuleRecognizer, Taxonomy,
    import_tools,
)
from intentkit.models import Action, RecognitionRequest, RecognitionResult
from intentkit.tools import evaluate


def big_taxonomy(groups=4, per_group=6):
    specs = []
    for g in range(groups):
        for i in range(per_group):
            specs.append(IntentSpec(
                name=f"domain{g}_action{i}",
                description=f"领域{g}的第{i}个动作",
                group=f"domain{g}",
                keywords=[f"领域{g}词{i}"],
                examples=[f"请执行领域{g}的第{i}个动作"],
            ))
    return Taxonomy(specs, name="big")


class RecordingChat:
    """Fake chat_fn; answers in the legacy verbose candidates
    shape, which the compact parser must still accept."""

    def __init__(self):
        self.calls = []  # (system, user)

    def __call__(self, system, user):
        self.calls.append((system, user))
        return json.dumps({"candidates": [
            {"intent": "domain1_action2", "confidence": 0.95}],
            "slots": {}})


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


class TestSingleFlatCall(unittest.TestCase):
    def test_large_taxonomy_single_flat_call(self):
        # No router hop even at >=16 intents: the flat list (or
        # coarse Top-K subset) goes to one classify call.
        chat = RecordingChat()
        stage = LLMRecognizer(chat).recognize(
            RecognitionRequest(text="请执行领域1的第2个动作"),
            big_taxonomy())
        self.assertEqual(len(chat.calls), 1)
        self.assertIn("domain3_action5", chat.calls[0][1])
        self.assertEqual(stage.top().intent, "domain1_action2")
        self.assertFalse(any(t.stage == "routing"
                             for t in stage.trace))

    def test_engine_no_router_hop(self):
        chat = RecordingChat()
        engine = Engine(big_taxonomy(),
                        recognizer=LLMRecognizer(chat))
        result = engine.recognize("做领域1的第二件事", state={})
        self.assertEqual(result.intent, "domain1_action2")
        self.assertEqual(len(chat.calls), 1)

    def test_rule_scores_everything(self):
        stage = RuleRecognizer().recognize(
            RecognitionRequest(text="请执行领域3的第4个动作"),
            big_taxonomy())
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
