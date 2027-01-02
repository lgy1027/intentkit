"""Codex review 2026-12-25: 9 reproducible findings, regressions."""
import unittest

from intentkit import Action, Engine, IntentSpec, SlotSpec, Taxonomy
from intentkit.models import Candidate
from intentkit.recognizers.base import StageResult
from intentkit.snapshot import thaw_taxonomy
from intentkit.state import schema_hash


def reminder_tax():
    return Taxonomy([
        IntentSpec(name="create_reminder", display_name="创建提醒",
                   description="创建提醒", examples=["提醒我开会"],
                   keywords=["提醒", "开会"], rule_fast_path="full",
                   slots=[
                       SlotSpec("content", required=True, free_text=True,
                                requires_any_of=["time", "location"]),
                       SlotSpec("time", type="datetime"),
                       SlotSpec("location", free_text=True)]),
        IntentSpec(name="ping", display_name="打卡", description="打卡",
                   examples=["打卡"], keywords=["打卡"],
                   rule_fast_path="full")])


class Backend:
    name = "fake"
    def __init__(self, intent, slots=None):
        self.intent, self.slots, self.calls = intent, slots or {}, []
    def recognize(self, request, taxonomy, restrict_to=None):
        self.calls.append(request.text)
        return StageResult(
            candidates=[Candidate(self.intent, 0.95, self.name)],
            slots=dict(self.slots),
            slots_raw={k: str(v) for k, v in self.slots.items()})


class TestCodexFixes(unittest.TestCase):
    def test_thaw_keeps_requires_any_of_and_hash(self):
        tax = reminder_tax()
        thawed = thaw_taxonomy(tax)
        slot = thawed.get("create_reminder").slots[0]
        self.assertEqual(slot.requires_any_of, ["time", "location"])
        self.assertEqual(schema_hash(tax), schema_hash(thawed))

    def test_reload_keeps_sufficiency(self):
        backend = Backend("create_reminder", {"content": "项目评审"})
        engine = Engine(reminder_tax(), recognizer=backend)
        engine.reload(feedback_examples={})
        r = engine.recognize("提醒我项目评审")
        self.assertEqual(r.action, Action.CLARIFY)

    def test_alias_change_changes_hash(self):
        def tax(code):
            return Taxonomy([IntentSpec(
                name="pick", description="选", risk="high",
                slots=[SlotSpec("color", required=True, type="enum",
                                choices=["a", "b"],
                                choice_aliases={code: ["红色"]})])])
        self.assertNotEqual(schema_hash(tax("a")), schema_hash(tax("b")))

    def test_thin_value_refill_continues(self):
        backend = Backend("create_reminder",
                          {"content": "开会", "location": "会议室"})
        engine = Engine(reminder_tax(), recognizer=backend)
        r1 = engine.recognize("提醒我在会议室开会")
        self.assertEqual(r1.action, Action.CLARIFY)
        self.assertNotIn("content", r1.slots)
        r2 = engine.recognize("部门周会", state=r1.next_state)
        self.assertEqual(r2.action, Action.EXECUTE)
        self.assertEqual(r2.slots.get("content"), "部门周会")

    def test_optional_semantic_residual_goes_llm(self):
        tax = Taxonomy([
            IntentSpec(name="news", display_name="看新闻",
                       description="新闻", examples=["看新闻"],
                       keywords=["新闻"], rule_fast_path="full",
                       slots=[SlotSpec("topic", free_text=True)]),
            IntentSpec(name="ping", description="打卡",
                       examples=["打卡"], keywords=["打卡"],
                       rule_fast_path="full")])
        backend = Backend("news", {"topic": "科技"})
        engine = Engine(tax, recognizer=backend)
        r = engine.recognize("看科技新闻")
        self.assertEqual(backend.calls, ["看科技新闻"])
        self.assertEqual(r.slots.get("topic"), "科技")

    def test_illegal_default_not_filled(self):
        from intentkit.slots import validate_slots
        spec = IntentSpec(name="x", description="x", slots=[
            SlotSpec("count", type="integer", minimum=1, default=0,
                     allow_default=True)])
        self.assertEqual(validate_slots(spec, {}), {})

    def test_requires_any_of_validation(self):
        with self.assertRaises(ValueError):
            Taxonomy([IntentSpec(name="x", description="x", slots=[
                SlotSpec("a", requires_any_of=["nope"])])])


class TestSecondReview(unittest.TestCase):
    def test_new_intent_protection_persists(self):
        backend = Backend("ping")
        engine = Engine(reminder_tax(), recognizer=backend)
        tax2 = reminder_tax()
        tax2.register(IntentSpec(name="new_tool", description="新工具",
                                 examples=["新工具"], keywords=["新工具"],
                                 rule_fast_path="full"))
        snap = engine.reload(taxonomy=tax2)
        self.assertIn("new_tool", snap.new_intents)
        snap = engine.reload(feedback_examples={})
        self.assertIn("new_tool", snap.new_intents)
        snap = engine.reload(feedback_examples={},
                             calibrated_intents=["new_tool"])
        self.assertNotIn("new_tool", snap.new_intents)

    def test_optional_example_carrying_param_goes_llm(self):
        tax = Taxonomy([
            IntentSpec(name="news", description="新闻",
                       examples=["看新闻", "看科技新闻"],
                       keywords=["新闻"], rule_fast_path="full",
                       slots=[SlotSpec("topic", free_text=True)]),
            IntentSpec(name="ping", description="打卡",
                       examples=["打卡"], keywords=["打卡"],
                       rule_fast_path="full")])
        backend = Backend("news", {"topic": "科技"})
        engine = Engine(tax, recognizer=backend)
        r = engine.recognize("看科技新闻")
        self.assertEqual(backend.calls, ["看科技新闻"])
        self.assertEqual(r.slots.get("topic"), "科技")

    def test_default_type_rejected(self):
        with self.assertRaises(ValueError):
            Taxonomy([IntentSpec(name="x", description="x", slots=[
                SlotSpec("count", type="integer", default="oops",
                         allow_default=True)])])

    def test_thaw_metadata_lossless(self):
        tax = Taxonomy([IntentSpec(
            name="x", description="x",
            metadata={"imported_from_tool": "foo", "tags": []})])
        thawed = thaw_taxonomy(tax)
        self.assertEqual(thawed.get("x").metadata,
                         {"imported_from_tool": "foo", "tags": []})
