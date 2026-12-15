"""v0.4.1 closing patch: pending swallow + span masking.

Cases are minimal reproductions of Gemini blind-test failures
(examples/blind/gemini-park): strong-cancel swallowed as a slot
value, plate/ticket digits sliced into numeric slots, unit
mismatch (8个人 -> duration), label segments as values.
"""
import unittest

from intentkit import Engine, IntentSpec, SlotSpec, Taxonomy
from intentkit.importer import import_tools
from intentkit.slots import extract_slots, ground_backend_slots


def park_engine():
    tax = Taxonomy([
        IntentSpec(
            name="register_visitor", description="访客登记",
            examples=["登记访客"], keywords=["访客", "登记"],
            slots=[
                SlotSpec("visitor_name", required=True, free_text=True),
                SlotSpec("visitor_phone", required=True,
                         pattern=r"1[3-9]\d{9}"),
                SlotSpec("visit_date", required=True, free_text=True),
                SlotSpec("host_employee", required=True, free_text=True),
            ]),
        IntentSpec(
            name="cancel_visitor_pass", description="取消访客预约",
            examples=["取消访客"], keywords=["取消访客", "别登记"],
            slots=[SlotSpec("visitor_name", required=True,
                            free_text=True)]),
        IntentSpec(
            name="apply_monthly_parking", description="办停车月卡",
            examples=["办月卡"], keywords=["月卡"],
            slots=[
                SlotSpec("plate_number", required=True, free_text=True),
                SlotSpec("duration_months", type="integer"),
            ]),
        IntentSpec(
            name="rate_repair_service", description="报修评价",
            examples=["给好评"], keywords=["好评", "评价"],
            slots=[
                SlotSpec("ticket_id", required=True, free_text=True),
                SlotSpec("score", type="integer", required=True),
            ]),
        IntentSpec(
            name="query_meeting_rooms", description="查会议室",
            examples=["查会议室"], keywords=["会议室"],
            slots=[
                SlotSpec("capacity", type="integer"),
                SlotSpec("duration_minutes", type="integer"),
            ]),
    ])
    return Engine(tax)


class TestSpanMasking(unittest.TestCase):
    def test_plate_digits_not_duration(self):
        spec = park_engine().taxonomy.get("apply_monthly_parking")
        slots = extract_slots(spec, "办个月卡，沪A12345")
        self.assertNotEqual(slots.get("duration_months"), 12345)

    def test_ticket_digits_not_score(self):
        spec = park_engine().taxonomy.get("rate_repair_service")
        slots = extract_slots(spec, "工单WO9900，打5分")
        self.assertEqual(slots.get("score"), 5)

    def test_unit_affinity_people_not_duration(self):
        spec = park_engine().taxonomy.get("query_meeting_rooms")
        slots = extract_slots(spec, "订个8个人的会议室")
        self.assertEqual(slots.get("capacity"), 8)
        self.assertNotIn("duration_minutes", slots)

    def test_backend_sliced_value_dropped(self):
        spec = park_engine().taxonomy.get("rate_repair_service")
        kept, _raw, dropped = ground_backend_slots(
            spec, {"score": 9900, "ticket_id": "工单WO"}, {},
            "工单WO9900，打5分")
        self.assertNotIn("score", kept)
        self.assertIn("score", dropped)

    def test_schema_constraints_import_and_filter(self):
        tax = import_tools([{
            "name": "rate", "description": "评分",
            "parameters": {"type": "object", "properties": {
                "score": {"type": "integer", "minimum": 1,
                          "maximum": 5},
                "code": {"type": "string",
                         "pattern": "^[A-Z]{2}\\d{4}$"},
            }, "required": ["score"]}}])
        spec = tax.get("rate")
        from intentkit.slots import validate_slots
        self.assertEqual(validate_slots(spec, {"score": 9900}), {})
        self.assertEqual(validate_slots(spec, {"score": 5}),
                         {"score": 5})
        self.assertEqual(validate_slots(spec, {"code": "abc"}), {})
        self.assertEqual(validate_slots(spec, {"code": "AB1234"}),
                         {"code": "AB1234"})


class TestPendingSwallow(unittest.TestCase):
    def test_strong_cancel_not_swallowed(self):
        engine = park_engine()
        r1 = engine.recognize("明天有客户来访，帮我登记一下")
        self.assertEqual(r1.action.value, "clarify")
        r2 = engine.recognize(
            "叫王强，手机13800138000，找我的", state=r1.next_state)
        # Label segment 手机 must not become host_employee.
        self.assertNotEqual(r2.slots.get("host_employee"), "手机")
        self.assertNotEqual(r2.slots.get("visitor_name"), "叫王强")
        r3 = engine.recognize(
            "算了别登记了，他改期了", state=r2.next_state)
        self.assertNotEqual(
            (r3.intent, r3.action.value),
            ("register_visitor", "execute"))

    def test_execute_clears_pending(self):
        engine = park_engine()
        r1 = engine.recognize("工单WO9900，打5分")
        if r1.action.value == "execute":
            ctx = r1.next_state.get("context") or {}
            for key in ("active_intent", "pending_confirm",
                        "pending_clarify", "clarify_candidates"):
                self.assertNotIn(key, ctx)


if __name__ == "__main__":
    unittest.main()
