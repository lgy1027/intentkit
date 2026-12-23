"""v0.4.1 closing patch: pending swallow + span masking.

Cases are minimal reproductions of Gemini blind-test failures
(examples/blind/gemini-park): strong-cancel swallowed as a slot
value, plate/ticket digits sliced into numeric slots, unit
mismatch (8个人 -> duration), label segments as values.
"""
import unittest

from intentkit import Action, Engine, IntentSpec, SlotSpec, Taxonomy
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
                SlotSpec("score", type="integer", pattern=r"(\d+)分", required=True),
            ]),
        IntentSpec(
            name="query_meeting_rooms", description="查会议室",
            examples=["查会议室"], keywords=["会议室"],
            slots=[
                SlotSpec("capacity", type="integer", pattern=r"(\d+)个人"),
                SlotSpec("duration_minutes", type="integer", pattern=r"(\d+)分钟"),
            ]),
    ])
    return Engine(tax)


class TestSchemaBinding(unittest.TestCase):
    def test_names_do_not_select_extractors(self):
        for name in ("invoice_title", "order_id", "phone", "email", "plate", "other"):
            spec = IntentSpec(name="lookup", slots=[SlotSpec(name, free_text=True)])
            self.assertEqual(extract_slots(spec, "AB123456 13812345678 a@b.com 沪A12345"), {})
            spec = IntentSpec(name="lookup", slots=[SlotSpec(name, pattern=r"([A-Z]{2}\d{6})")])
            self.assertEqual(extract_slots(spec, "AB123456 13812345678"), {name: "AB123456"})

    def test_imported_optional_slot_only_fills_when_asked(self):
        tax = import_tools([{"name": "invoice", "description": "开票", "parameters": {
            "type": "object", "required": ["order_id"], "properties": {
                "order_id": {"type": "string", "pattern": r"^[A-Z]{2}\d{6}$"},
                "invoice_title": {"type": "string"},
            },
        }}])
        tax.get("invoice").risk = "low"  # host-reviewed downgrade
        slots = extract_slots(tax.get("invoice"), "帮我开发票，订单 AB123456")
        self.assertEqual(slots, {"order_id": "AB123456"})
        engine = Engine(tax)
        ctx = {"active_intent": "invoice", "clarify_kind": "slot_fill", "slots": slots}
        for field in ("invoice_title", "undeclared", "order_id"):
            state = {"v": 1, "context": {**ctx, "awaiting_slot": field}}
            result = engine.recognize("上海科技有限公司", state=state)
            if field == "invoice_title":
                self.assertEqual(result.action, Action.EXECUTE)
                self.assertEqual(result.slots, {**slots, field: "上海科技有限公司"})
            else:
                self.assertEqual(result.action, Action.FALLBACK)

    def test_measure_word_cannot_bind_an_unlabeled_number(self):
        for name, text, value in (("duration_minutes", "订包间，8个人", 8),
                                  ("capacity", "包3个月", 3),
                                  ("other", "订包间，八个人", 8)):
            for pattern in (None, r"(\d+)"):
                spec = IntentSpec(name="book", examples=[text], slots=[
                    SlotSpec(name, type="integer", required=True, pattern=pattern)])
                result = Engine(Taxonomy([spec])).recognize(text)
                self.assertEqual((result.action, result.slots), (Action.CLARIFY, {}))
                kept, _, _ = ground_backend_slots(spec, {name: value}, {}, text)
                self.assertEqual(kept, {})
                kept, _, _ = ground_backend_slots(spec, {name: value}, {}, "第2场，" + text)
                self.assertEqual(kept, {})

    def test_numeric_binding_uses_label_or_pending_question(self):
        spec = IntentSpec(name="book", examples=["订包间"], slots=[
            SlotSpec("x", type="integer", display_name="时长", required=True)])
        self.assertEqual(extract_slots(spec, "订包间，时长30分钟"), {"x": 30})
        engine = Engine(Taxonomy([spec]))
        first = engine.recognize("订包间")
        second = engine.recognize("30分钟", state=first.next_state)
        self.assertEqual((second.action, second.slots), (Action.EXECUTE, {"x": 30}))

    def test_multiple_numbers_require_binding(self):
        spec = IntentSpec(name="book", slots=[
            SlotSpec("capacity", type="integer", required=True),
            SlotSpec("duration_minutes", type="integer", required=True),
        ])
        self.assertEqual(extract_slots(spec, "订个8个人的会议室"), {})
        state = {"v": 1, "context": {"active_intent": "book", "clarify_kind": "slot_fill",
                                    "awaiting_slot": "capacity", "slots": {}}}
        engine = Engine(Taxonomy([spec]))
        first = engine.recognize("8", state=state)
        self.assertEqual(first.slots, {"capacity": 8})
        second = engine.recognize("30", state=first.next_state)
        self.assertEqual(second.slots, {"capacity": 8, "duration_minutes": 30})

    def test_backend_cannot_invent_or_slice_id(self):
        spec = IntentSpec(name="find", slots=[SlotSpec("ticket_id", pattern=r"([A-Z]{2}\d+)")])
        for value in ("AB987654", "AB123", "123456"):
            kept, _, dropped = ground_backend_slots(spec, {"ticket_id": value}, {}, "AB123456")
            self.assertEqual(kept, {})
            self.assertEqual(dropped, ["ticket_id"])


class TestSpanMasking(unittest.TestCase):
    def test_plate_digits_not_duration(self):
        spec = park_engine().taxonomy.get("apply_monthly_parking")
        slots = extract_slots(spec, "办个月卡，沪A12345")
        self.assertNotEqual(slots.get("duration_months"), 12345)

    def test_ticket_digits_not_score(self):
        spec = park_engine().taxonomy.get("rate_repair_service")
        slots = extract_slots(spec, "工单WO9900，打5分")
        self.assertEqual(slots.get("score"), 5)

    def test_explicit_patterns_bind_units(self):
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
