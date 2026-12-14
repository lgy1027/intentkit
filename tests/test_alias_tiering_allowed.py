"""Gemini-review round: bilingual enum aliases, required-slot
tiering, allowed_intents whitelist, cross-clause shared-entity
inheritance, host-projected reference entities."""
import asyncio
import json
import unittest

from intentkit import Engine, LLMRecognizer, Taxonomy, import_tools
from intentkit.models import IntentSpec, SlotSpec
from intentkit.slots import extract_slots, missing_required, validate_slots
from intentkit.tools import enrich_choice_aliases, enrich_taxonomy


def leave_taxonomy():
    return Taxonomy([
        IntentSpec(
            name="apply_leave", description="申请请假", risk="medium",
            examples=["请假", "我要请假"],
            keywords=["请假"],
            slots=[
                SlotSpec(name="leave_type", description="请假类型",
                         required=True, type="enum",
                         choices=["annual", "sick", "personal"],
                         choice_aliases={"annual": ["年假"],
                                         "sick": ["病假"],
                                         "personal": ["事假"]},
                         prompt="请提供请假类型"),
                SlotSpec(name="start_date", description="开始日期",
                         required=True, type="date",
                         prompt="请提供开始日期"),
                SlotSpec(name="reason", description="请假原因",
                         required=True, soft_required=True,
                         free_text=True),
            ]),
        IntentSpec(
            name="query_balance", description="查询假期余额",
            examples=["年假还剩几天"], keywords=["余额", "还剩"],
            slots=[SlotSpec(name="leave_type", required=False,
                            type="enum",
                            choices=["annual", "sick"],
                            choice_aliases={"annual": ["年假"],
                                            "sick": ["病假"]})]),
    ])


class TestEnumAliases(unittest.TestCase):
    def test_extract_alias_to_code(self):
        spec = leave_taxonomy().get("apply_leave")
        slots = extract_slots(spec, "我明天请一天年假")
        self.assertEqual(slots["leave_type"], "annual")

    def test_validate_normalizes_alias(self):
        spec = leave_taxonomy().get("apply_leave")
        clean = validate_slots(spec, {"leave_type": "病假"})
        self.assertEqual(clean["leave_type"], "sick")
        self.assertEqual(validate_slots(spec, {"leave_type": "婚假"}), {})

    def test_engine_end_to_end_chinese_enum(self):
        engine = Engine(leave_taxonomy())
        r = engine.recognize("请假，明天开始，年假")
        self.assertEqual(r.intent, "apply_leave")
        self.assertEqual(r.slots["leave_type"], "annual")
        self.assertNotIn("leave_type", r.missing_slots)

    def test_importer_parses_description_pairs_and_labels(self):
        tax = import_tools([{
            "name": "book_flight", "description": "订机票",
            "inputSchema": {"type": "object", "properties": {
                "cabin": {"type": "string",
                          "description": "舱位 economy=经济舱, business（商务舱）",
                          "enum": ["economy", "business"]},
                "meal": {"type": "string", "description": "餐食",
                         "enum": ["standard", "vegetarian"],
                         "x-enum-labels": {"vegetarian": "素食"}},
            }, "required": ["cabin"]}}])
        slots = {s.name: s for s in tax.get("book_flight").slots}
        self.assertEqual(slots["cabin"].choice_aliases["economy"], ["经济舱"])
        self.assertEqual(slots["cabin"].choice_aliases["business"], ["商务舱"])
        self.assertEqual(slots["meal"].choice_aliases["vegetarian"], ["素食"])

    def test_enrich_generates_aliases(self):
        tax = Taxonomy([IntentSpec(
            name="apply_leave", description="申请请假",
            slots=[SlotSpec(name="leave_type", required=True,
                            type="enum",
                            choices=["annual", "sick"])])])

        def chat(system, user):
            return json.dumps({
                "examples": ["请年假", "请病假", "我要请假", "休假申请"],
                "keywords": ["请假", "年假"],
                "slot_patterns": {},
                "choice_aliases": {"leave_type": {
                    "annual": ["年假"], "sick": ["病假", "annual"]}},
                "boundary": ""}, ensure_ascii=False)

        report = enrich_taxonomy(tax, chat)
        slot = tax.get("apply_leave").slots[0]
        self.assertEqual(slot.choice_aliases["annual"], ["年假"])
        self.assertEqual(slot.choice_aliases["sick"], ["病假"])
        self.assertEqual(report.intents[0].choice_aliases_added, 2)

    def test_batch_alias_enrich(self):
        tax = leave_taxonomy()
        for spec in tax.all():
            for slot in spec.slots:
                slot.choice_aliases = {}

        def chat(system, user):
            return json.dumps({
                "apply_leave.leave_type": {"annual": ["年假"],
                                           "sick": ["病假"],
                                           "personal": ["事假"]},
                "query_balance.leave_type": {"annual": ["年假"],
                                             "sick": ["病假"]},
            }, ensure_ascii=False)

        out = enrich_choice_aliases(tax, chat)
        self.assertEqual(out["aliases_added"], 5)
        self.assertEqual(
            tax.get("apply_leave").slots[0].choice_aliases["annual"],
            ["年假"])

    def test_alias_collision_rejected_at_load(self):
        with self.assertRaises(ValueError):
            Taxonomy([IntentSpec(name="x", slots=[SlotSpec(
                name="t", type="enum", choices=["a", "b"],
                choice_aliases={"a": ["甲"], "b": ["甲"]})])])

    def test_prompt_shows_code_with_chinese(self):
        seen = {}

        def chat(system, user):
            seen["user"] = user
            return json.dumps({"candidates": [
                {"intent": "apply_leave", "confidence": 0.9}],
                "slots": {"leave_type": "年假"}})

        engine = Engine(leave_taxonomy(),
                        recognizer=LLMRecognizer(chat, routing="off"),
                        fast_path=None)
        r = engine.recognize("我想休年假")
        self.assertIn("annual(年假)", seen["user"])
        # Even if the model returns the Chinese surface, validation
        # normalizes it to the code.
        self.assertEqual(r.slots["leave_type"], "annual")


class TestRequiredTiering(unittest.TestCase):
    def test_importer_soft_and_default(self):
        tax = import_tools([{
            "name": "apply_leave", "description": "请假",
            "inputSchema": {"type": "object", "properties": {
                "leave_type": {"type": "string", "description": "类型"},
                "reason": {"type": "string", "description": "原因"},
                "currency": {"type": "string", "description": "币种",
                             "default": "CNY"},
                "cabin": {"type": "string", "description": "舱位",
                          "enum": ["economy", "business"],
                          "default": "economy"},
            }, "required": ["leave_type", "reason", "currency", "cabin"]}}])
        slots = {s.name: s for s in tax.get("apply_leave").slots}
        self.assertTrue(slots["leave_type"].blocking)
        self.assertTrue(slots["reason"].soft_required)
        self.assertFalse(slots["reason"].blocking)
        self.assertTrue(slots["currency"].soft_required)
        self.assertEqual(slots["cabin"].default, "economy")
        spec = tax.get("apply_leave")
        self.assertEqual(missing_required(spec, {}), ["leave_type"])
        clean = validate_slots(spec, {"leave_type": "annual"})
        self.assertEqual(clean["currency"], "CNY")
        self.assertEqual(clean["cabin"], "economy")

    def test_soft_never_blocks_confirm(self):
        tax = Taxonomy([IntentSpec(
            name="refund", description="退款", risk="high",
            examples=["退款"], keywords=["退款"],
            slots=[
                SlotSpec(name="order_id", required=True, free_text=True,
                         pattern=r"([A-Z]{2}\d+)", prompt="订单号"),
                SlotSpec(name="reason", required=True,
                         soft_required=True, free_text=True),
            ])])
        engine = Engine(tax)
        r = engine.recognize("退款，订单AB123")
        self.assertEqual(r.action.value, "confirm")
        self.assertEqual(r.missing_slots, [])
        r2 = engine.recognize("确认", state=r.next_state)
        self.assertEqual(r2.action.value, "execute")


def rbac_taxonomy():
    return Taxonomy([
        IntentSpec(name="query_order", description="查订单",
                   examples=["查订单"], keywords=["查订单", "订单状态"],
                   slots=[SlotSpec(name="order_id", required=True,
                                   free_text=True,
                                   pattern=r"([A-Z]{2}\d+)",
                                   prompt="订单号")]),
        IntentSpec(name="refund", description="退款", risk="high",
                   examples=["退款", "我要退款"], keywords=["退款"],
                   slots=[SlotSpec(name="order_id", required=True,
                                   free_text=True,
                                   pattern=r"([A-Z]{2}\d+)",
                                   prompt="订单号")]),
        IntentSpec(name="delete_account", description="注销账号",
                   risk="high", examples=["注销账号"],
                   keywords=["注销账号"]),
    ])


class TestAllowedIntents(unittest.TestCase):
    def test_rule_path_filtered(self):
        engine = Engine(rbac_taxonomy())
        r = engine.recognize("我要退款", allowed_intents=["query_order"])
        self.assertNotEqual(r.intent, "refund")
        self.assertNotIn("refund", [c.intent for c in r.candidates])

    def test_empty_whitelist_nothing_reachable(self):
        engine = Engine(rbac_taxonomy())
        r = engine.recognize("查订单AB123", allowed_intents=[])
        self.assertIsNone(r.intent)
        self.assertEqual(r.action.value, "fallback")

    def test_unknown_name_raises(self):
        engine = Engine(rbac_taxonomy())
        with self.assertRaises(ValueError):
            engine.recognize("查订单", allowed_intents=["nope"])

    def test_llm_prompt_excludes_disallowed(self):
        seen = {}

        def chat(system, user):
            seen["user"] = user
            return json.dumps({"candidates": [
                {"intent": "refund", "confidence": 0.99}],
                "slots": {}})

        engine = Engine(rbac_taxonomy(),
                        recognizer=LLMRecognizer(chat, routing="off"),
                        fast_path=None)
        r = engine.recognize("退款", allowed_intents=["query_order"])
        self.assertNotIn("refund", seen["user"])
        self.assertNotEqual(r.intent, "refund")

    def test_pending_confirm_revoked(self):
        engine = Engine(rbac_taxonomy())
        r = engine.recognize("退款，订单AB123")
        self.assertEqual(r.action.value, "confirm")
        # Role downgrade before the user answers: confirm must not
        # execute the revoked intent.
        r2 = engine.recognize("确认", state=r.next_state,
                              allowed_intents=["query_order"])
        self.assertNotEqual(r2.intent, "refund")
        self.assertNotEqual(r2.action.value, "execute")

    def test_compound_queue_filtered(self):
        engine = Engine(rbac_taxonomy())
        r = engine.recognize("查订单AB123，顺便退款",
                             allowed_intents=["query_order"])
        for sub in r.intents:
            if sub.intent == "refund":
                self.assertEqual(sub.action.value, "fallback")

    def test_queue_head_revoked_next_turn(self):
        engine = Engine(rbac_taxonomy())
        r = engine.recognize("退款，订单AB123，顺便查订单CD456")
        state = r.next_state
        r2 = engine.recognize("确认", state=state,
                              allowed_intents=["query_order"])
        for sub in r2.intents:
            if sub.intent == "refund":
                self.assertEqual(sub.action.value, "fallback")
        # Top level points at the next still-allowed item.
        self.assertEqual(r2.intent, "query_order")

    def test_async_whitelist(self):
        engine = Engine(rbac_taxonomy())
        r = asyncio.run(engine.recognize_async(
            "注销账号", allowed_intents=["query_order"]))
        self.assertNotEqual(r.intent, "delete_account")

    def test_metadata_whitelist_for_adapters(self):
        engine = Engine(rbac_taxonomy())
        r = engine.recognize(
            "注销账号", metadata={"allowed_intents": ["query_order"]})
        self.assertNotEqual(r.intent, "delete_account")


class TestCompoundSharedEntity(unittest.TestCase):
    def test_cross_clause_family_inheritance(self):
        tax = Taxonomy([
            IntentSpec(name="query_weather", description="查天气",
                       examples=["查天气"], keywords=["天气"],
                       slots=[
                           SlotSpec(name="city", required=True,
                                    free_text=True,
                                    pattern=r"(北京|上海|深圳)",
                                    prompt="城市"),
                           SlotSpec(name="date", required=False,
                                    type="date")]),
            IntentSpec(name="book_flight", description="订机票",
                       risk="high", examples=["订机票"],
                       keywords=["订机票", "机票"],
                       slots=[
                           SlotSpec(name="to_city", required=True,
                                    free_text=True, prompt="目的地"),
                           SlotSpec(name="start_date", required=True,
                                    type="date", prompt="日期")]),
        ])
        engine = Engine(tax)
        r = engine.recognize("查明天北京的天气，顺便订机票")
        subs = {s.intent: s for s in r.intents}
        self.assertIn("book_flight", subs)
        flight = subs["book_flight"]
        self.assertEqual(flight.slots.get("to_city"), "北京")
        self.assertIn("start_date", flight.slots)
        self.assertEqual(flight.missing_slots, [])
        # High-risk still confirms, never silently executes.
        self.assertEqual(flight.action.value, "confirm")


class TestReferenceProjection(unittest.TestCase):
    def test_host_projected_entity_fills_reference(self):
        tax = Taxonomy([
            IntentSpec(name="list_orders", description="列订单",
                       examples=["列一下我的订单"],
                       keywords=["列订单", "我的订单"]),
            IntentSpec(name="query_order", description="查订单详情",
                       examples=["查订单详情"], keywords=["订单详情"],
                       slots=[SlotSpec(name="order_id", required=True,
                                       free_text=True,
                                       prompt="订单号")]),
        ])
        engine = Engine(tax)
        r1 = engine.recognize("列一下我的订单")
        # Host executed list_orders and projects the result list.
        r2 = engine.recognize(
            "第二个订单详情给我看看", state=r1.next_state,
            metadata={"context_entities": [
                {"type": "order_id", "value": "AB111",
                 "display": "第一单 羽绒服"},
                {"type": "order_id", "value": "CD222",
                 "display": "第二单 耳机"}]})
        self.assertEqual(r2.intent, "query_order")
        self.assertIn(r2.slots.get("order_id"), ("AB111", "CD222"))


if __name__ == "__main__":
    unittest.main()
