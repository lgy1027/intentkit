"""Unified negation/correction semantics (72f724a audit H1-H4).

Negation scope is one shared mechanism for every slot type;
correction X->Y only binds when Y紧随 the marker in its clause;
relative deltas honour negation and net out; explicit totals
(kind=total) need a unit/label anchor and no negation/correction.
"""
import unittest
from datetime import datetime

from intentkit.context import resolve_relative_slots
from intentkit.language import parse_relative_delta
from intentkit.models import IntentSpec, SlotSpec
from intentkit.slots import extract_slots
from intentkit.grounding import ground_backend_slots

NOW = datetime(2026, 12, 24, 10, 0)


def _spec():
    return IntentSpec(name="book", slots=[
        SlotSpec("date", type="date"),
        SlotSpec("party", type="integer", unit="个人"),
        SlotSpec("order_id", pattern=r"[A-Z]{2}\d{6}"),
        SlotSpec("cabin", type="enum", choices=["economy", "business"],
                 choice_aliases={"economy": ["经济舱"],
                                 "business": ["商务舱"]}),
    ])


class TestNegationScopeAllTypes(unittest.TestCase):
    def test_coordinated_negation_date(self):
        self.assertNotIn("date", extract_slots(
            _spec(), "不要明天和后天", NOW))

    def test_coordinated_negation_number(self):
        spec = IntentSpec(name="book", slots=[
            SlotSpec("party", type="integer", unit="个人")])
        self.assertNotIn("party", extract_slots(
            spec, "不要3个人和5个人", NOW))

    def test_coordinated_negation_pattern(self):
        self.assertNotIn("order_id", extract_slots(
            _spec(), "不要查AB123456和CD654321", NOW))

    def test_coordinated_negation_enum_still(self):
        self.assertNotIn("cabin", extract_slots(
            _spec(), "不要经济舱和商务舱", NOW))

    def test_coordinated_negation_string_grounding(self):
        spec = IntentSpec(name="book", slots=[
            SlotSpec("destination", type="string")])
        kept, _raw, dropped = ground_backend_slots(
            spec, {"destination": "上海"}, {}, "不要去北京和上海", NOW)
        self.assertNotIn("destination", kept)
        self.assertIn("destination", dropped)

    def test_reassertion_still_binds(self):
        self.assertEqual(extract_slots(
            _spec(), "不要经济舱要商务舱", NOW).get("cabin"), "business")
        self.assertEqual(extract_slots(
            _spec(), "不是明天是后天", NOW).get("date"), "2026-12-26")
        self.assertEqual(extract_slots(
            _spec(), "不要去北京，去上海", NOW).get("date"), None)

    def test_negated_replacement_does_not_bind(self):
        self.assertNotIn("cabin", extract_slots(
            _spec(), "不要换成商务舱", NOW))


class TestCorrectionBinding(unittest.TestCase):
    def test_cross_clause_marker_does_not_hijack_date(self):
        slots = extract_slots(
            _spec(), "订票明天出发，改成商务舱，后天回程，3个人", NOW)
        self.assertEqual(slots.get("date"), "2026-12-25")
        self.assertEqual(slots.get("cabin"), "business")

    def test_cross_clause_marker_does_not_hijack_pattern(self):
        slots = extract_slots(
            _spec(), "AB123456改成商务舱，CD654321是回程单", NOW)
        self.assertEqual(slots.get("order_id"), "AB123456")

    def test_same_clause_correction_still_binds_y(self):
        self.assertEqual(extract_slots(
            _spec(), "明天改成后天", NOW).get("date"), "2026-12-26")
        self.assertEqual(extract_slots(
            _spec(), "订单号AB123456改成CD654321", NOW).get("order_id"),
            "CD654321")

    def test_marker_clause_correction_binds_y(self):
        self.assertEqual(extract_slots(
            _spec(), "订票明天出发，改成后天，3个人", NOW).get("date"),
            "2026-12-26")

    def test_negated_correction_keeps_old(self):
        spec = IntentSpec(name="book", slots=[
            SlotSpec("party", type="integer", unit="个人")])
        self.assertEqual(extract_slots(
            spec, "不要改成5个人，还是3个人", NOW).get("party"), 3)


class TestRelativeDeltaNegation(unittest.TestCase):
    def test_negated_delta_none(self):
        self.assertIsNone(parse_relative_delta("不是再加两个人"))
        self.assertIsNone(parse_relative_delta("不要再加两个人"))

    def test_multiple_deltas_net(self):
        self.assertEqual(
            parse_relative_delta("再加两个人，减一个人")[0], 1)

    def test_negated_second_delta_skipped(self):
        self.assertEqual(
            parse_relative_delta("再加两个人，不要减一个人")[0], 2)


class TestExplicitTotal(unittest.TestCase):
    def _resolve(self, text):
        spec = IntentSpec(name="book_table", slots=[
            SlotSpec("party", type="integer", unit="个人")])
        state = {"slot_ledger": {"intent": "book_table", "slots": {
            "party": {"value": 4}}}}
        return resolve_relative_slots(spec, text, {}, {}, state)

    def test_money_total_not_bound_to_party(self):
        slots, _s = self._resolve("订票，再加两个人，一共五百元")
        self.assertEqual(slots.get("party"), 6)  # base 4 + delta 2

    def test_negated_total_ignored(self):
        slots, _s = self._resolve("不要一共五个人，再加两个人")
        self.assertEqual(slots.get("party"), 6)

    def test_last_unnegated_total_wins(self):
        slots, sources = self._resolve(
            "不是一共五个人，是一共三个人，再加两个人")
        self.assertEqual(slots.get("party"), 3)
        self.assertEqual(sources["party"].get("kind"), "total")

    def test_corrected_total_wins(self):
        slots, _s = self._resolve("一共五个人改成三个人，再加两个人")
        self.assertEqual(slots.get("party"), 3)

    def test_anchored_total_still_wins(self):
        slots, sources = self._resolve("再加两个人一共五个人")
        self.assertEqual(slots.get("party"), 5)
        self.assertEqual(sources["party"].get("kind"), "total")


if __name__ == "__main__":
    unittest.main()
