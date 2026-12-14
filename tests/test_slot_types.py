"""Typed slots: normalization, extraction, importer inference,
LLM raw/value grounding, multi-turn fill (2026-12-13 slot work)."""
import unittest
from datetime import datetime

from intentkit import Engine, LLMRecognizer, Taxonomy, import_tools
from intentkit.models import IntentSpec, SlotSpec
from intentkit.normalize import extract_typed, normalize_value, parse_chinese_number

NOW = lambda: datetime(2026, 12, 13, 9, 0)  # a Sunday


def make_engine(slots, recognizer=None, **kw):
    tax = Taxonomy([IntentSpec(
        name="act", description="do it", examples=["做事"],
        keywords=["做事"], slots=slots,
    )])
    return Engine(tax, recognizer=recognizer, now_fn=NOW, **kw)


class ChineseNumberTest(unittest.TestCase):
    def test_values(self):
        cases = {
            "三百": 300, "一千二": 1200, "一万二千": 12000, "二十": 20,
            "十五": 15, "十": 10, "一百零二": 102, "一千零二十": 1020,
            "两百五": 250, "三点五": 3.5, "3.5万": 35000, "12亿": 1200000000,
            "一亿二千万": 120000000,
        }
        for text, expected in cases.items():
            self.assertEqual(parse_chinese_number(text), expected, text)

    def test_rejects_non_numerals(self):
        for text in ("二三", "abc", "", "百", "万"):
            self.assertIsNone(parse_chinese_number(text), text)


class NormalizeValueTest(unittest.TestCase):
    def norm(self, slot_type, value):
        return normalize_value(slot_type, value, NOW())

    def test_money(self):
        self.assertEqual(self.norm("money", "三百块"), (300, True))
        self.assertEqual(self.norm("money", "¥1,200"), (1200, True))
        self.assertEqual(self.norm("money", "3.5万元"), (35000, True))

    def test_number_integer(self):
        self.assertEqual(self.norm("number", "三点五"), (3.5, True))
        self.assertEqual(self.norm("integer", "两个人"), (2, True))
        self.assertEqual(self.norm("integer", 5), (5, True))
        self.assertEqual(self.norm("integer", "3.5"), ("3.5", False))

    def test_relative_dates_fixed_now(self):
        self.assertEqual(self.norm("date", "明天"), ("2026-12-14", True))
        self.assertEqual(self.norm("date", "后天"), ("2026-12-15", True))
        self.assertEqual(self.norm("date", "下周五"), ("2026-12-18", True))
        self.assertEqual(self.norm("date", "周一"), ("2026-12-14", True))
        self.assertEqual(self.norm("date", "下个月1号"), ("2027-01-01", True))
        self.assertEqual(self.norm("date", "12月20号"), ("2026-12-20", True))
        self.assertEqual(self.norm("date", "2026-12-20"), ("2026-12-20", True))

    def test_times(self):
        self.assertEqual(self.norm("time", "下午三点"), ("15:00", True))
        self.assertEqual(self.norm("time", "晚上8点半"), ("20:30", True))
        self.assertEqual(self.norm("time", "8点30分"), ("08:30", True))
        self.assertEqual(self.norm("time", "15:00"), ("15:00", True))

    def test_datetime(self):
        self.assertEqual(self.norm("datetime", "明天早上7点"),
                         ("2026-12-14T07:00", True))
        self.assertEqual(self.norm("datetime", "下午三点"),
                         ("2026-12-13T15:00", True))
        # Date-only granularity is preserved, never invented.
        self.assertEqual(self.norm("datetime", "明天"), ("2026-12-14", True))
        # Idempotent: normalized values round-trip (state re-entry).
        self.assertEqual(self.norm("datetime", "2026-12-14T07:00"),
                         ("2026-12-14T07:00", True))

    def test_boolean_and_failure_keeps_raw(self):
        self.assertEqual(self.norm("boolean", "需要"), (True, True))
        self.assertEqual(self.norm("boolean", "不需要"), (False, True))
        self.assertEqual(self.norm("money", "随便"), ("随便", False))
        self.assertEqual(self.norm("date", "下周"), ("下周", False))
        # Untyped slots are never touched.
        self.assertEqual(self.norm("string", "明天"), ("明天", True))
        self.assertEqual(normalize_value(None, "明天", NOW()), ("明天", True))


class ExtractTypedTest(unittest.TestCase):
    def test_extraction(self):
        now = NOW()
        self.assertEqual(extract_typed("integer", "返回5条结果", now)[0], 5)
        self.assertEqual(extract_typed("integer", "订两个人的票", now)[0], 2)
        self.assertEqual(extract_typed("money", "这个要三百块钱", now)[0], 300)
        self.assertEqual(extract_typed("datetime", "提醒我下午3点开会", now)[0],
                         "2026-12-13T15:00")
        self.assertEqual(extract_typed("date", "查一下今天的日历", now)[0],
                         "2026-12-13")

    def test_numbers_inside_dates_are_not_quantities(self):
        now = NOW()
        self.assertIsNone(extract_typed("integer", "查一下下周五的航班", now))
        self.assertIsNone(extract_typed("integer", "订机票，2026-12-20 出发", now))


class EngineTypedSlotTest(unittest.TestCase):
    def test_rule_extraction_and_slots_raw(self):
        eng = make_engine([SlotSpec(name="amount", type="money", required=True)])
        r = eng.recognize("做事，三百块")
        self.assertEqual(r.slots, {"amount": 300})
        self.assertEqual(r.slots_raw, {"amount": "三百"})

    def test_pattern_wins_and_normalizes(self):
        eng = make_engine([SlotSpec(
            name="level", type="integer", required=True,
            pattern=r"调到(\d{1,3})")])
        r = eng.recognize("做事调到50")
        self.assertEqual(r.slots, {"level": 50})
        self.assertEqual(r.slots_raw, {"level": "50"})

    def test_untyped_slot_unchanged(self):
        eng = make_engine([SlotSpec(name="when", required=True,
                                    pattern=r"(明天|后天)")])
        r = eng.recognize("做事明天")
        self.assertEqual(r.slots, {"when": "明天"})
        self.assertEqual(r.slots_raw, {})

    def test_normalization_failure_keeps_value_and_traces(self):
        eng = make_engine([SlotSpec(
            name="amount", type="money", required=True,
            pattern=r"(随便|看着给)")])
        r = eng.recognize("做事随便")
        self.assertEqual(r.slots, {"amount": "随便"})
        self.assertTrue(any("normalization failed" in t.detail
                            for t in r.trace))

    def test_multi_turn_typed_fill_normalizes(self):
        eng = make_engine([SlotSpec(name="when", type="datetime",
                                    required=True, prompt="什么时候?")])
        r1 = eng.recognize("做事")
        self.assertEqual(r1.action.value, "clarify")
        r2 = eng.recognize("明天下午三点", state=r1.next_state)
        self.assertEqual(r2.slots, {"when": "2026-12-14T15:00"})
        self.assertEqual(r2.slots_raw, {"when": "明天下午三点"})
        self.assertEqual(r2.action.value, "execute")

    def test_multi_turn_money_fill(self):
        eng = make_engine([SlotSpec(name="amount", type="money",
                                    required=True, prompt="多少钱?")])
        r1 = eng.recognize("做事")
        r2 = eng.recognize("三百块", state=r1.next_state)
        self.assertEqual(r2.slots, {"amount": 300})

    def test_taxonomy_rejects_bad_type(self):
        with self.assertRaises(ValueError):
            Taxonomy([IntentSpec(name="x", slots=[
                SlotSpec(name="a", type="currency")])])
        with self.assertRaises(ValueError):
            Taxonomy([IntentSpec(name="x", slots=[
                SlotSpec(name="a", type="enum")])])  # enum needs choices


class ImporterTypeTest(unittest.TestCase):
    def test_schema_type_inference(self):
        tax = import_tools([{
            "name": "book", "description": "book",
            "inputSchema": {"type": "object", "properties": {
                "count": {"type": "integer"},
                "price": {"type": "number"},
                "gift": {"type": "boolean"},
                "day": {"type": "string", "format": "date"},
                "at": {"type": "string", "format": "date-time"},
                "clock": {"type": "string", "format": "time"},
                "size": {"type": "string", "enum": ["S", "M"]},
                "note": {"type": "string"},
            }, "required": ["count"]},
        }])
        slots = {s.name: s for s in tax.get("book").slots}
        self.assertEqual(slots["count"].type, "integer")
        self.assertEqual(slots["price"].type, "number")
        self.assertEqual(slots["gift"].type, "boolean")
        self.assertEqual(slots["day"].type, "date")
        self.assertEqual(slots["at"].type, "datetime")
        self.assertEqual(slots["clock"].type, "time")
        self.assertEqual(slots["size"].type, "enum")
        self.assertEqual(slots["note"].type, "string")
        self.assertTrue(slots["note"].free_text)
        self.assertFalse(slots["count"].free_text)


class LLMGroundingTest(unittest.TestCase):
    def engine_with_llm(self, payload):
        return make_engine(
            [SlotSpec(name="when", type="datetime", required=True)],
            recognizer=LLMRecognizer(lambda s, u: payload),
        )

    def test_raw_value_pair_grounded_and_renormalized(self):
        # Model's value is wrong; engine re-normalizes from raw.
        eng = self.engine_with_llm(
            '{"candidates":[{"intent":"act","confidence":0.9}],'
            '"slots":{"when":{"raw":"明天下午三点","value":"1999-01-01T00:00"}}}'
        )
        r = eng.recognize("帮我安排一下，明天下午三点")
        self.assertEqual(r.slots, {"when": "2026-12-14T15:00"})
        self.assertEqual(r.slots_raw, {"when": "明天下午三点"})

    def test_raw_not_in_text_dropped(self):
        eng = self.engine_with_llm(
            '{"candidates":[{"intent":"act","confidence":0.9}],'
            '"slots":{"when":{"raw":"后天晚上九点","value":"2026-12-15T21:00"}}}'
        )
        r = eng.recognize("帮我安排一下")
        self.assertNotIn("when", r.slots)

    def test_plain_normalized_value_verified_against_text(self):
        # No raw: value kept only if the text normalizes to it.
        eng = self.engine_with_llm(
            '{"candidates":[{"intent":"act","confidence":0.9}],'
            '"slots":{"when":"2026-12-14T15:00"}}'
        )
        r = eng.recognize("帮我安排一下，明天下午三点")
        self.assertEqual(r.slots, {"when": "2026-12-14T15:00"})
        self.assertEqual(r.slots_raw, {"when": "明天下午三点"})

    def test_hallucinated_normalized_value_dropped(self):
        # Money slot + no amount in text: rule extraction finds
        # nothing, so a kept value could only come from the backend.
        eng = make_engine(
            [SlotSpec(name="amount", type="money", required=True)],
            recognizer=LLMRecognizer(lambda s, u:
                '{"candidates":[{"intent":"act","confidence":0.9}],'
                '"slots":{"amount":99999}}'),
        )
        r = eng.recognize("帮我安排一下")
        self.assertNotIn("amount", r.slots)

    def test_malformed_raw_value_dropped(self):
        eng = make_engine(
            [SlotSpec(name="amount", type="money", required=True)],
            recognizer=LLMRecognizer(lambda s, u:
                '{"candidates":[{"intent":"act","confidence":0.9}],'
                '"slots":{"amount":{"raw":{"x":1},"value":300}}}'),
        )
        r = eng.recognize("帮我安排一下")
        self.assertNotIn("amount", r.slots)


if __name__ == "__main__":
    unittest.main()
