"""补槽 fail-open 组 (audit 18b9d7e high 4/5/6, 思思顺序 3→1→2):

3. Long dirty reply + backend empty/failure clarifies, never binds
   the whole sentence.
1. Same-sentence correction X改成Y binds Y (typed/pattern/number),
   ledger source records user_correction.
2. Free-text focused fill direct-binds only whitelist pure values;
   anything not pure-value-shaped goes through grounded LLM fill
   or clarifies -- no expanding the filler-marker table.
"""
import json
import unittest
from datetime import datetime, timedelta

from intentkit import Action, Engine, IntentSpec, LLMRecognizer, SlotSpec, Taxonomy
from intentkit.slots import extract_slots_detailed


def taxonomy():
    return Taxonomy([
        IntentSpec(name="book", description="订票", examples=["订票"],
                   keywords=["订票"],
                   slots=[SlotSpec("destination", display_name="目的地",
                                   required=True, free_text=True,
                                   prompt="去哪里?"),
                          SlotSpec("date", display_name="日期",
                                   required=True, type="date"),
                          SlotSpec("party", display_name="人数",
                                   required=True, type="integer",
                                   unit="个人"),
                          SlotSpec("order_id", display_name="订单号",
                                   pattern=r"([A-Z]{2}\d{6})")]),
    ])


def pending(awaiting, **prior):
    return {"v": 1, "context": {"active_intent": "book",
                                 "clarify_kind": "slot_fill",
                                 "slots": prior, "awaiting_slot": awaiting}}


PRIOR = {"date": "2026-12-25", "party": 2}


def engine_with(chat):
    return Engine(taxonomy(), recognizer=LLMRecognizer(chat))


class LongDirtyReply(unittest.TestCase):
    def test_backend_empty_clarifies_not_whole_bind(self):
        calls = []

        def chat(system, user):
            calls.append(user)
            return json.dumps({"slots": {}})

        r = engine_with(chat).recognize(
            "我想去深圳玩", state=pending("destination", **PRIOR))
        self.assertEqual(len(calls), 1)
        self.assertEqual(r.action, Action.CLARIFY)
        self.assertNotIn("destination", r.slots)

    def test_backend_failure_clarifies_not_whole_bind(self):
        def chat(system, user):
            raise RuntimeError("down")

        r = engine_with(chat).recognize(
            "我想去深圳玩", state=pending("destination", **PRIOR))
        self.assertEqual(r.action, Action.CLARIFY)
        self.assertNotIn("destination", r.slots)

    def test_backend_grounded_extract_binds(self):
        def chat(system, user):
            return json.dumps({"slots": {"destination": "深圳"}})

        r = engine_with(chat).recognize(
            "我想去深圳玩", state=pending("destination", **PRIOR))
        self.assertEqual(r.action, Action.EXECUTE)
        self.assertEqual(r.slots["destination"], "深圳")

    def test_no_backend_long_dirty_clarifies(self):
        r = Engine(taxonomy()).recognize(
            "我想去深圳玩", state=pending("destination", **PRIOR))
        self.assertEqual(r.action, Action.CLARIFY)
        self.assertNotIn("destination", r.slots)


class WhitelistPureValue(unittest.TestCase):
    def test_marker_outside_dirty_goes_llm(self):
        for text, value in (("回深圳", "深圳"), ("往深圳", "深圳"),
                            ("飞深圳", "深圳"), ("深圳了", "深圳"),
                            ("深圳哈", "深圳"), ("酒吧", "酒吧"),
                            ("换一首夜曲", "夜曲")):
            calls = []

            def chat(system, user, value=value, _calls=calls):
                _calls.append(user)
                return json.dumps({"slots": {"destination": value}})

            r = engine_with(chat).recognize(
                text, state=pending("destination", **PRIOR))
            self.assertEqual(len(calls), 1, text)
            self.assertEqual(r.slots.get("destination"), value, text)

    def test_marker_outside_dirty_empty_clarifies(self):
        def chat(system, user):
            return json.dumps({"slots": {}})

        for text in ("回深圳", "深圳了", "深圳哈", "酒吧"):
            r = engine_with(chat).recognize(
                text, state=pending("destination", **PRIOR))
            self.assertEqual(r.action, Action.CLARIFY, text)
            self.assertNotIn("destination", r.slots, text)

    def test_interjection_alone_never_binds(self):
        def chat(system, user):
            return json.dumps({"slots": {}})

        for text in ("啊", "哦", "那个"):
            r = engine_with(chat).recognize(
                text, state=pending("destination", **PRIOR))
            self.assertEqual(r.action, Action.CLARIFY, text)
            self.assertNotIn("destination", r.slots, text)

    def test_pure_value_binds_without_call(self):
        calls = []

        def chat(system, user):
            calls.append(user)
            return json.dumps({"slots": {}})

        for text in ("深圳", "成都", "Shenzhen"):
            r = engine_with(chat).recognize(
                text, state=pending("destination", **PRIOR))
            self.assertEqual(r.slots.get("destination"), text, text)
        self.assertFalse(calls)

    def test_long_noun_phrase_is_pure_value(self):
        calls = []

        def chat(system, user):
            calls.append(user)
            return json.dumps({"slots": {}})

        for text in ("内蒙古自治区", "上海科技有限公司", "周杰伦的晴天"):
            r = engine_with(chat).recognize(
                text, state=pending("destination", **PRIOR))
            self.assertEqual(r.slots.get("destination"), text, text)
        self.assertFalse(calls)

    def test_explicit_selection_declares_value(self):
        r = Engine(taxonomy()).recognize(
            "就选算了", state=pending("destination", **PRIOR))
        self.assertEqual(r.slots.get("destination"), "算了")

    def test_no_backend_dirty_clarifies_pure_binds(self):
        r = Engine(taxonomy()).recognize(
            "回深圳", state=pending("destination", **PRIOR))
        self.assertEqual(r.action, Action.CLARIFY)
        self.assertNotIn("destination", r.slots)
        r = Engine(taxonomy()).recognize(
            "深圳", state=pending("destination", **PRIOR))
        self.assertEqual(r.slots.get("destination"), "深圳")


class SameSentenceCorrection(unittest.TestCase):
    def setUp(self):
        self.spec = taxonomy().get("book")
        self.now = datetime(2026, 12, 24, 12, 0)

    def test_typed_and_number_y_wins(self):
        d = extract_slots_detailed(
            self.spec, "明天改成后天，3个人改成5个人", self.now)
        self.assertEqual(d["date"][0], "2026-12-26")
        self.assertEqual(d["date"][1], "后天")
        self.assertEqual(d["party"][0], 5)

    def test_pattern_y_wins(self):
        d = extract_slots_detailed(
            self.spec, "订单号AB123456改成CD654321", self.now)
        self.assertEqual(d["order_id"][0], "CD654321")

    def test_no_correction_first_wins(self):
        d = extract_slots_detailed(self.spec, "明天去，3个人", self.now)
        self.assertEqual(d["date"][0], "2026-12-25")
        self.assertEqual(d["party"][0], 3)

    def test_correction_ledger_source(self):
        tomorrow = (datetime.now() + timedelta(days=1)).date().isoformat()
        day_after = (datetime.now() + timedelta(days=2)).date().isoformat()
        r = Engine(taxonomy()).recognize(
            "明天改成后天",
            state=pending("date", destination="深圳", party=2))
        self.assertEqual(r.action, Action.EXECUTE)
        self.assertEqual(r.slots["date"], day_after)
        self.assertNotEqual(r.slots["date"], tomorrow)
        src = r.metadata["slot_sources"]["date"]
        self.assertEqual(src["source"], "user_correction")
        ledger = r.next_state["context"]["slot_ledger"]["slots"]["date"]
        self.assertEqual(ledger["source"], "user_correction")
        self.assertEqual(ledger["value"], day_after)
        self.assertEqual(ledger["evidence"], "后天")


if __name__ == "__main__":
    unittest.main()
