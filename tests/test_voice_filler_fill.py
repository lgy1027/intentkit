"""Voice filler-marked short replies in focused free-text slot fill.

思思定 B 为主 A 封闭类: a filler-marked short reply (去深圳 / 嗯就晴天 /
客厅的) must go through LLM fill and bind only a grounded substring;
a clean short reply binds directly with no call; closed-class
interjections (嗯/啊/哦/那个) strip deterministically; LLM failure
clarifies instead of binding the dirty whole reply; the ledger keeps
the raw reply as evidence next to the normalized value.
"""
import asyncio
import json
import unittest

from intentkit import Action, Engine, IntentSpec, LLMRecognizer, SlotSpec, Taxonomy


def taxonomy():
    return Taxonomy([
        IntentSpec(name="book_flight", description="订机票", examples=["订机票"],
                   keywords=["机票"],
                   slots=[SlotSpec("origin", display_name="出发地", required=True,
                                   free_text=True, prompt="从哪里出发?"),
                          SlotSpec("destination", display_name="目的地", required=True,
                                   free_text=True, prompt="去哪里?")]),
        IntentSpec(name="play_music", description="播放音乐", examples=["放歌"],
                   keywords=["放歌"],
                   slots=[SlotSpec("song", display_name="歌名", required=True,
                                   free_text=True, prompt="放哪首?")]),
        IntentSpec(name="control_light", description="控制灯", examples=["开灯"],
                   keywords=["开灯"],
                   slots=[SlotSpec("room", display_name="房间", required=True,
                                   free_text=True, prompt="哪个房间?")]),
    ])


def make_engine(chat=None):
    recognizer = LLMRecognizer(chat) if chat else None
    return Engine(taxonomy(), recognizer=recognizer)


def pending(intent, awaiting, **prior):
    return {"v": 1, "context": {"active_intent": intent,
                                 "clarify_kind": "slot_fill",
                                 "slots": prior, "awaiting_slot": awaiting}}


class FillerFill(unittest.TestCase):
    def test_filler_reply_goes_llm_and_binds_grounded(self):
        calls = []

        def chat(system, user):
            calls.append(user)
            return json.dumps({"slots": {"destination": "深圳"}})

        r = make_engine(chat).recognize(
            "去深圳", state=pending("book_flight", "destination", origin="北京"))
        self.assertEqual(len(calls), 1)
        self.assertEqual(r.action, Action.EXECUTE)
        self.assertEqual(r.slots["destination"], "深圳")
        # Ledger keeps raw reply as evidence, value normalized.
        src = r.metadata["slot_sources"]["destination"]
        self.assertEqual(src["raw_span"], "去深圳")
        ledger = r.next_state["context"]["slot_ledger"]["slots"]["destination"]
        self.assertEqual(ledger["value"], "深圳")
        self.assertEqual(ledger["evidence"], "去深圳")

    def test_interjection_plus_open_filler_goes_llm(self):
        calls = []

        def chat(system, user):
            calls.append(user)
            return json.dumps({"slots": {"song": "晴天"}})

        r = make_engine(chat).recognize(
            "嗯就晴天吧", state=pending("play_music", "song"))
        self.assertEqual(len(calls), 1)
        self.assertEqual(r.slots["song"], "晴天")

    def test_suffix_filler_goes_llm(self):
        def chat(system, user):
            return json.dumps({"slots": {"room": "客厅"}})

        r = make_engine(chat).recognize(
            "客厅的", state=pending("control_light", "room"))
        self.assertEqual(r.slots["room"], "客厅")

    def test_closed_strip_must_not_promote_dirty_to_direct(self):
        # 嗯从天津走: stripping 嗯 leaves a 4-char reply that looks
        # clean-short; the 从 residue must still route to LLM fill.
        calls = []

        def chat(system, user):
            calls.append(user)
            return json.dumps({"slots": {"origin": "天津"}})

        r = make_engine(chat).recognize(
            "嗯从天津走", state=pending("book_flight", "origin",
                                        destination="厦门"))
        self.assertEqual(len(calls), 1)
        self.assertEqual(r.slots["origin"], "天津")

    def test_clean_short_reply_binds_without_call(self):
        calls = []

        def chat(system, user):
            calls.append(user)
            return json.dumps({"slots": {}})

        r = make_engine(chat).recognize(
            "深圳", state=pending("book_flight", "destination", origin="北京"))
        self.assertFalse(calls)
        self.assertEqual(r.action, Action.EXECUTE)
        self.assertEqual(r.slots["destination"], "深圳")

    def test_closed_class_strips_without_call(self):
        calls = []

        def chat(system, user):
            calls.append(user)
            return json.dumps({"slots": {}})

        for text in ("嗯深圳", "那个深圳", "啊深圳吧"):
            r = make_engine(chat).recognize(
                text, state=pending("book_flight", "destination", origin="北京"))
            self.assertEqual(r.slots["destination"], "深圳", text)
            self.assertEqual(
                r.metadata["slot_sources"]["destination"]["raw_span"], text)
        self.assertFalse(calls)

    def test_llm_failure_clarifies_not_dirty_bind(self):
        def chat(system, user):
            raise RuntimeError("down")

        r = make_engine(chat).recognize(
            "去深圳", state=pending("book_flight", "destination", origin="北京"))
        self.assertEqual(r.action, Action.CLARIFY)
        self.assertNotIn("destination", r.slots)

    def test_llm_empty_clarifies_not_dirty_bind(self):
        def chat(system, user):
            return json.dumps({"slots": {}})

        r = make_engine(chat).recognize(
            "去深圳", state=pending("book_flight", "destination", origin="北京"))
        self.assertEqual(r.action, Action.CLARIFY)
        self.assertNotIn("destination", r.slots)

    def test_ungrounded_llm_value_clarifies(self):
        def chat(system, user):
            return json.dumps({"slots": {"destination": "深圳市"}})

        r = make_engine(chat).recognize(
            "去深圳", state=pending("book_flight", "destination", origin="北京"))
        self.assertEqual(r.action, Action.CLARIFY)
        self.assertNotIn("destination", r.slots)

    def test_no_llm_degrades_to_closed_strip_bind(self):
        # No backend at all: A-only degradation binds the
        # closed-stripped reply rather than clarify-looping.
        r = make_engine().recognize(
            "嗯深圳", state=pending("book_flight", "destination", origin="北京"))
        self.assertEqual(r.slots["destination"], "深圳")

    def test_async_filler_reply(self):
        async def achat(system, user):
            return json.dumps({"slots": {"destination": "深圳"}})

        engine = Engine(taxonomy(),
                        recognizer=LLMRecognizer(async_chat=achat))
        r = asyncio.run(engine.recognize_async(
            "去深圳", state=pending("book_flight", "destination", origin="北京")))
        self.assertEqual(r.slots["destination"], "深圳")


if __name__ == "__main__":
    unittest.main()
