"""Three generic mechanisms from the first real integration
(xiaobao voice assistant, round 2, 2026-12-21). No business words
in the framework; each mechanism is scenario-independent:

1. LLM compact output mode (default): single-decision JSON,
   verbose keeps candidates+reason; none_of_above expansion and
   unknown semantics unchanged; sync + async.
2. Cross-turn inheritable slots: SlotSpec.inheritable opt-in,
   same-intent fill from the last-turn snapshot before the
   missing judgement, this-turn value wins, cross-intent never.
3. Pure-negation fallthrough guard: "不用调音量啦，现在的声音
   听着刚刚好" lands on unknown instead of penetrating to the
   sibling intent sharing the noun; a replacement command
   ("不用调音量，帮我查天气") recognizes normally.
"""
import asyncio
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intentkit import (
    Action, Engine, IntentSpec, LLMRecognizer, SlotSpec, Taxonomy)
from intentkit.language import pure_negation_span
from intentkit.models import Candidate, RecognitionRequest
from intentkit.recognizers.base import GRAY_ZONE, StageResult


def news_taxonomy():
    return Taxonomy([
        IntentSpec(
            name="search_news", description="搜索新闻",
            examples=["查一下新闻"], keywords=["新闻"],
            slots=[
                SlotSpec(name="topic", description="主题",
                         inheritable=True),
                SlotSpec(name="location", description="地域",
                         inheritable=True),
                SlotSpec(name="top_n", description="条数",
                         type="integer"),
            ]),
        IntentSpec(
            name="play_music", description="播放音乐",
            examples=["放首歌"], keywords=["放歌", "音乐"],
            slots=[SlotSpec(name="topic", description="主题",
                            inheritable=True)]),
    ])


class CompactChat:
    """Answers in the compact shape; records system prompts."""

    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.systems = []

    def __call__(self, system, user):
        self.systems.append(system)
        return json.dumps(self.payloads.pop(0), ensure_ascii=False)


class TestCompactOutput(unittest.TestCase):
    def test_compact_default_prompt_and_parse(self):
        chat = CompactChat([{
            "intent": "search_news", "confidence": 0.92,
            "slots": {"topic": "英伟达"}}])
        engine = Engine(news_taxonomy(),
                        recognizer=LLMRecognizer(chat, routing="off"))
        r = engine.recognize("查一下英伟达的新闻")
        self.assertEqual((r.intent, r.action),
                         ("search_news", Action.EXECUTE))
        self.assertEqual(r.slots.get("topic"), "英伟达")
        self.assertIn('{"intent":"..."', chat.systems[0])
        self.assertNotIn('"candidates"', chat.systems[0])
        top = r.candidates[0]
        self.assertEqual(top.evidence, "")

    def test_compact_unknown(self):
        chat = CompactChat([{
            "intent": "unknown", "confidence": 0.9, "slots": {}}])
        engine = Engine(news_taxonomy(),
                        recognizer=LLMRecognizer(chat, routing="off"))
        r = engine.recognize("今天心情不错")
        self.assertIsNone(r.intent)
        self.assertEqual(r.action, Action.FALLBACK)

    def test_verbose_unchanged(self):
        chat = CompactChat([{
            "candidates": [
                {"intent": "search_news", "confidence": 0.9,
                 "reason": "明确查新闻"},
                {"intent": "unknown", "confidence": 0.1,
                 "reason": ""}],
            "slots": {"topic": "英伟达"}}])
        engine = Engine(
            news_taxonomy(),
            recognizer=LLMRecognizer(
                chat, routing="off", output_mode="verbose"))
        r = engine.recognize("查一下英伟达的新闻")
        self.assertEqual(r.intent, "search_news")
        self.assertIn('"candidates"', chat.systems[0])
        self.assertEqual(r.candidates[0].evidence, "明确查新闻")

    def test_compact_mode_accepts_verbose_answer(self):
        chat = CompactChat([{
            "candidates": [{"intent": "search_news",
                            "confidence": 0.9, "reason": "x"}],
            "slots": {}}])
        engine = Engine(news_taxonomy(),
                        recognizer=LLMRecognizer(chat, routing="off"))
        r = engine.recognize("查新闻")
        self.assertEqual(r.intent, "search_news")

    def test_output_mode_validated(self):
        with self.assertRaises(ValueError):
            LLMRecognizer(lambda s, u: "{}", output_mode="tiny")

    def test_compact_none_of_above_still_expands(self):
        taxonomy = Taxonomy([
            IntentSpec(name=f"intent_{i}", description=f"功能{i}",
                       examples=[f"独特说法{i}xyz"])
            for i in range(12)])

        class FakeCoarse:
            name = "fake_coarse"

            def recognize(self, request, taxonomy):
                return StageResult(
                    candidates=[Candidate(f"intent_{i}", 0.9 - i * 0.01,
                                          self.name)
                                for i in range(5)],
                    decision=GRAY_ZONE,
                    answers={"expand": {
                        "tail": [{"intent": "intent_7",
                                  "score": 0.85}],
                        "min_score": 0.70}})

        chat = CompactChat([
            {"intent": "none_of_above", "confidence": 0.9,
             "slots": {}},
            {"intent": "intent_7", "confidence": 0.92,
             "slots": {}}])
        engine = Engine(
            taxonomy,
            recognizer=LLMRecognizer(chat, routing="off"),
            coarse_retriever=FakeCoarse())
        r = engine.recognize("办理某项业务")
        self.assertEqual((r.intent, r.action),
                         ("intent_7", Action.EXECUTE))
        self.assertEqual(len(chat.systems), 2)

    def test_compact_async(self):
        async def achat(system, user):
            assert '{"intent":"..."' in system
            return json.dumps({
                "intent": "search_news", "confidence": 0.92,
                "slots": {"topic": "英伟达"}}, ensure_ascii=False)

        engine = Engine(
            news_taxonomy(),
            recognizer=LLMRecognizer(async_chat=achat,
                                     routing="off"))
        r = asyncio.run(engine.recognize_async("查一下英伟达的新闻"))
        self.assertEqual((r.intent, r.action),
                         ("search_news", Action.EXECUTE))


class TestInheritableSlots(unittest.TestCase):
    def _engine(self, payloads, **kw):
        chat = CompactChat(payloads)
        return Engine(news_taxonomy(),
                      recognizer=LLMRecognizer(chat, routing="off"),
                      **kw)

    def test_same_intent_followup_inherits_topic(self):
        engine = self._engine([
            {"intent": "search_news", "confidence": 0.92,
             "slots": {"topic": "英伟达"}},
            {"intent": "search_news", "confidence": 0.92,
             "slots": {"location": "国内"}},
        ])
        r1 = engine.recognize("查一下英伟达的新闻")
        self.assertEqual(r1.action, Action.EXECUTE)
        r2 = engine.recognize("只看国内的", state=r1.next_state)
        self.assertEqual(r2.intent, "search_news")
        self.assertEqual(r2.slots.get("topic"), "英伟达")
        self.assertEqual(r2.slots.get("location"), "国内")
        self.assertEqual(
            r2.slot_sources["topic"]["source"], "inherited")

    def test_this_turn_value_wins(self):
        engine = self._engine([
            {"intent": "search_news", "confidence": 0.92,
             "slots": {"topic": "英伟达", "location": "美国"}},
            {"intent": "search_news", "confidence": 0.92,
             "slots": {"topic": "华为"}},
        ])
        r1 = engine.recognize("查英伟达在美国的新闻")
        r2 = engine.recognize("改查华为的新闻", state=r1.next_state)
        self.assertEqual(r2.slots.get("topic"), "华为")
        # Untouched inheritable slot still carries over.
        self.assertEqual(r2.slots.get("location"), "美国")

    def test_cross_intent_never_inherits(self):
        engine = self._engine([
            {"intent": "search_news", "confidence": 0.92,
             "slots": {"topic": "英伟达"}},
            {"intent": "play_music", "confidence": 0.92,
             "slots": {}},
        ])
        r1 = engine.recognize("查一下英伟达的新闻")
        r2 = engine.recognize("放首歌吧", state=r1.next_state)
        self.assertEqual(r2.intent, "play_music")
        self.assertNotIn("topic", r2.slots)

    def test_non_inheritable_slot_not_carried(self):
        engine = self._engine([
            {"intent": "search_news", "confidence": 0.92,
             "slots": {"topic": "英伟达", "top_n": 3}},
            {"intent": "search_news", "confidence": 0.92,
             "slots": {"location": "国内"}},
        ])
        r1 = engine.recognize("查英伟达新闻只要三条")
        r2 = engine.recognize("只看国内的", state=r1.next_state)
        self.assertEqual(r2.slots.get("topic"), "英伟达")
        self.assertNotIn("top_n", r2.slots)

    def test_old_state_without_snapshot_still_reads(self):
        engine = self._engine([
            {"intent": "search_news", "confidence": 0.92,
             "slots": {"location": "国内"}}])
        r = engine.recognize("只看国内的新闻", state={})
        self.assertEqual(r.intent, "search_news")
        self.assertNotIn("topic", r.slots)

    def test_snapshot_stamped_and_expires_after_ttl(self):
        clock = [1_700_000_000.0]
        engine = self._engine([
            {"intent": "search_news", "confidence": 0.92,
             "slots": {"topic": "英伟达"}},
            {"intent": "search_news", "confidence": 0.92,
             "slots": {"location": "国内"}},
        ], state_now_fn=lambda: clock[0])
        r1 = engine.recognize("查一下英伟达的新闻")
        ctx = r1.next_state["context"]
        self.assertEqual(ctx["last_turn_ts"], clock[0])
        clock[0] += 301  # past the 300s freshness TTL
        r2 = engine.recognize("只看国内的", state=r1.next_state)
        self.assertEqual(r2.intent, "search_news")
        self.assertNotIn("topic", r2.slots)

    def test_old_state_without_ts_still_inherits(self):
        engine = self._engine([
            {"intent": "search_news", "confidence": 0.92,
             "slots": {"location": "国内"}}])
        state = {"v": 1, "context": {
            "last_intent": "search_news",
            "last_slots": {"topic": "英伟达"}}}
        r = engine.recognize("只看国内的", state=state)
        self.assertEqual(r.slots.get("topic"), "英伟达")

    def test_cancel_clears_snapshot(self):
        engine = self._engine([
            {"intent": "search_news", "confidence": 0.92,
             "slots": {"location": "国内"}}])
        state = {"v": 1, "context": {
            "pending_confirm": {
                "intent": "search_news",
                "slots": {"topic": "英伟达"},
                "confidence": 0.92},
            "last_intent": "search_news",
            "last_slots": {"topic": "英伟达"},
            "last_turn_ts": 1_700_000_000.0}}
        r1 = engine.recognize("算了", state=state)
        self.assertEqual(
            r1.metadata.get("cancelled_intent"), "search_news")
        ctx = (r1.next_state or {}).get("context") or {}
        for key in ("last_intent", "last_slots", "last_turn_ts"):
            self.assertNotIn(key, ctx)
        r2 = engine.recognize("只看国内的", state=r1.next_state)
        self.assertNotIn("topic", r2.slots)

    def test_slot_spec_round_trip(self):
        spec = SlotSpec(name="topic", inheritable=True)
        self.assertEqual(
            SlotSpec.from_dict(spec.to_dict()).inheritable, True)
        # Default stays out of the dict: old taxonomy JSON
        # round-trips byte-identical.
        self.assertNotIn(
            "inheritable", SlotSpec(name="x").to_dict())
        self.assertFalse(
            SlotSpec.from_dict({"name": "x"}).inheritable)


def volume_taxonomy():
    return Taxonomy([
        IntentSpec(name="volume_up", description="调高音量",
                   examples=["把音量调大"], keywords=["调音量", "音量调大"]),
        IntentSpec(name="device_status", description="查询设备状态",
                   examples=["现在声音多大"], keywords=["声音", "音量"]),
        IntentSpec(name="get_weather", description="查询天气",
                   examples=["今天天气怎么样"], keywords=["天气"]),
    ])


class TestPureNegationGuard(unittest.TestCase):
    def test_span_detection(self):
        self.assertIsNotNone(pure_negation_span(
            "不用调音量啦，现在的声音听着刚刚好"))
        self.assertIsNone(pure_negation_span(
            "不用调音量，帮我查一下天气"))
        self.assertIsNone(pure_negation_span("别忘了提醒我开会"))
        self.assertIsNone(pure_negation_span("把音量调大一点"))

    def test_sibling_fallthrough_suppressed(self):
        engine = Engine(volume_taxonomy())
        r = engine.recognize("不用调音量啦，现在的声音听着刚刚好")
        self.assertIsNone(r.intent)
        self.assertEqual(r.action, Action.FALLBACK)
        self.assertIn("negation_guard",
                      [t.stage for t in r.trace])

    def test_replacement_command_recognizes(self):
        engine = Engine(volume_taxonomy())
        r = engine.recognize("不用调音量了，帮我查一下天气")
        self.assertEqual(r.intent, "get_weather")

    def test_plain_command_unaffected(self):
        engine = Engine(volume_taxonomy())
        r = engine.recognize("把音量调大一点")
        self.assertEqual(r.intent, "volume_up")

    def test_llm_path_sibling_suppressed(self):
        # No rule evidence: the guard falls back to taxonomy
        # keywords inside the negated clause.
        chat = CompactChat([{
            "intent": "device_status", "confidence": 0.92,
            "slots": {}}])
        engine = Engine(
            volume_taxonomy(),
            recognizer=LLMRecognizer(chat, routing="off"))
        r = engine.recognize("不用调音量啦，现在的声音听着刚刚好")
        self.assertIsNone(r.intent)
        self.assertEqual(r.action, Action.FALLBACK)


class TestNegationAsciiPhraseFloor(unittest.TestCase):
    """Taxonomy-scan evidence bar: pure-ASCII keyword/example
    needs >= 3 chars; a 2-char ASCII keyword ("FM") must not
    arm the guard, a 3-char one ("GPS") must."""

    def _engine(self, keyword):
        taxonomy = Taxonomy([
            IntentSpec(name="play_radio", description="播放收音机",
                       examples=["打开收音机"], keywords=[keyword]),
            IntentSpec(name="device_status",
                       description="查询设备状态",
                       examples=["现在声音多大"],
                       keywords=["声音", "音量"]),
        ])
        chat = CompactChat([{
            "intent": "device_status", "confidence": 0.92,
            "slots": {}}])
        return Engine(
            taxonomy,
            recognizer=LLMRecognizer(chat, routing="off"))

    def test_two_char_ascii_keyword_does_not_arm_guard(self):
        r = self._engine("FM").recognize(
            "不用FM啦，现在的声音听着刚刚好")
        self.assertEqual(r.intent, "device_status")

    def test_three_char_ascii_keyword_arms_guard(self):
        r = self._engine("GPS").recognize(
            "不用GPS啦，现在的声音听着刚刚好")
        self.assertIsNone(r.intent)
        self.assertEqual(r.action, Action.FALLBACK)


if __name__ == "__main__":
    unittest.main()
