"""P1 minimal补强 (Gemini定稿): Top-K none_of_above expansion +
same-type entity correction. Queue dependency execution is
explicitly out of scope (docs/PIPELINE.md boundary note).

Expansion paths: (1) none + Rank6 clears plugin bar -> one
incremental Rank6-10 call; (2) Rank6 below bar -> no expand;
(3) <=5 ranked (no tail) -> no expand; (4) second none ->
unknown, never a third call / forced Top-K pick.

Correction cases: (1) collecting single-slot atomic overwrite;
(2) pending-confirm overwrite re-confirms; (3) strong new-action
signal blocks overwrite; (4) multiple filled same-type slots
unmarked -> clarify, named -> overwrite that one only.
"""
import asyncio
import json
import sys
import unittest
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intentkit import (
    Action, Engine, IntentSpec, LLMRecognizer, SlotSpec, Taxonomy)
from intentkit.models import Candidate, RecognitionRequest
from intentkit.recognizers.base import GRAY_ZONE, StageResult
from intentkit.recognizers.plugins import BM25Recognizer

FIXED_NOW = lambda: datetime(2026, 12, 13, 9, 0)  # noqa: E731


def trace_text(result):
    return " | ".join(t.detail for t in result.trace)


# ---------------------------------------------------------- expansion
def expand_taxonomy(n=12):
    return Taxonomy([
        IntentSpec(name=f"intent_{i}", description=f"功能{i}说明",
                   examples=[f"独特说法{i}xyz"], keywords=[])
        for i in range(n)])


class FakeCoarse:
    name = "fake_coarse"

    def __init__(self, tail_scores, min_score=0.70):
        self.tail_scores = tail_scores
        self.min_score = min_score

    def recognize(self, request, taxonomy):
        candidates = [
            Candidate(f"intent_{i}", 0.90 - i * 0.01, self.name)
            for i in range(5)]
        tail = [{"intent": f"intent_{5 + i}", "score": score}
                for i, score in enumerate(self.tail_scores)]
        return StageResult(
            candidates=candidates, decision=GRAY_ZONE,
            answers={"expand": {"tail": tail,
                                "min_score": self.min_score}})


class ScriptedChat:
    def __init__(self, intents):
        self.intents = list(intents)
        self.prompts = []

    def __call__(self, system, user):
        self.prompts.append(user)
        intent = self.intents.pop(0)
        return json.dumps({
            "candidates": [{"intent": intent, "confidence": 0.92}],
            "slots": {}})


def expand_engine(chat, coarse):
    return Engine(
        expand_taxonomy(),
        recognizer=LLMRecognizer(chat, routing="off"),
        coarse_retriever=coarse)


class TestNoneOfAboveExpand(unittest.TestCase):
    def test_expand_once_incremental_tail_only(self):
        chat = ScriptedChat(["none_of_above", "intent_7"])
        engine = expand_engine(
            chat, FakeCoarse([0.80, 0.78, 0.75, 0.72, 0.71]))
        r = engine.recognize("办理某项业务")
        self.assertEqual((r.intent, r.action),
                         ("intent_7", Action.EXECUTE))
        self.assertEqual(len(chat.prompts), 2)
        # Incremental call sees ONLY Rank 6-10 (+ none_of_above exit).
        self.assertIn("- intent_7:", chat.prompts[1])
        self.assertIn("- intent_5:", chat.prompts[1])
        self.assertNotIn("- intent_0:", chat.prompts[1])
        self.assertIn("none_of_above", chat.prompts[0])
        self.assertIn("expanded=true", trace_text(r))

    def test_rank6_below_threshold_no_expand(self):
        chat = ScriptedChat(["none_of_above"])
        engine = expand_engine(chat, FakeCoarse([0.50, 0.48]))
        r = engine.recognize("办理某项业务")
        self.assertEqual(len(chat.prompts), 1)
        self.assertIsNone(r.intent)
        self.assertIn(r.action, (Action.FALLBACK, Action.CLARIFY))
        self.assertIn(
            "expand_skip_reason=rank_k1_below_threshold", trace_text(r))

    def test_candidates_le_5_no_expand(self):
        chat = ScriptedChat(["none_of_above"])
        engine = expand_engine(chat, FakeCoarse([]))
        r = engine.recognize("办理某项业务")
        self.assertEqual(len(chat.prompts), 1)
        self.assertIsNone(r.intent)
        self.assertIn(
            "expand_skip_reason=candidates_le_k", trace_text(r))

    def test_second_none_lands_unknown_no_third_call(self):
        chat = ScriptedChat(["none_of_above", "none_of_above"])
        engine = expand_engine(chat, FakeCoarse([0.85, 0.80]))
        r = engine.recognize("办理某项业务")
        self.assertEqual(len(chat.prompts), 2)
        self.assertIsNone(r.intent)
        self.assertIn(r.action, (Action.FALLBACK, Action.CLARIFY))
        self.assertNotIn(
            "none_of_above",
            [c.intent for c in r.candidates])
        self.assertIn("second none_of_above", trace_text(r))

    def test_normal_pick_never_expands(self):
        chat = ScriptedChat(["intent_2"])
        engine = expand_engine(chat, FakeCoarse([0.85]))
        r = engine.recognize("办理某项业务")
        self.assertEqual(r.intent, "intent_2")
        self.assertEqual(len(chat.prompts), 1)
        self.assertNotIn("expanded=true", trace_text(r))

    def test_expand_async_parity(self):
        prompts = []
        answers = iter(["none_of_above", "intent_6"])

        async def achat(system, user):
            prompts.append(user)
            return json.dumps({
                "candidates": [{"intent": next(answers),
                                "confidence": 0.92}],
                "slots": {}})

        engine = Engine(
            expand_taxonomy(),
            recognizer=LLMRecognizer(async_chat=achat, routing="off"),
            coarse_retriever=FakeCoarse([0.85, 0.80]))
        r = asyncio.run(engine.recognize_async("办理某项业务"))
        self.assertEqual(r.intent, "intent_6")
        self.assertEqual(len(prompts), 2)
        self.assertIn("expanded=true", trace_text(r))

    def test_bm25_plugin_supplies_expand_tail(self):
        tax = Taxonomy([
            IntentSpec(name=f"intent_{i}",
                       description=f"业务功能{i}",
                       examples=[f"办理业务{i}"])
            for i in range(12)])
        stage = BM25Recognizer().recognize(
            RecognitionRequest(text="办理业务"), tax)
        expand = stage.answers["expand"]
        self.assertEqual(len(stage.candidates), 8)
        self.assertEqual(len(expand["tail"]), 4)
        self.assertEqual(expand["min_score"], 1.0)
        tail_names = {t["intent"] for t in expand["tail"]}
        self.assertFalse(
            tail_names & {c.intent for c in stage.candidates})


# ---------------------------------------------------------- correction
def correction_taxonomy():
    return Taxonomy([
        IntentSpec(
            name="transfer_money", description="转账", risk="high",
            examples=["我要转账"], keywords=["转账"],
            slots=[SlotSpec("payee", required=True, free_text=True),
                   SlotSpec("amount", type="money", required=True)]),
        IntentSpec(
            name="book_trip", description="订行程", risk="high",
            examples=["订行程"], keywords=["订行程"],
            slots=[
                SlotSpec("start_date", type="date", required=True,
                         display_name="出发日期"),
                SlotSpec("end_date", type="date", required=True,
                         display_name="结束日期"),
                SlotSpec("city", required=True, free_text=True)]),
        IntentSpec(
            name="query_balance", description="查余额",
            examples=["查余额"], keywords=["余额", "查一下余额"]),
    ])


def collecting(intent, slots, missing):
    return {"v": 1, "context": {
        "active_intent": intent, "slots": slots,
        "missing_slots": missing, "awaiting_slot": missing[0],
        "confidence": 0.92, "origin_text": "原始请求"}}


class TestEntityCorrection(unittest.TestCase):
    def engine(self):
        return Engine(correction_taxonomy(), now_fn=FIXED_NOW)

    def test_collecting_single_slot_atomic_overwrite(self):
        engine = self.engine()
        state = collecting("transfer_money", {"amount": 100}, ["payee"])
        r = engine.recognize("200块", state=state)
        self.assertEqual(r.intent, "transfer_money")
        self.assertEqual(r.action, Action.CLARIFY)  # payee still missing
        self.assertEqual(r.slots.get("amount"), 200)
        self.assertEqual(r.missing_slots, ["payee"])
        self.assertIn("slot_overwritten amount", trace_text(r))
        self.assertEqual(
            r.next_state["context"]["slots"]["amount"], 200)
        self.assertEqual(
            r.slot_sources["amount"]["source"], "user_clarify")

    def test_pending_confirm_overwrite_reconfirms(self):
        engine = self.engine()
        state = {"v": 1, "context": {"pending_confirm": {
            "intent": "transfer_money",
            "slots": {"payee": "张三", "amount": 100},
            "confidence": 0.95}}}
        r = engine.recognize("不是100，是200块", state=state)
        self.assertEqual((r.intent, r.action),
                         ("transfer_money", Action.CONFIRM))
        self.assertEqual(r.slots.get("amount"), 200)
        self.assertEqual(r.slots.get("payee"), "张三")
        self.assertIn("slot_overwritten amount", trace_text(r))
        r2 = engine.recognize("确认", state=r.next_state)
        self.assertEqual(r2.action, Action.EXECUTE)
        self.assertEqual(r2.slots.get("amount"), 200)

    def test_strong_new_action_blocks_overwrite(self):
        engine = self.engine()
        state = collecting("transfer_money", {"amount": 100}, ["payee"])
        r = engine.recognize(
            "帮我查一下余额，顺便把200块转给李四", state=state)
        self.assertNotIn("slot_overwritten", trace_text(r))

    def test_multi_same_type_unmarked_clarifies(self):
        engine = self.engine()
        state = collecting(
            "book_trip",
            {"start_date": "2026-12-14", "end_date": "2026-12-16"},
            ["city"])
        r = engine.recognize("后天", state=state)
        self.assertEqual(r.action, Action.CLARIFY)
        self.assertIn("出发日期", r.clarify_question)
        self.assertIn("结束日期", r.clarify_question)
        # Nothing overwritten.
        self.assertEqual(r.slots.get("start_date"), "2026-12-14")
        self.assertEqual(r.slots.get("end_date"), "2026-12-16")
        self.assertIn("slot_overwrite_ambiguous", trace_text(r))

    def test_multi_same_type_named_overwrites_one(self):
        engine = self.engine()
        state = collecting(
            "book_trip",
            {"start_date": "2026-12-14", "end_date": "2026-12-16"},
            ["city"])
        r = engine.recognize("结束日期改成后天", state=state)
        self.assertEqual(r.slots.get("end_date"), "2026-12-15")
        self.assertEqual(r.slots.get("start_date"), "2026-12-14")
        self.assertIn("slot_overwritten end_date", trace_text(r))

    def test_missing_same_type_is_fill_not_correction(self):
        engine = self.engine()
        state = collecting(
            "book_trip", {"start_date": "2026-12-14", "city": "上海"},
            ["end_date"])
        r = engine.recognize("后天", state=state)
        self.assertEqual(r.slots.get("end_date"), "2026-12-15")
        self.assertEqual(r.slots.get("start_date"), "2026-12-14")
        self.assertNotIn("slot_overwritten", trace_text(r))


if __name__ == "__main__":
    unittest.main()
