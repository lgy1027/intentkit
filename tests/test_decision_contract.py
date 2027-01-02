"""End-to-end contracts for selection, scoped decisions and backend failures."""
import asyncio
import json
import unittest

from intentkit import Engine, IntentSpec, SlotSpec, Taxonomy
from intentkit.adapters import Dispatcher
from intentkit.models import Action, Candidate
from intentkit.recognizers.base import GRAY_ZONE, StageResult
from intentkit.recognizers.llm import LLMRecognizer
from intentkit.taxonomy import NONE_OF_ABOVE


class Ranked:
    def __init__(self, *scores):
        self.scores = scores

    def recognize(self, request, taxonomy):
        return StageResult(
            candidates=[Candidate(n, score, "mock") for n, score in self.scores],
            decision=GRAY_ZONE, answers={"expand": {"tail": [{"intent": "beta", "score": 0.5}], "min_score": 0.3}},
        )


def taxonomy(**beta):
    return Taxonomy([IntentSpec(name="alpha", description="alpha"),
                     IntentSpec(name="beta", description="beta", **beta)])


class DecisionContract(unittest.TestCase):
    def ambiguous(self, **beta):
        engine = Engine(taxonomy(**beta), recognizer=Ranked(("alpha", .81), ("beta", .80)))
        first = engine.recognize("request")
        self.assertEqual(first.action, Action.CLARIFY)
        self.assertEqual(first.next_state["context"]["clarify_kind"], "disambiguation")
        return engine, first.next_state

    def test_explicit_choice_and_unclear_reply(self):
        engine, state = self.ambiguous()
        calls = []
        dispatcher = Dispatcher({"alpha": lambda *_: self.fail("wrong handler"),
                                 "beta": lambda r, _: calls.append(r.intent)},
                                clarify=lambda *_: None)
        unclear = engine.recognize("随便", state=state)
        self.assertEqual(unclear.action, Action.CLARIFY)
        dispatcher.dispatch_all(unclear)
        # Each answer form gets a fresh clarify chain: replaying
        # one clarify state executes at most once (高3 lineage).
        for answer in ("第二个", "beta", "second one"):
            fresh_engine, fresh_state = self.ambiguous()
            fresh_unclear = fresh_engine.recognize("随便", state=fresh_state)
            dispatcher.dispatch_all(
                fresh_engine.recognize(answer, state=fresh_unclear.next_state))
        self.assertEqual(calls, ["beta"] * 3)
        engine, state = self.ambiguous()
        self.assertEqual(engine.recognize("第一个", state=state).intent, "alpha")
        engine, state = self.ambiguous()
        denied = engine.recognize("第二个", state=state, allowed_intents=["alpha"])
        self.assertEqual(denied.action, Action.FALLBACK)

    def test_selection_preserves_required_slots_and_confirm_gate(self):
        engine, state = self.ambiguous(risk="high", slots=[
            SlotSpec(name="item", required=True, free_text=True)])
        fill = engine.recognize("第二个", state=state)
        self.assertEqual(fill.next_state["context"]["clarify_kind"], "slot_fill")
        confirm = engine.recognize("widget", state=fill.next_state)
        self.assertEqual((confirm.action, confirm.intent), (Action.CONFIRM, "beta"))
        self.assertEqual(confirm.slots, {"item": "widget"})
        engine, state = self.ambiguous(risk="high")
        self.assertEqual(engine.recognize("beta", state=state).action, Action.CONFIRM)

    def test_disambiguation_precedes_slot_fill(self):
        tax = Taxonomy([
            IntentSpec(name="alpha", description="alpha", slots=[
                SlotSpec(name="value", required=True, free_text=True)]),
            IntentSpec(name="beta", description="beta"),
        ])
        engine = Engine(tax, recognizer=Ranked(("alpha", .81), ("beta", .80)))
        first = engine.recognize("request")
        self.assertIn("beta", first.clarify_question)
        self.assertEqual(first.next_state["context"]["clarify_kind"], "disambiguation")
        second = engine.recognize("第二个", state=first.next_state)
        self.assertEqual((second.intent, second.action, second.slots), ("beta", Action.EXECUTE, {}))

    def test_low_confidence_requires_affirmation(self):
        engine = Engine(taxonomy(), recognizer=Ranked(("alpha", .6)))
        state = engine.recognize("request").next_state
        self.assertEqual(state["context"]["clarify_kind"], "intent_confirmation")
        for answer in ("不是", "不要", "取消"):
            result = engine.recognize(answer, state=state)
            self.assertEqual((result.action, result.next_state), (Action.FALLBACK, {}))
        self.assertEqual(engine.recognize("随便", state=state).action, Action.CLARIFY)
        self.assertEqual(engine.recognize("是的", state=state).action, Action.EXECUTE)
        del state["context"]["clarify_kind"]
        reset = engine.recognize("是的", state=state)
        self.assertEqual(reset.metadata["state_rejected_reason"], "malformed")
        self.assertNotEqual(reset.action, Action.EXECUTE)

    def test_scoped_scores_and_questions(self):
        for forbidden, score, expected in ((.98, .10, Action.FALLBACK), (.62, .60, Action.CLARIFY)):
            coarse = Ranked(("alpha", forbidden), ("beta", score))
            engine = Engine(taxonomy(), coarse_retriever=coarse, retrieval_min_tools=1)
            result = engine.recognize("request", allowed_intents=["beta"])
            self.assertEqual((result.action, result.confidence), (expected, score))
            self.assertEqual([c.intent for c in result.candidates], ["beta"])
            self.assertNotIn("alpha", result.clarify_question or "")


class BackendParity(unittest.IsolatedAsyncioTestCase):
    async def test_initial_and_expansion_errors(self):
        for expand in (False, True):
            class Backend:
                def recognize(self, request, taxonomy,
                              restrict_to=None, _expand=expand):
                    if _expand and restrict_to == ["alpha"]:
                        return StageResult(candidates=[Candidate(NONE_OF_ABOVE, .99, "mock")])
                    raise ValueError("backend failed")

                async def recognize_async(self, request, taxonomy, restrict_to=None):
                    return self.recognize(request, taxonomy, restrict_to)

            engine = Engine(taxonomy(), recognizer=Backend(), retrieval_min_tools=1,
                            coarse_retriever=Ranked(("alpha", .85 if expand else .1)))
            for result in (engine.recognize("request"), await engine.recognize_async("request")):
                self.assertEqual(result.action, Action.FALLBACK)
                stage = "expand" if expand else "llm"
                self.assertTrue(any(t.stage == stage and "ValueError" in t.detail for t in result.trace))

    async def test_handled_llm_error_does_not_restore_rejected_shortlist(self):
        calls = []

        def chat(system, user):
            calls.append(user)
            if len(calls) % 2 == 1:
                return json.dumps({"intent": NONE_OF_ABOVE, "confidence": .99})
            raise RuntimeError("unavailable")

        async def async_chat(system, user):
            return chat(system, user)

        engine = Engine(taxonomy(), retrieval_min_tools=1,
                        coarse_retriever=Ranked(("alpha", .89)),
                        recognizer=LLMRecognizer(chat=chat, async_chat=async_chat))
        for result in (engine.recognize("request"), await engine.recognize_async("request")):
            self.assertEqual(result.action, Action.FALLBACK)
            self.assertTrue(any(t.stage == "expand" and "empty" in t.detail for t in result.trace))
        self.assertEqual(len(calls), 4)

    async def test_cancellation_propagates(self):
        class Cancel:
            async def recognize_async(self, request, taxonomy):
                raise asyncio.CancelledError

        with self.assertRaises(asyncio.CancelledError):
            await Engine(taxonomy(), recognizer=Cancel()).recognize_async("request")
