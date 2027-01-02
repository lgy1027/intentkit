"""Step B mechanism tests: coarse-plugin contract + engine routing.

Covers the five 定稿 points: scope-before-truncation, seed
fingerprint index key, three-state owned by plugin with engine
downgrade-only, stateless plugins + exception downgrade, BM25
never direct_hit.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intentkit import Engine, IntentSpec, LLMRecognizer, Taxonomy
from intentkit.models import Candidate, RecognitionRequest
from intentkit.recognizers.base import (
    DIRECT_HIT, GRAY_ZONE, LOW_CONFIDENCE, StageResult)
from intentkit.recognizers.plugins import (
    BM25Recognizer, DecisionModelRecognizer, EmbeddingRecognizer)
from intentkit.recognizers.plugins.bm25 import tokenize


def make_taxonomy(n=12, high_risk=None):
    specs = []
    for i in range(n):
        specs.append(IntentSpec(
            name=f"intent_{i}", display_name=f"功能{i}",
            description=f"功能{i}说明",
            examples=[f"请办理第{i}号业务"],
            keywords=["business"],
            risk="high" if f"intent_{i}" == high_risk else "low"))
    return Taxonomy(specs)


def char_embed(texts):
    alphabet = "请办理第号业务吧0123456789说明"
    return [[float(t.count(ch)) for ch in alphabet] for t in texts]


class CountingLLM:
    def __init__(self, intent="intent_1"):
        self.calls = []
        self.intent = intent

    def __call__(self, system, user):
        self.calls.append(user)
        return ('{"intent": "%s", "confidence": 0.9, "slots": {}}'
                % self.intent)


class TestScopeBeforeTruncation(unittest.TestCase):
    def test_embedding_crops_before_topk(self):
        tax = make_taxonomy()
        rec = EmbeddingRecognizer(char_embed, top_k=3)
        req = RecognitionRequest(
            text="办理第5号业务吧",
            allowed_intents=("intent_5", "intent_6"))
        stage = rec.recognize(req, tax)
        self.assertTrue(stage.candidates)
        self.assertTrue(all(c.intent in ("intent_5", "intent_6")
                            for c in stage.candidates))
        self.assertEqual(stage.candidates[0].intent, "intent_5")

    def test_bm25_crops_before_topk(self):
        tax = make_taxonomy()
        rec = BM25Recognizer(top_k=3)
        req = RecognitionRequest(
            text="办理第5号业务吧", allowed_intents=("intent_6",))
        stage = rec.recognize(req, tax)
        self.assertTrue(all(c.intent == "intent_6"
                            for c in stage.candidates))

    def test_decision_criteria_cropped(self):
        seen = {}

        def client(state, questions):
            seen.update(questions["intent"]["criteria"])
            return {"intent": {"choice": "intent_5",
                               "probabilities": {"intent_5": 0.9},
                               "confidence": 0.9}}

        rec = DecisionModelRecognizer(client)
        req = RecognitionRequest(
            text="x", allowed_intents=("intent_5", "intent_6"))
        rec.recognize(req, make_taxonomy())
        self.assertEqual(set(seen), {"intent_5", "intent_6", "unknown"})


class TestSeedFingerprint(unittest.TestCase):
    def test_examples_change_rebuilds_same_object(self):
        calls = []

        def embed(texts):
            calls.append(list(texts))
            return char_embed(texts)

        tax = make_taxonomy(3)
        rec = EmbeddingRecognizer(embed)
        rec.recognize(RecognitionRequest(text="办理第1号业务吧"), tax)
        n1 = len(calls)
        rec.recognize(RecognitionRequest(text="办理第1号业务吧"), tax)
        # Second call: only the query embed, no index rebuild.
        self.assertEqual(len(calls), n1 + 1)
        self.assertEqual(len(calls[-1]), 1)
        # Mutate examples on the SAME taxonomy object: fingerprint
        # must catch it (id(taxonomy) would not).
        tax.get("intent_1").examples = ["完全不同的说法"]
        rec.recognize(RecognitionRequest(text="完全不同的说法"), tax)
        self.assertTrue(any("完全不同的说法" in batch
                            for batch in calls[n1 + 1:]))

    def test_no_examples_falls_back_name_description(self):
        tax = Taxonomy([IntentSpec(name="book_flight",
                                   description="预订机票航班")])
        rec = EmbeddingRecognizer(
            lambda texts: [[float("机票" in t), float("航班" in t)] for t in texts])
        stage = rec.recognize(
            RecognitionRequest(text="预订机票"), tax)
        self.assertEqual(stage.candidates[0].intent, "book_flight")


class TestThreeStateEngineRouting(unittest.TestCase):
    def _engine(self, coarse, llm, taxonomy=None):
        return Engine(taxonomy or make_taxonomy(),
                      recognizer=LLMRecognizer(llm),
                      coarse_retriever=coarse)

    def test_direct_hit_skips_llm(self):
        llm = CountingLLM()
        coarse = EmbeddingRecognizer(
            char_embed, direct_threshold=0.5, direct_margin=0.0)
        r = self._engine(coarse, llm).recognize("办理第3号业务吧")
        self.assertEqual(llm.calls, [])
        self.assertEqual(r.intent, "intent_3")
        self.assertTrue(any(t.stage == "step2"
                            and "direct_hit" in t.detail
                            for t in r.trace))

    def test_direct_missing_not_said_llm_decides_clarifies(self):
        # Per-scenario split: slotted coarse direct nominates,
        # LLM decides; missing slot still clarifies.
        from intentkit import SlotSpec
        tax = make_taxonomy()
        tax.get("intent_3").slots = [
            SlotSpec("room", required=True)]
        llm = CountingLLM("intent_3")
        coarse = EmbeddingRecognizer(
            char_embed, direct_threshold=0.5, direct_margin=0.0)
        r = self._engine(coarse, llm, tax).recognize("请办理第3号业务")
        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(r.action.value, "clarify")
        self.assertEqual(r.missing_slots, ["room"])

    def test_gray_zone_restricts_llm_to_topk(self):
        llm = CountingLLM("intent_3")
        coarse = EmbeddingRecognizer(
            char_embed, direct_threshold=1.1, gray_threshold=0.1)
        r = self._engine(coarse, llm).recognize("办理第3号业务吧")
        self.assertEqual(len(llm.calls), 1)
        self.assertIn("intent_3", llm.calls[0])
        self.assertNotIn("intent_11", llm.calls[0])
        self.assertTrue(any("gray_zone" in t.detail for t in r.trace))

    def test_low_confidence_embedding_still_limits_the_prompt(self):
        import asyncio

        for k in (3, 5, 8):
            with self.subTest(k=k):
                llm = CountingLLM("intent_499")
                coarse = EmbeddingRecognizer(
                    char_embed, top_k=k, direct_threshold=1.1, gray_threshold=1.1)
                engine = self._engine(coarse, llm, make_taxonomy(500))
                for result in (engine.recognize("办理第3号业务吧"),
                               asyncio.run(engine.recognize_async("办理第3号业务吧"))):
                    self.assertNotEqual(result.action.value, "execute")
                    self.assertTrue(any("low_confidence" in t.detail for t in result.trace))
                self.assertEqual(len(llm.calls), 2)
                for user in llm.calls:
                    self.assertEqual(user.count("- intent_"), k)
                    self.assertNotIn("- intent_499:", user)
                    self.assertIn("none_of_above", user)
                    self.assertIn("unknown", user)

    def test_empty_or_broken_embedding_does_not_send_full_catalog(self):
        def broken(texts):
            raise RuntimeError("unavailable")

        for embed in (broken, lambda ts: [[0.0] for _ in ts],
                      lambda ts: [[float("nan")] for _ in ts],
                      lambda ts: [[float(t != "找不到")] for t in ts]):
            llm = CountingLLM()
            r = self._engine(EmbeddingRecognizer(embed), llm).recognize("找不到")
            self.assertEqual(r.action.value, "fallback")
            self.assertEqual(llm.calls, [])

    def test_plugin_opt_in_veto_whitelist_and_nominee_share_cap(self):
        from intentkit.models import AUTHORITY_VETO
        class Ranked:
            name = "ranked"
            bounded_top_k = 2

            def recognize(self, request, taxonomy):
                return StageResult([
                    Candidate("intent_0", .3),  # disallowed
                    Candidate("intent_1", .2, authority=AUTHORITY_VETO),
                    Candidate("intent_2", .15), Candidate("intent_3", .1),
                ], decision=LOW_CONFIDENCE)

        llm = CountingLLM("unknown")
        engine = Engine(make_taxonomy(), recognizer=LLMRecognizer(llm),
                        coarse_retriever=Ranked(), escalate_multi=True)
        r = engine.recognize("请办理第9号业务",
                             allowed_intents=[f"intent_{i}" for i in range(1, 12)])
        self.assertEqual(r.action.value, "fallback")
        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(llm.calls[0].count("- intent_"), 2)
        self.assertIn("- intent_9:", llm.calls[0])
        self.assertIn("- intent_2:", llm.calls[0])

    def test_expansion_requires_explicit_budget_for_ranker(self):
        for budget, expected in ((None, 1), (1, 1), (2, 2)):
            llm = CountingLLM("none_of_above")
            rec = EmbeddingRecognizer(char_embed, top_k=3,
                                       direct_threshold=1.1, gray_threshold=0.0)
            engine = Engine(make_taxonomy(), recognizer=LLMRecognizer(llm),
                            coarse_retriever=rec, max_llm_calls=budget)
            r = engine.recognize("办理第3号业务吧")
            self.assertEqual(r.action.value, "fallback")
            self.assertEqual(len(llm.calls), expected)
            self.assertTrue(all(p.count("- intent_") <= 3 for p in llm.calls))

    def test_high_risk_direct_complete_skips_review_to_confirm(self):
        # Step C gate: wide margin + no consult + slots complete
        # -> straight to confirm, no LLM review, never execute.
        llm = CountingLLM("intent_3")
        coarse = EmbeddingRecognizer(
            char_embed, direct_threshold=0.5, direct_margin=0.0)
        tax = make_taxonomy(high_risk="intent_3")
        r = self._engine(coarse, llm, tax).recognize("办理第3号业务吧")
        self.assertEqual(llm.calls, [])
        self.assertEqual(r.action.value, "confirm")

    def test_plugin_exception_downgrades_low(self):
        class Boom:
            name = "boom"

            def recognize(self, request, taxonomy):
                raise RuntimeError("model down")

        llm = CountingLLM("intent_11")
        r = self._engine(Boom(), llm).recognize("办理第3号业务吧")
        self.assertEqual(len(llm.calls), 1)
        self.assertIn("intent_11", llm.calls[0])  # full scope
        self.assertTrue(any("low_confidence" in t.detail
                            for t in r.trace))

    def test_leaked_disallowed_post_filtered_with_warning(self):
        class Leaky:
            name = "leaky"

            def recognize(self, request, taxonomy):
                return StageResult(
                    candidates=[Candidate("intent_9", 0.99, "leaky"),
                                Candidate("intent_3", 0.9, "leaky")],
                    decision=DIRECT_HIT)

        llm = CountingLLM("intent_3")
        engine = self._engine(Leaky(), llm)
        r = engine.recognize(
            "办理第3号业务吧",
            allowed_intents=[f"intent_{i}" for i in range(12)
                             if i != 9])
        # Runner-up must not inherit DIRECT_HIT (2026-12-24):
        # degrade to LLM review, which selects intent_3.
        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(r.intent, "intent_3")
        self.assertTrue(any("WARNING" in t.detail for t in r.trace))

    def test_small_scope_coarse_gate_only(self):
        # Below retrieval_min_tools the funnel is skipped (LLM sees
        # full scope, no direct tool hit) but lightweight scoring
        # still runs for the UNKNOWN/chitchat gate.
        seen = []

        class Counting:
            name = "counting"

            def recognize(self, request, taxonomy):
                seen.append(request.text)
                return StageResult(
                    candidates=[Candidate("intent_1", 0.99, "counting")],
                    decision=DIRECT_HIT)

        llm = CountingLLM("intent_1")
        engine = Engine(make_taxonomy(5),
                        recognizer=LLMRecognizer(llm),
                        coarse_retriever=Counting())
        r = engine.recognize("办理第1号业务吧")
        self.assertEqual(len(seen), 1)          # gate scoring ran
        self.assertEqual(len(llm.calls), 1)     # no direct tool hit
        self.assertEqual(r.intent, "intent_1")


class TestBM25(unittest.TestCase):
    def test_tokenize_ascii_and_cjk_bigrams(self):
        self.assertEqual(tokenize("查Order123订单"),
                         ["order123", "查", "订单"])
        self.assertEqual(tokenize("查"), ["查"])

    def test_never_direct_hit(self):
        tax = make_taxonomy()
        stage = BM25Recognizer().recognize(
            RecognitionRequest(text="办理第3号业务吧"), tax)
        self.assertIn(stage.decision, (GRAY_ZONE, LOW_CONFIDENCE))
        self.assertEqual(stage.candidates[0].intent, "intent_3")

    def test_no_overlap_unknown_direct(self):
        stage = BM25Recognizer().recognize(
            RecognitionRequest(text="zzzz qqqq"), make_taxonomy())
        self.assertEqual(stage.decision, DIRECT_HIT)
        self.assertEqual(stage.candidates[0].intent, "unknown")
        # Gate can be disabled back to the old low_confidence path.
        stage = BM25Recognizer(unknown_direct_max_score=None).recognize(
            RecognitionRequest(text="zzzz qqqq"), make_taxonomy())
        self.assertEqual(stage.decision, LOW_CONFIDENCE)


class TestDecisionStateless(unittest.TestCase):
    def test_answers_in_result_not_self(self):
        def client(state, questions):
            return {"intent": {"choice": "intent_1",
                               "probabilities": {"intent_1": 0.9,
                                                 "unknown": 0.1},
                               "confidence": 0.9},
                    "complexity": {"score": 1.2}}

        rec = DecisionModelRecognizer(client)
        stage = rec.recognize(RecognitionRequest(text="x"),
                              make_taxonomy())
        self.assertEqual(stage.answers["complexity"]["score"], 1.2)
        self.assertFalse(hasattr(rec, "last_answers"))
        self.assertEqual(stage.decision, DIRECT_HIT)


if __name__ == "__main__":
    unittest.main()
