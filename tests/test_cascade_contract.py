"""CascadeRecognizer contract: three-state passthrough, no dropped fields.

Regression for the P1 bug where cascade rebuilt StageResult with only
candidates/slots/trace, silently discarding decision/answers/
slots_raw/multi -- so a BM25/bge coarse cascade lost its direct_hit
and its expand tail before the engine ever saw them.
"""
import unittest

from intentkit import IntentSpec, Taxonomy
from intentkit.models import Candidate, RecognitionRequest
from intentkit.recognizers.base import (
    DIRECT_HIT, GRAY_ZONE, LOW_CONFIDENCE, StageResult)
from intentkit.recognizers.plugins.cascade import CascadeRecognizer, Stage

TAX = Taxonomy([IntentSpec(name="alpha", description="alpha"),
                IntentSpec(name="beta", description="beta")])
EXPAND = {"tail": [{"intent": "beta", "score": 0.5}], "min_score": 0.3}


class Fake:
    """One preset StageResult; counts calls so stop/continue is visible."""

    def __init__(self, name, result):
        self.name = name
        self.result = result
        self.calls = 0

    def recognize(self, request, taxonomy):
        self.calls += 1
        return self.result


def run(*stages):
    cascade = CascadeRecognizer(list(stages))
    return cascade.recognize(RecognitionRequest(text="x"), TAX)


def cand(intent="alpha", conf=0.5, source="fake"):
    return Candidate(intent, conf, source)


class TestDecisionPassthrough(unittest.TestCase):
    def test_direct_hit_stops_and_passes_through_below_accept_bar(self):
        # Plugin thresholds are its own: raw 0.30 < accept 0.85 must
        # not be re-judged, and the next stage must not run.
        first = Fake("bm25", StageResult(
            candidates=[cand(conf=0.30)], decision=DIRECT_HIT,
            answers={"expand": EXPAND}, slots={"city": "北京"}))
        second = Fake("bge", StageResult(
            candidates=[cand("beta", 0.99)], decision=DIRECT_HIT))
        result = run(Stage(first), Stage(second))
        self.assertEqual(second.calls, 0)
        self.assertEqual(result.decision, DIRECT_HIT)
        self.assertEqual([c.intent for c in result.candidates], ["alpha"])
        self.assertEqual(result.answers, {"expand": EXPAND})
        self.assertEqual(result.slots, {"city": "北京"})
        self.assertIn("decision=direct_hit", result.trace[0].detail)

    def test_gray_zone_continues_despite_high_raw_score(self):
        first = Fake("bm25", StageResult(
            candidates=[cand(conf=0.99)], decision=GRAY_ZONE))
        second = Fake("bge", StageResult(
            candidates=[cand("beta", 0.60)], decision=GRAY_ZONE))
        result = run(Stage(first), Stage(second))
        self.assertEqual(second.calls, 1)
        self.assertEqual(result.decision, GRAY_ZONE)
        self.assertEqual([c.intent for c in result.candidates], ["beta"])

    def test_gray_then_direct(self):
        first = Fake("bm25", StageResult(
            candidates=[cand(conf=0.40)], decision=GRAY_ZONE,
            answers={"expand": EXPAND, "keep": 1},
            slots={"city": "北京", "date": "明天"}))
        second = Fake("bge", StageResult(
            candidates=[cand("beta", 0.35)], decision=DIRECT_HIT,
            answers={"expand": {"tail": [], "min_score": 0.1}},
            slots={"city": "上海"}))
        third = Fake("llm", StageResult(candidates=[cand(conf=0.99)]))
        result = run(Stage(first), Stage(second), Stage(third))
        self.assertEqual(third.calls, 0)
        self.assertEqual(result.decision, DIRECT_HIT)
        self.assertEqual([c.intent for c in result.candidates], ["beta"])
        # answers merge across stages (funnel guidance); slots are
        # session-isolated: the deciding stage's slots replace the
        # earlier stage's, never merge across the boundary.
        self.assertEqual(result.answers["expand"],
                         {"tail": [], "min_score": 0.1})
        self.assertEqual(result.answers["keep"], 1)
        self.assertEqual(result.slots, {"city": "上海"})
        self.assertIn("decision=gray_zone", result.trace[0].detail)
        self.assertIn("decision=direct_hit", result.trace[1].detail)

    def test_low_confidence_empty_candidates_expand_tail(self):
        # BM25 low_confidence shape: no candidates, decision + expand
        # tail in answers. Neither may be dropped for being empty.
        only = Fake("bm25", StageResult(
            decision=LOW_CONFIDENCE, answers={"expand": EXPAND}))
        result = run(Stage(only))
        self.assertEqual(result.decision, LOW_CONFIDENCE)
        self.assertEqual(result.candidates, [])
        self.assertEqual(result.answers, {"expand": EXPAND})
        self.assertIn("decision=low_confidence", result.trace[0].detail)

    def test_low_confidence_continues_last_decision_wins(self):
        first = Fake("bm25", StageResult(
            decision=LOW_CONFIDENCE, answers={"expand": EXPAND}))
        second = Fake("bge", StageResult(
            candidates=[cand(conf=0.55)], decision=GRAY_ZONE))
        result = run(Stage(first), Stage(second))
        self.assertEqual(result.decision, GRAY_ZONE)
        self.assertEqual([c.intent for c in result.candidates], ["alpha"])
        self.assertEqual(result.answers, {"expand": EXPAND})

    def test_low_confidence_preserves_earlier_gray_topk(self):
        # Arbitration (2026-12-25): low_confidence means "cannot
        # narrow", not "earlier narrowing was wrong". Erasing the
        # BM25 Top-K because bge fell below its gray floor sent
        # the LLM the full scope and broke the funnel; the gray
        # conclusion and its expand tail stand.
        first = Fake("bm25", StageResult(
            candidates=[cand(conf=0.40)], decision=GRAY_ZONE))
        second = Fake("bge", StageResult(
            decision=LOW_CONFIDENCE, answers={"expand": EXPAND}))
        result = run(Stage(first), Stage(second))
        self.assertEqual(result.decision, GRAY_ZONE)
        self.assertEqual([c.intent for c in result.candidates],
                         ["alpha"])
        self.assertEqual(result.answers, {"expand": EXPAND})


class TestFieldMerging(unittest.TestCase):
    def test_slots_session_isolated_and_multi_merge(self):
        first = Fake("s1", StageResult(
            candidates=[cand(conf=0.40)], decision=GRAY_ZONE,
            slots={"when": "2026-12-25T15:00", "city": "北京"},
            slots_raw={"when": "明天下午三点", "city": "北京"},
            multi=True))
        second = Fake("s2", StageResult(
            candidates=[cand("beta", 0.60)], decision=GRAY_ZONE,
            slots={"when": "2026-12-26T15:00"},
            slots_raw={"when": "后天下午三点"},
            multi=False))
        result = run(Stage(first), Stage(second))
        # Session isolation: stage1's city (extracted under alpha)
        # must not feed stage2's beta conclusion.
        self.assertEqual(result.slots, {"when": "2026-12-26T15:00"})
        self.assertEqual(result.slots_raw, {"when": "后天下午三点"})
        # multi is a detection: a later stage not seeing it does not
        # un-see the earlier one.
        self.assertTrue(result.multi)


class TestLegacyOrdinaryStages(unittest.TestCase):
    def test_accept_bar_stops(self):
        first = Fake("rule", StageResult(candidates=[
            cand(conf=0.90), cand("beta", 0.50)]))
        second = Fake("llm", StageResult(candidates=[cand("beta", 0.99)]))
        result = run(Stage(first, accept_confidence=0.85,
                           accept_margin=0.10),
                     Stage(second))
        self.assertEqual(second.calls, 0)
        self.assertIsNone(result.decision)
        self.assertEqual([c.intent for c in result.candidates],
                         ["alpha", "beta"])
        self.assertIn("decision=None", result.trace[0].detail)

    def test_below_accept_bar_or_margin_continues(self):
        weak = Fake("rule", StageResult(candidates=[cand(conf=0.50)]))
        close = Fake("mid", StageResult(candidates=[
            cand(conf=0.90), cand("beta", 0.85)]))
        last = Fake("llm", StageResult(
            candidates=[cand("beta", 0.70)],
            slots={"order_id": "A123"}, slots_raw={"order_id": "A123"},
            multi=True))
        result = run(Stage(weak, accept_confidence=0.85),
                     Stage(close, accept_confidence=0.85,
                           accept_margin=0.10),
                     Stage(last, accept_confidence=0.0))
        self.assertEqual((weak.calls, close.calls, last.calls), (1, 1, 1))
        self.assertIsNone(result.decision)
        self.assertEqual([c.intent for c in result.candidates], ["beta"])
        self.assertEqual(result.slots, {"order_id": "A123"})
        self.assertEqual(result.slots_raw, {"order_id": "A123"})
        self.assertTrue(result.multi)

    def test_gray_then_ordinary_keeps_last_decision(self):
        first = Fake("bm25", StageResult(
            candidates=[cand(conf=0.40)], decision=GRAY_ZONE,
            answers={"expand": EXPAND}))
        second = Fake("llm", StageResult(candidates=[cand(conf=0.95)]))
        result = run(Stage(first), Stage(second, accept_confidence=0.85))
        self.assertEqual(result.decision, GRAY_ZONE)
        self.assertEqual(result.answers, {"expand": EXPAND})
        self.assertEqual([c.intent for c in result.candidates], ["alpha"])


if __name__ == "__main__":
    unittest.main()
