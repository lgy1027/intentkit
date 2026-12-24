"""P0 first batch B repro (整体审视 2026-12-24 高2/3/4):

2. Calibrator may swap the candidate set / raise authority
   (veto -> direct, veto -> unspecified then granted direct).
3. Low-risk clarify -> execute does not consume the lineage, so
   forked copies of one clarify state execute twice.
4. lineage/attempts are inherited across intents: a new intent's
   confirm reuses the old lineage (derived confirm_id already
   consumed -> legitimate confirm blocked) and a new clarify
   inherits exhausted attempts.
"""
import copy
import hashlib
import unittest

from intentkit import Engine, IntentSpec, SlotSpec, Taxonomy
from intentkit.context import build_result
from intentkit.models import Action, Candidate
from intentkit.recognizers.base import StageResult


class Backend:
    def __init__(self, *script):
        self.script = list(script)

    def recognize(self, request, taxonomy, restrict_to=None):
        return self.script.pop(0) if self.script else StageResult()


def tax():
    return Taxonomy([
        IntentSpec(name="query_weather", description="查天气", risk="low"),
        IntentSpec(name="play_music", description="播放音乐", risk="low",
                   slots=[SlotSpec("song", required=False)]),
        IntentSpec(name="book_flight", description="订机票", risk="high",
                   slots=[SlotSpec("cabin", required=True,
                                   choices=["economy", "business"],
                                   choice_aliases={
                                       "economy": ["经济舱"],
                                       "business": ["商务舱"]})]),
    ])


class Calibrator:
    def __init__(self, fn):
        self.fn = fn

    def apply(self, candidates):
        return self.fn(candidates)


class TestCalibratorSameSetMonotonic(unittest.TestCase):
    def _engine(self, cands, cal_fn):
        backend = Backend(StageResult(candidates=cands))
        return Engine(tax(), recognizer=backend, fast_path=None,
                      calibrator=Calibrator(cal_fn))

    def test_calibrator_cannot_swap_intent(self):
        engine = self._engine(
            [Candidate("query_weather", 0.9, "mock", authority="direct")],
            lambda cs: [Candidate("play_music", 0.99, "cal",
                                  authority="direct")])
        r = engine.recognize("查天气")
        self.assertNotEqual(r.action, Action.EXECUTE)
        self.assertNotIn("play_music", [c.intent for c in r.candidates])

    def test_calibrator_cannot_raise_veto_to_direct(self):
        engine = self._engine(
            [Candidate("query_weather", 0.99, "mock", authority="veto")],
            lambda cs: [Candidate(c.intent, 0.99, "cal",
                                  authority="direct") for c in cs])
        r = engine.recognize("查天气")
        self.assertNotEqual(r.action, Action.EXECUTE)
        cand = next(c for c in r.candidates
                    if c.intent == "query_weather")
        self.assertEqual(cand.authority, "veto")

    def test_calibrator_cannot_strip_veto_for_grant(self):
        # veto -> None would be re-granted direct by the host grant.
        engine = self._engine(
            [Candidate("query_weather", 0.99, "mock", authority="veto")],
            lambda cs: [Candidate(c.intent, 0.99, "cal") for c in cs])
        r = engine.recognize("查天气")
        self.assertNotEqual(r.action, Action.EXECUTE)

    def test_calibrator_cannot_drop_and_promote_runner_up(self):
        engine = self._engine(
            [Candidate("query_weather", 0.9, "mock", authority="direct"),
             Candidate("play_music", 0.8, "mock",
                       authority="nominate_only")],
            lambda cs: [Candidate("play_music", 0.99, "cal",
                                  authority="direct")])
        r = engine.recognize("查天气")
        self.assertNotEqual(r.action, Action.EXECUTE)
        self.assertEqual({c.intent for c in r.candidates},
                         {"query_weather", "play_music"})

    def test_good_calibrator_still_applies(self):
        engine = self._engine(
            [Candidate("query_weather", 0.9, "mock", authority="direct")],
            lambda cs: [Candidate(c.intent, 0.95, c.source,
                                  authority=c.authority) for c in cs])
        r = engine.recognize("查天气")
        self.assertEqual(r.action, Action.EXECUTE)
        self.assertEqual(r.intent, "query_weather")
        self.assertAlmostEqual(r.confidence, 0.95)


class TestClarifyForkConsumesLineage(unittest.TestCase):
    def test_low_risk_disambiguation_fork_executes_once(self):
        backend = Backend(StageResult(candidates=[
            Candidate("query_weather", 0.90, "mock"),
            Candidate("play_music", 0.86, "mock")]))
        engine = Engine(tax(), recognizer=backend, fast_path=None)
        r1 = engine.recognize("随便来点")
        self.assertEqual(r1.action, Action.CLARIFY)
        a = engine.recognize("2", state=copy.deepcopy(r1.next_state))
        b = engine.recognize("2", state=copy.deepcopy(r1.next_state))
        executes = [r for r in (a, b) if r.action == Action.EXECUTE]
        self.assertEqual(len(executes), 1,
                         f"forked clarify executed {len(executes)} times")
        self.assertEqual(executes[0].intent, "play_music")

    def test_slot_fill_fork_executes_once(self):
        t = Taxonomy([IntentSpec(
            name="order_drink", description="点饮料", risk="low",
            slots=[SlotSpec("size", required=True,
                            choices=["small", "large"],
                            choice_aliases={"small": ["小杯"],
                                            "large": ["大杯"]})])])
        backend = Backend(StageResult(candidates=[
            Candidate("order_drink", 0.9, "mock", authority="direct")]))
        engine = Engine(t, recognizer=backend, fast_path=None)
        r1 = engine.recognize("点饮料")
        self.assertEqual(r1.action, Action.CLARIFY)
        a = engine.recognize("小杯", state=copy.deepcopy(r1.next_state))
        b = engine.recognize("小杯", state=copy.deepcopy(r1.next_state))
        executes = [r for r in (a, b) if r.action == Action.EXECUTE]
        self.assertEqual(len(executes), 1,
                         f"forked slot-fill executed {len(executes)} times")


class TestLineageAttemptsSameSpecOnly(unittest.TestCase):
    def _spec(self, name):
        return tax().get(name)

    def test_new_intent_clarify_gets_fresh_lineage_and_attempts(self):
        prior = {"active_intent": "query_weather",
                 "clarify_kind": "intent_confirmation",
                 "lineage_id": "old-lineage", "attempts": 2,
                 "origin_text": "查天气", "slots": {}}
        r = build_result(
            spec=self._spec("play_music"), confidence=0.6,
            action=Action.CLARIFY, candidates=[], slots={},
            missing=["song"], question="?", source="test", trace=[],
            prior_state=prior, clarify_text="播放音乐")
        self.assertEqual(r.next_state["attempts"], 0)
        self.assertNotEqual(r.next_state["lineage_id"], "old-lineage")

    def test_new_intent_confirm_gets_fresh_lineage(self):
        prior = {"pending_confirm": {
            "intent": "query_weather", "lineage_id": "old-lineage",
            "confirm_id": "old-confirm", "slots": {}}}
        r = build_result(
            spec=self._spec("book_flight"), confidence=0.9,
            action=Action.CONFIRM, candidates=[],
            slots={"cabin": "economy"}, missing=[], question="?",
            source="test", trace=[], prior_state=prior,
            clarify_text="订经济舱")
        pending = r.next_state["pending_confirm"]
        self.assertNotEqual(pending["lineage_id"], "old-lineage")
        derived_old = hashlib.sha256(
            b"confirm:old-lineage").hexdigest()[:32]
        self.assertNotEqual(pending["confirm_id"], derived_old)
        self.assertNotEqual(pending["confirm_id"], "old-confirm")

    def test_same_spec_clarify_keeps_lineage_and_attempts(self):
        prior = {"active_intent": "play_music",
                 "clarify_kind": "slot_fill",
                 "lineage_id": "same-lineage", "attempts": 1,
                 "origin_text": "播放音乐", "slots": {}}
        r = build_result(
            spec=self._spec("play_music"), confidence=0.6,
            action=Action.CLARIFY, candidates=[], slots={},
            missing=["song"], question="?", source="test", trace=[],
            prior_state=prior, clarify_text="嗯")
        self.assertEqual(r.next_state["attempts"], 1)
        self.assertEqual(r.next_state["lineage_id"], "same-lineage")

    def test_disambiguation_option_keeps_lineage(self):
        # Picking option 2 is the same chain: forked picks must
        # still derive one confirm_id / consume one lineage.
        prior = {"active_intent": "query_weather",
                 "clarify_kind": "disambiguation",
                 "clarify_options": ["query_weather", "book_flight"],
                 "lineage_id": "chain-lineage", "attempts": 0,
                 "origin_text": "订经济舱", "slots": {}}
        r = build_result(
            spec=self._spec("book_flight"), confidence=1.0,
            action=Action.CONFIRM, candidates=[],
            slots={"cabin": "economy"}, missing=[], question="?",
            source="test", trace=[], prior_state=prior,
            clarify_text="订经济舱")
        self.assertEqual(
            r.next_state["pending_confirm"]["lineage_id"],
            "chain-lineage")


if __name__ == "__main__":
    unittest.main()
