"""Three boundaries (思思 review 2026-12-24, order 2->3->1):
clarify-fork double execute, correction during pending_confirm
ignored, calibrator non-numeric score crash. Repro + invariants.
Impact lines: tool-hit accuracy and slot completeness must not
regress; safety fixes report their cost in the eval comparison.
"""
import copy
import random
import unittest

from intentkit import Engine, IntentSpec, SlotSpec, Taxonomy
from intentkit.models import Action, Candidate
from intentkit.recognizers.base import StageResult


class Backend:
    def __init__(self, *script):
        self.script = list(script)

    def recognize(self, request, taxonomy, restrict_to=None):
        return self.script.pop(0) if self.script else StageResult()


def flight_tax():
    return Taxonomy([
        IntentSpec(name="book_flight", description="订机票", risk="high",
                   slots=[SlotSpec("cabin", required=True,
                                   choices=["economy", "business"],
                                   choice_aliases={"economy": ["经济舱"],
                                                   "business": ["商务舱"]})]),
        IntentSpec(name="query_weather", description="查天气", risk="low"),
    ])


def ambiguous_engine():
    backend = Backend(StageResult(candidates=[
        Candidate("book_flight", 0.90, "mock", authority="needs_review"),
        Candidate("query_weather", 0.86, "mock")]))
    return Engine(flight_tax(), recognizer=backend, fast_path=None)


class TestClarifyForkSingleConfirm(unittest.TestCase):
    def test_forked_clarify_copies_execute_at_most_once(self):
        engine = ambiguous_engine()
        r1 = engine.recognize("订经济舱")
        self.assertEqual(r1.action, Action.CLARIFY)
        # Two forks of the same clarify state each pick option 1.
        a = engine.recognize("1", state=copy.deepcopy(r1.next_state))
        b = engine.recognize("1", state=copy.deepcopy(r1.next_state))
        self.assertEqual(a.action, Action.CONFIRM)
        self.assertEqual(b.action, Action.CONFIRM)
        ea = engine.recognize("确认", state=copy.deepcopy(a.next_state))
        eb = engine.recognize("确认", state=copy.deepcopy(b.next_state))
        executes = [r for r in (ea, eb) if r.action == Action.EXECUTE]
        self.assertEqual(len(executes), 1,
                         f"forked clarify executed {len(executes)} times")

    def test_fork_count_property(self):
        rng = random.Random(20261224)
        for i in range(30):
            engine = ambiguous_engine()
            r1 = engine.recognize("订经济舱")
            forks = rng.randint(2, 5)
            confirms = [engine.recognize("1", state=copy.deepcopy(r1.next_state))
                        for _ in range(forks)]
            executes = sum(
                engine.recognize("确认", state=copy.deepcopy(c.next_state)).action
                == Action.EXECUTE for c in confirms)
            self.assertLessEqual(executes, 1, f"iter={i} forks={forks}")


class TestCorrectionDuringConfirm(unittest.TestCase):
    def _pending(self):
        engine = ambiguous_engine()
        r1 = engine.recognize("订经济舱")
        r2 = engine.recognize("1", state=copy.deepcopy(r1.next_state))
        assert r2.action == Action.CONFIRM, r2
        return engine, r2

    def test_correction_updates_slots_and_reconfirms(self):
        engine, r2 = self._pending()
        r3 = engine.recognize("不对，改成商务舱",
                              state=copy.deepcopy(r2.next_state))
        self.assertNotEqual(r3.action, Action.EXECUTE)
        self.assertEqual(r3.slots.get("cabin"), "business")
        self.assertEqual(r3.action, Action.CONFIRM)
        r4 = engine.recognize("确认", state=copy.deepcopy(r3.next_state))
        self.assertEqual(r4.action, Action.EXECUTE)
        self.assertEqual(r4.slots.get("cabin"), "business")

    def test_correction_not_silently_ignored(self):
        engine, r2 = self._pending()
        r3 = engine.recognize("不对，改一下",
                              state=copy.deepcopy(r2.next_state))
        # Explicitly rejected/re-asked, never executes old slots.
        self.assertNotEqual(r3.action, Action.EXECUTE)
        self.assertTrue(r3.clarify_question)


class BadCalibrator:
    def __init__(self, value):
        self.value = value

    def apply(self, cands):
        return [Candidate(c.intent, self.value, c.source,
                          authority=c.authority) for c in cands]


class TestCalibratorFailClosed(unittest.TestCase):
    def test_non_numeric_scores_never_crash_or_direct(self):
        for bad in ("high", None, object(), float("nan"), float("inf"), True):
            with self.subTest(bad=repr(bad)):
                backend = Backend(StageResult(candidates=[
                    Candidate("book_flight", 0.99, "mock",
                              authority="direct")]))
                engine = Engine(flight_tax(), recognizer=backend,
                                fast_path=None,
                                calibrator=BadCalibrator(bad))
                r = engine.recognize("订经济舱")  # must not raise
                self.assertNotEqual(r.action, Action.EXECUTE)
                self.assertTrue(any("calibrat" in t.stage or
                                    "calibrat" in t.detail
                                    for t in r.trace))

    def test_good_calibrator_unchanged(self):
        class Good:
            def apply(self, cands):
                return [Candidate(c.intent, 0.99, c.source,
                                  authority=c.authority) for c in cands]
        backend = Backend(StageResult(candidates=[
            Candidate("query_weather", 0.9, "mock", authority="direct")]))
        engine = Engine(flight_tax(), recognizer=backend, fast_path=None,
                        calibrator=Good())
        r = engine.recognize("查天气")
        self.assertEqual(r.action, Action.EXECUTE)
        self.assertEqual(r.intent, "query_weather")


if __name__ == "__main__":
    unittest.main()
