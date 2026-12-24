"""Dispatcher re-checks the result at dispatch time (TOCTOU):
only a result that still says EXECUTE, with a non-empty intent
and dict slots, may run a handler. A result mutated after
recognize() returned it must not reach a tool."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intentkit.adapters.dispatch import Dispatcher
from intentkit.models import Action, RecognitionResult


def make_result(**overrides):
    fields = dict(intent="pay_bill", confidence=0.95,
                  action=Action.EXECUTE, slots={"amount": 10})
    fields.update(overrides)
    return RecognitionResult(**fields)


class TestDispatchRecheck(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.dispatcher = Dispatcher(
            {"pay_bill": lambda r, c: self.calls.append(r.slots) or "ran"},
            fallback=lambda r, c: "fallback")

    def test_execute_with_dict_slots_runs(self):
        self.assertEqual(self.dispatcher.dispatch(make_result()), "ran")
        self.assertEqual(self.calls, [{"amount": 10}])

    def test_non_dict_slots_never_runs_handler(self):
        for bad_slots in ("amount=10", [("amount", 10)], None, 10):
            result = make_result()
            result.slots = bad_slots  # mutated after recognize()
            self.assertEqual(self.dispatcher.dispatch(result),
                             "fallback")
        self.assertEqual(self.calls, [])

    def test_non_dict_slots_without_fallback_raises(self):
        dispatcher = Dispatcher({"pay_bill": lambda r, c: "ran"})
        result = make_result(slots="amount=10")
        with self.assertRaises(LookupError):
            dispatcher.dispatch(result)

    def test_empty_intent_never_runs_handler(self):
        for bad_intent in (None, ""):
            result = make_result(intent=bad_intent)
            self.assertEqual(self.dispatcher.dispatch(result),
                             "fallback")
        self.assertEqual(self.calls, [])

    def test_non_execute_action_never_runs_handler(self):
        for action in (Action.FALLBACK, Action.HUMAN):
            result = make_result(action=action)
            self.assertEqual(self.dispatcher.dispatch(result),
                             "fallback")
        self.assertEqual(self.calls, [])

    def test_dispatch_all_single_entry(self):
        [(sub, outcome)] = self.dispatcher.dispatch_all(make_result())
        self.assertEqual(outcome, "ran")
        self.assertEqual((sub.intent, sub.action),
                         ("pay_bill", Action.EXECUTE))


if __name__ == "__main__":
    unittest.main()
