"""Eval-taxonomy regression: translate_text without source text must
clarify, never execute with an empty ``text`` slot.

The taxonomy lives in examples/p0_eval/run_eval.py (shared by the
voice_eval / voice_eval_locked runners); it is not a shipped
framework taxonomy, so marking ``text`` required there is not a
framework breaking change. The existing required-slot mechanism
(missing_required -> clarify with the slot prompt) is the degrade
path; no new SlotSpec field or authority cap is needed.
"""
import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intentkit import Engine
from intentkit.models import Action

_PATH = (Path(__file__).resolve().parents[1]
         / "examples" / "p0_eval" / "run_eval.py")
_spec = importlib.util.spec_from_file_location("p0_run_eval_translate", _PATH)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)


class TestTranslateTextRequired(unittest.TestCase):
    def setUp(self):
        # Zero-LLM engine: rule layer only, deterministic.
        self.engine = Engine(_mod.taxonomy())

    def test_bare_translate_clarifies_for_text(self):
        r = self.engine.recognize("翻译成英文")
        self.assertEqual(r.intent, "translate_text")
        self.assertEqual(r.action, Action.CLARIFY)
        self.assertEqual(r.missing_slots, ["text"])
        self.assertEqual(r.clarify_question, "要翻译什么?")
        self.assertNotIn("text", r.slots)

    def test_followup_text_executes(self):
        r1 = self.engine.recognize("翻译成英文")
        r2 = self.engine.recognize("早上好", state=r1.next_state)
        self.assertEqual(r2.intent, "translate_text")
        self.assertEqual(r2.action, Action.EXECUTE)
        self.assertEqual(r2.slots, {"target_lang": "en", "text": "早上好"})

    def test_text_then_language_executes(self):
        # p0 multi shape: 翻译一下 -> hello world -> 英文.
        r1 = self.engine.recognize("翻译一下")
        self.assertEqual(r1.action, Action.CLARIFY)
        r2 = self.engine.recognize("hello world", state=r1.next_state)
        self.assertEqual(r2.action, Action.CLARIFY)
        self.assertEqual(r2.missing_slots, ["target_lang"])
        r3 = self.engine.recognize("英文", state=r2.next_state)
        self.assertEqual(r3.action, Action.EXECUTE)
        self.assertEqual(r3.slots,
                         {"text": "hello world", "target_lang": "en"})


if __name__ == "__main__":
    unittest.main()
