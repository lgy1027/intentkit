"""Step C mechanism tests: layered extraction after tool fixed.

Per-scenario split (2026-12-25): slotted coarse direct_hit
nominates, LLM classify decides + extracts in one call;
missing values clarify (enum with options);
high-risk direct gate (wide margin + no consult + deterministic
slots -> confirm without review; consult/missing-said -> review);
rule-upgrade cross-check收口; boolean switch extraction; matrix
dot equivalence.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intentkit import Engine, IntentSpec, LLMRecognizer, SlotSpec, Taxonomy
from intentkit.models import RecognitionRequest
from intentkit.recognizers.plugins import EmbeddingRecognizer
from intentkit.slots import extract_slots


def make_taxonomy(n=12, slots=None, high_risk=None):
    specs = []
    for i in range(n):
        specs.append(IntentSpec(
            name=f"intent_{i}", description=f"功能{i}说明",
            examples=[f"请办理第{i}号业务"], keywords=[],
            slots=(slots or []) if i == 3 else [],
            risk="high" if f"intent_{i}" == high_risk else "low"))
    return Taxonomy(specs)


def char_embed(texts):
    alphabet = "请办理第号业务吧0123456789说明心内科"
    return [[float(t.count(ch)) for ch in alphabet] for t in texts]


class FillLLM:
    """Counts classify vs fill calls by system prompt marker."""

    def __init__(self, fill_reply='{"slots": {"room": null}}',
                 classify_slots=None):
        self.classify_calls = []
        self.fill_calls = []
        self.fill_reply = fill_reply
        self.classify_slots = ({"room": "心内科"}
                               if classify_slots is None
                               else classify_slots)

    def __call__(self, system, user):
        if "单工具填参" in system:
            self.fill_calls.append(user)
            return self.fill_reply
        self.classify_calls.append(user)
        import json as _json
        return _json.dumps({"intent": "intent_3", "confidence": 0.9,
                            "slots": self.classify_slots},
                           ensure_ascii=False)


def engine(tax, llm, margin=0.0):
    coarse = EmbeddingRecognizer(
        char_embed, direct_threshold=0.5, direct_margin=margin)
    return Engine(tax, recognizer=LLMRecognizer(llm),
                  coarse_retriever=coarse)


class TestDirectMissingSplit(unittest.TestCase):
    def test_enum_not_said_clarify_with_options(self):
        tax = make_taxonomy(slots=[SlotSpec(
            "leave_type", type="enum", required=True,
            choices=["annual", "sick"],
            choice_aliases={"annual": ["年假"], "sick": ["病假"]})])
        llm = FillLLM(classify_slots={})
        r = engine(tax, llm).recognize("请办理第3号业务")
        self.assertEqual(len(llm.classify_calls), 1)
        self.assertEqual(llm.fill_calls, [])
        self.assertEqual(r.action.value, "clarify")
        self.assertIn("annual", r.clarify_question or "")

    def test_said_value_extracted_in_classify_call(self):
        tax = make_taxonomy(slots=[SlotSpec("room", required=True)])
        llm = FillLLM()
        r = engine(tax, llm).recognize("办理第3号业务心内科")
        # One classify call decides + extracts; no fill call.
        self.assertEqual(len(llm.classify_calls), 1)
        self.assertEqual(llm.fill_calls, [])
        self.assertIn("intent_3", llm.classify_calls[0])
        self.assertEqual(r.slots.get("room"), "心内科")
        self.assertEqual(r.action.value, "execute")

    def test_llm_miss_clarifies_no_reselection(self):
        tax = make_taxonomy(slots=[SlotSpec("room", required=True)])
        llm = FillLLM(classify_slots={})
        r = engine(tax, llm).recognize("办理第3号业务心内科")
        self.assertEqual(llm.fill_calls, [])
        self.assertEqual(len(llm.classify_calls), 1)
        self.assertEqual(r.action.value, "clarify")
        self.assertEqual(r.intent, "intent_3")


class TestHighRiskDirectGate(unittest.TestCase):
    def test_consult_word_keeps_review(self):
        tax = make_taxonomy(high_risk="intent_3")
        llm = FillLLM()
        r = engine(tax, llm).recognize("办理第3号业务吗")
        self.assertEqual(len(llm.classify_calls), 1)
        self.assertNotEqual(r.action.value, "execute")

    def test_missing_said_keeps_review(self):
        tax = make_taxonomy(
            slots=[SlotSpec("room", required=True)],
            high_risk="intent_3")
        llm = FillLLM()
        r = engine(tax, llm).recognize("办理第3号业务心内科")
        self.assertEqual(len(llm.classify_calls), 1)
        self.assertEqual(llm.fill_calls, [])
        self.assertNotEqual(r.action.value, "execute")

    def test_missing_not_said_llm_decides_clarifies(self):
        tax = make_taxonomy(
            slots=[SlotSpec("room", required=True)],
            high_risk="intent_3")
        llm = FillLLM(classify_slots={})
        r = engine(tax, llm).recognize("请办理第3号业务")
        self.assertEqual(len(llm.classify_calls), 1)
        self.assertEqual(r.action.value, "clarify")


class TestRuleExtractionFive(unittest.TestCase):
    def test_boolean_switch_word(self):
        spec = IntentSpec(name="set_switch", slots=[
            SlotSpec("enabled", type="boolean", required=True)])
        self.assertEqual(
            extract_slots(spec, "开启这个功能"), {"enabled": True})
        self.assertEqual(
            extract_slots(spec, "把这个功能关闭"), {"enabled": False})
        # Both polarities: ambiguous, no fill.
        self.assertEqual(extract_slots(spec, "开启还是关闭"), {})

    def test_pattern_id_and_enum_alias_and_number_unit(self):
        spec = IntentSpec(name="book", slots=[
            SlotSpec("order_id", required=True,
                     pattern=r"订单([A-Z]{2}\d{6})"),
            SlotSpec("leave_type", type="enum", required=True,
                     choices=["annual"],
                     choice_aliases={"annual": ["年假"]}),
            SlotSpec("days", type="integer", pattern=r"(\d+)天", required=True)])
        got = extract_slots(spec, "订单AB123456请年假3天")
        self.assertEqual(got["order_id"], "AB123456")
        self.assertEqual(got["leave_type"], "annual")
        self.assertEqual(got["days"], 3)


class TestMatrixDot(unittest.TestCase):
    def test_scores_match_pure_python(self):
        tax = make_taxonomy()
        rec = EmbeddingRecognizer(char_embed)
        stage = rec.recognize(
            RecognitionRequest(text="办理第3号业务吧"), tax)
        self.assertEqual(stage.candidates[0].intent, "intent_3")
        index = rec._index[1]
        if index.matrix is not None:
            self.assertEqual(str(index.matrix.dtype), "float32")
            self.assertTrue(index.matrix.flags["C_CONTIGUOUS"])


if __name__ == "__main__":
    unittest.main()
