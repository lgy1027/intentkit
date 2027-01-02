"""Conflict arbitration regressions (2026-12-25).

Three places used to resolve disagreement by position instead of by
evidence strength:

1. Rule slot extraction silently beat a grounded LLM value even for
   semantic/free-text slots, and a rule-direct turn never asked the
   LLM to review a selection-shaped semantic value.
2. In a coarse cascade, an early UNKNOWN direct-hit stopped the
   chain before a semantic plugin could rescue a short command, and
   a later low_confidence erased an earlier gray Top-K narrowing.
3. BM25 positively judged chitchat (UNKNOWN direct) even when some
   scoped tools declared no anchor vocabulary at all (imported
   skeletons), so a short command had no chance to be rescued.
"""
import unittest

from intentkit import Action, Engine, IntentSpec, SlotSpec, Taxonomy
from intentkit.models import Candidate, RecognitionRequest
from intentkit.recognizers.base import (
    DIRECT_HIT, GRAY_ZONE, LOW_CONFIDENCE, StageResult)
from intentkit.recognizers.plugins.bm25 import BM25Recognizer
from intentkit.recognizers.plugins.cascade import CascadeRecognizer, Stage
from intentkit.importer import import_tools
from intentkit.slots import extract_slots


class Backend:
    name = "fake_llm"

    def __init__(self, intent, slots=None, fill=None):
        self.intent = intent
        self.slots = slots or {}
        self.fill = fill or {}
        self.fill_calls = []

    def recognize(self, request, taxonomy, restrict_to=None):
        return StageResult(
            candidates=[Candidate(self.intent, 0.95, self.name)],
            slots=dict(self.slots),
            slots_raw={k: str(v) for k, v in self.slots.items()})

    def fill_slots(self, request, spec, targets):
        self.fill_calls.append(list(targets))
        values = {k: v for k, v in self.fill.items() if k in targets}
        return values, {k: str(v) for k, v in values.items()}


def book_taxonomy():
    return Taxonomy([
        IntentSpec(
            name="book", display_name="订票", description="预订行程",
            examples=["订票去深圳"], keywords=["订票", "广州"],
            rule_fast_path="full",
            slots=[
                SlotSpec("destination", display_name="目的地",
                         required=True, free_text=True,
                         pattern=r"(深圳|广州|北京|上海)"),
                SlotSpec("date", display_name="日期", type="date"),
                SlotSpec("cabin", display_name="舱位", type="enum",
                         choices=["economy", "business"],
                         choice_aliases={"economy": ["经济舱"],
                                         "business": ["商务舱"]}),
            ]),
        IntentSpec(name="weather", display_name="查天气",
                   description="查询天气", keywords=["天气"],
                   slots=[SlotSpec("city", required=True, free_text=True)]),
    ])


class TestSlotArbitration(unittest.TestCase):
    def test_semantic_backend_value_beats_rule_first_mention(self):
        backend = Backend("book", {"destination": "广州"})
        engine = Engine(book_taxonomy(), recognizer=backend,
                        fast_path=None)
        result = engine.recognize("订票，深圳和广州，选广州")
        self.assertEqual(result.action, Action.EXECUTE)
        self.assertEqual(result.slots.get("destination"), "广州")

    def test_rule_nominee_llm_decides_on_selection(self):
        # Per-scenario split: slotted rule hit nominates, the LLM
        # decides + extracts in the classify call (no fill call).
        backend = Backend("book", {"destination": "广州"})
        engine = Engine(book_taxonomy(), recognizer=backend,
                        rule_accept_confidence=0.7)
        result = engine.recognize("订票，深圳和广州，选广州")
        self.assertEqual(backend.fill_calls, [])
        self.assertEqual(result.action, Action.EXECUTE)
        self.assertEqual(result.slots.get("destination"), "广州")

    def test_strong_typed_rule_value_beats_backend_disagreement(self):
        backend = Backend("book", {"destination": "深圳",
                                   "date": "后天"})
        engine = Engine(book_taxonomy(), recognizer=backend,
                        fast_path=None)
        result = engine.recognize("订票去深圳，明天出发，后天回程")
        self.assertEqual(result.action, Action.EXECUTE)
        self.assertNotEqual(result.slots.get("date"),
                            result.slots.get("destination"))
        # Rule date extraction binds the first (departure) date; the
        # backend's return-date guess must not overwrite it.
        from datetime import date, timedelta
        self.assertEqual(
            result.slots.get("date"),
            (date.today() + timedelta(days=1)).isoformat())

    def test_parallel_alternative_enum_clarifies_not_executes(self):
        backend = Backend("book", {"destination": "深圳",
                                   "cabin": "economy"})
        engine = Engine(book_taxonomy(), recognizer=backend,
                        fast_path=None)
        result = engine.recognize("订票去深圳，经济舱和商务舱都可以")
        self.assertNotIn("cabin", result.slots)

    def test_parallel_alternative_date_not_rule_bound(self):
        spec = book_taxonomy().get("book")
        slots = extract_slots(spec, "订票去深圳，明天或后天都可以")
        self.assertNotIn("date", slots)
        self.assertEqual(slots.get("destination"), "深圳")


class FakeStage:
    def __init__(self, name, result):
        self.name = name
        self.result = result
        self.calls = 0

    def recognize(self, request, taxonomy):
        self.calls += 1
        return self.result


def run_cascade(*stages):
    return CascadeRecognizer(list(stages)).recognize(
        RecognitionRequest(text="开灯"),
        Taxonomy([IntentSpec(name="alpha"), IntentSpec(name="beta")]))


class TestCascadeArbitration(unittest.TestCase):
    def test_unknown_direct_does_not_block_semantic_rescue(self):
        bm25 = FakeStage("bm25", StageResult(
            candidates=[Candidate("unknown", 0.9, "bm25")],
            decision=DIRECT_HIT))
        bge = FakeStage("bge", StageResult(
            candidates=[Candidate("alpha", 0.72, "bge")],
            decision=GRAY_ZONE))
        result = run_cascade(Stage(bm25), Stage(bge))
        self.assertEqual(bge.calls, 1)
        self.assertEqual(result.decision, GRAY_ZONE)
        self.assertEqual([c.intent for c in result.candidates], ["alpha"])

    def test_unknown_direct_stands_when_later_stage_finds_nothing(self):
        bm25 = FakeStage("bm25", StageResult(
            candidates=[Candidate("unknown", 0.9, "bm25")],
            decision=DIRECT_HIT))
        bge = FakeStage("bge", StageResult(decision=LOW_CONFIDENCE))
        result = run_cascade(Stage(bm25), Stage(bge))
        self.assertEqual(result.decision, DIRECT_HIT)
        self.assertEqual([c.intent for c in result.candidates],
                         ["unknown"])

    def test_low_confidence_does_not_erase_earlier_gray_topk(self):
        bm25 = FakeStage("bm25", StageResult(
            candidates=[Candidate("alpha", 0.4, "bm25"),
                        Candidate("beta", 0.3, "bm25")],
            decision=GRAY_ZONE))
        bge = FakeStage("bge", StageResult(decision=LOW_CONFIDENCE))
        result = run_cascade(Stage(bm25), Stage(bge))
        self.assertEqual(result.decision, GRAY_ZONE)
        self.assertEqual([c.intent for c in result.candidates],
                         ["alpha", "beta"])

    def test_shadow_low_candidates_do_not_leak_over_gray(self):
        bm25 = FakeStage("bm25", StageResult(
            candidates=[Candidate("alpha", 0.4, "bm25")],
            decision=GRAY_ZONE))
        setfit = FakeStage("setfit", StageResult(
            candidates=[Candidate("beta", 0.9, "setfit")],
            decision=LOW_CONFIDENCE))
        result = run_cascade(Stage(bm25), Stage(setfit))
        self.assertEqual(result.decision, GRAY_ZONE)
        self.assertEqual([c.intent for c in result.candidates], ["alpha"])


class TestBm25UnknownCoverage(unittest.TestCase):
    def test_no_anchor_vocabulary_no_unknown_direct(self):
        # Imported skeleton shape: description only, no display
        # name / keywords / examples yet.
        tax = Taxonomy([
            IntentSpec(name="control_light",
                       description="控制智能照明设备开关"),
            IntentSpec(name="play_music", description="播放歌曲"),
        ])
        stage = BM25Recognizer().recognize(
            RecognitionRequest(text="开灯"), tax)
        self.assertEqual(stage.decision, LOW_CONFIDENCE)
        self.assertTrue(stage.answers.get("unknown_anchor_guard"))

    def test_one_unanchored_scoped_tool_blocks_unknown_direct(self):
        tax = Taxonomy([
            IntentSpec(name="weather", display_name="查天气",
                       description="查询天气", keywords=["天气"]),
            IntentSpec(name="control_light",
                       description="控制智能照明设备开关"),
        ])
        stage = BM25Recognizer().recognize(
            RecognitionRequest(text="讲个笑话"), tax)
        self.assertEqual(stage.decision, LOW_CONFIDENCE)

    def test_fully_anchored_chitchat_still_short_circuits(self):
        tax = Taxonomy([
            IntentSpec(name="weather", display_name="查天气",
                       description="查询天气", keywords=["天气"]),
            IntentSpec(name="music", display_name="播放音乐",
                       description="播放歌曲", keywords=["音乐"]),
        ])
        stage = BM25Recognizer().recognize(
            RecognitionRequest(text="你好呀"), tax)
        self.assertEqual(stage.decision, DIRECT_HIT)
        self.assertEqual(stage.candidates[0].intent, "unknown")


class TestCoverageRatioGate(unittest.TestCase):
    """思思 review 2026-12-25: coverage gate must not be
    all-or-nothing; ratio + risk veto + telemetry."""

    def _tax(self, uncovered_risk="low"):
        specs = [
            IntentSpec(name=f"tool{i}", display_name=f"业务{i}",
                       description=f"业务{i}说明",
                       keywords=["业务"])
            for i in range(9)]
        specs.append(IntentSpec(
            name="skeleton", description="控制智能照明设备开关",
            risk=uncovered_risk))
        return Taxonomy(specs)

    def test_small_low_risk_uncovered_tail_still_short_circuits(self):
        stage = BM25Recognizer().recognize(
            RecognitionRequest(text="讲个笑话"), self._tax())
        self.assertEqual(stage.decision, DIRECT_HIT)
        self.assertEqual(stage.answers["anchor_coverage"], 0.9)
        self.assertEqual(stage.answers["anchor_uncovered"],
                         ["skeleton"])

    def test_uncovered_high_risk_tool_blocks(self):
        stage = BM25Recognizer().recognize(
            RecognitionRequest(text="讲个笑话"),
            self._tax(uncovered_risk="high"))
        self.assertEqual(stage.decision, LOW_CONFIDENCE)
        self.assertEqual(stage.answers["anchor_uncovered"],
                         ["skeleton"])

    def test_coverage_min_one_restores_all_or_nothing(self):
        stage = BM25Recognizer(
            unknown_anchor_coverage_min=1.0).recognize(
            RecognitionRequest(text="讲个笑话"), self._tax())
        self.assertEqual(stage.decision, LOW_CONFIDENCE)


class TestDeclaredExtractionKind(unittest.TestCase):
    """Arbitration basis is the schema declaration when present;
    pattern-shape inference is only the undeclared default."""

    def test_declared_semantic_beats_format_shaped_pattern(self):
        slot = SlotSpec("code", pattern=r"(\d+号房|\d+号楼)",
                        extraction_kind="semantic")
        self.assertEqual(Engine._slot_kind(slot),
                         (True, "declared:semantic"))

    def test_declared_strong_beats_plain_string(self):
        slot = SlotSpec("city", extraction_kind="strong")
        self.assertEqual(Engine._slot_kind(slot),
                         (False, "declared:strong"))

    def test_undeclared_inference_basis_recorded(self):
        self.assertEqual(
            Engine._slot_kind(SlotSpec("city")),
            (True, "inferred:semantic"))
        self.assertEqual(
            Engine._slot_kind(
                SlotSpec("oid", pattern=r"([A-Za-z]+\d+)")),
            (False, "inferred:strong"))

    def test_invalid_kind_rejected_at_load(self):
        with self.assertRaises(ValueError):
            Taxonomy([IntentSpec(name="x", slots=[
                SlotSpec("s", extraction_kind="guess")])])

    def test_kind_round_trips_and_slim_omits_unset(self):
        declared = SlotSpec("city", extraction_kind="semantic")
        self.assertEqual(
            SlotSpec.from_dict(declared.to_dict()).extraction_kind,
            "semantic")
        self.assertNotIn("extraction_kind",
                         SlotSpec("city").to_dict())

    def test_importer_declares_kind_from_schema(self):
        tax = import_tools([{
            "name": "book",
            "description": "订票",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "destination": {"type": "string",
                                    "description": "目的地"},
                    "order_id": {"type": "string",
                                 "pattern": "^[A-Z]+\\d+$",
                                 "description": "订单号"},
                    "party": {"type": "integer",
                              "description": "人数"},
                    "note": {"type": "string",
                             "x-extraction-kind": "strong",
                             "description": "备注"},
                },
                "required": ["destination"],
            },
        }])
        kinds = {s.name: s.extraction_kind
                 for s in tax.get("book").slots}
        self.assertEqual(kinds, {
            "destination": "semantic",
            "order_id": "strong",
            "party": "strong",
            "note": "strong",
        })


if __name__ == "__main__":
    unittest.main()
