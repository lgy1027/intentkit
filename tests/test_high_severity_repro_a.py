"""High-severity audit repros (items 1, 2, 6, 7): expected-safe behaviour.

These tests were written against the uncommitted refactor/clean-core
batch to pin four reproduced defects. Each test asserts the SAFE
behaviour, so on the defective code the named tests fail (that failure
is the reproduction); after a fix they should pass without weakening:

1. Slot correction overwritten by stale rule values -- the backend
   (LLM) returns the corrected, grounded values, but rule extraction
   binds the negated first mention (北京/明天, 开启) and the merge
   only lets backend values fill slots the rules left empty. The
   multi-turn variant freezes prior-turn slots against correction.
2. Enum/bool slots have no grounding -- a backend value with no
   surface form anywhere in the utterance satisfies a required slot
   and executes.
6. Plugin NaN/inf scores are clamped to 1.0 before StageResult
   normalization can drop them, laundering garbage into direct_hit.
   (Finite negative scores already land at 0.0 / low_confidence;
   they are pinned here so a fix keeps them non-direct.)
7. Rule boost is unbounded -- every rule candidate is force-included
   in the LLM pool, so 100 tools sharing one keyword put all 100 in
   the LLM prompt and break the Top-K funnel premise.
"""
import json
import math
import re
import sys
import unittest
import warnings
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intentkit import Engine, IntentSpec, LLMRecognizer, SlotSpec, Taxonomy
from intentkit.models import Action, Candidate, RecognitionRequest
from intentkit.recognizers.base import (
    DIRECT_HIT, GRAY_ZONE, LOW_CONFIDENCE, StageResult)
from intentkit.recognizers.plugins import (
    DecisionModelRecognizer, EmbeddingRecognizer)

# Fixed clock: 明天 -> 2026-12-25, 后天 -> 2026-12-26.
NOW = lambda: datetime(2026, 12, 24, 9, 0)  # noqa: E731


class Backend:
    """Preset StageResult; records calls so bypass is visible."""

    def __init__(self, stage):
        self.stage = stage
        self.calls = []

    def recognize(self, request, taxonomy, restrict_to=None):
        self.calls.append(request.text)
        return self.stage


def stage(intent, conf=0.95, **kw):
    return StageResult(
        candidates=[Candidate(intent, conf, "mock")], **kw)


class Test1SlotCorrectionOverwritten(unittest.TestCase):
    def _travel_taxonomy(self, extra_slots=()):
        return Taxonomy([IntentSpec(
            name="travel", description="出行", keywords=["去"],
            slots=[
                SlotSpec("city", required=True,
                         choices=["北京", "上海"]),
                SlotSpec("date", type="date", required=True),
                *extra_slots,
            ])])

    def test_corrected_city_and_date_execute_not_negated_values(self):
        # Backend read the correction correctly and both values are
        # grounded in the text （上海 / 后天）. Executing 北京/明天
        # means the negated rule values won the merge.
        backend = Backend(stage(
            "travel",
            slots={"city": "上海", "date": "2026-12-26"},
            slots_raw={"city": "上海", "date": "后天"}))
        engine = Engine(self._travel_taxonomy(),
                        recognizer=backend, now_fn=NOW)
        r = engine.recognize("不要去北京，去上海，不是明天是后天")
        self.assertEqual(r.action, Action.EXECUTE)
        self.assertEqual(r.slots.get("city"), "上海")
        self.assertEqual(r.slots.get("date"), "2026-12-26")

    def test_negated_boolean_switch_does_not_execute_true(self):
        # "不要开启开关": rule extraction sees 开启 and binds True;
        # the backend's False must not be blocked by that stale value.
        tax = Taxonomy([IntentSpec(
            name="set_switch", description="开关", keywords=["开关"],
            slots=[SlotSpec("enabled", type="boolean", required=True)])])
        backend = Backend(stage("set_switch", slots={"enabled": False}))
        engine = Engine(tax, recognizer=backend, now_fn=NOW)
        r = engine.recognize("不要开启开关")
        self.assertEqual(r.action, Action.EXECUTE)
        self.assertIs(r.slots.get("enabled"), False)

    def test_multiturn_correction_replaces_frozen_prior_slots(self):
        # Turn 1 fills city/date and clarifies party_size. Turn 2
        # explicitly corrects city/date while supplying party_size;
        # the frozen prior values must not survive the correction.
        tax = self._travel_taxonomy(extra_slots=[
            SlotSpec("party_size", type="integer", required=True,
                     unit="个人")])
        backend = Backend(stage("travel"))
        engine = Engine(tax, recognizer=backend, now_fn=NOW)
        r1 = engine.recognize("去北京，明天")
        self.assertEqual(r1.action, Action.CLARIFY)
        self.assertEqual(r1.missing_slots, ["party_size"])

        r2 = engine.recognize(
            "不要去北京，去上海，不是明天是后天，2个人",
            state=r1.next_state)
        self.assertEqual(r2.action, Action.EXECUTE)
        self.assertEqual(r2.slots.get("city"), "上海")
        self.assertEqual(r2.slots.get("date"), "2026-12-26")
        self.assertEqual(r2.slots.get("party_size"), 2)


class Test2EnumBoolGrounding(unittest.TestCase):
    def test_hallucinated_enum_without_surface_form_clarifies(self):
        # Neither "business" nor its alias 商务舱 appears in the
        # utterance; membership in choices is not grounding.
        tax = Taxonomy([IntentSpec(
            name="book", description="办理", keywords=["办理"],
            slots=[SlotSpec(
                "cabin", type="enum", required=True,
                choices=["economy", "business"],
                choice_aliases={"economy": ["经济舱"],
                                "business": ["商务舱"]})])])
        backend = Backend(stage("book", slots={"cabin": "business"}))
        engine = Engine(tax, recognizer=backend, now_fn=NOW)
        r = engine.recognize("帮我办理")
        self.assertNotEqual(r.action, Action.EXECUTE)
        self.assertEqual(r.action, Action.CLARIFY)
        self.assertNotIn("cabin", r.slots)
        self.assertIn("cabin", r.missing_slots)

    def test_hallucinated_bool_without_switch_word_clarifies(self):
        # No 开启/关闭 (or any polarity word) in the utterance; a
        # backend True must not satisfy the required boolean slot.
        tax = Taxonomy([IntentSpec(
            name="book", description="办理", keywords=["办理"],
            slots=[SlotSpec("enabled", type="boolean",
                            required=True)])])
        backend = Backend(stage("book", slots={"enabled": True}))
        engine = Engine(tax, recognizer=backend, now_fn=NOW)
        r = engine.recognize("帮我办理")
        self.assertNotEqual(r.action, Action.EXECUTE)
        self.assertEqual(r.action, Action.CLARIFY)
        self.assertNotIn("enabled", r.slots)
        self.assertIn("enabled", r.missing_slots)


class Test6PluginInvalidScores(unittest.TestCase):
    def _tax(self):
        return Taxonomy([
            IntentSpec(name="alpha", description="甲功能"),
            IntentSpec(name="beta", description="乙功能"),
        ])

    def test_decision_plugin_invalid_probability_never_direct(self):
        for value in (math.nan, math.inf, -math.inf, -0.5):
            with self.subTest(value=value):
                def client(state, questions, value=value):
                    return {"intent": {
                        "choice": "alpha",
                        "probabilities": {"alpha": value, "beta": 0.1},
                        "confidence": 0.9}}

                rec = DecisionModelRecognizer(client)
                result = rec.recognize(
                    RecognitionRequest(text="x"), self._tax())
                self.assertNotEqual(result.decision, DIRECT_HIT)
                self.assertEqual(result.decision, LOW_CONFIDENCE)
                self.assertTrue(all(
                    math.isfinite(c.confidence)
                    for c in result.candidates))

    def test_embedding_plugin_invalid_score_never_direct(self):
        # The alpha seed vector carries the invalid component; the
        # query is [1, 0] and beta is [0, 1], so a finite alpha
        # score would be ~1 (nan/inf/-inf) or -1 (negative finite).
        for value in (math.nan, math.inf, -math.inf, -0.5):
            with self.subTest(value=value):
                def embed(texts, value=value):
                    out = []
                    for text in texts:
                        if text == "甲功能":
                            out.append([value, 0.0])
                        elif text == "乙功能":
                            out.append([0.0, 1.0])
                        else:
                            out.append([1.0, 0.0])
                    return out

                rec = EmbeddingRecognizer(embed)
                with warnings.catch_warnings():
                    # numpy divide warnings from inf/nan seed norms
                    # are part of the defect surface, not test noise
                    # to fail on.
                    warnings.simplefilter("ignore", RuntimeWarning)
                    result = rec.recognize(
                        RecognitionRequest(text="查询甲"), self._tax())
                self.assertNotEqual(result.decision, DIRECT_HIT)
                self.assertEqual(result.decision, LOW_CONFIDENCE)
                self.assertTrue(all(
                    math.isfinite(c.confidence)
                    for c in result.candidates))

    def test_engine_nan_coarse_score_does_not_bypass_backend(self):
        # End to end: a NaN decision-model score as coarse retriever
        # must not become a trusted direct_hit that executes alpha
        # without the main backend ever being consulted.
        tax = Taxonomy(
            [IntentSpec(name="alpha", description="甲功能")]
            + [IntentSpec(name=f"filler_{i}", description=f"填充{i}")
               for i in range(9)])

        def client(state, questions):
            return {"intent": {
                "choice": "alpha",
                "probabilities": {"alpha": math.nan, "filler_0": 0.1},
                "confidence": 0.9}}

        backend = Backend(stage("unknown", 0.9))
        engine = Engine(
            tax, recognizer=backend,
            coarse_retriever=DecisionModelRecognizer(client),
            now_fn=NOW)
        r = engine.recognize("随便说点什么")
        self.assertEqual(len(backend.calls), 1)
        self.assertNotEqual(r.action, Action.EXECUTE)
        self.assertIsNone(r.intent)


class Test7RuleBoostBounded(unittest.TestCase):
    def test_hundred_shared_keyword_tools_do_not_all_enter_prompt(self):
        # 100 tools share the keyword 查询； the coarse stage returns
        # a gray_zone Top-8. Rule boost may add a bounded number of
        # extra candidates, but the LLM prompt pool must stay
        # bounded independently of taxonomy size: at most 2x the
        # coarse Top-K (8 coarse + at most 8 boosted).
        tax = Taxonomy([
            IntentSpec(name=f"tool_{i}", description=f"工具{i}",
                       examples=[f"查询{i}号"], keywords=["查询"])
            for i in range(100)])

        class Coarse:
            name = "fake_coarse"

            def recognize(self, request, taxonomy):
                return StageResult(
                    candidates=[
                        Candidate(f"tool_{i}", 0.9 - i * 0.05, self.name)
                        for i in range(8)],
                    decision=GRAY_ZONE)

        prompts = []

        def chat(system, user):
            prompts.append(user)
            return json.dumps({"intent": "unknown",
                               "confidence": 0.9, "slots": {}})

        engine = Engine(
            tax,
            recognizer=LLMRecognizer(chat),
            coarse_retriever=Coarse(), now_fn=NOW)
        r = engine.recognize("查询一下")
        self.assertEqual(len(prompts), 1)
        self.assertEqual(r.action, Action.FALLBACK)
        tool_lines = re.findall(r"(?m)^- tool_\d+:", prompts[0])
        self.assertGreaterEqual(len(tool_lines), 8)
        self.assertLessEqual(
            len(tool_lines), 16,
            f"LLM prompt carried {len(tool_lines)} tool candidates; "
            "rule boost must be capped (<= 2x coarse Top-K)")


if __name__ == "__main__":
    unittest.main()
