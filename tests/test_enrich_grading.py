"""Graded enrich gate (fix item 3): full / guarded / exact / off.

The old binary gate disabled the rule fast path wholesale when the
LOO self-check missed 0.8 -- in dense near-synonym sets that killed
9-16 of ~40 intents per scenario. Grading separates weak coverage
(misses, harmless, stays full) from cross-fire (steals other
intents, demoted), caps graded scores below the accept bar so the
main backend reviews, and keeps a pruned exact-example subset for
the worst material instead of nothing.
"""
import json
import unittest

from intentkit import Engine, IntentSpec, RecognitionRequest, Taxonomy
from intentkit.recognizers.rule import GUARDED_CAP, RuleRecognizer
from intentkit.tools import enrich_taxonomy, grade_rule_fast_path
from intentkit.tools.enrich import BOUNDARY_MARKER, near_synonyms


def _spec(name, level=True, **kw):
    return IntentSpec(name=name, rule_fast_path=level, **kw)


class LevelFieldTest(unittest.TestCase):
    def test_bool_json_still_loads_and_round_trips(self):
        tax = Taxonomy.from_dict({"intents": [
            {"name": "a", "rule_fast_path": True},
            {"name": "b", "rule_fast_path": False},
            {"name": "c"},  # absent -> exact (2026-12-21 default)
        ]})
        self.assertIs(tax.get("a").rule_fast_path, True)
        self.assertIs(tax.get("b").rule_fast_path, False)
        self.assertEqual(tax.get("c").fast_path_level, "exact")
        again = Taxonomy.from_dict(tax.to_dict())
        self.assertIs(again.get("b").rule_fast_path, False)

    def test_graded_levels_load_and_fold(self):
        tax = Taxonomy.from_dict({"intents": [
            {"name": "a", "rule_fast_path": "guarded"},
            {"name": "b", "rule_fast_path": "exact"},
            {"name": "c", "rule_fast_path": "full"},
            {"name": "d", "rule_fast_path": "off"},
        ]})
        self.assertEqual(tax.get("a").rule_fast_path, "guarded")
        self.assertEqual(tax.get("b").fast_path_level, "exact")
        self.assertIs(tax.get("c").rule_fast_path, True)
        self.assertIs(tax.get("d").rule_fast_path, False)
        again = Taxonomy.from_dict(tax.to_dict())
        self.assertEqual(again.get("a").rule_fast_path, "guarded")

    def test_invalid_level_rejected(self):
        with self.assertRaises(ValueError):
            Taxonomy([_spec("a", level="sometimes")])
        with self.assertRaises(ValueError):
            Taxonomy([_spec("a", level=1)])


class TierScoringTest(unittest.TestCase):
    def _tax(self):
        return Taxonomy([
            _spec("full_intent", True, examples=["开票"],
                  keywords=["开发票", "票"]),
            _spec("guarded_intent", "guarded", examples=["退货"],
                  keywords=["申请退货", "退"]),
            _spec("exact_intent", "exact", examples=["换货"],
                  keywords=["申请换货", "换"]),
            _spec("off_intent", False, examples=["维修"],
                  keywords=["申请维修"]),
        ])

    def _candidates(self, tax, text):
        stage = RuleRecognizer().recognize(
            RecognitionRequest(text=text), tax)
        return {c.intent: c for c in stage.candidates}, stage

    def test_guarded_capped_below_accept_bar(self):
        tax = self._tax()
        cands, stage = self._candidates(tax, "退货")
        self.assertEqual(cands["guarded_intent"].confidence, GUARDED_CAP)
        self.assertLess(GUARDED_CAP, RuleRecognizer().accept_confidence)
        # Guarded top never skips the main backend.
        self.assertFalse(RuleRecognizer().accepts(stage))

    def test_guarded_single_keyword_specificity(self):
        tax = self._tax()
        # 3+ char verb phrase claims the intent.
        cands, _ = self._candidates(tax, "我要申请退货")
        self.assertGreaterEqual(
            cands["guarded_intent"].confidence, 0.75)
        # Lone short stem on a low-risk intent claims at clarify
        # strength only (below the execute bar).
        cands, _ = self._candidates(tax, "退")
        conf = cands["guarded_intent"].confidence
        self.assertGreaterEqual(conf, 0.45)
        self.assertLess(conf, 0.75)
        # The same lone stem on a high-risk intent is hint-only:
        # below the clarify bar, rule-only mode cannot claim on it.
        tax.get("guarded_intent").risk = "high"
        tax.touch()
        cands, _ = self._candidates(tax, "退")
        self.assertLess(cands["guarded_intent"].confidence, 0.45)
        self.assertIsNone(Engine(tax).recognize("退").intent)

    def test_exact_tier_ignores_keywords_and_substrings(self):
        # 2026-12-21: exact tier directs only on whole-utterance
        # verbatim example; keyword/substring hits score as boost
        # signals but accepts() refuses them.
        tax = self._tax()
        cands, stage = self._candidates(tax, "换货")
        self.assertEqual(cands["exact_intent"].confidence, 1.0)
        cands, stage = self._candidates(tax, "我要申请换货")
        self.assertIn("exact_intent", cands)
        self.assertFalse(RuleRecognizer().accepts(stage))
        cands, stage = self._candidates(tax, "换货吧")
        self.assertIn("exact_intent", cands)
        self.assertFalse(RuleRecognizer().accepts(stage))

    def test_shared_stem_lone_keyword_is_hint_only(self):
        # 订单 appears in >=4 other intents' material: a domain
        # stem, not a signal. Lone hit cannot claim; a second,
        # specific keyword still can.
        specs = [_spec("query_order", examples=["查订单"],
                       keywords=["订单", "查订单详情"])]
        for i in range(4):
            specs.append(_spec(
                f"other_{i}", examples=[f"订单相关说法{i}"],
                keywords=[f"订单操作{i}"]))
        tax = Taxonomy(specs)
        cands, _ = self._candidates(tax, "订单")
        self.assertLess(cands["query_order"].confidence, 0.45)
        self.assertIn("shared-stem", cands["query_order"].evidence)
        cands, _ = self._candidates(tax, "查订单详情")
        self.assertGreaterEqual(cands["query_order"].confidence, 0.86)

    def test_off_tier_never_matches_full_unchanged(self):
        tax = self._tax()
        cands, _ = self._candidates(tax, "申请维修")
        self.assertNotIn("off_intent", cands)
        cands, stage = self._candidates(tax, "开票")
        self.assertEqual(cands["full_intent"].confidence, 1.0)
        self.assertTrue(RuleRecognizer().accepts(stage))


def _invoice_tax():
    """apply_invoice cross-fires into query_invoice's 发票 keyword;
    query_invoice's own material is clean."""
    apply_spec = _spec(
        "apply_invoice", description="为客户开具增值税发票",
        examples=["发票开一下", "开个发票吧", "发票弄一下",
                  "申请发票", "帮我开发票", "发票的事"],
        keywords=["申请发票", "开发票"],
        metadata={"enriched_by": "llm"})
    query_spec = _spec(
        "query_invoice", description="查询增值税发票的开具状态",
        examples=["查询发票状态", "我的票据进度", "票据信息看看",
                  "查一下票据", "票据开好了吗", "票据在哪"],
        keywords=["发票", "查询发票"],
        metadata={"enriched_by": "llm"})
    return Taxonomy([apply_spec, query_spec])


class GradingTest(unittest.TestCase):
    def test_crossfire_with_generalization_is_guarded(self):
        tax = _invoice_tax()
        decisions = grade_rule_fast_path(tax)
        self.assertEqual(decisions["apply_invoice"].level, "guarded")
        self.assertGreater(decisions["apply_invoice"].crossfire, 0)
        self.assertGreater(decisions["apply_invoice"].passed, 0)
        self.assertEqual(tax.get("apply_invoice").rule_fast_path,
                         "guarded")
        self.assertEqual(decisions["query_invoice"].level, "full")
        meta = tax.get("apply_invoice").metadata["enrich_self_check"]
        self.assertEqual(meta["level"], "guarded")
        self.assertEqual(meta["crossfire"],
                         decisions["apply_invoice"].crossfire)

    def test_no_generalization_is_exact_with_pruned_subset(self):
        tax = _invoice_tax()
        apply_spec = tax.get("apply_invoice")
        apply_spec.examples = ["发票开一下", "发票弄一下", "开个发票",
                               "查询发票状态", "发票处理下", "发票搞一下"]
        apply_spec.keywords = ["不存在词组"]
        tax.touch()
        decisions = grade_rule_fast_path(tax)
        self.assertEqual(decisions["apply_invoice"].passed, 0)
        self.assertEqual(decisions["apply_invoice"].level, "exact")
        # The example identical to query_invoice's was pruned.
        self.assertNotIn("查询发票状态", apply_spec.examples)
        self.assertIn("查询发票状态",
                      decisions["apply_invoice"].pruned_examples)
        # Verbatim kept example still fires (capped); keyword-ish
        # text does not claim the exact-tier intent.
        engine = Engine(tax)
        self.assertEqual(engine.recognize("发票开一下").intent,
                         "apply_invoice")

    def test_empty_exact_subset_is_off(self):
        tax = _invoice_tax()
        apply_spec = tax.get("apply_invoice")
        apply_spec.examples = ["查询发票状态"]
        apply_spec.keywords = []
        tax.touch()
        decisions = grade_rule_fast_path(tax)
        self.assertEqual(decisions["apply_invoice"].level, "off")
        self.assertIs(apply_spec.rule_fast_path, False)

    def test_no_examples_is_off(self):
        tax = Taxonomy([_spec("empty", metadata={"enriched_by": "llm"})])
        decisions = grade_rule_fast_path(tax)
        self.assertEqual(decisions["empty"].level, "off")

    def test_human_material_not_graded_by_default(self):
        tax = _invoice_tax()
        tax.get("apply_invoice").metadata = {}
        decisions = grade_rule_fast_path(tax)
        self.assertNotIn("apply_invoice", decisions)
        self.assertIs(tax.get("apply_invoice").rule_fast_path, True)
        # Explicit names override the llm-only default.
        decisions = grade_rule_fast_path(tax, ["apply_invoice"])
        self.assertEqual(decisions["apply_invoice"].level, "guarded")


class BoundaryTest(unittest.TestCase):
    def _tax(self):
        return Taxonomy([
            _spec("apply_invoice",
                  description="为客户开具增值税发票并发送"),
            _spec("query_invoice",
                  description="查询增值税发票的开具状态和进度"),
            _spec("play_music", description="播放歌曲"),
        ])

    def test_near_synonyms_found(self):
        tax = self._tax()
        names = [s.name for s in near_synonyms(
            tax.get("apply_invoice"), tax)]
        self.assertIn("query_invoice", names)
        self.assertNotIn("play_music", names)

    def test_boundary_written_and_replaced_not_stacked(self):
        tax = self._tax()
        prompts = []

        def chat(system, user):
            prompts.append((system, user))
            if user.startswith("意图: apply_invoice"):
                return json.dumps({
                    "examples": ["开票", "帮我开发票", "发票开一张"],
                    "keywords": ["开发票"],
                    "slot_patterns": {},
                    "boundary": "与query_invoice的区别:要新开一张发票"
                                "用本意图,查已开状态用对方",
                }, ensure_ascii=False)
            return json.dumps({
                "examples": ["查发票", "发票开好了吗"],
                "keywords": ["查发票"], "slot_patterns": {},
                "boundary": "与apply_invoice的区别:查状态用本意图,"
                            "新开用对方",
            }, ensure_ascii=False)

        report = enrich_taxonomy(
            tax, chat, intents=["apply_invoice", "query_invoice"])
        spec = tax.get("apply_invoice")
        self.assertIn(BOUNDARY_MARKER, spec.description)
        self.assertIn("query_invoice", spec.description)
        self.assertEqual(
            spec.metadata["enrich_boundary"]["neighbors"],
            ["query_invoice"])
        by_intent = {r.intent: r for r in report.intents}
        self.assertTrue(by_intent["apply_invoice"].boundary_added)
        # Prompt carries colloquial requirements + neighbor section.
        system, user = prompts[0]
        self.assertIn("错别字", system)
        self.assertIn("短说法", system)
        self.assertIn("近义意图", user)
        self.assertIn("query_invoice", user)

        # Re-enrichment replaces the clause instead of stacking.
        enrich_taxonomy(tax, chat, intents=["apply_invoice"],
                        only_missing=False)
        self.assertEqual(spec.description.count(BOUNDARY_MARKER), 1)

    def test_boundary_naming_nobody_dropped(self):
        tax = self._tax()

        def chat(system, user):
            return json.dumps({
                "examples": ["开票", "帮我开发票"],
                "keywords": ["开发票"], "slot_patterns": {},
                "boundary": "与其它意图的区别:这个是开票的那个",
            }, ensure_ascii=False)

        report = enrich_taxonomy(tax, chat, intents=["apply_invoice"])
        self.assertNotIn(BOUNDARY_MARKER,
                         tax.get("apply_invoice").description)
        self.assertFalse(report.intents[0].boundary_added)
        self.assertTrue(any("boundary" in d
                            for d in report.intents[0].dropped))


if __name__ == "__main__":
    unittest.main()
