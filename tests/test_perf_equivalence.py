"""P0 performance batch equivalence: AC rule df + fingerprint cache.

Acceptance is result-for-result identity with the pre-optimization
semantics, not just speed: overlapping keywords, empty patterns,
overlong text, hit set / order / priority, and fingerprint coverage
(tool text / tokenizer / params / taxonomy version).
"""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intentkit.models import IntentSpec, RecognitionRequest
from intentkit.recognizers.plugins.bm25 import BM25Recognizer
from intentkit.recognizers.plugins.embedding import EmbeddingRecognizer
from intentkit.recognizers.plugins.setfit import SetFitRecognizer
from intentkit.recognizers.rule import RuleRecognizer, _SpecIndex
from intentkit.taxonomy import Taxonomy


def reference_df(spec, all_specs):
    """Pre-AC definition, verbatim."""
    out = {}
    for keyword in spec.keywords:
        out[keyword] = sum(
            1 for other in all_specs
            if other.name != spec.name and (
                any(keyword in k or k in keyword
                    for k in other.keywords)
                or any(keyword in e for e in other.examples)))
    return out


def spec(name, keywords=(), examples=(), **kw):
    return IntentSpec(name=name, description=f"{name} 说明",
                      keywords=list(keywords),
                      examples=list(examples), **kw)


class TestRuleDfEquivalence(unittest.TestCase):
    def assert_df_equal(self, specs):
        tax = Taxonomy(specs)
        index = RuleRecognizer()._indexed(tax)
        by_name = {e.spec.name: e for e in index}
        for s in specs:
            if s.fast_path_level == "off":
                continue
            self.assertEqual(by_name[s.name].keyword_df,
                             reference_df(s, specs), s.name)

    def test_overlapping_and_nested_keywords(self):
        self.assert_df_equal([
            spec("a", ["订单", "查订单", "订单查询", "单"],
                 ["查一下订单", "订单在哪"]),
            spec("b", ["订单", "取消订单"], ["取消我的订单"]),
            spec("c", ["发票", "订单发票"], ["开发票"]),
            spec("d", ["天气"], ["今天天气怎么样"]),
            spec("e", ["查", "查询"], ["查询订单状态"]),
        ])

    def test_empty_keyword_and_empty_texts(self):
        self.assert_df_equal([
            spec("a", [""], [""]),
            spec("b", ["订单"], []),
            spec("c", [], ["订单"]),
            spec("d", [], []),
            spec("e", ["", "订单"], ["查订单"]),
        ])

    def test_duplicate_keywords_across_specs(self):
        self.assert_df_equal([
            spec("a", ["订单", "订单"], ["订单"]),
            spec("b", ["订单"], ["订单"]),
            spec("c", ["订单"], []),
        ])

    def test_overlong_text(self):
        long_example = "无关填充" * 5000 + "订单查询" + "填充" * 5000
        self.assert_df_equal([
            spec("a", ["订单", "订单查询"], [long_example]),
            spec("b", ["查询", "查"], ["短"]),
            spec("c", ["天气"], ["晴" * 20000]),
        ])

    def test_randomized_against_reference(self):
        rng = random.Random(20261224)
        atoms = ["订", "订单", "查", "查询", "取消", "发票", "天气",
                 "机票", "订票", "", "a", "ab", "abc"]
        for trial in range(60):
            specs = []
            for i in range(rng.randint(1, 12)):
                specs.append(spec(
                    f"s{i}",
                    [rng.choice(atoms)
                     for _ in range(rng.randint(0, 4))],
                    ["".join(rng.choice(atoms)
                             for _ in range(rng.randint(0, 4)))
                     for _ in range(rng.randint(0, 3))]))
            self.assert_df_equal(specs)

    def test_recognize_order_and_priority_unchanged(self):
        tax = Taxonomy([
            spec("query_order", ["订单", "查订单"],
                 ["查一下我的订单"]),
            spec("cancel_order", ["订单", "取消订单"],
                 ["取消订单"]),
            spec("weather", ["天气"], ["今天天气"]),
        ])
        rec = RuleRecognizer()
        stage = rec.recognize(
            RecognitionRequest(text="查订单"), tax)
        # Nested keywords （订单 inside 查订单） count as one
        # mention since the guard-bypass batch -- not multi.
        self.assertEqual(
            [(c.intent, c.confidence, c.evidence)
             for c in stage.candidates],
            [("query_order", 0.74, "exact keywords: 查订单"),
             ("cancel_order", 0.74, "exact keywords: 订单")])


def stage_shape(stage):
    return (
        stage.decision,
        [(c.intent, c.confidence, c.evidence, c.authority)
         for c in stage.candidates],
        stage.answers,
    )


class TestFingerprintCacheEquivalence(unittest.TestCase):
    def make_tax(self, version="1"):
        return Taxonomy([
            spec("query_order", ["订单"], ["查订单"],
                 display_name="查订单"),
            spec("weather", ["天气"], ["今天天气怎么样"],
                 display_name="天气"),
            spec("book_flight", ["机票"], ["订机票"],
                 display_name="订机票"),
        ], name="t", version=version)

    def test_bm25_repeat_identical_and_touch_rebuilds(self):
        tax = self.make_tax()
        rec = BM25Recognizer()
        req = RecognitionRequest(text="查订单")
        first = stage_shape(rec.recognize(req, tax))
        self.assertEqual(first, stage_shape(rec.recognize(req, tax)))
        # In-place mutation + touch() must invalidate.
        tax.get("weather").examples.append("查订单天气")
        tax.get("weather").keywords.append("订单")
        tax.touch()
        changed = stage_shape(rec.recognize(req, tax))
        fresh = stage_shape(BM25Recognizer().recognize(req, tax))
        self.assertEqual(changed, fresh)

    def test_bm25_new_taxonomy_object_not_stale(self):
        rec = BM25Recognizer()
        req = RecognitionRequest(text="查订单")
        rec.recognize(req, self.make_tax())
        other = Taxonomy([
            spec("weather", ["天气"], ["今天天气"]),
        ], name="t", version="1")
        self.assertEqual(
            stage_shape(rec.recognize(req, other)),
            stage_shape(BM25Recognizer().recognize(req, other)))

    def test_bm25_params_change_result(self):
        tax = self.make_tax()
        req = RecognitionRequest(text="订单天气机票")
        rec = BM25Recognizer(top_k=1)
        self.assertEqual(len(rec.recognize(req, tax).candidates), 1)
        rec.top_k = 3
        self.assertGreater(len(rec.recognize(req, tax).candidates), 1)

    def test_embedding_repeat_identical_and_touch_rebuilds(self):
        calls = []

        def embed(texts):
            calls.append(list(texts))
            return [[float(t.count("订")), float(t.count("天")), 1.0]
                    for t in texts]

        tax = self.make_tax()
        rec = EmbeddingRecognizer(embed)
        req = RecognitionRequest(text="查订单")
        first = stage_shape(rec.recognize(req, tax))
        calls_after_first = len(calls)
        self.assertEqual(first, stage_shape(rec.recognize(req, tax)))
        # Second turn embeds only the query, never the seeds again.
        self.assertEqual(calls[-1], ["查订单"])
        self.assertEqual(len(calls), calls_after_first + 1)
        tax.get("weather").examples.append("订单天气")
        tax.touch()
        changed = stage_shape(rec.recognize(req, tax))
        fresh = stage_shape(EmbeddingRecognizer(embed).recognize(
            req, tax))
        self.assertEqual(changed, fresh)

    def test_setfit_live_hash_cached_and_touch_rebuilds(self):
        manifest = {
            "schema_version": 1, "model_version": "m1",
            "toolset_hash": "stale",
            "ordered_tool_ids": ["query_order", "weather",
                                 "book_flight"],
            "thresholds": {}, "router_mode": "active",
            "embedding_dim": 2,
        }
        rec = SetFitRecognizer(
            manifest=manifest,
            encode_fn=lambda text: [1.0, 0.0],
            head_weights=[[2.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            head_bias=[0.0, 0.0, 0.0])
        tax = self.make_tax()
        req = RecognitionRequest(text="查订单")
        first = rec.recognize(req, tax)
        second = rec.recognize(req, tax)
        self.assertEqual(stage_shape(first)[:2],
                         stage_shape(second)[:2])
        self.assertEqual(
            first.answers["setfit"]["toolset_hash"],
            second.answers["setfit"]["toolset_hash"])
        tax.get("weather").description = "改过的说明"
        tax.touch()
        third = rec.recognize(req, tax)
        self.assertNotEqual(
            first.answers["setfit"]["toolset_hash"],
            third.answers["setfit"]["toolset_hash"])


if __name__ == "__main__":
    unittest.main()
