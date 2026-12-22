"""Funnel hardening (2026-12-21, Gemini design gate): Top-8,
rule recall boost, next-bucket expand. Sibling co-retrieval
removed in 0.6.6 slim (ablation: pool recall unchanged)."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intentkit import (
    Action, Engine, IntentSpec, LLMRecognizer, RecognitionRequest,
    Taxonomy,
)
from intentkit.recognizers.plugins.bm25 import BM25Recognizer
from intentkit.recognizers.plugins.common import expand_answers
from intentkit.snapshot import thaw_taxonomy


def _tax(n=10):
    specs = [
        IntentSpec(name="stop_music", description="停止播放音乐",
                   examples=["别放歌了"], keywords=["停音乐", "别放歌"]),
        IntentSpec(name="pause_media", description="暂停正在播放的媒体",
                   examples=["暂停一下"], keywords=["暂停"]),
        IntentSpec(name="mute", description="静音关闭声音",
                   examples=["静音"], keywords=["静音"]),
        IntentSpec(name="stop_broadcast", description="停止语音播报",
                   examples=["别念了"], keywords=["停播报", "别念"]),
        IntentSpec(name="play_music", description="播放音乐歌曲",
                   examples=["放首歌"], keywords=["放歌", "播放音乐"]),
    ]
    for i in range(n - len(specs)):
        specs.append(IntentSpec(
            name=f"filler_{i}", description=f"填充功能{i}",
            examples=[f"填充{i}"], keywords=[f"填充{i}"]))
    return Taxonomy(specs)


class FakeCoarse:
    name = "fake_coarse"

    def __init__(self, ranked):
        self.ranked = ranked
        self.seen_restrict = None

    def recognize(self, request, taxonomy):
        from intentkit.models import Candidate
        from intentkit.recognizers.base import StageResult
        return StageResult(
            candidates=[Candidate(name, 0.9 - i * 0.05, self.name)
                        for i, name in enumerate(self.ranked)],
            decision="gray_zone",
            answers=expand_answers(
                [(name, 0.9 - i * 0.05)
                 for i, name in enumerate(self.ranked)],
                len(self.ranked), 0.5))


def _engine(chat, coarse, tax=None, **kw):
    return Engine(tax or _tax(), recognizer=LLMRecognizer(
        chat, routing="off"), coarse_retriever=coarse,
        retrieval_min_tools=1, **kw)


class TestRuleBoost(unittest.TestCase):
    def test_keyword_boosted_into_pool_and_llm_vetoes(self):
        prompts = []

        def chat(system, user):
            prompts.append(user)
            return json.dumps({"intent": "unknown",
                               "confidence": 0.9, "slots": {}})

        # Coarse pool lacks stop_music; rule keyword 别放歌 boosts it.
        coarse = FakeCoarse(["play_music", "filler_0", "filler_1"])
        r = _engine(chat, coarse).recognize("别放歌了我想静静")
        self.assertIn("- stop_music:", prompts[0])
        self.assertIn("none_of_above", prompts[0])
        self.assertIsNone(r.intent)  # LLM vetoed: no execute
        self.assertNotEqual(r.action, Action.EXECUTE)
        trace = " ".join(t.detail for t in r.trace)
        self.assertIn("boosted_by=rule", trace)

    def test_exact_example_still_directs_zero_llm(self):
        calls = []

        def chat(system, user):
            calls.append(user)
            return json.dumps({"intent": "unknown",
                               "confidence": 0.9, "slots": {}})

        r = _engine(chat, FakeCoarse(["play_music"])).recognize(
            "别放歌了")
        self.assertEqual(r.intent, "stop_music")
        self.assertEqual(r.action, Action.EXECUTE)
        self.assertEqual(calls, [])

    def test_keyword_direct_opt_in_restores_direct(self):
        calls = []

        def chat(system, user):
            calls.append(user)
            return json.dumps({"intent": "unknown",
                               "confidence": 0.9, "slots": {}})

        tax = _tax()
        tax.get("stop_music").rule_fast_path = True
        tax.touch()
        r = _engine(chat, FakeCoarse(["stop_music"]), tax=tax,
                    ).recognize("停音乐别放歌")
        self.assertEqual(r.intent, "stop_music")
        self.assertEqual(calls, [])


class TestSiblingCoRetrievalRemoved(unittest.TestCase):
    def test_siblings_not_pulled_into_pool(self):
        prompts = []

        def chat(system, user):
            prompts.append(user)
            return json.dumps({"intent": "stop_music",
                               "confidence": 0.9, "slots": {}})

        coarse = FakeCoarse(["stop_music", "filler_0"])
        r = _engine(chat, coarse).recognize("停一下")
        for name in ("pause_media", "mute", "stop_broadcast"):
            self.assertNotIn(f"- {name}:", prompts[0])
        self.assertEqual(r.intent, "stop_music")

    def test_legacy_confusable_json_still_loads(self):
        # Old taxonomy JSON with confusable_with / conflict_neighbors
        # loads, fields ignored and not re-emitted.
        tax = Taxonomy.from_dict({
            "conflict_neighbors": {"a": ["b"]},
            "intents": [
                {"name": "a", "confusable_with": ["b"]},
                {"name": "b", "confusable_with": ["a"]},
            ]})
        self.assertEqual(tax.names(), ["a", "b"])
        d = tax.to_dict()
        self.assertNotIn("conflict_neighbors", d)
        for intent in d["intents"]:
            self.assertNotIn("confusable_with", intent)
        thawed = thaw_taxonomy(_tax())
        self.assertEqual(thawed.names(), _tax().names())


class TestTopKAndExpand(unittest.TestCase):
    def test_bm25_default_top8_thick_index(self):
        tax = _tax(12)
        stage = BM25Recognizer().recognize(
            RecognitionRequest(text="别放歌"), tax)
        self.assertLessEqual(len(stage.candidates), 8)
        self.assertEqual(stage.candidates[0].intent, "stop_music")
        # Keyword-only material is indexed (thick definition).
        stage = BM25Recognizer().recognize(
            RecognitionRequest(text="停播报"), tax)
        self.assertEqual(stage.candidates[0].intent,
                         "stop_broadcast")

    def test_expand_next_bucket_not_full(self):
        ranked = [(f"i{i}", 1.0 - i * 0.01) for i in range(30)]
        tail = expand_answers(ranked, 8, 0.5)["expand"]["tail"]
        self.assertEqual([t["intent"] for t in tail],
                         [f"i{i}" for i in range(8, 16)])


if __name__ == "__main__":
    unittest.main()
