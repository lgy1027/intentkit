"""Accuracy-contract pieces (2026-12-21, anti-overfit)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intentkit import Action, Engine, IntentSpec, LLMRecognizer, Taxonomy
from intentkit.tools.enrich import suggest_conflict_boundaries
from intentkit.tools.evaluate import run_gate
from intentkit.tools.lint import lint_taxonomy


def sibling_taxonomy():
    return Taxonomy([
        IntentSpec(
            name="pause_media", description="暂停正在播放的媒体播放",
            examples=["暂停一下", "先停住"], keywords=["暂停"]),
        IntentSpec(
            name="stop_media", description="停止正在播放的媒体播放",
            examples=["停掉播放", "别放了"], keywords=["停止播放"]),
        IntentSpec(
            name="get_weather", description="查询天气情况",
            examples=["明天天气怎么样"], keywords=["天气"]),
    ])


class BoundarySuggestTest(unittest.TestCase):
    """Slim 0.6.6: boundary generator degraded to suggestion text
    for human review; never writes the taxonomy."""

    def test_only_conflict_intents_and_no_writeback(self):
        tax = sibling_taxonomy()
        before = {n: tax.get(n).description for n in tax.names()}
        calls = []

        def chat(system, user):
            calls.append(user)
            if "pause_media" in user.splitlines()[0]:
                return "暂时停住之后还要继续用 pause_media;彻底结束播放转选 stop_media"
            return "彻底结束当前播放用 stop_media;只是暂时停住转选 pause_media"

        suggestions = suggest_conflict_boundaries(
            tax, chat, threshold=0.3)
        self.assertEqual(set(suggestions),
                         {"pause_media", "stop_media"})
        self.assertIn("stop_media", suggestions["pause_media"])
        # No auto-writeback: descriptions untouched.
        self.assertEqual(
            {n: tax.get(n).description for n in tax.names()}, before)
        self.assertFalse(any("get_weather" in c.splitlines()[0]
                             for c in calls))

    def test_chat_failure_skips_intent(self):
        tax = sibling_taxonomy()

        def chat(system, user):
            raise RuntimeError("boom")

        self.assertEqual(
            suggest_conflict_boundaries(tax, chat, threshold=0.3), {})

    def test_lint_conflict_report_suggests_boundary(self):
        tax = sibling_taxonomy()
        report = lint_taxonomy(tax, threshold=0.3, top_n=0)
        self.assertIn("suggest_conflict_boundaries", report.to_text())

    def test_lint_strips_boundary(self):
        tax = sibling_taxonomy()
        before = lint_taxonomy(tax, threshold=0.0, top_n=0)
        sim_before = {(p.a, p.b): p.similarity
                      for p in before.similar_pairs}
        tax.get("pause_media").description += (
            "【边界】与stop_media的区别:暂时停住用本意图,"
            "结束用对方 停止正在播放的媒体播放")
        after = lint_taxonomy(tax, threshold=0.0, top_n=0)
        sim_after = {(p.a, p.b): p.similarity
                     for p in after.similar_pairs}
        self.assertEqual(sim_before, sim_after)


class ClarifyExitRemovedTest(unittest.TestCase):
    """Slim 0.6.6: no {"clarify":[...]} exit, no bare-verb guard,
    no three-condition gate. pending_clarify state machine stays."""

    def _engine(self, payload):
        return Engine(sibling_taxonomy(),
                      recognizer=LLMRecognizer(
                          lambda s, u: json.dumps(payload)))

    def test_clarify_payload_not_a_two_candidate_clarify(self):
        result = self._engine(
            {"clarify": ["pause_media", "stop_media"]}
        ).recognize("停一下")
        self.assertNotEqual(
            {c.intent for c in result.candidates},
            {"pause_media", "stop_media"})
        self.assertNotEqual(result.action, Action.EXECUTE)

    def test_bare_verb_confident_llm_not_guarded(self):
        result = self._engine(
            {"intent": "pause_media", "confidence": 0.92, "slots": {}}
        ).recognize("停一下")
        self.assertEqual(result.intent, "pause_media")
        self.assertNotEqual(result.action, Action.CLARIFY)

    def test_compact_prompt_neutral_underdetermined_constraint(self):
        from intentkit.recognizers.llm import COMPACT_SYSTEM_PROMPT
        self.assertNotIn('{"clarify"', COMPACT_SYSTEM_PROMPT)
        self.assertIn("缺关键目标", COMPACT_SYSTEM_PROMPT)
        self.assertIn("0.70", COMPACT_SYSTEM_PROMPT)


class GateRunnerTest(unittest.TestCase):
    def _engine(self):
        def chat(system, user):
            if "心情" not in user:
                return json.dumps({"intent": "get_weather",
                                   "confidence": 0.95, "slots": {}})
            return json.dumps({"intent": "unknown",
                               "confidence": 0.9, "slots": {}})
        return Engine(sibling_taxonomy(),
                      recognizer=LLMRecognizer(chat))

    def test_metrics_and_gate(self):
        report = run_gate(self._engine(), [
            {"text": "明天天气怎么样", "intent": "get_weather"},
            {"text": "今天心情不错", "intent": None},
        ])
        self.assertEqual(report.intent_accuracy, 1.0)
        self.assertEqual(report.recall_at_k, 1.0)
        self.assertTrue(report.gate_passed)
        self.assertEqual(report.errors, [])

    def test_misexec_fails_gate(self):
        report = run_gate(self._engine(),
                          [{"text": "明天天气怎么样", "intent": None}])
        self.assertEqual(report.misexec, 1)
        self.assertFalse(report.gate_passed)
        # Rate allowance alone can pass a non-high-risk misexec.
        report2 = run_gate(self._engine(),
                           [{"text": "明天天气怎么样", "intent": None}],
                           max_misexec_rate=1.0)
        self.assertTrue(report2.gate_passed)

    def test_export_failures_shape(self):
        report = run_gate(self._engine(),
                          [{"text": "明天天气怎么样", "intent": None}])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "failures.jsonl"
            self.assertEqual(report.export_failures(path), 1)
            row = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(row["kind"], "recognition")
            self.assertIn("result", row)
            self.assertIn("trace", row)

if __name__ == "__main__":
    unittest.main()
