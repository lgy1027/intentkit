"""v0.2 tests: importer, calibration, probe behavior, reference scenarios."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intentkit import (
    Action,
    DecisionPolicy,
    Engine,
    IntentSpec,
    SlotSpec,
    Taxonomy,
    import_tools,
    normalize_intent_name,
    tools_to_taxonomy_dict,
)
from intentkit.tools import (
    PlattCalibrator, calibration_report, evaluate,
    expected_calibration_error, fit_calibrator, load_dataset)
from intentkit.tools.calibration import fit_platt
from intentkit.recognizers.base import StageResult
from intentkit.models import Candidate

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class TestImporter(unittest.TestCase):
    def test_mcp_style(self):
        taxonomy = import_tools([{
            "name": "music.play",
            "description": "播放歌曲",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "song": {"type": "string", "description": "歌名"},
                    "volume": {"type": "integer", "description": "音量"},
                },
                "required": ["song"],
            },
        }], name="t", version="1")
        spec = taxonomy.get("music_play")
        self.assertIsNotNone(spec)
        self.assertEqual(spec.tool, "music.play")
        self.assertEqual(spec.description, "播放歌曲")
        slots = {s.name: s for s in spec.slots}
        self.assertTrue(slots["song"].required)
        self.assertTrue(slots["song"].free_text)
        self.assertFalse(slots["volume"].required)
        # required slots first (clarify order)
        self.assertEqual(spec.slots[0].name, "song")

    def test_openai_style_and_enum(self):
        taxonomy = import_tools([{
            "type": "function",
            "function": {
                "name": "translate",
                "description": "翻译",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target": {"type": "string", "enum": ["en", "ja"]},
                    },
                    "required": ["target"],
                },
            },
        }])
        slot = taxonomy.get("translate").slots[0]
        self.assertEqual(slot.choices, ["en", "ja"])
        self.assertFalse(slot.free_text)

    def test_mixed_list_and_dict_wrapper(self):
        tools = {"tools": [
            {"name": "a-tool", "description": "A", "inputSchema": {}},
            {"type": "function",
             "function": {"name": "b_tool", "description": "B", "parameters": {}}},
        ]}
        d = tools_to_taxonomy_dict(tools, name="x")
        self.assertEqual([i["name"] for i in d["intents"]], ["a_tool", "b_tool"])
        # generated dict round-trips through Taxonomy
        self.assertEqual(len(Taxonomy.from_dict(d)), 2)

    def test_normalize_name(self):
        self.assertEqual(normalize_intent_name("Web-Search"), "web_search")
        self.assertEqual(normalize_intent_name("music.play"), "music_play")
        self.assertEqual(normalize_intent_name("3d_print"), "tool_3d_print")


class TestCalibration(unittest.TestCase):
    def test_platt_identity_by_default(self):
        cal = PlattCalibrator()
        self.assertAlmostEqual(cal.calibrate(0.8), 0.8, places=6)

    def test_fit_reduces_ece_on_overconfident_pairs(self):
        # 90% confident but only 60% correct -> calibration pulls down.
        pairs = [(0.9, i < 60) for i in range(100)]
        cal = fit_platt(pairs)
        before = expected_calibration_error(pairs)
        after = expected_calibration_error(
            [(cal.calibrate(c), ok) for c, ok in pairs]
        )
        self.assertLess(after, before)
        self.assertLess(cal.calibrate(0.9), 0.9)

    def test_apply_preserves_order_and_copies(self):
        cal = PlattCalibrator(a=0.5, b=0.0)
        cands = [Candidate("a", 0.9), Candidate("b", 0.6)]
        out = cal.apply(cands)
        self.assertEqual([c.intent for c in out], ["a", "b"])
        self.assertEqual(cands[0].confidence, 0.9)  # originals untouched

    def test_ece_perfect_and_empty(self):
        self.assertEqual(expected_calibration_error([]), 0.0)
        self.assertAlmostEqual(
            expected_calibration_error([(1.0, True)] * 10), 0.0, places=6
        )

    def test_engine_calibrator_applied_before_policy(self):
        taxonomy = Taxonomy([IntentSpec(
            name="play_music", description="播放", examples=["放歌"],
            keywords=["放歌"],
        )])
        raw = Engine(taxonomy).recognize("放歌")
        # Strong down-calibration: confidence drops below clarify bar.
        cal = PlattCalibrator(a=0.1, b=-2.0)
        calibrated = Engine(taxonomy, calibrator=cal).recognize("放歌")
        self.assertLess(calibrated.confidence, raw.confidence)
        self.assertEqual(calibrated.action, Action.FALLBACK)
        self.assertTrue(any(t.stage == "calibration" for t in calibrated.trace))

    def test_fit_calibrator_on_dataset(self):
        taxonomy = Taxonomy.load(EXAMPLES / "voice-assistant" / "intents.json")
        engine = Engine(taxonomy)
        dataset = load_dataset(EXAMPLES / "voice-assistant" / "dataset.jsonl")
        cal = fit_calibrator(engine, dataset)
        self.assertIsInstance(cal, PlattCalibrator)
        report = calibration_report(engine, dataset)
        self.assertGreater(report["samples"], 50)
        self.assertLessEqual(
            report["ece_after_in_sample"], report["ece_before"] + 1e-9
        )


class CountingRecognizer:
    """Fake main backend that would switch topics if probed."""

    name = "fake"

    def __init__(self):
        self.calls = 0

    def recognize(self, request, taxonomy):
        self.calls += 1
        return StageResult(candidates=[Candidate("refund", 0.99, "fake")])


def _music_taxonomy():
    return Taxonomy([
        IntentSpec(
            name="play_music", description="播放歌曲", examples=["我想听歌"],
            keywords=["听歌"],
            slots=[SlotSpec(name="song", required=True, free_text=True,
                            prompt="想听什么歌?")],
        ),
        IntentSpec(name="refund", description="退款", examples=["我要退款"],
                   keywords=["退款"], risk="high"),
    ])


class TestProbeBehavior(unittest.TestCase):
    STATE = {"v": 1, "context": {"active_intent": "play_music",
             "slots": {}, "awaiting_slot": "song", "attempts": 0}}

    def test_default_probe_is_rule_only(self):
        fake = CountingRecognizer()
        engine = Engine(_music_taxonomy(), recognizer=fake)
        result = engine.recognize("晴天", state=dict(self.STATE))
        self.assertEqual(fake.calls, 0)  # main backend never woken
        self.assertEqual(result.intent, "play_music")
        self.assertEqual(result.slots.get("song"), "晴天")

    def test_probe_with_backend_opt_in(self):
        fake = CountingRecognizer()
        engine = Engine(_music_taxonomy(), recognizer=fake,
                        probe_with_backend=True)
        result = engine.recognize("晴天", state=dict(self.STATE))
        self.assertGreaterEqual(fake.calls, 1)
        self.assertEqual(result.intent, "refund")  # backend probe switched

    def test_rule_probe_still_switches_on_clear_command(self):
        fake = CountingRecognizer()
        engine = Engine(_music_taxonomy(), recognizer=fake)
        result = engine.recognize("我要退款", state=dict(self.STATE))
        self.assertEqual(result.intent, "refund")


class TestReferenceScenarios(unittest.TestCase):
    def test_general_agent_loads_and_evaluates(self):
        taxonomy = Taxonomy.load(EXAMPLES / "general-agent" / "intents.json")
        self.assertEqual(len(taxonomy), 10)
        self.assertEqual(taxonomy.get("send_email").risk, "high")
        self.assertEqual(taxonomy.get("book_flight").risk, "high")
        self.assertTrue(all(s.tool for s in taxonomy.all()))
        report = evaluate(
            Engine(taxonomy),
            load_dataset(EXAMPLES / "general-agent" / "dataset.jsonl"),
        )
        self.assertGreaterEqual(report.total, 100)
        self.assertGreater(report.unknown_total, 15)  # open-ended shape

    def test_general_agent_intents_regenerable_from_tools(self):
        tools = json.loads(
            (EXAMPLES / "general-agent" / "tools.json").read_text(encoding="utf-8")
        )
        imported = import_tools(tools)
        committed = Taxonomy.load(EXAMPLES / "general-agent" / "intents.json")
        self.assertEqual(set(imported.names()), set(committed.names()))

    def test_vertical_service_fallback_to_human(self):
        taxonomy = Taxonomy.load(EXAMPLES / "vertical-service" / "intents.json")
        engine = Engine(
            taxonomy, policy=DecisionPolicy(fallback_action=Action.HUMAN)
        )
        result = engine.recognize("今天天气怎么样")
        self.assertEqual(result.action, Action.HUMAN)
        report = evaluate(
            engine, load_dataset(EXAMPLES / "vertical-service" / "dataset.jsonl")
        )
        self.assertGreaterEqual(report.total, 100)
        self.assertIn("human", report.action_distribution)

    def test_vertical_high_risk_confirm_flow(self):
        taxonomy = Taxonomy.load(EXAMPLES / "vertical-service" / "intents.json")
        engine = Engine(
            taxonomy, policy=DecisionPolicy(fallback_action=Action.HUMAN)
        )
        # Single keyword hit (0.86) on a high-risk intent -> confirm first.
        result = engine.recognize("退款，订单 AB123456")
        self.assertEqual(result.intent, "apply_refund")
        self.assertEqual(result.action, Action.CONFIRM)
        confirmed = engine.recognize("好", state=result.next_state)
        self.assertEqual(confirmed.action, Action.EXECUTE)


if __name__ == "__main__":
    unittest.main()
