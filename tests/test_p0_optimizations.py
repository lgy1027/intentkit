"""P0 optimization tests: unknown short-circuit, schema conflict
guard, unit anchors, report cost line."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intentkit import Engine, IntentSpec, LLMRecognizer, SlotSpec, Taxonomy
from intentkit.models import Action, Candidate, RecognitionRequest
from intentkit.recognizers.base import DIRECT_HIT, StageResult
from intentkit.recognizers.plugins import BM25Recognizer
from intentkit.slots import (extract_slots, extract_slots_detailed,
                             ground_backend_slots)
from intentkit.tools.report import summarize_shadow_logs


def taxonomy(n=10):
    specs = [IntentSpec(name="query_weather", display_name="查天气",
                        description="查询天气", examples=["北京天气怎么样"],
                        keywords=["天气"],
                        slots=[SlotSpec("city", required=True, free_text=True,
                                        inheritable=True)]),
             IntentSpec(name="play_music", display_name="播放音乐",
                        description="播放歌曲", examples=["播放晴天", "我想听歌"],
                        keywords=["播放", "听歌"],
                        slots=[SlotSpec("song", required=True, free_text=True)])]
    specs += [IntentSpec(name=f"tool_{i}", description=f"功能{i}",
                         examples=[f"办理第{i}号业务"]) for i in range(n)]
    return Taxonomy(specs)


class CountingLLM:
    def __init__(self, intent="unknown"):
        self.calls = 0
        self.intent = intent

    def __call__(self, system, user):
        self.calls += 1
        return '{"intent": "%s", "confidence": 0.9, "slots": {}}' % self.intent


class UnknownCoarse:
    name = "unknown_coarse"

    def recognize(self, request, taxonomy):
        return StageResult(candidates=[Candidate("unknown", 0.95, self.name)],
                           decision=DIRECT_HIT)


class TestUnknownShortCircuit(unittest.TestCase):
    def engine(self, llm, tax=None):
        return Engine(tax or taxonomy(),
                      recognizer=LLMRecognizer(llm, routing="off"),
                      coarse_retriever=UnknownCoarse())

    def test_chitchat_skips_llm(self):
        llm = CountingLLM()
        r = self.engine(llm).recognize("今天心情真不错")
        self.assertEqual(r.action, Action.FALLBACK)
        self.assertEqual(llm.calls, 0)
        self.assertTrue(r.metadata["unknown_short_circuit"])
        self.assertEqual(r.metadata["llm_calls"], 0)

    def test_digit_evidence_blocks_short_circuit(self):
        llm = CountingLLM("query_weather")
        r = self.engine(llm).recognize("给阿强转200块钱")
        self.assertEqual(llm.calls, 1)
        self.assertFalse(r.metadata.get("unknown_short_circuit"))

    def test_active_context_blocks_short_circuit(self):
        llm = CountingLLM("play_music")
        eng = self.engine(llm)
        r1 = eng.recognize("播放晴天")
        # Force a clarify state, then a short reply must not be
        # swallowed as chitchat even if coarse says unknown.
        eng2 = Engine(taxonomy(),
                      recognizer=LLMRecognizer(CountingLLM("play_music"),
                                               routing="off"),
                      coarse_retriever=BM25Recognizer())
        r1 = eng2.recognize("我想听歌")
        self.assertEqual(r1.action, Action.CLARIFY)
        r2 = eng2.recognize("晴天", state=r1.next_state)
        self.assertEqual(r2.action, Action.EXECUTE)
        self.assertEqual(r2.slots.get("song"), "晴天")

    def test_small_scope_unknown_gate_still_runs(self):
        llm = CountingLLM()
        eng = self.engine(llm, tax=taxonomy(n=2))  # 4 tools < 8
        r = eng.recognize("讲个笑话")
        self.assertEqual(r.action, Action.FALLBACK)
        self.assertEqual(llm.calls, 0)

    def test_bm25_zero_overlap_unknown(self):
        stage = BM25Recognizer().recognize(
            RecognitionRequest(text="讲个笑话"), taxonomy())
        self.assertEqual(stage.decision, DIRECT_HIT)
        self.assertEqual(stage.candidates[0].intent, "unknown")

    def test_bm25_anchor_guard_rescues_short_commands(self):
        # Entity-heavy short commands lose every bigram when the
        # entity is in no example, but a declared anchor character
        # (display name / keyword) survives: the unknown verdict
        # must downgrade to low_confidence, never short-circuit.
        from intentkit.recognizers.base import LOW_CONFIDENCE
        for text in ("放青花瓷", "杭州天汽咋样"):
            stage = BM25Recognizer().recognize(
                RecognitionRequest(text=text), taxonomy())
            self.assertEqual(stage.decision, LOW_CONFIDENCE, text)
            self.assertTrue(stage.answers["unknown_anchor_guard"])
        # Pure chitchat with no anchor character still short-circuits.
        stage = BM25Recognizer().recognize(
            RecognitionRequest(text="你好呀"), taxonomy())
        self.assertEqual(stage.decision, DIRECT_HIT)
        self.assertEqual(stage.candidates[0].intent, "unknown")


class TestSchemaConflictGuard(unittest.TestCase):
    def room_spec(self):
        return IntentSpec(name="book_room", slots=[
            SlotSpec("party_size", type="integer", required=True, unit="个人"),
            SlotSpec("duration_hours", type="integer", required=True, unit="小时")])

    def test_unit_anchor_binds(self):
        slots = extract_slots(self.room_spec(), "订包间，8个人")
        self.assertEqual(slots, {"party_size": 8})
        slots = extract_slots(self.room_spec(), "订包间用2小时，6个人")
        self.assertEqual(slots, {"party_size": 6, "duration_hours": 2})

    def test_unanchored_number_not_bound(self):
        slots = extract_slots(self.room_spec(), "订包间，8")
        self.assertEqual(slots, {})

    def test_backend_echo_conflict_dropped(self):
        kept, _, dropped = ground_backend_slots(
            self.room_spec(), {"duration_hours": 8}, {}, "订包间，8个人")
        self.assertEqual(kept, {})
        self.assertIn("duration_hours", dropped)
        kept, _, _ = ground_backend_slots(
            self.room_spec(), {"party_size": 8}, {}, "订包间，8个人")
        self.assertEqual(kept, {"party_size": 8})

    def test_same_span_two_dates_dropped(self):
        spec = IntentSpec(name="trip", slots=[
            SlotSpec("start_date", type="date", required=True),
            SlotSpec("end_date", type="date", required=True)])
        self.assertEqual(extract_slots(spec, "明天出发"), {})

    def test_temporal_word_not_free_text_entity(self):
        spec = taxonomy().get("query_weather")
        kept, _, dropped = ground_backend_slots(
            spec, {"city": "明天"}, {}, "明天呢")
        self.assertEqual(kept, {})
        self.assertIn("city", dropped)


class TestUndeclaredUnitDegradation(unittest.TestCase):
    """Same-type numeric siblings with no declared unit: no silent
    binding -- clarify/LLM decides, never a guessed assignment."""

    def spec(self):
        return IntentSpec(name="book_room", display_name="订包间",
                          description="预订包间", examples=["订一个包间"],
                          keywords=["包间"], slots=[
                              SlotSpec("party_size", display_name="人数",
                                       type="integer", required=True,
                                       prompt="几个人?"),
                              SlotSpec("duration_hours", display_name="时长",
                                       type="integer", required=True,
                                       prompt="用几小时?")])

    def test_first_turn_numbers_unbound_without_unit(self):
        self.assertEqual(
            extract_slots(self.spec(), "订包间，8个人，2小时"), {})
        self.assertEqual(
            extract_slots(self.spec(), "订包间，2小时，8个人"), {})
        # Label evidence still binds: schema data, not a unit table.
        self.assertEqual(
            extract_slots(self.spec(), "人数8，时长2"),
            {"party_size": 8, "duration_hours": 2})

    def test_focused_multi_number_reply_binds_nothing(self):
        # Regression: awaiting party_size, "2小时，8个人" used to
        # bind party_size=2 (first number wins) and later execute
        # with the two values swapped.
        for reply in ("2小时，8个人", "8个人，2小时", "两小时，八个人"):
            self.assertEqual(
                extract_slots_detailed(self.spec(), reply,
                                       awaiting_slot="party_size"), {})
        # A single-number reply is unambiguous and still binds.
        detailed = extract_slots_detailed(self.spec(), "8个人",
                                          awaiting_slot="party_size")
        self.assertEqual(detailed["party_size"][0], 8)

    def test_backend_misbind_dropped_even_when_focused(self):
        kept, _, dropped = ground_backend_slots(
            self.spec(), {"party_size": 2, "duration_hours": 8}, {},
            "2小时，8个人", awaiting_slot="party_size")
        self.assertEqual(kept, {})
        self.assertEqual(sorted(dropped), ["duration_hours", "party_size"])

    def test_engine_clarifies_instead_of_swapped_execute(self):
        llm = CountingLLM("book_room")
        specs = [self.spec()] + [
            IntentSpec(name=f"tool_{i}", description=f"功能{i}",
                       examples=[f"办理第{i}号业务"]) for i in range(10)]
        eng = Engine(Taxonomy(specs),
                     recognizer=LLMRecognizer(llm, routing="off"))
        r1 = eng.recognize("订包间")
        self.assertEqual(r1.action, Action.CLARIFY)
        r2 = eng.recognize("2小时，8个人", state=r1.next_state)
        self.assertEqual(r2.action, Action.CLARIFY)
        self.assertEqual(r2.slots, {})
        r3 = eng.recognize("8", state=r2.next_state)
        self.assertEqual(r3.slots, {"party_size": 8})
        r4 = eng.recognize("2", state=r3.next_state)
        self.assertEqual(r4.action, Action.EXECUTE)
        self.assertEqual(r4.slots,
                         {"party_size": 8, "duration_hours": 2})


class TestSwallowedAnswerSplit(unittest.TestCase):
    def test_clarify_dropped_vs_uninherited(self):
        import importlib.util
        path = (Path(__file__).resolve().parents[1]
                / "examples" / "p0_eval" / "run_eval.py")
        spec = importlib.util.spec_from_file_location("p0_run_eval", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        def row(text, exp_slots, slots):
            return {"text": text, "exp_intent": "x", "exp_action": "execute",
                    "exp_slots": exp_slots, "intent": "x",
                    "action": "clarify", "slots": slots, "llm_calls": 0}

        def case(cid, rows):
            return {"id": cid, "bucket": "multi", "hard_negative": False,
                    "rows": rows, "tokens": 0}

        summary = mod.score([
            # Value stated first turn, never carried: P1.
            case("uninherited", [row("给小明发消息", {}, {}),
                                 row("明天见", {"recipient": "小明",
                                                "content": "明天见"},
                                     {"recipient": "明天见"})]),
            # Answer given this turn, dropped: P0.
            case("dropped", [row("订包间", {}, {}),
                             row("8个人", {"party_size": 8}, {})]),
            case("ok", [row("订包间", {}, {}),
                        row("8个人", {"party_size": 8},
                            {"party_size": 8})]),
        ])
        self.assertEqual(summary["fill_swallowed"], 2)
        self.assertEqual(summary["clarify_answer_dropped"], 1)
        self.assertEqual(summary["clarify_answer_dropped_detail"],
                         ["dropped"])
        self.assertEqual(summary["first_turn_free_text_uninherited"], 1)
        self.assertEqual(
            summary["first_turn_free_text_uninherited_detail"],
            ["uninherited"])


class TestReportCost(unittest.TestCase):
    def test_llm_calls_per_turn_and_source_mix(self):
        logs = []
        for i, (calls, source) in enumerate([(0, "bm25"), (1, "llm"),
                                             (1, "llm"), (2, "llm")]):
            tid = f"turn_{i}"
            logs.append({"kind": "router_decision", "turn_id": tid,
                         "raw_decision": "gray_zone", "top1_risk": "low",
                         "toolset_hash": "h1", "top1": "query_weather",
                         "top1_confidence": 0.5, "latency_ms": 1.0})
            logs.append({"kind": "recognition", "turn_id": tid, "id": str(i),
                         "text": "x", "expanded": False, "llm_calls": calls,
                         "result": {"intent": "query_weather",
                                    "source": source},
                         "trace": []})
        report = summarize_shadow_logs(logs, profile="dogfood")
        self.assertEqual(report.llm_calls_per_turn, 1.0)
        self.assertEqual(report.source_mix, {"bm25": 0.25, "llm": 0.75})
        self.assertIn("llm_calls_per_turn=1.0", report.to_text())


if __name__ == "__main__":
    unittest.main()
