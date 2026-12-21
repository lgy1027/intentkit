"""Shadow health report + AsyncJsonlLogSink rotation (unittest
style so CI discover runs them). Synthetic logs are built with the
real entry builders, so field shapes cannot drift from production.
"""
import json
import tempfile
import time
import unittest
from pathlib import Path

from intentkit import AsyncJsonlLogSink
from intentkit.feedback import (
    build_feedback_entry, build_router_log_entry, Outcome)
from intentkit.tools.report import summarize_shadow_logs

HIGH = {"cancel_order"}


def turn(i, *, decision="direct_hit", top1="query_order",
         final="query_order", hash_="h1", text=None, expanded=False,
         status="ok", error=None, latency=5.0, feedback=None,
         legacy=False):
    text = text or f"utterance-{i}"
    router = build_router_log_entry(
        text=text,
        decision="low_confidence" if legacy else decision,
        raw_decision=None if legacy else decision,
        top1_risk=None if legacy else (
            "high" if top1 in HIGH else "low"),
        turn_id=None if legacy else f"turn-{i}",
        candidates=[{"intent": top1, "confidence": 0.91},
                    {"intent": "list_orders", "confidence": 0.05}],
        router_mode="shadow", toolset_hash=hash_, status=status,
        latency_ms=latency, error=error)
    trace = [{"stage": "step2",
              "detail": f"setfit status={status} decision={decision}",
              "latency_ms": latency}]
    if expanded:
        trace.append({"stage": "step4",
                      "detail": "none_of_above expanded=true "
                                "tail=[x]",
                      "latency_ms": 1.0})
    trace.append({"stage": "step5",
                  "detail": f"gate: action=execute intent={final} "
                            f"risk={'high' if final in HIGH else 'low'}"
                            " scope=10/10 retrieval=on",
                  "latency_ms": 0.1})
    recog = {
        "kind": "recognition", "namespace": "default",
        "id": f"log-{i}", "ts": "2026-12-18T00:00:00+00:00",
        **({} if legacy else
           {"turn_id": f"turn-{i}", "expanded": expanded}),
        "text": text,
        "result": {"intent": None if final == "unknown" else final,
                   "action": "execute", "confidence": 0.9,
                   "source": "llm", "slots": {}, "candidates": []},
        "trace": trace, "latency_ms": 100.0,
    }
    entries = [router, recog]
    if feedback is not None:
        outcome, correct = feedback
        entries.append(build_feedback_entry(
            log_id=f"log-{i}", outcome=outcome,
            correct_intent=correct))
    return entries


def log_lines(*groups):
    lines = []
    for group in groups:
        for entry in group:
            lines.append(json.dumps(entry, ensure_ascii=False))
    return lines


def pass_log(n_direct=210, n_oos=100):
    groups = [turn(i) for i in range(n_direct)]
    groups += [turn(1000 + i, decision="low_confidence",
                    top1="query_order", final="unknown")
               for i in range(n_oos)]
    return log_lines(*groups)


class TestVerdicts(unittest.TestCase):
    def test_pass(self):
        r = summarize_shadow_logs(pass_log())
        self.assertEqual(r.verdict, "PASS")
        self.assertEqual(r.direct_precision, 1.0)
        self.assertEqual(r.oos_false_direct_rate, 0.0)
        self.assertTrue(all(g.status == "PASS" for g in r.gates))

    def test_insufficient_despite_perfect_precision(self):
        r = summarize_shadow_logs(pass_log(n_direct=42))
        self.assertEqual(r.verdict, "INSUFFICIENT_DATA")
        gate = r.gates[0]
        self.assertEqual(gate.status, "INSUFFICIENT_DATA")
        self.assertIn("还差 158", gate.detail)

    def test_dogfood_profile_lower_bar(self):
        r = summarize_shadow_logs(pass_log(n_direct=60),
                                  profile="dogfood")
        self.assertEqual(r.verdict, "PASS")

    def test_fail_high_risk_false_direct(self):
        groups = [turn(i) for i in range(210)]
        groups.append(turn(999, top1="cancel_order",
                           final="query_order"))
        groups += [turn(2000 + i, decision="low_confidence",
                        final="unknown") for i in range(50)]
        r = summarize_shadow_logs(log_lines(*groups))
        self.assertEqual(r.verdict, "FAIL")
        self.assertEqual(r.high_risk_false_direct, 1)
        self.assertEqual(
            [g.status for g in r.gates if g.name == "高风险误直达"],
            ["FAIL"])

    def test_fail_oos_rate(self):
        groups = [turn(i) for i in range(210)]
        # 10 of 100 unknown turns falsely direct -> 10% > 1.5%
        groups += [turn(3000 + i, top1="query_order",
                        final="unknown") for i in range(10)]
        groups += [turn(4000 + i, decision="low_confidence",
                        final="unknown") for i in range(90)]
        r = summarize_shadow_logs(log_lines(*groups))
        self.assertEqual(r.verdict, "FAIL")
        self.assertAlmostEqual(r.oos_false_direct_rate, 0.10)

    def test_fail_expansion_rate(self):
        groups = [turn(i, expanded=(i < 80)) for i in range(210)]
        groups += [turn(5000 + i, decision="low_confidence",
                        final="unknown") for i in range(50)]
        r = summarize_shadow_logs(log_lines(*groups))
        self.assertEqual(r.verdict, "FAIL")  # 80/260 = 30.8% > 20%
        self.assertGreater(r.expansion_rate, 0.20)
        gate = [g for g in r.gates if g.name == "扩容率"][0]
        self.assertEqual(gate.status, "FAIL")
        self.assertIn("recall degraded", gate.detail)
        self.assertIn("80/260", gate.measured)

    def test_expansion_borderline_is_fail_not_insufficient(self):
        # 45/260 = 17.3%: measured, above the 15% bar -> FAIL
        # (borderline recall), never INSUFFICIENT_DATA.
        groups = [turn(i, expanded=(i < 45)) for i in range(210)]
        groups += [turn(5000 + i, decision="low_confidence",
                        final="unknown") for i in range(50)]
        r = summarize_shadow_logs(log_lines(*groups))
        self.assertAlmostEqual(r.expansion_rate, 45 / 260)
        gate = [g for g in r.gates if g.name == "扩容率"][0]
        self.assertEqual(gate.status, "FAIL")
        self.assertIn("borderline recall", gate.detail)
        self.assertIn("45/260", gate.measured)
        self.assertEqual(r.verdict, "FAIL")


class TestFeedbackJoin(unittest.TestCase):
    def test_zero_feedback_uses_agreement(self):
        r = summarize_shadow_logs(pass_log(n_direct=60),
                                  profile="dogfood")
        self.assertEqual(r.feedback_coverage, 0.0)
        self.assertEqual(r.direct_precision, 1.0)

    def test_feedback_correction_overrides_weak_label(self):
        # Online said query_order (agrees with shadow), user
        # corrected to cancel_order: must count as divergence.
        groups = [turn(i) for i in range(59)]
        groups.append(turn(
            99, feedback=(Outcome.USER_CORRECTED, "cancel_order")))
        groups += [turn(6000 + i, decision="low_confidence",
                        final="unknown") for i in range(50)]
        r = summarize_shadow_logs(log_lines(*groups),
                                  profile="dogfood")
        self.assertEqual(r.direct_correct, 59)
        self.assertEqual(r.divergence_total, 1)
        self.assertEqual(r.divergences[0].active_intent,
                         "cancel_order")
        self.assertIn("user_corrected", r.divergences[0].feedback)


class TestDirtyData(unittest.TestCase):
    def test_hash_bucket_and_corrupt_lines(self):
        groups = [turn(i, hash_="old") for i in range(30)]
        groups += [turn(100 + i, hash_="new") for i in range(60)]
        groups += [turn(7000 + i, decision="low_confidence",
                        final="unknown", hash_="new")
                   for i in range(50)]
        lines = log_lines(*groups)
        lines.insert(5, '{"kind": "recognition", "text": "trunc')
        lines.append("not json at all")
        r = summarize_shadow_logs(lines, profile="dogfood")
        self.assertEqual(r.toolset_hash, "new")
        self.assertEqual(r.skipped_old_hash, 30)
        self.assertEqual(r.corrupt_lines, 2)
        self.assertEqual(r.turns, 110)
        self.assertEqual(r.verdict, "PASS")

    def test_legacy_log_missing_fields_insufficient(self):
        # Old-format log: no turn_id / raw_decision / top1_risk /
        # expanded. Must not fuzzy-join or parse trace strings.
        groups = [turn(i, legacy=True) for i in range(60)]
        r = summarize_shadow_logs(log_lines(*groups),
                                  profile="dogfood")
        self.assertEqual(r.turns, 0)
        self.assertGreater(r.legacy_turns, 0)
        self.assertEqual(r.direct_total, 0)
        self.assertEqual(r.verdict, "INSUFFICIENT_DATA")

    def test_degraded_and_latency(self):
        groups = [turn(i, latency=float(i % 10 + 1))
                  for i in range(60)]
        groups += [turn(8000 + i, decision="gray_zone",
                        status="degraded", error="boom",
                        final="unknown") for i in range(10)]
        r = summarize_shadow_logs(log_lines(*groups),
                                  profile="dogfood")
        self.assertEqual(r.degraded_errors, 10)
        self.assertIsNotNone(r.latency_p95_ms)


class TestDivergenceExport(unittest.TestCase):
    def test_export_is_viewer_shaped_jsonl(self):
        groups = [turn(i) for i in range(59)]
        groups.append(turn(99, top1="query_order",
                           final="list_orders"))
        groups += [turn(9000 + i, decision="low_confidence",
                        final="unknown") for i in range(50)]
        r = summarize_shadow_logs(log_lines(*groups),
                                  profile="dogfood")
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "diff.jsonl"
            n = r.export_divergences(out)
            rows = [json.loads(l) for l in
                    out.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(n, 2)  # router + recognition
        self.assertEqual([row["kind"] for row in rows],
                         ["router_decision", "recognition"])
        # fields the trace viewer reads
        self.assertEqual(rows[0]["top1"], "query_order")
        self.assertIn("candidates", rows[0])
        self.assertIn("result", rows[1])
        self.assertIn("trace", rows[1])


class TestPerformance(unittest.TestCase):
    def test_50k_records_under_5s(self):
        groups = []
        for i in range(25000):  # 50k records total
            groups.append(turn(i, decision="gray_zone",
                               final="query_order"))
        lines = log_lines(*groups)
        start = time.perf_counter()
        r = summarize_shadow_logs(lines)
        elapsed = time.perf_counter() - start
        self.assertEqual(r.turns, 25000)
        self.assertLess(elapsed, 5.0,
                        f"50k records took {elapsed:.2f}s")


class TestLogSchemaFields(unittest.TestCase):
    def test_engine_turn_id_and_expanded(self):
        from intentkit import Engine, IntentSpec, Taxonomy
        from intentkit.feedback import begin_turn, end_turn
        entries = []
        eng = Engine(Taxonomy([IntentSpec(
            name="play_music", description="播放音乐",
            examples=["放一首晴天"], keywords=["放歌"])]),
            log_sink=entries.append)
        eng.recognize("放一首晴天")
        recog = entries[0]
        self.assertTrue(recog["turn_id"])
        self.assertIs(recog["expanded"], False)
        # router record built inside the same turn correlates
        token = begin_turn()
        try:
            router = build_router_log_entry(
                text="放一首晴天", decision="low_confidence",
                raw_decision="direct_hit", top1_risk="low",
                candidates=[{"intent": "play_music",
                             "confidence": 0.9}],
                router_mode="shadow", toolset_hash="h1")
        finally:
            end_turn(token)
        self.assertTrue(router["turn_id"])
        self.assertEqual(router["raw_decision"], "direct_hit")
        self.assertEqual(router["top1_risk"], "low")


class TestFeedbackTurnIdJoin(unittest.TestCase):
    def test_feedback_joins_by_turn_id_without_log_id(self):
        # Host persisted only result.turn_id; feedback arrives
        # after other turns, carrying no log_id at all.
        groups = [turn(i) for i in range(59)]
        groups.append(turn(99))
        groups += [turn(6000 + i, decision="low_confidence",
                        final="unknown") for i in range(50)]
        lines = log_lines(*groups)
        fb = build_feedback_entry(
            outcome=Outcome.USER_CORRECTED,
            correct_intent="cancel_order", turn_id="turn-99")
        self.assertIsNone(fb["log_id"])
        lines.append(json.dumps(fb, ensure_ascii=False))
        r = summarize_shadow_logs(lines, profile="dogfood")
        self.assertEqual(r.direct_correct, 59)
        self.assertEqual(r.divergence_total, 1)
        self.assertEqual(r.divergences[0].turn_id, "turn-99")
        self.assertEqual(r.divergences[0].active_intent,
                         "cancel_order")

    def test_engine_result_turn_id_and_cross_turn_report(self):
        from intentkit import Engine, IntentSpec, Outcome, Taxonomy
        from intentkit.feedback import current_turn_id
        entries = []
        eng = Engine(Taxonomy([IntentSpec(
            name="play_music", description="播放音乐",
            examples=["放一首晴天"], keywords=["放歌"])]),
            log_sink=entries.append)
        result = eng.recognize("放一首晴天")
        self.assertTrue(result.turn_id)
        self.assertEqual(result.turn_id, entries[0]["turn_id"])
        # ContextVar reset via token in finally: no leak.
        self.assertIsNone(current_turn_id())
        saved = result.turn_id
        eng.recognize("放一首晴天")  # a later turn, new ContextVar
        self.assertIsNone(current_turn_id())
        ok = eng.report_outcome(Outcome.USER_CORRECTED,
                                turn_id=saved,
                                correct_intent="play_music")
        self.assertTrue(ok)
        fb = entries[-1]
        self.assertEqual(fb["kind"], "feedback")
        self.assertEqual(fb["turn_id"], saved)
        self.assertIsNone(fb["log_id"])
        # no key at all -> no-op
        self.assertFalse(eng.report_outcome(Outcome.EXECUTED))


class TestMultiFileAndHeader(unittest.TestCase):
    def test_multi_file_cross_file_pairing(self):
        from intentkit.tools.report import main as report_main
        groups = [turn(i) for i in range(60)]
        groups += [turn(6000 + i, decision="low_confidence",
                        final="unknown") for i in range(50)]
        entries = [e for g in groups for e in g]
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "logs.jsonl.1"
            b = Path(td) / "logs.jsonl"
            # split mid-turn: router records in a, recognition
            # records in b -- pairing must not lose turns.
            a.write_text("\n".join(json.dumps(e, ensure_ascii=False)
                                   for e in entries
                                   if e["kind"] == "router_decision"),
                         encoding="utf-8")
            b.write_text("\n".join(json.dumps(e, ensure_ascii=False)
                                   for e in entries
                                   if e["kind"] == "recognition"),
                         encoding="utf-8")
            r = summarize_shadow_logs([a, b], profile="dogfood")
            self.assertEqual(r.turns, 110)
            self.assertEqual(r.unpaired_router, 0)
            self.assertEqual(r.unpaired_recognition, 0)
            self.assertEqual(r.verdict, "PASS")
            code = report_main([str(a), str(b),
                                "--profile", "dogfood"])
            self.assertEqual(code, 0)

    def test_header_slice_and_expansion_fraction(self):
        groups = [turn(i, hash_="abcdef0123456789",
                       expanded=(i < 6)) for i in range(60)]
        groups += [turn(6000 + i, decision="low_confidence",
                        final="unknown", hash_="abcdef0123456789")
                   for i in range(50)]
        lines = log_lines(*groups)
        lines.append("not json")
        r = summarize_shadow_logs(lines, profile="dogfood")
        text = r.to_text()
        self.assertIn("toolset_hash=abcdef01", text)
        self.assertIn("valid_turns=110", text)
        self.assertIn("skipped_other_hash=0", text)
        self.assertIn("skipped_legacy=0", text)
        self.assertIn("corrupt_lines=1", text)
        self.assertIn("扩容率 5.5%（6/110", text)


class TestSinkRotation(unittest.TestCase):
    def test_max_bytes_rotation_and_dropped_count(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "logs.jsonl"
            with AsyncJsonlLogSink(path, max_bytes=2000,
                                   backups=2) as sink:
                for i in range(200):
                    sink({"kind": "recognition", "i": i,
                          "text": "x" * 50})
            self.assertEqual(sink.dropped_count, 0)
            self.assertEqual(sink.dropped, 0)  # alias
            self.assertTrue(path.exists())
            self.assertTrue(Path(f"{path}.1").exists())
            self.assertLessEqual(path.stat().st_size, 2000 + 200)
            for p in (path, Path(f"{path}.1")):
                for line in p.read_text(
                        encoding="utf-8").splitlines():
                    json.loads(line)  # no torn lines

    def test_queue_overflow_counts_and_warns(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "logs.jsonl"
            sink = AsyncJsonlLogSink(path, max_queue=1)
            sink.close()
            with self.assertLogs("intentkit.feedback",
                                 level="WARNING"):
                sink({"kind": "recognition"})  # after close
            self.assertEqual(sink.dropped_count, 1)


if __name__ == "__main__":
    unittest.main()
