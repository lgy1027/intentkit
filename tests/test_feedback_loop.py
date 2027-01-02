"""Log-feedback loop: Engine log_sink/report_outcome (core
feedback.py) + offline tools (intentkit.tools.feedback)."""
import asyncio
import json
import re
import tempfile
import unittest
import warnings
from pathlib import Path

from intentkit import Engine, IntentSpec, Outcome, SlotSpec, Taxonomy
from intentkit.tools import (
    JsonlLogSink,
    annotation_rows,
    apply_enrich_candidates,
    bucket_stats,
    compare_evaluation,
    enrich_candidates,
    export_annotation,
    find_suspects,
    load_dataset,
    load_log,
    merge_into_dataset,
)


def make_taxonomy():
    return Taxonomy([
        IntentSpec(
            name="play_music", description="播放音乐",
            examples=["放一首晴天", "我想听歌"],
            keywords=["放歌", "听歌"],
            slots=[SlotSpec(name="song", required=True, free_text=True,
                            prompt="想听什么歌?")],
        ),
        IntentSpec(
            name="play_news", description="播放新闻",
            examples=["播报新闻"], keywords=["新闻"],
        ),
        IntentSpec(
            name="apply_refund", description="申请退款", risk="high",
            examples=["我要退款"], keywords=["退款"],
            slots=[SlotSpec(name="order_id", required=True,
                            pattern=r"([A-Z]{2}\d{6})",
                            prompt="订单号?")],
        ),
    ], name="feedback-test")


def recognition_entry(eid, text, intent, action, confidence=0.95,
                      session=None, state_summary=None, slots=None):
    entry = {
        "kind": "recognition", "id": eid, "ts": "2026-12-13T00:00:00+00:00",
        "text": text, "state_summary": state_summary or {}, "state": {},
        "result": {"intent": intent, "action": action,
                   "confidence": confidence, "source": "rule",
                   "slots": slots or {}, "candidates": [], "intents": []},
        "trace": [], "latency_ms": 1.0,
    }
    if session:
        entry["session_id"] = session
    return entry


def feedback_entry(log_id, outcome, correct_intent=None):
    entry = {"kind": "feedback", "id": f"fb-{log_id}", "log_id": log_id,
             "outcome": outcome}
    if correct_intent is not None:
        entry["correct_intent"] = correct_intent
    return entry


class LogRecordingTests(unittest.TestCase):
    def test_entry_completeness_and_log_id(self):
        entries = []
        # mask_fn=False: raw retention is explicit opt-in now;
        # this test asserts the raw entry shape.
        eng = Engine(make_taxonomy(), log_sink=entries.append,
                     mask_fn=False)
        result = eng.recognize("放一首晴天",
                               metadata={"session_id": "s1"})
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        self.assertEqual(entry["kind"], "recognition")
        self.assertEqual(entry["id"], result.metadata["log_id"])
        self.assertEqual(entry["text"], "放一首晴天")
        self.assertEqual(entry["session_id"], "s1")
        self.assertIn("ts", entry)
        self.assertGreaterEqual(entry["latency_ms"], 0)
        logged = entry["result"]
        self.assertEqual(logged["intent"], "play_music")
        self.assertEqual(logged["action"], result.action.value)
        self.assertEqual(logged["source"], result.source)
        self.assertTrue(logged["candidates"])
        self.assertEqual(len(logged["intents"]), 1)
        self.assertTrue(entry["trace"])

    def test_state_summary_and_signature_never_logged(self):
        entries = []
        eng = Engine(make_taxonomy(), log_sink=entries.append,
                     state_secret="sekret")
        first = eng.recognize("我想听歌")
        self.assertIn("_sig", first.next_state)
        eng.recognize("晴天", state=first.next_state)
        entry = entries[1]
        self.assertNotIn("_sig", json.dumps(entry))
        self.assertEqual(entry["state_summary"]["active_intent"],
                         "play_music")
        self.assertEqual(entry["state_summary"]["awaiting_slot"], "song")
        # Sanitized state keeps the v1 shape for offline replay.
        self.assertEqual(entry["state"]["v"], 1)

    def test_sink_off_zero_impact(self):
        eng = Engine(make_taxonomy())
        result = eng.recognize("放一首晴天")
        self.assertNotIn("log_id", result.metadata)
        self.assertFalse(eng.report_outcome("whatever", Outcome.EXECUTED))

    def test_sink_failure_never_breaks_turn(self):
        def bad_sink(entry):
            raise RuntimeError("disk full")

        eng = Engine(make_taxonomy(), log_sink=bad_sink)
        result = eng.recognize("放一首晴天")
        self.assertEqual(result.intent, "play_music")
        self.assertFalse(eng.report_outcome("x", "executed"))

    def test_mask_fn_covers_text_and_slots(self):
        entries = []
        mask = lambda s: re.sub(r"\d", "*", s)  # noqa: E731
        eng = Engine(make_taxonomy(), log_sink=entries.append,
                     mask_fn=mask)
        eng.recognize("我要退款，订单号AB123456")
        blob = json.dumps(entries[0], ensure_ascii=False)
        self.assertNotIn("123456", blob)
        self.assertIn("AB******", blob)

    def test_broken_mask_fails_closed(self):
        entries = []

        def bad_mask(s):
            raise ValueError("nope")

        eng = Engine(make_taxonomy(), log_sink=entries.append,
                     mask_fn=bad_mask)
        eng.recognize("放一首晴天")
        self.assertEqual(entries[0]["text"], "[mask-error]")

    def test_async_logging(self):
        entries = []
        eng = Engine(make_taxonomy(), log_sink=entries.append)
        result = asyncio.run(eng.recognize_async("播报新闻"))
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["id"], result.metadata["log_id"])
        self.assertEqual(entries[0]["result"]["intent"], "play_news")

    def test_report_outcome_entry(self):
        entries = []
        eng = Engine(make_taxonomy(), log_sink=entries.append)
        result = eng.recognize("播报新闻")
        ok = eng.report_outcome(result.metadata["log_id"],
                                "user_corrected",
                                correct_intent="play_music")
        self.assertTrue(ok)
        fb = entries[1]
        self.assertEqual(fb["kind"], "feedback")
        self.assertEqual(fb["log_id"], result.metadata["log_id"])
        self.assertEqual(fb["outcome"], "user_corrected")
        self.assertEqual(fb["correct_intent"], "play_music")
        with self.assertRaises(ValueError):
            eng.report_outcome("x", "not_an_outcome")

    def test_report_outcome_turn_id_positional_rerouted(self):
        # Misplaced turn_id in the log_id slot must warn and still
        # land in the turn_id field, never silently lose the join.
        entries = []
        eng = Engine(make_taxonomy(), log_sink=entries.append)
        result = eng.recognize("播报新闻")
        self.assertTrue(result.turn_id.startswith("turn_"))
        with self.assertWarns(UserWarning):
            ok = eng.report_outcome(result.turn_id, Outcome.EXECUTED)
        self.assertTrue(ok)
        fb = entries[-1]
        self.assertEqual(fb["turn_id"], result.turn_id)
        self.assertIsNone(fb["log_id"])

    def test_report_outcome_legacy_and_keyword_no_warning(self):
        entries = []
        eng = Engine(make_taxonomy(), log_sink=entries.append)
        result = eng.recognize("播报新闻")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertTrue(eng.report_outcome(
                result.metadata["log_id"], Outcome.EXECUTED))
            self.assertTrue(eng.report_outcome(
                Outcome.EXECUTED, turn_id=result.turn_id))
            self.assertTrue(eng.report_outcome(
                outcome=Outcome.EXECUTED, turn_id=result.turn_id))
        self.assertEqual(entries[-3]["log_id"],
                         result.metadata["log_id"])
        self.assertEqual(entries[-1]["turn_id"], result.turn_id)


class SuspectDetectionTests(unittest.TestCase):
    def test_negative_outcomes_and_mismatch(self):
        entries = [
            recognition_entry("1", "我要退款", "apply_refund", "confirm"),
            feedback_entry("1", "confirm_rejected"),
            recognition_entry("2", "播报新闻", "play_news", "execute"),
            feedback_entry("2", "user_corrected", "play_music"),
            recognition_entry("3", "放一首晴天", "play_music", "execute"),
            feedback_entry("3", "executed"),
            recognition_entry("4", "我想听歌", "play_music", "clarify"),
            feedback_entry("4", "clarify_answered"),
        ]
        suspects = find_suspects(entries)
        self.assertEqual(len(suspects), 2)
        by_text = {s.text: s for s in suspects}
        self.assertIn("confirm_rejected", by_text["我要退款"].reasons)
        corrected = by_text["播报新闻"]
        self.assertIn("user_corrected", corrected.reasons)
        self.assertIn("intent_mismatch", corrected.reasons)
        self.assertEqual(corrected.suspected_gold, "play_music")

    def test_low_confidence_execute(self):
        entries = [
            recognition_entry("1", "放首歌", "play_music", "execute",
                              confidence=0.6),
            recognition_entry("2", "播报新闻", "play_news", "execute",
                              confidence=0.99),
        ]
        suspects = find_suspects(entries)
        self.assertEqual(len(suspects), 1)
        self.assertEqual(suspects[0].reasons, ["low_confidence_execute"])
        self.assertEqual(find_suspects(entries, low_confidence=0.5), [])

    def test_fallback_restated_same_session(self):
        entries = [
            recognition_entry("1", "帮我放一下那个歌", None, "fallback",
                              session="s1"),
            recognition_entry("2", "帮我放一下歌", "play_music",
                              "clarify", session="s1"),
            recognition_entry("3", "今天股票怎么样", None, "fallback",
                              session="s2"),
            recognition_entry("4", "明天天气如何", None, "fallback",
                              session="s2"),
        ]
        suspects = find_suspects(entries)
        self.assertEqual(len(suspects), 1)
        self.assertEqual(suspects[0].reasons, ["fallback_restated"])

    def test_dedupe_and_buckets(self):
        entries = []
        for i in range(3):
            entries.append(recognition_entry(
                str(i), "我要退款!", "apply_refund", "confirm"))
            entries.append(feedback_entry(str(i), "cancelled"))
        entries.append(recognition_entry(
            "9", "转人工吧", None, "human"))
        entries.append(feedback_entry("9", "human_transferred"))
        suspects = find_suspects(entries)
        self.assertEqual(len(suspects), 2)
        self.assertEqual(suspects[0].count, 3)  # most frequent first
        stats = bucket_stats(suspects)
        self.assertEqual(stats["total_occurrences"], 4)
        self.assertEqual(stats["by_intent"]["apply_refund"], 3)
        self.assertEqual(stats["by_reason"]["cancelled"], 3)
        self.assertEqual(stats["by_reason"]["human_transferred"], 1)


class AnnotationMergeTests(unittest.TestCase):
    def test_export_and_merge_roundtrip(self):
        entries = [
            recognition_entry("1", "播报新闻", "play_news", "execute"),
            feedback_entry("1", "user_corrected", "play_music"),
            recognition_entry("2", "今天股票怎么样", None, "fallback",
                              session="s1"),
            recognition_entry("3", "今天股票怎么样呢", None, "fallback",
                              session="s1"),
        ]
        suspects = find_suspects(entries)
        with tempfile.TemporaryDirectory() as tmp:
            anno = Path(tmp) / "anno.jsonl"
            self.assertEqual(export_annotation(suspects, anno), 2)
            rows = load_dataset(anno)
            self.assertTrue(all(r["_feedback"]["needs_review"]
                                for r in rows))
            # Human fixes gold on the fallback row.
            for row in rows:
                if row["text"].startswith("今天股票"):
                    row["intent"] = None
                # Human labeled: flip needs_review or merge
                # whitelist refuses the row (shadow/DoS group).
                row["_feedback"]["needs_review"] = False
            dataset = Path(tmp) / "dataset.jsonl"
            dataset.write_text(
                json.dumps({"text": "播报新闻", "intent": "play_news"},
                           ensure_ascii=False) + "\n",
                encoding="utf-8")
            report = merge_into_dataset(rows, dataset)
            self.assertEqual(report.added, 2)
            self.assertEqual(report.duplicates, 0)
            self.assertEqual(report.total, 3)
            # Re-merge is all duplicates; provenance stripped.
            report2 = merge_into_dataset(rows, dataset)
            self.assertEqual((report2.added, report2.duplicates), (0, 2))
            merged = load_dataset(dataset)
            self.assertTrue(all("_feedback" not in r for r in merged))
            corrected = [r for r in merged
                         if r["intent"] == "play_music"]
            self.assertEqual(len(corrected), 1)
            self.assertEqual(corrected[0]["text"], "播报新闻")
            # action/misexecuted gold survive the merge.
            self.assertEqual(corrected[0]["action"], "execute")
            self.assertIs(corrected[0]["misexecuted"], True)

    def test_annotation_rows_prefill(self):
        entries = [
            recognition_entry("1", "播报新闻", "play_news", "execute",
                              slots={"x": 1}),
            feedback_entry("1", "cancelled"),
        ]
        rows = annotation_rows(find_suspects(entries))
        self.assertEqual(rows[0]["intent"], "play_news")  # prediction
        self.assertEqual(rows[0]["slots"], {"x": 1})


class EnrichFeedbackTests(unittest.TestCase):
    def test_candidates_skip_unreviewed_guesses(self):
        rows = [
            {"text": "来点音乐", "intent": "play_music",
             "_feedback": {"needs_review": True,
                           "predicted_intent": "play_music",
                           "correct_intent": None}},
            {"text": "听首歌吧", "intent": "play_music",
             "_feedback": {"needs_review": True,
                           "predicted_intent": "play_news",
                           "correct_intent": "play_music"}},
            {"text": "放点歌听听", "intent": "play_music"},
            {"text": "今天股票怎么样", "intent": None},
        ]
        candidates = enrich_candidates(rows)
        self.assertEqual(candidates, {"play_music": ["听首歌吧",
                                                     "放点歌听听"]})

    def test_apply_filters_cross_fire_and_touches(self):
        taxonomy = make_taxonomy()
        before = taxonomy.version_counter
        report = apply_enrich_candidates(taxonomy, {
            "play_music": ["来点音乐吧", "播报新闻", "放一首晴天"],
            "no_such_intent": ["随便说说"],
        })
        self.assertIn("来点音乐吧", report.added["play_music"])
        # Overlaps play_news example / duplicate of own example: dropped.
        self.assertEqual(len(report.dropped["play_music"]), 2)
        self.assertEqual(report.unknown_intents, ["no_such_intent"])
        self.assertGreater(taxonomy.version_counter, before)
        self.assertIn("来点音乐吧",
                      taxonomy.get("play_music").examples)


class JsonlSinkAndLoopTests(unittest.TestCase):
    def test_jsonl_sink_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "logs.jsonl"
            with JsonlLogSink(path) as sink:
                eng = Engine(make_taxonomy(), log_sink=sink)
                result = eng.recognize("播报新闻")
                eng.report_outcome(result.metadata["log_id"],
                                   Outcome.CANCELLED)
            entries = load_log(path)
            self.assertEqual([e["kind"] for e in entries],
                             ["recognition", "feedback"])

    def test_full_loop_compare_evaluation(self):
        # Log -> suspect -> annotate -> merge -> evaluate before/after
        # -> enrich candidates applied -> utterance now recognized.
        entries = []
        eng = Engine(make_taxonomy(), log_sink=entries.append)
        result = eng.recognize("来点音乐吧")
        self.assertIsNone(result.intent)  # rule layer misses it
        eng.report_outcome(result.metadata["log_id"],
                           Outcome.USER_CORRECTED,
                           correct_intent="play_music")
        suspects = find_suspects(entries)
        self.assertEqual(len(suspects), 1)
        rows = annotation_rows(suspects)
        for row in rows:  # human confirmed the gold
            row["_feedback"]["needs_review"] = False
        before = [{"text": "播报新闻", "intent": "play_news"}]
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "dataset.jsonl"
            merge_into_dataset(before, dataset)
            report = merge_into_dataset(rows, dataset)
            self.assertEqual(report.added, 1)
            after = load_dataset(dataset)
        comparison = compare_evaluation(eng, before, after)
        self.assertEqual(comparison["delta"]["total"], 1)
        self.assertLess(comparison["after"]["accuracy"],
                        comparison["before"]["accuracy"])
        # Feed the confirmed utterance back as an example; the rule
        # layer now catches it (clarify for the missing song slot).
        # v0.4: candidates land via atomic reload, not in-place
        # taxonomy mutation.
        candidates = enrich_candidates(rows)
        self.assertEqual(candidates, {"play_music": ["来点音乐吧"]})
        eng.reload(feedback_examples=candidates)
        again = eng.recognize("来点音乐吧")
        self.assertEqual(again.intent, "play_music")


if __name__ == "__main__":
    unittest.main()
