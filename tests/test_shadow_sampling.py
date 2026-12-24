"""Shadow evidence prep: default_mask, sampling, annotation
validation, reflux routing (docs/SHADOW.md 取证）. Synthetic
entries use the real log builders where shapes matter."""
import json
import tempfile
import unittest
from pathlib import Path

from intentkit import Engine, IntentSpec, Outcome, Taxonomy, default_mask
from intentkit.feedback import (
    build_feedback_entry, build_router_log_entry)
from intentkit.tools import (
    find_suspects, merge_into_dataset, reflux_errors,
    sample_shadow_turns, validate_annotation_rows,
    write_annotation_rows)


def recog(i, *, intent="query_order", action="execute", slots=None,
          namespace="default", text=None):
    return {
        "kind": "recognition", "id": f"log-{i}",
        "turn_id": f"turn-{i}", "namespace": namespace,
        "text": text or f"utterance-{i}", "state": {},
        "result": {"intent": intent, "action": action,
                   "confidence": 0.9, "source": "llm",
                   "slots": slots or {}},
        "trace": [], "latency_ms": 1.0,
    }


def router(i, *, decision="direct_hit", top1="query_order",
           hash_="h1", namespace="default"):
    return build_router_log_entry(
        text=f"utterance-{i}", decision="low_confidence",
        raw_decision=decision, top1_risk="low",
        turn_id=f"turn-{i}",
        candidates=[{"intent": top1, "confidence": 0.91}],
        router_mode="shadow", toolset_hash=hash_,
        namespace=namespace)


class TestDefaultMask(unittest.TestCase):
    def test_pii_masked_typed(self):
        self.assertEqual(default_mask("打给13812345678"),
                         "打给[phone]")
        self.assertEqual(default_mask("+86 138-1234-5678"), "[phone]")
        self.assertEqual(default_mask("订单AB123456退款"),
                         "订单[id]退款")
        self.assertEqual(
            default_mask("身份证110101199001011234"), "身份证[id]")
        self.assertEqual(default_mask("卡6222021234567890123"),
                         "卡[number]")
        self.assertEqual(default_mask("卡6222 0212 3456 7890"),
                         "卡[number]")
        self.assertEqual(default_mask("订单AB-123456"), "订单[id]")
        self.assertEqual(
            default_mask("a.b+c@example.com https://x.com/?t=1"),
            "[email] [url]")

    def test_short_slot_values_survive(self):
        # Quantities / separated dates / short codes stay
        # annotatable for slot completeness.
        s = "订2张2026-12-24早上8点CA1832，数量123456"
        self.assertEqual(default_mask(s), s)

    def test_engine_masks_trace_and_feedback_note(self):
        entries = []
        eng = Engine(Taxonomy([IntentSpec(
            name="play_music", description="播放音乐",
            examples=["放一首晴天"], keywords=["放歌"])]),
            log_sink=entries.append, mask_fn=default_mask)
        result = eng.recognize("放一首晴天，电话13812345678")
        self.assertNotIn("13812345678",
                         json.dumps(entries[0], ensure_ascii=False))
        eng.report_outcome(Outcome.USER_CORRECTED,
                           turn_id=result.turn_id,
                           note="用户电话13812345678")
        self.assertEqual(entries[-1]["note"], "用户电话[phone]")


class TestSampling(unittest.TestCase):
    def entries(self):
        out = []
        # 0: negative (cancelled, reported by turn_id only)
        out += [recog(0), router(0),
                build_feedback_entry(outcome=Outcome.CANCELLED,
                                     turn_id="turn-0")]
        # 1: divergence (shadow direct != online final)
        out += [recog(1, intent="list_orders"), router(1)]
        # 2: negative + divergence (corrected away from direct)
        out += [recog(2), router(2),
                build_feedback_entry(
                    outcome=Outcome.USER_CORRECTED,
                    correct_intent="cancel_order", turn_id="turn-2")]
        # 3..12: consistent, bucket h1; 13..17: consistent h2
        for i in range(3, 13):
            out += [recog(i), router(i)]
        for i in range(13, 18):
            out += [recog(i), router(i, hash_="h2")]
        # 18: consistent, other namespace (own bucket)
        out += [recog(18, namespace="other"),
                router(18, namespace="other")]
        return out

    def test_all_negative_divergence_plus_bucketed_consistent(self):
        rows = sample_shadow_turns(self.entries(),
                                   consistent_per_bucket=3)
        by_turn = {r["_shadow"]["turn_id"]: r for r in rows}
        self.assertEqual(by_turn["turn-0"]["_shadow"]
                         ["sample_reasons"], ["negative"])
        self.assertEqual(by_turn["turn-1"]["_shadow"]
                         ["sample_reasons"], ["divergence"])
        self.assertEqual(by_turn["turn-2"]["_shadow"]
                         ["sample_reasons"],
                         ["negative", "divergence"])
        self.assertTrue(by_turn["turn-2"]["misexecuted"])
        consistent = [r for r in rows if r["_shadow"]
                      ["sample_reasons"] == ["consistent"]]
        # 3 per bucket x (h1, h2, other-namespace h1)
        self.assertEqual(len(consistent), 3 + 3 + 1)
        hashes = {(r["_shadow"]["namespace"],
                   r["_shadow"]["toolset_hash"])
                  for r in consistent}
        self.assertEqual(hashes, {("default", "h1"),
                                  ("default", "h2"),
                                  ("other", "h1")})
        self.assertTrue(all(r["_shadow"]["needs_review"]
                            for r in rows))
        self.assertTrue(all(r["_shadow"]["split"] == "dev"
                            for r in rows))

    def test_deterministic_and_locked_split(self):
        a = sample_shadow_turns(self.entries(),
                                consistent_per_bucket=3,
                                locked_fraction=0.5, seed=7)
        b = sample_shadow_turns(self.entries(),
                                consistent_per_bucket=3,
                                locked_fraction=0.5, seed=7)
        self.assertEqual(
            [(r["_shadow"]["turn_id"], r["_shadow"]["split"])
             for r in a],
            [(r["_shadow"]["turn_id"], r["_shadow"]["split"])
             for r in b])
        splits = {r["_shadow"]["split"] for r in a}
        self.assertEqual(splits, {"dev", "locked_candidate"})
        with self.assertRaises(ValueError):
            sample_shadow_turns([], locked_fraction=1.0)

    def test_find_suspects_joins_feedback_by_turn_id(self):
        suspects = find_suspects(self.entries())
        texts = {s.text for s in suspects}
        self.assertIn("utterance-0", texts)   # cancelled via turn_id
        self.assertIn("utterance-2", texts)   # corrected via turn_id


def labeled(row, **gold):
    row = json.loads(json.dumps(row))
    row.update(gold)
    row["_shadow"]["needs_review"] = False
    return row


class TestAnnotationAndReflux(unittest.TestCase):
    def base_row(self):
        rows = sample_shadow_turns(
            [recog(0, slots={"order_id": "AB123456"}), router(0),
             build_feedback_entry(outcome=Outcome.CANCELLED,
                                  turn_id="turn-0")])
        return rows[0]

    def test_validate_clean_and_unknown(self):
        row = labeled(self.base_row(), intent="query_order",
                      action="execute",
                      slots={"order_id": "AB123456"},
                      misexecuted=False)
        self.assertEqual(validate_annotation_rows([row]), [])
        unknown = labeled(self.base_row(), intent=None,
                          action="fallback", slots={},
                          misexecuted=True)
        self.assertEqual(validate_annotation_rows([unknown]), [])

    def test_validate_catches_label_slips(self):
        bad = labeled(self.base_row(), intent="unknown",
                      action="execute", slots={},
                      misexecuted=False)
        errors = validate_annotation_rows([bad])
        self.assertTrue(any("use null" in e for e in errors))
        # Executed, gold intent differs, misexecuted under-reported.
        bad2 = labeled(self.base_row(), intent="list_orders",
                       action="execute",
                       slots={"order_id": "AB123456"},
                       misexecuted=False)
        self.assertTrue(any("misexecuted=true" in e
                            for e in validate_annotation_rows([bad2])))
        # Slot-only difference on an executed turn counts too.
        bad3 = labeled(self.base_row(), intent="query_order",
                       action="execute", slots={"order_id": "ZZ999999"},
                       misexecuted=False)
        self.assertTrue(any("misexecuted=true" in e
                            for e in validate_annotation_rows([bad3])))

    def test_reflux_routing_and_locked_guard(self):
        dev = labeled(self.base_row(), intent="query_order",
                      action="execute",
                      slots={"order_id": "AB123456"},
                      misexecuted=False)
        self.assertEqual(reflux_errors([dev], "dev"), [])
        # dev rows can never become locked after the fact.
        self.assertTrue(reflux_errors([dev], "new_locked"))
        # Unlabeled rows: shadow_only only.
        raw = self.base_row()
        self.assertTrue(reflux_errors([raw], "dev"))
        self.assertEqual(reflux_errors([raw], "shadow_only"), [])
        # Locked candidate: refused by dev, ok for new_locked,
        # refused on exact-text overlap with dev/old locked.
        locked = labeled(self.base_row(), intent="query_order",
                         action="execute",
                         slots={"order_id": "AB123456"},
                         misexecuted=False)
        locked["_shadow"]["split"] = "locked_candidate"
        self.assertTrue(reflux_errors([locked], "dev"))
        self.assertEqual(reflux_errors([locked], "new_locked"), [])
        self.assertTrue(reflux_errors(
            [locked], "new_locked",
            existing_texts=[locked["text"]]))
        with self.assertRaises(ValueError):
            reflux_errors([], "prod")

    def test_merge_skips_unlabeled_and_locked(self):
        dev = labeled(self.base_row(), intent="query_order",
                      action="execute",
                      slots={"order_id": "AB123456"},
                      misexecuted=False)
        locked = json.loads(json.dumps(dev))
        locked["text"] = "locked utterance"
        locked["_shadow"]["split"] = "locked_candidate"
        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "dev.jsonl"
            report = merge_into_dataset(
                [dev, locked, self.base_row()], ds)
            self.assertEqual((report.added, report.skipped), (1, 2))
            merged = [json.loads(l) for l in
                      ds.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(merged[0]["action"], "execute")
        self.assertIs(merged[0]["misexecuted"], False)
        self.assertNotIn("_shadow", merged[0])

    def test_write_annotation_rows(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "anno.jsonl"
            self.assertEqual(
                write_annotation_rows([self.base_row()], out), 1)
            row = json.loads(out.read_text(encoding="utf-8"))
        self.assertTrue(row["_shadow"]["needs_review"])


if __name__ == "__main__":
    unittest.main()
