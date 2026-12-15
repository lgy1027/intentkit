"""P0 hardening tests (Gemini 定稿, pre-release必做).

1. Hot-update version pin: session state binds snapshot_id;
   pending/queue tool deleted/renamed -> safe-cancel + clarify,
   never similar-tool mapping; expired pin rebuilds after
   reference check; newly added uncalibrated tool never direct.
2. Slot provenance + hard validation: every slot records
   source + raw_span, confirm display carries it; LLM fill
   failing pattern/enum/type/range drops to clarify; schema
   default is not filled without allow_default.
3. Clarify direct-through + embedding query denoise.
"""
import json
import sys
import unittest
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intentkit import Engine, IntentSpec, LLMRecognizer, SlotSpec, Taxonomy
from intentkit.models import Action, RecognitionRequest
from intentkit.recognizers.plugins import EmbeddingRecognizer
from intentkit.recognizers.plugins.common import clean_query
from intentkit.slots import hard_validate_value, validate_slots

FIXED_NOW = lambda: datetime(2026, 12, 13, 9, 0)


def tax_v1():
    return Taxonomy([
        IntentSpec(
            name="play_music", description="播放歌曲", risk="low",
            examples=["我想听歌", "放首歌"],
            keywords=["听歌", "放首"],
            slots=[SlotSpec(name="song", required=True,
                            free_text=True, prompt="想听什么歌?")]),
        IntentSpec(
            name="delete_file", description="删除文件", risk="high",
            examples=["删除文件", "删掉这个文件"],
            keywords=["删除文件", "删掉"],
            slots=[SlotSpec(name="file_name", required=True,
                            free_text=True, prompt="删哪个文件?")]),
    ])


def tax_v2_renamed():
    # delete_file renamed to remove_file (similar tool exists).
    return Taxonomy([
        IntentSpec(
            name="play_music", description="播放歌曲", risk="low",
            examples=["我想听歌", "放首歌"],
            keywords=["听歌", "放首"],
            slots=[SlotSpec(name="song", required=True,
                            free_text=True, prompt="想听什么歌?")]),
        IntentSpec(
            name="remove_file", description="删除文件", risk="high",
            examples=["删除文件", "删掉这个文件"],
            keywords=["删除文件", "删掉"],
            slots=[SlotSpec(name="file_name", required=True,
                            free_text=True, prompt="删哪个文件?")]),
    ])


class TestVersionPin(unittest.TestCase):
    def test_state_binds_snapshot_id(self):
        eng = Engine(tax_v1(), now_fn=FIXED_NOW)
        r1 = eng.recognize("我想听歌")
        self.assertEqual(r1.action, Action.CLARIFY)
        self.assertEqual(r1.next_state["snapshot_id"],
                         eng.snapshot().snapshot_id)
        self.assertEqual(r1.metadata["snapshot_id"],
                         eng.snapshot().snapshot_id)

    def test_deleted_pending_tool_safe_cancel_clarify(self):
        eng = Engine(tax_v1(), now_fn=FIXED_NOW)
        r1 = eng.recognize("删除文件")
        self.assertEqual(r1.intent, "delete_file")
        eng.reload(taxonomy=tax_v2_renamed())
        r2 = eng.recognize("报告.pdf", state=r1.next_state)
        # Safe-cancel + clarify; never mapped to remove_file,
        # never executed.
        self.assertEqual(r2.action, Action.CLARIFY)
        self.assertIsNone(r2.intent)
        self.assertEqual(r2.metadata.get("stale_tools_cancelled"),
                         ["delete_file"])
        self.assertNotEqual(r2.intent, "remove_file")

    def test_valid_refs_rebuild_onto_new_snapshot(self):
        eng = Engine(tax_v1(), now_fn=FIXED_NOW)
        r1 = eng.recognize("我想听歌")
        v2 = tax_v1()
        v2.get("play_music").examples = ["我想听歌", "放首歌", "来首歌"]
        eng.reload(taxonomy=v2)
        r2 = eng.recognize("晴天", state=r1.next_state)
        self.assertEqual(r2.intent, "play_music")
        self.assertEqual(r2.slots.get("song"), "晴天")

    def test_expired_pin_rebuilds_after_ref_check(self):
        eng = Engine(tax_v1(), now_fn=FIXED_NOW)
        r1 = eng.recognize("我想听歌")
        state = dict(r1.next_state)
        state["snapshot_id"] = "default:v999:deadbeef0000"
        r2 = eng.recognize("晴天", state=state)
        self.assertEqual(r2.slots.get("song"), "晴天")
        self.assertTrue(any("expired pin" in t.detail
                            for t in r2.trace))

    def test_new_tool_not_direct(self):
        # 12 tools so coarse retrieval is enabled; the 12th is
        # added by reload and must not direct_hit.
        def make(names):
            return Taxonomy([
                IntentSpec(name=n, description=f"工具{n}", risk="low",
                           examples=[f"执行{n}操作", f"做{n}这件事"],
                           keywords=[n])
                for n in names])
        base = [f"tool_{i}" for i in range(11)]
        eng = Engine(make(base), now_fn=FIXED_NOW,
                     coarse_retriever=EmbeddingRecognizer(
                         lambda texts: [
                             [1.0 if "tool_new" in t else 0.0, 0.0]
                             for t in texts]))
        eng.reload(taxonomy=make(base + ["tool_new"]))
        self.assertIn("tool_new", eng.snapshot().new_intents)
        r = eng.recognize("执行tool_new操作")
        self.assertTrue(any("uncalibrated" in t.detail
                            for t in r.trace))


class TestSlotProvenanceAndHardValidation(unittest.TestCase):
    def test_slot_sources_and_confirm_display(self):
        eng = Engine(tax_v1(), now_fn=FIXED_NOW)
        r = eng.recognize("删除文件报告.pdf")
        if r.action == Action.CONFIRM:
            src = r.slot_sources.get("file_name") or {}
            self.assertIn(src.get("source"),
                          ("rule", "llm", "user_clarify", "entity"))
            self.assertTrue(r.metadata.get("confirm_display"))
        # Clarify path also records sources for filled slots.
        r1 = eng.recognize("我想听歌")
        r2 = eng.recognize("晴天", state=r1.next_state)
        self.assertEqual(
            r2.slot_sources["song"]["source"], "user_clarify")
        self.assertEqual(r2.slot_sources["song"]["raw_span"], [0, 2])

    def test_hard_validate_value(self):
        enum_slot = SlotSpec(name="leave_type", type="enum",
                             choices=["annual", "sick"],
                             choice_aliases={"annual": ["年假"]})
        self.assertTrue(hard_validate_value(enum_slot, "年假"))
        self.assertFalse(hard_validate_value(enum_slot, "婚假"))
        ranged = SlotSpec(name="score", type="integer",
                          minimum=1, maximum=5)
        self.assertTrue(hard_validate_value(ranged, 3))
        self.assertFalse(hard_validate_value(ranged, 9900))
        self.assertFalse(hard_validate_value(ranged, "abc"))
        patterned = SlotSpec(name="order_id", type="string",
                             pattern=r"^[A-Z]{2}\d{6}$")
        self.assertTrue(hard_validate_value(patterned, "AB123456"))
        self.assertFalse(hard_validate_value(patterned, "随便写的"))

    def test_llm_fill_hard_dropped_to_clarify(self):
        # Direct-hit tool whose single-schema LLM fill returns an
        # out-of-range value: dropped, flow clarifies, no execute.
        spec = IntentSpec(
            name="rate_service", description="给服务评分", risk="low",
            examples=["给服务打分", "评价一下服务"],
            keywords=["打分", "评分"],
            slots=[SlotSpec(name="score", required=True,
                            type="integer", minimum=1, maximum=5,
                            prompt="打几分?")])
        others = [IntentSpec(name=f"other_{i}", description=f"其他{i}",
                             examples=[f"其他{i}操作"], keywords=[f"其他{i}"])
                  for i in range(11)]
        tax = Taxonomy([spec] + others)

        def chat(system, user):
            return json.dumps({"slots": {"score": 9900}})

        eng = Engine(
            tax, now_fn=FIXED_NOW,
            recognizer=LLMRecognizer(chat, routing="off"),
            coarse_retriever=EmbeddingRecognizer(
                lambda texts: [
                    [1.0, 0.0] if ("打分" in t or "评分" in t)
                    else [0.0, 1.0] for t in texts]))
        r = eng.recognize("给服务打分，打个分吧")
        self.assertNotEqual(r.action, Action.EXECUTE)
        self.assertNotIn("score", r.slots)

    def test_default_not_filled_without_allow_default(self):
        spec = IntentSpec(
            name="book", slots=[
                SlotSpec(name="cabin", required=True, type="enum",
                         choices=["economy", "business"],
                         default="economy")])
        self.assertEqual(validate_slots(spec, {}), {})
        spec.slots[0].allow_default = True
        self.assertEqual(validate_slots(spec, {}),
                         {"cabin": "economy"})


class TestLightweight(unittest.TestCase):
    def test_clean_query(self):
        self.assertEqual(clean_query("你好，请问一下查订单"), "查订单")
        self.assertEqual(clean_query("麻烦帮我看看天气怎么样谢谢"),
                         "天气怎么样")
        self.assertEqual(clean_query("你好"), "你好")
        self.assertEqual(clean_query("查订单"), "查订单")

    def test_clarify_direct_through_and_fallback(self):
        calls = {"pending": 0}

        def chat(system, user):
            if "四态" in system or "pending" in system.lower():
                calls["pending"] += 1
            return json.dumps({"candidates": [
                {"intent": "unknown", "confidence": 0.5}],
                "slots": {}})

        eng = Engine(tax_v1(), now_fn=FIXED_NOW,
                     recognizer=LLMRecognizer(chat, routing="off"))
        r1 = eng.recognize("删除文件")
        r2 = eng.recognize("报告.pdf", state=r1.next_state)
        self.assertEqual(r2.slots.get("file_name"), "报告.pdf")
        self.assertTrue(any("direct-through" in t.detail
                            for t in r2.trace))
        # Cancel marker falls back, never direct-fills.
        r3 = eng.recognize("算了，不删了", state=r1.next_state)
        self.assertNotEqual(r3.action, Action.EXECUTE)
        self.assertNotEqual(r3.slots.get("file_name"), "算了，不删了")


if __name__ == "__main__":
    unittest.main()
