"""Atomic hot reload acceptance (Gemini-finalized v0.4):
in-flight requests never tear, example appends keep pending,
contract changes schema_drift-reset, enrich-gate failure keeps
the old snapshot, rollback restores, namespaces stay isolated.
Plus: monotonic registry_version decoupled from schema_hash,
enrich cache reuse, bounded history, writer serialization."""
import json
import threading
import unittest

from intentkit import (
    Engine, IntentSpec, ReloadError, SlotSpec, Taxonomy)
from intentkit.models import Action, Candidate
from intentkit.recognizers.base import StageResult


def music_taxonomy():
    return Taxonomy([
        IntentSpec(
            name="play_music", description="播放音乐",
            examples=["我想听歌"], keywords=["听歌"],
            slots=[SlotSpec(name="song", required=True,
                            free_text=True, prompt="想听什么歌?")]),
        IntentSpec(
            name="apply_refund", description="申请退款", risk="high",
            examples=["我要退款"], keywords=["退款"],
            slots=[SlotSpec(name="order_id", required=True,
                            pattern=r"(AB\d+)")]),
    ])


def tool(name, description):
    return {"name": name, "description": description,
            "inputSchema": {"type": "object", "properties": {},
                            "required": []}}


class TestInFlightNoTear(unittest.TestCase):
    def test_reload_mid_request_serves_pinned_snapshot(self):
        holder = {}

        class ReloadingRecognizer:
            name = "reloading"

            def recognize(self, request, taxonomy):
                if "play_music" in taxonomy:
                    # Reload lands while this request is in flight.
                    holder["engine"].reload(taxonomy=Taxonomy([
                        IntentSpec(name="play_video",
                                   description="播视频",
                                   examples=["我想看视频"],
                                   keywords=["看视频"])]))
                    intent = "play_music"
                else:
                    intent = "play_video"
                return StageResult(candidates=[Candidate(
                    intent=intent, confidence=0.95,
                    source="reloading")])

        engine = Engine(music_taxonomy(),
                        recognizer=ReloadingRecognizer(),
                        fast_path=None)
        holder["engine"] = engine
        r = engine.recognize("随便来点什么")
        # Served entirely from the pinned v1 snapshot.
        self.assertEqual(r.intent, "play_music")
        self.assertEqual(r.metadata["registry_version"], 1)
        self.assertEqual(engine.registry_version, 2)
        # Next request sees the new registry.
        r2 = engine.recognize("我想看视频")
        self.assertEqual(r2.intent, "play_video")
        self.assertEqual(r2.metadata["registry_version"], 2)

    def test_concurrent_recognize_during_reloads(self):
        engine = Engine(music_taxonomy())
        errors = []

        def reader():
            try:
                for _ in range(60):
                    r = engine.recognize("我想听歌")
                    assert r.intent == "play_music", r
                    assert r.metadata["registry_version"] >= 1
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=reader)
                   for _ in range(4)]
        for t in threads:
            t.start()
        for i in range(20):
            engine.reload(feedback_examples={
                "play_music": [f"放首歌吧{i}"]})
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(engine.registry_version, 21)


class TestPendingAndDrift(unittest.TestCase):
    def test_unrelated_changes_preserve_pending(self):
        engine = Engine(music_taxonomy(), state_secret="test-secret")
        fill = engine.recognize("我想听歌").next_state
        confirm = engine.recognize("订单AB123456我要退款").next_state
        for i in range(7):
            changed = music_taxonomy()
            changed.register(IntentSpec(f"extra{i}"))
            engine.reload(changed)
        self.assertEqual(engine.recognize("晴天", state=fill).action, Action.EXECUTE)
        self.assertEqual(engine.recognize("确认", state=confirm).action, Action.EXECUTE)

    def test_removing_tool_drops_its_feedback_and_pending(self):
        engine = Engine(music_taxonomy(), state_secret="test-secret")
        engine.reload(feedback_examples={"apply_refund": ["退钱吧"]})
        state = engine.recognize("订单AB123456我要退款").next_state
        changed = music_taxonomy()
        changed.remove("apply_refund")
        snap = engine.reload(changed)
        self.assertNotIn("apply_refund", snap.feedback_examples)
        result = engine.recognize("确认", state=state)
        self.assertEqual(result.metadata.get("state_reset_reason"), "schema_drift")
        self.assertNotEqual(result.action, Action.EXECUTE)

    def test_append_examples_keeps_pending(self):
        engine = Engine(music_taxonomy())
        r1 = engine.recognize("我想听歌")
        self.assertEqual(r1.action, Action.CLARIFY)
        before = engine.snapshot()
        snap = engine.reload(feedback_examples={
            "play_music": ["来点音乐吧"]})
        self.assertEqual(snap.registry_version,
                         before.registry_version + 1)
        self.assertEqual(snap.schema_hash, before.schema_hash)
        r2 = engine.recognize("晴天", state=r1.next_state)
        self.assertEqual((r2.intent, r2.action),
                         ("play_music", Action.EXECUTE))
        self.assertEqual(r2.slots.get("song"), "晴天")
        # The appended example is live for fresh turns too.
        self.assertEqual(
            engine.recognize("来点音乐吧").intent, "play_music")

    def test_contract_change_schema_drift_smooth_reset(self):
        engine = Engine(music_taxonomy(), state_secret="s3cret")
        r1 = engine.recognize("订单AB123456我要退款")
        self.assertEqual(r1.action, Action.CONFIRM)
        changed = music_taxonomy()
        changed.get("apply_refund").slots.append(
            SlotSpec(name="reason", required=True))
        snap = engine.reload(taxonomy=changed)
        self.assertNotEqual(snap.schema_hash,
                            engine.snapshot_history()[-1].schema_hash)
        r2 = engine.recognize("确认", state=r1.next_state)
        self.assertNotEqual(r2.action, Action.EXECUTE)
        self.assertEqual(r2.metadata.get("state_reset_reason"),
                         "schema_drift")


class TestGateFailure(unittest.TestCase):
    def test_enrich_gate_failure_keeps_old_snapshot(self):
        engine = Engine(music_taxonomy())
        before = engine.snapshot()

        def garbage_chat(system, user):
            return "not json at all"

        with self.assertRaises(ReloadError):
            engine.reload(
                tools=[tool("create_invoice", "为客户开具发票")],
                enrich_chat=garbage_chat)
        self.assertIs(engine.snapshot(), before)
        self.assertEqual(engine.registry_version, 1)
        self.assertEqual(
            engine.recognize("我想听歌").intent, "play_music")

    def test_invalid_candidate_keeps_old_snapshot(self):
        engine = Engine(music_taxonomy())
        before = engine.snapshot()
        with self.assertRaises(ReloadError):
            engine.reload(feedback_examples={"nope": ["x"]})
        self.assertIs(engine.snapshot(), before)


class TestRollback(unittest.TestCase):
    def test_rollback_restores_with_fresh_version(self):
        engine = Engine(music_taxonomy())
        engine.reload(taxonomy=Taxonomy([
            IntentSpec(name="play_video", description="播视频",
                       examples=["我想看视频"], keywords=["看视频"])]))
        self.assertEqual(engine.registry_version, 2)
        self.assertIsNone(engine.recognize("我想听歌").intent)
        snap = engine.rollback()
        # Content restored, version monotonic (never reused).
        self.assertEqual(snap.registry_version, 3)
        self.assertEqual(engine.registry_version, 3)
        self.assertEqual(
            engine.recognize("我想听歌").intent, "play_music")

    def test_rollback_no_history_raises(self):
        engine = Engine(music_taxonomy())
        with self.assertRaises(ReloadError):
            engine.rollback()

    def test_history_bounded_to_five(self):
        engine = Engine(music_taxonomy())
        for i in range(8):
            engine.reload(feedback_examples={
                "play_music": [f"例子{i}"]})
        history = engine.snapshot_history()
        self.assertEqual(len(history), 5)
        self.assertEqual(
            [s.registry_version for s in history],
            [4, 5, 6, 7, 8])
        snap = engine.rollback(to_version=4)
        self.assertEqual(snap.registry_version, 10)


class TestNamespaceIsolation(unittest.TestCase):
    def test_reload_one_namespace_other_untouched(self):
        engine = Engine(music_taxonomy())
        engine.load_namespace(music_taxonomy(), namespace="tenant-b")
        b_before = engine.snapshot("tenant-b")
        engine.reload(feedback_examples={
            "play_music": ["来点音乐吧"]})
        self.assertEqual(engine.registry_version, 2)
        self.assertIs(engine.snapshot("tenant-b"), b_before)
        self.assertEqual(
            engine.snapshot("tenant-b").registry_version, 1)
        self.assertEqual(
            engine.recognize("我想听歌",
                             namespace="tenant-b").intent,
            "play_music")
        # And the other direction.
        engine.rollback(namespace="tenant-b") \
            if engine.snapshot_history("tenant-b") else None
        engine.reload(taxonomy=Taxonomy([
            IntentSpec(name="play_video", description="播视频",
                       examples=["我想看视频"], keywords=["看视频"])]),
            namespace="tenant-b")
        self.assertEqual(engine.registry_version, 2)
        self.assertEqual(
            engine.recognize("我想听歌").intent, "play_music")


class TestEnrichCacheReuse(unittest.TestCase):
    GENERATED = {
        "examples": ["帮我开张发票", "开票", "给客户开发票",
                     "麻烦开一下发票", "我要开具发票", "开张发票给我"],
        "keywords": ["开票", "开发票", "开具发票"],
        "slot_patterns": {},
    }

    def test_unchanged_tool_reuses_cache(self):
        calls = []

        def chat(system, user):
            calls.append(user)
            return json.dumps(self.GENERATED, ensure_ascii=False)

        engine = Engine(music_taxonomy())
        tools = [tool("create_invoice", "为客户开具发票")]
        engine.reload(tools=tools, enrich_chat=chat)
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            engine.recognize("帮我开张发票").intent,
            "create_invoice")
        # Same raw schema + same prompt version: no new LLM call,
        # enrichment still applied.
        engine.reload(tools=tools, enrich_chat=chat)
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            engine.recognize("帮我开张发票").intent,
            "create_invoice")
        # Prompt-version bump invalidates the cache key.
        engine.reload(tools=tools, enrich_chat=chat,
                      enrich_prompt_version="2")
        self.assertEqual(len(calls), 2)

    def test_merge_order_feedback_on_top(self):
        def chat(system, user):
            return json.dumps(self.GENERATED, ensure_ascii=False)

        engine = Engine(music_taxonomy())
        engine.reload(
            tools=[tool("create_invoice", "为客户开具发票")],
            enrich_chat=chat,
            feedback_examples={"create_invoice": ["开个票呗"]})
        examples = engine.taxonomy.get("create_invoice").examples
        self.assertEqual(examples[-1], "开个票呗")
        self.assertIn("帮我开张发票", examples)
        self.assertEqual(
            engine.recognize("开个票呗").intent, "create_invoice")


class TestWriterSerialization(unittest.TestCase):
    def test_concurrent_reloads_serialize_versions(self):
        engine = Engine(music_taxonomy())
        errors = []

        def writer(n):
            try:
                for i in range(10):
                    engine.reload(feedback_examples={
                        "play_music": [f"w{n}-{i}"]})
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=writer, args=(n,))
                   for n in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(engine.registry_version, 31)
        versions = [s.registry_version
                    for s in engine.snapshot_history()]
        self.assertEqual(versions, sorted(versions))


if __name__ == "__main__":
    unittest.main()
