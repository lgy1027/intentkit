"""Batch-3 P1 repro tests (audit 2026-12-24): relative-quantity
comparison contexts, grounding tightening, plugin boundary,
adapters, shadow masking."""
import unittest

from intentkit import IntentSpec, SlotSpec
from intentkit.language import parse_relative_delta
from intentkit.slots import extract_slots
from intentkit.grounding import ground_backend_slots


class TestRelativeComparison(unittest.TestCase):
    def test_comparison_contexts_are_not_deltas(self):
        for text in ("至少5个人", "最多5个人", "最少5个", "至多5个",
                     "不少于5人", "不多于5人", "超过5人", "少于5人",
                     "大于5人", "小于5人", "5人以上", "5人以下"):
            self.assertIsNone(parse_relative_delta(text), text)

    def test_real_deltas_still_parse(self):
        self.assertEqual(parse_relative_delta("再加两个人")[0], 2)
        self.assertEqual(parse_relative_delta("多加2个")[0], 2)
        self.assertEqual(parse_relative_delta("减少三人")[0], -3)
        self.assertEqual(parse_relative_delta("少2个人")[0], -2)
        self.assertEqual(parse_relative_delta("多5个人")[0], 5)

    def test_huge_delta_rejected(self):
        self.assertIsNone(
            parse_relative_delta("再加999999999999999999999999个"))


class TestGroundingTightening(unittest.TestCase):
    def setUp(self):
        self.spec = IntentSpec(
            name="book", description="订票",
            slots=[SlotSpec("city", required=True, free_text=True),
                   SlotSpec("date", type="date"),
                   SlotSpec("amount", type="money")])

    def test_negated_string_not_grounded(self):
        kept, _raw, dropped = ground_backend_slots(
            self.spec, {"city": "北京"}, {}, "不要去北京")
        self.assertNotIn("city", kept)
        self.assertIn("city", dropped)

    def test_corrected_string_grounded(self):
        kept, _raw, _d = ground_backend_slots(
            self.spec, {"city": "上海"}, {}, "不要去北京，去上海")
        self.assertEqual(kept.get("city"), "上海")

    def test_single_char_slice_not_grounded(self):
        kept, _raw, _d = ground_backend_slots(
            self.spec, {"city": "京"}, {}, "去北京玩")
        self.assertNotIn("city", kept)

    def test_typed_raw_unparseable_dropped(self):
        kept, _raw, dropped = ground_backend_slots(
            self.spec, {"amount": 500}, {"amount": "abc"}, "abc")
        self.assertNotIn("amount", kept)
        self.assertIn("amount", dropped)

    def test_negated_typed_raw_dropped(self):
        kept, _raw, _d = ground_backend_slots(
            self.spec, {"date": "2026-12-25"}, {"date": "明天"},
            "不要明天")
        self.assertNotIn("date", kept)

    def test_pattern_skips_negated_first_match(self):
        spec = IntentSpec(
            name="q", description="查订单",
            slots=[SlotSpec("order_id", required=True,
                            pattern=r"([A-Za-z]{2}\d{6})")])
        self.assertEqual(
            extract_slots(spec, "不要查AB123456，查CD654321"),
            {"order_id": "CD654321"})


def _taxonomy(n=3):
    from intentkit import Taxonomy
    return Taxonomy(name="t", intents=[
        IntentSpec(name=f"tool{i}", description=f"工具{i}",
                   examples=[f"做{i}号事"], keywords=[f"事{i}"])
        for i in range(n)])


class _BoomFast:
    name = "boom"
    is_fast_path = True

    def recognize(self, req, taxonomy):
        raise RuntimeError("boom")

    def accepts(self, stage):
        raise RuntimeError("boom")


class _JunkMain:
    name = "junk"

    def recognize(self, req, taxonomy, restrict_to=None):
        return None


class _ManyCoarse:
    name = "many"

    def recognize(self, req, taxonomy):
        from intentkit.models import Candidate
        from intentkit.recognizers.base import GRAY_ZONE, StageResult
        return StageResult(
            candidates=[Candidate(f"tool{i}", 0.9 - i * 0.001)
                        for i in range(60)],
            decision=GRAY_ZONE,
            answers={"expand": {"tail": [
                {"intent": f"tool{i}", "score": 0.5}
                for i in range(60)], "min_score": 0.1}})


class _CaptureMain:
    name = "capture"

    def __init__(self):
        self.restrict = None
        self.metadata = None

    def recognize(self, req, taxonomy, restrict_to=None):
        from intentkit.models import Candidate
        from intentkit.recognizers.base import StageResult
        self.restrict = restrict_to
        self.metadata = req.metadata
        top = restrict_to[0] if restrict_to else "tool0"
        return StageResult(candidates=[Candidate(top, 0.9)])


class TestPluginBoundary(unittest.TestCase):
    def test_fast_path_exception_does_not_crash_turn(self):
        from intentkit import Engine
        engine = Engine(_taxonomy(), recognizer=_CaptureMain(),
                        fast_path=_BoomFast())
        result = engine.recognize("做0号事")
        self.assertIsNotNone(result.action)

    def test_main_backend_junk_does_not_crash(self):
        from intentkit import Engine
        engine = Engine(_taxonomy(), recognizer=_JunkMain(), fast_path=None)
        result = engine.recognize("做0号事")
        self.assertNotEqual(result.action.value, "execute")

    def test_coarse_candidates_capped(self):
        from intentkit import Engine
        main = _CaptureMain()
        engine = Engine(_taxonomy(60), recognizer=main,
                        coarse_retriever=_ManyCoarse())
        engine.recognize("随便说点什么")
        self.assertIsNotNone(main.restrict)
        self.assertLessEqual(len(main.restrict), 16)

    def test_mutated_nan_candidate_dropped(self):
        from intentkit import Engine
        from intentkit.models import Candidate
        from intentkit.recognizers.base import StageResult

        class Mutating:
            name = "mut"

            def recognize(self, req, taxonomy, restrict_to=None):
                stage = StageResult(
                    candidates=[Candidate("tool0", 0.9)])
                stage.candidates.append(
                    Candidate("tool1", float("nan")))
                return stage

        engine = Engine(_taxonomy(), recognizer=Mutating(), fast_path=None)
        result = engine.recognize("做0号事")
        self.assertTrue(all(
            c.confidence == c.confidence for c in result.candidates))


class TestAdapters(unittest.TestCase):
    def _engine(self, recognizer=None):
        from intentkit import Engine
        return Engine(_taxonomy(), recognizer=recognizer,
                      fast_path=None, state_secret="test-secret")

    def test_mcp_malformed_messages_do_not_crash(self):
        from intentkit.adapters.mcp import MCPServer, serve_stdio
        import io
        import json as _json
        server = MCPServer(self._engine())
        for bad in ([], "x", 123, {"method": 123, "id": 1},
                    {"method": "tools/call", "id": 2,
                     "params": [1]},
                    {"method": "tools/call", "id": 3,
                     "params": {"name": "recognize",
                                "arguments": "x"}}):
            server.handle(bad)  # must not raise
        out = io.StringIO()
        serve_stdio(server, io.StringIO(
            "[]\n" + _json.dumps(
                {"jsonrpc": "2.0", "id": 9, "method": "ping"}) + "\n"),
            out)
        self.assertIn('"id": 9', out.getvalue())

    def test_wsgi_body_cap_and_metadata_strip(self):
        import io
        import json as _json
        from intentkit.adapters import make_wsgi_app
        main = _CaptureMain()
        app = make_wsgi_app(self._engine(main))
        body = _json.dumps({
            "text": "做0号事",
            "metadata": {"allowed_intents": ["tool1"],
                         "_escalate_multi": True,
                         "session_id": "s1", "evil": 1},
        }).encode()
        statuses = []
        app({"PATH_INFO": "/recognize", "REQUEST_METHOD": "POST",
             "CONTENT_LENGTH": str(len(body)),
             "wsgi.input": io.BytesIO(body)},
            lambda s, h: statuses.append(s))
        self.assertEqual(statuses, ["200 OK"])
        self.assertNotIn("allowed_intents", main.metadata or {})
        self.assertNotIn("_escalate_multi", main.metadata or {})
        self.assertNotIn("evil", main.metadata or {})
        self.assertEqual((main.metadata or {}).get("session_id"), "s1")
        # Oversized / negative length rejected without reading all.
        for length in ("2000000", "-1"):
            statuses = []
            app({"PATH_INFO": "/recognize", "REQUEST_METHOD": "POST",
                 "CONTENT_LENGTH": length,
                 "wsgi.input": io.BytesIO(b"{}")},
                lambda s, h, _st=statuses: _st.append(s))
            self.assertTrue(statuses[0].startswith(("400", "413")),
                            (length, statuses))

    def test_langgraph_router_checks_action(self):
        from intentkit.adapters import make_router
        route = make_router({"refund": "refund_agent"},
                            default="general")
        self.assertEqual(route({"intent": "refund",
                                "intent_action": "execute"}),
                         "refund_agent")
        for action in ("fallback", "human", None, "bogus"):
            self.assertEqual(
                route({"intent": "refund", "intent_action": action}),
                "general", action)
        self.assertEqual(route({"intent": "refund"}), "general")


class TestAsyncDeadline(unittest.TestCase):
    def test_slow_fast_path_bounded_by_timeout(self):
        import asyncio
        import time
        from intentkit import Engine
        from intentkit.recognizers.base import StageResult

        class SlowFast:
            name = "slow"
            is_fast_path = True

            def recognize(self, req, taxonomy):
                time.sleep(0.3)
                return StageResult()

            def accepts(self, stage):
                return False

        engine = Engine(_taxonomy(), recognizer=_CaptureMain(),
                        fast_path=SlowFast())

        async def run():
            start = time.perf_counter()
            result = await engine.recognize_async(
                "做0号事", timeout=0.05)
            # Measure inside the loop: asyncio.run() shutdown waits
            # for the discarded worker thread, which a live host
            # loop does not.
            return result, time.perf_counter() - start

        result, elapsed = asyncio.run(run())
        self.assertLess(elapsed, 0.25)
        self.assertIsNotNone(result.action)


class TestShadowMasking(unittest.TestCase):
    def test_mask_gaps(self):
        from intentkit import default_mask
        self.assertNotIn("138.0013.8000",
                         default_mask("电话138.0013.8000"))
        self.assertNotIn("www.example.com",
                         default_mask("看www.example.com/p?token=x"))
        self.assertNotIn("010-12345678",
                         default_mask("座机010-12345678"))
        # Short numbers / dates survive for slot annotation.
        self.assertIn("500", default_mask("金额500元"))
        self.assertIn("2026-12-24", default_mask("2026-12-24"))

    def test_mask_long_input_bounded(self):
        import time
        from intentkit import default_mask
        start = time.perf_counter()
        out = default_mask("a" * 50000)
        self.assertLess(time.perf_counter() - start, 1.0)
        self.assertLess(len(out), 10000)

    def test_merge_skips_locked_rows(self):
        import tempfile
        from pathlib import Path
        from intentkit.tools.feedback import merge_into_dataset
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dev.jsonl"
            report = merge_into_dataset([
                {"text": "锁定行", "intent": "tool0",
                 "_shadow": {"split": "locked"}},
                {"text": "候选行", "intent": "tool0",
                 "_shadow": {"split": "locked_candidate"}},
                {"text": "正常行", "intent": "tool0"},
            ], path)
            self.assertEqual(report.added, 1)
            self.assertEqual(report.skipped, 2)


class TestMentionNegationScope(unittest.TestCase):
    """Tight scope: control-stop verbs and distant negations must
    not kill slot mentions (voice eval slot regression)."""

    def test_control_stop_object_binds(self):
        from intentkit.slots import mention_negated
        self.assertFalse(mention_negated("取消订单AB123456", 4))
        self.assertFalse(mention_negated("撤销工单WO9900", 4))

    def test_distant_negation_does_not_bind(self):
        from intentkit.slots import mention_negated
        self.assertFalse(
            mention_negated("这个订单不想要了帮我退掉CD998877", 12))
        self.assertFalse(mention_negated("不对不对是去深圳", 6))

    def test_tight_negation_still_binds(self):
        from intentkit.slots import mention_negated
        self.assertTrue(mention_negated("不要去北京", 3))
        self.assertTrue(mention_negated("不要查AB123456，查CD654321", 3))
        self.assertFalse(mention_negated("不要查AB123456，查CD654321", 13))
        self.assertTrue(mention_negated("别订经济舱", 2))

    def test_boolean_wide_scope_kept(self):
        from intentkit.slots import mention_negated
        self.assertTrue(
            mention_negated("不要把灯打开", 5, tight=False))


if __name__ == "__main__":
    unittest.main()
