"""Residual batch 4: enrich locked guard, MCP line cap, async pool."""
import io
import json
import sys
import unittest
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


class TestEnrichLockedGuard(unittest.TestCase):
    def test_locked_rows_never_enrich(self):
        from intentkit.tools.feedback import enrich_candidates
        rows = [
            {"text": "锁定题", "intent": "x",
             "_shadow": {"split": "locked", "needs_review": False}},
            {"text": "候选题", "intent": "x",
             "_shadow": {"split": "locked_candidate",
                         "needs_review": False}},
            {"text": "新锁定题", "intent": "x",
             "_shadow": {"split": "new_locked", "needs_review": False}},
            {"text": "反馈锁定题", "intent": "x",
             "_feedback": {"split": "locked"}},
            {"text": "未标注影子行", "intent": "x",
             "_shadow": {"split": "dev", "needs_review": True}},
            {"text": "正常dev行", "intent": "x",
             "_shadow": {"split": "dev", "needs_review": False}},
            {"text": "普通确认行", "intent": "x"},
        ]
        self.assertEqual(enrich_candidates(rows),
                         {"x": ["正常dev行", "普通确认行"]})

    def test_locked_text_never_lands_in_taxonomy(self):
        # Invariant: enrich_candidates -> apply -> examples must
        # contain no locked-provenance text.
        from intentkit import IntentSpec, Taxonomy
        from intentkit.tools.feedback import (
            apply_enrich_candidates, enrich_candidates)
        taxonomy = Taxonomy([IntentSpec(
            name="x", examples=["原有例子"], keywords=["做事"])])
        rows = [{"text": "锁定独有说法", "intent": "x",
                 "_shadow": {"split": "locked_candidate",
                             "needs_review": False}}]
        report = apply_enrich_candidates(
            taxonomy, enrich_candidates(rows))
        self.assertEqual(report.added, {})
        self.assertNotIn("锁定独有说法",
                         taxonomy.get("x").examples)


class TestMcpLineCap(unittest.TestCase):
    def _server(self):
        from intentkit import Engine, IntentSpec, Taxonomy
        from intentkit.adapters.mcp import MCPServer
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return MCPServer(
                Engine(Taxonomy([IntentSpec(
                    name="x", examples=["做事"])])),
                allow_unsigned_state=True)

    def test_oversized_line_errors_and_loop_continues(self):
        from intentkit.adapters.mcp import serve_stdio
        big = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping",
                          "params": {"pad": "a" * 500}})
        ok = json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"})
        out = io.StringIO()
        serve_stdio(self._server(), io.StringIO(big + "\n" + ok + "\n"),
                    out, max_line_chars=100)
        lines = [json.loads(l) for l in out.getvalue().splitlines()]
        self.assertEqual(lines[0]["error"]["code"], -32600)
        self.assertIsNone(lines[0]["id"])
        self.assertEqual(lines[1]["id"], 2)

    def test_exact_cap_and_eof_over_cap(self):
        from intentkit.adapters.mcp import serve_stdio
        ok = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"})
        out = io.StringIO()
        serve_stdio(self._server(), io.StringIO(ok + "\n"), out,
                    max_line_chars=len(ok))
        self.assertEqual(json.loads(out.getvalue())["id"], 1)
        # Over cap at EOF without newline: still refused.
        out = io.StringIO()
        serve_stdio(self._server(), io.StringIO(ok + " " * 10), out,
                    max_line_chars=len(ok))
        self.assertEqual(
            json.loads(out.getvalue())["error"]["code"], -32600)

    def test_cap_configurable_and_validated(self):
        from intentkit.adapters.mcp import serve_stdio
        big = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping",
                          "params": {"pad": "a" * 500}})
        out = io.StringIO()
        serve_stdio(self._server(), io.StringIO(big + "\n"), out,
                    max_line_chars=None)
        self.assertEqual(json.loads(out.getvalue())["id"], 1)
        with self.assertRaises(ValueError):
            serve_stdio(self._server(), io.StringIO(""), io.StringIO(),
                        max_line_chars=0)


if __name__ == "__main__":
    unittest.main()


def _taxonomy():
    from intentkit import IntentSpec, Taxonomy
    return Taxonomy([IntentSpec(
        name=f"tool{i}", examples=[f"做{i}号事"],
        keywords=[f"{i}号事"]) for i in range(4)])


class TestAsyncBoundedPool(unittest.TestCase):
    def test_pool_bounds_concurrency(self):
        import asyncio
        import threading
        import time
        from intentkit import Engine
        from intentkit.recognizers.base import StageResult

        lock = threading.Lock()
        state = {"cur": 0, "max": 0}

        class SlowFast:
            name = "slow"
            is_fast_path = True

            def recognize(self, req, taxonomy):
                with lock:
                    state["cur"] += 1
                    state["max"] = max(state["max"], state["cur"])
                time.sleep(0.05)
                with lock:
                    state["cur"] -= 1
                return StageResult()

            def accepts(self, stage):
                return False

        engine = Engine(_taxonomy(), fast_path=SlowFast(),
                        async_max_workers=1)

        async def run():
            return await asyncio.gather(*[
                engine.recognize_async("做0号事", timeout=5)
                for _ in range(4)])

        results = asyncio.run(run())
        self.assertEqual(len(results), 4)
        self.assertEqual(state["max"], 1)

    def test_cooperative_cancel_and_late_result_expires(self):
        import asyncio
        import threading
        import time
        from intentkit import Engine, cancel_requested
        from intentkit.recognizers.base import StageResult

        observed = threading.Event()
        exited = threading.Event()

        class PollingFast:
            name = "polling"
            is_fast_path = True

            def recognize(self, req, taxonomy):
                deadline = time.time() + 5
                while time.time() < deadline:
                    if cancel_requested():
                        observed.set()
                        break
                    time.sleep(0.005)
                exited.set()
                return StageResult()

            def accepts(self, stage):
                return False

        engine = Engine(_taxonomy(), fast_path=PollingFast())

        async def run():
            start = time.perf_counter()
            result = await engine.recognize_async(
                "做0号事", timeout=0.05)
            return result, time.perf_counter() - start

        result, elapsed = asyncio.run(run())
        self.assertLess(elapsed, 1.0)
        self.assertNotEqual(result.action.value, "execute")
        # Worker saw the flag and bailed instead of running 5s.
        self.assertTrue(observed.wait(2))
        self.assertTrue(exited.wait(2))

    def test_queued_work_skipped_after_timeout(self):
        import asyncio
        import threading
        from intentkit import Engine
        from intentkit.recognizers.base import StageResult

        calls = []
        release = threading.Event()

        class BlockingFast:
            name = "blocking"
            is_fast_path = True

            def recognize(self, req, taxonomy):
                calls.append(req.text)
                release.wait(5)
                return StageResult()

            def accepts(self, stage):
                return False

        engine = Engine(_taxonomy(), fast_path=BlockingFast(),
                        async_max_workers=1)

        async def run():
            first = asyncio.create_task(engine.recognize_async(
                "做0号事", timeout=5))
            await asyncio.sleep(0.1)  # first occupies the only slot
            second = await engine.recognize_async(
                "做1号事", timeout=0.05)  # queued, times out
            release.set()
            await first
            await asyncio.sleep(0.2)  # queued item gets its chance
            return second

        second = asyncio.run(run())
        self.assertNotEqual(second.action.value, "execute")
        # The queued turn's plugin call never ran late.
        self.assertEqual(calls, ["做0号事"])

    def test_async_max_workers_validated(self):
        from intentkit import Engine
        with self.assertRaises(ValueError):
            Engine(_taxonomy(), async_max_workers=0)
