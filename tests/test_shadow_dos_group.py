"""Shadow/DoS group (全面审核 2026-12-24 高12-17), 思思 order
5->1->6->2->3->4: async timeout discards result, merge
provenance whitelist, state_ttl=None fail-closed, mask numeric
slots/session_id/error, ReDoS grouped repeats + runtime budget,
SetFit long-input cap."""
import asyncio
import copy
import json
import tempfile
import time
import unittest
from pathlib import Path

from intentkit import Engine, IntentSpec, SlotSpec, Taxonomy, default_mask
from intentkit.feedback import build_log_entry, build_router_log_entry
from intentkit.models import Action, Candidate, RecognitionResult
from intentkit.recognizers.base import StageResult
from intentkit.recognizers.plugins.setfit import WordPieceTokenizer
from intentkit.patterns import check_pattern
from intentkit.tools.feedback import merge_into_dataset


def tax():
    return Taxonomy([
        IntentSpec(name="query_weather", description="查天气", risk="low"),
        IntentSpec(name="play_music", description="播放音乐", risk="low",
                   slots=[SlotSpec("song", required=False)]),
    ])


class Backend:
    def __init__(self, *script):
        self.script = list(script)

    def recognize(self, request, taxonomy, restrict_to=None):
        return self.script.pop(0) if self.script else StageResult()


class TestAsyncTimeoutDiscards(unittest.TestCase):
    def test_slow_calibrator_timeout_never_executes(self):
        class Cal:
            def apply(self, cands):
                time.sleep(0.35)
                return cands
        engine = Engine(
            tax(), fast_path=None, calibrator=Cal(),
            recognizer=Backend(StageResult(candidates=[
                Candidate("play_music", 0.99, "mock")])))
        t0 = time.perf_counter()
        r = asyncio.run(engine.recognize_async("放歌", timeout=0.05))
        elapsed = time.perf_counter() - t0
        self.assertNotEqual(r.action, Action.EXECUTE)
        self.assertLess(elapsed, 0.3)

    def test_slow_fill_timeout_never_executes(self):
        # fixed-tool path: coarse direct + missing slot -> sync
        # fill_slots sleep must be under the deadline too.
        class Coarse:
            def recognize(self, request, taxonomy):
                return StageResult(
                    decision="direct_hit",
                    candidates=[Candidate("order_drink", 0.95, "coarse",
                                          authority="direct")])
        class Rec:
            name = "fake"
            def recognize(self, request, taxonomy, restrict_to=None):
                return StageResult()
            def fill_slots(self, request, spec, missing):
                time.sleep(0.35)
                return {"size": "small"}, {"size": "小杯"}
        t = Taxonomy([IntentSpec(
            name="order_drink", description="点饮料", risk="low",
            slots=[SlotSpec("size", required=True,
                            choices=["small", "large"],
                            choice_aliases={"small": ["小杯"],
                                            "large": ["大杯"]})])])
        engine = Engine(t, recognizer=Rec(), fast_path=None,
                        coarse_retriever=Coarse())
        r = asyncio.run(engine.recognize_async("点饮料小杯",
                                               timeout=0.05))
        self.assertNotEqual(r.action, Action.EXECUTE)


class TestMergeProvenanceWhitelist(unittest.TestCase):
    def test_only_dev_or_unprovenanced_rows_merge(self):
        rows = [
            {"text": "a1", "intent": "x",
             "_feedback": {"split": "locked_candidate"}},
            {"text": "a2", "intent": "x",
             "_feedback": {"needs_review": True}},
            {"text": "a3", "intent": "x",
             "_shadow": {"split": "locked-candidate"}},
            {"text": "a4", "intent": "x", "_shadow": {"split": "dev"}},
            {"text": "a5", "intent": "x"},
            {"text": "a6", "intent": "x", "_feedback": {"split": "dev"}},
            {"text": "a7", "intent": "x",
             "_shadow": {"split": "shadow_only"}},
            {"text": "a8", "intent": "x",
             "_feedback": {"split": "new_locked"}},
            {"text": "a9", "intent": "x", "_shadow": "junk"},
            {"text": "b1", "intent": "x",
             "_shadow": {"needs_review": False, "split": "dev"}},
        ]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "dev.jsonl"
            report = merge_into_dataset(rows, p)
            texts = [json.loads(line)["text"]
                     for line in p.read_text().splitlines()]
        self.assertEqual(sorted(texts), ["a4", "a5", "a6", "b1"])
        self.assertEqual(report.added, 4)
        self.assertEqual(report.skipped, 6)


class TestStateTtlNoneFailClosed(unittest.TestCase):
    def test_fork_blocked_long_after_300s(self):
        now = [1_000_000.0]
        backend = Backend(StageResult(candidates=[
            Candidate("query_weather", 0.90, "mock"),
            Candidate("play_music", 0.86, "mock")]))
        engine = Engine(tax(), recognizer=backend, fast_path=None,
                        state_ttl_seconds=None,
                        state_now_fn=lambda: now[0])
        r1 = engine.recognize("随便来点")
        self.assertEqual(r1.action, Action.CLARIFY)
        a = engine.recognize("2", state=copy.deepcopy(r1.next_state))
        self.assertEqual(a.action, Action.EXECUTE)
        now[0] += 100_000
        b = engine.recognize("2", state=copy.deepcopy(r1.next_state))
        self.assertNotEqual(b.action, Action.EXECUTE)

    def test_invalid_ttl_rejected(self):
        for bad in (0, -5, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                Engine(tax(), state_ttl_seconds=bad)


class TestMaskNumericSessionError(unittest.TestCase):
    def test_numeric_slots_and_session_masked(self):
        res = RecognitionResult(
            intent="pay", confidence=0.9, action=Action.EXECUTE,
            slots={"phone": 13800138000, "amount": 500,
                   "card": "6222.0212.3456.7890",
                   "nested": {"id": 110101199001011234}})
        e = build_log_entry(
            text="hi", state={},
            metadata={"session_id": "sess-secret-123"}, result=res,
            latency_ms=1, mask_fn=default_mask)
        blob = json.dumps(e, ensure_ascii=False)
        self.assertNotIn("13800138000", blob)
        self.assertNotIn("110101199001011234", blob)
        self.assertNotIn("6222.0212", blob)
        self.assertNotIn("sess-secret-123", blob)
        # short quantity survives for slot annotation
        self.assertEqual(e["result"]["slots"]["amount"], 500)

    def test_router_session_and_error_masked(self):
        r = build_router_log_entry(
            text="hi", decision="low_confidence", candidates=[],
            router_mode="shadow", session_id="sess-secret-123",
            mask_fn=default_mask,
            error="boom phone 13800138000")
        blob = json.dumps(r, ensure_ascii=False)
        self.assertNotIn("sess-secret-123", blob)
        self.assertNotIn("13800138000", blob)

    def test_no_mask_keeps_values(self):
        res = RecognitionResult(
            intent="pay", confidence=0.9, action=Action.EXECUTE,
            slots={"phone": 13800138000})
        # mask_fn=None at the builder layer is the resolved raw
        # form (Engine mask_fn=False); default is default_mask.
        e = build_log_entry(
            text="hi", state={},
            metadata={"session_id": "s1"}, result=res, latency_ms=1,
            mask_fn=None)
        self.assertEqual(e["result"]["slots"]["phone"], 13800138000)
        self.assertEqual(e["session_id"], "s1")


class TestReDoSGrouped(unittest.TestCase):
    def test_grouped_repeats_rejected(self):
        for pat in (r"(a*)" * 8 + "$", r"(a+)(a+)(a+)(a+)$",
                    r"(a*)(a*)(a*)$", r"(\d+)(\d+)$",
                    r"(a*)(b*)(a*)(b*)(a*)$"):
            with self.assertRaises(ValueError, msg=pat):
                check_pattern(pat, "x")

    def test_disjoint_grouped_repeats_legal(self):
        for pat in (r"(\d+)-(\d+)", r"(foo|bar)+", r"(\d{4})-(\d{2})",
                    r"[A-Z]{2}\d{4}", r"(明天|后天)"):
            check_pattern(pat, "x")  # must not raise

    def test_pattern_length_cap(self):
        with self.assertRaises(ValueError):
            check_pattern("a" * 5000, "x")


class TestSetFitLongInput(unittest.TestCase):
    def test_long_token_bounded(self):
        tok = WordPieceTokenizer(
            {"[UNK]": 100, "[CLS]": 101, "[SEP]": 102,
             "z": 200, "##z": 201})
        t0 = time.perf_counter()
        ids = tok.encode("z" * 8000)
        self.assertLess(time.perf_counter() - t0, 1.0)
        self.assertLessEqual(len(ids), 128)

    def test_normal_encode_unchanged(self):
        tok = WordPieceTokenizer(
            {"[UNK]": 100, "[CLS]": 101, "[SEP]": 102,
             "hello": 200, "##world": 201, "helloworld": 202})
        self.assertEqual(tok.encode("helloworld"), [101, 202, 102])


if __name__ == "__main__":
    unittest.main()
