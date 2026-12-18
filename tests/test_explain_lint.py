"""result.explain() + lint_taxonomy (offline, zero-dep)."""
import json
import unittest

from intentkit import (Action, Candidate, Engine, IntentSpec,
                       RecognitionResult, SlotSpec, Taxonomy, TraceStep)
from intentkit.cli import main as cli_main
from intentkit.tools import lint_taxonomy
from intentkit.tools.lint import _core_description, _tokens
from intentkit.tools.lint import main as lint_main


def _engine():
    tax = Taxonomy([
        IntentSpec("query_order", "查询订单状态和物流进度",
                   examples=["查订单"], keywords=["订单"]),
        IntentSpec("refund", "申请退款退货", examples=["我要退款"],
                   keywords=["退款"], risk="high"),
    ])
    return Engine(tax)




def _tax(*specs):
    return Taxonomy(list(specs))


class TestExplainLint(unittest.TestCase):
    def test_explain_execute(self):
            r = _engine().recognize("查订单")
            assert r.action is Action.EXECUTE
            text = r.explain()
            assert "Decision: execute -> query_order" in text
            assert "top1=query_order" in text
            assert "Path:" in text and "rule(" in text
            assert len(text.splitlines()) <= 5


    def test_explain_clarify_missing_slots(self):
            tax = Taxonomy([IntentSpec(
                "play_music", "播放音乐", examples=["我想听歌"],
                keywords=["听歌"],
                slots=[SlotSpec("song", required=True, free_text=True,
                                prompt="想听什么歌?")])])
            r = Engine(tax).recognize("我想听歌")
            assert r.action is Action.CLARIFY
            assert "missing slots: song" in r.explain()


    def test_explain_fallback_unknown(self):
            r = _engine().recognize("今天天气怎么样")
            assert r.action is Action.FALLBACK
            text = r.explain()
            assert "Decision: fallback -> unknown" in text
            assert "no intent accepted" in text


    def test_explain_gray_zone_llm(self):
            r = RecognitionResult(
                intent="cancel_order", confidence=0.88, action=Action.EXECUTE,
                candidates=[Candidate("cancel_order", 0.88, "llm", "用户要取消"),
                            Candidate("query_order", 0.41, "llm")],
                source="llm",
                trace=[TraceStep("rule", "no candidates"),
                       TraceStep("step2", "setfit decision=gray_zone "
                                          "top=cancel_order raw=0.740"),
                       TraceStep("llm", "top=cancel_order conf=0.880")])
            text = r.explain()
            assert "margin=0.47" in text
            assert "gray_zone" in text
            assert "LLM reviewed the Top-K" in text


    def test_explain_confirm(self):
            r = RecognitionResult(
                intent="refund", confidence=0.95, action=Action.CONFIRM,
                candidates=[Candidate("refund", 0.95, "rule", "exact example")],
                slots={"order_id": "B456"}, source="rule",
                trace=[TraceStep("rule", "top=refund conf=0.950 margin=1.000"),
                       TraceStep("step5", "gate: action=confirm intent=refund "
                                          "risk=high")])
            text = r.explain()
            assert "Decision: confirm -> refund" in text
            assert "confirmation required" in text




    def test_lint_similar_descriptions(self):
            tax = _tax(
                IntentSpec("cancel_order", "取消订单并退款到原支付账户",
                           examples=["取消订单"]),
                IntentSpec("void_order", "取消订单并退款到原支付账户处理",
                           examples=["作废订单"]),
                IntentSpec("query_weather", "查询城市天气预报和温度",
                           examples=["查天气"]))
            report = lint_taxonomy(tax)
            assert report.mode == "lexical" and report.threshold == 0.60
            assert report.similar_total == 1
            pair = report.similar_pairs[0]
            assert {pair.a, pair.b} == {"cancel_order", "void_order"}
            assert pair.similarity >= 0.60 and pair.shared_terms
            assert "词法检查" in report.to_text()


    def test_lint_boundary_tail_not_counted(self):
            # Descriptions that only resemble each other via the 【边界】
            # differentiation tail must not be flagged.
            tax = _tax(
                IntentSpec("a_tool", "查询余额数字【边界】与b_tool的区别:"
                           "查余额用本意图,查流水用对方,不要混淆",
                           examples=["查余额"]),
                IntentSpec("b_tool", "查询逐笔流水明细【边界】与a_tool的区别:"
                           "查流水用本意图,查余额用对方,不要混淆",
                           examples=["查流水"]))
            assert lint_taxonomy(tax).similar_total == 0


    def test_lint_missing_and_pattern_conflicts(self):
            tax = _tax(
                IntentSpec("no_desc", "", examples=["甲"]),
                IntentSpec("no_examples", "有描述没示例"),
                IntentSpec("refund", "申请退款", examples=["我要退款"],
                           patterns=[r"退款"]),
                IntentSpec("cancel", "取消订单", examples=["取消并退款"],
                           patterns=[r"退款", r"取消"]))
            report = lint_taxonomy(tax)
            assert report.missing_description == ["no_desc"]
            assert report.missing_examples == ["no_examples"]
            cross = [c for c in report.pattern_conflicts if c.example]
            assert any(c.example_intent == "cancel"
                       and c.pattern_intent == "refund" for c in cross)
            dup = [c for c in report.pattern_conflicts if not c.example]
            assert len(dup) == 1 and dup[0].pattern == "退款"
            assert report.warning_count >= 4


    def test_lint_semantic_embed_fn_and_top_n(self):
            tax = _tax(*[IntentSpec(f"t{i}", f"描述{i}", examples=["x"])
                         for i in range(4)])
            report = lint_taxonomy(
                tax, embed_fn=lambda texts: [[1.0, 0.0]] * len(texts),
                top_n=2)
            assert report.mode == "semantic" and report.threshold == 0.85
            assert report.similar_total == 6
            assert len(report.similar_pairs) == 2
            assert "语义检查" in report.to_text()


    def test_lint_cli(self):
            import contextlib, io, tempfile
            from pathlib import Path
            tmp_path = Path(tempfile.mkdtemp())
            path = tmp_path / "tax.json"
            _tax(IntentSpec("a", "取消订单退款", examples=["取消"]),
                 IntentSpec("b", "取消订单退款处理", examples=["作废"])
                 ).save_json(path)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                assert cli_main(["lint", str(path)]) == 1
            assert "描述相似" in buf.getvalue()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                assert lint_main([str(path), "--json"]) == 1
            data = json.loads(buf.getvalue())
            assert data["similar_total"] == 1
            clean = tmp_path / "clean.json"
            _tax(IntentSpec("a", "查询天气", examples=["查天气"])
                 ).save_json(clean)
            assert cli_main(["lint", str(clean)]) == 0
            assert cli_main([]) == 2


    def test_explain_gray_rule_agree_merged(self):
            r = RecognitionResult(
                intent="list_orders", confidence=0.92, action=Action.EXECUTE,
                candidates=[Candidate("list_orders", 0.92, "bm25"),
                            Candidate("query_order", 0.85, "bm25")],
                source="bm25",
                trace=[TraceStep("rule", "top=list_orders conf=0.890 "
                                          "margin=0.070"),
                       TraceStep("step2", "gray+rule agree list_orders "
                                          "rule_conf=0.890 margin=0.060; "
                                          "direct"),
                       TraceStep("step2", "bm25 decision=direct_hit "
                                          "top=list_orders raw=0.580"),
                       TraceStep("step5", "gate: action=execute "
                                          "intent=list_orders risk=low "
                                          "scope=42/42 retrieval=on")])
            text = r.explain()
            assert text.count("step2(") == 1
            assert "decision=direct_hit" not in text
            assert "gray_top=list_orders" in text
            assert "rule_margin=0.070" in text
            assert "coarse_margin=0.060" in text
            assert "gate: action=" not in text and "intent=list" not in text
            assert "gate: risk=low scope=42/42 retrieval=on" in text
            assert "Reason: gray+rule agree -> direct; " \
                "LLM review skipped" in text


    def test_lint_boundary_markers_and_name_handling(self):
            for marker in ("【边界】", "边界：", "注意：", "Not for:",
                           "Excludes:", "Do not use for:"):
                assert _core_description(
                    f"查询余额 {marker} 查流水不要用这个") == "查询余额 "
            # Intent names are not concatenated into the TF-IDF text, and
            # description tokens are not deleted for matching a name.
            assert _tokens("query_order 查询订单") == \
                ["query_order", "查询", "询订", "订单"]


    if __name__ == "__main__":
        unittest.main()


if __name__ == "__main__":
    unittest.main()
