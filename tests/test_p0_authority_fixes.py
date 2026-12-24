"""Regression tests for the six P0 authority fixes (2026-12-22 audit).

1. Backend failure caps authority at clarify (never execute).
2. restrict_to is hard-filtered at finalize, not prompt advice.
3. Expansion reads the plugin contract answers["expand"].tail
   with its min_score bar.
4. direct_hit trusts the plugin decision (raw scores are not
   comparable with policy bars); only missing-slot/confirm gates.
5. Imported tools default risk="low"; import_tools(risk=...) or a
   tool-declared risk can raise the level explicitly.
6. Negated confirm replies ("确定不要") never execute.
"""
import unittest

from intentkit import Engine, IntentSpec, SlotSpec, Taxonomy, import_tools
from intentkit.language import classify_confirm_reply
from intentkit.models import Action, Candidate
from intentkit.recognizers.base import DIRECT_HIT, GRAY_ZONE, StageResult
from intentkit.taxonomy import NONE_OF_ABOVE


def tools_taxonomy(n=10, **overrides):
    specs = []
    for i in range(n):
        kw = overrides.get(f"t{i}", {})
        specs.append(IntentSpec(name=f"t{i}", description=f"工具{i}", **kw))
    return Taxonomy(specs)


class Coarse:
    def __init__(self, candidates, decision=GRAY_ZONE, answers=None):
        self.candidates = candidates
        self.decision = decision
        self.answers = answers or {}

    def recognize(self, request, taxonomy):
        return StageResult(candidates=list(self.candidates),
                           decision=self.decision, answers=dict(self.answers))


class Backend:
    """Scripted backend: list of StageResult / Exception per call."""

    def __init__(self, *script):
        self.script = list(script)
        self.calls = []

    def recognize(self, request, taxonomy, restrict_to=None):
        self.calls.append(restrict_to)
        item = self.script.pop(0) if self.script else StageResult()
        if isinstance(item, Exception):
            raise item
        return item

    async def recognize_async(self, request, taxonomy, restrict_to=None):
        return self.recognize(request, taxonomy, restrict_to)


def stage(*pairs):
    return StageResult(candidates=[Candidate(n, c, "mock") for n, c in pairs])


class TestConfirmNegation(unittest.TestCase):
    def test_negated_confirm_words_reject(self):
        for text in ("确定不要", "确认错了", "是的不要", "确认不要",
                     "是的不对"):
            self.assertEqual(classify_confirm_reply(text), "reject", text)
            self.assertEqual(
                classify_confirm_reply(text, strict=False), "reject", text)

        self.assertIn(classify_confirm_reply("确定不用了"),
                      ("reject", "cancel"))

    def test_plain_confirm_still_confirms(self):
        for text in ("确认", "确认执行", "是的确认", "确定", "没问题",
                     "确认没问题"):
            self.assertEqual(classify_confirm_reply(text), "confirm", text)

    def test_high_risk_negated_reply_never_executes(self):
        tax = Taxonomy([IntentSpec(
            name="transfer", description="转账", risk="high",
            slots=[SlotSpec(name="amount", type="money", required=True)])])
        for reply in ("确定不要", "确认错了", "是的不要"):
            engine = Engine(tax, recognizer=Backend(stage(("transfer", 0.95))))
            # amount slot filled via rule extraction from the text
            first = engine.recognize("转500块")
            self.assertEqual(first.action, Action.CONFIRM, first)
            second = engine.recognize(reply, state=first.next_state)
            self.assertNotEqual(second.action, Action.EXECUTE, reply)
        engine = Engine(tax, recognizer=Backend(stage(("transfer", 0.95))))
        first = engine.recognize("转500块")
        second = engine.recognize("确认执行", state=first.next_state)
        self.assertEqual(second.action, Action.EXECUTE)


class TestBackendFailureCap(unittest.TestCase):
    def test_exception_caps_at_clarify(self):
        engine = Engine(
            tools_taxonomy(),
            coarse_retriever=Coarse([Candidate("t1", 0.78, "coarse")]),
            recognizer=Backend(RuntimeError("down")))
        result = engine.recognize("做第一件事")
        self.assertEqual(result.action, Action.CLARIFY)
        self.assertEqual(result.intent, "t1")
        self.assertEqual(result.source, "coarse")

    def test_empty_candidates_cap_at_clarify(self):
        engine = Engine(
            tools_taxonomy(),
            coarse_retriever=Coarse([Candidate("t1", 0.9, "coarse")]),
            recognizer=Backend(StageResult()))
        self.assertEqual(engine.recognize("做第一件事").action,
                         Action.CLARIFY)

    def test_failure_keeps_high_risk_confirm_gate(self):
        # P0-A: backend failure caps authority at clarify even for
        # high-risk -- the user must first confirm the intent, then
        # the high-risk confirm gate applies on the next round.
        engine = Engine(
            tools_taxonomy(t1={"risk": "high"}),
            coarse_retriever=Coarse([Candidate("t1", 0.9, "coarse")]),
            recognizer=Backend(RuntimeError("down")))
        self.assertEqual(engine.recognize("做第一件事").action,
                         Action.CLARIFY)

    def test_no_backend_deployment_not_capped(self):
        # recognizer=None is a deployment choice, not a failure --
        # but a gray_zone coarse candidate still only nominates:
        # without an LLM to disambiguate it may ask, not execute.
        engine = Engine(
            tools_taxonomy(),
            coarse_retriever=Coarse([Candidate("t1", 0.78, "coarse")]))
        self.assertEqual(engine.recognize("做第一件事").action,
                         Action.CLARIFY)


class TestRestrictHardFilter(unittest.TestCase):
    def _engine(self, backend):
        return Engine(
            tools_taxonomy(),
            coarse_retriever=Coarse([Candidate("t1", 0.6, "coarse"),
                                     Candidate("t2", 0.55, "coarse")]),
            recognizer=backend)

    def test_out_of_subset_intent_never_executes(self):
        result = self._engine(Backend(stage(("t9", 0.95)))).recognize("做事")
        self.assertEqual(result.action, Action.FALLBACK)
        self.assertIsNone(result.intent)

    def test_in_subset_candidate_survives_filter(self):
        result = self._engine(
            Backend(stage(("t9", 0.95), ("t1", 0.9)))).recognize("做事")
        self.assertEqual((result.action, result.intent),
                         (Action.EXECUTE, "t1"))


class TestExpandContract(unittest.TestCase):
    def _engine(self, tail, min_score, backend):
        return Engine(
            tools_taxonomy(),
            coarse_retriever=Coarse(
                [Candidate("t0", 0.6, "coarse")],
                answers={"expand": {"tail": tail, "min_score": min_score}}),
            recognizer=backend)

    def test_tail_expansion_executes(self):
        backend = Backend(stage((NONE_OF_ABOVE, 0.9)), stage(("t9", 0.95)))
        engine = self._engine(
            [{"intent": "t8", "score": 0.5}, {"intent": "t9", "score": 0.4}],
            0.3, backend)
        result = engine.recognize("做第九件事")
        self.assertEqual((result.action, result.intent),
                         (Action.EXECUTE, "t9"))
        self.assertEqual(backend.calls[1], ["t8", "t9"])

    def test_below_min_score_no_expansion_call(self):
        backend = Backend(stage((NONE_OF_ABOVE, 0.9)))
        engine = self._engine([{"intent": "t8", "score": 0.2}], 0.3, backend)
        result = engine.recognize("做第八件事")
        self.assertEqual(result.action, Action.FALLBACK)
        self.assertEqual(len(backend.calls), 1)

    def test_expansion_result_restrict_filtered(self):
        backend = Backend(stage((NONE_OF_ABOVE, 0.9)), stage(("t1", 0.95)))
        engine = self._engine([{"intent": "t8", "score": 0.5}], 0.3, backend)
        result = engine.recognize("做事")
        self.assertEqual(result.action, Action.FALLBACK)


class TestDirectHitTrust(unittest.TestCase):
    def test_low_raw_score_direct_executes(self):
        # SetFit-style direct threshold 0.25: plugin says direct,
        # policy clarify bar 0.45 must not veto it.
        engine = Engine(
            tools_taxonomy(),
            coarse_retriever=Coarse(
                [Candidate("t1", 0.26, "setfit"),
                 Candidate("t2", 0.20, "setfit")],
                decision=DIRECT_HIT))
        result = engine.recognize("做第一件事")
        self.assertEqual((result.action, result.intent),
                         (Action.EXECUTE, "t1"))

    def test_direct_missing_slot_clarifies(self):
        engine = Engine(
            tools_taxonomy(t1={"slots": [SlotSpec(
                name="city", required=True, free_text=True,
                prompt="哪个城市?")]}),
            coarse_retriever=Coarse([Candidate("t1", 0.26, "setfit")],
                                    decision=DIRECT_HIT))
        result = engine.recognize("做第一件事")
        self.assertEqual(result.action, Action.CLARIFY)
        self.assertEqual(result.missing_slots, ["city"])

    def test_direct_high_risk_confirms(self):
        engine = Engine(
            tools_taxonomy(t1={"risk": "high"}),
            coarse_retriever=Coarse([Candidate("t1", 0.26, "setfit")],
                                    decision=DIRECT_HIT))
        self.assertEqual(engine.recognize("做第一件事").action,
                         Action.CONFIRM)


class TestImportRiskDefault(unittest.TestCase):
    def test_imported_tools_default_low_without_risk_warning(self):
        tax = import_tools([
            {"name": "delete_user", "description": "删除用户"},
            {"name": "make_payment", "description": "付款"},
            {"name": "web_search", "description": "搜索"},
        ])
        for spec in tax.all():
            self.assertEqual(spec.risk, "low", spec.name)
            self.assertNotIn("import_warnings", spec.metadata)

    def test_import_risk_parameter_sets_undeclared_tools(self):
        for risk in ("low", "medium", "high"):
            tax = import_tools(
                [{"name": "web_search", "description": "搜索"}],
                risk=risk)
            self.assertEqual(tax.get("web_search").risk, risk)

    def test_tool_declared_risk_wins_over_import_default(self):
        tax = import_tools([
            {"name": "make_payment", "description": "付款",
             "risk": "high"},
            {"type": "function", "function": {
                "name": "send_email", "description": "发送邮件",
                "risk": "medium", "parameters": {}}},
            {"name": "web_search", "description": "搜索"},
        ], risk="low")
        self.assertEqual(tax.get("make_payment").risk, "high")
        self.assertEqual(tax.get("send_email").risk, "medium")
        self.assertEqual(tax.get("web_search").risk, "low")

    def test_invalid_import_or_declared_risk_rejected(self):
        with self.assertRaisesRegex(ValueError, "import risk"):
            import_tools(
                [{"name": "web_search", "description": "搜索"}],
                risk="critical")
        with self.assertRaisesRegex(ValueError, "tool 'make_payment' risk"):
            import_tools([{
                "name": "make_payment", "description": "付款",
                "risk": "critical",
            }])

    def test_imported_high_risk_tool_confirms_before_execute(self):
        tax = import_tools(
            [{"name": "make_payment", "description": "付款"}],
            risk="high")
        engine = Engine(tax, recognizer=Backend(stage(("make_payment", 0.95))))
        self.assertEqual(engine.recognize("付款").action, Action.CONFIRM)


if __name__ == "__main__":
    unittest.main()
