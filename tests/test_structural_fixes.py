"""Structural fixes (2026-12-18, Gemini-reviewed):

1. Confirm gate: interrogative / bare-好 never confirms high risk.
2. Negation single source (language.py) for rule + multi paths.
3. Single keyword capped below the execute bar; guarded evidence
   structurally never accepted by a backend stage.
4. Denoise isolation: control decisions read raw text.
5. Prompt priors removed; prompt_policy_hints host injection.
6. Business-verb table replaced by taxonomy probe + escape phrases.
7. Shadow observation fields in recognition/router logs + report.
"""
import json
import unittest

from intentkit import (
    Action, Candidate, Engine, IntentSpec, LLMRecognizer,
    RuleRecognizer, SlotSpec, Taxonomy,
)
from intentkit.feedback import build_router_log_entry
from intentkit.language import clean_query, is_negated_before
from intentkit.models import RecognitionRequest
from intentkit.recognizers import rule as rule_mod
from intentkit.recognizers.base import StageResult
from intentkit.recognizers.rule import (
    SINGLE_KEYWORD_CAP, evidence_hit_kind)
from intentkit import multi
from intentkit.tools.report import summarize_shadow_logs


def make_taxonomy():
    return Taxonomy([
        IntentSpec(
            name="place_order", description="下单", risk="high",
            keywords=["下单"], examples=["我要下单"],
            slots=[SlotSpec("item", required=True, free_text=True)]),
        IntentSpec(
            name="query_order", description="查订单",
            keywords=["查订单", "订单状态"],
            slots=[SlotSpec("order_id", required=True,
                            pattern=r"([A-Z]\d{3,})")]),
        IntentSpec(
            name="apply_refund", description="退款", risk="high",
            keywords=["退款"],
            slots=[SlotSpec("order_id", required=True,
                            pattern=r"([A-Z]\d{3,})")]),
        IntentSpec(
            name="play_music", description="放歌", keywords=["听歌"],
            examples=["我想听歌"],
            slots=[SlotSpec("song", required=True, free_text=True,
                            prompt="想听什么歌?")]),
        IntentSpec(
            name="ship_parcel", description="寄快递",
            keywords=["寄快递"], examples=["我要寄快递"],
            slots=[SlotSpec("address", required=True, free_text=True,
                            prompt="寄到哪?")]),
    ])


HIGH_CONFIRM = {"v": 1, "context": {"pending_confirm": {
    "intent": "place_order", "slots": {"item": "牛肉面"},
    "confidence": 0.9}}}
LOW_CONFIRM = {"v": 1, "context": {"pending_confirm": {
    "intent": "query_order", "slots": {"order_id": "A123"},
    "confidence": 0.9}}}


class TestConfirmGateHardening(unittest.TestCase):
    def setUp(self):
        self.engine = Engine(make_taxonomy())

    def test_interrogative_never_confirms_high_risk(self):
        for text in ("确认下单吗？", "确认下单吗", "确认吗",
                     "可以吗", "好吗", "是吗", "对吗"):
            r = self.engine.recognize(text, state=dict(HIGH_CONFIRM))
            self.assertEqual(r.action, Action.CONFIRM, text)
            self.assertEqual(r.intent, "place_order", text)
            # Pending confirm survives the re-ask.
            self.assertIn("pending_confirm",
                          r.next_state["context"], text)

    def test_bare_ack_never_confirms_high_risk(self):
        r = self.engine.recognize("好", state=dict(HIGH_CONFIRM))
        self.assertEqual(r.action, Action.CONFIRM)
        self.assertIn("明确回复", r.clarify_question)
        # Explicit confirmation afterwards still executes.
        r2 = self.engine.recognize("确认", state=r.next_state)
        self.assertEqual((r2.intent, r2.action),
                         ("place_order", Action.EXECUTE))

    def test_explicit_words_still_confirm_high_risk(self):
        for text in ("确认", "好的确认", "是的", "确认下单",
                     "执行吧", "好的。"):
            r = self.engine.recognize(text, state=dict(HIGH_CONFIRM))
            self.assertEqual(r.action, Action.EXECUTE, text)

    def test_low_risk_confirm_unchanged(self):
        r = self.engine.recognize("好", state=dict(LOW_CONFIRM))
        self.assertEqual((r.intent, r.action),
                         ("query_order", Action.EXECUTE))


class TestNegationSingleSource(unittest.TestCase):
    def test_rule_and_multi_share_one_definition(self):
        self.assertIs(rule_mod._is_negated, is_negated_before)
        self.assertIs(multi._negated, is_negated_before)

    def test_cancel_before_keyword_negates_everywhere(self):
        # 取消 was in the rule copy but missing from the multi
        # copy before the merge; both paths now agree.
        text = "取消退款，查一下订单状态"
        self.assertTrue(is_negated_before(text, text.index("退款")))
        engine = Engine(make_taxonomy())
        r = engine.recognize(text)
        self.assertNotEqual(r.intent, "apply_refund")

    def test_flow_abort_does_not_negate_next_command(self):
        # 算了 abandons the old flow and starts the next command;
        # it is not an object negation.
        text = "算了寄快递吧"
        self.assertFalse(is_negated_before(text, text.index("寄快递")))


class TestSingleKeywordCap(unittest.TestCase):
    def setUp(self):
        self.engine = Engine(make_taxonomy())

    def test_narrative_single_keyword_never_executes(self):
        r = self.engine.recognize("退款怎么还没到")
        self.assertNotEqual(r.action, Action.EXECUTE)
        self.assertLessEqual(r.confidence, SINGLE_KEYWORD_CAP)

    def test_single_keyword_slot_complete_clarifies(self):
        r = self.engine.recognize("查订单 A123")
        self.assertEqual(r.intent, "query_order")
        self.assertEqual(r.action, Action.CLARIFY)
        self.assertEqual(r.confidence, SINGLE_KEYWORD_CAP)
        # Affirming the clarify executes (low risk).
        r2 = self.engine.recognize("好", state=r.next_state)
        self.assertEqual(r2.action, Action.EXECUTE)

    def test_two_keywords_still_execute(self):
        r = self.engine.recognize("查订单看订单状态 A123")
        self.assertEqual(r.action, Action.EXECUTE)

    def test_accepts_rejects_single_and_guarded_at_any_bar(self):
        single = Candidate("query_order", SINGLE_KEYWORD_CAP,
                           "rule", "keywords: 查订单")
        guarded = Candidate("query_order", 0.89, "rule",
                            "guarded keywords: 查订单,订单状态")
        multi_kw = Candidate("query_order", 0.91, "rule",
                             "keywords: 查订单,订单状态")
        for bar in (0.5, 0.7, 0.9):
            rec = RuleRecognizer(accept_confidence=bar)
            self.assertFalse(rec.accepts(StageResult([single])))
            self.assertFalse(rec.accepts(StageResult([guarded])))
        rec = RuleRecognizer(accept_confidence=0.9)
        self.assertTrue(rec.accepts(StageResult([multi_kw])))
        self.assertEqual(evidence_hit_kind(single.evidence),
                         "single_kw")
        self.assertEqual(evidence_hit_kind(multi_kw.evidence),
                         "multi_kw")


class TestDenoiseIsolation(unittest.TestCase):
    def test_clean_query_strips_what_control_gate_needs(self):
        # Denoising removes the interrogative tail; the confirm
        # gate must therefore read the raw reply, and does.
        self.assertEqual(clean_query("确认下单可以吗"), "确认下单")
        engine = Engine(make_taxonomy())
        r = engine.recognize("确认下单可以吗",
                             state=dict(HIGH_CONFIRM))
        self.assertEqual(r.action, Action.CONFIRM)


class TestTaxonomyProbeEscape(unittest.TestCase):
    def setUp(self):
        self.engine = Engine(make_taxonomy())
        self.r1 = self.engine.recognize("我想听歌")
        self.assertEqual(self.r1.missing_slots, ["song"])

    def test_out_of_table_verb_recognized_via_taxonomy(self):
        # 寄快递 was never in the old framework verb table; the
        # taxonomy's own keyword is the new-command signal.
        for text in ("我要寄快递", "算了寄快递", "另外寄快递"):
            r = self.engine.recognize(text, state=self.r1.next_state)
            self.assertEqual(r.intent, "ship_parcel", text)

    def test_bare_other_keyword_not_swallowed_as_slot(self):
        r = self.engine.recognize("寄快递", state=self.r1.next_state)
        self.assertNotEqual(r.slots.get("song"), "寄快递")
        self.assertNotEqual(r.action, Action.EXECUTE)

    def test_escape_phrases_injectable(self):
        engine = Engine(make_taxonomy(), escape_phrases=("打住",))
        r1 = engine.recognize("我想听歌")
        r2 = engine.recognize("打住，寄快递", state=r1.next_state)
        self.assertEqual(r2.intent, "ship_parcel")


class TestPromptHints(unittest.TestCase):
    def _capture(self, **kw):
        seen = []

        def chat(system, user):
            seen.append(system)
            return json.dumps({
                "candidates": [{"intent": "unknown",
                                "confidence": 0.9, "reason": "x"}],
                "slots": {}})

        rec = LLMRecognizer(chat, **kw)
        rec.recognize(RecognitionRequest(text="随便看看"),
                      make_taxonomy())
        return seen[0]

    def test_hints_injected_when_supplied(self):
        prompt = self._capture(
            prompt_policy_hints="查询类优先于办理类")
        self.assertIn("宿主优先级约定", prompt)
        self.assertIn("查询类优先于办理类", prompt)

    def test_no_business_priors_or_hints_by_default(self):
        prompt = self._capture()
        self.assertNotIn("宿主优先级约定", prompt)
        for word in ("冻结", "挂号", "开票", "补办"):
            self.assertNotIn(word, prompt)


class TestObservationFields(unittest.TestCase):
    def test_recognition_log_carries_observation_fields(self):
        entries = []
        engine = Engine(make_taxonomy(), log_sink=entries.append)
        engine.recognize("那个查订单 A123")
        entry = entries[-1]
        self.assertEqual(entry["raw_len"], len("那个查订单 A123"))
        self.assertTrue(entry["denoised_changed"])
        self.assertEqual(entry["rule_hit_kind"], "single_kw")
        self.assertEqual(entry["gates_fired"], ["single_kw_capped"])

    def test_gates_fired_records_confirm_block(self):
        entries = []
        engine = Engine(make_taxonomy(), log_sink=entries.append)
        engine.recognize("确认下单吗？", state=dict(HIGH_CONFIRM))
        self.assertIn("confirm_interrogative_blocked",
                      entries[-1]["gates_fired"])
        engine.recognize("好", state=dict(HIGH_CONFIRM))
        self.assertIn("confirm_bare_ack_blocked",
                      entries[-1]["gates_fired"])

    def test_router_log_keeps_top1_on_unknown(self):
        entry = build_router_log_entry(
            text="那个退款", decision="unknown",
            raw_decision="unknown", top1_risk="high",
            candidates=[{"intent": "apply_refund",
                         "confidence": 0.62}],
            router_mode="shadow")
        self.assertEqual(entry["top1"], "apply_refund")
        self.assertEqual(entry["top1_confidence"], 0.62)
        self.assertEqual(entry["raw_len"], 4)
        self.assertIn("rule_hit_kind", entry)
        self.assertIn("gates_fired", entry)

    def test_report_aggregates_observation_fields(self):
        router = build_router_log_entry(
            text="查订单 A123", decision="direct_hit",
            raw_decision="direct_hit", top1_risk="low",
            turn_id="turn-1",
            candidates=[{"intent": "query_order",
                         "confidence": 0.91}],
            router_mode="shadow", toolset_hash="h1")
        recog = {
            "kind": "recognition", "namespace": "default",
            "id": "log-1", "ts": "2026-12-18T00:00:00+00:00",
            "turn_id": "turn-1", "expanded": False,
            "raw_len": 9, "denoised_changed": True,
            "rule_hit_kind": "single_kw",
            "gates_fired": ["pending_len_gate"],
            "text": "查订单 A123",
            "result": {"intent": "query_order", "action": "execute",
                       "confidence": 0.9, "source": "rule",
                       "slots": {}, "candidates": []},
            "trace": [{"stage": "step5",
                       "detail": "gate: action=execute "
                                 "intent=query_order risk=low "
                                 "scope=5/5 retrieval=on",
                       "latency_ms": 0.1}],
            "latency_ms": 10.0,
        }
        lines = [json.dumps(router, ensure_ascii=False),
                 json.dumps(recog, ensure_ascii=False)]
        report = summarize_shadow_logs(lines)
        self.assertEqual(report.valid_turns, 1)
        self.assertEqual(report.raw_len_p50, 9)
        self.assertEqual(report.denoised_changed_turns, 1)
        self.assertEqual(report.rule_hit_kind_counts,
                         {"single_kw": 1})
        self.assertEqual(report.gates_fired_counts,
                         {"pending_len_gate": 1})
        self.assertIn("观察", report.to_text())


def make_email_taxonomy():
    return Taxonomy([
        IntentSpec(
            name="query_order", description="查订单",
            keywords=["查订单", "订单状态"],
            slots=[SlotSpec("order_id", required=True,
                            pattern=r"([A-Z]\d{3,})")]),
        IntentSpec(
            name="search_email", description="搜邮件",
            keywords=["邮件", "邮箱"], examples=["搜一下邮件"],
            slots=[SlotSpec("query", required=True, free_text=True)]),
        IntentSpec(
            name="ship_parcel", description="寄快递",
            keywords=["寄快递"], examples=["我要寄快递"],
            slots=[SlotSpec("address", required=True, free_text=True)]),
        IntentSpec(
            name="play_music", description="放歌", keywords=["听歌"],
            examples=["我想听歌"],
            slots=[SlotSpec("song", required=True, free_text=True)]),
    ])


def collecting(intent, slot):
    return {"v": 1, "context": {
        "active_intent": intent, "slots": {},
        "missing_slots": [slot], "awaiting_slot": slot,
        "confidence": 0.9}}


class TestGeminiBoundaries(unittest.TestCase):
    """Boundary checks from the Gemini review of the structural
    fixes: negated confirms, pure-cancel escape, and taxonomy
    probe false-escape on a lone embedded keyword."""

    def test_negated_confirm_never_executes_high_risk(self):
        # 否定/中止检查必须排在确认词子串匹配之前:
        # 不要确认/别执行/不确认 all contain a confirm word.
        engine = Engine(make_taxonomy())
        for text in ("不要确认", "别执行", "不确认", "别确认了",
                     "不要确认执行"):
            r = engine.recognize(text, state=dict(HIGH_CONFIRM))
            self.assertNotEqual(r.action, Action.EXECUTE, text)
            self.assertNotIn("pending_confirm",
                             str(r.next_state), text)

    def test_pure_cancel_clears_pending_collecting(self):
        engine = Engine(make_taxonomy())
        r1 = engine.recognize("我想听歌")
        self.assertEqual(r1.missing_slots, ["song"])
        for text in ("算了", "不办了"):
            r = engine.recognize(text, state=r1.next_state)
            self.assertEqual(r.action, Action.FALLBACK, text)
            self.assertNotIn("song", r.slots, text)
            self.assertNotIn("active_intent",
                             str(r.next_state), text)

    def test_pure_cancel_clears_pending_confirm(self):
        engine = Engine(make_taxonomy())
        for text in ("算了", "不办了"):
            r = engine.recognize(text, state=dict(HIGH_CONFIRM))
            self.assertNotEqual(r.action, Action.EXECUTE, text)
            self.assertNotIn("pending_confirm",
                             str(r.next_state), text)

    def test_single_other_keyword_does_not_escape_fill(self):
        # Awaiting order_id; the reply carries another intent's
        # lone keyword （邮件） AND the expected slot format.
        # Extraction success wins: fill, never switch away.
        engine = Engine(make_email_taxonomy())
        r = engine.recognize(
            "我的订单号在邮件里，是 A123",
            state=collecting("query_order", "order_id"))
        self.assertEqual((r.intent, r.action),
                         ("query_order", Action.EXECUTE))
        self.assertEqual(r.slots.get("order_id"), "A123")

    def test_free_text_single_keyword_does_not_switch(self):
        # Embedded lone keyword in a free-text value: conservative
        # re-ask with pending preserved, never a switch to the
        # keyword's intent and never swallowed as the value.
        engine = Engine(make_email_taxonomy())
        r = engine.recognize(
            "寄到邮件大厦三楼",
            state=collecting("ship_parcel", "address"))
        self.assertEqual(r.intent, "ship_parcel")
        self.assertEqual(r.action, Action.CLARIFY)
        self.assertEqual(r.missing_slots, ["address"])

    def test_true_new_command_still_escapes(self):
        engine = Engine(make_email_taxonomy())
        r = engine.recognize(
            "搜一下邮件",
            state=collecting("query_order", "order_id"))
        self.assertEqual(r.intent, "search_email")
        # d03 shape: strong cancel + new command while collecting
        # must not be swallowed as the free-text slot value.
        r = engine.recognize(
            "算了别听了，搜一下邮件",
            state=collecting("play_music", "song"))
        self.assertEqual(r.intent, "search_email")
        self.assertNotIn("song", r.slots)
        # Cancel purity: cancel phrase + residual new command
        # must not collapse into a plain cancel.
        r = engine.recognize(
            "不听了，寄快递",
            state=collecting("play_music", "song"))
        self.assertEqual(r.intent, "ship_parcel")


class TestGateLabels(unittest.TestCase):
    def _gates(self, engine, entries, text, state=None):
        engine.recognize(text, state=state)
        return entries[-1]["gates_fired"]

    def test_single_kw_capped_recorded(self):
        entries = []
        engine = Engine(make_taxonomy(), log_sink=entries.append)
        gates = self._gates(engine, entries, "查订单 A123")
        self.assertIn("single_kw_capped", gates)

    def test_escape_layers_recorded(self):
        entries = []
        engine = Engine(make_email_taxonomy(),
                        log_sink=entries.append)
        # Lead-in layer: Step 0 escape hatch （另外 + strong probe).
        gates = self._gates(engine, entries, "另外搜一下邮件",
                            collecting("play_music", "song"))
        self.assertIn("pending_escape_probe", gates)
        self.assertIn("escape_lead_in", gates)
        # Taxonomy-probe layer: unmarked topic switch on an
        # example-strength probe hit, no lead-in.
        gates = self._gates(engine, entries, "搜一下邮件",
                            collecting("play_music", "song"))
        self.assertIn("pending_escape_probe", gates)
        self.assertIn("escape_taxonomy_probe", gates)
        # Keyword layer: control escape phrase opening the
        # reply + strong probe hit (Step 0 escape hatch).
        gates = self._gates(engine, entries, "没事了，寄快递",
                            collecting("play_music", "song"))
        self.assertIn("pending_escape_probe", gates)
        self.assertIn("escape_keyword", gates)

    def test_gray_rule_promoted_recorded(self):
        class FakeCoarse:
            name = "fake_coarse"

            def recognize(self, request, taxonomy):
                return StageResult(candidates=[
                    Candidate("query_order", 0.6, "fake_coarse"),
                    Candidate("play_music", 0.5, "fake_coarse"),
                ], decision="gray_zone")

        entries = []
        engine = Engine(
            make_taxonomy(), coarse_retriever=FakeCoarse(),
            retrieval_min_tools=1, rule_accept_confidence=0.99,
            rule_keyword_direct=True,
            log_sink=entries.append)
        r = engine.recognize("查订单看订单状态 A123")
        self.assertEqual(r.action, Action.EXECUTE)
        self.assertIn("gray_rule_promoted",
                      entries[-1]["gates_fired"])


if __name__ == "__main__":
    unittest.main()
