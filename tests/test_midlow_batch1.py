"""中低第一梯队（思思确认）：decision 不外发 state 默认、
cascade session 隔离、ESCALATE dispatch 拒绝+字段白名单、
深嵌套 JSON 限深度。报告：全面审核 18b9d7e 中项。"""
import io
import json
import unittest

from intentkit import Engine, IntentSpec, LLMRecognizer, Taxonomy
from intentkit.adapters import Dispatcher, make_wsgi_app
from intentkit.adapters.mcp import MCPServer, serve_stdio
from intentkit.models import (
    AUTHORITY_DIRECT, AUTHORITY_NOMINATE_ONLY, AUTHORITY_VETO,
    Action, Candidate, RecognitionRequest, RecognitionResult)
from intentkit.recognizers.base import GRAY_ZONE, StageResult
from intentkit.recognizers.plugins.cascade import CascadeRecognizer, Stage
from intentkit.recognizers.plugins.decision import DecisionModelRecognizer

TAX = Taxonomy([IntentSpec(name="alpha", description="alpha"),
                IntentSpec(name="beta", description="beta")])


def decision_client(captured):
    def client(state, questions):
        captured.append(state)
        return {"intent": {"choice": "alpha", "confidence": 0.9,
                           "probabilities": {"alpha": 0.9, "beta": 0.1}}}
    return client


class TestDecisionStateNotSentByDefault(unittest.TestCase):
    def test_state_not_sent_by_default(self):
        captured = []
        rec = DecisionModelRecognizer(decision_client(captured))
        rec.recognize(RecognitionRequest(
            text="hi", history=[{"role": "user", "content": "prev"}],
            state={"context": {"slots": {"phone": "13800138000"}},
                   "_sig": "secret-sig"}), TAX)
        blob = json.dumps(captured[0], ensure_ascii=False)
        self.assertNotIn("13800138000", blob)
        self.assertNotIn("secret-sig", blob)
        self.assertNotIn("dialogue_state", blob)

    def test_state_only_no_history_sends_plain_text(self):
        captured = []
        rec = DecisionModelRecognizer(decision_client(captured))
        rec.recognize(RecognitionRequest(
            text="hi", state={"_sig": "x", "context": {}}), TAX)
        self.assertEqual(captured[0], "hi")

    def test_include_state_opt_in_strips_sig(self):
        captured = []
        rec = DecisionModelRecognizer(decision_client(captured),
                                      include_state=True)
        rec.recognize(RecognitionRequest(
            text="hi", state={"context": {"a": 1}, "_sig": "secret"}), TAX)
        self.assertEqual(captured[0]["dialogue_state"],
                         {"context": {"a": 1}})

    def test_client_mutation_does_not_pollute_request(self):
        def client(state, questions):
            if isinstance(state, dict):
                state["history"].append({"role": "x", "content": "y"})
                state["history"][0]["content"] = "mutated"
            return {"intent": {"choice": "alpha", "confidence": 0.9,
                               "probabilities": {"alpha": 0.9}}}
        history = [{"role": "user", "content": "prev"}]
        DecisionModelRecognizer(client).recognize(
            RecognitionRequest(text="hi", history=history), TAX)
        self.assertEqual(history, [{"role": "user", "content": "prev"}])


class Fake:
    def __init__(self, name, result=None, fn=None):
        self.name, self.result, self.fn = name, result, fn

    def recognize(self, request, taxonomy):
        if self.fn:
            return self.fn(request)
        return self.result


class TestCascadeSessionIsolation(unittest.TestCase):
    def test_slots_do_not_cross_stage_boundary(self):
        # stage1 选 alpha 抽 amount=999，stage2 选 beta：
        # amount 不得喂给 beta（跨阶段串话）。
        first = Fake("s1", StageResult(
            candidates=[Candidate("alpha", 0.4, "s1")], decision=GRAY_ZONE,
            slots={"amount": 999, "city": "北京"},
            slots_raw={"amount": "999", "city": "北京"}))
        second = Fake("s2", StageResult(
            candidates=[Candidate("beta", 0.6, "s2")], decision=GRAY_ZONE,
            slots={"city": "上海"}, slots_raw={"city": "上海"}))
        result = CascadeRecognizer([Stage(first), Stage(second)]).recognize(
            RecognitionRequest(text="x"), TAX)
        self.assertEqual(result.slots, {"city": "上海"})
        self.assertEqual(result.slots_raw, {"city": "上海"})

    def test_low_confidence_stage_preserves_standing_conclusion(self):
        # Arbitration (2026-12-25): a low-confidence stage cannot
        # erase the standing gray conclusion or its slots; only a
        # gray/direct stage supersedes (session isolation above).
        first = Fake("s1", StageResult(
            candidates=[Candidate("alpha", 0.4, "s1")], decision=GRAY_ZONE,
            slots={"amount": 999}))
        second = Fake("s2", StageResult(decision="low_confidence"))
        result = CascadeRecognizer([Stage(first), Stage(second)]).recognize(
            RecognitionRequest(text="x"), TAX)
        self.assertEqual([c.intent for c in result.candidates],
                         ["alpha"])
        self.assertEqual(result.slots, {"amount": 999})

    def test_stage_mutation_does_not_pollute_next_stage_or_caller(self):
        seen = {}

        def mutate(req):
            req.state["context"]["x"] = "polluted"
            req.history.append({"role": "x", "content": "y"})
            req.metadata["k"] = "polluted"
            return StageResult(candidates=[Candidate("alpha", 0.4, "s1")],
                               decision=GRAY_ZONE)

        def observe(req):
            seen["state"] = json.loads(json.dumps(req.state))
            seen["history"] = list(req.history)
            seen["metadata"] = dict(req.metadata)
            return StageResult(candidates=[Candidate("beta", 0.6, "s2")],
                               decision=GRAY_ZONE)

        state = {"context": {"x": "clean"}}
        history = [{"role": "user", "content": "prev"}]
        req = RecognitionRequest(text="x", state=state, history=history,
                                 metadata={"k": "clean"})
        CascadeRecognizer([Stage(Fake("s1", fn=mutate)),
                           Stage(Fake("s2", fn=observe))]).recognize(req, TAX)
        self.assertEqual(seen["state"], {"context": {"x": "clean"}})
        self.assertEqual(seen["history"], history)
        self.assertEqual(seen["metadata"], {"k": "clean"})
        self.assertEqual(state, {"context": {"x": "clean"}})
        self.assertEqual(req.metadata, {"k": "clean"})


class TestEscalateWhitelist(unittest.TestCase):
    def _engine(self):
        tax = Taxonomy([IntentSpec(name=f"t{i}", description=f"工具{i}")
                        for i in range(10)])

        class GrayCoarse:
            name = "coarse"

            def recognize(self, req, taxonomy):
                return StageResult(candidates=[
                    Candidate("t1", 0.7, "coarse",
                              slots={"amount": 999},
                              authority=AUTHORITY_DIRECT),
                    Candidate("t2", 0.6, "coarse",
                              authority=AUTHORITY_VETO),
                    Candidate("t9", 0.99, "coarse"),  # restrict 外
                ], decision=GRAY_ZONE)

        def chat(system, user):
            return json.dumps({"intent": "t1", "confidence": 0.85,
                               "slots": {"amount": 5}, "multi": True})

        return Engine(tax, recognizer=LLMRecognizer(chat=chat),
                      coarse_retriever=GrayCoarse(), escalate_multi=True)

    def test_escalate_candidates_whitelisted(self):
        res = self._engine().recognize("做两件事")
        self.assertEqual(res.action, Action.ESCALATE)
        intents = [c.intent for c in res.candidates]
        self.assertNotIn("t2", intents)   # veto 不进清单
        for c in res.candidates:
            self.assertEqual(c.slots, {})  # 未接地槽位不外带
            self.assertEqual(c.authority, AUTHORITY_NOMINATE_ONLY)

    def test_escalate_restrict_not_leaked_after_expansion(self):
        # none_of_above 扩容后 restrict=tail，粗筛原候选在
        # tail 外的不得经 escalate 清单泄漏回宿主。
        eng = self._engine()
        from intentkit.models import RecognitionRequest as RR
        llm = StageResult(candidates=[Candidate("t1", 0.85, "llm")],
                          multi=True)
        coarse = StageResult(candidates=[
            Candidate("t1", 0.7, "coarse"), Candidate("t9", 0.99, "coarse"),
            Candidate("t2", 0.6, "coarse", authority=AUTHORITY_VETO)])
        res = eng._build_escalate_result(
            RR(text="x"), llm, coarse, "llm", [], restrict=["t1"])
        self.assertEqual([c.intent for c in res.candidates], ["t1"])

    def test_dispatch_refuses_execute_and_sanitizes(self):
        ran = []
        result = RecognitionResult(
            intent="t1", confidence=0.9, action=Action.ESCALATE,
            slots={"amount": 999},
            candidates=[
                Candidate("t1", 0.9, "x", slots={"amount": 999},
                          authority=AUTHORITY_DIRECT),
                Candidate("t2", 0.8, "x", authority=AUTHORITY_VETO)],
            metadata={"escalate_reason": "multi_intent", "junk": 1})
        d = Dispatcher(
            handlers={"t1": lambda r, c: ran.append(r)},
            escalate=lambda r, c: r)
        out = d.dispatch(result)
        self.assertEqual(ran, [])               # 不执行 intent handler
        self.assertIsNone(out.intent)
        self.assertEqual(out.slots, {})
        self.assertEqual([c.intent for c in out.candidates], ["t1"])
        self.assertEqual(out.candidates[0].slots, {})
        self.assertEqual(out.candidates[0].authority,
                         AUTHORITY_NOMINATE_ONLY)
        self.assertEqual(out.metadata, {"escalate_reason": "multi_intent"})


def deep_json(depth):
    return '{"a":' * depth + '1' + '}' * depth


class TestDeepNestedJson(unittest.TestCase):
    def test_wsgi_deep_nested_400_not_crash(self):
        app = make_wsgi_app(Engine(TAX, state_secret="s"))
        body = ('{"text":"hi","state":' + deep_json(5000) + '}').encode()
        status = []
        raw = app({"PATH_INFO": "/recognize", "REQUEST_METHOD": "POST",
                   "CONTENT_LENGTH": str(len(body)),
                   "wsgi.input": io.BytesIO(body)},
                  lambda s, h: status.append(s))
        self.assertTrue(status[0].startswith("400"), status)
        self.assertIn(b"error", b"".join(raw))

    def test_mcp_stdio_deep_nested_error_and_loop_survives(self):
        server = MCPServer(Engine(TAX, state_secret="s"))
        deep = ('{"jsonrpc":"2.0","id":1,"method":"tools/call","params":'
                + deep_json(5000) + '}')
        ping = json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"})
        out = io.StringIO()
        serve_stdio(server, io.StringIO(deep + "\n" + ping + "\n"), out)
        lines = [json.loads(x) for x in out.getvalue().splitlines()]
        self.assertEqual(len(lines), 2)
        self.assertIn("error", lines[0])
        self.assertEqual(lines[1]["id"], 2)

    def test_mcp_handle_deep_dict_rejected(self):
        server = MCPServer(Engine(TAX, state_secret="s"))
        nested = cur = {}
        for _ in range(500):
            cur["a"] = {}
            cur = cur["a"]
        reply = server.handle({"jsonrpc": "2.0", "id": 1,
                               "method": "tools/call",
                               "params": {"name": "recognize",
                                          "arguments": {"text": "hi",
                                                        "state": nested}}})
        self.assertIn("error", reply)

    def test_normal_depth_still_works(self):
        app = make_wsgi_app(Engine(TAX, state_secret="s"))
        body = json.dumps({"text": "alpha",
                           "state": {"a": {"b": {"c": [1, {"d": 2}]}}}}).encode()
        status = []
        app({"PATH_INFO": "/recognize", "REQUEST_METHOD": "POST",
             "CONTENT_LENGTH": str(len(body)),
             "wsgi.input": io.BytesIO(body)},
            lambda s, h: status.append(s))
        self.assertTrue(status[0].startswith("200"), status)


if __name__ == "__main__":
    unittest.main()
