"""Reload group (full audit high 9/10/11, 思思 order 3->1->2):
sync_tools risk refresh, rollback enrich fingerprints,
incremental enrich full-index collision checks."""
import json
import unittest

from intentkit import Engine, IntentSpec, SlotSpec, Taxonomy
from intentkit.importer import import_tools
from intentkit.models import Action
from intentkit.snapshot import apply_enrich_artifact, extract_enrich_artifact
from intentkit.tools.enrich import sync_tools


def tool(name, description, risk=None):
    t = {"name": name, "description": description,
         "inputSchema": {"type": "object", "properties": {},
                         "required": []}}
    if risk is not None:
        t["risk"] = risk
    return t


def generated(tag):
    return json.dumps({
        "examples": [f"{tag}开票", f"帮我{tag}开票", f"{tag}开发票",
                     f"麻烦{tag}开票", f"我要{tag}开票", f"{tag}开张发票"],
        "keywords": [f"{tag}开票", "开发票"],
        "slot_patterns": {},
    }, ensure_ascii=False)


class SyncRiskTest(unittest.TestCase):
    def _tax(self):
        tax = import_tools([tool("refund", "退款", risk="low")])
        tax.get("refund").examples = ["我要退款"]
        tax.get("refund").keywords = ["退款"]
        return tax

    def test_declared_risk_refreshes_and_confirms(self):
        tax = self._tax()
        self.assertEqual(
            Engine(tax).recognize("我要退款").action, Action.EXECUTE)
        report = sync_tools(
            tax, [tool("refund", "退款", risk="high")], enrich=False)
        self.assertEqual(tax.get("refund").risk, "high")
        self.assertTrue(any("risk refreshed low -> high" in w
                            for w in report.warnings))
        # Kept enrichment survives; execution now confirms first.
        self.assertEqual(tax.get("refund").examples, ["我要退款"])
        self.assertEqual(
            Engine(tax).recognize("我要退款").action, Action.CONFIRM)

    def test_missing_risk_defaults_high(self):
        tax = self._tax()
        report = sync_tools(tax, [tool("refund", "退款")], enrich=False)
        self.assertEqual(tax.get("refund").risk, "high")
        self.assertTrue(any("risk refreshed" in w
                            for w in report.warnings))
        self.assertEqual(
            Engine(tax).recognize("我要退款").action, Action.CONFIRM)

    def test_explicit_low_default_declared_still_wins(self):
        tax = self._tax()
        sync_tools(tax, [tool("refund", "退款")], enrich=False,
                   risk="low")
        self.assertEqual(tax.get("refund").risk, "low")
        sync_tools(tax, [tool("refund", "退款", risk="high")],
                   enrich=False, risk="low")
        self.assertEqual(tax.get("refund").risk, "high")

    def test_added_tool_missing_risk_defaults_high(self):
        tax = self._tax()
        sync_tools(tax, [tool("refund", "退款", risk="low"),
                         tool("pay", "付款")], enrich=False)
        self.assertEqual(tax.get("pay").risk, "high")

    def test_invalid_tool_list_changes_nothing(self):
        tax = self._tax()
        with self.assertRaises(ValueError):
            sync_tools(tax, [tool("refund", "退款", risk="critical")],
                       enrich=False)
        self.assertEqual(tax.get("refund").risk, "low")
        self.assertEqual(tax.get("refund").examples, ["我要退款"])


class RollbackFingerprintTest(unittest.TestCase):
    def _engine(self):
        return Engine(Taxonomy([IntentSpec(
            name="play", description="播放",
            examples=["听歌"], keywords=["听歌"])]))

    def test_rollback_rolls_fingerprint_back(self):
        calls = []

        def chat_for(tag):
            def chat(system, user):
                calls.append(tag)
                return generated(tag)
            return chat

        engine = self._engine()
        engine.reload(tools=[tool("create_invoice", "开具发票v1")],
                      enrich_chat=chat_for("v1"))
        engine.reload(tools=[tool("create_invoice", "开具发票v2")],
                      enrich_chat=chat_for("v2"))
        self.assertEqual(calls, ["v1", "v2"])
        engine.rollback()
        spec = engine.taxonomy.get("create_invoice")
        self.assertEqual(spec.description, "开具发票v1")
        self.assertIn("v1开票", spec.examples)
        # Reloading v2 must re-enrich: the live fingerprint is
        # v1's again, so v1 examples can never pair with the v2
        # description.
        engine.reload(tools=[tool("create_invoice", "开具发票v2")],
                      enrich_chat=chat_for("v2b"))
        self.assertEqual(calls, ["v1", "v2", "v2b"])
        spec = engine.taxonomy.get("create_invoice")
        self.assertEqual(spec.description, "开具发票v2")
        self.assertIn("v2b开票", spec.examples)
        self.assertNotIn("v1开票", spec.examples)

    def test_rollback_then_same_tools_reuses_cache(self):
        calls = []

        def chat(system, user):
            calls.append(user)
            return generated("v1")

        engine = self._engine()
        tools = [tool("create_invoice", "开具发票v1")]
        engine.reload(tools=tools, enrich_chat=chat)
        engine.reload(tools=[tool("create_invoice", "开具发票v2")],
                      enrich_chat=lambda s, u: generated("v2"))
        engine.rollback()
        engine.reload(tools=tools, enrich_chat=chat)
        self.assertEqual(len(calls), 1)
        self.assertIn(
            "v1开票", engine.taxonomy.get("create_invoice").examples)

    def test_unenriched_reload_does_not_poison_cache(self):
        engine = self._engine()
        tools = [tool("create_invoice", "开具发票")]
        engine.reload(tools=tools)  # no chat: skeleton only
        self.assertEqual(
            engine.taxonomy.get("create_invoice").examples, ())
        calls = []

        def chat(system, user):
            calls.append(user)
            return generated("v1")

        engine.reload(tools=tools, enrich_chat=chat)
        self.assertEqual(len(calls), 1)
        self.assertIn(
            "v1开票", engine.taxonomy.get("create_invoice").examples)


class IncrementalCollisionTest(unittest.TestCase):
    def test_new_tool_cannot_exact_collide_with_cached(self):
        engine = Engine(Taxonomy([IntentSpec(
            name="play", description="播放",
            examples=["听歌"], keywords=["听歌"])]))

        def chat_a(system, user):
            return json.dumps({
                "examples": ["查订单", "帮我查订单", "查一下订单",
                             "麻烦查订单", "我要查订单", "订单查询一下"],
                "keywords": ["查订单", "订单"], "slot_patterns": {},
            }, ensure_ascii=False)

        engine.reload(tools=[tool("query_order", "查询订单")],
                      enrich_chat=chat_a)

        def chat_b(system, user):
            return json.dumps({
                "examples": ["查订单", "帮我查物流", "查一下物流",
                             "麻烦查物流", "我要查物流", "物流查询一下"],
                "keywords": ["查物流", "物流"], "slot_patterns": {},
            }, ensure_ascii=False)

        engine.reload(
            tools=[tool("query_order", "查询订单"),
                   tool("query_logistics", "查询物流")],
            enrich_chat=chat_b)
        order = engine.taxonomy.get("query_order")
        logistics = engine.taxonomy.get("query_logistics")
        self.assertIn("查订单", order.examples)
        self.assertNotIn("查订单", logistics.examples)
        r = engine.recognize("查订单")
        self.assertEqual(r.intent, "query_order")
        self.assertNotEqual(r.action, Action.EXECUTE)


class ArtifactRestoreTest(unittest.TestCase):
    def test_artifact_restores_level_boundary_slot_pattern(self):
        spec = IntentSpec(
            name="refund", description="退款【边界】与查询的区别:已付款才退",
            examples=["我要退款"], keywords=["退款"],
            rule_fast_path="full",
            slots=[SlotSpec(name="order_id", pattern=r"(AB\d+)")])
        artifact = extract_enrich_artifact(spec)
        fresh = IntentSpec(
            name="refund", description="退款",
            slots=[SlotSpec(name="order_id")])
        self.assertEqual(fresh.rule_fast_path, "exact")
        apply_enrich_artifact(fresh, artifact)
        self.assertEqual(fresh.rule_fast_path, "full")
        self.assertIn("【边界】", fresh.description)
        self.assertEqual(fresh.slots[0].pattern, r"(AB\d+)")


if __name__ == "__main__":
    unittest.main()
