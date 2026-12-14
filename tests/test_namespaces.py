"""Namespace isolation (Gemini-finalized spec): Engine-level shared
backends/guard/secret, per-namespace hard-isolated registry,
schema_hash, enrich artifacts and log tags. Five acceptance groups:
default compatibility, same-name tools in two namespaces, cross-ns
state rejection, single-ns change not affecting another, explicit
error for unregistered namespaces."""
import asyncio
import unittest

from intentkit import (
    Engine,
    InMemoryReplayGuard,
    NamespaceNotFoundError,
    Taxonomy,
)
from intentkit.state import schema_hash
from intentkit.models import IntentSpec, SlotSpec


def tool(name, description, required=None):
    props = {}
    for slot in required or []:
        props[slot] = {"type": "string", "description": slot}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": props,
                "required": required or [],
            },
        },
    }


def taxonomy(*specs):
    return Taxonomy(list(specs))


def spec(name, description, examples, risk="low", slots=None):
    return IntentSpec(
        name=name, description=description, examples=examples,
        keywords=[examples[0]], risk=risk, slots=slots or [])


class TestDefaultCompatibility(unittest.TestCase):
    def test_no_namespace_arg_unchanged(self):
        eng = Engine(taxonomy(spec("play_music", "播放音乐", ["放首歌"])))
        self.assertEqual(eng.list_namespaces(), ["default"])
        r = eng.recognize("放首歌")
        self.assertEqual(r.intent, "play_music")
        r2 = eng.recognize("放首歌", namespace="default")
        self.assertEqual(r2.intent, "play_music")

    def test_register_tools_default_replaces_own_space(self):
        eng = Engine(taxonomy(spec("play_music", "播放音乐", ["放首歌"])))
        tax = eng.register_tools([tool("query_weather", "查询天气状况")])
        self.assertIn("query_weather", tax)
        self.assertIn("query_weather", eng.taxonomy)
        self.assertEqual(eng.list_namespaces(), ["default"])

    def test_home_namespace_kept_when_default_registered(self):
        eng = Engine(taxonomy(spec("play_music", "播放音乐", ["放首歌"])),
                     namespace="prod")
        eng.register_tools([tool("query_weather", "查询天气状况")])
        self.assertEqual(eng.list_namespaces(), ["prod", "default"])
        # Explicit home still routes home; omitted falls to "default".
        self.assertEqual(
            eng.recognize("放首歌", namespace="prod").intent, "play_music")
        r = eng.recognize("今天天气怎么样")
        self.assertNotEqual(r.intent, "play_music")


class TestSameNameToolsIsolated(unittest.TestCase):
    def _engine(self):
        eng = Engine(taxonomy(spec("noop", "占位", ["占位一下"])))
        eng.load_namespace(taxonomy(spec(
            "refund", "电商退款申请", ["我要退款"],
            slots=[SlotSpec(name="order_id", required=True,
                            description="订单号")])),
            namespace="shop")
        eng.load_namespace(taxonomy(spec(
            "refund", "金融赎回退款", ["我要退款"],
            slots=[SlotSpec(name="fund_code", required=True,
                            description="基金代码")])),
            namespace="bank")
        return eng

    def test_same_name_different_contracts(self):
        eng = self._engine()
        shop = eng.recognize("我要退款", namespace="shop")
        bank = eng.recognize("我要退款", namespace="bank")
        self.assertEqual(shop.intent, "refund")
        self.assertEqual(bank.intent, "refund")
        self.assertEqual(shop.missing_slots, ["order_id"])
        self.assertEqual(bank.missing_slots, ["fund_code"])

    def test_schema_hash_per_namespace(self):
        eng = self._engine()
        self.assertNotEqual(
            schema_hash(eng._namespaces["shop"].taxonomy),
            schema_hash(eng._namespaces["bank"].taxonomy))

    def test_log_entries_forced_namespace_tag(self):
        entries = []
        eng = Engine(taxonomy(spec("noop", "占位", ["占位一下"])),
                     log_sink=entries.append)
        eng.load_namespace(
            taxonomy(spec("play_music", "播放音乐", ["放首歌"])),
            namespace="tenant-a")
        r = eng.recognize("放首歌", namespace="tenant-a")
        self.assertEqual(entries[-1]["namespace"], "tenant-a")
        self.assertTrue(eng.report_outcome(
            r.metadata["log_id"], "executed", namespace="tenant-a"))
        self.assertEqual(entries[-1]["namespace"], "tenant-a")
        eng.recognize("占位一下")
        self.assertEqual(entries[-1]["namespace"], "default")


class TestCrossNamespaceState(unittest.TestCase):
    def _engine(self, **kw):
        eng = Engine(taxonomy(spec("noop", "占位", ["占位一下"])), **kw)
        for ns in ("shop", "bank"):
            eng.load_namespace(taxonomy(spec(
                "refund", "退款", ["我要退款"],
                slots=[SlotSpec(name="order_id", required=True,
                                description="订单号")])),
                namespace=ns)
        return eng

    def test_cross_ns_state_strict_rejected(self):
        eng = self._engine(state_secret="shared-secret")
        r1 = eng.recognize("我要退款", namespace="shop")
        self.assertTrue(r1.next_state)
        self.assertEqual(r1.next_state["ns"], "shop")
        # Same-namespace continuation works (slot fill).
        r2 = eng.recognize("订单12345", state=r1.next_state,
                           namespace="shop")
        self.assertEqual(r2.intent, "refund")
        # Cross-namespace: state discarded, explicitly flagged, the
        # pending flow does not leak into the other tenant.
        r3 = eng.recognize("订单12345", state=r1.next_state,
                           namespace="bank")
        self.assertEqual(
            r3.metadata.get("state_rejected_reason"),
            "namespace_mismatch")

    def test_replay_guard_key_namespaced_and_shared(self):
        guard = InMemoryReplayGuard()
        eng = Engine(taxonomy(spec("noop", "占位", ["占位一下"])),
                     state_secret="s", replay_guard=guard)
        for ns in ("shop", "bank"):
            eng.load_namespace(taxonomy(spec(
                "transfer", "转账", ["我要转账"], risk="high",
                slots=[SlotSpec(name="amount", type="money",
                                required=True, description="金额")])),
                namespace=ns)
        # Same nonce value consumed in both namespaces must not
        # collide: keys are f"{ns}:{nonce}".
        self.assertTrue(guard.consume("shop:nonce-1", 60))
        self.assertTrue(guard.consume("bank:nonce-1", 60))
        self.assertFalse(guard.consume("shop:nonce-1", 60))
        # Children share the parent's guard instance.
        self.assertIs(eng._namespaces["shop"]._replay_guard, guard)
        self.assertIs(eng._namespaces["bank"]._replay_guard, guard)

    def test_secret_override_per_namespace(self):
        eng = self._engine(state_secret="shared")
        eng.load_namespace(taxonomy(spec(
            "refund", "退款", ["我要退款"],
            slots=[SlotSpec(name="order_id", required=True,
                            description="订单号")])),
            namespace="vault", state_secret="vault-only")
        r = eng.recognize("我要退款", namespace="vault")
        # Parent secret rotation must not clobber the override.
        eng.set_state_secret("rotated")
        r2 = eng.recognize("订单12345", state=r.next_state,
                           namespace="vault")
        self.assertNotEqual(
            r2.metadata.get("state_rejected_reason"),
            "signature_invalid")


class TestSingleNamespaceChangeIsolation(unittest.TestCase):
    def test_reregister_one_ns_leaves_other_untouched(self):
        eng = Engine(taxonomy(spec("noop", "占位", ["占位一下"])),
                     state_secret="s")
        for ns in ("shop", "bank"):
            eng.load_namespace(taxonomy(spec(
                "refund", "退款", ["我要退款"],
                slots=[SlotSpec(name="order_id", required=True,
                                description="订单号")])),
                namespace=ns)
        bank_hash_before = schema_hash(eng._namespaces["bank"].taxonomy)
        r_bank = eng.recognize("我要退款", namespace="bank")
        # Change shop's contract only.
        eng.load_namespace(taxonomy(spec(
            "refund", "退款", ["我要退款"],
            slots=[SlotSpec(name="order_id", required=True,
                            description="订单号"),
                   SlotSpec(name="reason", required=True,
                            description="退款原因")])),
            namespace="shop")
        self.assertEqual(
            schema_hash(eng._namespaces["bank"].taxonomy),
            bank_hash_before)
        # Bank in-flight state still valid (no schema drift reset).
        r2 = eng.recognize("订单12345", state=r_bank.next_state,
                           namespace="bank")
        self.assertEqual(r2.intent, "refund")
        self.assertNotIn("state_reset_reason", r2.metadata)
        # Shop sees the new contract.
        r_shop = eng.recognize("我要退款", namespace="shop")
        self.assertIn("reason", r_shop.missing_slots)


class TestUnregisteredNamespace(unittest.TestCase):
    def test_recognize_unregistered_raises(self):
        eng = Engine(taxonomy(spec("play_music", "播放音乐", ["放首歌"])))
        with self.assertRaises(NamespaceNotFoundError):
            eng.recognize("放首歌", namespace="ghost")

    def test_recognize_async_unregistered_raises(self):
        eng = Engine(taxonomy(spec("play_music", "播放音乐", ["放首歌"])))
        with self.assertRaises(NamespaceNotFoundError):
            asyncio.run(eng.recognize_async("放首歌", namespace="ghost"))

    def test_drop_unregistered_raises_and_drop_works(self):
        eng = Engine(taxonomy(spec("noop", "占位", ["占位一下"])))
        with self.assertRaises(NamespaceNotFoundError):
            eng.drop_namespace("ghost")
        with self.assertRaises(ValueError):
            eng.drop_namespace("default")  # own space
        eng.register_tools([tool("query_weather", "查询天气状况")],
                           namespace="tenant-a")
        self.assertEqual(eng.list_namespaces(), ["default", "tenant-a"])
        self.assertTrue(eng.drop_namespace("tenant-a"))
        self.assertEqual(eng.list_namespaces(), ["default"])
        with self.assertRaises(NamespaceNotFoundError):
            eng.recognize("天气", namespace="tenant-a")

    def test_async_routing(self):
        eng = Engine(taxonomy(spec("noop", "占位", ["占位一下"])))
        eng.load_namespace(
            taxonomy(spec("play_music", "播放音乐", ["放首歌"])),
            namespace="tenant-a")
        r = asyncio.run(eng.recognize_async("放首歌",
                                            namespace="tenant-a"))
        self.assertEqual(r.intent, "play_music")


if __name__ == "__main__":
    unittest.main()
