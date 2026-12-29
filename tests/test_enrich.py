"""Automatic enrichment on tool change (enrich.py).

Fake chat_fn only -- real-LLM verification is done separately.
The scenario under test is Li's worry: swap/add tools, the rule
fast path must not silently die.
"""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from intentkit import Engine, IntentSpec, SlotSpec, Taxonomy, import_tools
from intentkit.tools import (
    enrich_taxonomy, enrich_taxonomy_async, self_check_enrichment,
    sync_tools, sync_tools_async)
from intentkit.tools.enrich import main as enrich_main

INVOICE_TOOL = {
    "name": "create_invoice", "description": "为客户开具发票",
    "inputSchema": {"type": "object",
                    "properties": {"amount": {"type": "number",
                                              "description": "金额"}},
                    "required": ["amount"]},
}
INVENTORY_TOOL = {
    "name": "query_inventory", "description": "查询商品库存",
    "inputSchema": {"type": "object",
                    "properties": {"sku": {"type": "string",
                                           "description": "商品编号"}},
                    "required": ["sku"]},
}

GENERATED = {
    "create_invoice": {
        "examples": ["帮我开张三百块的发票", "开票", "给客户开发票，金额500",
                     "麻烦开一下发票", "我要开具发票", "开张发票给我"],
        "keywords": ["开票", "开发票", "开具发票"],
        "slot_patterns": {},
    },
    "query_inventory": {
        "examples": ["查一下 SKU123 的库存", "查库存",
                     "看看这个商品还有多少库存", "库存查询 ABC-9",
                     "帮我查库存", "这个货还剩多少"],
        "keywords": ["查库存", "库存查询", "查一下库存"],
        "slot_patterns": {"sku": r"([A-Za-z]{2,}-?\d+)"},
    },
}


def fake_chat(system, user):
    for name, payload in GENERATED.items():
        if user.startswith(f"意图: {name}"):
            return json.dumps(payload, ensure_ascii=False)
    return "{}"


class EnrichNewToolsTest(unittest.TestCase):
    def test_rule_fast_path_dead_before_alive_after(self):
        tax = import_tools([INVOICE_TOOL, INVENTORY_TOOL], name="new")
        engine = Engine(tax)
        self.assertIsNone(engine.recognize("帮我开张三百块的发票").intent)
        self.assertIsNone(engine.recognize("查一下 SKU123 的库存").intent)

        report = enrich_taxonomy(tax, fake_chat)
        self.assertTrue(report.gate_passed, report.summary())
        engine = Engine(tax)
        r = engine.recognize("帮我开张三百块的发票")
        self.assertEqual((r.intent, r.action.value), ("create_invoice", "clarify"))
        self.assertEqual(r.slots, {})
        r = engine.recognize("三百块", state=r.next_state)
        self.assertEqual((r.intent, r.action.value), ("create_invoice", "execute"))
        self.assertEqual(r.slots.get("amount"), 300)
        r = engine.recognize("查一下 SKU123 的库存")
        # sku was declared semantic at import (plain string), so
        # the no-backend degrade nominates instead of executing.
        self.assertEqual((r.intent, r.action.value),
                         ("query_inventory", "clarify"))
        self.assertEqual(r.slots.get("sku"), "SKU123")
        # Unrelated traffic still falls back, enrichment did not
        # turn everything into a keyword magnet.
        self.assertIsNone(engine.recognize("今天天气怎么样").intent)

    def test_mined_keywords_reported(self):
        tax = import_tools([INVOICE_TOOL, INVENTORY_TOOL])
        report = enrich_taxonomy(tax, fake_chat)
        mined = {r.intent: r.keywords_mined for r in report.intents}
        self.assertGreaterEqual(mined["create_invoice"], 1)
        self.assertIn("发票", tax.get("create_invoice").keywords)
        self.assertEqual(tax.get("create_invoice").metadata["enriched_by"],
                         "llm")

    def test_self_check_direct(self):
        tax = import_tools([INVOICE_TOOL, INVENTORY_TOOL])
        enrich_taxonomy(tax, fake_chat)
        checks = self_check_enrichment(tax)
        self.assertEqual(checks["create_invoice"], (6, 6))
        passed, total = checks["query_inventory"]
        self.assertGreaterEqual(passed / total, 0.8)


class FilteringTest(unittest.TestCase):
    def _tax_with_human(self):
        tax = Taxonomy([
            IntentSpec(
                name="query_order", description="查询订单状态",
                examples=["查一下我的订单", "订单到哪了"],
                keywords=["查订单", "订单状态"]),
            IntentSpec(
                name="apply_refund", description="申请退款",
                slots=[SlotSpec(name="order_id", description="订单编号",
                                required=True),
                       SlotSpec(name="reason", description="退款原因")]),
        ])
        return tax

    def test_cross_talk_and_bad_patterns_dropped(self):
        tax = self._tax_with_human()

        def chat(system, user):
            return json.dumps({
                "examples": [
                    "查一下我的订单",          # duplicate of other intent
                    "我要申请退款", "退款", "帮我退掉这个订单",
                    "申请退款，订单号AB123456", "这单退了吧",
                ],
                "keywords": [
                    "查订单",      # other intent's keyword
                    "订单",        # appears in other intent's examples
                    "帮我",        # generic filler
                    "申请退款", "退掉",
                ],
                "slot_patterns": {
                    "order_id": r"([A-Z]{2}\d{6})",     # ok
                    "reason": r"(.+)",                    # not structured
                    "nope": r"(\d+)",                     # unknown slot
                },
            }, ensure_ascii=False)

        report = enrich_taxonomy(tax, chat, intents=["apply_refund"])
        spec = tax.get("apply_refund")
        self.assertNotIn("查一下我的订单", spec.examples)
        self.assertNotIn("查订单", spec.keywords)
        self.assertNotIn("订单", spec.keywords)
        self.assertNotIn("帮我", spec.keywords)
        self.assertIn("申请退款", spec.keywords)
        slots = {s.name: s for s in spec.slots}
        self.assertEqual(slots["order_id"].pattern, r"([A-Z]{2}\d{6})")
        self.assertIsNone(slots["reason"].pattern)
        dropped = " ".join(report.intents[0].dropped)
        self.assertIn("overlaps other intent", dropped)
        self.assertIn("generic filler", dropped)

    def test_illegal_and_match_anything_patterns_dropped(self):
        tax = self._tax_with_human()

        def chat(system, user):
            return json.dumps({
                "examples": ["申请退款AB123456", "退款", "我要退钱",
                             "帮我申请退款", "这单不要了退款"],
                "keywords": ["申请退款", "退款"],
                "slot_patterns": {
                    "order_id": r"([",          # illegal regex
                },
            }, ensure_ascii=False)

        report = enrich_taxonomy(tax, chat, intents=["apply_refund"])
        slot = tax.get("apply_refund").slots[0]
        self.assertIsNone(slot.pattern)
        self.assertTrue(any("slot_pattern:order_id" in d
                            for d in report.intents[0].dropped))

        tax2 = self._tax_with_human()

        def chat2(system, user):
            return json.dumps({
                "examples": ["申请退款AB123456", "退款", "我要退钱",
                             "帮我申请退款", "这单不要了退款"],
                "keywords": ["申请退款", "退款"],
                "slot_patterns": {"order_id": r"(.+)"},  # matches anything
            }, ensure_ascii=False)

        enrich_taxonomy(tax2, chat2, intents=["apply_refund"])
        self.assertIsNone(tax2.get("apply_refund").slots[0].pattern)


class OnlyMissingTest(unittest.TestCase):
    def test_human_enrichment_skipped(self):
        tax = Taxonomy([IntentSpec(
            name="play_music", description="播放音乐",
            examples=["放首歌"], keywords=["放歌"])])
        calls = []

        def chat(system, user):
            calls.append(user)
            return "{}"

        report = enrich_taxonomy(tax, chat)
        self.assertEqual(report.intents[0].status, "skipped")
        self.assertEqual(calls, [])
        self.assertTrue(report.gate_passed)
        self.assertEqual(tax.get("play_music").examples, ["放首歌"])

    def test_partial_fill_only_missing_field(self):
        tax = Taxonomy([IntentSpec(
            name="play_music", description="播放音乐",
            examples=["放首周杰伦的歌", "我想听歌", "来首音乐"])])
        report = enrich_taxonomy(tax, lambda s, u: json.dumps({
            "examples": ["不该被加进来"], "keywords": ["听歌", "放歌"],
            "slot_patterns": {}}, ensure_ascii=False))
        spec = tax.get("play_music")
        self.assertNotIn("不该被加进来", spec.examples)
        self.assertIn("听歌", spec.keywords)
        self.assertEqual(report.intents[0].examples_added, 0)

    def test_force_regenerates(self):
        tax = Taxonomy([IntentSpec(
            name="play_music", description="播放音乐",
            examples=["旧示例说法"], keywords=["旧词"])])
        enrich_taxonomy(tax, lambda s, u: json.dumps({
            "examples": ["放首歌听听", "我想听音乐", "来点音乐吧",
                         "播放一首歌", "放音乐"],
            "keywords": ["放歌", "听音乐"], "slot_patterns": {}},
            ensure_ascii=False), only_missing=False)
        spec = tax.get("play_music")
        self.assertNotIn("旧示例说法", spec.examples)
        self.assertNotIn("旧词", spec.keywords)


class GateTest(unittest.TestCase):
    def _weak_tax(self):
        return Taxonomy([
            IntentSpec(name="alpha", description="甲功能"),
            IntentSpec(name="beta", description="乙功能"),
        ])

    def _weak_chat(self, system, user):
        # Examples share no signal with keywords: LOO must fail.
        if user.startswith("意图: alpha"):
            return json.dumps({
                "examples": ["甲一", "甲二", "甲三", "甲四", "甲五"],
                "keywords": ["不存在词"], "slot_patterns": {}},
                ensure_ascii=False)
        return json.dumps({
            "examples": ["乙一", "乙二", "乙三", "乙四", "乙五"],
            "keywords": ["也不存在"], "slot_patterns": {}},
            ensure_ascii=False)

    def test_gate_fail_weak_coverage_stays_full(self):
        # Gate failure by misses only (no cross-fire): material is
        # weak but harmless, so grading keeps the full fast path
        # instead of the old wholesale disable. The verbatim
        # examples still fire; the useless keyword does not.
        tax = self._weak_tax()
        report = enrich_taxonomy(tax, self._weak_chat)
        self.assertFalse(report.gate_passed)
        for r in report.intents:
            self.assertEqual(r.rule_fast_path_level, "full", r)
            self.assertFalse(r.rule_fast_path_disabled, r)
            self.assertTrue(r.warnings)
        self.assertEqual(tax.get("alpha").rule_fast_path, "full")
        self.assertEqual(Engine(tax).recognize("甲一").intent, "alpha")
        self.assertIsNone(Engine(tax).recognize("今天天气怎么样").intent)

    def test_gate_fail_can_keep_rule(self):
        tax = self._weak_tax()
        report = enrich_taxonomy(
            tax, self._weak_chat, disable_rule_on_gate_fail=False)
        self.assertFalse(report.gate_passed)
        self.assertNotIn("rule_fast_path", tax.get("alpha").metadata)

    def test_chat_failure_and_malformed(self):
        tax = import_tools([INVOICE_TOOL])
        report = enrich_taxonomy(
            tax, lambda s, u: (_ for _ in ()).throw(RuntimeError("down")))
        self.assertEqual(report.intents[0].status, "failed")
        self.assertFalse(report.gate_passed)
        self.assertEqual(tax.get("create_invoice").examples, [])

        report = enrich_taxonomy(tax, lambda s, u: "not json at all")
        self.assertEqual(report.intents[0].status, "failed")
        self.assertFalse(report.gate_passed)


class SyncToolsTest(unittest.TestCase):
    def test_add_remove_keep(self):
        tax = import_tools([INVOICE_TOOL])
        enrich_taxonomy(tax, fake_chat)
        human_examples = list(tax.get("create_invoice").examples)

        calls = []

        def counting_chat(system, user):
            calls.append(user)
            return fake_chat(system, user)

        report = sync_tools(
            tax, [INVOICE_TOOL, INVENTORY_TOOL], counting_chat)
        self.assertEqual(report.added, ["query_inventory"])
        self.assertEqual(report.removed, [])
        self.assertEqual(report.kept, ["create_invoice"])
        # Only the new intent was enriched; kept intent untouched.
        self.assertEqual(len(calls), 1)
        self.assertEqual(tax.get("create_invoice").examples, human_examples)
        self.assertTrue(report.enrich.gate_passed)
        r = Engine(tax).recognize("查一下 SKU123 的库存")
        self.assertEqual(r.intent, "query_inventory")

        report = sync_tools(tax, [INVENTORY_TOOL], counting_chat)
        self.assertEqual(report.removed, ["create_invoice"])
        self.assertNotIn("create_invoice", tax)
        self.assertIsNone(
            Engine(tax).recognize("帮我开张三百块的发票").intent)

    def test_sync_without_chat_warns(self):
        tax = import_tools([INVOICE_TOOL])
        report = sync_tools(tax, [INVOICE_TOOL, INVENTORY_TOOL])
        self.assertEqual(report.added, ["query_inventory"])
        self.assertTrue(any("not enriched" in w for w in report.warnings))
        self.assertEqual(tax.get("query_inventory").examples, [])


class AsyncEnrichTest(unittest.TestCase):
    def test_async_chat_and_sync_offload(self):
        async def run():
            tax = import_tools([INVOICE_TOOL, INVENTORY_TOOL])

            async def achat(system, user):
                return fake_chat(system, user)

            report = await enrich_taxonomy_async(tax, async_chat=achat)
            self.assertTrue(report.gate_passed, report.summary())

            tax2 = import_tools([INVOICE_TOOL])
            report2 = await sync_tools_async(
                tax2, [INVOICE_TOOL, INVENTORY_TOOL], fake_chat)
            self.assertEqual(report2.added, ["query_inventory"])
            self.assertTrue(report2.enrich.gate_passed)

        asyncio.run(run())


class CliTest(unittest.TestCase):
    def test_cli_no_env(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertEqual(
                enrich_main(["--tools", "x.json", "--out", "y.json"]), 1)

    def test_cli_tools_to_taxonomy(self):
        with tempfile.TemporaryDirectory() as d:
            tools_path = Path(d) / "tools.json"
            out_path = Path(d) / "intents.json"
            tools_path.write_text(
                json.dumps([INVOICE_TOOL, INVENTORY_TOOL]),
                encoding="utf-8")
            with mock.patch("intentkit.tools.enrich._env_chat",
                            return_value=fake_chat):
                code = enrich_main(
                    ["--tools", str(tools_path), "--out", str(out_path)])
            self.assertEqual(code, 0)
            tax = Taxonomy.load(out_path)
            self.assertTrue(tax.get("create_invoice").examples)
            r = Engine(tax).recognize("查一下 SKU123 的库存")
            self.assertEqual(r.intent, "query_inventory")


class ColloquialMiningTest(unittest.TestCase):
    """Real phrasing is not fixed: written-form LLM keywords miss
    colloquial examples (the 2026-12-23 import example scored
    play_music 0.20 / control_light 0.50). Greedy mining from the
    examples themselves must recover most of the coverage without
    mining entity fragments."""

    MATERIAL = {
        "play_music": {
            "examples": ["放首歌", "播首歌", "帮我放一下歌吧",
                         "那个，给我来首周杰伦的", "麻烦播一首歌吧",
                         "放点音乐听听", "放一下青花瓷",
                         "来首陈奕迅的歌", "放首周杰仑的歌",
                         "怎么还不放歌啊，快点"],
            "keywords": ["放首歌", "播歌曲", "播放音乐", "放一下歌",
                         "歌曲", "歌手"],
            "slot_patterns": {},
        },
        "control_light": {
            "examples": ["开灯", "关灯", "调亮度",
                         "帮我开一下客厅的灯吧", "卧室灯关掉吧",
                         "那个厨房灯打开一下",
                         "把客厅灯打开，亮度调到70%",
                         "主卧灯开一下，亮度调到50%",
                         "帮我把客厅等打开",
                         "客厅灯还没开吗，快点帮我打开吧"],
            "keywords": ["开灯", "关灯", "调亮度", "控制灯光", "亮度"],
            "slot_patterns": {},
        },
    }

    def test_mining_recovers_colloquial_coverage(self):
        tax = Taxonomy([
            IntentSpec(name="play_music", description="播放音乐歌曲"),
            IntentSpec(name="control_light",
                       description="控制灯光开关和亮度"),
        ])

        def chat(system, user):
            for name, payload in self.MATERIAL.items():
                if user.startswith(f"意图: {name}"):
                    return json.dumps(payload, ensure_ascii=False)
            return "{}"

        report = enrich_taxonomy(tax, chat)
        rates = {r.intent: r.self_check_rate for r in report.intents}
        # Was 0.20 / 0.50 before greedy mining on this material.
        self.assertGreaterEqual(rates["play_music"], 0.7, report.summary())
        self.assertGreaterEqual(rates["control_light"], 0.9,
                                report.summary())
        music_kw = tax.get("play_music").keywords
        self.assertIn("首歌", music_kw)
        self.assertIn("来首", music_kw)
        # Entity fragment from two singer examples is not a keyword.
        self.assertNotIn("周杰", music_kw)
        light_kw = tax.get("control_light").keywords
        self.assertIn("客厅", light_kw)
        self.assertIn("打开", light_kw)
        for r in report.intents:
            self.assertEqual(r.self_check_crossfire, 0, r)


class SystemPromptTest(unittest.TestCase):
    def test_custom_system_prompt_reaches_chat(self):
        seen = []

        def chat(system, user):
            seen.append(system)
            return fake_chat(system, user)

        tax = import_tools([INVOICE_TOOL])
        enrich_taxonomy(tax, chat, system_prompt="自定义生成提示词")
        self.assertEqual(seen, ["自定义生成提示词"])

    def test_default_system_prompt_unchanged(self):
        from intentkit.tools.enrich import SYSTEM_PROMPT
        seen = []

        def chat(system, user):
            seen.append(system)
            return fake_chat(system, user)

        tax = import_tools([INVOICE_TOOL])
        enrich_taxonomy(tax, chat)
        self.assertEqual(seen, [SYSTEM_PROMPT])

    def test_blank_system_prompt_rejected(self):
        tax = import_tools([INVOICE_TOOL])
        with self.assertRaises(ValueError):
            enrich_taxonomy(tax, fake_chat, system_prompt="  ")

    def test_cli_prompt_file(self):
        with tempfile.TemporaryDirectory() as d:
            tools_path = Path(d) / "tools.json"
            out_path = Path(d) / "intents.json"
            prompt_path = Path(d) / "prompt.txt"
            tools_path.write_text(
                json.dumps([INVOICE_TOOL]), encoding="utf-8")
            prompt_path.write_text("文件里的自定义提示词",
                                   encoding="utf-8")
            seen = []

            def chat(system, user):
                seen.append(system)
                return fake_chat(system, user)

            with mock.patch("intentkit.tools.enrich._env_chat",
                            return_value=chat):
                code = enrich_main(
                    ["--tools", str(tools_path), "--out", str(out_path),
                     "--prompt-file", str(prompt_path)])
            self.assertEqual(code, 0)
            self.assertTrue(seen)
            self.assertEqual(set(seen), {"文件里的自定义提示词"})
            # Missing prompt file: usage error, nothing written over.
            with mock.patch("intentkit.tools.enrich._env_chat",
                            return_value=chat):
                code = enrich_main(
                    ["--tools", str(tools_path), "--out", str(out_path),
                     "--prompt-file", str(Path(d) / "missing.txt")])
            self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
