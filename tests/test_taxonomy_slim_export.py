"""Slim taxonomy export: only non-default state is written.

Generation bookkeeping (imported_from_tool / enrich_self_check /
enrich_boundary) never lands in exported metadata; self-check
numbers live in the enrich/import report instead.
"""
import json
import unittest

from intentkit.importer import import_tools
from intentkit.models import IntentSpec, SlotSpec
from intentkit.taxonomy import Taxonomy


class SlimExportTest(unittest.TestCase):
    def test_minimal_intent_exports_name_only(self):
        tax = Taxonomy([IntentSpec(name="ping")])
        self.assertEqual(tax.to_dict(),
                         {"intents": [{"name": "ping"}]})

    def test_defaults_omitted_nondefaults_kept(self):
        spec = IntentSpec(
            name="pay", description="付款", examples=["付钱"],
            risk="high", tool="pay.run", rule_fast_path="full",
            slots=[SlotSpec(name="amount", required=True,
                            type="money", minimum=0, default=0,
                            allow_default=True, unit="元"),
                   SlotSpec(name="note")])
        d = Taxonomy([spec]).to_dict()["intents"][0]
        self.assertEqual(d["risk"], "high")
        self.assertEqual(d["rule_fast_path"], "full")
        self.assertNotIn("keywords", d)
        self.assertNotIn("patterns", d)
        self.assertNotIn("display_name", d)
        self.assertNotIn("group", d)
        self.assertNotIn("metadata", d)
        amount, note = d["slots"]
        # 0 is a real bound/default, not "unset".
        self.assertEqual(amount["minimum"], 0)
        self.assertEqual(amount["default"], 0)
        self.assertEqual(amount["type"], "money")
        self.assertEqual(note, {"name": "note"})

    def test_bookkeeping_metadata_dropped_kept_keys_survive(self):
        spec = IntentSpec(name="a", tool="a.run", metadata={
            "imported_from_tool": "a.run",
            "enrich_self_check": {"passed": 9, "total": 10},
            "enrich_boundary": {"neighbors": ["b"]},
            "enriched_by": "llm",
            "import_warnings": ["repaired"],
            "scope": "tenant-1",
            "empty": "",
        })
        d = Taxonomy([spec]).to_dict()["intents"][0]
        self.assertEqual(d["metadata"], {
            "enriched_by": "llm",
            "import_warnings": ["repaired"],
            "scope": "tenant-1",
        })
        # Export does not mutate the in-memory spec.
        self.assertIn("enrich_self_check", spec.metadata)

    def test_roundtrip_equivalent(self):
        tax = Taxonomy([
            IntentSpec(name="pay", description="付款",
                       examples=["付钱"], keywords=["付款"],
                       risk="high", tool="pay.run",
                       rule_fast_path="guarded", group="money",
                       metadata={"enriched_by": "llm"},
                       slots=[SlotSpec(
                           name="amount", required=True,
                           type="money", minimum=0, prompt="多少钱?",
                           inheritable=True)]),
            IntentSpec(name="ping"),
        ], name="demo", version="1")
        restored = Taxonomy.from_dict(
            json.loads(json.dumps(tax.to_dict())))
        self.assertEqual(restored.to_dict(), tax.to_dict())
        pay = restored.get("pay")
        self.assertEqual(pay.risk, "high")
        self.assertEqual(pay.rule_fast_path, "guarded")
        self.assertEqual(pay.slots[0].minimum, 0)
        self.assertTrue(pay.slots[0].inheritable)
        ping = restored.get("ping")
        self.assertEqual(ping.risk, "low")
        self.assertEqual(ping.rule_fast_path, "exact")
        self.assertEqual(ping.examples, [])

    def test_import_export_has_no_bookkeeping(self):
        tax = import_tools([{
            "name": "get_weather",
            "description": "查天气",
            "inputSchema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        }], name="demo")
        d = tax.to_dict()["intents"][0]
        self.assertNotIn("metadata", d)
        self.assertEqual(d["tool"], "get_weather")
        self.assertNotIn("risk", d)  # default low omitted
        self.assertEqual(d["slots"][0]["name"], "city")
        self.assertTrue(d["slots"][0]["required"])
        self.assertNotIn("type", d["slots"][0])


if __name__ == "__main__":
    unittest.main()
