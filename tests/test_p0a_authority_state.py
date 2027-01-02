"""P0-A control plane + 3+1 state skeleton contract tests.

Authority caps, weak-affirm grading, relative quantity against the
slot ledger, transition invariants (origin_text written once,
pending_confirm absolute expiry), schema_hash contract coverage,
and sync/async parity on the same scenarios.
"""
import asyncio
import unittest

from intentkit import Engine, IntentSpec, SlotSpec, Taxonomy
from intentkit.models import Action, Candidate
from intentkit.recognizers.base import DIRECT_HIT, GRAY_ZONE, StageResult
from intentkit.state import schema_hash


def book_taxonomy():
    return Taxonomy([
        IntentSpec(
            name="book_table", description="订桌", risk="low",
            examples=["订桌"], keywords=["订桌"],
            slots=[SlotSpec("party_size", type="integer", required=True,
                            unit="个人")]),
        IntentSpec(
            name="transfer", description="转账", risk="high",
            examples=["转账"], keywords=["转账"],
            slots=[SlotSpec("amount", type="money", required=True)]),
    ])


class Backend:
    def __init__(self, *script):
        self.script = list(script)

    def recognize(self, request, taxonomy, restrict_to=None):
        item = self.script.pop(0) if self.script else StageResult()
        if isinstance(item, Exception):
            raise item
        return item

    async def recognize_async(self, request, taxonomy, restrict_to=None):
        return self.recognize(request, taxonomy, restrict_to)


def stage(intent, conf=0.95, **kw):
    return StageResult(candidates=[Candidate(intent, conf, "mock", **kw)])


class TestAuthorityCaps(unittest.TestCase):
    def test_explicit_nominate_only_never_executes(self):
        # Host-installed recognizer, but it explicitly nominates:
        # the engine must not upgrade it.
        engine = Engine(book_taxonomy(), recognizer=Backend(
            stage("book_table", authority="nominate_only",
                  authority_reason="uncalibrated")))
        # No-slot tool: coarse direct_hit still executes zero-LLM.
        r = engine.recognize("订桌3个人")
        self.assertEqual(r.action, Action.CLARIFY)
        self.assertEqual(r.candidates[0].authority, "nominate_only")

    def test_veto_never_executes(self):
        engine = Engine(book_taxonomy(), recognizer=Backend(
            stage("book_table", 0.99, authority="veto",
                  authority_reason="hard_negative")))
        r = engine.recognize("订桌3个人")
        self.assertEqual(r.action, Action.FALLBACK)

    def test_needs_review_confirms_first(self):
        engine = Engine(book_taxonomy(), recognizer=Backend(
            stage("book_table", authority="needs_review")))
        r = engine.recognize("订桌3个人")
        self.assertEqual(r.action, Action.CONFIRM)

    def test_unspecified_host_recognizer_granted_direct(self):
        engine = Engine(book_taxonomy(), recognizer=Backend(
            stage("book_table")))
        r = engine.recognize("订桌3个人")
        self.assertEqual(r.action, Action.EXECUTE)
        self.assertEqual(r.candidates[0].authority, "direct")
        self.assertEqual(r.candidates[0].authority_reason, "host_recognizer")

    def test_backend_failure_downgrades_authority(self):
        class Coarse:
            def recognize(self, request, taxonomy):
                return StageResult(
                    candidates=[Candidate("book_table", 0.9, "coarse",
                                          authority="direct")],
                    decision=GRAY_ZONE)

        engine = Engine(book_taxonomy(), coarse_retriever=Coarse(),
                        recognizer=Backend(RuntimeError("down")))
        r = engine.recognize("订桌3个人")
        self.assertEqual(r.action, Action.CLARIFY)
        self.assertEqual(r.candidates[0].authority, "nominate_only")
        self.assertEqual(r.candidates[0].authority_reason,
                         "backend_failure_cap")

    def test_coarse_direct_hit_stamps_direct(self):
        class Coarse:
            def recognize(self, request, taxonomy):
                return StageResult(
                    candidates=[Candidate("t0", 0.3, "coarse")],
                    decision=DIRECT_HIT)

        tax = Taxonomy(book_taxonomy().all() + [
            IntentSpec(name=f"t{i}", description=f"工具{i}")
            for i in range(8)])
        engine = Engine(tax, coarse_retriever=Coarse(),
                        recognizer=Backend(RuntimeError("must not run")))
        r = engine.recognize("订桌3个人")
        self.assertEqual(r.action, Action.EXECUTE)
        self.assertEqual(r.candidates[0].authority_reason,
                         "coarse_direct_hit")


class TestWeakAffirm(unittest.TestCase):
    def _pending_transfer(self):
        engine = Engine(book_taxonomy(),
                        recognizer=Backend(stage("transfer")))
        r = engine.recognize("转500块")
        self.assertEqual(r.action, Action.CONFIRM)
        return engine, r

    def test_weak_affirm_reasks_and_keeps_pending(self):
        engine, r1 = self._pending_transfer()
        pending1 = r1.next_state["context"]["pending_confirm"]
        r2 = engine.recognize("嗯", state=r1.next_state)
        self.assertEqual(r2.action, Action.CONFIRM)
        pending2 = r2.next_state["context"]["pending_confirm"]
        # Absolute expiry does not slide on re-ask; origin kept.
        self.assertEqual(pending2["expires_at"], pending1["expires_at"])
        self.assertEqual(pending2["origin_text"], "转500块")
        r3 = engine.recognize("确认", state=r2.next_state)
        self.assertEqual(r3.action, Action.EXECUTE)

    def test_weak_affirm_accepted_low_risk(self):
        engine = Engine(book_taxonomy(), recognizer=Backend(
            stage("book_table", authority="nominate_only")))
        r1 = engine.recognize("订桌3个人")
        self.assertEqual(r1.action, Action.CLARIFY)
        r2 = engine.recognize("嗯", state=r1.next_state)
        self.assertEqual(r2.action, Action.EXECUTE)
        self.assertEqual(r2.slots["party_size"], 3)

    def test_expired_confirm_never_executes(self):
        engine, r1 = self._pending_transfer()
        state = {"v": 1, "context": {"pending_confirm": {
            "intent": "transfer", "slots": {"amount": 500},
            "confidence": 0.95, "expires_at": 1.0}}}
        r = engine.recognize("确认", state=state)
        self.assertEqual(r.action, Action.FALLBACK)
        self.assertEqual(r.metadata.get("confirm_expired"), "transfer")


class TestRelativeAndLedger(unittest.TestCase):
    def test_relative_resolves_against_ledger(self):
        engine = Engine(book_taxonomy(), recognizer=Backend(
            stage("book_table"), stage("book_table")))
        r1 = engine.recognize("订桌3个人")
        self.assertEqual((r1.action, r1.slots["party_size"]),
                         (Action.EXECUTE, 3))
        ledger = r1.next_state["context"]["slot_ledger"]
        self.assertEqual(ledger["intent"], "book_table")
        entry = ledger["slots"]["party_size"]
        self.assertEqual(entry["value"], 3)
        self.assertEqual(entry["status"], "filled")
        self.assertTrue(entry["evidence"])

        r2 = engine.recognize("再加两个人", state=r1.next_state)
        self.assertEqual(r2.action, Action.EXECUTE)
        self.assertEqual(r2.slots["party_size"], 5)
        src = r2.slot_sources["party_size"]
        self.assertEqual(src["source"], "relative")
        self.assertEqual((src["base"], src["delta"], src["resolved"]),
                         (3, 2.0, 5))
        entry2 = r2.next_state["context"]["slot_ledger"]["slots"]["party_size"]
        self.assertEqual((entry2["base"], entry2["resolved"]), (3, 5))

    def test_relative_without_baseline_clarifies(self):
        engine = Engine(book_taxonomy(),
                        recognizer=Backend(stage("book_table")))
        r = engine.recognize("再加两个人")
        self.assertEqual(r.action, Action.CLARIFY)
        self.assertNotIn("party_size", r.slots)
        self.assertIn("party_size", r.missing_slots)

    def test_origin_text_written_once(self):
        tax = Taxonomy([IntentSpec(
            name="book_room", description="订包间", keywords=["包间"],
            slots=[SlotSpec("party_size", type="integer", required=True,
                            unit="个人"),
                   SlotSpec("duration_hours", type="integer",
                            required=True, unit="小时")])])
        engine = Engine(tax, recognizer=Backend(stage("book_room")))
        r1 = engine.recognize("订包间")
        self.assertEqual(r1.action, Action.CLARIFY)
        r2 = engine.recognize("8个人", state=r1.next_state)
        self.assertEqual(r2.action, Action.CLARIFY)
        self.assertEqual(r2.next_state["context"]["origin_text"], "订包间")


class TestSchemaHashContract(unittest.TestCase):
    def _tax(self, **slot_kw):
        spec_kw = slot_kw.pop("spec_kw", {})
        return Taxonomy([IntentSpec(
            name="a", description="甲", slots=[
                SlotSpec("s", type="string", **slot_kw)], **spec_kw)])

    def test_contract_fields_move_hash(self):
        base = schema_hash(self._tax())
        self.assertNotEqual(base, schema_hash(self._tax(spec_kw={"tool": "x.y"})))
        self.assertNotEqual(base, schema_hash(self._tax(pattern=r"(\d+)")))
        self.assertNotEqual(base, schema_hash(
            self._tax(default="d", allow_default=True)))

    def test_aliases_move_hash_examples_do_not(self):
        def tax(examples, aliases):
            return Taxonomy([IntentSpec(
                name="a", description="甲", examples=examples, slots=[
                    SlotSpec("s", type="enum", choices=["eco"],
                             choice_aliases=aliases)])])

        self.assertNotEqual(schema_hash(tax([], {})),
                            schema_hash(tax([], {"eco": ["经济舱"]})))
        self.assertEqual(schema_hash(tax([], {})),
                         schema_hash(tax(["新例句"], {})))


class TestSyncAsyncParity(unittest.TestCase):
    def test_same_scenarios_same_outcome(self):
        async def run_async():
            engine = Engine(book_taxonomy(), recognizer=Backend(
                stage("book_table"), stage("book_table"),
                stage("transfer")))
            out, state = [], None
            for text in ("订桌3个人", "再加两个人", "转500块"):
                r = await engine.recognize_async(text, state=state)
                out.append((r.intent, r.action, dict(r.slots),
                            r.next_state.get("context", {})))
                state = r.next_state
            return out

        engine = Engine(book_taxonomy(), recognizer=Backend(
            stage("book_table"), stage("book_table"), stage("transfer")))
        sync_out, state = [], None
        for text in ("订桌3个人", "再加两个人", "转500块"):
            r = engine.recognize(text, state=state)
            sync_out.append((r.intent, r.action, dict(r.slots),
                             r.next_state.get("context", {})))
            state = r.next_state
        # pending_confirm expires_at is wall-clock; compare the rest.
        def scrub(rows):
            rows = [(i, a, s, {k: v for k, v in ctx.items()})
                    for i, a, s, ctx in rows]
            for _i, _a, _s, ctx in rows:
                pc = ctx.get("pending_confirm")
                if isinstance(pc, dict):
                    pc.pop("expires_at", None)
                    pc.pop("confirm_id", None)
                    pc.pop("lineage_id", None)
            return rows

        self.assertEqual(scrub(sync_out), scrub(asyncio.run(run_async())))


if __name__ == "__main__":
    unittest.main()
