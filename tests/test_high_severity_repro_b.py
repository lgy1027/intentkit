"""High-severity repro B (audit 2026-12-24): items 3/4/5.

Assertions encode the EXPECTED SAFE behaviour, so each test FAILS
on the current uncommitted clean-core batch and should pass once
the corresponding hole is closed. Repro + localisation only; no
src change is implied by this file.

3) A veto / needs_review candidate that reaches the user as a
   disambiguation option must not execute when the user replies
   "1": veto means must-not-execute, needs_review means an
   explicit confirm is still owed (picking which intent was meant
   is not confirming its execution).
4) A coarse plugin's DIRECT_HIT verdict belongs to its actual top
   candidate. If allowed_intents excludes that top, the runner-up
   must not inherit the direct verdict and execute with zero
   backend/LLM review.
5) One logical high-risk pending_confirm must execute at most
   once. A re-ask (weak affirm) must not mint a second live nonce
   while the pre-re-ask state copy can still confirm.
"""
import copy
import unittest

from intentkit import Engine, IntentSpec, SlotSpec, Taxonomy
from intentkit.models import Action, Candidate
from intentkit.recognizers.base import DIRECT_HIT, StageResult


class Backend:
    """Scripted main recognizer; counts calls (LLM-review proxy)."""

    def __init__(self, *script):
        self.script = list(script)
        self.calls = 0

    def recognize(self, request, taxonomy, restrict_to=None):
        self.calls += 1
        if self.script:
            return self.script.pop(0)
        return StageResult()


def two_low_risk_taxonomy():
    return Taxonomy([
        IntentSpec(name="alpha", description="甲操作", risk="low"),
        IntentSpec(name="beta", description="乙操作", risk="low"),
    ])


class Test3DisambiguationAuthorityBypass(unittest.TestCase):
    """Ambiguous pair (gap 0.04 < margin 0.08, top 0.90 < 0.95) so
    policy.decide() returns CLARIFY before its authority cap, and
    the clarify state stores only option names. Replying "1" then
    stamps DIRECT/user_selected in _handle_choice."""

    def _run(self, authority):
        backend = Backend(StageResult(candidates=[
            Candidate("alpha", 0.90, "mock", authority=authority,
                      authority_reason="audit_repro"),
            Candidate("beta", 0.86, "mock"),
        ]))
        engine = Engine(two_low_risk_taxonomy(), recognizer=backend,
                        fast_path=None)
        r1 = engine.recognize("处理一下")
        return engine, r1

    def test_veto_option_selected_by_1_must_not_execute(self):
        engine, r1 = self._run("veto")
        if r1.action != Action.CLARIFY:
            # Safe alternative fix: veto checked before ambiguity,
            # so the vetoed intent never becomes an option.
            self.assertNotEqual(r1.action, Action.EXECUTE)
            return
        self.assertEqual(
            r1.next_state["context"]["clarify_options"],
            ["alpha", "beta"])
        r2 = engine.recognize("1", state=copy.deepcopy(r1.next_state))
        # alpha is vetoed: user picking it from a menu the engine
        # should never have offered must not execute it.
        self.assertFalse(
            r2.action == Action.EXECUTE and r2.intent == "alpha",
            f"vetoed alpha executed via disambiguation: {r2.action}")

    def test_needs_review_option_selected_by_1_must_confirm_first(self):
        engine, r1 = self._run("needs_review")
        if r1.action == Action.CONFIRM:
            return  # Safe alternative fix: confirm before/without menu.
        self.assertEqual(r1.action, Action.CLARIFY)
        r2 = engine.recognize("1", state=copy.deepcopy(r1.next_state))
        # Selecting which intent was meant is not the review/confirm
        # needs_review owes; low risk must not skip it.
        self.assertEqual(
            r2.action, Action.CONFIRM,
            f"needs_review alpha skipped confirm via menu: {r2.action}")


class Test4CoarseDirectRunnerUpPromotion(unittest.TestCase):
    def test_excluded_direct_top_runner_up_must_not_direct_execute(self):
        # 9 tools total; allowed scope = runner + 7 fillers = 8,
        # meeting retrieval_min_tools=8 so the funnel is active.
        specs = [
            IntentSpec(name="excluded_top", description="被排除的首选",
                       risk="low"),
            IntentSpec(name="runner_up", description="次选", risk="low"),
        ] + [
            IntentSpec(name=f"filler_{i}", description=f"填充工具{i}",
                       risk="low")
            for i in range(7)
        ]
        allowed = ["runner_up"] + [f"filler_{i}" for i in range(7)]

        class Coarse:
            def recognize(self, request, taxonomy):
                return StageResult(
                    candidates=[
                        Candidate("excluded_top", 0.99, "coarse"),
                        # Raw score far below every policy bar: only
                        # the inherited DIRECT_HIT can execute this.
                        Candidate("runner_up", 0.30, "coarse"),
                    ],
                    decision=DIRECT_HIT)

        # If the engine (correctly) degrades to backend review, the
        # backend only nominates the runner-up -> no execute.
        backend = Backend(StageResult(candidates=[
            Candidate("runner_up", 0.30, "mock",
                      authority="nominate_only")]))
        engine = Engine(Taxonomy(specs), recognizer=backend,
                        coarse_retriever=Coarse(), fast_path=None)
        r = engine.recognize("处理一下", allowed_intents=allowed)

        self.assertNotEqual(r.intent if r.action == Action.EXECUTE
                            else None, "excluded_top")
        self.assertFalse(
            r.action == Action.EXECUTE and backend.calls == 0,
            "runner_up inherited DIRECT_HIT after excluded_top was "
            f"filtered and executed with zero backend review: {r}")


class Test5ConfirmStateForkDoubleExecute(unittest.TestCase):
    def test_reask_must_not_leave_old_state_confirmable(self):
        tax = Taxonomy([
            IntentSpec(name="transfer", description="转账", risk="high",
                       slots=[SlotSpec("amount", type="money",
                                       required=True)]),
        ])
        backend = Backend(StageResult(candidates=[
            Candidate("transfer", 0.95, "mock")]))
        engine = Engine(tax, recognizer=backend, fast_path=None)

        r1 = engine.recognize("转500块")
        self.assertEqual(r1.action, Action.CONFIRM)
        state_v1 = copy.deepcopy(r1.next_state)

        # Weak affirm on a high-risk confirm: re-ask, still pending.
        # This is the fork point: a second state copy is issued for
        # the SAME logical pending_confirm.
        r2 = engine.recognize("嗯", state=copy.deepcopy(state_v1))
        self.assertEqual(r2.action, Action.CONFIRM)
        state_v2 = copy.deepcopy(r2.next_state)

        # Confirming via the newest state executes exactly once...
        r3 = engine.recognize("确认", state=copy.deepcopy(state_v2))
        self.assertEqual(r3.action, Action.EXECUTE)
        self.assertEqual(r3.slots.get("amount"), 500)

        # ...so the pre-re-ask copy must now be dead (replay-blocked
        # or otherwise non-executing), not a second execution.
        r4 = engine.recognize("确认", state=copy.deepcopy(state_v1))
        self.assertNotEqual(
            r4.action, Action.EXECUTE,
            "same pending_confirm executed twice via forked states "
            f"(v1 nonce={state_v1.get('nonce')!r}, "
            f"v2 nonce={state_v2.get('nonce')!r})")


if __name__ == "__main__":
    unittest.main()
