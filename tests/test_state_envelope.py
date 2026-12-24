"""State envelope acceptance (Gemini-finalized 2026-12-14):
HMAC -> namespace -> expiry -> schema_hash -> replay consume."""
import copy
import unittest

from intentkit import Engine, InMemoryReplayGuard, IntentSpec, SlotSpec, Taxonomy
from intentkit.adapters import Dispatcher
from intentkit.models import Action
from intentkit.state import schema_hash


def make_taxonomy():
    return Taxonomy([
        IntentSpec(
            name="apply_refund", description="申请退款", risk="high",
            examples=["申请退款", "我要退款"],
            keywords=["退款"],
            slots=[SlotSpec(name="order_id", required=True,
                            pattern=r"(AB\d+)")],
        ),
        IntentSpec(
            name="play_music", description="播放音乐", risk="low",
            examples=["播放音乐", "放首歌"],
            keywords=["播放音乐", "放首歌"],
            slots=[SlotSpec(name="song", required=True, free_text=True)],
        ),
    ], name="envelope-test")


class Clock:
    def __init__(self, now=1_730_000_000.0):
        self.now = now

    def __call__(self):
        return self.now


class StateEnvelopeTest(unittest.TestCase):
    def engine(self, clock=None, **kw):
        kw.setdefault("state_secret", "test-secret")
        if clock is not None:
            kw["state_now_fn"] = clock
        return Engine(make_taxonomy(), **kw)

    def confirm_state(self, engine):
        r = engine.recognize("订单AB123456申请退款")
        self.assertEqual(r.action, Action.CONFIRM, r)
        for key in ("v", "ns", "schema_hash", "exp", "nonce", "_sig"):
            self.assertIn(key, r.next_state)
        self.assertEqual(r.next_state["ns"], engine.namespace)
        return r.next_state

    def test_tamper_rejected(self):
        engine = self.engine()
        state = self.confirm_state(engine)
        forged = copy.deepcopy(state)
        forged["context"]["pending_confirm"]["slots"]["order_id"] = "AB999999"
        r = engine.recognize("确认", state=forged)
        self.assertNotEqual(r.action, Action.EXECUTE)
        self.assertEqual(
            r.metadata.get("state_rejected_reason"), "signature_invalid")
        # Untouched state still confirms.
        r2 = engine.recognize("确认", state=state)
        self.assertEqual(r2.action, Action.EXECUTE)

    def test_ttl_expiry_smooth_reset(self):
        clock = Clock()
        engine = self.engine(clock=clock)
        state = self.confirm_state(engine)
        # pending_confirm TTL is the short one (300s default).
        self.assertAlmostEqual(state["exp"] - clock.now, 300.0)
        clock.now += 301
        r = engine.recognize("确认", state=state)
        self.assertNotEqual(r.action, Action.EXECUTE)
        self.assertEqual(r.metadata.get("state_reset_reason"), "expired")

    def test_schema_drift_smooth_reset_examples_do_not_drift(self):
        clock = Clock()
        tax = make_taxonomy()
        engine = Engine(tax, state_secret="s", state_now_fn=clock)
        state = self.confirm_state(engine)
        # Appending examples (log-feedback reload) must not reset
        # sessions: registry_version moves, schema_hash does not.
        # (v0.4: mutating the taxonomy object no longer goes live;
        # reload publishes a new snapshot.)
        engine.reload(feedback_examples={"apply_refund": ["退钱吧"]})
        r = engine.recognize("确认", state=state)
        self.assertEqual(r.action, Action.EXECUTE)

    def test_signed_state_missing_nonce_blocked_on_high_risk_confirm(self):
        clock = Clock()
        engine = self.engine(clock=clock)
        state = dict(self.confirm_state(engine))
        state.pop("nonce", None)
        resigned = engine._state_codec.sign({k: v for k, v in state.items() if k != "_sig"})
        r = engine.recognize("确认", state=resigned)
        self.assertEqual(r.action, Action.FALLBACK)
        self.assertTrue(r.metadata.get("replay_blocked"))
        # Structural change (slot contract) drifts -> smooth reset.
        state2 = self.confirm_state(engine)
        changed = make_taxonomy()
        changed.get("apply_refund").slots.append(
            SlotSpec(name="reason", required=True))
        engine.reload(taxonomy=changed)
        r2 = engine.recognize("确认", state=state2)
        self.assertNotEqual(r2.action, Action.EXECUTE)
        self.assertEqual(
            r2.metadata.get("state_reset_reason"), "schema_drift")

    def test_cross_namespace_rejected(self):
        clock = Clock()
        engine_a = self.engine(clock=clock, namespace="tenant-a")
        engine_b = self.engine(clock=clock, namespace="tenant-b")
        state = self.confirm_state(engine_a)
        self.assertEqual(state["ns"], "tenant-a")
        r = engine_b.recognize("确认", state=state)
        self.assertNotEqual(r.action, Action.EXECUTE)
        self.assertEqual(
            r.metadata.get("state_rejected_reason"),
            "namespace_mismatch")
        r2 = engine_a.recognize("确认", state=state)
        self.assertEqual(r2.action, Action.EXECUTE)

    def test_high_risk_and_low_risk_clarify_replay_blocked(self):
        clock = Clock()
        engine = self.engine(clock=clock)
        state = self.confirm_state(engine)
        r1 = engine.recognize("确认", state=state)
        self.assertEqual(r1.action, Action.EXECUTE)
        # Same captured state replayed: refused, explicitly flagged.
        r2 = engine.recognize("确认", state=state)
        self.assertEqual(r2.action, Action.FALLBACK)
        self.assertTrue(r2.metadata.get("replay_blocked"))
        self.assertEqual(r2.next_state, {})
        calls = []
        dispatcher = Dispatcher({"apply_refund": lambda r, _: calls.append(r.slots)},
                                fallback=lambda r, _: "blocked")
        dispatcher.dispatch_all(r1)
        self.assertEqual(dispatcher.dispatch(r2), "blocked")
        [(sub, outcome)] = dispatcher.dispatch_all(r2)
        self.assertEqual((sub.action, sub.intent, sub.slots), (Action.FALLBACK, None, {}))
        self.assertEqual(outcome, "blocked")
        self.assertEqual(calls, [{"order_id": "AB123456"}])
        # Low-risk clarify flow (高3): clarify->execute consumes
        # the lineage, so a forked copy of the clarify state
        # cannot execute a second time either.
        low = engine.recognize("播放音乐")
        self.assertEqual(low.action, Action.CLARIFY)
        a = engine.recognize("晴天", state=low.next_state)
        b = engine.recognize("晴天", state=low.next_state)
        self.assertEqual(a.action, Action.EXECUTE)
        self.assertEqual(b.action, Action.FALLBACK)
        self.assertTrue(b.metadata.get("replay_blocked"))

    def test_unrelated_turn_does_not_consume_nonce(self):
        clock = Clock()
        engine = self.engine(clock=clock)
        state = self.confirm_state(engine)
        # Unrelated low-risk command while confirm is pending: the
        # nonce must not be consumed early.
        other = engine.recognize("播放音乐晴天", state=state)
        self.assertNotEqual(other.intent, "apply_refund")
        r = engine.recognize("确认", state=state)
        self.assertEqual(r.action, Action.EXECUTE)

    def test_signed_state_missing_nonce_blocked_again(self):
        clock = Clock()
        engine = self.engine(clock=clock)
        state = dict(self.confirm_state(engine))
        state.pop("nonce", None)
        resigned = engine._state_codec.sign({k: v for k, v in state.items() if k != "_sig"})
        r = engine.recognize("确认", state=resigned)
        self.assertEqual(r.action, Action.FALLBACK)
        self.assertTrue(r.metadata.get("replay_blocked"))

    def test_guard_injectable_and_disable_degrades_to_ttl(self):
        clock = Clock()
        guard = InMemoryReplayGuard(now_fn=clock)
        engine = self.engine(clock=clock, replay_guard=guard)
        state = self.confirm_state(engine)
        self.assertEqual(
            engine.recognize("确认", state=state).action, Action.EXECUTE)
        self.assertEqual(
            engine.recognize("确认", state=state).action, Action.FALLBACK)
        # replay_guard=None: documented TTL-only degradation.
        engine2 = self.engine(clock=clock, replay_guard=None)
        state2 = self.confirm_state(engine2)
        self.assertEqual(
            engine2.recognize("确认", state=state2).action, Action.EXECUTE)
        self.assertEqual(
            engine2.recognize("确认", state=state2).action, Action.EXECUTE)

    def test_schema_hash_structure_only(self):
        tax = make_taxonomy()
        before = schema_hash(tax)
        tax.get("play_music").examples.append("来点音乐")
        tax.get("play_music").keywords.append("来点音乐")
        self.assertEqual(schema_hash(tax), before)
        tax.get("play_music").risk = "high"
        self.assertNotEqual(schema_hash(tax), before)


if __name__ == "__main__":
    unittest.main()
