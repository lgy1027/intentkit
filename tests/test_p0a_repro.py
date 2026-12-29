"""P0 first-batch A repro: ReDoS bypass, allowed_intents string,
state nested validation / NaN expiry (audit 2026-12-24 high 1, 6,
medium state). Each case failed before the fix."""
import math
import unittest

from intentkit import Engine, IntentSpec, SlotSpec, Taxonomy
from intentkit.models import Action
from intentkit.patterns import check_pattern
from intentkit.state import SessionState


def taxonomy():
    return Taxonomy([
        IntentSpec(name="refund", description="退款", risk="high",
                   examples=["我要退款"], keywords=["退款"],
                   slots=[SlotSpec(name="order_id", required=True,
                                   pattern=r"([A-Z]{2}\d+)")]),
        IntentSpec(name="query_order", description="查订单", risk="low",
                   examples=["查订单"], keywords=["查订单"]),
        IntentSpec(name="play_music", description="播放音乐", risk="low",
                   examples=["播放音乐"], keywords=["播放音乐"],
                   slots=[SlotSpec(name="song", required=True,
                                   free_text=True)]),
    ])


class TestReDoS(unittest.TestCase):
    def test_overlapping_alternation_quantified_rejected(self):
        for pattern in (
            r"(a|aa)+$", r"(a|ab)+$", r"(aa|a)+$", r"(a|aa){2,}$",
            r"(?:a|aa)+", r"(a|aa)+?", r"x(a|aa)+y", r"((a|aa))+$",
            r"(a+|aa)+$", r"(a|a+)+$", r"(a(b|bb))+$",
        ):
            with self.assertRaises(ValueError, msg=pattern):
                check_pattern(pattern, "test")

    def test_nested_quantifier_bypasses_rejected(self):
        for pattern in (
            r"((a+))+$", r"(a?)+$", r"(a{1,3})+$", r"(a{2,})+$",
            r"(a+)+$", r"([a-z]+)*$", r"(\w+\s?)*$", r"(.*a)+$",
        ):
            with self.assertRaises(ValueError, msg=pattern):
                check_pattern(pattern, "test")

    def test_adjacent_overlapping_repeats_rejected(self):
        for pattern in (r"a*a*b", r".*.*b", r"\w+\w+$"):
            with self.assertRaises(ValueError, msg=pattern):
                check_pattern(pattern, "test")

    def test_rejected_at_taxonomy_load(self):
        with self.assertRaises(ValueError):
            Taxonomy([IntentSpec(name="x", patterns=[r"(a|aa)+$"])])
        with self.assertRaises(ValueError):
            Taxonomy([IntentSpec(
                name="x", slots=[SlotSpec("s", pattern=r"(a|aa)+$")])])

    def test_legitimate_patterns_still_allowed(self):
        for pattern in (
            r"(foo|bar)+", r"(明天|后天)", r"([A-Z]{2}\d+)",
            r"^\d{4}-\d{2}-\d{2}$", r"(a|aa)?", r"(\d{4}-)+",
            r"(?:\d{1,2}月\d{1,2}日|明天|后天)",
            r"([\w.+-]+@[\w-]+\.[\w.]+)",
            r"(放一首|来一首|播放.+的歌)",
            r"\d+\s*\d+", r"调到(\d{1,3})", r"(科技|财经|体育)",
            # Single-char alternation is just a character class.
            r"([ab]|a)+$", r"(\w|a)+$", r"(a|b)+$",
            # Separator-anchored inner repeats cannot slide.
            r"((?:\d{1,3}\.){3}\d{1,3}(?:/\d{1,2})?)",
            r"(\d+-)+", r"([A-Za-z]{1,3}\d{5,})",
            r"((?:明天|今晚)?(?:早上|上午|下午|晚上)?\s*\d{1,2}[:点](?:\d{1,2}分?|半)?)",
        ):
            check_pattern(pattern, "test")  # must not raise


class TestAllowedIntentsString(unittest.TestCase):
    def test_string_whitelist_not_split_into_chars(self):
        engine = Engine(taxonomy())
        r = engine.recognize("我要退款订单AB123", allowed_intents="refund")
        self.assertNotEqual(r.intent, "refund")
        self.assertNotEqual(r.action, Action.EXECUTE)
        self.assertNotEqual(r.action, Action.CONFIRM)

    def test_metadata_string_whitelist_rejected(self):
        engine = Engine(taxonomy())
        r = engine.recognize(
            "我要退款订单AB123",
            metadata={"allowed_intents": "refund"})
        self.assertNotEqual(r.intent, "refund")
        self.assertNotEqual(r.action, Action.CONFIRM)

    def test_non_list_whitelist_fail_closed_no_crash(self):
        engine = Engine(taxonomy())
        for bad in (123, {"refund": True}, b"refund", [123], [None],
                    [["refund"]]):
            r = engine.recognize("我要退款订单AB123", allowed_intents=bad)
            self.assertNotEqual(r.intent, "refund", bad)
            self.assertNotEqual(r.action, Action.CONFIRM, bad)

    def test_list_whitelist_still_works(self):
        engine = Engine(taxonomy())
        r = engine.recognize("我要退款订单AB123",
                             allowed_intents=["refund"])
        self.assertEqual(r.intent, "refund")
        self.assertEqual(r.action, Action.CONFIRM)


def _parse(context, **envelope):
    return SessionState.parse({"v": 1, "context": context, **envelope})


CLARIFY = {"active_intent": "play_music", "clarify_kind": "slot_fill",
           "awaiting_slot": "song", "slots": {}, "missing_slots": ["song"],
           "attempts": 0, "confidence": 0.9, "origin_text": "播放音乐",
           "lineage_id": "abc123"}
PENDING = {"pending_confirm": {
    "confirm_id": "cid", "lineage_id": "abc123", "intent": "refund",
    "slots": {"order_id": "AB123"}, "confidence": 0.9,
    "slot_sources": {"order_id": {"source": "rule", "raw_span": "AB123"}},
    "origin_text": "我要退款", "expires_at": 9999999999.0}}


class TestStateNestedValidation(unittest.TestCase):
    def test_valid_states_parse(self):
        for context in (CLARIFY, PENDING,
                        {"last_intent": "play_music",
                         "inheritable_slots": {"song": "晴天"},
                         "inheritable_ts": 1700000000.0}):
            _state, err = _parse(dict(context))
            self.assertIsNone(err, context)

    def test_envelope_types_and_nan_expiry(self):
        for envelope in ({"exp": math.nan}, {"exp": math.inf},
                         {"exp": -math.inf}, {"exp": "soon"},
                         {"exp": True}, {"ns": 123}, {"nonce": ["x"]},
                         {"schema_hash": {}}, {"snapshot_id": 1.5}):
            _state, err = _parse(dict(CLARIFY), **envelope)
            self.assertIsNotNone(err, envelope)

    def test_numeric_fields_finite_and_in_range(self):
        for patch in ({"attempts": -1}, {"attempts": 1.5},
                      {"attempts": math.nan}, {"attempts": True},
                      {"confidence": math.nan}, {"confidence": math.inf},
                      {"confidence": 2.0}, {"confidence": -0.1},
                      {"inheritable_ts": math.nan},
                      {"inheritable_ts": math.inf},
                      {"inheritable_ts": -1.0}):
            _state, err = _parse({**CLARIFY, **patch})
            self.assertIsNotNone(err, patch)

    def test_nested_slot_values_must_be_scalars(self):
        for context in (
            {**CLARIFY, "slots": {"song": {"x": 1}}},
            {**CLARIFY, "slots": {"song": ["晴天"]}},
            {**CLARIFY, "slots": {"song": math.nan}},
            {**CLARIFY, "slots": {1: "晴天"}},
            {"last_intent": "play_music",
             "inheritable_slots": {"song": ["晴天"]}},
            {"pending_confirm": {**PENDING["pending_confirm"],
                                 "slots": {"order_id": {"x": 1}}}},
            {"pending_confirm": {**PENDING["pending_confirm"],
                                 "expires_at": math.nan}},
            {"pending_confirm": {**PENDING["pending_confirm"],
                                 "expires_at": math.inf}},
            {"pending_confirm": {**PENDING["pending_confirm"],
                                 "confidence": math.nan}},
            {"pending_confirm": {**PENDING["pending_confirm"],
                                 "intent": 123}},
            {"pending_confirm": {}},
            {"pending_confirm": {**PENDING["pending_confirm"],
                                 "evil": "x"}},
        ):
            _state, err = _parse(context)
            self.assertIsNotNone(err, context)

    def test_nested_sources_ledger_authorities(self):
        for context in (
            {**CLARIFY, "slot_sources": {"song": "junk"}},
            {**CLARIFY, "slot_sources": {"song": {"source": 123}}},
            {**CLARIFY, "slot_sources": {"song": {"source": "rule",
                                                  "evil": []}}},
            {**CLARIFY, "slot_sources": {"song": {"source": "relative",
                                                  "base": math.nan}}},
            {**CLARIFY, "slot_ledger": "junk"},
            {**CLARIFY, "slot_ledger": {"intent": "play_music",
                                        "slots": {"song": "junk"}}},
            {**CLARIFY, "slot_ledger": {"intent": 123, "slots": {}}},
            {**CLARIFY, "slot_ledger": {
                "intent": "play_music",
                "slots": {"song": {"value": ["x"], "source": "rule",
                                   "status": "pending"}}}},
            {**CLARIFY, "clarify_option_authorities": {"a": "superuser"}},
            {**CLARIFY, "clarify_option_authorities": ["direct"]},
            {**CLARIFY, "missing_slots": [123]},
            {**CLARIFY, "lineage_id": 123},
            {**CLARIFY, "evil_key": {"nested": []}},
        ):
            _state, err = _parse(context)
            self.assertIsNotNone(err, context)

    def test_nan_expiry_state_never_executes(self):
        engine = Engine(taxonomy())
        for state in (
            {"v": 1, "exp": math.nan, "context": dict(PENDING)},
            {"v": 1, "exp": math.inf, "context": dict(PENDING)},
            {"v": 1, "context": {"pending_confirm": {
                **PENDING["pending_confirm"], "expires_at": math.nan}}},
        ):
            r = engine.recognize("确认", state=state)
            self.assertNotEqual(r.action, Action.EXECUTE, state)
            self.assertEqual(
                r.metadata.get("state_rejected_reason"), "malformed", state)

    def test_negative_attempts_state_reset(self):
        engine = Engine(taxonomy())
        state = {"v": 1, "context": {**CLARIFY, "attempts": -100}}
        r = engine.recognize("晴天", state=state)
        self.assertNotEqual(r.slots.get("song"), "晴天")
        self.assertEqual(r.metadata.get("state_rejected_reason"),
                         "malformed")


if __name__ == "__main__":
    unittest.main()
