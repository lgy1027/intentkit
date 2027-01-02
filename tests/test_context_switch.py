"""Round-trip the public state exactly as a conversation host would."""

import asyncio
import json
from datetime import datetime

import pytest

from intentkit import Action, Engine, IntentSpec, SlotSpec, Taxonomy


@pytest.fixture
def engine():
    return Engine(
        Taxonomy(
            [
                IntentSpec(
                    "refund",
                    "退款",
                    risk="high",
                    examples=["申请退款"],
                    keywords=["退款"],
                    slots=[SlotSpec("order_id", required=True, pattern=r"(AB\d+)")],
                ),
                IntentSpec(
                    "play",
                    "播放音乐",
                    examples=["播放音乐"],
                    slots=[SlotSpec("song", required=True, free_text=True)],
                ),
                IntentSpec("delete_reminder", "取消提醒", examples=["取消提醒"]),
                IntentSpec("list_reminders", "查询提醒", examples=["查提醒"]),
            ]
        ),
        state_secret="offline-context-test",
        max_clarify_attempts=1,
    )


def test_expired_conversation_does_not_confirm_old_order(engine):
    r = engine.recognize("订单AB123456申请退款")
    assert r.action == Action.CONFIRM
    r = engine.recognize("天气怎么样", state=r.next_state)
    assert r.action == Action.CONFIRM
    r = asyncio.run(
        engine.recognize_async("几点了", state=json.loads(json.dumps(r.next_state)))
    )
    assert (r.intent, r.action, r.next_state) == (None, Action.FALLBACK, {})
    assert engine.recognize("好的", state=r.next_state).action != Action.EXECUTE


def test_correction_resets_confirm_attempts(engine):
    state = {}
    for text in ("订单AB123456申请退款", "天气怎么样", "换成AB987654", "几点了"):
        r = engine.recognize(text, state=state)
        assert r.action == Action.CONFIRM
        state = r.next_state
    r = engine.recognize("确认", state=state)
    assert (r.action, r.slots) == (Action.EXECUTE, {"order_id": "AB987654"})


@pytest.mark.parametrize("reply", ["AB12", "确认AB12", "申请退款AB12"])
def test_new_order_requires_fresh_confirmation(engine, reply):
    first = engine.recognize("订单AB123456申请退款")
    revised = engine.recognize(reply, state=first.next_state)
    assert (revised.action, revised.slots) == (Action.CONFIRM, {"order_id": "AB12"})
    assert revised.next_state["context"]["pending_confirm"]["slots"] == revised.slots
    done = engine.recognize("确认", state=revised.next_state)
    assert (done.action, done.slots) == (Action.EXECUTE, revised.slots)


def test_incidental_order_number_does_not_change_confirmation(engine):
    first = engine.recognize("订单AB123456申请退款")
    other = engine.recognize("AB12的快递到哪了", state=first.next_state)
    assert (other.action, other.slots) == (Action.CONFIRM, first.slots)


@pytest.fixture
def rides():
    spec = IntentSpec(
        "ride",
        "预约用车",
        examples=["预约用车", "后天送机", "明天接机", "预约接机", "预约明天用车"],
        slots=[
            SlotSpec(
                "direction", choices=["接机", "送机"], required=True, inheritable=True
            ),
            SlotSpec("date", type="date", required=True),
            SlotSpec("airport", required=True, free_text=True),
        ],
    )
    return Engine(
        Taxonomy([spec]),
        now_fn=lambda: datetime(2026, 1, 1),
        state_secret="offline-test-key",
    )


@pytest.mark.parametrize(
    "text,direction,date",
    [
        ("明天接机", "接机", "2026-01-02"),
        ("预约接机", "接机", "2026-01-03"),
        ("预约明天用车", "送机", "2026-01-02"),
    ],
)
def test_restatement_then_fill_and_inherit(rides, text, direction, date):
    first = rides.recognize("后天送机")
    assert first.missing_slots == ["airport"]
    revised = asyncio.run(rides.recognize_async(text, state=first.next_state))
    assert revised.slots == {"direction": direction, "date": date}
    assert revised.missing_slots == ["airport"]
    assert revised.slot_sources["direction"]["raw_span"] == direction
    assert revised.slot_sources["date"]["raw_span"] == (
        "明天" if "明天" in text else "后天"
    )
    done = rides.recognize("浦东机场", state=revised.next_state)
    assert done.action == Action.EXECUTE
    assert done.slots == {**revised.slots, "airport": "浦东机场"}
    following = rides.recognize("预约用车", state=done.next_state)
    assert following.slots == {"direction": direction}
    assert following.slot_sources["direction"]["source"] == "inherited"


def test_inherited_value_yields_to_current_request(rides):
    first = rides.recognize("后天送机")
    done = rides.recognize("浦东机场", state=first.next_state)
    following = rides.recognize("预约用车", state=done.next_state)
    assert following.slots == {"direction": "送机"}
    revised = rides.recognize("明天接机", state=following.next_state)
    assert revised.slots == {"direction": "接机", "date": "2026-01-02"}
    assert revised.slot_sources["direction"]["source"] == "rule"


@pytest.mark.parametrize("first", ["订单AB123456申请退款", "播放音乐"])
def test_cancel_request_vs_control(engine, first):
    state = engine.recognize(first).next_state
    assert engine.recognize("取消提醒", state=state).intent == "delete_reminder"
    assert engine.recognize("取消", state=state).next_state == {}


@pytest.mark.parametrize("word", ["谢谢", "再见", "暂停"])
def test_control_like_song_needs_explicit_selection(engine, word):
    r = engine.recognize("播放音乐")
    r = engine.recognize(word, state=r.next_state)
    assert r.action == Action.CLARIFY and not r.slots
    r = engine.recognize("就选" + word, state=r.next_state)
    assert (r.action, r.slots) == (Action.EXECUTE, {"song": word})


@pytest.fixture
def menu():
    engine = Engine(
        Taxonomy(
            [
                IntentSpec("create", "创建提醒", examples=["设提醒"]),
                IntentSpec("list", "查询提醒", examples=["查提醒"]),
                IntentSpec("delete", "取消提醒", examples=["取消提醒"]),
                IntentSpec("ack", "确认告警", examples=["确认告警"]),
            ]
        )
    )
    state = {
        "v": 1,
        "context": {
            "active_intent": "create",
            "clarify_kind": "disambiguation",
            "clarify_options": ["create", "list"],
            "slots": {},
        },
    }
    return engine, state


def test_menu_position(menu):
    engine, state = menu
    assert engine.recognize("第二个", state=state).intent == "list"


@pytest.mark.parametrize("text, expected", [("确认告警", "ack"), ("确认", "create")])
def test_confirmation_prefix_vs_explicit_yes(menu, text, expected):
    engine, state = menu
    del state["context"]["clarify_options"]
    state["context"]["clarify_kind"] = "intent_confirmation"
    assert engine.recognize(text, state=state).intent == expected


@pytest.mark.parametrize("text", ["查提醒", "那个，麻烦你查提醒吧", "取消提醒"])
def test_new_request_during_choice(menu, text):
    engine, state = menu
    baseline = engine.recognize(text)
    r = engine.recognize(text, state=state)
    assert baseline.intent in ("list", "delete")
    assert (r.intent, r.action) == (baseline.intent, baseline.action)


@pytest.mark.parametrize("authority", ["veto", "needs_review"])
def test_switch_preserves_option_authority(menu, authority):
    engine, state = menu
    state["context"]["clarify_option_authorities"] = {"list": authority}
    assert engine.recognize("查提醒").action == Action.EXECUTE
    r = engine.recognize("查提醒", state=state)
    assert r.action == Action.CLARIFY
