"""Ordered, non-executable proposals and explicit, evidence-backed references."""

import asyncio
import json
from datetime import datetime, timedelta

import pytest

from intentkit import (
    AUTHORITY_NOMINATE_ONLY,
    AUTHORITY_VETO,
    Action,
    Candidate,
    Engine,
    IntentSpec,
    LLMRecognizer,
    SlotSpec,
    StageResult,
    Taxonomy,
)
from intentkit.adapters import Dispatcher, make_triage_node
from intentkit.recognizers.base import DIRECT_HIT, GRAY_ZONE
from intentkit.recognizers.plugins.cascade import CascadeRecognizer, Stage


def catalog():
    return Taxonomy(
        [
            IntentSpec(
                name="weather",
                description="查天气",
                slots=[
                    SlotSpec("city", required=True, inheritable=True),
                    SlotSpec("day", type="date"),
                ],
            ),
            IntentSpec(
                name="hotel",
                description="查酒店",
                slots=[SlotSpec("destination", required=True, inheritable=True)],
            ),
            IntentSpec(
                name="flight",
                description="购买机票",
                risk="high",
                slots=[
                    SlotSpec("destination", required=True, inheritable=True),
                    SlotSpec("origin", required=True),
                ],
            ),
            IntentSpec(
                name="refund",
                description="申请退款",
                risk="high",
                slots=[SlotSpec("order_id", required=True, pattern=r"^AB\d{3}$")],
            ),
            IntentSpec(
                name="latest",
                description="最近订单",
                examples=["最近订单"],
                rule_fast_path="full",
            ),
        ]
    )


def item(name, text, **slots):
    return dict(intent=name, text=text, confidence=0.94, slots=slots)


def ref(path, word="那里"):
    return {"destination": {"from": path, "raw": word}}


def backend(*outputs):
    calls = []

    def chat(system, user):
        calls.append((system, user))
        return json.dumps(outputs[(len(calls) - 1) % len(outputs)], ensure_ascii=False)

    return LLMRecognizer(chat), calls


def engine(*outputs, **kw):
    model, calls = backend(*outputs)
    return Engine(catalog(), recognizer=model, escalate_multi=True, **kw), calls


def query(e, text, async_mode=False, **kw):
    if async_mode:
        return asyncio.run(e.recognize_async(text, **kw))
    return e.recognize(text, **kw)


@pytest.mark.parametrize("async_mode", [False, True])
def test_shared_city_and_independent_dates(async_mode):
    a = item(
        "weather",
        "查北京明天的天气",
        city="北京",
        day={"raw": "明天", "value": "2026-12-27"},
    )
    b = item("hotel", "再看那里的酒店")
    b["refs"] = ref("1.city")
    e, calls = engine(
        dict(multi=True, intents=[a, b]),
        max_llm_calls=1,
        now_fn=lambda: datetime(2026, 12, 25),
    )
    r = query(e, a["text"] + "，" + b["text"], async_mode)
    assert len(calls) == r.metadata["llm_calls"] == 1
    assert '"multi": true' in calls[0][0] and "refs" in calls[0][0]
    assert (
        r.action == Action.ESCALATE
        and r.intent is None
        and not r.slots
        and not r.next_state
    )
    assert [p.intent for p in r.intents] == ["weather", "hotel"]
    assert [p.action for p in r.intents] == [Action.ESCALATE] * 2
    assert r.intents[0].slots == {"city": "北京", "day": "2026-12-26"}
    assert r.intents[1].slots == {"destination": "北京"}
    assert r.intents[1].slot_sources["destination"] == dict(
        source="reference", ref="1.city", raw_span="那里"
    )
    assert {c.intent for c in r.candidates} == {"weather", "hotel"}
    assert all(
        c.authority == AUTHORITY_NOMINATE_ONLY and not c.slots for c in r.candidates
    )
    assert json.loads(json.dumps(r.to_dict()))["intents"][1]["slots"] == {
        "destination": "北京"
    }


def test_repeated_tool_and_local_evidence_only():
    parts = [
        item("weather", "查北京天气", city="北京"),
        item("weather", "再查深圳天气", city="北京"),
        item("hotel", "订深圳的酒店", destination="深圳"),
    ]
    e, calls = engine({"intents": parts})
    r = e.recognize("，".join(p["text"] for p in parts))
    assert len(calls) == 1 and [p.id for p in r.intents] == ["1", "2", "3"]
    assert r.intents[1].slots == {} and r.intents[1].missing_slots == ["city"]
    assert r.intents[1].action == Action.CLARIFY
    assert r.intents[2].slots == {"destination": "深圳"}


@pytest.mark.parametrize("async_mode", [False, True])
def test_cross_turn_uses_existing_envelope_and_preserves_ref_through_fill(async_mode):
    first = item("weather", "北京天气", city="北京")
    second = dict(item("flight", "订去那里的机票"), refs=ref("previous.city"))
    e, calls = engine(first, second, state_secret="test-only-local-signature-key")
    start = query(e, first["text"], async_mode)
    r = query(e, second["text"], async_mode, state=start.next_state)
    assert "previous.city" in calls[-1][1] and "北京" not in calls[-1][1]
    assert r.action == Action.CLARIFY and r.missing_slots == ["origin"]
    assert r.slots == {"destination": "北京"} and len(calls) == 2
    assert (
        r.next_state["context"]["slot_sources"]["destination"]["ref"] == "previous.city"
    )
    e.recognizer, _ = backend({"slots": {"origin": "杭州"}})
    done = query(e, "从杭州走", async_mode, state=r.next_state)
    assert done.action == Action.CONFIRM and done.slots == {
        "destination": "北京",
        "origin": "杭州",
    }
    assert "杭州" in done.clarify_question and "北京" in done.clarify_question


@pytest.mark.parametrize(
    "mode",
    [
        "disabled",
        "expired",
        "disallowed",
        "target_off",
        "bad_ref",
        "no_quote",
        "tampered",
    ],
)
def test_no_unverified_cross_turn_binding(mode):
    now = [datetime(2026, 12, 25)]
    first = item("weather", "北京天气", city="北京")
    reply = dict(item("hotel", "找那里的酒店"), refs=ref("previous.city"))
    if mode == "bad_ref":
        reply["refs"] = ref("previous.other")
    if mode == "no_quote":
        reply["refs"] = ref("previous.city", "该地")
    tax = catalog()
    if mode == "target_off":
        tax.get("hotel").slots[0].inheritable = False
    model, calls = backend(first, reply)
    e = Engine(
        tax,
        recognizer=model,
        escalate_multi=mode != "disabled",
        now_fn=lambda: now[0],
        state_secret="test-local-secret-key",
    )
    state = e.recognize(first["text"]).next_state
    if mode == "expired":
        now[0] += timedelta(seconds=301)
    if mode == "tampered":
        state["context"]["inheritable_slots"]["city"] = "天津"
    r = e.recognize(
        reply["text"],
        state=state,
        allowed_intents=["hotel"] if mode == "disallowed" else None,
    )
    assert r.action == Action.CLARIFY and r.slots == {}
    if mode in ("expired", "disallowed", "tampered", "disabled"):
        assert "previous.city" not in calls[-1][1]


def test_dependency_is_not_an_order_id_and_planner_called_once():
    a = item("latest", "最近订单")
    b = item("refund", "把它退掉", order_id="AB123")
    b["refs"] = {"order_id": {"from": "1.order_id", "raw": "它"}}
    c = item("refund", "再退AB456", order_id="AB456")
    c["action"] = "execute"
    text = "最近订单，把它退掉，再退AB456"
    e, calls = engine({"multi": True, "intents": [a, b, c]})
    result = e.recognize(text)
    assert len(calls) == 1
    assert result.intents[1].action == Action.CLARIFY and not result.intents[1].slots
    assert (
        result.intents[2].action == Action.CONFIRM
        and "AB456" in result.intents[2].clarify_question
    )
    ran = []
    dispatcher = Dispatcher(
        handlers={"refund": lambda *_: pytest.fail("executed")},
        escalate=lambda r, _: ran.append(r),
    )
    dispatcher.dispatch_all(result)
    assert len(ran) == 1 and ran[0].intents == result.intents
    ran[0].intents[2].slots.clear()
    assert result.intents[2].slots == {"order_id": "AB456"}
    graph = make_triage_node(e)({"text": text})
    assert graph["intent_action"] == "escalate" and len(graph["intents"]) == 3


def test_plugin_boundaries_and_stable_reference_positions():
    class Coarse:
        name = "retriever"

        def recognize(self, request, taxonomy):
            return StageResult(
                [
                    Candidate("latest", 0.99),
                    Candidate("weather", 0.8),
                    Candidate("hotel", 0.7),
                    Candidate("refund", 0.6, authority=AUTHORITY_VETO),
                ],
                decision=DIRECT_HIT,
            )

    class Extractor:
        name = "custom"

        def recognize(self, request, taxonomy):
            assert request.metadata["_escalate_multi"]
            return StageResult(
                intents=[
                    item("refund", "退AB456", order_id="AB456"),
                    item("weather", "查北京天气", city="北京"),
                    dict(item("hotel", "订那里酒店"), refs=ref("2.city")),
                    item("flight", "订机票"),
                    item("latest", "伪造"),
                ]
            )

    cascade = CascadeRecognizer([Stage(Extractor())])
    e = Engine(
        catalog(),
        recognizer=cascade,
        coarse_retriever=Coarse(),
        retrieval_min_tools=1,
        escalate_multi=True,
    )
    r = e.recognize("退AB456，查北京天气，订那里酒店，订机票")
    assert [(p.id, p.intent) for p in r.intents] == [("2", "weather"), ("3", "hotel")]
    assert r.intents[1].slots == {"destination": "北京"}
    assert not {"flight", "refund"} & {c.intent for c in r.candidates}


def test_one_pass_no_accidental_local_execution_or_tail_expansion():
    class Coarse:
        name = "retriever"

        def recognize(self, request, taxonomy):
            return StageResult(
                [Candidate("latest", 0.95)],
                decision=GRAY_ZONE,
                answers={
                    "expand": {
                        "tail": [{"intent": "hotel", "score": 1}],
                        "min_score": 0.5,
                    }
                },
            )

    e, calls = engine(
        {
            "intent": "none_of_above",
            "multi": True,
            "intents": [item("latest", "最近订单")],
        },
        coarse_retriever=Coarse(),
        retrieval_min_tools=1,
    )
    r = e.recognize("最近订单")
    assert len(calls) == 1 and r.action == Action.ESCALATE and len(r.intents) == 1


def test_invalid_segments_and_forward_references_fail_closed():
    e, _ = engine(
        {
            "intents": [
                None,
                dict(item("hotel", "找那里酒店"), refs=ref("3.city")),
                item("weather", "查北京天气", city="北京"),
                item("weather", "北京天气", city="北京"),
                item("hotel", "找上海酒店", destination="上海"),
                {"intent": [], "text": 1},
            ]
        }
    )
    r = e.recognize("找那里酒店，查北京天气")
    assert r.action == Action.ESCALATE
    assert [p.id for p in r.intents] == ["2", "3"]
    assert not r.intents[0].slots


def test_native_async_one_call_repeated_id_and_no_overwrite():
    calls = []

    async def chat(system, user):
        calls.append(user)
        return json.dumps(
            {
                "multi": True,
                "intents": [
                    item("weather", "查广州天气", city="广州"),
                    dict(
                        item("hotel", "那里不住，订上海酒店", destination="上海"),
                        refs=ref("1.city"),
                    ),
                    item("refund", "退AB123", order_id="AB123"),
                ],
            },
            ensure_ascii=False,
        )

    engine = Engine(
        catalog(), recognizer=LLMRecognizer(async_chat=chat), escalate_multi=True
    )
    r = asyncio.run(
        engine.recognize_async("查广州天气，那里不住，订上海酒店，退AB1234")
    )
    assert len(calls) == 1 and r.action == Action.ESCALATE
    assert [(p.intent, p.slots) for p in r.intents] == [
        ("weather", {"city": "广州"}),
        ("hotel", {"destination": "上海"}),
    ]


def test_cross_turn_reference_rechecks_destination_and_drops_pronoun():
    first = item("weather", "北京天气", city="北京")
    reply = dict(
        item("hotel", "查那里的酒店", destination="那里"), refs=ref("previous.city")
    )
    tax = catalog()
    tax.get("hotel").slots[0].min_length = 3
    model, _ = backend(first, reply)
    e = Engine(tax, recognizer=model, escalate_multi=True)
    prev = e.recognize(first["text"])
    result = e.recognize(reply["text"], state=prev.next_state)
    assert result.action == Action.CLARIFY and not result.slots


def test_cross_intent_reference_cannot_use_disallowed_source_or_unknown_tool():
    a = item("weather", "北京天气", city="北京")
    b = dict(item("hotel", "查那里的酒店", destination="那里"), refs=ref("1.city"))
    e, _ = engine({"intents": [a, b, item("made_up", "帮我订票")]})
    result = e.recognize("北京天气，查那里的酒店，帮我订票", allowed_intents=["hotel"])
    assert result.action == Action.ESCALATE
    assert [(p.intent, p.slots, p.missing_slots) for p in result.intents] == [
        ("hotel", {}, ["destination"])
    ]
    assert [c.intent for c in result.candidates] == ["hotel"]


def test_legacy_multi_flag_and_feature_off():
    compound = {"multi": True, "intent": "latest", "confidence": 0.98, "slots": {}}
    e, _ = engine(compound)
    result = e.recognize("最近订单，帮忙处理一下")
    assert result.action == Action.ESCALATE and result.intents == []
    model, calls = backend(dict(compound, intents=[item("latest", "最近订单")]))
    r = Engine(catalog(), recognizer=model, fast_path=None).recognize(
        "最近订单", metadata={"_escalate_multi": True, "_reference_slots": ["private"]}
    )
    assert r.action == Action.EXECUTE
    assert '"multi": true' not in calls[0][0] and "previous.private" not in calls[0][1]
