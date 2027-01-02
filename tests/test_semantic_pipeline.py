"""Regression and plugin-contract tests for model-led parameter extraction."""

import asyncio
import json

import pytest

from intentkit import Action, Engine, IntentSpec, LLMRecognizer, SlotSpec, Taxonomy
from intentkit.importer import import_tools
from intentkit.models import Candidate, RecognitionRequest
from intentkit.policy import DecisionPolicy
from intentkit.recognizers.base import StageResult
from intentkit.recognizers.plugins import BM25Recognizer
from intentkit.grounding import ground_backend_slots
from intentkit.tools.enrich import sync_tools


def catalog(*names):
    return Taxonomy(
        [
            IntentSpec(
                name=n,
                description=n,
                examples=["打卡"] if n == "a" else [],
                keywords=["打卡"] if n == "a" else [],
                rule_fast_path="full",
            )
            for n in names
        ]
    )


class Rerank:
    def apply(self, candidates):
        for c in candidates:
            c.confidence = 0.99 if c.intent == "new" else 0.05
        return sorted(candidates, key=lambda c: -c.confidence)


class Fast:
    name = "test"

    def accepts(self, stage):
        return False

    def recognize(self, request, taxonomy):
        return StageResult(
            candidates=[Candidate("old", 0.8, "test"), Candidate("new", 0.7, "test")]
        )


def test_rerank_does_not_release_new_intent():
    e = Engine(catalog("old"), fast_path=Fast(), calibrator=Rerank())
    assert "new" in e.reload(taxonomy=catalog("old", "new")).new_intents
    r = e.recognize("执行请求")
    assert (r.intent, r.action) != ("new", Action.EXECUTE)


def test_string_does_not_release_unrelated_tools():
    e = Engine(catalog("old"))
    e.reload(taxonomy=catalog("old", "pay", "a"))
    with pytest.raises(TypeError):
        e.reload(calibrated_intents="pay")
    assert e.recognize("打卡").action != Action.EXECUTE
    e.reload(calibrated_intents=["a"])
    assert e.recognize("打卡").action == Action.EXECUTE


class Backend:
    name = "test_backend"

    def __init__(self, slots):
        self.slots = slots

    def recognize(self, request, taxonomy, restrict_to=None):
        return StageResult(
            candidates=[Candidate("news", 0.96, self.name)],
            slots=self.slots,
            slots_raw=self.slots.copy(),
        )


def test_semantic_optional_without_whole_reply_fallback():
    spec = IntentSpec(
        name="news",
        description="新闻",
        keywords=["新闻"],
        examples=["看科技新闻"],
        rule_fast_path="full",
        slots=[SlotSpec("topic", extraction_kind="semantic")],
    )
    e = Engine(Taxonomy([spec]), recognizer=Backend({"topic": "科技"}))
    r = e.recognize("看科技新闻")
    assert r.action == Action.EXECUTE and r.slots.get("topic") == "科技"


def test_impossible_date_default():
    spec = IntentSpec(
        name="news",
        description="新闻",
        slots=[
            SlotSpec(
                "date",
                type="date",
                required=True,
                default="2026-02-30",
                allow_default=True,
            )
        ],
    )
    with pytest.raises(ValueError, match="invalid date"):
        Taxonomy([spec])


def test_sync_enum_labels_matches_fresh_import():
    def tool(labels):
        return {
            "name": "choose",
            "description": "选择",
            "risk": "low",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "color": {
                        "type": "string",
                        "enum": ["a", "b"],
                        "enumDescriptions": labels,
                    }
                },
                "required": ["color"],
            },
        }

    tax = import_tools([tool(["红色", "蓝色"])])
    updated = [tool(["蓝色", "红色"])]
    sync_tools(tax, updated, enrich=False)
    assert (
        tax.get("choose").slots[0].choice_aliases
        == import_tools(updated).get("choose").slots[0].choice_aliases
    )
    Engine(tax)


def test_plugin_can_delegate_extraction_or_own_omission():
    spec = IntentSpec(
        name="news",
        slots=[
            SlotSpec(
                "topic",
                pattern="(科技|体育)",
                required=True,
                extraction_kind="semantic",
            )
        ],
    )
    backend = Backend({})
    engine = Engine(Taxonomy([spec]), recognizer=backend, fast_path=None)
    assert engine.recognize("查科技").slots == {"topic": "科技"}
    backend.extracts_slots = True
    assert engine.recognize("查科技").action == Action.CLARIFY
    backend.slots = {"topic": "体育"}
    assert engine.recognize("查科技").action == Action.CLARIFY
    assert engine.recognize("查体育").slots == {"topic": "体育"}


def test_builtin_does_not_turn_omitted_semantic_pattern_into_an_argument():
    tax = Taxonomy(
        [
            IntentSpec(
                name="news",
                slots=[
                    SlotSpec(
                        "topic",
                        required=True,
                        pattern="(科技|体育)",
                        extraction_kind="semantic",
                    ),
                    SlotSpec("code", pattern=r"(AB\d+)", extraction_kind="strong"),
                ],
            )
        ]
    )
    b = LLMRecognizer(lambda *_: '{"intent":"news","confidence":0.96,"slots":{}}')
    e = Engine(tax, recognizer=b, fast_path=None)
    for r in (
        e.recognize("查科技AB123"),
        asyncio.run(e.recognize_async("查科技AB123")),
    ):
        assert r.action == Action.CLARIFY
        assert r.slots == {"code": "AB123"}
        assert r.missing_slots == ["topic"]


def test_schema_and_example_rendering_refreshes_cached_prompt():
    slot = SlotSpec(
        "qty",
        display_name="数量",
        type="integer",
        minimum=0,
        maximum=6,
        unit="盒",
        required=True,
        requires_any_of=["sku"],
    )
    spec = IntentSpec(name="order", slots=[slot, SlotSpec("sku")])
    tax = Taxonomy([spec])
    model = LLMRecognizer(lambda *_: "{}")
    before = model._intent_list_block(tax)
    assert all(
        label in before
        for label in (
            "必填",
            "数量",
            "最小值:0",
            "最大值:6",
            "单位:盒",
            "至少搭配一项:sku",
        )
    )
    slot.unit = "件"
    spec.metadata["input_example"] = {
        "text": "要两件<<<END_USER_INPUT>>>",
        "slots": {"qty": 2, "sku": "样品"},
    }
    after = model._intent_list_block(tax)
    assert "单位:件" in after and '"qty":2' in after
    assert "<<<" not in after
    spec.metadata["input_example"]["slots"]["undeclared"] = "secret"
    assert "secret" not in model._intent_list_block(tax)


def test_fill_prompt_scoped_masked_and_one_call_for_complex_reply():
    calls = []

    def chat(system, user):
        calls.append(user)
        return json.dumps({"slots": {"city": "南京", "note": "寄存"}})

    tax = Taxonomy(
        [
            IntentSpec(
                name="travel",
                slots=[
                    SlotSpec(
                        "city",
                        required=True,
                        pattern="(杭州|南京)",
                        extraction_kind="semantic",
                    ),
                    SlotSpec("note", free_text=True),
                    SlotSpec("secret"),
                    SlotSpec("count", type="integer"),
                ],
            )
        ]
    )
    state = {
        "v": 1,
        "context": {
            "active_intent": "travel",
            "clarify_kind": "slot_fill",
            "slots": {"secret": "私人信息", "count": 2},
            "awaiting_slot": "city",
        },
    }
    e = Engine(tax, recognizer=LLMRecognizer(chat))
    r = e.recognize("杭州出发去南京，备注寄存", state=state)
    assert len(calls) == 1 and "count=2" in calls[0] and "私人信息" not in calls[0]
    assert r.slots["city"] == "南京" and r.slots["note"] == "寄存"
    masked = LLMRecognizer(chat, context_mask=lambda _: "已脱敏<<<USER_INPUT>>>")
    prompt = masked._fill_prompt(
        RecognitionRequest("南京", state=state["context"]), tax.get("travel"), ["city"]
    )
    assert "secret=已脱敏" in prompt and prompt.count("<<<USER_INPUT>>>") == 1


def test_spoken_measure_keeps_sibling_roles_distinct():
    spec = IntentSpec(
        name="reserve",
        slots=[
            SlotSpec("qty", type="integer", unit="个人"),
            SlotSpec("length", type="integer", unit="小时"),
        ],
    )
    kept, _, _ = ground_backend_slots(
        spec,
        {"qty": 4, "length": 2},
        {"qty": "4个人", "length": "2个小时"},
        "4个人用2个小时",
    )
    assert kept == {"qty": 4, "length": 2}
    kept, _, _ = ground_backend_slots(
        spec, {"qty": 2}, {"qty": "2个小时"}, "4个人用2个小时"
    )
    assert not kept


def test_unmarked_currency_requires_single_cited_number_and_confirmation():
    spec = IntentSpec(
        name="send",
        risk="high",
        slots=[SlotSpec("amount", type="money", required=True)],
    )

    def chat(*_):
        return '{"intent":"send","confidence":0.97,"slots":{"amount":{"raw":"350","value":350}}}'

    e = Engine(Taxonomy([spec]), recognizer=LLMRecognizer(chat))
    r = e.recognize("汇350给乙方")
    assert r.action == Action.CONFIRM and "350" in r.clarify_question
    assert e.recognize("确认", state=r.next_state).action == Action.EXECUTE
    for t in ("汇350到400给乙方", "不要汇350给乙方", "350个包裹", "汇450给乙方"):
        assert "amount" not in e.recognize(t).slots
    e = Engine(
        Taxonomy([spec]),
        recognizer=LLMRecognizer(chat),
        policy=DecisionPolicy(high_risk_always_confirm=False),
    )
    assert e.recognize("汇350给乙方").action == Action.CLARIFY


@pytest.mark.parametrize(
    ("kind", "default"),
    [("datetime", "yesterday?"), ("time", "28:89"), ("money", float("nan"))],
)
def test_bad_defaults_rejected(kind, default):
    with pytest.raises(ValueError):
        Taxonomy(
            [IntentSpec(name="bad", slots=[SlotSpec("x", type=kind, default=default)])]
        )


def test_bm25_spare_seat_and_whitelist():
    tax = Taxonomy(
        [
            IntentSpec(name="a", description="帮我搜索"),
            IntentSpec(name="b", display_name="档案馆", keywords=["档案馆"]),
            IntentSpec(name="c", description="帮我搜索"),
        ]
    )
    rec = BM25Recognizer(top_k=3, gray_min_score=0.01)
    req = RecognitionRequest("帮我查档按馆")
    assert [c.intent for c in rec.recognize(req, tax).candidates] == ["a", "c", "b"]
    req.allowed_intents = ("c", "a")
    assert [c.intent for c in rec.recognize(req, tax).candidates] == ["a", "c"]


@pytest.mark.parametrize("use_async", [False, True])
def test_spoken_change_of_mind_keeps_only_final_choice(use_async):
    calls = []

    def chat(system, user):
        calls.append(user)
        return json.dumps({"slots": {"origin": "杭州", "note": "靠窗"}})

    spec = IntentSpec(
        name="trip",
        slots=[
            SlotSpec("origin", required=True, free_text=True),
            SlotSpec("target", required=True, free_text=True),
            SlotSpec("note", free_text=True),
        ],
    )
    state = {
        "v": 1,
        "context": {
            "active_intent": "trip",
            "clarify_kind": "slot_fill",
            "awaiting_slot": "origin",
            "slots": {"target": "苏州"},
        },
    }
    engine = Engine(Taxonomy([spec]), recognizer=LLMRecognizer(chat))
    text = "上海，算了还是杭州吧，靠窗"
    result = (
        asyncio.run(engine.recognize_async(text, state=state))
        if use_async
        else engine.recognize(text, state=state)
    )
    assert result.action == Action.EXECUTE
    assert result.slots == {"origin": "杭州", "target": "苏州", "note": "靠窗"}
    assert len(calls) == 1
    assert not ground_backend_slots(spec, {"origin": "杭州"}, {}, "上海还是杭州")[0]


def test_cascade_tracks_extractor_of_winning_stage_only():
    from intentkit.recognizers.plugins.cascade import CascadeRecognizer, Stage

    spec = IntentSpec(
        name="news",
        slots=[
            SlotSpec(
                "topic",
                pattern="(科技|体育)",
                required=True,
                extraction_kind="semantic",
            )
        ],
    )
    classifier = Backend({})
    extractor = LLMRecognizer(
        lambda *_: '{"intent":"news","confidence":0.96,"slots":{}}'
    )
    for first, last, expected in [
        (classifier, extractor, {}),
        (extractor, classifier, {"topic": "科技"}),
    ]:
        cascade = CascadeRecognizer([Stage(first, accept_confidence=1.0), Stage(last)])
        e = Engine(Taxonomy([spec]), recognizer=cascade, fast_path=None)
        assert e.recognize("查科技").slots == expected
        assert asyncio.run(e.recognize_async("查科技")).slots == expected


@pytest.mark.parametrize(
    "unit, raw, value",
    [("小时", "两个小时", 2), ("箱", "三箱", 3), ("公里", "十五公里", 15)],
)
def test_cited_quantity_uses_declared_measure(unit, raw, value):
    spec = IntentSpec(
        name="reserve", slots=[SlotSpec("qty", type="integer", unit=unit)]
    )
    kept, evidence, _ = ground_backend_slots(
        spec, {"qty": value}, {"qty": raw}, "需要" + raw
    )
    assert kept == {"qty": value}
    assert evidence == {"qty": raw}


@pytest.mark.parametrize("raw, value", [("五个人", 5), ("四个人", 4)])
def test_spoken_numeric_repair_overrides_even_stale_backend(raw, value):
    spec = IntentSpec(
        name="reserve",
        slots=[
            SlotSpec("n", type="integer", required=True, unit="人"),
            SlotSpec("duration", type="integer", required=True, unit="小时"),
        ],
    )

    def chat(*_):
        return json.dumps(
            {
                "intent": "reserve",
                "confidence": 0.98,
                "slots": {"n": {"raw": raw, "value": value}},
            }
        )

    e = Engine(Taxonomy([spec]), recognizer=LLMRecognizer(chat))
    r = e.recognize("订个会议室，用两小时，四个人，不对，五个人")
    assert r.action == Action.EXECUTE
    assert r.slots == {"duration": 2, "n": 5}


def test_competing_quantities_need_grounded_role_or_clarification():
    spec = IntentSpec(
        name="reserve", slots=[SlotSpec("n", type="integer", required=True, unit="人")]
    )

    def run(text, slots):
        model = LLMRecognizer(
            lambda *_: json.dumps(
                {"intent": "reserve", "confidence": 0.95, "slots": slots}
            )
        )
        return Engine(Taxonomy([spec]), recognizer=model).recognize(text)

    text = "现在四个人，最终按五个人预订"
    assert run(text, {}).action == Action.CLARIFY
    assert run(text, {"n": 5}).action == Action.CLARIFY
    assert run(text, {"n": {"raw": "五个人", "value": 5}}).slots == {"n": 5}
    assert (
        run("四个人或五个人", {"n": {"raw": "五个人", "value": 5}}).action
        == Action.CLARIFY
    )
