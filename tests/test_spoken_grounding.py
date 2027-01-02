"""Regression cases use unrelated tools to exercise shared language behavior."""

import json

import pytest

from intentkit import Action, Engine, IntentSpec, LLMRecognizer, SlotSpec, Taxonomy
from intentkit.slots import extract_slots
from intentkit.grounding import ground_backend_slots


@pytest.mark.parametrize(
    "phrase", ["有没有从南门进的", "能不能选南门", "是不是南门", "可不可以走南门"]
)
def test_polar_questions_keep_mentioned_values(phrase):
    spec = IntentSpec("access", slots=[SlotSpec("entrance")])
    slots, _, _ = ground_backend_slots(spec, {"entrance": "南门"}, {}, phrase)
    assert slots == {"entrance": "南门"}


@pytest.mark.parametrize(
    "phrase", ["有没有不经过南门的", "能不能别走南门", "不是南门", "没选南门"]
)
def test_separate_negation_still_applies(phrase):
    spec = IntentSpec("access", slots=[SlotSpec("entrance")])
    assert not ground_backend_slots(spec, {"entrance": "南门"}, {}, phrase)[0]


@pytest.mark.parametrize(("word", "n"), [("俩", 2), ("仨", 3)])
def test_spoken_count_respects_unit_and_bounds(word, n):
    spec = IntentSpec(
        "shipment",
        slots=[
            SlotSpec("boxes", type="integer", unit="箱"),
            SlotSpec("weight", type="number", unit="公斤"),
        ],
    )
    text = "要" + word + "箱"
    assert extract_slots(spec, text) == {"boxes": n}
    slots, _, _ = ground_backend_slots(
        spec, {"boxes": n, "weight": n}, {"boxes": word + "箱"}, text
    )
    assert slots == {"boxes": n}
    spec.slots[0].maximum = 1
    assert not extract_slots(spec, text)
    assert not ground_backend_slots(spec, {"boxes": n}, {"boxes": word + "箱"}, text)[0]


@pytest.mark.parametrize(
    ("quote", "echo", "share", "risk", "accepted"),
    [
        ("和图片", "预算", True, "low", True),
        ("以及图片", "预算", True, "low", True),
        ("和图片", "财务", True, "low", False),
        ("和图片", None, True, "low", False),
        ("和图片", "预算", False, "low", False),
        ("和图片", "预算", True, "high", False),
        ("和另一组图片", "预算", True, "low", False),
        ("和图片", "预算", True, "medium", False),
    ],
)
def test_shared_argument_needs_direct_evidence_and_consent(
    quote, echo, share, risk, accepted
):
    tax = Taxonomy(
        [
            IntentSpec("docs", slots=[SlotSpec("topic", inheritable=True)]),
            IntentSpec(
                "images",
                keywords=["图片"],
                risk=risk,
                slots=[SlotSpec("topic", required=True, inheritable=share)],
            ),
        ]
    )

    def chat(*_):
        return json.dumps(
            {
                "intents": [
                    {
                        "intent": "docs",
                        "text": "搜索预算文档",
                        "slots": {"topic": "预算"},
                    },
                    {
                        "intent": "images",
                        "text": quote,
                        "slots": {"topic": echo} if echo else {},
                    },
                ]
            }
        )

    result = Engine(tax, recognizer=LLMRecognizer(chat), escalate_multi=True).recognize(
        "搜索预算文档" + quote
    )
    assert result.action == Action.ESCALATE
    second = result.intents[1]
    if accepted:
        assert second.slots == {"topic": "预算"}
        assert second.slot_sources["topic"]["ref"] == "1.topic"
    else:
        assert second.action == Action.CLARIFY and not second.slots


@pytest.mark.parametrize(
    ("quote", "expected"), [("预算相关", {"topic": "预算"}), ("伪造预算", {})]
)
def test_ellipsis_checks_the_quoted_antecedent(quote, expected):
    tax = Taxonomy(
        [
            IntentSpec(
                name, keywords=[name], slots=[SlotSpec("topic", inheritable=True)]
            )
            for name in ("文档", "图片")
        ]
    )
    model = LLMRecognizer(
        lambda *_: json.dumps(
            {
                "intents": [
                    {
                        "intent": "文档",
                        "text": "搜索预算相关文档",
                        "slots": {"topic": "预算"},
                    },
                    {
                        "intent": "图片",
                        "text": "和图片",
                        "refs": {"topic": {"from": "1.topic", "raw": quote}},
                    },
                ]
            }
        )
    )
    result = Engine(tax, recognizer=model, escalate_multi=True).recognize(
        "搜索预算相关文档和图片"
    )
    assert result.intents[1].slots == expected
