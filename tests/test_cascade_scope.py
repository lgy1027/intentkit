import asyncio

import pytest

from intentkit import (
    Action,
    Candidate,
    Engine,
    IntentSpec,
    RecognitionRequest,
    StageResult,
    Taxonomy,
)
from intentkit.recognizers.plugins import (
    CascadeRecognizer,
    DecisionModelRecognizer,
    FusionRecognizer,
    Stage,
)


class Ranked:
    name = "ranked"

    def __init__(self, names, decision="gray_zone"):
        self.names = names
        self.decision = decision
        self.calls = []

    def recognize(self, request, taxonomy):
        self.calls.append((request.allowed_intents, taxonomy.names()))
        if self.decision == "error":
            raise TimeoutError
        return StageResult(
            [Candidate(n, 1 - i / 100) for i, n in enumerate(self.names)],
            decision=self.decision,
        )


@pytest.fixture
def catalog():
    return Taxonomy(IntentSpec(f"t{i}") for i in range(200))


@pytest.mark.parametrize("use_async", [False, True])
def test_fusion_decision_backend(catalog, use_async):
    allowed = catalog.names()[:150]
    fusion = FusionRecognizer([Ranked(allowed[:15]), Ranked(allowed[:15])], top_k=15)
    seen = []

    def client(state, questions):
        seen.append(list(questions["intent"]["criteria"]))
        return {
            "intent": {
                "probabilities": dict(
                    zip(allowed[:6], [0.9, 0.04, 0.03, 0.02, 0.009, 0.001], strict=True)
                )
            }
        }

    router = CascadeRecognizer(
        [
            Stage(fusion),
            Stage(DecisionModelRecognizer(client, top_k=5), input_scope="previous"),
        ],
        review_only=True,
    )
    model = Ranked(["t2"], None)
    engine = Engine(catalog, fast_path=None, coarse_retriever=router, recognizer=model)
    result = (
        asyncio.run(engine.recognize_async("query", allowed_intents=allowed))
        if use_async
        else engine.recognize("query", allowed_intents=allowed)
    )
    assert seen == [allowed[:15] + ["unknown"]]
    assert model.calls[0][1] == allowed[:5]
    assert result.intent == "t2"


@pytest.mark.parametrize(
    "decision,names",
    [
        ("error", []),
        ("gray_zone", []),
        ("low_confidence", ["t1"]),
        ("direct_hit", ["t99", "t1"]),
    ],
)
def test_invalid_rerank_keeps_previous(catalog, decision, names):
    rerank = Ranked(names, decision)
    router = CascadeRecognizer(
        [
            Stage(Ranked(["t1", "t2"], "direct_hit")),
            Stage(rerank, input_scope="previous"),
        ],
        review_only=True,
    )
    result = router.recognize(RecognitionRequest("x"), catalog)
    assert rerank.calls == [(("t1", "t2"), ["t1", "t2"])]
    assert [c.intent for c in result.candidates] == ["t1", "t2"]
    assert result.decision == "gray_zone"
    assert all(c.authority == "nominate_only" for c in result.candidates)


def test_no_candidates_no_expansion(catalog):
    rerank = Ranked(["t1"])
    model = Ranked(["t1"])
    router = CascadeRecognizer(
        [Stage(Ranked([])), Stage(rerank, input_scope="previous")]
    )
    result = Engine(
        catalog, coarse_retriever=router, recognizer=model, fast_path=None
    ).recognize("x")
    assert result.action == Action.FALLBACK
    assert not rerank.calls and not model.calls


def test_scope_filters_and_all_restores(catalog):
    second = Ranked(["t2", "t99"])
    third = Ranked(["t2"])
    last = Ranked(["t3"])
    request = RecognitionRequest("x", allowed_intents=("t1", "t2", "t3"))
    router = CascadeRecognizer(
        [
            Stage(Ranked(["t99", "t1", "t2"])),
            Stage(second, input_scope="previous"),
            Stage(third, input_scope="previous"),
            Stage(last),
        ]
    )
    assert router.recognize(request, catalog).top().intent == "t3"
    assert second.calls[0][1] == ["t1", "t2"]
    assert third.calls[0][1] == ["t2"]
    assert last.calls[0][0] == request.allowed_intents
    assert len(last.calls[0][1]) == 200


def test_bad_scope():
    with pytest.raises(ValueError):
        Stage(Ranked([]), input_scope="typo")
    with pytest.raises(ValueError):
        CascadeRecognizer([Stage(Ranked([]), input_scope="previous")])


def test_review_only_prevents_direct_execution(catalog):
    direct = Ranked(["t1"], "direct_hit")
    router = CascadeRecognizer([Stage(direct)], review_only=True)
    result = router.recognize(RecognitionRequest("x"), catalog)
    assert result.decision == "gray_zone"
    assert result.top().authority == "nominate_only"
    assert (
        Engine(catalog, fast_path=None, coarse_retriever=router).recognize("x").action
        != Action.EXECUTE
    )


def test_bounded_low_ranking_and_shadow(catalog):
    source = Ranked(["t1"], "low_confidence")
    next_stage = Ranked(["t1"])
    router = CascadeRecognizer(
        [Stage(source), Stage(next_stage, input_scope="previous")]
    )
    assert not router.recognize(RecognitionRequest("x"), catalog).candidates
    assert not next_stage.calls
    source.bounded_top_k = 1
    assert router.recognize(RecognitionRequest("x"), catalog).top().intent == "t1"
    assert next_stage.calls == [(("t1",), ["t1"])]


def test_narrowed_stage_cannot_expand_or_promote(catalog):
    class First:
        name = "first"

        def recognize(self, request, taxonomy):
            return StageResult(
                [
                    Candidate("t1", 0.99, authority="veto"),
                    Candidate("t2", 0.9, authority="nominate_only"),
                ],
                decision="gray_zone",
                answers={"expand": {"tail": [{"intent": "t3"}]}},
            )

    rerank = Ranked(["t2", "t3"], "direct_hit")
    router = CascadeRecognizer([Stage(First()), Stage(rerank, input_scope="previous")])
    result = router.recognize(RecognitionRequest("x"), catalog)
    assert rerank.calls == [(("t2",), ["t2"])]
    assert [c.intent for c in result.candidates] == ["t2"]
    assert result.top().authority == "nominate_only"
    assert result.decision == "gray_zone" and "expand" not in result.answers
