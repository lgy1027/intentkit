import asyncio
import threading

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
    BM25Recognizer,
    EmbeddingRecognizer,
    FusionRecognizer,
)


class Ranked:
    name = "test"

    def __init__(self, *names, decision="gray_zone"):
        self.names = names
        self.decision = decision

    def recognize(self, request, taxonomy):
        return StageResult(
            candidates=[Candidate(n, 1 - i / 10) for i, n in enumerate(self.names)],
            decision=self.decision,
            slots={"bad": "value"},
        )


@pytest.fixture
def catalog():
    return Taxonomy(
        [IntentSpec(n, n, examples=[n]) for n in ("alpha", "beta", "gamma")]
    )


def test_rrf_scope_duplicates_and_tie(catalog):
    fusion = FusionRecognizer(
        [
            Ranked("outside", "alpha", "beta", "beta"),
            Ranked("gamma", "beta", decision="direct_hit"),
        ]
    )
    stage = fusion.recognize(RecognitionRequest("x"), catalog)
    assert [c.intent for c in stage.candidates] == ["beta", "alpha", "gamma"]
    assert stage.top().confidence == pytest.approx(61 / 62)
    assert stage.decision == "gray_zone" and not stage.slots
    assert all(c.authority == "nominate_only" for c in stage.candidates)
    req = RecognitionRequest("x", allowed_intents=("beta",))
    assert fusion.recognize(req, catalog).top().confidence == 1


def test_parallel_and_failure_isolation(catalog):
    barrier = threading.Barrier(2, timeout=3)

    class Parallel:
        def recognize(self, request, taxonomy):
            barrier.wait()
            request.state["private"] = True
            return Ranked("alpha").recognize(request, taxonomy)

    class Broken:
        def recognize(self, request, taxonomy):
            barrier.wait()
            raise RuntimeError("private")

    req = RecognitionRequest("x")
    stage = FusionRecognizer([Parallel(), Broken()]).recognize(req, catalog)
    assert stage.top().intent == "alpha" and not req.state
    assert "RuntimeError" in stage.trace[0].detail
    assert "private" not in stage.trace[0].detail


def test_veto_and_shadow(catalog):
    class Veto:
        def recognize(self, request, taxonomy):
            return StageResult([Candidate("alpha", 1, authority="veto")])

    fusion = FusionRecognizer(
        [Ranked("alpha"), Veto(), Ranked("beta", decision="low_confidence")]
    )
    result = fusion.recognize(RecognitionRequest("x"), catalog)
    assert not result.candidates and result.decision == "low_confidence"
    with pytest.raises(ValueError):
        FusionRecognizer([])


def test_real_plugins_and_engine(catalog):
    def embed(texts):
        return [
            [1, 0] if "beta" in text or text == "alpha query" else [0, 1]
            for text in texts
        ]

    fusion = FusionRecognizer(
        [
            BM25Recognizer(top_k=1, gray_min_score=0),
            EmbeddingRecognizer(embed, top_k=1),
        ],
        top_k=2,
    )
    req = RecognitionRequest("alpha query")
    assert {c.intent for c in fusion.recognize(req, catalog).candidates} == {
        "alpha",
        "beta",
    }
    calls = []

    class Model:
        name = "model"

        def recognize(self, request, taxonomy):
            calls.append(set(taxonomy.names()))
            return StageResult([Candidate("beta", 0.99)])

    engine = Engine(
        catalog,
        fast_path=None,
        recognizer=Model(),
        coarse_retriever=fusion,
        retrieval_min_tools=1,
    )
    assert engine.recognize(req.text).action == Action.EXECUTE
    assert asyncio.run(engine.recognize_async(req.text)).intent == "beta"
    assert calls == [{"alpha", "beta"}] * 2


def test_no_direct_execution_or_unbounded_retry(catalog):
    fusion = FusionRecognizer([Ranked("alpha", decision="direct_hit")], top_k=1)
    engine = Engine(
        catalog, fast_path=None, coarse_retriever=fusion, retrieval_min_tools=1
    )
    assert engine.recognize("x").action != Action.EXECUTE
    engine = Engine(
        catalog,
        fast_path=None,
        coarse_retriever=FusionRecognizer([Ranked()]),
        retrieval_min_tools=1,
        recognizer=Ranked("alpha"),
    )
    assert engine.recognize("x").action == Action.FALLBACK
