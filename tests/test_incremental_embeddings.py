"""真实注册表与模拟向量回调联调，不需要下载模型。"""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from intentkit import Engine, IntentSpec, RecognitionRequest, ReloadError, Taxonomy
from intentkit.recognizers.plugins import (
    BM25Recognizer,
    CascadeRecognizer,
    EmbeddingRecognizer,
    FusionRecognizer,
    Stage,
)
from intentkit.recognizers.plugins import embedding


def tool(name, description):
    return {"name": name, "description": description, "inputSchema": {"type": "object"}}


def catalog(*names):
    return Taxonomy(IntentSpec(name, name) for name in names)


class Encoder:
    def __init__(self):
        self.calls = []

    def __call__(self, texts):
        self.calls.append(list(texts))
        return [[float("alpha" in t), float("beta" in t), 1.0] for t in texts]


@pytest.mark.parametrize("pure_python", [False, True])
def test_reload_tools_and_nested_plugins(monkeypatch, pure_python):
    if pure_python:
        monkeypatch.setattr(embedding, "_np", None)
    encode = Encoder()
    bg = EmbeddingRecognizer(encode)
    fusion = FusionRecognizer([BM25Recognizer(), bg])
    router = CascadeRecognizer([Stage(fusion)])
    engine = Engine(catalog("alpha"), coarse_retriever=router)
    assert not encode.calls
    engine.warmup()
    engine.warmup()
    assert encode.calls == [["alpha"]]
    tools = [tool("alpha", "alpha"), tool("beta", "beta"), tool("other", "beta")]
    engine.reload(tools=tools)
    assert encode.calls[-1] == ["beta"]
    encode.calls.clear()
    engine.reload(tools=tools[:2])
    engine.reload(tools=tools[:2])
    assert not encode.calls
    tools[1]["description"] = "beta changed"
    engine.reload(tools=tools[:2])
    assert encode.calls == [["beta changed"]]
    stage = bg.recognize(RecognitionRequest("beta"), engine.taxonomy)
    assert encode.calls[-1] == ["beta"]
    assert stage.top().intent == "beta"
    assert all(c.intent != "other" for c in stage.candidates)
    engine.rollback()
    assert len(encode.calls) == 2


@pytest.mark.parametrize("bad", [[], [[0, 0]], [[float("nan"), 1]], [[1, 2, 3]]])
def test_failed_prepare_keeps_live_snapshot(bad):
    def embed(texts):
        return bad if "broken" in texts else [[1, 2] for _ in texts]

    bg = EmbeddingRecognizer(embed)
    engine = Engine(catalog("alpha"), coarse_retriever=bg)
    engine.warmup()
    before = engine.snapshot()
    with pytest.raises(ReloadError):
        engine.reload(catalog("alpha", "broken"))
    assert engine.snapshot() is before and not engine.snapshot_history()
    assert (
        bg.recognize(RecognitionRequest("query"), engine.taxonomy).top().intent
        == "alpha"
    )


def test_old_snapshot_available_during_preparation():
    started, release = Event(), Event()

    def embed(texts):
        if "beta" in texts:
            started.set()
            assert release.wait(5)
        return [[1, 2] for _ in texts]

    bg = EmbeddingRecognizer(embed)
    engine = Engine(catalog("alpha"), coarse_retriever=bg)
    engine.warmup()
    before = engine.snapshot()
    with ThreadPoolExecutor(2) as pool:
        task = pool.submit(engine.reload, catalog("alpha", "beta"))
        try:
            assert started.wait(3)
            assert engine.snapshot() is before
            read = pool.submit(
                bg.recognize, RecognitionRequest("query"), engine.taxonomy
            )
            assert read.result(timeout=2).top().intent == "alpha"
        finally:
            release.set()
        assert task.result().taxonomy.names() == ["alpha", "beta"]


def test_replacement_encoder_and_concurrent_cold_start():
    old = Encoder()
    bg = EmbeddingRecognizer(old)
    tax = catalog("alpha", "beta")
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(bg.prepare, [tax] * 8))
    assert old.calls == [["alpha", "beta"]]
    bg._embed = Encoder()
    bg.prepare(tax)
    assert bg._embed.calls == old.calls
