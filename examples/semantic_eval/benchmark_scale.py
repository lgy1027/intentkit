"""Offline BGE scale test. Run from repo root with PYTHONPATH=src."""

import json
import random
import sys
from collections import defaultdict
from time import perf_counter

import numpy as np
from benchmark_fusion import (
    ROOT,
    BM25Recognizer,
    EmbeddingRecognizer,
    FusionRecognizer,
    RecognitionRequest,
    Taxonomy,
    encoder,
)

from intentkit import Candidate, Engine, IntentSpec, ReloadError, StageResult
from intentkit.recognizers.plugins import CascadeRecognizer, Stage

DATA = ROOT / "examples/validation"
MODEL = ROOT / "models/bge-small-zh-v1.5"


def load():
    sets = {}
    for p in sorted(DATA.glob("*/dataset.jsonl")):
        tax = Taxonomy.load(p.with_name("intents.json"))
        rows = [json.loads(l) for l in p.read_text("utf8").splitlines() if l.strip()]
        sets[p.parent.name] = (
            tax,
            [(r["text"], r["intent"]) for r in rows if not r.get("intents")],
        )
    return sets


def catalogs(sets):
    for name, (tax, rows) in sets.items():
        rng = random.Random("intentkit-42-" + name)
        base = tax.all()
        rng.shuffle(base)
        base = base[:40]
        seen = set(tax.names())
        extras = []
        for other, _ in sets.values():
            for spec in other.all():
                if spec.name not in seen:
                    extras.append(spec)
                    seen.add(spec.name)
        rng.shuffle(extras)
        specs = base + extras
        assert len(specs) >= 200
        keep = {s.name for s in base}
        examples = {s.name: set(s.examples) for s in base}
        cases = [(x, y) for x, y in rows if y in keep and x not in examples[y]]
        yield name, specs, cases


def timed(m, r, t):
    start = perf_counter()
    stage = m.recognize(r, t)
    ms = 1000 * (perf_counter() - start)
    assert not any("error=" in x.detail for x in stage.trace)
    return [c.intent for c in stage.candidates if c.intent in t], ms


def metrics(rows):
    out = {}
    for j, key in enumerate(["BM25", "BGE", "Fusion"]):
        hits = [sum(y in ranks[j][:k] for y, ranks, _ in rows) for k in (1, 3, 5, 8)]
        ts = [times[j] for _, _, times in rows]
        out[key] = [len(rows), hits, np.percentile(ts, [50, 95]).round(3).tolist()]
    for j in (0, 1):
        out["gain_loss_" + str(j)] = [
            sum(
                (y in ranks[j][:8]) == old and (y in ranks[2][:8]) != old
                for y, ranks, _ in rows
            )
            for old in (False, True)
        ]
    return out


def scale(sets, embed):
    cache = {}

    def cached(texts):
        # Only reuse index vectors. Every timed query runs ONNX.
        if len(texts) == 1:
            return embed(texts)
        new = list(dict.fromkeys(t for t in texts if t not in cache))
        if new:
            cache.update(zip(new, embed(new), strict=True))
        return [cache[t] for t in texts]

    totals = defaultdict(list)
    for name, specs, cases in catalogs(sets):
        bm = BM25Recognizer(top_k=10)
        bg = EmbeddingRecognizer(cached, top_k=10)
        methods = [bm, bg, FusionRecognizer([bm, bg], top_k=8)]
        for size in [40, 100, 200]:
            tax = Taxonomy(specs[:size])
            for m in methods:
                timed(m, RecognitionRequest("测试"), tax)
            for i, (x, y) in enumerate(cases):
                req = RecognitionRequest(x)
                ranks = [None] * 3
                times = [None] * 3
                for j in range(3):
                    k = (i + j) % 3
                    ranks[k], times[k] = timed(methods[k], req, tax)
                totals[size].append((y, ranks, times))
        print(name, len(cases), flush=True)
    for size, rows in totals.items():
        print("SCALE", size, metrics(rows), flush=True)


class Replay:
    name = "setfit_replay"

    def recognize(self, request, taxonomy):
        names = [n for n in self.ranking if n in taxonomy and request.allows(n)][:5]
        return StageResult(
            [Candidate(n, 1 - i / 10) for i, n in enumerate(names)],
            decision="gray_zone",
        )


def replay(sets, embed):
    saved = [
        json.loads(l)
        for l in (DATA / "results-step-b/setfit-true-rows.jsonl")
        .read_text("utf8")
        .splitlines()
    ]
    rows = []
    short = 0
    for name, (tax, _) in sets.items():
        fusion = FusionRecognizer(
            [BM25Recognizer(top_k=20), EmbeddingRecognizer(embed, top_k=20)], top_k=15
        )
        replay_model = Replay()
        cascade = CascadeRecognizer(
            [Stage(fusion), Stage(replay_model, input_scope="previous")],
            review_only=True,
        )
        for row in saved:
            if row["set"] != name or row["gold"] not in tax:
                continue
            replay_model.ranking = row["ranked"]
            req = RecognitionRequest(row["text"])
            upstream, _ = timed(fusion, req, tax)
            narrowed, _ = timed(cascade, req, tax)
            old = [n for n in row["ranked"] if n in tax][:5]
            allowed = [n for n in row["ranked"] if n in upstream][:5]
            assert narrowed == (allowed or upstream)
            short += len(allowed) < 5
            rows.append((row["gold"], upstream, old, narrowed[:5]))
        print("replay", name, flush=True)
    print(
        "REPLAY",
        len(rows),
        "short",
        short,
        "hits@1/3/5/15",
        [
            [
                sum(r[0] in r[j][:k] for r in rows)
                for k in ([1, 3, 5, 15] if j == 1 else [1, 3, 5])
            ]
            for j in (1, 2, 3)
        ],
    )
    print(
        "vs fusion@5 gain/loss",
        [
            sum((y in f[:5]) == was and (y in n) != was for y, f, _, n in rows)
            for was in (False, True)
        ],
    )


def hot(sets, embed):
    batches = []

    def counted(texts):
        batches.append(len(texts))
        return embed(texts)

    _, specs, cases = next(catalogs(sets))
    for size in (40, 100, 200):
        base = Taxonomy(specs[: size - 1])
        bm = BM25Recognizer(top_k=10)
        bg = EmbeddingRecognizer(counted, top_k=10)
        fusion = FusionRecognizer([bm, bg], top_k=8)
        engine = Engine(base, coarse_retriever=fusion)

        def query(text, engine=engine, fusion=fusion, bm=bm, bg=bg):
            tax = engine.snapshot().taxonomy
            req = RecognitionRequest(text)
            batches.clear()
            result, ms = timed(fusion, req, tax)
            if engine.registry_version > 1:
                assert batches == [1], batches
            ranks = [timed(m, req, tax)[0] for m in (bm, bg)] + [result]
            return ranks, round(ms, 2)

        def publish(tax, engine=engine):
            batches.clear()
            start = perf_counter()
            engine.reload(taxonomy=tax)
            return round(1000 * (perf_counter() - start), 2), sum(batches)

        text = cases[0][0]
        before, cold = query(text)
        data = []
        for op, desc, example in [
            ("add", "查询月球基地气压", None),
            ("description", "检测深海潜艇氧气浓度", None),
            ("example", "检测深海潜艇氧气浓度", "查看海底舱室供氧状态"),
        ]:
            tax = Taxonomy(
                specs[: size - 1]
                + [
                    IntentSpec(
                        "probe_tool", desc, examples=[example] if example else []
                    )
                ]
            )
            ms, encoded = publish(tax)
            assert encoded == 1, encoded
            ranks, first = query(example or desc)
            assert all("probe_tool" in rank for rank in ranks), ranks
            data.append(
                (op, ms, first, [rank.index("probe_tool") + 1 for rank in ranks])
            )
        ms, encoded = publish(base)
        assert encoded == 0, encoded
        ranks, first = query("查看海底舱室供氧状态")
        assert all("probe_tool" not in rank for rank in ranks)
        data.append(("delete", ms, first))
        after, _ = query(text)
        snap = engine.snapshot()
        try:
            engine.reload(feedback_examples={"not_registered": ["x"]})
        except ReloadError:
            pass
        else:
            raise AssertionError("invalid reload succeeded")
        assert engine.snapshot() is snap
        print(
            "HOT",
            size,
            "initial",
            cold,
            "published_ms,first_ms,ranks",
            data,
            "old ranks restored",
            [a == b for a, b in zip(before, after, strict=True)],
            flush=True,
        )


if __name__ == "__main__":
    sets = load()
    embed = encoder(MODEL)
    for mode in sys.argv[1:] or ["scale", "replay", "hot"]:
        {"scale": scale, "replay": replay, "hot": hot}[mode](sets, embed)
