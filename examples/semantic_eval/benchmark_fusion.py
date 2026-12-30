"""Offline retrieval only. Run with PYTHONPATH=src and a local Qdrant BGE ONNX directory."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from intentkit import RecognitionRequest, Taxonomy
from intentkit.recognizers.plugins import (
    BM25Recognizer,
    EmbeddingRecognizer,
    FusionRecognizer,
)

ROOT = Path(__file__).resolve().parents[2]


def encoder(path):
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)
    tokenizer.enable_padding()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(
        str(path / "model_optimized.onnx"),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )

    def embed(texts):
        vectors = []
        for i in range(0, len(texts), 32):
            batch = tokenizer.encode_batch(texts[i : i + 32])
            inputs = {
                key: np.asarray([getattr(x, field) for x in batch], dtype=np.int64)
                for key, field in [
                    ("input_ids", "ids"),
                    ("attention_mask", "attention_mask"),
                    ("token_type_ids", "type_ids"),
                ]
            }
            cls = session.run(None, inputs)[0][:, 0, :]
            vectors.extend((cls / np.linalg.norm(cls, axis=1, keepdims=True)).tolist())
        return vectors

    return embed


def run(embed):
    for path in sorted((ROOT / "examples/validation").glob("*/dataset.jsonl")):
        tax = Taxonomy.load(path.with_name("intents.json"))
        bm = BM25Recognizer(top_k=10)
        bg = EmbeddingRecognizer(embed, top_k=10)
        fusion = FusionRecognizer([bm, bg], top_k=8)
        methods = [bm, bg, fusion]
        for m in methods:
            m.recognize(RecognitionRequest("测试"), tax)
        for i, line in enumerate(path.read_text(encoding="utf8").splitlines()):
            row = json.loads(line)
            if row.get("intents"):
                continue
            req = RecognitionRequest(row["text"])
            ranks = []
            times = []
            for j in range(3):
                m = methods[(i + j) % 3]
                t = perf_counter()
                stage = m.recognize(req, tax)
                ms = (perf_counter() - t) * 1000
                assert not any("error=" in x.detail for x in stage.trace)
                ranks.append([c.intent for c in stage.candidates if c.intent in tax])
                times.append(ms)
            a = (-i) % 3
            yield (
                path.parent.name,
                row.get("intent"),
                ranks[a:] + ranks[:a],
                times[a:] + times[:a],
            )
        print(path.parent.name, flush=True)


def report(rows):
    known = [r for r in rows if r[1]]
    unknown = [r for r in rows if not r[1]]
    print("known/OOS", len(known), len(unknown))
    for j in range(3):
        print(
            ["BM25", "BGE", "Fusion"][j],
            "hits@1/3/5/8",
            [sum(y in ranks[j][:k] for _, y, ranks, _ in known) for k in (1, 3, 5, 8)],
            "p50/p95",
            np.percentile([t[j] for *_, t in rows], [50, 95]).round(3),
            "OOS nonempty",
            sum(bool(r[j]) for _, _, r, _ in unknown),
        )
    for j in range(2):
        for k in (3, 5, 8):
            print(
                j,
                k,
                "gain/loss",
                [
                    sum(
                        (y in r[j][:k]) == old and (y in r[2][:k]) != old
                        for _, y, r, _ in known
                    )
                    for old in (False, True)
                ],
            )
    for name in sorted({r[0] for r in known}):
        subset = [r for r in known if r[0] == name]
        print(
            name,
            len(subset),
            [sum(y in r[j][:8] for _, y, r, _ in subset) for j in range(3)],
        )


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "models/bge-small-zh-v1.5"
    report(list(run(encoder(path))))
