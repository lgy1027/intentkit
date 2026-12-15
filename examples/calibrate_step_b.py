"""Offline Step B threshold calibration (no LLM calls).

Evaluates a coarse plugin's three-state behaviour on the labeled
single-turn sets (8 scenarios) + Gemini park blind turns, over a
direct-threshold grid: direct_hit share, direct_hit precision,
Top-5 recall (gray_zone usefulness), and Step 2 latency P99.

Embedder choice:
  --embed hashing   zero-dependency char-ngram hashing embedder
                    (lexical, NOT semantic -- a floor, not bge)
  --embed fastembed BAAI/bge-small-zh-v1.5 via fastembed if
                    installed (model download/cache is the
                    operator's call; framework stays zero-dep)

Usage:
  PYTHONPATH=src python3 examples/calibrate_step_b.py [--embed hashing]
Thresholds calibrated here are synthetic-set baselines, not
production promises -- recalibrate on real logs.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from intentkit import Taxonomy  # noqa: E402
from intentkit.models import RecognitionRequest  # noqa: E402
from intentkit.recognizers.plugins import (  # noqa: E402
    BM25Recognizer, EmbeddingRecognizer)
from intentkit.recognizers.plugins.bm25 import tokenize  # noqa: E402

SCENARIOS = ["ecommerce", "office", "smart_home", "finance",
             "assistant", "medical", "travel", "devops"]


def hashing_embedder(dim=512):
    def embed(texts):
        out = []
        for text in texts:
            vec = [0.0] * dim
            feats = tokenize(text)
            feats += [c for c in text if "一" <= c <= "鿿"]
            for feat in feats:
                h = int(hashlib.md5(feat.encode()).hexdigest(), 16)
                vec[h % dim] += 1.0 if h % 2 else -1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out
    return embed


def fastembed_embedder():
    # Same model/cache online and offline (Step C口径对齐):
    # workspace models/ cache, no re-download when present.
    from fastembed import TextEmbedding
    model = TextEmbedding(
        model_name="BAAI/bge-small-zh-v1.5",
        cache_dir=str(ROOT / "models"))

    def embed(texts):
        return [list(map(float, v)) for v in model.embed(texts)]
    return embed


def load_sets():
    sets = []
    for name in SCENARIOS:
        sdir = ROOT / "examples" / "validation" / name
        taxonomy = Taxonomy.load(sdir / "intents.json")
        rows = [json.loads(l) for l in
                (sdir / "dataset.jsonl").read_text(
                    encoding="utf-8").splitlines() if l.strip()]
        sets.append((name, taxonomy,
                     [(r["text"], r.get("intent")) for r in rows
                      if not r.get("intents")]))
    park = ROOT / "examples" / "blind" / "gemini-park"
    taxonomy = Taxonomy.load(park / "intents.json")
    dialogues = json.loads((park / "dialogues.json").read_text(
        encoding="utf-8"))
    sets.append(("gemini-park-blind", taxonomy,
                 [(t["user"], t.get("expected_tool"))
                  for d in dialogues for t in d["turns"]]))
    return sets


def evaluate(make_plugin, sets):
    rows = []
    for name, taxonomy, examples in sets:
        plugin = make_plugin()
        for text, gold in examples:
            t0 = time.perf_counter()
            stage = plugin.recognize(
                RecognitionRequest(text=text), taxonomy)
            ms = (time.perf_counter() - t0) * 1000
            ranked = [c.intent for c in stage.candidates]
            rows.append({
                "set": name, "gold": gold, "ranked": ranked,
                "top_score": stage.candidates[0].confidence
                if stage.candidates else 0.0,
                "second_score": stage.candidates[1].confidence
                if len(stage.candidates) > 1 else 0.0,
                "decision": stage.decision, "ms": ms,
            })
    return rows


def report(label, rows):
    known = [r for r in rows if r["gold"]]
    lat = sorted(r["ms"] for r in rows)
    p99 = lat[min(len(lat) - 1, int(0.99 * len(lat)))] if lat else 0
    top1 = sum(r["ranked"][:1] == [r["gold"]] for r in known)
    top5 = sum(r["gold"] in r["ranked"][:5] for r in known)
    print(f"\n== {label}: n={len(rows)} known={len(known)} "
          f"top1={top1/len(known):.3f} top5_recall={top5/len(known):.3f} "
          f"P99={p99:.2f}ms")
    for direct_t, margin in [(0.60, 0.03), (0.65, 0.03), (0.70, 0.05),
                             (0.72, 0.05), (0.75, 0.05), (0.80, 0.05)]:
        direct = [r for r in rows
                  if r["top_score"] >= direct_t
                  and r["top_score"] - r["second_score"] >= margin]
        direct_known = [r for r in direct if r["gold"]]
        correct = sum(r["ranked"][:1] == [r["gold"]]
                      for r in direct_known)
        print(f"  direct>={direct_t} margin>={margin}: "
              f"share={len(direct)/len(rows):.3f} "
              f"precision={correct/max(len(direct_known),1):.3f} "
              f"(unknown direct={len(direct)-len(direct_known)})")
    for name in sorted({r["set"] for r in rows}):
        sub = [r for r in known if r["set"] == name]
        if sub:
            print(f"  [{name}] top1="
                  f"{sum(r['ranked'][:1]==[r['gold']] for r in sub)/len(sub):.3f} "
                  f"top5={sum(r['gold'] in r['ranked'][:5] for r in sub)/len(sub):.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embed", default="hashing",
                        choices=["hashing", "fastembed"])
    args = parser.parse_args()
    sets = load_sets()
    embed = hashing_embedder() if args.embed == "hashing" \
        else fastembed_embedder()
    report(f"embedding({args.embed})",
           evaluate(lambda: EmbeddingRecognizer(embed), sets))
    report("bm25 (never direct_hit by contract)",
           evaluate(lambda: BM25Recognizer(), sets))


if __name__ == "__main__":
    main()
