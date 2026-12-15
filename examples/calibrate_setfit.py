"""SetFit-style route: frozen bge embeddings + logistic-regression head.

Train per scenario ONLY on taxonomy seed examples (~10/intent,
enrich-generated), excluding any seed text that appears in the
calibration rows (leakage guard). Test on the same n=2168 sets as
bge/Jev calibration. No torch/sklearn: softmax regression in numpy.
Run: .venv-bge/bin/python examples/calibrate_setfit.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))
from calibrate_step_b import fastembed_embedder, load_sets, report  # noqa: E402

OUT = ROOT / "examples/validation/results-step-b/setfit-rows.jsonl"


def train_head(X, y, n_classes, epochs=300, lr=0.5, l2=1e-3):
    rng = np.random.default_rng(0)
    W = rng.normal(0, 0.01, (X.shape[1], n_classes))
    b = np.zeros(n_classes)
    Y = np.eye(n_classes)[y]
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    for t in range(1, epochs + 1):
        logits = X @ W + b
        logits -= logits.max(1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / len(X)
        gW, gb = X.T @ G + l2 * W, G.sum(0)
        for param, grad, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m[:] = 0.9 * m + 0.1 * grad
            v[:] = 0.999 * v + 0.001 * grad ** 2
            param -= lr * (m / (1 - 0.9 ** t)) / (
                np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def main():
    embed = fastembed_embedder()
    rows = []
    for name, taxonomy, examples in load_sets():
        labels = [s.name for s in taxonomy.all()]
        row_texts = {t for t, _ in examples}
        seeds = [(e, s.name) for s in taxonomy.all()
                  for e in (s.examples or []) if e not in row_texts]
        t0 = time.perf_counter()
        X = np.array(embed([e for e, _ in seeds]), dtype=np.float64)
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
        y = np.array([labels.index(lbl) for _, lbl in seeds])
        W, b = train_head(X, y, len(labels))
        train_s = time.perf_counter() - t0
        for text, gold in examples:
            t0 = time.perf_counter()
            v = np.array(embed([text])[0], dtype=np.float64)
            v /= np.linalg.norm(v) + 1e-9
            logits = v @ W + b
            logits -= logits.max()
            P = np.exp(logits)
            P /= P.sum()
            order = np.argsort(-P)
            ms = (time.perf_counter() - t0) * 1000
            rows.append({
                "set": name, "text": text, "gold": gold,
                "ranked": [labels[i] for i in order[:10]],
                "top_score": float(P[order[0]]),
                "second_score": float(P[order[1]]),
                "decision": None, "ms": ms})
        print(f"[{name}] seeds={len(seeds)} train={train_s:.1f}s")
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False)
                             for r in rows) + "\n", encoding="utf-8")
    report("setfit-style (bge frozen + logreg head, seed-trained)", rows)
    lat = sorted(r["ms"] for r in rows)
    print(f"latency P50={lat[len(lat)//2]:.1f}ms "
          f"P99={lat[int(0.99*len(lat))]:.1f}ms (single, incl embed)")


if __name__ == "__main__":
    main()
