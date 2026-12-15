"""True SetFit: contrastive fine-tune bge-small-zh encoder + logreg head.

Per scenario, train ONLY on taxonomy seed examples (~10/intent),
excluding seeds appearing in calibration rows (leakage guard, same
as calibrate_setfit.py frozen-head baseline). Contrastive stage:
MultipleNegativesRanking-style in-batch negatives (anchor + same-
intent positive), CLS pooling (bge convention), then numpy softmax
logistic-regression head on tuned embeddings. Test n=2168 same sets.

Run: .venv-setfit/bin/python examples/calibrate_setfit_true.py
Env: SETFIT_EPOCHS (default 3), SETFIT_LR (default 1e-5),
     SETFIT_ONLY (comma scenario names, pilot), SETFIT_EXPORT_ONNX=1
"""
import json
import os
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))
from calibrate_setfit import train_head  # noqa: E402
from calibrate_step_b import load_sets, report  # noqa: E402

MODEL = "BAAI/bge-small-zh-v1.5"
CACHE = str(ROOT / "models-hf")
OUT = ROOT / "examples/validation/results-step-b/setfit-true-rows.jsonl"
EPOCHS = int(os.environ.get("SETFIT_EPOCHS", "3"))
LR = float(os.environ.get("SETFIT_LR", "1e-5"))
BATCH = 32
torch.set_num_threads(4)


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


class Encoder(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        out = self.base(input_ids=input_ids,
                        attention_mask=attention_mask,
                        token_type_ids=token_type_ids)
        cls = out.last_hidden_state[:, 0]
        return F.normalize(cls, p=2, dim=1)


def encode(enc, tok, texts, bs=64):
    enc.eval()
    vecs = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            batch = tok(texts[i:i + bs], padding=True, truncation=True,
                        max_length=128, return_tensors="pt")
            vecs.append(enc(**batch).numpy())
    return np.concatenate(vecs).astype(np.float64)


def contrastive_train(enc, tok, seeds, labels):
    """seeds: list[(text,label_idx)] -> MNRL in-batch negatives."""
    by_label = {}
    for text, y in seeds:
        by_label.setdefault(y, []).append(text)
    usable = [y for y, ts in by_label.items() if len(ts) >= 2]
    rng = random.Random(0)
    opt = torch.optim.AdamW(enc.parameters(), lr=LR, weight_decay=0.01)
    steps_per_epoch = max(1, len(seeds) // BATCH)
    total = steps_per_epoch * EPOCHS
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, total_steps=total, pct_start=0.1)
    enc.train()
    for epoch in range(EPOCHS):
        for _ in range(steps_per_epoch):
            chosen = rng.sample(usable, min(BATCH, len(usable)))
            anchors, positives = [], []
            for y in chosen:
                a, p = rng.sample(by_label[y], 2)
                anchors.append(a)
                positives.append(p)
            both = tok(anchors + positives, padding=True,
                       truncation=True, max_length=64,
                       return_tensors="pt")
            e = enc(**both)
            ea, ep = e[:len(anchors)], e[len(anchors):]
            logits = ea @ ep.T * 20.0  # temperature 0.05
            loss = F.cross_entropy(
                logits, torch.arange(len(chosen)))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            opt.step()
            sched.step()
        print(f"    epoch {epoch+1}/{EPOCHS} loss={loss.item():.4f} "
              f"peakRSS={rss_mb():.0f}MB", flush=True)


def main():
    only = os.environ.get("SETFIT_ONLY", "")
    only = set(only.split(",")) if only else None
    tok = AutoTokenizer.from_pretrained(MODEL, cache_dir=CACHE)
    rows, summary = [], []
    done = set()
    if os.environ.get("SETFIT_RESUME") and OUT.exists():
        rows = [json.loads(l) for l in OUT.read_text(
            encoding="utf-8").splitlines() if l.strip()]
        done = {r["set"] for r in rows}
        print(f"resume: {done} rows={len(rows)}", flush=True)
    for name, taxonomy, examples in load_sets():
        if only and name not in only:
            continue
        if name in done:
            continue
        labels = [s.name for s in taxonomy.all()]
        row_texts = {t for t, _ in examples}
        seeds = [(e, labels.index(s.name)) for s in taxonomy.all()
                 for e in (s.examples or []) if e not in row_texts]
        base = AutoModel.from_pretrained(MODEL, cache_dir=CACHE)
        enc = Encoder(base)
        t0 = time.perf_counter()
        contrastive_train(enc, tok, seeds, labels)
        X = encode(enc, tok, [e for e, _ in seeds])
        y = np.array([yy for _, yy in seeds])
        W, b = train_head(X, y, len(labels))
        train_s = time.perf_counter() - t0
        if os.environ.get("SETFIT_EXPORT_ONNX") and not summary:
            dummy = tok(["测试"], return_tensors="pt")
            path = ROOT / "models-hf" / "setfit-encoder.onnx"
            torch.onnx.export(
                enc, (dummy["input_ids"], dummy["attention_mask"]),
                str(path), input_names=["input_ids", "attention_mask"],
                output_names=["emb"],
                dynamic_axes={"input_ids": {0: "n", 1: "t"},
                              "attention_mask": {0: "n", 1: "t"},
                              "emb": {0: "n"}}, opset_version=17)
            print(f"  exported ONNX {path} "
                  f"{path.stat().st_size/1e6:.0f}MB")
        # batch inference for rows; single latency sampled separately
        V = encode(enc, tok, [t for t, _ in examples])
        lat_ms = []
        for text, _ in examples[:30]:
            t0 = time.perf_counter()
            encode(enc, tok, [text])
            lat_ms.append((time.perf_counter() - t0) * 1000)
        med_ms = float(np.median(lat_ms))
        for (text, gold), v in zip(examples, V):
            logits = v @ W + b
            logits -= logits.max()
            P = np.exp(logits)
            P /= P.sum()
            order = np.argsort(-P)
            rows.append({
                "set": name, "text": text, "gold": gold,
                "ranked": [labels[i] for i in order[:10]],
                "top_score": float(P[order[0]]),
                "second_score": float(P[order[1]]),
                "decision": None, "ms": med_ms})
        known = [r for r in rows if r["set"] == name and r["gold"]]
        top1 = np.mean([r["ranked"][:1] == [r["gold"]] for r in known])
        summary.append((name, len(seeds), train_s, top1))
        print(f"[{name}] seeds={len(seeds)} train={train_s:.0f}s "
              f"top1={top1:.3f} peakRSS={rss_mb():.0f}MB", flush=True)
        if not only:  # checkpoint per scenario (restart-safe)
            OUT.write_text("\n".join(
                json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8")
        del enc, base
        import gc
        gc.collect()
    if not only:
        OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False)
                                 for r in rows) + "\n", encoding="utf-8")
    report(f"true SetFit (contrastive bge + logreg, epochs={EPOCHS} "
           f"lr={LR})", rows)
    # direct grid finer for precision>=0.95 operating point
    for t in (0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
        for margin in (0.03, 0.05, 0.10):
            direct = [r for r in rows if r["top_score"] >= t
                      and r["top_score"] - r["second_score"] >= margin]
            dk = [r for r in direct if r["gold"]]
            corr = sum(r["ranked"][:1] == [r["gold"]] for r in dk)
            print(f"  direct>={t} margin>={margin}: "
                  f"share={len(direct)/len(rows):.3f} "
                  f"precision={corr/max(len(dk),1):.3f} "
                  f"(unknown direct={len(direct)-len(dk)})")
    lat = sorted(r["ms"] for r in rows)
    print(f"latency P50={lat[len(lat)//2]:.1f}ms "
          f"P99={lat[int(0.99*len(lat))]:.1f}ms (single, torch CPU)")
    print(f"peak RSS={rss_mb():.0f}MB")


if __name__ == "__main__":
    main()
