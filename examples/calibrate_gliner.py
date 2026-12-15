"""GLiNER2.5-multi-Decide ONNX FP16 (gia-uh conversion) calibration.

Sample (seed 20261215): 8 scenarios x 40 known single-turn rows
+ all 64 gemini-park blind turns + 16 unknown-gold rows pooled
across scenarios = 400. Labels are the tools' Chinese taxonomy
descriptions (head clause, char-capped; full descriptions total
~7k chars/scenario, far over the 512-token encoder limit), plus an
explicit unknown label. Labels are greedily packed into batches
whose schema+text token length stays <= MAX_LEN; each batch is one
encoder pass and raw marker logits are merged across batches, then
softmaxed over all labels (cross-batch comparability is an
assumption of this adapter, noted in the report).

Run: .venv-bge/bin/python examples/calibrate_gliner.py [--pilot]
Pilot: 48 known rows (6/scenario) disjoint from the 400 sample,
compares schema format / description cap before the main run.
Env: GLINER_CAP (label char cap, default 24), GLINER_FORMAT (1|2),
     GLINER_THREADS (default 4)
"""
import argparse
import json
import os
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))
from calibrate_step_b import load_sets, report  # noqa: E402

MODEL_DIR = ROOT / "models-hf" / "gliner2.5-multi-decide-onnx"
OUT = ROOT / "examples/validation/results-step-b/gliner-rows.jsonl"
SEED = 20261215
MAX_LEN = 448
UNKNOWN = "unknown"
UNKNOWN_LABEL = "不属于以上任何意图或无法判断"
INSTRUCTION = "classify the user request intent"


def rss_mb():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024
    return 0.0


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def label_text(description, cap):
    head = (description or "").split("【边界】")[0].strip()
    head = head.replace("\n", " ")
    return head[:cap] if cap else head


class Gliner:
    def __init__(self, cap=24, fmt=1, threads=4):
        from tokenizers import Tokenizer
        import onnxruntime as ort

        self.cap = cap
        self.fmt = fmt
        self.tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
        self.marker_id = self.tok.token_to_id("[L]")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.enable_mem_pattern = False
        opts.add_session_config_entry(
            "session.arena_extend_strategy", "kSameAsRequested")
        self.sess = ort.InferenceSession(
            str(MODEL_DIR / "onnx" / "model_fp16.onnx"),
            sess_options=opts, providers=["CPUExecutionProvider"])
        self._label_cache = {}

    def schema_ids(self, labels, text):
        inner = " ".join(f"[L] {lab}" for lab in labels)
        if self.fmt == 2:
            schema = (f"( [P] {INSTRUCTION} ( {inner} ) ) "
                      f"[SEP_STRUCT] [SEP_TEXT] {text}")
        else:
            schema = (f"[P] {INSTRUCTION} ( {inner} ) "
                      f"[SEP_STRUCT] [SEP_TEXT] {text}")
        return self.tok.encode(schema).ids

    def batches(self, labels, text):
        """Greedy pack labels so schema+text <= MAX_LEN tokens."""
        key = tuple(labels)
        if key not in self._label_cache:
            base = len(self.schema_ids([], ""))
            costs = [len(self.schema_ids([lab], "")) - base
                     for lab in labels]
            self._label_cache[key] = costs
        costs = self._label_cache[key]
        overhead = len(self.schema_ids([], text))
        batches, cur, cur_cost = [], [], overhead
        for i, c in enumerate(costs):
            if cur and cur_cost + c > MAX_LEN:
                batches.append(cur)
                cur, cur_cost = [], overhead
            cur.append(i)
            cur_cost += c
        if cur:
            batches.append(cur)
        return batches

    def predict(self, taxonomy, text):
        specs = taxonomy.all()
        names = [s.name for s in specs] + [UNKNOWN]
        labels = [label_text(s.description, self.cap)
                  for s in specs] + [UNKNOWN_LABEL]
        logits = np.full(len(names), -1e9, dtype=np.float64)
        seq_lens = []
        for batch in self.batches(labels, text):
            ids = self.schema_ids([labels[i] for i in batch], text)
            seq_lens.append(len(ids))
            markers = [j for j, t in enumerate(ids)
                       if t == self.marker_id]
            assert len(markers) == len(batch), (len(markers), batch)
            out = self.sess.run(None, {
                "input_ids": np.array([ids], dtype=np.int64),
                "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
                "marker_positions": np.array([markers], dtype=np.int64),
            })[0][0]
            for i, v in zip(batch, out):
                logits[i] = float(v)
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        order = np.argsort(-probs)
        ranked = [names[i] for i in order]
        return ranked, float(probs[order[0]]), float(probs[order[1]]), \
            len(seq_lens), seq_lens


def build_sample(sets):
    rng = random.Random(SEED)
    sample, used = [], set()
    unknown_pool = []
    for name, taxonomy, examples in sets:
        if name == "gemini-park-blind":
            continue
        known = [(t, g) for t, g in examples if g]
        unknown_pool += [(name, taxonomy, t, None)
                         for t, g in examples if not g]
        for text, gold in rng.sample(known, 40):
            sample.append((name, taxonomy, text, gold))
            used.add((name, text))
    for name, taxonomy, examples in sets:
        if name == "gemini-park-blind":
            sample += [(name, taxonomy, t, g) for t, g in examples]
    for name, taxonomy, text, gold in rng.sample(unknown_pool, 16):
        sample.append((name + "-unknown", taxonomy, text, gold))
        used.add((name, text))
    assert len(sample) == 400, len(sample)
    return sample, used


def build_pilot(sets, used):
    rng = random.Random(SEED + 1)
    pilot = []
    for name, taxonomy, examples in sets:
        if name == "gemini-park-blind":
            continue
        known = [(t, g) for t, g in examples
                 if g and (name, t) not in used]
        pilot += [(name, taxonomy, t, g)
                  for t, g in rng.sample(known, 6)]
    return pilot


def run_rows(model, sample):
    rows = []
    for name, taxonomy, text, gold in sample:
        t0 = time.perf_counter()
        ranked, top, second, nb, seq_lens = model.predict(taxonomy, text)
        ms = (time.perf_counter() - t0) * 1000
        rows.append({"set": name, "text": text, "gold": gold,
                     "ranked": ranked, "top_score": top,
                     "second_score": second, "decision": None,
                     "ms": ms, "batches": nb, "seq_lens": seq_lens})
    return rows


def summarize(rows, label):
    known = [r for r in rows if r["gold"]]
    blind = [r for r in known if r["set"] == "gemini-park-blind"]
    lat = sorted(r["ms"] for r in rows)

    def pct(p):
        return lat[min(len(lat) - 1, int(p * len(lat)))]

    top1 = np.mean([r["ranked"][:1] == [r["gold"]] for r in known])
    top5 = np.mean([r["gold"] in r["ranked"][:5] for r in known])
    print(f"\n== {label}: n={len(rows)} known={len(known)} "
          f"top1={top1:.3f} top5={top5:.3f} "
          f"P50={pct(0.5):.1f}ms P95={pct(0.95):.1f}ms "
          f"P99={pct(0.99):.1f}ms")
    if blind:
        b1 = np.mean([r["ranked"][:1] == [r["gold"]] for r in blind])
        print(f"   blind top1={b1:.3f} (known n={len(blind)})")
    best = None
    for t in np.arange(0.05, 0.96, 0.05):
        for margin in (0.0, 0.03, 0.05, 0.10):
            direct = [r for r in rows
                      if r["ranked"][0] != UNKNOWN
                      and r["top_score"] >= t
                      and r["top_score"] - r["second_score"] >= margin]
            dk = [r for r in direct if r["gold"]]
            if not dk:
                continue
            correct = sum(r["ranked"][:1] == [r["gold"]] for r in dk)
            prec_k = correct / len(dk)
            prec_all = correct / len(direct)
            share = len(direct) / len(rows)
            if prec_k >= 0.95 and (best is None or share > best[0]):
                best = (share, prec_k, prec_all, float(t), margin,
                        len(direct) - len(dk))
    if best:
        print(f"   direct best@prec_known>=0.95: share={best[0]:.3f} "
              f"prec_known={best[1]:.3f} prec_strict={best[2]:.3f} "
              f"t>={best[3]:.2f} margin>={best[4]} "
              f"unknown_direct={best[5]}")
    else:
        print("   direct: no threshold reaches prec_known>=0.95")
    for t, margin in [(0.5, 0.05), (0.7, 0.05), (0.8, 0.05),
                      (0.9, 0.05), (0.95, 0.03)]:
        direct = [r for r in rows if r["ranked"][0] != UNKNOWN
                  and r["top_score"] >= t
                  and r["top_score"] - r["second_score"] >= margin]
        dk = [r for r in direct if r["gold"]]
        correct = sum(r["ranked"][:1] == [r["gold"]] for r in dk)
        print(f"   direct>={t} margin>={margin}: "
              f"share={len(direct)/len(rows):.3f} "
              f"prec_known={correct/max(len(dk),1):.3f} "
              f"prec_strict={correct/max(len(direct),1):.3f} "
              f"unknown_direct={len(direct)-len(dk)}")
    return {"top1": float(top1), "top5": float(top5),
            "p50_ms": pct(0.5), "p95_ms": pct(0.95),
            "p99_ms": pct(0.99),
            "blind_top1": float(np.mean(
                [r["ranked"][:1] == [r["gold"]] for r in blind]))
            if blind else None,
            "direct_best": best}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    cap = int(os.environ.get("GLINER_CAP", "24"))
    fmt = int(os.environ.get("GLINER_FORMAT", "1"))
    threads = int(os.environ.get("GLINER_THREADS", "4"))
    print(f"rss_start={rss_mb():.0f}MB cap={cap} fmt={fmt} "
          f"threads={threads}", flush=True)
    sets = load_sets()
    sample, used = build_sample(sets)
    t0 = time.perf_counter()
    model = Gliner(cap=cap, fmt=fmt, threads=threads)
    print(f"session_load_s={time.perf_counter()-t0:.1f} "
          f"rss_after_load={rss_mb():.0f}MB peak={peak_mb():.0f}MB",
          flush=True)
    name, taxonomy, text, gold = sample[0]
    model.predict(taxonomy, text)
    print(f"rss_after_warmup={rss_mb():.0f}MB peak={peak_mb():.0f}MB",
          flush=True)
    if args.pilot:
        rows = run_rows(model, build_pilot(sets, used))
        summarize(rows, f"pilot cap={cap} fmt={fmt}")
        print(f"rss_end={rss_mb():.0f}MB peak={peak_mb():.0f}MB "
              f"batches/query={np.mean([r['batches'] for r in rows]):.2f} "
              f"seq_len_mean={np.mean([s for r in rows for s in r['seq_lens']]):.0f}")
        return
    rows = run_rows(model, sample)
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = summarize(rows, f"gliner cap={cap} fmt={fmt}")
    report("gliner (report口径)", rows)
    print(json.dumps(summary, ensure_ascii=False))
    print(f"rss_end={rss_mb():.0f}MB peak={peak_mb():.0f}MB "
          f"batches/query={np.mean([r['batches'] for r in rows]):.2f} "
          f"seq_len_mean={np.mean([s for r in rows for s in r['seq_lens']]):.0f} "
          f"seq_len_max={max(s for r in rows for s in r['seq_lens'])}")
    for name in sorted({r["set"] for r in rows}):
        sub = [r for r in rows if r["set"] == name and r["gold"]]
        if sub:
            print(f"  [{name}] n_known={len(sub)} top1="
                  f"{np.mean([r['ranked'][:1]==[r['gold']] for r in sub]):.3f}")


if __name__ == "__main__":
    main()
