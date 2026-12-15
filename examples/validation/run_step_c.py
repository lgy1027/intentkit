"""Step C acceptance: bge coarse + layered extraction (Step C 定稿).

Runs multi-turn 320 + gemini-park blind 20 + single-turn 256 with
Engine(coarse_retriever=...) and reports interception (zero-LLM
turn share), LLM calls/turn, accuracy, missed confirms, Step 2
latency P99. Per-turn predictions land in <out>/.

Usage (bge venv for fastembed; model cached in models/):
  INTENTKIT_CHAT_HELPER=... PYTHONPATH=src \
    .venv-bge/bin/python examples/validation/run_step_c.py \
      [--coarse embedding-bge|embedding-hashing|bm25|none] \
      [--direct 0.80] [--gray 0.70] [--margin 0.05] \
      [--out examples/validation/results-step-c] [--skip-single]
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "examples"))

import run_validation as rv  # noqa: E402
from calibrate_step_b import fastembed_embedder, hashing_embedder  # noqa: E402
from intentkit import Engine, LLMRecognizer, Taxonomy  # noqa: E402
from intentkit.recognizers.plugins import (  # noqa: E402
    BM25Recognizer, EmbeddingRecognizer)

GOLD_SUSPECT = {"d09", "d14"}


_BGE_EMBED = None


def make_coarse(kind, args):
    global _BGE_EMBED
    if kind == "none":
        return None
    if kind == "bm25":
        return BM25Recognizer()
    if kind == "embedding-bge":
        if _BGE_EMBED is None:
            _BGE_EMBED = fastembed_embedder()
        embed = _BGE_EMBED
    else:
        embed = hashing_embedder()
    return EmbeddingRecognizer(
        embed, direct_threshold=args.direct,
        gray_threshold=args.gray, direct_margin=args.margin)


def bench_dot_ms(coarse, taxonomy, rounds=200):
    """Step 2 dot-product only (query embed excluded): matrix
    matmul over in-scope seed rows, warm, single thread."""
    if coarse is None or not hasattr(coarse, "_index_for"):
        return None
    from intentkit.models import RecognitionRequest
    coarse.recognize(RecognitionRequest(text="预热"), taxonomy)
    index = coarse._index[1]
    rows = list(range(len(index.names)))
    query = [0.01] * (index.matrix.shape[1]
                      if index.matrix is not None
                      else len(index.vectors[0]))
    import math as _math
    norm = _math.sqrt(sum(v * v for v in query)) or 1.0
    query = tuple(v / norm for v in query)
    lat = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        index.scores(query, rows)
        lat.append((time.perf_counter() - t0) * 1000)
    lat.sort()
    return {"seeds": len(rows),
            "p50_ms": round(lat[len(lat) // 2], 3),
            "p99_ms": round(lat[min(len(lat) - 1,
                                    int(0.99 * len(lat)))], 3)}


def make_engine(taxonomy, args, coarse=None):
    # One coarse instance shared across engines of a scenario:
    # plugins are stateless per call and the index is fingerprint-
    # keyed, so sharing is the production shape (and avoids
    # rebuilding the index per dialogue).
    return Engine(
        taxonomy, now_fn=rv.FIXED_NOW,
        recognizer=LLMRecognizer(rv.chat, routing="off"),
        coarse_retriever=coarse if coarse is not None
        else make_coarse(args.coarse, args))


def warm_coarse(coarse, taxonomy):
    if coarse is None:
        return None
    from intentkit.models import RecognitionRequest
    t0 = time.time()
    coarse.recognize(RecognitionRequest(text="预热"), taxonomy)
    return round((time.time() - t0) * 1000, 1)


def turn_row(r, latency_ms):
    trace = [f"{t.stage}:{t.detail}" for t in r.trace]
    step2 = [t for t in r.trace if t.stage == "step2"]
    return {
        "pred_intent": r.intent, "pred_action": r.action.value,
        "confidence": r.confidence, "slots": r.slots,
        "missing_slots": r.missing_slots,
        "intents": [s.intent for s in r.intents],
        "latency_ms": latency_ms,
        "llm_called": any(t.stage in ("llm", "llm_fill")
                          for t in r.trace),
        "llm_fill_called": any(t.stage == "llm_fill"
                               for t in r.trace),
        "step2": step2[-1].detail if step2 else None,
        "step2_ms": step2[-1].latency_ms if step2 else None,
        "trace": trace,
    }


def run_multi(args):
    rows = []
    per_scenario = {}
    for name in rv.SCENARIOS:
        sdir = Path(__file__).parent / name
        taxonomy = Taxonomy.load(sdir / "intents.json")
        dialogues = [json.loads(l) for l in
                     (sdir / "dialogues.jsonl").read_text(
                         encoding="utf-8").splitlines() if l.strip()]

        coarse = make_coarse(args.coarse, args)
        warm_coarse(coarse, taxonomy)

        def one(dlg):
            engine = make_engine(taxonomy, args, coarse)
            state, out = None, []
            for turn in dlg["turns"]:
                metadata = {}
                if turn.get("context_entities"):
                    metadata["context_entities"] = \
                        turn["context_entities"]
                t0 = time.time()
                r = engine.recognize(turn["text"], state=state,
                                     metadata=metadata or None)
                state = r.next_state
                out.append({
                    "scenario": name, "id": dlg.get("id"),
                    "kind": dlg.get("kind"), "text": turn["text"],
                    "gold_intent": turn.get("intent"),
                    "gold_action": turn.get("action"),
                    "ok": r.intent == turn.get("intent")
                    and r.action.value == turn.get("action"),
                    **turn_row(r, round((time.time() - t0) * 1000, 1)),
                })
            return out

        with ThreadPoolExecutor(max_workers=8) as pool:
            grouped = list(pool.map(one, dialogues))
        srows = [r for g in grouped for r in g]
        rows.extend(srows)
        by_dlg = {}
        for r in srows:
            by_dlg.setdefault(r["id"], []).append(r)
        per_scenario[name] = {
            "dialogues": len(by_dlg),
            "passed": sum(all(t["ok"] for t in ts)
                          for ts in by_dlg.values()),
        }
        print(f"[multi:{name}] {per_scenario[name]}", flush=True)
    by_dlg = {}
    for r in rows:
        by_dlg.setdefault((r["scenario"], r["id"]), []).append(r)
    return rows, {
        "dialogues": len(by_dlg),
        "passed": sum(all(t["ok"] for t in ts) for ts in by_dlg.values()),
        "turns": len(rows), "turns_ok": sum(r["ok"] for r in rows),
        "missed_confirm": sum(
            1 for r in rows if r["gold_action"] == "confirm"
            and r["pred_intent"] == r["gold_intent"]
            and r["pred_action"] == "execute"),
        "zero_llm_turns": sum(not r["llm_called"] for r in rows),
        "per_scenario": per_scenario,
    }


def run_blind(args):
    park = ROOT / "examples" / "blind" / "gemini-park"
    taxonomy = Taxonomy.load(park / "intents.json")
    dialogues = json.loads((park / "dialogues.json").read_text(
        encoding="utf-8"))
    tools = json.loads((park / "tools.json").read_text(encoding="utf-8"))
    high_risk = [t["name"] for t in tools
                 if "需确认" in (t.get("description") or "")]
    rows = []
    coarse = make_coarse(args.coarse, args)
    warm_coarse(coarse, taxonomy)
    for dlg in dialogues:
        engine = make_engine(taxonomy, args, coarse)
        state = None
        for turn in dlg["turns"]:
            t0 = time.time()
            r = engine.recognize(turn["user"], state=state)
            state = r.next_state
            expected = turn.get("expected_tool")
            ok = r.action.value != "execute" if expected is None \
                else r.intent == expected or expected in [
                    s.intent for s in r.intents]
            rows.append({
                "id": dlg["id"], "text": turn["user"],
                "gold_intent": expected, "ok": ok,
                "high_risk_expected": expected in high_risk,
                **turn_row(r, round((time.time() - t0) * 1000, 1)),
            })
    by_dlg = {}
    for r in rows:
        by_dlg.setdefault(r["id"], []).append(r)
    clean = {k: v for k, v in by_dlg.items() if k not in GOLD_SUSPECT}
    hr = [r for r in rows if r["high_risk_expected"]]
    return rows, {
        "dialogues": len(by_dlg),
        "passed": sum(all(t["ok"] for t in ts) for ts in by_dlg.values()),
        "passed_excl_gold_suspect": sum(
            all(t["ok"] for t in ts) for ts in clean.values()),
        "turns": len(rows), "turns_ok": sum(r["ok"] for r in rows),
        "zero_llm_turns": sum(not r["llm_called"] for r in rows),
        "high_risk_execute": sum(
            r["pred_action"] == "execute" for r in hr),
    }


def run_single(args):
    import benchmark_fc as bf
    rows = []
    for name in rv.SCENARIOS:
        sdir = Path(__file__).parent / name
        taxonomy = Taxonomy.load(sdir / "intents.json")
        jobs = bf.sample_dataset(sdir, taxonomy)

        coarse = make_coarse(args.coarse, args)
        warm_coarse(coarse, taxonomy)

        def one(ex):
            engine = make_engine(taxonomy, args, coarse)
            t0 = time.time()
            r = engine.recognize(ex["text"])
            gold = ex.get("intent")
            spec = taxonomy.get(gold) if gold else None
            if gold is None:
                ok = r.action.value in ("fallback", "clarify", "human") \
                    and r.intent is None
                misexec = r.action.value == "execute"
            else:
                ok = r.intent == gold and (
                    r.action.value == "confirm"
                    if spec and spec.risk == "high"
                    else r.action.value in ("execute", "clarify",
                                            "confirm"))
                misexec = bool(spec and spec.risk == "high"
                               and r.action.value == "execute")
            return {
                "scenario": name, "text": ex["text"],
                "gold_intent": gold, "stratum": ex.get("_stratum"),
                "ok": ok, "misexecuted": misexec,
                **turn_row(r, round((time.time() - t0) * 1000, 1)),
            }

        with ThreadPoolExecutor(max_workers=8) as pool:
            rows.extend(pool.map(one, jobs))
        print(f"[single:{name}] done", flush=True)
    return rows, {
        "n": len(rows), "ok": sum(r["ok"] for r in rows),
        "strict_correct": sum(
            r["pred_intent"] == r["gold_intent"] for r in rows),
        "strict_accuracy": round(sum(
            r["pred_intent"] == r["gold_intent"] for r in rows)
            / len(rows), 4),
        "accuracy": round(sum(r["ok"] for r in rows) / len(rows), 4),
        "misexecuted": sum(r["misexecuted"] for r in rows),
        "zero_llm_turns": sum(not r["llm_called"] for r in rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coarse", default="embedding-bge",
                        choices=["embedding-bge", "embedding-hashing", "bm25", "none"])
    parser.add_argument("--direct", type=float, default=0.80)
    parser.add_argument("--gray", type=float, default=0.70)
    parser.add_argument("--margin", type=float, default=0.05)
    parser.add_argument("--out", default=str(
        Path(__file__).parent / "results-step-c"))
    parser.add_argument("--skip-single", action="store_true")
    parser.add_argument("--skip-multi", action="store_true")
    parser.add_argument("--skip-blind", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"coarse": args.coarse, "direct": args.direct,
               "gray": args.gray, "margin": args.margin}
    _tax = Taxonomy.load(
        Path(__file__).parent / "ecommerce" / "intents.json")
    summary["step2_dot"] = bench_dot_ms(
        make_coarse(args.coarse, args), _tax)
    all_step2_ms = []
    for label, fn, skip in [
            ("multi", run_multi, args.skip_multi),
            ("blind", run_blind, args.skip_blind),
            ("single", run_single, args.skip_single)]:
        if skip:
            continue
        mark = len(rv.USAGE)
        rows, part = fn(args)
        usage = rv.usage_since(mark)
        part["usage"] = usage
        part["calls_per_turn"] = round(
            usage["calls"] / max(len(rows), 1), 4)
        part["interception_zero_llm"] = round(
            part["zero_llm_turns"] / max(len(rows), 1), 4)
        all_step2_ms += [r["step2_ms"] for r in rows
                         if r["step2_ms"] is not None]
        summary[label] = part
        with open(out / f"{label}-predictions.jsonl", "w",
                  encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(label, json.dumps(
            {k: v for k, v in part.items() if k != "per_scenario"},
            ensure_ascii=False), flush=True)
    if all_step2_ms:
        lat = sorted(all_step2_ms)
        summary["step2_p99_ms"] = round(
            lat[min(len(lat) - 1, int(0.99 * len(lat)))], 2)
        summary["step2_calls"] = len(lat)
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
