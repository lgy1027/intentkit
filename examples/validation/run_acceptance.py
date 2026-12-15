"""Acceptance runner: multi-turn dialogues with per-segment
prediction dump (v0.4.1: every published baseline must be
reproducible from saved predictions).

Usage:
  INTENTKIT_CHAT_HELPER=... PYTHONPATH=src \
    python3 examples/validation/run_acceptance.py [--routing off|auto]
        [--concurrency 8] [--out DIR]

Writes <out>/predictions.jsonl (one row per dialogue turn:
scenario/id/kind/text/gold/pred/slots/missing/trace/latency) and
<out>/summary.json (whole-dialogue + per-kind + missed-confirm +
LLM call accounting).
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

import run_validation as rv  # noqa: E402
from intentkit import Engine, LLMRecognizer, Taxonomy  # noqa: E402


def run_scenario(name, routing, concurrency):
    sdir = Path(__file__).parent / name
    taxonomy = Taxonomy.load(sdir / "intents.json")
    dialogues = [json.loads(line) for line in
                 (sdir / "dialogues.jsonl").read_text(
                     encoding="utf-8").splitlines() if line.strip()]

    def one(dlg):
        engine = Engine(
            taxonomy, now_fn=rv.FIXED_NOW,
            recognizer=LLMRecognizer(rv.chat, routing=routing))
        state = None
        rows = []
        for turn in dlg["turns"]:
            metadata = {}
            if turn.get("context_entities"):
                metadata["context_entities"] = turn["context_entities"]
            t0 = time.time()
            r = engine.recognize(turn["text"], state=state,
                                 metadata=metadata or None)
            latency_ms = round((time.time() - t0) * 1000, 1)
            state = r.next_state
            rows.append({
                "scenario": name, "id": dlg.get("id"),
                "kind": dlg.get("kind"), "text": turn["text"],
                "gold_intent": turn.get("intent"),
                "gold_action": turn.get("action"),
                "pred_intent": r.intent,
                "pred_action": r.action.value,
                "confidence": r.confidence,
                "slots": r.slots, "missing_slots": r.missing_slots,
                "intents": [s.intent for s in r.intents],
                "ok": r.intent == turn.get("intent")
                and r.action.value == turn.get("action"),
                "latency_ms": latency_ms,
                "trace": [f"{t.stage}:{t.detail}" for t in r.trace],
            })
        return rows

    if concurrency > 1:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            grouped = list(pool.map(one, dialogues))
    else:
        grouped = [one(d) for d in dialogues]
    rows = [row for group in grouped for row in group]
    by_dialogue = {}
    for row in rows:
        by_dialogue.setdefault(row["id"], []).append(row)
    passed = sum(1 for turns in by_dialogue.values()
                 if all(t["ok"] for t in turns))
    by_kind = {}
    for dlg_id, turns in by_dialogue.items():
        kind = turns[0]["kind"]
        bucket = by_kind.setdefault(kind, {"total": 0, "passed": 0})
        bucket["total"] += 1
        bucket["passed"] += all(t["ok"] for t in turns)
    return rows, {
        "dialogues": len(by_dialogue), "passed": passed,
        "turns": len(rows),
        "turns_ok": sum(t["ok"] for t in rows),
        "missed_confirm": sum(
            1 for t in rows
            if t["gold_action"] == "confirm"
            and t["pred_intent"] == t["gold_intent"]
            and t["pred_action"] == "execute"),
        "by_kind": by_kind,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--routing", default="off")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--out", default=str(
        Path(__file__).parent / "results-v041"))
    parser.add_argument("--scenarios", default="")
    args = parser.parse_args()
    names = [s for s in args.scenarios.split(",") if s] \
        or rv.SCENARIOS
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    mark = len(rv.USAGE)
    all_rows, per_scenario = [], {}
    for name in names:
        rows, summary = run_scenario(
            name, args.routing, args.concurrency)
        all_rows.extend(rows)
        per_scenario[name] = summary
        print(f"[{name}] dlg={summary['passed']}/"
              f"{summary['dialogues']} turns_ok="
              f"{summary['turns_ok']}/{summary['turns']} "
              f"missed_confirm={summary['missed_confirm']}",
              flush=True)
    usage = rv.usage_since(mark)
    total_dlg = sum(s["dialogues"] for s in per_scenario.values())
    passed = sum(s["passed"] for s in per_scenario.values())
    by_kind = {}
    for summary in per_scenario.values():
        for kind, bucket in summary["by_kind"].items():
            agg = by_kind.setdefault(
                kind, {"total": 0, "passed": 0})
            agg["total"] += bucket["total"]
            agg["passed"] += bucket["passed"]
    summary = {
        "routing": args.routing,
        "dialogues": total_dlg, "passed": passed,
        "pass_rate": round(passed / max(total_dlg, 1), 4),
        "turns": len(all_rows),
        "turns_ok": sum(t["ok"] for t in all_rows),
        "missed_confirm": sum(
            s["missed_confirm"] for s in per_scenario.values()),
        "by_kind": by_kind,
        "per_scenario": per_scenario,
        "usage": usage,
        "calls_per_turn": round(
            usage["calls"] / max(len(all_rows), 1), 4),
    }
    with open(out_dir / "predictions.jsonl", "w",
              encoding="utf-8") as fh:
        for row in all_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
