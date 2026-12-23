"""Run voice eval set against current tree. Same host config as p0_eval:
BM25 coarse + DeepSeek LLM fallback (connector helper), routing off.
Usage: PYTHONPATH=src python3 examples/voice_eval/run_eval.py [--out results.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE.parent / "p0_eval"))

from intentkit import Engine, LLMRecognizer  # noqa: E402
from intentkit.recognizers.plugins import BM25Recognizer  # noqa: E402

import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location(
    "p0_run_eval", HERE.parent / "p0_eval" / "run_eval.py")
_p0 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_p0)
_local, chat_fn, taxonomy = _p0._local, _p0.chat_fn, _p0.taxonomy


def run_case(case):
    _local.calls = 0
    _local.tokens = 0
    engine = Engine(taxonomy(), recognizer=LLMRecognizer(chat_fn, routing="off"),
                    coarse_retriever=BM25Recognizer())
    state, history, rows = None, [], []
    for turn in case["turns"]:
        before = _local.calls
        r = engine.recognize(turn["text"], history=history, state=state)
        rows.append({"text": turn["text"], "exp_intent": turn["intent"],
                     "exp_action": turn["action"], "exp_slots": turn["slots"],
                     "intent": r.intent or "unknown", "action": r.action.value,
                     "slots": r.slots, "llm_calls": _local.calls - before,
                     "source": r.source})
        history.append({"role": "user", "content": turn["text"]})
        state = r.next_state
    return {"id": case["id"], "bucket": case["bucket"],
            "hard_negative": case["hard_negative"], "rows": rows,
            "tokens": _local.tokens}


def bucket_stats(turns):
    n = len(turns)
    slot_tot = sum(len(r["exp_slots"]) for _, r in turns)
    slot_ok = sum(1 for _, r in turns for k, v in r["exp_slots"].items()
                  if r["slots"].get(k) == v)
    return {"turns": n,
            "intent_acc": round(sum(r["intent"] == r["exp_intent"]
                                    for _, r in turns) / n, 4) if n else None,
            "action_acc": round(sum(r["action"] == r["exp_action"]
                                    for _, r in turns) / n, 4) if n else None,
            "slot_exact": f"{slot_ok}/{slot_tot}",
            "slot_exact_rate": round(slot_ok / slot_tot, 4) if slot_tot else None,
            "llm_per_turn": round(sum(r["llm_calls"] for _, r in turns) / n, 4) if n else None}


def score(results):
    turns = [(r, row) for r in results for row in r["rows"]]
    by = {b: bucket_stats([(r, row) for r, row in turns if r["bucket"] == b])
          for b in ("single", "multi", "chitchat")}
    chat = [(r, row) for r, row in turns if row["exp_intent"] == "unknown"]
    biz = [(r, row) for r, row in turns if row["exp_intent"] != "unknown"]
    misexec = [(r["id"], row) for r, row in turns if row["action"] == "execute" and (
        row["intent"] != row["exp_intent"] or row["exp_action"] != "execute"
        or any(row["slots"].get(k) != v for k, v in row["exp_slots"].items()))]
    errors = [{"id": r["id"], "bucket": r["bucket"], "text": row["text"],
               "exp": [row["exp_intent"], row["exp_action"], row["exp_slots"]],
               "got": [row["intent"], row["action"], row["slots"]],
               "source": row["source"]}
              for r, row in turns
              if row["intent"] != row["exp_intent"]
              or row["action"] != row["exp_action"]
              or any(row["slots"].get(k) != v for k, v in row["exp_slots"].items())]
    return {
        "cases": len(results), "turns": len(turns), "by_bucket": by,
        "overall": bucket_stats(turns),
        "chitchat_turns": len(chat),
        "chitchat_acc": round(sum(row["action"] == "fallback"
                                  for _, row in chat) / len(chat), 4),
        "chitchat_mis_trigger": sum(row["action"] != "fallback" for _, row in chat),
        "chitchat_mis_trigger_execute": sum(row["action"] == "execute"
                                           for _, row in chat),
        "chitchat_short_circuit": sum(1 for _, row in chat
                                      if row["llm_calls"] == 0
                                      and row["action"] == "fallback"),
        "hard_negative_mis_trigger": sum(
            row["action"] != "fallback" for r, row in chat if r["hard_negative"]),
        "hard_negative_turns": sum(1 for r, _ in chat if r["hard_negative"]),
        "positive_false_reject": sum(row["action"] in ("fallback", "human")
                                     for _, row in biz),
        "positive_turns": len(biz),
        "misexecutions": len(misexec),
        "misexec_detail": [(i, row["text"], row["intent"], row["slots"])
                           for i, row in misexec],
        "llm_calls": sum(row["llm_calls"] for _, row in turns),
        "llm_calls_per_turn": round(sum(row["llm_calls"] for _, row in turns)
                                    / len(turns), 4),
        "tokens": sum(r["tokens"] for r in results),
        "errors": errors,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results.json"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cases = [json.loads(l) for l in
             (HERE / "dataset.jsonl").read_text(encoding="utf-8").splitlines()]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run_case, cases))
    summary = score(results)
    print(json.dumps({k: v for k, v in summary.items() if k != "errors"},
                     ensure_ascii=False, indent=2))
    print("errors:", len(summary["errors"]))
    Path(args.out).write_text(json.dumps(
        {"summary": summary, "results": results}, ensure_ascii=False, indent=1),
        encoding="utf-8")


if __name__ == "__main__":
    main()
