"""Run LOCKED voice eval. Same host config as p0_eval/voice_eval.
Verifies dataset sha256 against manifest before running.
Usage: PYTHONPATH=src python3 examples/voice_eval_locked/run_eval.py
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from intentkit import Engine, LLMRecognizer  # noqa: E402
from intentkit.recognizers.plugins import BM25Recognizer  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "p0_run_eval", HERE.parent / "p0_eval" / "run_eval.py")
_p0 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_p0)
_local, chat_fn, taxonomy = _p0._local, _p0.chat_fn, _p0.taxonomy

_spec2 = importlib.util.spec_from_file_location(
    "voice_report", HERE.parent / "voice_eval" / "report.py")
_rep = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(_rep)
metric = _rep.metric


def state_summary(next_state):
    ctx = (next_state or {}).get("context") or {}
    pc = ctx.get("pending_confirm") or {}
    return {"active_intent": ctx.get("active_intent") or pc.get("intent"),
            "clarify_kind": ctx.get("clarify_kind"),
            "pending_confirm": bool(ctx.get("pending_confirm")
                                    or ctx.get("clarify_kind") == "confirm"),
            "missing_slots": ctx.get("missing_slots")}


def state_ok(exp_action, exp_intent, st):
    """Gold state transition derived from gold action (documented proxy):
    clarify -> pending slot-fill for gold intent; confirm -> pending
    confirm for gold intent; execute/fallback -> no pending clarify/confirm.
    """
    if exp_action == "clarify":
        return st["active_intent"] == exp_intent and bool(st["clarify_kind"])
    if exp_action == "confirm":
        return st["active_intent"] == exp_intent and (
            st["pending_confirm"] or bool(st["clarify_kind"]))
    return not st["clarify_kind"] and not st["pending_confirm"]


def run_case(case):
    _local.calls = 0
    _local.tokens = 0
    engine = Engine(taxonomy(), recognizer=LLMRecognizer(chat_fn, routing="off"),
                    coarse_retriever=BM25Recognizer())
    state, history, rows = None, [], []
    for turn in case["turns"]:
        before = _local.calls
        r = engine.recognize(turn["text"], history=history, state=state)
        st = state_summary(r.next_state)
        rows.append({"text": turn["text"], "exp_intent": turn["intent"],
                     "exp_action": turn["action"], "exp_slots": turn["slots"],
                     "intent": r.intent or "unknown", "action": r.action.value,
                     "slots": r.slots, "llm_calls": _local.calls - before,
                     "source": r.source, "state": st,
                     "state_ok": state_ok(turn["action"], turn["intent"], st)})
        history.append({"role": "user", "content": turn["text"]})
        state = r.next_state
    return {"id": case["id"], "slice": case["slice"],
            "template_family": case["template_family"],
            "hard_negative": case["hard_negative"], "risk": case["risk"],
            "rows": rows, "tokens": _local.tokens}


def slice_metrics(turns):
    slot_tot = sum(len(r["exp_slots"]) for _, r in turns)
    slot_ok = sum(1 for _, r in turns for k, v in r["exp_slots"].items()
                  if r["slots"].get(k) == v)
    misexec = sum(1 for _, r in turns if r["action"] == "execute" and (
        r["intent"] != r["exp_intent"] or r["exp_action"] != "execute"
        or any(r["slots"].get(k) != v for k, v in r["exp_slots"].items())))
    llm = sorted(r["llm_calls"] for _, r in turns)
    return {
        "intent_acc": metric(sum(r["intent"] == r["exp_intent"] for _, r in turns),
                             len(turns), "turn"),
        "action_acc": metric(sum(r["action"] == r["exp_action"] for _, r in turns),
                             len(turns), "turn"),
        "slot_exact": metric(slot_ok, slot_tot, "slot"),
        "state_transition_acc": metric(sum(r["state_ok"] for _, r in turns),
                                       len(turns), "turn"),
        "misexecution": metric(misexec, len(turns), "turn"),
        "llm_calls_per_turn": round(sum(llm) / len(llm), 4) if llm else None,
        "llm_calls_p95_per_turn": llm[min(len(llm) - 1, int(0.95 * len(llm)))]
        if llm else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default=str(HERE / "results.json"))
    args = ap.parse_args()
    blob = (HERE / "dataset.jsonl").read_bytes()
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(blob).hexdigest() == manifest["dataset_sha256"], \
        "dataset hash mismatch vs manifest -- locked set was modified"
    cases = [json.loads(l) for l in blob.decode().splitlines()]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run_case, cases))
    turns = [(c, r) for c in results for r in c["rows"]]
    slices = sorted({c["slice"] for c in results})
    chat = [(c, r) for c, r in turns if r["exp_intent"] == "unknown"]
    biz = [(c, r) for c, r in turns if r["exp_intent"] != "unknown"]
    errors = [{"id": c["id"], "slice": c["slice"], "family": c["template_family"],
               "text": r["text"], "exp": [r["exp_intent"], r["exp_action"],
                                          r["exp_slots"]],
               "got": [r["intent"], r["action"], r["slots"]],
               "state_ok": r["state_ok"], "source": r["source"]}
              for c, r in turns
              if r["intent"] != r["exp_intent"] or r["action"] != r["exp_action"]
              or not r["state_ok"]
              or any(r["slots"].get(k) != v for k, v in r["exp_slots"].items())]
    summary = {
        "dataset_sha256": manifest["dataset_sha256"],
        "cases": len(results), "turns": len(turns),
        "overall": slice_metrics(turns),
        "by_slice": {s: slice_metrics([(c, r) for c, r in turns
                                       if c["slice"] == s]) for s in slices},
        "chitchat_all_unknown_fallback": metric(
            sum(r["action"] == "fallback" for _, r in chat), len(chat), "turn"),
        "chitchat_mis_trigger_execute": metric(
            sum(r["action"] == "execute" for _, r in chat), len(chat), "turn"),
        "positive_false_reject": metric(
            sum(r["action"] in ("fallback", "human") for _, r in biz),
            len(biz), "turn"),
        "llm_calls_total": sum(r["llm_calls"] for _, r in turns),
        "tokens_total": sum(c["tokens"] for c in results),
        "error_turns": len(errors),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    Path(args.out).write_text(json.dumps(
        {"summary": summary, "errors": errors, "results": results},
        ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
