"""Offline recompute of voice_eval (dev/smoke) metrics from results.json.

No LLM calls. Every metric carries numerator/denominator/unit/slice and
95% Wilson CI. intent/action/slot reported separately; state transition
was not captured in the dev run and is reported as not-measured.
Usage: python3 examples/voice_eval/report.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).parent


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def metric(k, n, unit):
    return {"num": k, "den": n, "unit": unit,
            "rate": round(k / n, 4) if n else None, "ci95_wilson": wilson(k, n)}


def slice_metrics(turns):
    """turns: list of (case, row)."""
    slot_tot = sum(len(r["exp_slots"]) for _, r in turns)
    slot_ok = sum(1 for _, r in turns for kk, v in r["exp_slots"].items()
                  if r["slots"].get(kk) == v)
    misexec = sum(1 for _, r in turns if r["action"] == "execute" and (
        r["intent"] != r["exp_intent"] or r["exp_action"] != "execute"
        or any(r["slots"].get(kk) != v for kk, v in r["exp_slots"].items())))
    llm = sorted(r["llm_calls"] for _, r in turns)
    return {
        "intent_acc": metric(sum(r["intent"] == r["exp_intent"] for _, r in turns),
                             len(turns), "turn"),
        "action_acc": metric(sum(r["action"] == r["exp_action"] for _, r in turns),
                             len(turns), "turn"),
        "slot_exact": metric(slot_ok, slot_tot, "slot"),
        "misexecution": metric(misexec, len(turns), "turn"),
        "llm_calls_per_turn": round(sum(llm) / len(llm), 4) if llm else None,
        "llm_calls_p95_per_turn": llm[min(len(llm) - 1, int(0.95 * len(llm)))] if llm else None,
        "state_transition_acc": "not_measured_in_dev_run (next_state not captured)",
    }


def main():
    data = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    results = data["results"]
    turns = [(c, r) for c in results for r in c["rows"]]
    chat_bucket = [(c, r) for c, r in turns if c["bucket"] == "chitchat"]
    chat_all = [(c, r) for c, r in turns if r["exp_intent"] == "unknown"]
    hard = [(c, r) for c, r in chat_all if c["hard_negative"]]
    biz = [(c, r) for c, r in turns if r["exp_intent"] != "unknown"]
    last = [(c, c["rows"][-1]) for c in results]
    report = {
        "dataset_role": "dev/smoke (NOT locked eval; do not claim release-grade)",
        "cases": len(results), "turns": len(turns),
        "composition_by_case": {b: sum(c["bucket"] == b for c in results)
                                for b in ("single", "multi", "chitchat")},
        "composition_by_turn": {b: sum(1 for c, _ in turns if c["bucket"] == b)
                                for b in ("single", "multi", "chitchat")},
        "overall": slice_metrics(turns),
        "by_bucket": {b: slice_metrics([(c, r) for c, r in turns if c["bucket"] == b])
                      for b in ("single", "multi", "chitchat")},
        "chitchat_bucket_fallback": metric(
            sum(r["action"] == "fallback" for _, r in chat_bucket),
            len(chat_bucket), "turn"),
        "chitchat_all_unknown_turns_fallback": metric(
            sum(r["action"] == "fallback" for _, r in chat_all),
            len(chat_all), "turn"),
        "chitchat_note": "62 = 60 chitchat-bucket turns + 2 multi-turn interlude "
                         "turns with gold unknown; bucket-only rate is 57/60.",
        "hard_negative_mis_trigger": metric(
            sum(r["action"] != "fallback" for _, r in hard), len(hard), "turn"),
        "chitchat_mis_trigger_execute": metric(
            sum(r["action"] == "execute" for _, r in chat_all),
            len(chat_all), "turn"),
        "chitchat_short_circuit_zero_llm": metric(
            sum(1 for _, r in chat_all
                if r["llm_calls"] == 0 and r["action"] == "fallback"),
            len(chat_all), "turn"),
        "positive_false_reject": metric(
            sum(r["action"] in ("fallback", "human") for _, r in biz),
            len(biz), "turn"),
        "final_turn_slot_exact": slice_metrics(last)["slot_exact"],
        "llm_calls_total": sum(r["llm_calls"] for _, r in turns),
        "tokens_total": sum(c["tokens"] for c in results),
    }
    (HERE / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
