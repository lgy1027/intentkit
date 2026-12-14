"""P95 slow-request diagnosis (diagnosis only, no optimization).

Reproduces the benchmark latency subset (8 scenarios x 2 regular +
1 high-risk + 1 unknown = 32 single-turn requests, same seed/strata
as benchmark_fc.py) on ik_routed and ik_full, plus 6 compound
requests on ik_routed (benchmark excluded compounds; production
P95 does not). Every LLM call is instrumented: kind (routing /
classify / pending), latency, prompt/completion/cache tokens, and a
prefix fingerprint (system + first 512 chars of user prompt) so
prefix-cache stability can be audited per request.

Output: JSON bill per request + Top-10 slowest summary on stdout.
Findings are written up in docs/P95-DIAGNOSIS.md; this script makes
no behaviour change.

Usage:
  INTENTKIT_CHAT_HELPER=/path/to/chat.py \
  PYTHONPATH=src python3 examples/diagnose_p95.py --out /tmp/p95.json
"""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from intentkit import Engine, LLMRecognizer, Taxonomy  # noqa: E402
from intentkit.recognizers.llm import (  # noqa: E402
    PENDING_SYSTEM_PROMPT,
    ROUTING_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
)

HELPER = Path(os.environ.get("INTENTKIT_CHAT_HELPER", ""))
SCENARIOS = ["ecommerce", "office", "smart_home", "finance",
             "assistant", "medical", "travel", "devops"]
SEED = 20261214
FIXED_NOW = lambda: datetime(2026, 12, 13, 9, 0)  # noqa: E731

CALLS: list[dict] = []


def _kind(system: str) -> str:
    if system == ROUTING_SYSTEM_PROMPT:
        return "routing"
    if system == PENDING_SYSTEM_PROMPT:
        return "pending"
    if system == SYSTEM_PROMPT:
        return "classify"
    return "other"


def chat(system: str, user: str) -> str:
    payload = {
        "model": "deepseek-flash",
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
    }
    prefix = hashlib.sha256(
        (system + "\n" + user[:512]).encode()).hexdigest()[:12]
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(HELPER)],
        input=json.dumps(payload, ensure_ascii=False),
        capture_output=True, text=True, timeout=300)
    latency = time.perf_counter() - t0
    if proc.returncode != 0:
        CALLS.append({"kind": _kind(system), "error": proc.stderr[-200:],
                      "latency_s": round(latency, 3), "prefix": prefix})
        raise RuntimeError(proc.stderr[-400:])
    data = json.loads(proc.stdout)
    usage = data.get("usage") or {}
    content = data["choices"][0]["message"]["content"]
    CALLS.append({
        "kind": _kind(system),
        "latency_s": round(latency, 3),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "cache_hit_tokens": usage.get("prompt_cache_hit_tokens"),
        "cache_miss_tokens": usage.get("prompt_cache_miss_tokens"),
        "user_chars": len(user),
        "prefix": prefix,
        "json_ok": _json_ok(content),
    })
    return content


def _json_ok(content: str) -> bool:
    try:
        json.loads(content)
        return True
    except Exception:
        return False


def load_scenario(name: str):
    sdir = ROOT / "examples" / "validation" / name
    taxonomy = Taxonomy.load(sdir / "intents.json")
    rows = [json.loads(line) for line in
            (sdir / "dataset.jsonl").read_text(encoding="utf-8")
            .splitlines() if line.strip()]
    return taxonomy, rows


def latency_sample(name: str, taxonomy, rows):
    """Same strata/seed discipline as benchmark_fc.sample_dataset,
    then its latency subset: first 2 regular + 1 high + 1 unknown
    of the shuffled 32 (benchmark picks by stratum from its jobs;
    here we re-derive deterministically)."""
    single = [r for r in rows if not r.get("intents")]
    rng = random.Random(SEED)
    pools = {"unknown": [], "high": [], "regular": []}
    for r in single:
        if r.get("intent") is None:
            pools["unknown"].append(r)
        elif taxonomy.get(r["intent"]) and \
                taxonomy.get(r["intent"]).risk == "high":
            pools["high"].append(r)
        else:
            pools["regular"].append(r)
    picked = []
    for stratum, n in (("regular", 20), ("high", 8), ("unknown", 4)):
        pool = pools[stratum][:]
        rng.shuffle(pool)
        if len(pool) < n:
            pool = (pool * (n // len(pool) + 1))[:n]
        picked.extend({**r, "_stratum": stratum} for r in pool[:n])
    rng.shuffle(picked)
    subset, counts = [], {"regular": 0, "high": 0, "unknown": 0}
    want = {"regular": 2, "high": 1, "unknown": 1}
    for r in picked:
        if counts[r["_stratum"]] < want[r["_stratum"]]:
            subset.append(r)
            counts[r["_stratum"]] += 1
    return subset


def run_request(engine, scenario, row, arm):
    mark = len(CALLS)
    t0 = time.perf_counter()
    result = engine.recognize(row["text"])
    total = time.perf_counter() - t0
    calls = CALLS[mark:]
    trace = [{"stage": t.stage, "detail": t.detail,
              "latency_ms": t.latency_ms} for t in result.trace]
    details = " | ".join(t["detail"] for t in trace)
    return {
        "arm": arm,
        "scenario": scenario,
        "stratum": row.get("_stratum", "compound"),
        "text": row["text"],
        "gold": row.get("intent"),
        "pred": result.intent,
        "action": result.action.value,
        "total_s": round(total, 3),
        "llm_calls": len(calls),
        "calls": calls,
        "trace": trace,
        "flags": {
            "routing_fallback_full": "full prompt" in details,
            "stage2_doubt": "stage2 doubt" in details,
            "residual_probe": "residual" in details,
            "json_parse_fail": any(
                not c.get("json_ok", True) for c in calls),
            "call_error": any("error" in c for c in calls),
        },
    }


def percentile(values, q):
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/tmp/p95-diagnosis.json")
    args = parser.parse_args()
    if not HELPER.exists():
        raise SystemExit("set INTENTKIT_CHAT_HELPER to the chat helper")

    bills = []
    for name in SCENARIOS:
        taxonomy, rows = load_scenario(name)
        subset = latency_sample(name, taxonomy, rows)
        for arm, routing in (("ik_routed", "auto"), ("ik_full", "off")):
            engine = Engine(
                taxonomy,
                recognizer=LLMRecognizer(chat, routing=routing),
                now_fn=FIXED_NOW)
            for row in subset:
                bill = run_request(engine, name, row, arm)
                bills.append(bill)
                print(f"{arm} {name} {bill['stratum']} "
                      f"{bill['total_s']}s calls={bill['llm_calls']} "
                      f"{row['text'][:30]}", flush=True)
    # Compound requests (routed only): production tail the
    # benchmark excluded.
    compound_rows = []
    for name in SCENARIOS:
        taxonomy, rows = load_scenario(name)
        for r in rows:
            if r.get("intents"):
                compound_rows.append((name, taxonomy, r))
    rng = random.Random(SEED)
    rng.shuffle(compound_rows)
    for name, taxonomy, row in compound_rows[:6]:
        engine = Engine(
            taxonomy,
            recognizer=LLMRecognizer(chat, routing="auto"),
            now_fn=FIXED_NOW)
        bill = run_request(engine, name, row, "ik_routed_compound")
        bills.append(bill)
        print(f"compound {name} {bill['total_s']}s "
              f"calls={bill['llm_calls']} {row['text'][:30]}",
              flush=True)

    Path(args.out).write_text(
        json.dumps(bills, ensure_ascii=False, indent=1),
        encoding="utf-8")
    for arm in ("ik_routed", "ik_full", "ik_routed_compound"):
        rows = [b for b in bills if b["arm"] == arm]
        lat = [b["total_s"] for b in rows]
        print(f"\n{arm}: n={len(rows)} P50={percentile(lat, .5):.2f}s "
              f"P95={percentile(lat, .95):.2f}s max={max(lat):.2f}s "
              f"calls/req={sum(b['llm_calls'] for b in rows)/len(rows):.2f}")
    print("\nTop10 slowest:")
    for b in sorted(bills, key=lambda x: -x["total_s"])[:10]:
        kinds = "+".join(c["kind"] for c in b["calls"]) or "rule-only"
        print(f"{b['total_s']:6.2f}s {b['arm']:18s} {b['scenario']:12s} "
              f"{b['stratum']:9s} calls={b['llm_calls']} [{kinds}] "
              f"flags={[k for k, v in b['flags'].items() if v]} "
              f"{b['text'][:40]}")
    print(f"\nbills -> {args.out}")


if __name__ == "__main__":
    main()
