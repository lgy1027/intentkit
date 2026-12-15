"""Jev (TypeSafe) calibration on the Step B labeled sets.

Same sets/report as calibrate_step_b.py (n=2168) so numbers compare
directly with bge/hashing. Calls go through the custom.typesafe
credential surrogate; results cache to results-step-b/jev-rows.jsonl
(resumable, no repeat spend). Cost: $0.042/1M input tokens.
"""
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import add_surrogate_to_request, read_json_response  # noqa: E402
from calibrate_step_b import load_sets, report  # noqa: E402
from intentkit.models import RecognitionRequest  # noqa: E402
from intentkit.recognizers.plugins.decision import DecisionModelRecognizer  # noqa: E402

CACHE = ROOT / "examples/validation/results-step-b/jev-rows.jsonl"
usage = {"input": 0, "output": 0, "calls": 0}
lock = threading.Lock()


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise RuntimeError("redirect refused")


def jev_client(state, questions):
    payload = {"model": "jev-latest", "state": state, "questions": questions}
    req = urllib.request.Request(
        "https://api.typesafe.ai/v1/systemone",
        data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    add_surrogate_to_request(req, "custom.typesafe",
                             allowed_hosts=["api.typesafe.ai"])
    for attempt in range(3):
        try:
            with urllib.request.build_opener(NoRedirect()).open(
                    req, timeout=60) as resp:
                data = read_json_response(resp)
            break
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            raise
    u = data.get("usage") or {}
    with lock:
        usage["input"] += u.get("input_tokens", 0)
        usage["output"] += u.get("output_tokens", 0)
        usage["calls"] += 1
    return data.get("answers", data)


def main():
    sets = load_sets()
    tasks = [(name, taxonomy, text, gold)
             for name, taxonomy, examples in sets
             for text, gold in examples]
    done = {}
    if CACHE.exists():
        for line in CACHE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["set"], r["text"])] = r
    todo = [t for t in tasks if (t[0], t[2]) not in done]
    print(f"total={len(tasks)} cached={len(tasks)-len(todo)} todo={len(todo)}")

    def run(task):
        name, taxonomy, text, gold = task
        plugin = DecisionModelRecognizer(
            jev_client, include_history=False, top_k=10)
        t0 = time.perf_counter()
        stage = plugin.recognize(RecognitionRequest(text=text), taxonomy)
        ms = (time.perf_counter() - t0) * 1000
        cands = stage.candidates
        return {"set": name, "text": text, "gold": gold,
                "ranked": [c.intent for c in cands],
                "top_score": cands[0].confidence if cands else 0.0,
                "second_score": cands[1].confidence if len(cands) > 1 else 0.0,
                "decision": stage.decision, "ms": ms}

    rows = list(done.values())
    with CACHE.open("a", encoding="utf-8") as fh, \
            ThreadPoolExecutor(max_workers=8) as pool:
        for i, row in enumerate(pool.map(run, todo), 1):
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            rows.append(row)
            if i % 200 == 0:
                print(f"{i}/{len(todo)} usage={usage}", flush=True)
    order = {(t[0], t[2]): i for i, t in enumerate(tasks)}
    rows.sort(key=lambda r: order[(r["set"], r["text"])])
    report("jev (typesafe jev-latest)", rows)
    lat = sorted(r["ms"] for r in rows)
    print(f"latency P50={lat[len(lat)//2]:.0f}ms "
          f"P99={lat[int(0.99*len(lat))]:.0f}ms (8-way parallel)")
    print(f"usage this run: {usage} "
          f"cost=${usage['input']*0.042/1e6:.4f}")


if __name__ == "__main__":
    main()
