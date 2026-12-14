"""Compare rule-only vs LLM backend on a reference scenario dataset.

Usage:
  PYTHONPATH=src python3 examples/run_eval_llm.py [scenario-dir] [--model M]
      [--concurrency N]

The LLM pass runs through evaluate_async with N examples in flight
(default 4, conservative for API rate limits; --concurrency 1 is the
old sequential behavior). Wall time is reported next to the summed
per-call latency so the concurrency win is visible.

The LLM is reached through a local helper script named by the
INTENTKIT_CHAT_HELPER environment variable (stdin: OpenAI-compatible
chat-completions JSON; stdout: JSON response), so no provider credential
lives in this repo. Provider code stays outside the framework.
"""
import asyncio
import json
import os
import subprocess
import sys
from datetime import datetime
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# Pinned reference clock: relative-date gold slots （明天 -> ISO)
# are labeled against 2026-12-13; pinning keeps eval reproducible.
FIXED_NOW = lambda: datetime(2026, 12, 13, 9, 0)

from intentkit import Engine, LLMRecognizer, Taxonomy
from intentkit.tools import evaluate, evaluate_async, load_dataset

# Local-only LLM bridge: point INTENTKIT_CHAT_HELPER at a script that reads
# an OpenAI-compatible chat-completions JSON payload on stdin and prints the
# JSON response on stdout (keeps provider credentials out of this repo).
HELPER = Path(os.environ.get("INTENTKIT_CHAT_HELPER", ""))
USAGE: list[dict] = []


def make_chat_fn(model: str):
    def chat(system: str, user: str) -> str:
        payload = {
            "model": model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        t0 = time.time()
        proc = subprocess.run(
            [sys.executable, str(HELPER)],
            input=json.dumps(payload, ensure_ascii=False),
            capture_output=True, text=True, timeout=180,
        )
        latency = time.time() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"chat helper failed: {proc.stderr[-500:]}")
        data = json.loads(proc.stdout)
        usage = data.get("usage") or {}
        USAGE.append({**usage, "latency_s": latency})
        return data["choices"][0]["message"]["content"]

    return chat


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    model = "deepseek-flash"
    if "--model" in sys.argv:
        model = sys.argv[sys.argv.index("--model") + 1]
    concurrency = 4
    if "--concurrency" in sys.argv:
        concurrency = int(sys.argv[sys.argv.index("--concurrency") + 1])
    scenario = Path(args[0]) if args else Path(__file__).parent / "general-agent"

    taxonomy = Taxonomy.load(scenario / "intents.json")
    dataset = load_dataset(scenario / "dataset.jsonl")

    print(f"scenario={scenario.name} samples={len(dataset)} model={model}")
    print("\n--- rule only ---")
    print(evaluate(Engine(taxonomy, now_fn=FIXED_NOW), dataset).summary())

    print(f"\n--- rule + LLM (concurrency={concurrency}) ---")
    engine = Engine(taxonomy, now_fn=FIXED_NOW, recognizer=LLMRecognizer(make_chat_fn(model)))
    wall_start = time.time()
    if concurrency > 1:
        report = asyncio.run(
            evaluate_async(engine, dataset, concurrency=concurrency))
    else:
        report = evaluate(engine, dataset)
    wall_s = time.time() - wall_start
    print(report.summary())
    if report.errors:
        print(f"errors ({len(report.errors)}):")
        for e in report.errors:
            print(f"  {e['text']!r} gold={e['gold']} pred={e['pred']} "
                  f"action={e['action']}")

    if USAGE:
        lat = sorted(u["latency_s"] for u in USAGE)
        prompt = sum(u.get("prompt_tokens", 0) for u in USAGE)
        completion = sum(u.get("completion_tokens", 0) for u in USAGE)
        print(f"\nllm calls={len(USAGE)} prompt_tokens={prompt} "
              f"completion_tokens={completion} "
              f"latency_s p50={lat[len(lat)//2]:.2f} "
              f"p95={lat[int(len(lat)*0.95)]:.2f} max={lat[-1]:.2f}")
        print(f"wall_s={wall_s:.1f} summed_call_s={sum(lat):.1f} "
              f"concurrency={concurrency}")


if __name__ == "__main__":
    main()
