"""Offline next_state A/B probe. Run from repo root with src on PYTHONPATH.
Only use standalone examples recognized as their labeled intent.
Differences are review candidates, not necessarily errors.
Use --full for all example pairs per seed instead of sampling and spoken variants.
"""

from pathlib import Path
from collections import Counter, defaultdict
import json
import random
import sys
from intentkit import Engine, IntentSpec, SlotSpec, Taxonomy

paths = sorted(Path("examples/validation").glob("*/intents.json")) + [
    Path("examples/general-agent/intents.json")
]
groups = defaultdict(Counter)
full = "--full" in sys.argv
samples = defaultdict(list)


def run(e, x, s=None):
    return e.recognize(x, state=json.loads(json.dumps(s)))


def kind(s):
    c = s.get("context", {})
    return c.get("clarify_kind") or (
        "confirm" if "pending_confirm" in c else "done" if c else "empty"
    )


def check(k, b, r, ctx):
    tag = (
        "same"
        if b.intent == r.intent and b.action == r.action and b.slots == r.slots
        else "intent"
        if b.intent != r.intent
        else "slots"
        if b.slots != r.slots
        else "action"
    )
    groups[k][tag] += 1
    if tag != "same":
        samples[k, tag].append(
            (ctx, b.intent, b.action.value, b.slots, r.intent, r.action.value, r.slots)
        )


for path in paths:
    t = Taxonomy.load(path)
    e = Engine(t, state_secret="offline-test-key")
    cases = []
    seeds = {}
    for name in t.names():
        spec = t.get(name)
        phrases = (
            spec.examples + spec.keywords
            if full
            else spec.examples[:2] + spec.examples[-1:]
        )
        for x in dict.fromkeys(phrases):
            b = run(e, x)
            if b.intent == name and b.next_state:
                seeds.setdefault((name, kind(b.next_state)), x)
                if x in spec.examples:
                    cases.append((x, b))
    print(path.parent.name, len(cases), Counter(k for n, k in seeds))
    for (n, k), first in seeds.items():
        targets = (
            cases if full else random.Random(first).sample(cases, min(8, len(cases)))
        )
        for x, b in targets:
            if n == b.intent:
                continue
            r = run(e, x, run(e, first).next_state)
            check(k, b, r, (first, x))
            if full:
                continue
            spoken = "那个，麻烦你" + x + "吧"
            baseline = run(e, spoken)
            if baseline.intent == b.intent:
                result = run(e, spoken, run(e, first).next_state)
                check("spoken/" + k, baseline, result, (first, spoken))
    rng = random.Random(42)
    s = {}
    last = None
    for _ in range(200 if cases else 0):
        x, b = rng.choice(cases)
        r = run(e, x, s)
        check("chain/" + kind(s), b, r, (last, x, kind(s)))
        last = x
        s = r.next_state
print(dict(groups))
for key, rows in samples.items():
    print(key, len(rows), rows[:3])


def probe_interruptions():
    """Keep the catalog small so unrelated questions cannot match another tool."""
    engine = Engine(
        Taxonomy(
            [
                IntentSpec(
                    name="apply_refund",
                    description="申请退款",
                    risk="high",
                    examples=["申请退款", "我要退款"],
                    keywords=["退款"],
                    slots=[SlotSpec("order_id", required=True, pattern=r"(AB\d+)")],
                ),
                IntentSpec(
                    name="play_music",
                    description="播放音乐",
                    examples=["播放音乐", "放首歌"],
                    keywords=["播放音乐", "放首歌"],
                    slots=[SlotSpec("song", required=True, free_text=True)],
                ),
            ]
        ),
        state_secret="offline-test-key",
    )
    interruptions = ["明天天气怎么样", "帮我查一下快递", "你会讲故事吗", "几点了"]
    for first in ["订单AB123456申请退款", "申请退款", "播放音乐"]:
        result = run(engine, first)
        for turn in range(1, 101):
            result = run(
                engine,
                interruptions[(turn - 1) % len(interruptions)],
                result.next_state,
            )
            if not result.next_state:
                break
        final = run(engine, "好的", result.next_state)
        print(
            first, turn, result.action.value, "好的", final.intent, final.action.value
        )
    for reply in ["谢谢", "再见", "暂停", "算了", "稻香"]:
        result = run(engine, reply, run(engine, "播放音乐").next_state)
        print("播放音乐", reply, result.action.value, result.slots)


probe_interruptions()
