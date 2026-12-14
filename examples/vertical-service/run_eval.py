"""Vertical-service (customer support / orders) evaluation (DESIGN-v1 §7, §8).

Rule backend only. Scenario policy: unknown / low confidence hands off
to a human (fallback_action=HUMAN) instead of a generic fallback, and
high-risk intents (refund / cancel / change address) require confirmation
below the policy's high-risk bar.

Run: PYTHONPATH=src python3 examples/vertical-service/run_eval.py [--errors]
"""
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

# Pinned reference clock: relative-date gold slots （明天 -> ISO)
# are labeled against 2026-12-13; pinning keeps eval reproducible.
FIXED_NOW = lambda: datetime(2026, 12, 13, 9, 0)

from intentkit import Action, DecisionPolicy, Engine, Taxonomy
from intentkit.tools import evaluate, load_dataset

HERE = Path(__file__).parent


def make_engine() -> Engine:
    taxonomy = Taxonomy.load(HERE / "intents.json")
    return Engine(
        taxonomy,
        policy=DecisionPolicy(fallback_action=Action.HUMAN),
        now_fn=FIXED_NOW,
    )


def main() -> None:
    engine = make_engine()
    warnings = engine.taxonomy.validate()
    if warnings:
        print("taxonomy warnings:", *warnings, sep="\n  ")
    report = evaluate(engine, load_dataset(HERE / "dataset.jsonl"))
    print(report.summary())

    multi_path = HERE / "dataset_multi.jsonl"
    if multi_path.exists():
        multi = evaluate(engine, load_dataset(multi_path))
        print("\nmulti-intent compound set:")
        print("\n".join(
            line for line in multi.summary().splitlines()
            if line.startswith("multi:")))
    if "--errors" in sys.argv:
        print(f"\nerrors ({len(report.errors)}):")
        for e in report.errors:
            print(f"  {e['text']!r} gold={e['gold']} pred={e['pred']} "
                  f"action={e['action']} candidates={e['candidates']}")


if __name__ == "__main__":
    main()
