"""Voice-assistant reference scenario evaluation (DESIGN-v1 §7, §8).

Rule backend only -- no external model, no API key -- so the numbers are
reproducible anywhere. This is the floor, not the ceiling: the LLM backend
is expected to cover the phrasings rules miss.

Run: PYTHONPATH=src python3 examples/voice-assistant/run_eval.py [--errors]
"""
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

# Pinned reference clock: relative-date gold slots （明天 -> ISO)
# are labeled against 2026-12-13; pinning keeps eval reproducible.
FIXED_NOW = lambda: datetime(2026, 12, 13, 9, 0)

from intentkit import Engine, Taxonomy
from intentkit.tools import calibration_report, evaluate, load_dataset

HERE = Path(__file__).parent


def main() -> None:
    taxonomy = Taxonomy.load(HERE / "intents.json")
    warnings = taxonomy.validate()
    if warnings:
        print("taxonomy warnings:", *warnings, sep="\n  ")
    engine = Engine(taxonomy, now_fn=FIXED_NOW)  # rule-only: no recognizer -> step 2 decides
    dataset = load_dataset(HERE / "dataset.jsonl")
    report = evaluate(engine, dataset)
    print(report.summary())

    multi_path = HERE / "dataset_multi.jsonl"
    if multi_path.exists():
        multi = evaluate(engine, load_dataset(multi_path))
        print("\nmulti-intent compound set:")
        print("\n".join(
            line for line in multi.summary().splitlines()
            if line.startswith("multi:")))

    # Confidence calibration demo (v0.2): Platt scaling fitted on this
    # labeled set. In-sample ECE is optimistic; holdout (fit even, measure
    # odd) is the less self-deceiving number. Dataset is small and
    # same-author -- mechanism check, not a production guarantee.
    cal = calibration_report(engine, dataset)
    c = cal["calibrator"]
    print(
        f"\ncalibration (Platt a={c.a:.3f} b={c.b:.3f}, "
        f"predicted samples={cal['samples']}):"
    )
    print(f"  mean confidence={cal['mean_confidence']:.3f} "
          f"accuracy_on_predicted={cal['accuracy_on_predicted']:.3f}")
    print(f"  ECE before={cal['ece_before']:.4f} "
          f"after(in-sample)={cal['ece_after_in_sample']:.4f}")
    print(f"  ECE holdout before={cal['ece_holdout_before']:.4f} "
          f"after={cal['ece_holdout_after']:.4f}")
    if "--errors" in sys.argv:
        print(f"\nerrors ({len(report.errors)}):")
        for e in report.errors:
            print(f"  {e['text']!r} gold={e['gold']} pred={e['pred']} "
                  f"action={e['action']} candidates={e['candidates']}")


if __name__ == "__main__":
    main()
