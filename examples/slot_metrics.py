"""Offline slot-quality metrics from saved predictions.

Intent accuracy hides slot pollution (blind test: intent right,
duration_months=12345 sliced from a plate). This computes, from a
blind-test results.json + taxonomy intents.json:

- Slot F1: gold slots (dialogues.json expected slots, cumulative
  per dialogue up to each turn) vs predicted slots on turns whose
  predicted intent matches gold. Value match is string-normalized
  containment-tolerant for free text, exact for codes/numbers.
- Pollution Rate: share of predicted slot values on matched turns
  that are not gold-correct (wrong value or invented slot).
- Schema compliance: share of predicted slot values passing
  slots._constraint_ok + enum membership for their spec.

Usage:
  python3 examples/slot_metrics.py \
      examples/blind/gemini-park/results.json \
      examples/blind/gemini-park/intents.json \
      examples/blind/gemini-park/dialogues.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from intentkit import Taxonomy  # noqa: E402
from intentkit.slots import _constraint_ok  # noqa: E402


def _match(gold, pred) -> bool:
    if gold == pred:
        return True
    g, p = str(gold).strip(), str(pred).strip()
    if g.lower() == p.lower():
        return True
    # Free-text containment: 3号楼502 inside 在3号楼502 counts,
    # but a 1-char fragment does not.
    return len(g) >= 2 and (g in p or p in g)


def slot_metrics(results: dict, taxonomy: Taxonomy,
                 dialogues: list) -> dict:
    gold_by_id = {d["id"]: d for d in dialogues}
    tp = fp = fn = 0
    pred_total = polluted = 0
    schema_total = schema_ok = 0
    for dlg in results.get("results", []):
        gold_dlg = gold_by_id.get(dlg["id"], {})
        cumulative: dict = {}
        for idx, turn in enumerate(dlg["turns"]):
            gold_turns = gold_dlg.get("turns") or []
            if idx < len(gold_turns):
                cumulative.update(gold_turns[idx].get("slots") or {})
            spec = taxonomy.get(turn.get("pred_intent"))
            pred_slots = turn.get("slots") or {}
            if spec is not None:
                declared = {s.name: s for s in spec.slots}
                for name, value in pred_slots.items():
                    slot = declared.get(name)
                    schema_total += 1
                    if slot is not None and _constraint_ok(slot, value) \
                            and (not slot.choices
                                 or slot.canonical_choice(value)):
                        schema_ok += 1
            if turn.get("pred_intent") != turn.get("expected_tool"):
                continue
            gold = dict(cumulative)
            for name, value in gold.items():
                if name in pred_slots and _match(value, pred_slots[name]):
                    tp += 1
                else:
                    fn += 1
            for name, value in pred_slots.items():
                pred_total += 1
                if name in gold and _match(gold[name], value):
                    continue
                # Default-filled / optional slots the gold did not
                # annotate are not pollution when schema-valid.
                slot = spec and next(
                    (s for s in spec.slots if s.name == name), None)
                if slot is not None and slot.default is not None \
                        and value == slot.default:
                    continue
                fp += 1
                polluted += 1
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {
        "slot_tp": tp, "slot_fp": fp, "slot_fn": fn,
        "slot_precision": round(precision, 4),
        "slot_recall": round(recall, 4),
        "slot_f1": round(f1, 4),
        "pollution_rate": round(polluted / max(pred_total, 1), 4),
        "schema_compliance": round(
            schema_ok / max(schema_total, 1), 4),
        "schema_checked": schema_total,
    }


def main():
    results = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    taxonomy = Taxonomy.load(sys.argv[2])
    dialogues = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
    print(json.dumps(
        slot_metrics(results, taxonomy, dialogues),
        ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
