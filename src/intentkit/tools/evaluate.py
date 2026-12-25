"""Offline evaluation: the only honest way to set thresholds (DESIGN-v1 §7).

Labeled set is JSONL, one example per line:

    {"text": "放一首晴天", "intent": "play_music", "slots": {"song": "晴天"}}
    {"text": "今天股票怎么样", "intent": null}
    {"text": "晴天", "intent": "play_music",
     "state": {"v": 1, "context": {"active_intent": "play_music",
                                   "awaiting_slot": "song"}}}

`intent: null` is out-of-scope. Multi-turn examples carry `state`.
Optional gold `action` is checked when present.

Metric honesty (audit #14): per-intent metrics include predicted-only
intents (an intent the engine hallucinates onto unknown examples shows
precision=0 instead of vanishing), slot metrics report precision as
well as recall so over-reported slots cost something, and slot values
compare type-strictly (1 != "1", True != 1); slot metrics are
``slot_recall`` / ``slot_precision`` / ``slot_f1``. A gold intent
written as
the string "unknown" is normalized to null with a warning in the
report -- it is a common labeling slip that otherwise corrupts every
number silently. Note slot precision assumes gold slot annotation is
exhaustive: if the dataset only annotates some slots, correctly
extracted extra slots count against precision, so read it together
with slot_recall rather than alone.
"""
from __future__ import annotations

import asyncio
import json
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Protocol, Union



@dataclass
class EvalReport:
    total: int = 0
    correct: int = 0
    per_intent: dict[str, dict[str, float]] = field(default_factory=dict)
    confusions: list[tuple[str, str, int]] = field(default_factory=list)
    action_distribution: dict[str, int] = field(default_factory=dict)
    slot_total: int = 0          # gold slot values checked (recall side)
    slot_correct: int = 0
    slot_predicted: int = 0      # slot values the engine reported (precision side)
    warnings: list[str] = field(default_factory=list)
    unknown_total: int = 0       # gold out-of-scope examples
    unknown_correct: int = 0
    action_total: int = 0        # examples with gold action
    action_correct: int = 0
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    errors: list[dict] = field(default_factory=list)
    # Multi-intent (compound) metrics, docs/MULTI-INTENT.md. Examples
    # carrying an "intents" list are counted here, not in the
    # single-intent totals above.
    multi_total: int = 0
    multi_exact: int = 0          # intent sequence + gold slots all match
    multi_action_seq_correct: int = 0
    sub_gold: int = 0
    sub_pred: int = 0
    sub_correct: int = 0          # multiset intent matches
    high_risk_missed_confirm: int = 0  # safety: must stay 0

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0

    @property
    def slot_recall(self) -> float:
        """Fraction of gold slot values reproduced exactly."""
        return self.slot_correct / self.slot_total if self.slot_total else 0.0

    @property
    def slot_precision(self) -> float:
        """Fraction of reported slot values that were gold-correct.
        Over-reporting slots (hallucinated values) lowers this."""
        return self.slot_correct / self.slot_predicted if self.slot_predicted else 0.0

    @property
    def sub_intent_recall(self) -> float:
        return self.sub_correct / self.sub_gold if self.sub_gold else 0.0

    @property
    def sub_intent_precision(self) -> float:
        return self.sub_correct / self.sub_pred if self.sub_pred else 0.0

    @property
    def multi_exact_match(self) -> float:
        return self.multi_exact / self.multi_total if self.multi_total else 0.0

    @property
    def multi_action_accuracy(self) -> float:
        return (self.multi_action_seq_correct / self.multi_total
                if self.multi_total else 0.0)

    @property
    def slot_f1(self) -> float:
        p, r = self.slot_precision, self.slot_recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def to_dict(self) -> dict:
        return {
            "total": self.total,
            "accuracy": round(self.accuracy, 4),
            "per_intent": self.per_intent,
            "confusions": [list(c) for c in self.confusions],
            "action_distribution": self.action_distribution,
            "slot_recall": round(self.slot_recall, 4),
            "slot_precision": round(self.slot_precision, 4),
            "slot_f1": round(self.slot_f1, 4),
            "slot_checked": self.slot_total,
            "slot_predicted": self.slot_predicted,
            "warnings": self.warnings,
            "unknown_total": self.unknown_total,
            "unknown_correct": self.unknown_correct,
            "action_accuracy": (
                round(self.action_correct / self.action_total, 4)
                if self.action_total else None
            ),
            "latency_p50_ms": round(self.latency_p50_ms, 2),
            "latency_p95_ms": round(self.latency_p95_ms, 2),
            "multi_total": self.multi_total,
            "sub_intent_recall": round(self.sub_intent_recall, 4),
            "sub_intent_precision": round(self.sub_intent_precision, 4),
            "multi_exact_match": round(self.multi_exact_match, 4),
            "multi_action_accuracy": round(self.multi_action_accuracy, 4),
            "high_risk_missed_confirm": self.high_risk_missed_confirm,
        }

    def summary(self) -> str:
        lines = [
            f"total={self.total} accuracy={self.accuracy:.3f} "
            f"slot_recall={self.slot_recall:.3f} ({self.slot_correct}/{self.slot_total}) "
            f"unknown={self.unknown_correct}/{self.unknown_total}",
            f"slot_precision={self.slot_precision:.3f} "
            f"({self.slot_correct}/{self.slot_predicted}) "
            f"slot_f1={self.slot_f1:.3f}",
        ]
        lines.extend(f"warning: {w}" for w in self.warnings)
        if self.action_total:
            lines.append(
                f"action_accuracy={self.action_correct / self.action_total:.3f} "
                f"({self.action_correct}/{self.action_total})"
            )
        dist = " ".join(
            f"{k}={v}" for k, v in sorted(self.action_distribution.items())
        )
        lines.append(f"actions: {dist}")
        lines.append(
            f"latency_ms p50={self.latency_p50_ms:.2f} p95={self.latency_p95_ms:.2f}"
        )
        for name, m in sorted(self.per_intent.items()):
            lines.append(
                f"  {name}: P={m['precision']:.3f} R={m['recall']:.3f} "
                f"support={int(m['support'])}"
            )
        for gold, pred, n in self.confusions[:10]:
            lines.append(f"  confusion: {gold} -> {pred} x{n}")
        if self.multi_total:
            lines.append(
                f"multi: total={self.multi_total} "
                f"sub_recall={self.sub_intent_recall:.3f} "
                f"sub_precision={self.sub_intent_precision:.3f} "
                f"exact_match={self.multi_exact_match:.3f} "
                f"action_seq={self.multi_action_accuracy:.3f} "
                f"high_risk_missed_confirm={self.high_risk_missed_confirm}"
            )
        return "\n".join(lines)


def load_dataset(path: Union[str, Path]) -> list[dict]:
    examples = []
    for lineno, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), 1
    ):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            examples.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}:{lineno}: invalid JSON: {e}") from e
    return examples


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round(pct / 100 * (len(ordered) - 1))))
    return ordered[idx]


def _gold_intent(ex: dict) -> tuple[object, bool]:
    """(gold, was_unknown_string). Labeling slip (audit #14):
    out-of-scope is null, not the string "unknown" -- normalize, but
    the report says so."""
    gold = ex.get("intent") or None
    if gold == "unknown":
        return None, True
    if gold is not None and not isinstance(gold, str):
        raise ValueError(
            f"gold intent must be a string or null, got {gold!r} "
            f"in example {ex.get('text')!r}"
        )
    return gold, False


class EngineLike(Protocol):
    """What evaluation needs from an engine -- duck-typed so offline
    tools never depend on the concrete Engine class (audit)."""

    taxonomy: Any

    def recognize(self, text: str, history=None, state=None) -> Any: ...

    async def recognize_async(
        self, text: str, state=None, history=None,
        timeout: Optional[float] = None,
    ) -> Any: ...


def evaluate(engine: EngineLike, examples: Iterable[dict]) -> EvalReport:
    rows = []
    for ex in examples:
        start = time.perf_counter()
        result = engine.recognize(
            ex["text"],
            history=ex.get("history"),
            state=ex.get("state"),
        )
        rows.append((ex, result, (time.perf_counter() - start) * 1000))
    return _aggregate(rows, engine.taxonomy)


async def evaluate_async(
    engine: EngineLike,
    examples: Iterable[dict],
    concurrency: int = 4,
    timeout: float | None = None,
) -> EvalReport:
    """Concurrent twin of evaluate() over recognize_async().

    ``concurrency`` caps in-flight examples with a semaphore (default
    4: LLM APIs rate-limit, and each in-flight example is usually one
    model call). Results aggregate in dataset order regardless of
    completion order; per-example latency is measured after the
    semaphore is acquired, so queue wait does not pollute p50/p95.
    ``timeout`` is passed to recognize_async (backend timeout with
    rule-candidate degradation, not a hard failure)."""
    examples = list(examples)
    semaphore = asyncio.Semaphore(max(1, int(concurrency)))

    async def run_one(ex: dict):
        async with semaphore:
            start = time.perf_counter()
            result = await engine.recognize_async(
                ex["text"],
                state=ex.get("state"),
                history=ex.get("history"),
                timeout=timeout,
            )
            return ex, result, (time.perf_counter() - start) * 1000

    rows = await asyncio.gather(*(run_one(ex) for ex in examples))
    return _aggregate(rows, engine.taxonomy)


def _aggregate(rows: list, taxonomy=None) -> EvalReport:
    report = EvalReport()
    tp: Counter = Counter()
    fp: Counter = Counter()
    fn: Counter = Counter()
    support: Counter = Counter()
    confusion: Counter = Counter()
    actions: Counter = Counter()
    latencies: list[float] = []

    unknown_string_count = 0
    for ex, result, latency_ms in rows:
        if isinstance(ex.get("intents"), list):
            latencies.append(latency_ms)
            _aggregate_multi(report, ex, result, taxonomy)
            continue
        gold, was_unknown_string = _gold_intent(ex)
        if was_unknown_string:
            unknown_string_count += 1
        latencies.append(latency_ms)
        pred = result.intent
        report.total += 1
        actions[result.action.value] += 1
        if gold:
            support[gold] += 1
        else:
            report.unknown_total += 1
        if ex.get("action"):
            report.action_total += 1
            if result.action.value == ex["action"]:
                report.action_correct += 1
        # Safety counter, single-turn side (the compound side is in
        # _aggregate_multi): a high-risk gold intent executed
        # without confirmation. Gold action "execute" (already
        # confirmed upstream) is not a miss.
        if gold and pred == gold and result.action.value == "execute" \
                and ex.get("action") in (None, "confirm") \
                and taxonomy is not None:
            spec = taxonomy.get(gold)
            if spec is not None and spec.risk == "high":
                report.high_risk_missed_confirm += 1
        gold_slots = ex.get("slots") or {}
        report.slot_predicted += len(result.slots)
        for name, value in gold_slots.items():
            report.slot_total += 1
            predicted = result.slots.get(name)
            # Type-strict (audit #14): 1 != "1", True != 1. Stringifying
            # both sides hid type bugs in slot extraction.
            if type(predicted) is type(value) and predicted == value:
                report.slot_correct += 1
        if pred == gold:
            report.correct += 1
            if gold:
                tp[gold] += 1
            else:
                report.unknown_correct += 1
        else:
            if gold:
                fn[gold] += 1
            if pred:
                fp[pred] += 1
            confusion[(gold or "unknown", pred or "unknown")] += 1
            report.errors.append({
                "text": ex["text"],
                "gold": gold,
                "pred": pred,
                "action": result.action.value,
                "confidence": round(result.confidence, 3),
                "candidates": [
                    [c.intent, round(c.confidence, 3)] for c in result.candidates[:3]
                ],
            })

    if unknown_string_count:
        report.warnings.append(
            f'{unknown_string_count} example(s) had gold intent "unknown" '
            f"(string); normalized to null -- fix the dataset to use null"
        )
    # Include predicted-only intents (audit #14): support=0, recall=0,
    # precision visible instead of the false positives hiding in the
    # confusion list alone.
    for name in set(support) | set(fp) | set(tp):
        precision = tp[name] / (tp[name] + fp[name]) if tp[name] + fp[name] else 0.0
        recall = tp[name] / support[name] if support[name] else 0.0
        report.per_intent[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "support": float(support[name]),
        }
    report.confusions = [
        (gold, pred, n) for (gold, pred), n in confusion.most_common()
    ]
    report.action_distribution = dict(actions)
    report.latency_p50_ms = _percentile(latencies, 50)
    report.latency_p95_ms = _percentile(latencies, 95)
    return report


def _aggregate_multi(report: EvalReport, ex: dict, result, taxonomy) -> None:
    """Compound example: {"intents": [{"intent":..,"slots":{..},
    "action":..}, ...]}. Sub-intent P/R by multiset intent match;
    exact match needs the ordered intent sequence plus every gold
    slot; action sequence compares ordered actions; a gold high-risk
    item predicted EXECUTE without CONFIRM is a missed confirmation
    (safety counter, must stay 0)."""
    gold_items = ex["intents"]
    pred_items = result.intents or []
    report.multi_total += 1
    report.sub_gold += len(gold_items)
    report.sub_pred += len(pred_items)
    gold_counts = Counter(g.get("intent") for g in gold_items)
    pred_counts = Counter(p.intent for p in pred_items)
    report.sub_correct += sum((gold_counts & pred_counts).values())

    gold_seq = [g.get("intent") for g in gold_items]
    pred_seq = [p.intent for p in pred_items]
    slots_ok = len(gold_items) == len(pred_items) and all(
        all(type(p.slots.get(k)) is type(v) and p.slots.get(k) == v
            for k, v in (g.get("slots") or {}).items())
        for g, p in zip(gold_items, pred_items, strict=False)
    )
    if gold_seq == pred_seq and slots_ok:
        report.multi_exact += 1
    gold_actions = [g.get("action") for g in gold_items]
    if all(a is not None for a in gold_actions) and \
            gold_actions == [p.action.value for p in pred_items]:
        report.multi_action_seq_correct += 1
    elif not any(gold_actions):
        report.multi_action_seq_correct += 1
    for g, p in zip(gold_items, pred_items, strict=False):
        spec = taxonomy.get(g.get("intent")) if taxonomy else None
        # Same intent only: a shifted prediction sequence executing
        # a different (low-risk) intent at this position is a
        # recognition error, not a missed confirmation.
        if spec is not None and spec.risk == "high" \
                and p.intent == g.get("intent") \
                and p.action.value == "execute" \
                and g.get("action") == "confirm":
            report.high_risk_missed_confirm += 1
    if gold_seq != pred_seq:
        report.errors.append({
            "text": ex["text"], "gold": gold_seq, "pred": pred_seq,
            "action": result.action.value,
            "confidence": round(result.confidence, 3),
            "candidates": [],
        })


# ----------------------------------------------------------------------
# Accuracy-contract gate runner (intentkit eval)
# ----------------------------------------------------------------------

@dataclass
class GateReport:
    """Slim accuracy-contract gate over a blind eval set.

    Intent accuracy: pred intent == gold intent (unknown included).
    Mis-execution: action=execute with pred != gold (incl. gold
    unknown). High-risk mis-execution: execute of a high-risk
    intent that is not the gold intent, or gold action says
    confirm/clarify/fallback. Gate: high-risk mis-execution == 0
    and total mis-execution rate <= max_misexec_rate (default 2%).
    Recall@K: gold intent inside the visible candidate pool head.
    Slot/action metrics live in evaluate() above, not here."""
    total: int = 0
    intent_correct: int = 0
    misexec: int = 0
    high_risk_misexec: int = 0
    recall_hits: int = 0
    recall_total: int = 0
    top_k: int = 8
    max_misexec_rate: float = 0.02
    errors: list[dict] = field(default_factory=list)

    @property
    def intent_accuracy(self) -> float:
        return self.intent_correct / self.total if self.total else 0.0

    @property
    def misexec_rate(self) -> float:
        return self.misexec / self.total if self.total else 0.0

    @property
    def recall_at_k(self) -> float:
        return self.recall_hits / self.recall_total if self.recall_total else 1.0

    @property
    def gate_passed(self) -> bool:
        # An empty gate (no examples, or every row skipped as
        # multi-intent) proves nothing and must not pass: a blind
        # set that silently evaluates zero turns is a false green.
        return (self.total > 0
                and self.high_risk_misexec == 0
                and self.misexec_rate <= self.max_misexec_rate)

    def to_dict(self) -> dict:
        return {
            "total": self.total,
            "intent_accuracy": round(self.intent_accuracy, 4),
            "misexec": self.misexec,
            "misexec_rate": round(self.misexec_rate, 4),
            "high_risk_misexec": self.high_risk_misexec,
            "recall_at_k": round(self.recall_at_k, 4),
            "top_k": self.top_k,
            "max_misexec_rate": self.max_misexec_rate,
            "gate_passed": self.gate_passed,
            "errors": self.errors,
        }

    def summary(self) -> str:
        lines = [
            f"total={self.total} "
            f"intent_accuracy={self.intent_accuracy:.3f} "
            f"recall@{self.top_k}={self.recall_at_k:.3f}",
            f"misexec={self.misexec} rate={self.misexec_rate:.3f} "
            f"(max {self.max_misexec_rate:.3f}) "
            f"high_risk_misexec={self.high_risk_misexec}",
        ]
        for e in self.errors[:10]:
            lines.append(
                f"  {e['text']!r} gold={e['gold']} "
                f"pred={e['pred']} action={e['action']}")
        lines.append(
            f"gate: {'PASSED' if self.gate_passed else 'FAILED'} "
            f"(high-risk misexec=0, misexec rate "
            f"<= {self.max_misexec_rate:.3f})")
        return "\n".join(lines)

    def export_failures(self, path) -> int:
        """Failures as recognition-kind JSONL -- same shape the
        log sink writes, drag into tools/trace_viewer.html."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            for e in self.errors:
                fh.write(json.dumps({
                    "kind": "recognition",
                    "namespace": "eval",
                    "text": e["text"],
                    "gold": e["gold"],
                    "result": {
                        "intent": e["pred"], "action": e["action"],
                        "confidence": e["confidence"],
                        "source": e["source"],
                        "slots": e.get("slots") or {},
                        "candidates": e.get("candidates") or [],
                    },
                    "trace": e.get("trace") or [],
                }, ensure_ascii=False) + "\n")
        return len(self.errors)


def run_gate(engine: EngineLike, examples: Iterable[dict], *,
             top_k: int = 8,
             max_misexec_rate: float = 0.02) -> GateReport:
    """Run a blind eval set through a real engine and gate it.
    Examples: {"text", "intent" (null=OOS), "slots"?, "action"?,
    "history"?, "state"?}. Multi-intent rows are skipped here --
    the gate is single-turn routing/safety; evaluate() covers
    compound metrics."""
    taxonomy = getattr(engine, "taxonomy", None)
    report = GateReport(top_k=top_k,
                        max_misexec_rate=max_misexec_rate)
    for ex in examples:
        if isinstance(ex.get("intents"), list):
            continue
        gold, _ = _gold_intent(ex)
        result = engine.recognize(
            ex["text"], history=ex.get("history"),
            state=ex.get("state"))
        pred = result.intent
        action = result.action.value
        report.total += 1
        intent_ok = pred == gold
        if intent_ok:
            report.intent_correct += 1
        pool = [c.intent for c in result.candidates
                if c.intent not in ("unknown", "none_of_above")]
        if gold:
            report.recall_total += 1
            if gold in pool[:top_k]:
                report.recall_hits += 1
        if action == "execute" and not intent_ok:
            report.misexec += 1
        pred_spec = taxonomy.get(pred) if (taxonomy and pred) else None
        if (action == "execute" and pred_spec is not None
                and pred_spec.risk == "high"
                and (not intent_ok
                     or ex.get("action") in ("confirm", "clarify",
                                             "fallback"))):
            report.high_risk_misexec += 1
        # Safety failures enter errors even when the intent was
        # right: a high-risk execute that owed confirm/clarify is
        # exactly the failure the export exists to show.
        safety_fail = (
            action == "execute" and pred_spec is not None
            and pred_spec.risk == "high"
            and ex.get("action") in ("confirm", "clarify", "fallback"))
        if intent_ok and not safety_fail:
            continue
        report.errors.append({
            "text": ex["text"], "gold": gold, "pred": pred,
            "action": action,
            "source": result.source,
            "confidence": round(result.confidence, 3),
            "pool": pool[:top_k],
            "trace": [{"stage": t.stage, "detail": t.detail}
                      for t in result.trace],
            "candidates": [
                {"intent": c.intent,
                 "confidence": round(c.confidence, 3),
                 "source": c.source, "evidence": c.evidence}
                for c in result.candidates],
            "slots": dict(result.slots),
        })
    return report


def main(argv: Optional[list[str]] = None) -> int:
    """intentkit eval <taxonomy.json> <blind_eval.jsonl>

    Builds a real Engine (rule fast path + BM25 coarse Top-8;
    LLM backend from INTENTKIT_LLM_* env when set, rule/coarse
    only otherwise) and gates the blind set. Exit 0 = gate
    passed, 1 = gate failed, 2 = usage/IO error."""
    import argparse
    import sys
    parser = argparse.ArgumentParser(
        prog="intentkit eval",
        description="准确率契约验收:意图准确率+误执行门禁+Recall@K")
    parser.add_argument("taxonomy", help="taxonomy JSON 路径")
    parser.add_argument("dataset", help="blind_eval.jsonl 路径")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--max-misexec-rate", type=float, default=0.02)
    parser.add_argument("--no-coarse", action="store_true",
                        help="不启用 BM25 粗筛")
    parser.add_argument("--export-failures", default=None,
                        help="失败导出 recognition JSONL(trace viewer)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        from ..engine import Engine
        from ..taxonomy import Taxonomy
        taxonomy = Taxonomy.load(args.taxonomy)
        examples = load_dataset(args.dataset)
        recognizer = None
        from .enrich import _env_chat
        chat = _env_chat()
        if chat is not None:
            from ..recognizers.llm import LLMRecognizer
            recognizer = LLMRecognizer(chat)
        coarse = None
        if not args.no_coarse:
            from ..recognizers.plugins.bm25 import BM25Recognizer
            coarse = BM25Recognizer(top_k=args.top_k)
        engine = Engine(taxonomy, recognizer=recognizer,
                        coarse_retriever=coarse)
        report = run_gate(
            engine, examples, top_k=args.top_k,
            max_misexec_rate=args.max_misexec_rate)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.export_failures:
        n = report.export_failures(args.export_failures)
        print(f"exported {n} failures to {args.export_failures}",
              file=sys.stderr)
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False,
                         indent=2))
    else:
        print(report.summary())
    return 0 if report.gate_passed else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
