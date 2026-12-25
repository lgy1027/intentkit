"""Confidence calibration: raw backend score -> usable probability (DESIGN-v1 §4).

Backend scores are not the same quantity across backends (rule score /
cosine / LLM self-report), so policy thresholds on raw scores are
placeholders. Platt scaling fits a logistic map on the top-1 confidence:

    calibrated = sigmoid(a * logit(raw) + b)

fitted on a labeled set by minimizing log loss (with light L2 shrinkage
toward the identity a=1, b=0, because labeled sets here are small).
The fitted parameters travel with the scenario config; the engine applies
them to candidate confidences before the decision policy sees them.

Honesty note: fitting and measuring on the same small, same-author labeled
set gives optimistic ECE numbers. Treat them as a mechanism check, not a
production calibration guarantee -- refit on real logs.

Selection bias (audit #12): pairs are collected only where the fitted
backend actually predicted an intent. Out-of-scope examples the backend
correctly left unknown, context-layer decisions (confirm replies, slot
fills -- whose 0.95/0.98 confidences are hard-coded, not backend scores),
and rule-fast-path hits (when a main backend is configured) are excluded,
so the fitted map describes "confidence given that this backend spoke",
not overall accuracy. ``calibration_report`` reports the coverage
(collected vs dropped, by reason) so the bias is visible, not hidden.

Source scoping: a calibrator fitted via ``fit_calibrator`` records the
backend source it was fitted on and ``apply`` only rewrites candidates
from that source -- an LLM-fitted map must not distort rule-fast-path
scores, and vice versa. A hand-built ``PlattCalibrator(a, b)`` has no
source restriction (applies to every backend candidate, never to
context/"state" candidates).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Iterable, Optional, Sequence

from ..models import Candidate

_EPS = 1e-6


def _clip(p: float) -> float:
    return min(1.0 - _EPS, max(_EPS, p))


def _logit(p: float) -> float:
    p = _clip(p)
    return math.log(p / (1.0 - p))


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


@dataclass
class PlattCalibrator:
    """Monotonic map from raw confidence to calibrated probability.

    ``a`` is constrained to >= 0 (audit #12): a negative slope would
    invert the meaning of confidence while ``apply`` keeps candidate
    order, silently corrupting the policy's top-1/margin logic.
    Anti-correlated training data therefore fits a=0 (constant
    probability) instead of a flipped map.

    ``sources`` optionally restricts which candidate sources this map
    applies to (see module docstring); None = all backend sources.
    """

    a: float = 1.0
    b: float = 0.0
    sources: Optional[tuple] = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.a) or not math.isfinite(self.b):
            raise ValueError("calibrator parameters must be finite")
        self.a = max(0.0, float(self.a))
        self.b = float(self.b)
        if self.sources is not None:
            self.sources = tuple(self.sources)

    def calibrate(self, confidence: float) -> float:
        return _sigmoid(self.a * _logit(confidence) + self.b)

    def applies_to(self, candidate: Candidate) -> bool:
        if candidate.source in ("state", "context"):
            return False  # context hard-coded scores are not backend scores
        return self.sources is None or candidate.source in self.sources

    def apply(self, candidates: list[Candidate]) -> list[Candidate]:
        """Return copies with calibrated confidences, order preserved
        (a >= 0 makes the map monotonic, so ranking cannot change).
        Candidates outside the fitted source scope pass through."""
        return [
            replace(c, confidence=self.calibrate(c.confidence))
            if self.applies_to(c) else c
            for c in candidates
        ]

    def describe(self) -> str:
        """Trace label (Calibrator protocol's optional hook)."""
        return f"platt a={self.a:.3f} b={self.b:.3f}"

    def to_dict(self) -> dict:
        d: dict = {"type": "platt", "a": self.a, "b": self.b}
        if self.sources is not None:
            d["sources"] = list(self.sources)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "PlattCalibrator":
        sources = d.get("sources")
        return cls(
            a=float(d.get("a", 1.0)),
            b=float(d.get("b", 0.0)),
            sources=tuple(sources) if isinstance(sources, (list, tuple)) else None,
        )


def fit_platt(
    pairs: Sequence[tuple[float, bool]],
    *,
    l2: float = 1.0,
    iterations: int = 200,
    lr: float = 0.1,
) -> PlattCalibrator:
    """Fit Platt parameters on (raw_confidence, was_correct) pairs.

    Gradient descent on log loss + L2 shrinkage toward identity, so a
    tiny or separable dataset cannot produce absurd parameters.
    """
    if not pairs:
        return PlattCalibrator()
    xs = [_logit(p) for p, _ in pairs]
    ys = [1.0 if ok else 0.0 for _, ok in pairs]
    a, b = 1.0, 0.0
    n = len(pairs)
    for _ in range(iterations):
        ga = gb = 0.0
        for x, y in zip(xs, ys, strict=False):
            err = _sigmoid(a * x + b) - y
            ga += err * x
            gb += err
        ga = ga / n + l2 * (a - 1.0) / n
        gb = gb / n + l2 * b / n
        # Projected gradient: a >= 0 always (audit #12). Without this,
        # anti-correlated pairs fit a negative slope and flip semantics.
        a = max(0.0, a - lr * ga)
        b -= lr * gb
    return PlattCalibrator(a=a, b=b)


def _fitted_source(engine) -> Optional[str]:
    """The backend whose scores a calibrator for this engine describes:
    the main recognizer when configured, else the rule stage. Rule
    fast-path hits are excluded when a main backend exists -- mixing
    rule scores and LLM scores in one fit calibrates neither."""
    recognizer = getattr(engine, "recognizer", None)
    if recognizer is not None:
        return getattr(recognizer, "name", None) or None
    return "rule"


def _collect(engine, examples):
    """Returns (pairs, coverage). Coverage makes the selection bias
    explicit: how many examples were dropped and why."""
    source = _fitted_source(engine)
    pairs: list[tuple[float, bool]] = []
    coverage = {
        "total": 0,
        "collected": 0,
        "dropped_no_prediction": 0,
        "dropped_context": 0,
        "dropped_other_source": 0,
        "fitted_source": source,
    }
    for ex in examples:
        coverage["total"] += 1
        result = engine.recognize(
            ex["text"], history=ex.get("history"), state=ex.get("state")
        )
        if result.intent is None:
            coverage["dropped_no_prediction"] += 1
            continue
        if result.source in ("state", "context"):
            # Confirm replies / slot fills carry hard-coded confidences
            # (0.95/0.98), not backend scores -- never fit on them.
            coverage["dropped_context"] += 1
            continue
        if source is not None and result.source != source:
            coverage["dropped_other_source"] += 1
            continue
        pairs.append((result.confidence, result.intent == (ex.get("intent") or None)))
    coverage["collected"] = len(pairs)
    return pairs, coverage


def collect_pairs(engine, examples: Iterable[dict]) -> list[tuple[float, bool]]:
    """Run the engine over a labeled set; collect (top confidence, correct)
    for examples where the fitted backend actually predicted an intent.
    See the module docstring for the selection bias this implies."""
    pairs, _coverage = _collect(engine, examples)
    return pairs


def fit_calibrator(engine, examples: Iterable[dict], **kwargs) -> PlattCalibrator:
    """Fit a calibrator for `engine` on a labeled set (DESIGN-v1 §7 format).

    The returned calibrator is scoped to the backend it was fitted on,
    so applying it in the engine cannot distort other stages' scores.
    """
    pairs, coverage = _collect(engine, examples)
    calibrator = fit_platt(pairs, **kwargs)
    source = coverage["fitted_source"]
    if source is not None:
        calibrator.sources = (source,)
    return calibrator


def expected_calibration_error(
    pairs: Sequence[tuple[float, bool]], bins: int = 10
) -> float:
    """ECE: bin predictions by confidence, weighted |accuracy - confidence|."""
    if not pairs:
        return 0.0
    buckets: list[list[tuple[float, bool]]] = [[] for _ in range(bins)]
    for conf, ok in pairs:
        idx = min(bins - 1, int(_clip(conf) * bins))
        buckets[idx].append((conf, ok))
    ece = 0.0
    for bucket in buckets:
        if not bucket:
            continue
        acc = sum(1 for _, ok in bucket if ok) / len(bucket)
        mean_conf = sum(c for c, _ in bucket) / len(bucket)
        ece += len(bucket) / len(pairs) * abs(acc - mean_conf)
    return ece


def calibration_report(
    engine, examples: Sequence[dict]
) -> dict:
    """Fit on the set and report ECE before/after (in-sample; optimistic).

    Also reports a deterministic split-half holdout ECE (fit on even
    indices, measure on odd) as a slightly less self-deceiving number.
    """
    pairs, coverage = _collect(engine, examples)
    calibrator = fit_platt(pairs)
    if coverage["fitted_source"] is not None:
        calibrator.sources = (coverage["fitted_source"],)
    calibrated = [(calibrator.calibrate(c), ok) for c, ok in pairs]

    train, holdout = pairs[::2], pairs[1::2]
    holdout_cal = fit_platt(train)
    holdout_after = [(holdout_cal.calibrate(c), ok) for c, ok in holdout]

    warnings = []
    if calibrator.a == 0.0 and pairs:
        warnings.append(
            "fitted slope a=0: backend confidence carries no signal "
            "(or is anti-correlated) on this set; calibrated output "
            "is a constant probability"
        )
    if coverage["collected"] < coverage["total"]:
        warnings.append(
            "selection bias: pairs cover only examples where the "
            "fitted backend predicted an intent; see coverage"
        )
    return {
        "samples": len(pairs),
        "coverage": coverage,
        "warnings": warnings,
        "accuracy_on_predicted": (
            sum(1 for _, ok in pairs if ok) / len(pairs) if pairs else 0.0
        ),
        "mean_confidence": (
            sum(c for c, _ in pairs) / len(pairs) if pairs else 0.0
        ),
        "ece_before": expected_calibration_error(pairs),
        "ece_after_in_sample": expected_calibration_error(calibrated),
        "ece_holdout_before": expected_calibration_error(holdout),
        "ece_holdout_after": expected_calibration_error(holdout_after),
        "calibrator": calibrator,
    }
