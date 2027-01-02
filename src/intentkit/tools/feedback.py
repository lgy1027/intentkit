"""Offline log-feedback loop: production logs -> evaluation set ->
enrichment -> re-evaluation.

Pipeline (README log-feedback section has the operator walkthrough):

  1. Engine(log_sink=JsonlLogSink("logs.jsonl")) records every
     recognition; the caller reports outcomes via
     ``engine.report_outcome(result.metadata["log_id"], ...)``.
  2. ``find_suspects(load_log(...))`` joins feedback onto
     recognitions and flags likely errors: confirm rejected,
     cancelled, human transferred, user corrected / correct_intent
     disagreeing with the prediction, low-confidence executes,
     fallback followed by a restatement in the same session.
  3. ``export_annotation(suspects, path)`` writes annotation JSONL
     with the prediction prefilled; a human fixes intent/slots.
  4. ``merge_into_dataset(rows, "dataset.jsonl")`` dedupes and
     appends clean evaluation examples; ``compare_evaluation``
     reports metrics before vs after the merge.
  5. ``apply_enrich_candidates(taxonomy, enrich_candidates(rows))``
     feeds confirmed utterances back as taxonomy examples through
     the same cross-fire filter enrichment uses.

Nothing here guesses user intent: suspects are candidates for
human labeling, and enrich candidates only come from rows whose
gold intent a human (or a correct_intent report) confirmed.
Shadow evidence sampling / annotation validation / reflux
routing (``sample_shadow_turns`` / ``validate_annotation_rows``
/ ``reflux_errors``, rules in docs/SHADOW.md) lives here too.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Union

from ..feedback import (
    LOG_KIND_FEEDBACK, LOG_KIND_RECOGNITION, LOG_KIND_ROUTER, Outcome)
from ..taxonomy import Taxonomy
from .enrich import filter_example_candidates
from .evaluate import EngineLike, evaluate, load_dataset

# Suspect reasons (stable strings; bucket_stats keys on them).
REASON_CONFIRM_REJECTED = "confirm_rejected"
REASON_CANCELLED = "cancelled"
REASON_HUMAN_TRANSFERRED = "human_transferred"
REASON_USER_CORRECTED = "user_corrected"
REASON_INTENT_MISMATCH = "intent_mismatch"
REASON_LOW_CONFIDENCE_EXECUTE = "low_confidence_execute"
REASON_FALLBACK_RESTATED = "fallback_restated"
REASON_TOPIC_SWITCHED = "topic_switched"

_OUTCOME_REASONS = {
    Outcome.CONFIRM_REJECTED.value: REASON_CONFIRM_REJECTED,
    Outcome.CANCELLED.value: REASON_CANCELLED,
    Outcome.HUMAN_TRANSFERRED.value: REASON_HUMAN_TRANSFERRED,
    Outcome.USER_CORRECTED.value: REASON_USER_CORRECTED,
    Outcome.RESTATED.value: REASON_FALLBACK_RESTATED,
    Outcome.TOPIC_SWITCHED.value: REASON_TOPIC_SWITCHED,
}

_LOCKED_SPLITS = ("locked_candidate", "locked", "new_locked")

_PUNCT = re.compile(r"[\s，。；;！？!?、,.·…—\-_~～:：\"'“”‘’()（）\[\]【】]+")


def _norm(text: str) -> str:
    return _PUNCT.sub("", (text or "").lower())


def _similar(a: str, b: str) -> float:
    """Char-bigram Jaccard, same measure enrichment uses."""
    def bigrams(t: str) -> set[str]:
        t = _norm(t)
        return {t[i:i + 2] for i in range(len(t) - 1)} or ({t} if t else set())

    ba, bb = bigrams(a), bigrams(b)
    if not ba or not bb:
        return 0.0
    return len(ba & bb) / len(ba | bb)


# ----------------------------------------------------------------------
# JSONL sink + loading
# ----------------------------------------------------------------------

class JsonlLogSink:
    """Append-only JSONL file sink for ``Engine(log_sink=...)``.

    Thread-safe; one line per entry, flushed per write (no fsync --
    this is telemetry, not a ledger). Creates parent directories.
    The file contains raw user text unless the Engine has a
    mask_fn: treat it as sensitive data with a retention policy.
    """

    def __init__(self, path: Union[str, Path]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._fh = open(self.path, "a", encoding="utf-8")

    def __call__(self, entry: dict[str, Any]) -> None:
        line = json.dumps(entry, ensure_ascii=False)
        with self._lock:
            self._fh.write(line + "\n")
            self._fh.flush()

    def close(self) -> None:
        with self._lock:
            self._fh.close()

    def __enter__(self) -> "JsonlLogSink":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def load_log(path: Union[str, Path]) -> list[dict]:
    """Read a JSONL log file (recognition + feedback entries)."""
    entries = []
    for lineno, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), 1
    ):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}:{lineno}: invalid JSON: {e}") from e
        if isinstance(entry, dict):
            entries.append(entry)
    return entries


# ----------------------------------------------------------------------
# Suspect detection
# ----------------------------------------------------------------------

@dataclass
class Suspect:
    """One deduped likely-error utterance awaiting human labeling."""

    text: str
    predicted_intent: Optional[str]
    action: str
    confidence: float
    reasons: list[str] = field(default_factory=list)
    count: int = 1                       # occurrences after dedupe
    log_ids: list[str] = field(default_factory=list)
    correct_intent: Optional[str] = None  # from feedback, if reported
    slots: dict[str, Any] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)
    source: str = ""

    @property
    def suspected_gold(self) -> Optional[str]:
        """Prefill for annotation: the reported correct intent when
        known, else the prediction (human still reviews)."""
        return self.correct_intent or self.predicted_intent

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "predicted_intent": self.predicted_intent,
            "correct_intent": self.correct_intent,
            "action": self.action,
            "confidence": self.confidence,
            "reasons": list(self.reasons),
            "count": self.count,
            "log_ids": list(self.log_ids),
            "slots": self.slots,
            "state": self.state,
            "source": self.source,
        }


def _dedupe_key(entry: dict) -> str:
    result = entry.get("result") or {}
    state_key = json.dumps(
        entry.get("state_summary") or {}, ensure_ascii=False, sort_keys=True)
    return "\x00".join([
        _norm(entry.get("text") or ""),
        str(result.get("intent")),
        state_key,
    ])


def find_suspects(
    entries: Iterable[dict],
    low_confidence: float = 0.75,
    restate_similarity: float = 0.4,
) -> list[Suspect]:
    """Join feedback onto recognitions and flag likely errors.

    Signals: negative outcomes (confirm rejected / cancelled /
    human transferred / topic switched / restated), user correction
    or a ``correct_intent`` disagreeing with the prediction,
    execute below ``low_confidence``, and -- when entries carry
    ``session_id`` -- a fallback immediately followed in the same
    session by a similar rephrasing. Duplicates (same normalized
    text + predicted intent + state summary) merge into one
    suspect with a count, most frequent first."""
    entries = list(entries)
    recognitions = [e for e in entries
                    if e.get("kind") == LOG_KIND_RECOGNITION]
    feedback_by_log: dict[str, list[dict]] = {}
    feedback_by_turn: dict[str, list[dict]] = {}
    for e in entries:
        if e.get("kind") != LOG_KIND_FEEDBACK:
            continue
        if e.get("log_id"):
            feedback_by_log.setdefault(str(e["log_id"]), []).append(e)
        # Hosts reporting by result.turn_id (the recommended
        # path) carry no log_id; without this join their
        # negative signals never reach suspect detection.
        if e.get("turn_id"):
            feedback_by_turn.setdefault(
                str(e["turn_id"]), []).append(e)

    # Fallback-then-restate, inferred from session order only.
    restated_ids: set[str] = set()
    by_session: dict[str, list[dict]] = {}
    for e in recognitions:
        if e.get("session_id") is not None:
            by_session.setdefault(str(e["session_id"]), []).append(e)
    for session_entries in by_session.values():
        for prev, nxt in zip(session_entries, session_entries[1:], strict=False):
            prev_action = (prev.get("result") or {}).get("action")
            if prev_action in ("fallback", "human") and _similar(
                prev.get("text") or "", nxt.get("text") or ""
            ) >= restate_similarity:
                restated_ids.add(str(prev.get("id")))

    suspects: dict[str, Suspect] = {}
    for entry in recognitions:
        result = entry.get("result") or {}
        reasons: list[str] = []
        correct_intent: Optional[str] = None
        joined = feedback_by_log.get(str(entry.get("id")), []) + [
            fb for fb in feedback_by_turn.get(
                str(entry.get("turn_id")), [])
            if fb not in feedback_by_log.get(
                str(entry.get("id")), [])]
        for fb in joined:
            reason = _OUTCOME_REASONS.get(fb.get("outcome") or "")
            if reason and reason not in reasons:
                reasons.append(reason)
            if fb.get("correct_intent") is not None:
                correct_intent = fb["correct_intent"]
        if correct_intent is not None \
                and correct_intent != result.get("intent") \
                and REASON_INTENT_MISMATCH not in reasons:
            reasons.append(REASON_INTENT_MISMATCH)
        if result.get("action") == "execute" \
                and float(result.get("confidence") or 0.0) < low_confidence:
            reasons.append(REASON_LOW_CONFIDENCE_EXECUTE)
        if str(entry.get("id")) in restated_ids \
                and REASON_FALLBACK_RESTATED not in reasons:
            reasons.append(REASON_FALLBACK_RESTATED)
        if not reasons:
            continue
        key = _dedupe_key(entry)
        existing = suspects.get(key)
        if existing is None:
            suspects[key] = Suspect(
                text=entry.get("text") or "",
                predicted_intent=result.get("intent"),
                action=result.get("action") or "",
                confidence=float(result.get("confidence") or 0.0),
                reasons=reasons,
                log_ids=[str(entry.get("id"))],
                correct_intent=correct_intent,
                slots=dict(result.get("slots") or {}),
                state=dict(entry.get("state") or {}),
                source=result.get("source") or "",
            )
        else:
            existing.count += 1
            existing.log_ids.append(str(entry.get("id")))
            for reason in reasons:
                if reason not in existing.reasons:
                    existing.reasons.append(reason)
            if existing.correct_intent is None:
                existing.correct_intent = correct_intent
    return sorted(suspects.values(), key=lambda s: -s.count)


def bucket_stats(suspects: Iterable[Suspect]) -> dict[str, Any]:
    """Counts by predicted intent and by reason (occurrence-weighted)."""
    by_intent: Counter = Counter()
    by_reason: Counter = Counter()
    total = 0
    for s in suspects:
        total += s.count
        by_intent[s.predicted_intent or "unknown"] += s.count
        for reason in s.reasons:
            by_reason[reason] += s.count
    return {
        "total_occurrences": total,
        "by_intent": dict(by_intent.most_common()),
        "by_reason": dict(by_reason.most_common()),
    }


# ----------------------------------------------------------------------
# Annotation export + dataset merge
# ----------------------------------------------------------------------

def annotation_rows(suspects: Iterable[Suspect]) -> list[dict]:
    """Annotation rows: evaluation-format fields prefilled with the
    prediction / suspected gold, provenance under ``_feedback``.
    A human labels ``intent`` (null = unknown), ``action``,
    ``slots`` and ``misexecuted`` separately (docs/SHADOW.md
    标注字段）, then flips ``needs_review`` to false; merge
    strips ``_feedback``."""
    rows = []
    for s in suspects:
        row: dict[str, Any] = {
            "text": s.text,
            "intent": s.suspected_gold,
            "action": s.action or None,
            "slots": dict(s.slots),
            # Prefill only the derivable case (executed a tool
            # the user then corrected away from); the annotator
            # confirms, incl. slot-only misexecutions.
            "misexecuted": bool(
                s.action == "execute" and s.correct_intent
                and s.correct_intent != s.predicted_intent),
        }
        if s.state:
            row["state"] = s.state
        row["_feedback"] = {
            "predicted_intent": s.predicted_intent,
            "correct_intent": s.correct_intent,
            "action": s.action,
            "predicted_slots": dict(s.slots),
            "confidence": s.confidence,
            "reasons": list(s.reasons),
            "count": s.count,
            "log_ids": list(s.log_ids),
            "needs_review": True,
        }
        rows.append(row)
    return rows


def export_annotation(
    suspects: Iterable[Suspect], path: Union[str, Path]
) -> int:
    """Write annotation rows as JSONL; returns row count."""
    rows = annotation_rows(suspects)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


_DATASET_FIELDS = ("text", "intent", "slots", "state", "action",
                   "history", "intents", "misexecuted")


def _clean_example(row: dict) -> dict:
    # text/intent always survive (intent may be null == unknown);
    # optional fields only when present and non-empty.
    clean = {"text": row.get("text"), "intent": row.get("intent")}
    for k in _DATASET_FIELDS:
        # misexecuted=False is a label, not an absence: keep it.
        if k not in clean and (row.get(k) or k == "misexecuted"
                               and isinstance(row.get(k), bool)):
            clean[k] = row[k]
    return clean


def _example_key(row: dict) -> str:
    return "\x00".join([
        _norm(row.get("text") or ""),
        str(row.get("intent")),
        json.dumps(row.get("state") or {}, ensure_ascii=False,
                   sort_keys=True),
    ])


@dataclass
class MergeReport:
    added: int = 0
    duplicates: int = 0
    total: int = 0          # dataset size after merge
    skipped: int = 0        # unlabeled / locked-candidate shadow rows

    def to_dict(self) -> dict:
        return {"added": self.added, "duplicates": self.duplicates,
                "total": self.total, "skipped": self.skipped}


def _merge_provenance_ok(row: dict) -> bool:
    """Whitelist: provenance present => labeled dev only."""
    for key in ("_shadow", "_feedback"):
        if key not in row or row[key] is None:
            continue
        prov = row[key]
        if not isinstance(prov, dict):
            return False
        if prov.get("needs_review"):
            return False
        if prov.get("split") not in (None, "dev"):
            return False
    return True


def merge_into_dataset(
    rows: Union[Iterable[dict], str, Path],
    dataset_path: Union[str, Path],
) -> MergeReport:
    """Append human-labeled annotation rows to an evaluation
    dataset (JSONL), deduped on normalized text + gold intent +
    state. ``_feedback``/``_shadow`` provenance is stripped;
    only dataset fields survive. Creates the dataset file if
    absent. Provenance is a whitelist, fail-closed: a row
    carrying ``_shadow``/``_feedback`` merges only when every
    provenance block is a dict with ``needs_review`` falsy and
    ``split`` absent or ``"dev"``. Locked variants
    (``locked_candidate`` / ``locked-candidate`` / ``new_locked``
    / ``shadow_only`` / anything unrecognized), unlabeled rows
    and malformed provenance are skipped and counted, never
    merged into a dev dataset -- merging a locked candidate
    into dev is exactly how a locked set gets contaminated
    (docs/SHADOW.md 回流）. Rows with no provenance (plain
    human-labeled) merge as before."""
    if isinstance(rows, (str, Path)):
        rows = load_dataset(rows)
    dataset_path = Path(dataset_path)
    existing = load_dataset(dataset_path) if dataset_path.exists() else []
    seen = {_example_key(ex) for ex in existing}
    report = MergeReport(total=len(existing))
    new_rows = []
    for row in rows:
        if not isinstance(row, dict) or not row.get("text"):
            continue
        if not _merge_provenance_ok(row):
            report.skipped += 1
            continue
        clean = _clean_example(row)
        key = _example_key(clean)
        if key in seen:
            report.duplicates += 1
            continue
        seen.add(key)
        new_rows.append(clean)
        report.added += 1
    if new_rows:
        dataset_path.parent.mkdir(parents=True, exist_ok=True)
        with open(dataset_path, "a", encoding="utf-8") as fh:
            for row in new_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    report.total += report.added
    return report


def compare_evaluation(
    engine: EngineLike,
    before: Iterable[dict],
    after: Iterable[dict],
) -> dict[str, Any]:
    """Evaluate the same engine on the dataset before vs after a
    merge; returns both reports plus headline deltas. Accuracy on
    the enlarged set is expected to dip first -- the new examples
    are yesterday's errors; the point is they now regress visibly
    instead of silently."""
    before_report = evaluate(engine, list(before))
    after_report = evaluate(engine, list(after))
    return {
        "before": before_report.to_dict(),
        "after": after_report.to_dict(),
        "delta": {
            "total": after_report.total - before_report.total,
            "accuracy": round(
                after_report.accuracy - before_report.accuracy, 4),
            "unknown_correct": (
                after_report.unknown_correct
                - before_report.unknown_correct),
        },
    }


# ----------------------------------------------------------------------
# Shadow sampling + annotation validation + reflux routing
# (docs/SHADOW.md 取证：采样/标注/回流）. No service, no DB: the
# JSONL stream in, annotation JSONL out.
# ----------------------------------------------------------------------

# Feedback outcomes that mark a turn as a negative signal.
# CLARIFY_ANSWERED / EXECUTED are not negative on their own.
_NEGATIVE_OUTCOMES = frozenset(_OUTCOME_REASONS)

_ACTIONS = frozenset(
    {"execute", "clarify", "confirm", "fallback", "human",
     "escalate"})


def _stable_fraction(seed: Any, key: str) -> float:
    """Deterministic [0,1) from seed+key: sampling must be
    reproducible across runs/machines, and a turn's split must
    not change when later traffic is appended."""
    digest = hashlib.sha256(
        f"{seed}\x00{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def sample_shadow_turns(
    entries: Iterable[dict],
    *,
    consistent_per_bucket: int = 50,
    locked_fraction: float = 0.0,
    seed: Any = 0,
) -> list[dict]:
    """Sample shadow turns for human annotation (SHADOW.md 采样）.

    Per (namespace, toolset_hash) bucket -- scenarios/toolsets
    are never pooled, a pooled denominator hides one scene's
    recall/threshold problem:

    - **all** negative-signal turns (cancel / confirm-rejected /
      corrected / transferred / topic-switched / restated, or a
      ``correct_intent`` disagreeing with the prediction);
    - **all** divergence turns (shadow ``direct_hit`` whose top1
      disagrees with the online final intent, feedback
      correction overriding the weak label);
    - a deterministic random sample of the remaining
      consistent turns (``consistent_per_bucket``, default 50),
      to catch shadow and online being wrong together.

    Returns annotation rows (same shape as ``annotation_rows``,
    provenance under ``_shadow`` with ``needs_review=True``).
    ``locked_fraction`` > 0 deterministically withholds that
    share of sampled turns as ``split="locked_candidate"``
    *before* anyone labels or tunes on them -- the only rows
    eligible for a future locked set (see ``reflux_errors``);
    the rest are ``split="dev"``. Leave it 0 unless building a
    new locked set. Note the suspect-heavy mix is biased by
    construction: it is for error discovery (dev), and a locked
    set built from it measures the sampled slices, not traffic
    prevalence -- report it as such."""
    if not 0.0 <= locked_fraction < 1.0:
        raise ValueError("locked_fraction must be in [0, 1)")
    entries = list(entries)
    router_by_turn = {
        str(e["turn_id"]): e for e in entries
        if e.get("kind") == LOG_KIND_ROUTER and e.get("turn_id")}
    feedback_by_log: dict[str, dict] = {}
    feedback_by_turn: dict[str, dict] = {}
    for e in entries:
        if e.get("kind") != LOG_KIND_FEEDBACK:
            continue
        if e.get("log_id"):
            feedback_by_log[str(e["log_id"])] = e
        if e.get("turn_id"):
            feedback_by_turn[str(e["turn_id"])] = e

    turns = []          # (bucket, reasons, row) before consistent cut
    consistent: dict[tuple, list] = {}
    for entry in entries:
        if entry.get("kind") != LOG_KIND_RECOGNITION:
            continue
        result = entry.get("result") or {}
        turn_id = str(entry.get("turn_id") or "")
        router = router_by_turn.get(turn_id) or {}
        fb = feedback_by_turn.get(turn_id) \
            or feedback_by_log.get(str(entry.get("id"))) or {}
        namespace = entry.get("namespace") \
            or router.get("namespace") or "default"
        bucket = (namespace, router.get("toolset_hash"))
        predicted = result.get("intent")
        final = fb.get("correct_intent") or predicted
        reasons = []
        if fb.get("outcome") in _NEGATIVE_OUTCOMES or (
                fb.get("correct_intent") is not None
                and fb["correct_intent"] != predicted):
            reasons.append("negative")
        if router.get("raw_decision") == "direct_hit" and (
                router.get("top1") != final
                or (fb.get("outcome") in (
                    "user_corrected", "confirm_rejected")
                    and not fb.get("correct_intent"))):
            reasons.append("divergence")
        split = "locked_candidate" if _stable_fraction(
            seed, turn_id or str(entry.get("id"))) < locked_fraction \
            else "dev"
        row: dict[str, Any] = {
            "text": entry.get("text") or "",
            # Prefills only; annotator labels each field.
            "intent": final,
            "action": result.get("action"),
            "slots": dict(result.get("slots") or {}),
            "misexecuted": bool(
                result.get("action") == "execute"
                and fb.get("correct_intent")
                and fb["correct_intent"] != predicted),
            "_shadow": {
                "turn_id": turn_id or None,
                "log_id": entry.get("id"),
                "namespace": namespace,
                "toolset_hash": router.get("toolset_hash"),
                "sample_reasons": reasons,
                "split": split,
                "predicted_intent": predicted,
                "predicted_action": result.get("action"),
                "predicted_slots": dict(result.get("slots") or {}),
                "shadow_decision": router.get("raw_decision"),
                "shadow_intent": router.get("top1"),
                "feedback_outcome": fb.get("outcome"),
                "correct_intent": fb.get("correct_intent"),
                "needs_review": True,
            },
        }
        if entry.get("state"):
            row["state"] = entry["state"]
        if reasons:
            turns.append(row)
        else:
            row["_shadow"]["sample_reasons"] = ["consistent"]
            consistent.setdefault(bucket, []).append(row)
    for _bucket, rows in consistent.items():
        # Stable random order per bucket, independent of log
        # arrival order beyond the turn identity itself.
        rows.sort(key=lambda r: _stable_fraction(
            seed, "consistent\x00"
            + str(r["_shadow"]["turn_id"] or r["_shadow"]["log_id"])))
        turns.extend(rows[:max(0, int(consistent_per_bucket))])
    return turns


def write_annotation_rows(
    rows: Iterable[dict], path: Union[str, Path]) -> int:
    """Write annotation rows as JSONL; returns row count."""
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def _provenance(row: dict) -> dict:
    return row.get("_shadow") or row.get("_feedback") or {}


def validate_annotation_rows(rows: Iterable[dict]) -> list[str]:
    """Structural checks on labeled annotation rows; returns
    error strings (empty = clean). Intent/action/slots are
    labeled separately, so each is checked on its own:
    unknown is ``intent: null`` (never the string "unknown")
    with no slots and a non-executing action; ``misexecuted``
    must agree with the derivable facts (an executed turn whose
    gold intent/action/slots differ from the prediction *was*
    a misexecution -- under-reporting it is an error)."""
    errors: list[str] = []
    for i, row in enumerate(rows):
        where = f"row {i} ({(row.get('text') or '')[:20]!r})"
        if not isinstance(row, dict) or not row.get("text"):
            errors.append(f"{where}: missing text")
            continue
        if "intent" not in row:
            errors.append(f"{where}: missing intent (null=unknown)")
        intent = row.get("intent")
        if intent == "unknown":
            errors.append(
                f"{where}: intent 'unknown' string; use null")
        elif intent is not None and not (
                isinstance(intent, str) and intent):
            errors.append(f"{where}: intent must be str or null")
        action = row.get("action")
        if action not in _ACTIONS:
            errors.append(
                f"{where}: action {action!r} not in {sorted(_ACTIONS)}")
        slots = row.get("slots")
        if not isinstance(slots, dict):
            errors.append(f"{where}: slots must be a dict")
            slots = {}
        if intent is None:
            if slots:
                errors.append(
                    f"{where}: unknown intent must have empty slots")
            if action in ("execute", "clarify", "confirm"):
                errors.append(
                    f"{where}: unknown intent cannot {action}")
        misexecuted = row.get("misexecuted")
        if not isinstance(misexecuted, bool):
            errors.append(f"{where}: misexecuted must be bool")
            continue
        prov = _provenance(row)
        predicted_action = prov.get("predicted_action") \
            or prov.get("action")
        if misexecuted and predicted_action not in (None, "execute"):
            errors.append(
                f"{where}: misexecuted but predicted action was "
                f"{predicted_action!r}, not execute")
        if predicted_action == "execute" and not misexecuted and (
                intent != prov.get("predicted_intent")
                or action != "execute"
                or ("predicted_slots" in prov
                    and slots != prov["predicted_slots"])):
            errors.append(
                f"{where}: executed turn with gold differing from "
                "prediction must be misexecuted=true")
    return errors


def reflux_errors(
    rows: Iterable[dict],
    destination: str,
    *,
    existing_texts: Iterable[str] = (),
) -> list[str]:
    """Check labeled rows may reflux to ``destination``:
    ``dev`` | ``new_locked`` | ``shadow_only`` (SHADOW.md 回流）.

    - dev: labeled + valid; locked candidates refused (they
      must stay untouched until frozen, or the locked set is
      contaminated before it exists).
    - new_locked: labeled + valid + every row sampled as
      ``locked_candidate`` before tuning, and no exact-text
      overlap with ``existing_texts`` (pass dev + old locked
      texts). A locked set whose failures were inspected and
      tuned on retires to dev; build the next one from a later
      traffic window, never by re-slicing the same rows.
    - shadow_only: always allowed (unlabeled/ambiguous/masked-
      unrecoverable rows stay in shadow stats, enter no set).
    """
    if destination not in ("dev", "new_locked", "shadow_only"):
        raise ValueError(f"unknown destination: {destination!r}")
    rows = list(rows)
    if destination == "shadow_only":
        return []
    errors = validate_annotation_rows(rows)
    seen = {_norm(t) for t in existing_texts}
    for i, row in enumerate(rows):
        prov = _provenance(row)
        if prov.get("needs_review"):
            errors.append(f"row {i}: still needs_review (unlabeled)")
        split = prov.get("split")
        if destination == "dev" and split == "locked_candidate":
            errors.append(
                f"row {i}: locked_candidate must not enter dev")
        if destination == "new_locked":
            if split != "locked_candidate":
                errors.append(
                    f"row {i}: not a locked_candidate sampled "
                    "before tuning; cannot enter new_locked")
            if _norm(row.get("text") or "") in seen:
                errors.append(
                    f"row {i}: text overlaps dev/old locked set")
    return errors


# ----------------------------------------------------------------------
# Enrich candidates from confirmed rows
# ----------------------------------------------------------------------

def _locked_provenance(row: dict) -> bool:
    # Whitelist, same as merge: any split other than absent/dev
    # (locked-candidate spellings included) is locked provenance.
    for key in ("_shadow", "_feedback"):
        prov = row.get(key)
        if isinstance(prov, dict) \
                and prov.get("split") not in (None, "dev"):
            return True
    return False


def enrich_candidates(rows: Iterable[dict]) -> dict[str, list[str]]:
    """{gold_intent: [utterances]} from labeled rows. Only rows
    with a gold intent contribute; unreviewed annotation rows
    (``_feedback.needs_review`` with no correct_intent and gold ==
    prediction) are skipped -- feeding the model's own guess back
    as an example teaches it nothing. Locked provenance
    (``_shadow``/``_feedback`` split locked_candidate / locked /
    new_locked) and still-unlabeled shadow rows are refused
    unconditionally: enriching taxonomy examples from a locked
    row writes the exam into the textbook and voids every later
    locked number (same guard as merge_into_dataset)."""
    candidates: dict[str, list[str]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        gold = row.get("intent")
        text = (row.get("text") or "").strip()
        if not gold or not text:
            continue
        if _locked_provenance(row):
            continue
        shadow = row.get("_shadow")
        if isinstance(shadow, dict) and shadow.get("needs_review"):
            continue
        feedback = row.get("_feedback") or {}
        if feedback.get("needs_review") \
                and feedback.get("correct_intent") is None \
                and gold == feedback.get("predicted_intent"):
            continue
        bucket = candidates.setdefault(gold, [])
        if text not in bucket:
            bucket.append(text)
    return candidates


@dataclass
class ApplyEnrichReport:
    added: dict[str, list[str]] = field(default_factory=dict)
    dropped: dict[str, list[str]] = field(default_factory=dict)
    unknown_intents: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"added": self.added, "dropped": self.dropped,
                "unknown_intents": self.unknown_intents}


def apply_enrich_candidates(
    taxonomy: Taxonomy,
    candidates: dict[str, list[str]],
    limit_per_intent: int = 50,
) -> ApplyEnrichReport:
    """Append confirmed utterances to taxonomy examples through
    enrichment's cross-fire filter (duplicates / overlap with other
    intents' examples are dropped with reasons, never silently).
    Mutates the taxonomy in place and touches its version counter
    so recognizer caches rebuild."""
    report = ApplyEnrichReport()
    changed = False
    for intent, texts in candidates.items():
        spec = taxonomy.get(intent)
        if spec is None:
            report.unknown_intents.append(intent)
            continue
        kept, dropped = filter_example_candidates(
            texts, spec, taxonomy, limit=limit_per_intent)
        if kept:
            spec.examples.extend(kept)
            report.added[intent] = kept
            changed = True
        if dropped:
            report.dropped[intent] = dropped
    if changed:
        taxonomy.touch()
    return report
