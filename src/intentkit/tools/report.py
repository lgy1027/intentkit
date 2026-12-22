"""Offline shadow-traffic health report (docs/SHADOW.md executor).

Reads the reflux JSONL stream (``recognition`` / ``router_decision``
/ ``feedback`` records in one file, as written by
``AsyncJsonlLogSink``), pairs router decisions with the recognition
turn that followed them, and computes the SHADOW.md cutover
metrics with a three-state verdict: ``PASS`` / ``FAIL`` /
``INSUFFICIENT_DATA``. Sample shortage never yields PASS, however
clean the numbers look -- that is the whole point of the third
state.

Pairing is exact: router and recognition records of one turn
share ``turn_id``; ``feedback`` joins on ``turn_id`` when the
host reported one (``report_outcome(..., turn_id=...)``, possibly
turns later), else on ``log_id``; a reported
``correct_intent`` overrides the online final intent (weak label).
Records missing the structured fields (``turn_id`` /
``raw_decision`` / ``top1_risk`` / ``expanded``) are legacy logs:
counted and excluded, never fuzzy-joined or guessed from trace
strings.

Shadow verdict: in shadow mode the logged ``decision`` is forced
to ``low_confidence`` (routing untouched), so the raw three-state
verdict is read from ``raw_decision``. Logs written before
``raw_decision`` was recorded cannot support a direct-precision
number; they are counted and reported as such, never guessed.

Streaming: lines are aggregated one at a time; only compact
per-turn state (plus raw records of direct-hit turns, needed for
divergence export) is retained. Corrupt / truncated lines are
skipped and counted. ``toolset_hash`` bucketing defaults to the
newest hash seen; older-hash turns are excluded and counted.

Risk tiers come from the router record's ``top1_risk`` (frozen
at decision time). Direct hits without it are legacy/unverifiable
and make the high-risk gate INSUFFICIENT_DATA, never PASS.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Union

from ..feedback import (
    LOG_KIND_FEEDBACK, LOG_KIND_RECOGNITION, LOG_KIND_ROUTER)

DIRECT = "direct_hit"
GRAY = "gray_zone"
LOW = "low_confidence"
UNKNOWN = "unknown"

# SHADOW.md gates. prod expansion: <=15% pass; 15-20% FAIL
# (borderline recall -- inspect top-k misses before cutover);
# >20% FAIL (recall degraded -- fix the retriever first).
# Borderline is a FAIL, not INSUFFICIENT_DATA: the sample was
# measured, it just did not clear the bar. dogfood: <=20%.
_PROFILES = {
    "prod": {"min_direct": 200, "precision": 0.97, "oos": 0.015,
             "expansion_pass": 0.15, "expansion_fail": 0.20},
    "dogfood": {"min_direct": 50, "precision": 0.97, "oos": 0.015,
                "expansion_pass": 0.20, "expansion_fail": 0.20},
}

@dataclass
class Gate:
    name: str
    measured: str
    threshold: str
    status: str            # PASS | FAIL | INSUFFICIENT_DATA | WARN
    detail: str = ""

    def to_dict(self) -> dict:
        return {"name": self.name, "measured": self.measured,
                "threshold": self.threshold, "status": self.status,
                "detail": self.detail}


@dataclass
class Divergence:
    turn_id: str
    text: str
    shadow_intent: Optional[str]
    shadow_confidence: Optional[float]
    active_intent: Optional[str]
    feedback: str = ""
    path: str = ""
    _raw: list = field(default_factory=list, repr=False)

    def to_dict(self) -> dict:
        return {"turn_id": self.turn_id, "text": self.text,
                "shadow_intent": self.shadow_intent,
                "shadow_confidence": self.shadow_confidence,
                "active_intent": self.active_intent,
                "feedback": self.feedback, "path": self.path}


@dataclass
class ShadowReport:
    profile: str
    verdict: str                       # PASS|FAIL|INSUFFICIENT_DATA
    toolset_hash: Optional[str] = None
    turns: int = 0                     # paired router+recognition
    valid_turns: int = 0               # paired, structured fields ok
    router_records: int = 0
    recognition_records: int = 0
    feedback_records: int = 0
    feedback_coverage: float = 0.0
    corrupt_lines: int = 0
    skipped_old_hash: int = 0
    unpaired_router: int = 0
    unpaired_recognition: int = 0
    legacy_turns: int = 0              # missing structured fields
    decision_mix: dict = field(default_factory=dict)
    direct_total: int = 0
    direct_correct: int = 0
    direct_precision: Optional[float] = None
    low_risk_direct: int = 0
    low_risk_direct_correct: int = 0
    low_risk_precision: Optional[float] = None
    high_risk_direct: int = 0
    high_risk_false_direct: int = 0
    unknown_risk_direct: int = 0
    oos_turns: int = 0
    oos_false_direct: int = 0
    oos_false_direct_rate: Optional[float] = None
    expansion_turns: int = 0
    expansion_rate: Optional[float] = None
    degraded_errors: int = 0
    degraded_rate: float = 0.0
    # Shadow-audit observation fields (optional in logs; absent
    # on older records, never part of the legacy gate).
    raw_len_p50: Optional[float] = None
    raw_len_p90: Optional[float] = None
    raw_len_p99: Optional[float] = None
    denoised_changed_turns: int = 0
    rule_hit_kind_counts: dict = field(default_factory=dict)
    gates_fired_counts: dict = field(default_factory=dict)
    latency_p50_ms: Optional[float] = None
    latency_p95_ms: Optional[float] = None
    # Cost + funnel observation (structured fields only; legacy
    # logs without llm_calls yield None, never a guessed number).
    llm_calls_per_turn: Optional[float] = None
    llm_calls_total: int = 0
    llm_calls_turns: int = 0
    source_mix: dict = field(default_factory=dict)
    gates: list = field(default_factory=list)
    divergences: list = field(default_factory=list)
    divergence_total: int = 0
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {k: v for k, v in vars(self).items()
             if k not in ("gates", "divergences")}
        d["gates"] = [g.to_dict() for g in self.gates]
        d["divergences"] = [x.to_dict() for x in self.divergences]
        return d

    def export_divergences(self, path: Union[str, Path]) -> int:
        """Write divergence turns' raw records as JSONL in the
        original log format -- drag the file into
        tools/trace_viewer.html for manual review."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        n = 0
        with open(path, "w", encoding="utf-8") as fh:
            for div in self._all_divergences:
                for raw in div._raw:
                    fh.write(json.dumps(raw, ensure_ascii=False)
                             + "\n")
                    n += 1
        return n

    # full divergence list (divergences is display-capped)
    _all_divergences: list = field(default_factory=list, repr=False)

    def to_text(self) -> str:
        pct = lambda v: "-" if v is None else f"{v * 100:.1f}%"
        ms = lambda v: "-" if v is None else f"{v:.1f}ms"
        lines = [
            f"shadow 体检报告 profile={self.profile} "
            f"toolset_hash={self.toolset_hash or '-'}",
            f"数据切片 toolset_hash="
            f"{(self.toolset_hash or '-')[:8]} "
            f"valid_turns={self.valid_turns} "
            f"skipped_other_hash={self.skipped_old_hash} "
            f"skipped_legacy={self.legacy_turns} "
            f"corrupt_lines={self.corrupt_lines}",
            f"配对轮次 {self.turns}（router {self.router_records} / "
            f"recognition {self.recognition_records} / "
            f"feedback {self.feedback_records}，覆盖率 "
            f"{pct(self.feedback_coverage)}）"
            + (f"；跳过旧 hash 日志 {self.skipped_old_hash} 条"
               if self.skipped_old_hash else "")
            + (f"；损坏行 {self.corrupt_lines} 条"
               if self.corrupt_lines else "")
            + (f"；未配对 router {self.unpaired_router} / "
               f"recognition {self.unpaired_recognition}"
               if self.unpaired_router
               or self.unpaired_recognition else ""),
            f"三态占比 direct {pct(self.decision_mix.get(DIRECT))} / "
            f"gray {pct(self.decision_mix.get(GRAY))} / "
            f"low {pct(self.decision_mix.get(LOW))}",
            f"direct 精度 {pct(self.direct_precision)}"
            f"（{self.direct_correct}/{self.direct_total}）；"
            f"低风险 direct 精度 {pct(self.low_risk_precision)}"
            f"（{self.low_risk_direct_correct}/"
            f"{self.low_risk_direct}）",
            f"高风险 direct {self.high_risk_direct}，误直达 "
            f"{self.high_risk_false_direct}；风险未知 direct "
            f"{self.unknown_risk_direct}",
            f"OOS 误直达率 {pct(self.oos_false_direct_rate)}"
            f"（{self.oos_false_direct}/{self.oos_turns}）",
            f"none_of_above 扩容率 {pct(self.expansion_rate)}"
            f"（{self.expansion_turns}/{self.valid_turns}，"
            f"分母=有效配对轮次）",
            f"degraded_errors: {self.degraded_errors} "
            f"({pct(self.degraded_rate)})",
            f"观察 raw_len P50/P90/P99 "
            f"{self.raw_len_p50}/{self.raw_len_p90}/"
            f"{self.raw_len_p99} denoised_changed="
            f"{self.denoised_changed_turns} "
            f"rule_hit_kind={self.rule_hit_kind_counts} "
            f"gates_fired={self.gates_fired_counts}",
            f"前置层延迟 P50 {ms(self.latency_p50_ms)} / "
            f"P95 {ms(self.latency_p95_ms)}（观测护栏 ≤30ms）",
            f"成本 llm_calls_per_turn="
            f"{'-' if self.llm_calls_per_turn is None else round(self.llm_calls_per_turn, 3)}"
            f"（{self.llm_calls_total}/{self.llm_calls_turns}）"
            f" 分步命中 source_mix={self.source_mix}",
            "",
            "切流判定（对照 docs/SHADOW.md）：",
        ]
        for g in self.gates:
            lines.append(
                f"  [{g.status}] {g.name}: 实测 {g.measured} / "
                f"门槛 {g.threshold}"
                + (f"（{g.detail}）" if g.detail else ""))
        lines.append(f"结论: {self.verdict}")
        for note in self.notes:
            lines.append(f"注: {note}")
        if self.divergences:
            lines += ["", f"分歧样本（共 {self.divergence_total} 条，"
                          f"列前 {len(self.divergences)} 条）："]
            for d in self.divergences:
                conf = ("" if d.shadow_confidence is None
                        else f", {d.shadow_confidence:.2f}")
                lines.append(f"[{d.turn_id}] 原文: {d.text!r}")
                lines.append(
                    f"  shadow: direct({d.shadow_intent}{conf}) | "
                    f"active: {d.active_intent}"
                    + (f" | feedback: {d.feedback}"
                       if d.feedback else ""))
                if d.path:
                    lines.append(f"  path: {d.path}")
        return "\n".join(lines)


def _percentile(sorted_vals: list, q: float) -> Optional[float]:
    if not sorted_vals:
        return None
    idx = min(len(sorted_vals) - 1,
              max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def _iter_lines(source) -> Iterable[str]:
    if isinstance(source, (str, Path)):
        with open(source, encoding="utf-8") as fh:
            yield from fh
        return
    if isinstance(source, (list, tuple)) and source and all(
            isinstance(s, Path) or (
                isinstance(s, str)
                and not s.lstrip().startswith("{")
                and "\n" not in s and len(s) < 4096)
            for s in source):
        for p in source:
            with open(p, encoding="utf-8") as fh:
                yield from fh
        return
    for item in source:  # iterable of dicts or JSON lines
        yield item if isinstance(item, str) else json.dumps(
            item, ensure_ascii=False)


def summarize_shadow_logs(
    source,
    profile: str = "prod",
    toolset_hash: Optional[str] = None,
    all_hashes: bool = False,
    max_divergences: int = 20,
) -> ShadowReport:
    """Aggregate reflux JSONL into a ShadowReport.

    ``source``: a log path, a list of paths (e.g. daily-rotated
    files), or an iterable of dicts / JSON lines. ``profile``:
    ``prod`` | ``dogfood`` (SHADOW.md gates). By default only the
    newest ``toolset_hash`` is counted; pass ``toolset_hash`` to
    pick one or ``all_hashes=True`` to merge (not recommended for
    cutover decisions). Risk tiering uses the logged ``top1_risk``.
    """
    if profile not in _PROFILES:
        raise ValueError(f"unknown profile: {profile!r}")
    cfg = _PROFILES[profile]

    report = ShadowReport(profile=profile, verdict="INSUFFICIENT_DATA")
    pending_router: dict[str, dict] = {}
    pending_recog: dict[str, dict] = {}
    turns: list[dict] = []            # compact paired turns
    turn_by_log_id: dict[str, dict] = {}
    turn_by_turn_id: dict[str, dict] = {}
    pending_feedback: dict[str, dict] = {}       # by log_id
    pending_feedback_turn: dict[str, dict] = {}  # by turn_id
    router_by_hash: dict[Any, dict] = {}
    hash_order: list = []
    feedback_ids: set = set()

    def router_bucket(h) -> dict:
        if h not in router_by_hash:
            router_by_hash[h] = {"n": 0, "degraded": 0,
                                 "decisions": defaultdict(int),
                                 "latencies": []}
            hash_order.append(h)
        return router_by_hash[h]

    def pair(router: dict, recog: dict) -> None:
        result = recog.get("result") or {}
        trace = recog.get("trace") or []
        final = result.get("intent") or UNKNOWN
        # Legacy = any structured field the metrics need is absent.
        # Such turns are counted and excluded from every gate;
        # nothing is inferred from trace strings.
        legacy = (
            router.get("raw_decision") is None
            or router.get("top1_risk") is None
            or not isinstance(recog.get("expanded"), bool))
        turn = {
            "id": recog.get("id"),
            "turn_id": recog.get("turn_id") or router.get("turn_id"),
            "text": recog.get("text") or "",
            "hash": router.get("toolset_hash"),
            "decision": router.get("raw_decision"),
            "legacy": legacy, "top1": router.get("top1"),
            "top1_risk": router.get("top1_risk"),
            "top1_confidence": router.get("top1_confidence"),
            "final": final, "expanded": bool(recog.get("expanded")),
            "raw_len": recog.get("raw_len"),
            "denoised_changed": recog.get("denoised_changed"),
            "rule_hit_kind": recog.get("rule_hit_kind"),
            "gates_fired": recog.get("gates_fired"),
            "feedback": None,
            "llm_calls": recog.get("llm_calls"),
            "source": result.get("source"),
            # trace only for divergence display, never for metrics
            "path": " -> ".join(
                f"{t.get('stage')}({t.get('detail')})"
                for t in trace),
            "raw": [router, recog],
        }
        turns.append(turn)
        if turn["turn_id"]:
            turn_by_turn_id[str(turn["turn_id"])] = turn
            fb = pending_feedback_turn.pop(str(turn["turn_id"]), None)
            if fb is not None:
                turn["feedback"] = fb
        if turn["id"]:
            turn_by_log_id[str(turn["id"])] = turn
            if turn["feedback"] is None:
                fb = pending_feedback.pop(str(turn["id"]), None)
                if fb is not None:
                    turn["feedback"] = fb

    for line in _iter_lines(source):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            entry = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            report.corrupt_lines += 1
            continue
        if not isinstance(entry, dict):
            report.corrupt_lines += 1
            continue
        kind = entry.get("kind")
        if kind == LOG_KIND_ROUTER:
            report.router_records += 1
            bucket = router_bucket(entry.get("toolset_hash"))
            bucket["n"] += 1
            if entry.get("status") == "degraded" \
                    or entry.get("error"):
                bucket["degraded"] += 1
            if entry.get("raw_decision"):
                bucket["decisions"][entry["raw_decision"]] += 1
            if isinstance(entry.get("latency_ms"), (int, float)):
                bucket["latencies"].append(float(entry["latency_ms"]))
            tid = entry.get("turn_id")
            if tid and tid in pending_recog:
                pair(entry, pending_recog.pop(tid))
            elif tid:
                pending_router[tid] = entry
            else:
                report.legacy_turns += 1
        elif kind == LOG_KIND_RECOGNITION:
            report.recognition_records += 1
            tid = entry.get("turn_id")
            if tid and tid in pending_router:
                pair(pending_router.pop(tid), entry)
            elif tid:
                pending_recog[tid] = entry
            else:
                report.legacy_turns += 1
        elif kind == LOG_KIND_FEEDBACK:
            report.feedback_records += 1
            log_id = str(entry.get("log_id") or "")
            fb_turn_id = str(entry.get("turn_id") or "")
            if log_id:
                feedback_ids.add(log_id)
            # turn_id is the preferred join key: the host may
            # report turns later, when only result.turn_id was
            # persisted. log_id remains the fallback.
            turn = (turn_by_turn_id.get(fb_turn_id)
                    if fb_turn_id else None) \
                or (turn_by_log_id.get(log_id) if log_id else None)
            if turn is not None:
                turn["feedback"] = entry
            elif fb_turn_id:
                pending_feedback_turn[fb_turn_id] = entry
            elif log_id:
                pending_feedback[log_id] = entry
        # unknown kinds are ignored, not corrupt

    report.unpaired_router = len(pending_router)
    report.unpaired_recognition = len(pending_recog)

    # toolset_hash bucket selection: newest hash with paired turns
    # (fall back to newest router hash), unless pinned / merged.
    if all_hashes:
        chosen = None
        selected = turns
        buckets = list(router_by_hash.values())
    else:
        chosen = toolset_hash
        if chosen is None:
            paired_hashes = [t["hash"] for t in turns]
            chosen = paired_hashes[-1] if paired_hashes else (
                hash_order[-1] if hash_order else None)
        selected = [t for t in turns if t["hash"] == chosen]
        report.skipped_old_hash = len(turns) - len(selected)
        buckets = [router_by_hash[chosen]] \
            if chosen in router_by_hash else []
    report.toolset_hash = chosen
    report.turns = len(selected)

    total_router = sum(b["n"] for b in buckets)
    decisions: dict[str, int] = defaultdict(int)
    latencies: list[float] = []
    for b in buckets:
        report.degraded_errors += b["degraded"]
        latencies.extend(b["latencies"])
        for k, v in b["decisions"].items():
            decisions[k] += v
    if total_router:
        report.degraded_rate = report.degraded_errors / total_router
        report.decision_mix = {
            k: decisions.get(k, 0) / total_router
            for k in (DIRECT, GRAY, LOW)}
    latencies.sort()
    report.latency_p50_ms = _percentile(latencies, 0.50)
    report.latency_p95_ms = _percentile(latencies, 0.95)

    divergences: list[Divergence] = []
    feedback_turns = 0
    for turn in selected:
        fb = turn["feedback"]
        if fb is not None:
            feedback_turns += 1
        final = turn["final"]
        corrected_unknown = False
        if fb is not None and fb.get("correct_intent"):
            final = fb["correct_intent"]
        elif fb is not None and fb.get("outcome") in (
                "user_corrected", "confirm_rejected"):
            corrected_unknown = True
        if turn["legacy"]:
            report.legacy_turns += 1
            continue
        if turn["expanded"]:
            report.expansion_turns += 1
        if final == UNKNOWN and not corrected_unknown:
            report.oos_turns += 1
        if turn["decision"] != DIRECT:
            continue
        report.direct_total += 1
        correct = (not corrected_unknown
                   and turn["top1"] == final)
        if correct:
            report.direct_correct += 1
        risk = turn["top1_risk"]
        if risk == "low":
            report.low_risk_direct += 1
            if correct:
                report.low_risk_direct_correct += 1
        elif risk == "high":
            report.high_risk_direct += 1
            if not correct:
                report.high_risk_false_direct += 1
        else:
            report.unknown_risk_direct += 1
        if final == UNKNOWN and not corrected_unknown:
            report.oos_false_direct += 1
        if not correct:
            raw = list(turn["raw"])
            if fb is not None:
                raw.append(fb)
            divergences.append(Divergence(
                turn_id=str(turn["turn_id"] or turn["id"] or ""),
                text=turn["text"],
                shadow_intent=turn["top1"],
                shadow_confidence=turn["top1_confidence"],
                active_intent=final if not corrected_unknown
                else f"{final} (被纠正)",
                feedback=(f"{fb.get('outcome')}"
                          + (f"->{fb['correct_intent']}"
                             if fb.get("correct_intent") else ""))
                if fb is not None else "",
                path=turn["path"], _raw=raw))
    valid = [t for t in selected if not t["legacy"]]
    report.valid_turns = len(valid)
    raw_lens = sorted(
        float(t["raw_len"]) for t in valid
        if isinstance(t.get("raw_len"), (int, float)))
    report.raw_len_p50 = _percentile(raw_lens, 0.50)
    report.raw_len_p90 = _percentile(raw_lens, 0.90)
    report.raw_len_p99 = _percentile(raw_lens, 0.99)
    report.denoised_changed_turns = sum(
        1 for t in valid if t.get("denoised_changed") is True)
    for t in valid:
        kind = t.get("rule_hit_kind")
        if isinstance(kind, str) and kind:
            report.rule_hit_kind_counts[kind] = \
                report.rule_hit_kind_counts.get(kind, 0) + 1
        gates = t.get("gates_fired")
        if isinstance(gates, list):
            for gate in gates:
                if isinstance(gate, str) and gate:
                    report.gates_fired_counts[gate] = \
                        report.gates_fired_counts.get(gate, 0) + 1
    cost_turns = [t for t in valid
                  if isinstance(t.get("llm_calls"), (int, float))]
    report.llm_calls_turns = len(cost_turns)
    report.llm_calls_total = int(sum(t["llm_calls"] for t in cost_turns))
    if cost_turns:
        report.llm_calls_per_turn = \
            report.llm_calls_total / len(cost_turns)
    if valid:
        mix: dict = defaultdict(int)
        for t in valid:
            mix[str(t.get("source") or "unknown")] += 1
        report.source_mix = {
            k: round(v / len(valid), 4) for k, v in sorted(mix.items())}
        report.feedback_coverage = feedback_turns / len(valid)
        report.expansion_rate = report.expansion_turns / len(valid)
    if report.direct_total:
        report.direct_precision = \
            report.direct_correct / report.direct_total
    if report.low_risk_direct:
        report.low_risk_precision = \
            report.low_risk_direct_correct / report.low_risk_direct
    if report.oos_turns:
        report.oos_false_direct_rate = \
            report.oos_false_direct / report.oos_turns
    report.divergence_total = len(divergences)
    report._all_divergences = divergences
    report.divergences = divergences[:max_divergences]

    # -- gates ------------------------------------------------------
    gates: list[Gate] = []
    pct = lambda v: "-" if v is None else f"{v * 100:.1f}%"
    sample, sample_correct = report.low_risk_direct, \
        report.low_risk_direct_correct
    sample_label = "低风险 direct"
    precision = sample_correct / sample if sample else None
    if sample < cfg["min_direct"]:
        gates.append(Gate(
            "低风险 direct 精度",
            f"{pct(precision)}（{sample_correct}/{sample}）",
            f"样本 ≥{cfg['min_direct']} 且精度 "
            f"≥{pct(cfg['precision'])}",
            "INSUFFICIENT_DATA",
            f"{sample_label} 还差 {cfg['min_direct'] - sample} 条"))
    elif precision is not None and precision >= cfg["precision"]:
        gates.append(Gate(
            "低风险 direct 精度",
            f"{pct(precision)}（{sample_correct}/{sample}）",
            f"样本 ≥{cfg['min_direct']} 且精度 "
            f"≥{pct(cfg['precision'])}", "PASS"))
    else:
        gates.append(Gate(
            "低风险 direct 精度",
            f"{pct(precision)}（{sample_correct}/{sample}）",
            f"样本 ≥{cfg['min_direct']} 且精度 "
            f"≥{pct(cfg['precision'])}", "FAIL"))

    if report.high_risk_false_direct > 0:
        gates.append(Gate("高风险误直达", 
                          str(report.high_risk_false_direct),
                          "0", "FAIL"))
    elif report.unknown_risk_direct > 0:
        gates.append(Gate(
            "高风险误直达", "0（已判定部分）", "0",
            "INSUFFICIENT_DATA",
            f"{report.unknown_risk_direct} 条 direct 风险未知，"
            "日志缺 top1_risk"))
    elif report.direct_total == 0:
        gates.append(Gate("高风险误直达", "-", "0",
                          "INSUFFICIENT_DATA", "无 direct 样本"))
    else:
        gates.append(Gate("高风险误直达", "0", "0", "PASS"))

    if report.oos_turns == 0:
        gates.append(Gate("OOS 误直达率", "-", pct(cfg["oos"]),
                          "INSUFFICIENT_DATA", "无 OOS 轮次"))
    elif report.oos_false_direct_rate is not None and \
            report.oos_false_direct_rate <= cfg["oos"]:
        gates.append(Gate(
            "OOS 误直达率",
            f"{pct(report.oos_false_direct_rate)}"
            f"（{report.oos_false_direct}/{report.oos_turns}）",
            f"≤{pct(cfg['oos'])}", "PASS"))
    else:
        gates.append(Gate(
            "OOS 误直达率",
            f"{pct(report.oos_false_direct_rate)}"
            f"（{report.oos_false_direct}/{report.oos_turns}）",
            f"≤{pct(cfg['oos'])}", "FAIL"))

    expansion_measured = (
        f"{pct(report.expansion_rate)}"
        f"（{report.expansion_turns}/{report.valid_turns}）")
    if not valid:
        gates.append(Gate("扩容率", "-",
                          f"≤{pct(cfg['expansion_pass'])}",
                          "INSUFFICIENT_DATA", "无配对轮次"))
    elif report.expansion_rate is not None and \
            report.expansion_rate <= cfg["expansion_pass"]:
        gates.append(Gate("扩容率", expansion_measured,
                          f"≤{pct(cfg['expansion_pass'])}", "PASS"))
    elif report.expansion_rate is not None and \
            report.expansion_rate > cfg["expansion_fail"]:
        gates.append(Gate(
            "扩容率", expansion_measured,
            f"≤{pct(cfg['expansion_pass'])}", "FAIL",
            "FAIL (recall degraded: fix retriever before "
            "tuning thresholds)"))
    else:
        # 15-20% borderline is a measured FAIL, not missing data.
        gates.append(Gate(
            "扩容率", expansion_measured,
            f"≤{pct(cfg['expansion_pass'])}", "FAIL",
            "FAIL (borderline recall: inspect top-k misses "
            "before cutover)"))
    report.gates = gates

    statuses = {g.status for g in gates}
    if "FAIL" in statuses:
        report.verdict = "FAIL"
    elif statuses == {"PASS"}:
        report.verdict = "PASS"
    else:
        report.verdict = "INSUFFICIENT_DATA"
    if report.legacy_turns:
        report.notes.append(
            f"{report.legacy_turns} 条旧格式日志缺结构化字段"
            "（turn_id/raw_decision/top1_risk/expanded），"
            "不计入判定；升级后新日志才可验收")
    if profile == "dogfood":
        report.notes.append(
            "dogfood 档另需跑满 7 天且分歧样本全量人工复核，"
            "报告无法替代")
    return report


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="intentkit report",
        description="shadow 日志体检：六个数 + 三态切流判定"
                    "（docs/SHADOW.md）",
        epilog="退出码: PASS=0 / FAIL=1 / INSUFFICIENT_DATA=3"
               "（数据不足，样本不够不给 PASS）")
    parser.add_argument("logs", nargs="+",
                        help="回流 JSONL 路径（可多个，如按天切分）")
    parser.add_argument("--profile", choices=sorted(_PROFILES),
                        default="prod")
    parser.add_argument("--hash", dest="toolset_hash", default=None,
                        help="只统计指定 toolset_hash")
    parser.add_argument("--all-hashes", action="store_true",
                        help="合并全部 toolset_hash（不推荐切流判定）")
    parser.add_argument("--export-divergences", default=None,
                        help="分歧轮次原始记录导出 JSONL 路径")
    parser.add_argument("--json", action="store_true",
                        help="输出 JSON 而不是文本")
    args = parser.parse_args(argv)
    report = summarize_shadow_logs(
        args.logs, profile=args.profile,
        toolset_hash=args.toolset_hash, all_hashes=args.all_hashes)
    if args.export_divergences:
        report.export_divergences(args.export_divergences)
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False,
                         indent=2))
    else:
        print(report.to_text())
    return {"PASS": 0, "FAIL": 1}.get(report.verdict, 3)


if __name__ == "__main__":
    sys.exit(main())
