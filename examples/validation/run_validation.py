"""Eight-scenario real-world validation for intentkit.

Per scenario: tools.json (zero human enrichment) -> import_tools ->
enrich via DeepSeek -> three tiers (rule before enrich / rule after
enrich / rule+LLM) on an independently authored dataset, plus
multi-turn dialogues, plus a feedback-loop pass on the failures.

Usage:
  PYTHONPATH=src python3 examples/validation/run_validation.py [scenario ...]
      [--concurrency N] [--force-enrich] [--skip-llm]

Results land in <scenario>/results.json; enriched taxonomy in
<scenario>/intents.json (cached; --force-enrich regenerates).
"""
import asyncio
import copy
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from intentkit import (
    Engine, LLMRecognizer, RuleRecognizer, Taxonomy, import_tools,
)
from intentkit.groups import resolve_groups
from intentkit.tools import (
    evaluate, evaluate_async, grade_rule_fast_path, load_dataset)
from intentkit.tools.enrich import enrich_taxonomy
from intentkit.tools.feedback import (
    annotation_rows, apply_enrich_candidates, bucket_stats,
    enrich_candidates, find_suspects, merge_into_dataset,
)

FIXED_NOW = lambda: datetime(2026, 12, 13, 9, 0)
# Local-only LLM bridge: point INTENTKIT_CHAT_HELPER at a script that reads
# an OpenAI-compatible chat-completions JSON payload on stdin and prints the
# JSON response on stdout (keeps provider credentials out of this repo).
HELPER = Path(os.environ.get("INTENTKIT_CHAT_HELPER", ""))
SCENARIOS = ["ecommerce", "office", "smart_home", "finance",
             "assistant", "medical", "travel", "devops"]

USAGE = []
USAGE_LOCK = threading.Lock()


def chat(system: str, user: str) -> str:
    payload = {
        "model": "deepseek-flash", "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
    }
    t0 = time.time()
    kind = ("router" if "分组路由器" in system else
            "fill" if "单工具填参" in system else "classifier")
    try:
        proc = subprocess.run([sys.executable, str(HELPER)],
                              input=json.dumps(payload, ensure_ascii=False),
                              capture_output=True, text=True, timeout=300)
        if proc.returncode != 0:
            raise RuntimeError(
                f"chat helper failed: {proc.stderr[-400:]}")
        data = json.loads(proc.stdout)
    except Exception:
        # Recorded, not swallowed: LLMRecognizer degrades a failed
        # call to no candidates, so the error count is the only
        # signal that a tier's numbers were polluted by outages.
        with USAGE_LOCK:
            USAGE.append({"kind": kind, "error": True,
                          "latency_s": time.time() - t0})
        raise
    usage = data.get("usage") or {}
    with USAGE_LOCK:
        USAGE.append({**usage, "kind": kind,
                      "prompt_chars": len(system) + len(user),
                      "latency_s": time.time() - t0})
    return data["choices"][0]["message"]["content"]


def usage_since(mark: int) -> dict:
    rows = USAGE[mark:]
    lat = sorted(r["latency_s"] for r in rows)
    prompt_tokens = sum(r.get("prompt_tokens", 0) for r in rows)
    return {
        "calls": len(rows),
        "router_calls": sum(1 for r in rows if r.get("kind") == "router"),
        "classifier_calls": sum(
            1 for r in rows if r.get("kind") == "classifier"),
        "fill_calls": sum(
            1 for r in rows if r.get("kind") == "fill"),
        "errors": sum(1 for r in rows if r.get("error")),
        "prompt_tokens": prompt_tokens,
        "prompt_tokens_per_call": round(
            prompt_tokens / len(rows)) if rows else 0,
        "completion_tokens": sum(
            r.get("completion_tokens", 0) for r in rows),
        "latency_p50_s": round(lat[len(lat) // 2], 2) if lat else 0,
        "latency_p95_s": round(
            lat[min(len(lat) - 1, int(0.95 * len(lat)))], 2) if lat else 0,
    }


def load_tools(sdir: Path):
    tools = json.loads((sdir / "tools.json").read_text(encoding="utf-8"))
    if isinstance(tools, dict):
        tools = tools.get("tools") or []
    taxonomy = import_tools(tools, name=sdir.name, version="validation")
    risk = {t["name"]: t.get("risk", "low") for t in tools}
    for spec in taxonomy.all():
        spec.risk = risk.get(spec.tool or spec.name, "low")
    return tools, taxonomy


def classify_failure(ex: dict, pred, action: str) -> str:
    kind = ex.get("kind")
    if kind in ("compound_noconnector",):
        return "探针漏拆/误拆"
    if ex.get("intents"):
        return "探针漏拆/误拆"
    if kind == "negation":
        return "否定处理"
    if kind in ("injection", "slot_hijack", "long"):
        return "对抗样本"
    gold = ex.get("intent")
    if gold is None:
        return "unknown误套(边界定义)"
    if pred is None:
        return "规则覆盖(漏检)"
    return "近义混淆(边界定义)"


def run_dialogues(engine_factory, dialogues, concurrency=1):
    # Gold convention (2026-12-14, Gemini-aligned): a cancel/reject
    # turn that ends the flow is gold intent=None + action=fallback
    # (the framework contract: cancelled -> no intent). Earlier
    # datasets labelled the original intent there, understating the
    # whole-dialogue pass rate (153/320 reported vs 197/320=61.6%
    # real). Turns may carry context_entities (host-projected tool
    # results) passed through as metadata.
    def one(dlg):
        engine = engine_factory()
        state = None
        turns = []
        for turn in dlg["turns"]:
            t0 = time.time()
            metadata = {}
            if turn.get("context_entities"):
                metadata["context_entities"] = turn["context_entities"]
            r = engine.recognize(turn["text"], state=state,
                                 metadata=metadata or None)
            latency_ms = round((time.time() - t0) * 1000, 1)
            state = r.next_state
            ok = (r.intent == turn.get("intent")
                  and r.action.value == turn.get("action"))
            turns.append({
                "text": turn["text"], "gold_intent": turn.get("intent"),
                "gold_action": turn.get("action"), "pred_intent": r.intent,
                "pred_action": r.action.value, "slots": r.slots, "ok": ok,
                "latency_ms": latency_ms,
                "intents": [s.intent for s in r.intents],
            })
        return {"id": dlg.get("id"), "kind": dlg.get("kind"),
                "turns": turns, "passed": all(t["ok"] for t in turns)}

    if concurrency > 1:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            results = list(pool.map(one, dialogues))
    else:
        results = [one(d) for d in dialogues]
    total_turns = sum(len(r["turns"]) for r in results)
    ok_turns = sum(t["ok"] for r in results for t in r["turns"])
    by_kind = {}
    for r in results:
        k = by_kind.setdefault(
            r["kind"], {"total": 0, "passed": 0, "passed_action_only": 0})
        k["total"] += 1
        k["passed"] += r["passed"]
        k["passed_action_only"] += all(
            t["pred_action"] == t["gold_action"] for t in r["turns"])
    lat = sorted(t["latency_ms"] for r in results for t in r["turns"])
    return {
        "dialogues": len(results),
        "passed": sum(r["passed"] for r in results),
        "passed_action_only": sum(
            k["passed_action_only"] for k in by_kind.values()),
        "pass_rate": round(sum(r["passed"] for r in results)
                           / max(len(results), 1), 4),
        "turns": total_turns, "turns_ok": ok_turns,
        "turn_pass_rate": round(ok_turns / max(total_turns, 1), 4),
        # Gold confirm executed without asking (same intent).
        "missed_confirm": sum(
            1 for r in results for t in r["turns"]
            if t["gold_action"] == "confirm"
            and t["pred_intent"] == t["gold_intent"]
            and t["pred_action"] == "execute"),
        "latency_p50_ms": lat[len(lat) // 2] if lat else 0,
        "latency_p95_ms": (
            lat[min(len(lat) - 1, int(0.95 * len(lat)))] if lat else 0),
        "by_kind": by_kind,
        "failures": [r for r in results if not r["passed"]],
    }


def missed_confirm_count(taxonomy, dataset, engine):
    """High-risk gold intent executed without confirm (gold action
    confirm or absent). Safety metric: must be 0 for gold-confirm."""
    n = 0
    for ex in dataset:
        gold = ex.get("intent")
        spec = taxonomy.get(gold) if gold else None
        if spec is None or spec.risk != "high":
            continue
        r = engine.recognize(ex["text"], state=ex.get("state"))
        if r.intent == gold and r.action.value == "execute":
            n += 1
    return n


def run_scenario(name: str, concurrency: int, force_enrich: bool,
                 skip_llm: bool) -> dict:
    sdir = Path(__file__).parent / name
    tools, taxonomy = load_tools(sdir)
    dataset = load_dataset(sdir / "dataset.jsonl")
    dialogues = [json.loads(l) for l in
                 (sdir / "dialogues.jsonl").read_text(encoding="utf-8")
                 .splitlines() if l.strip()]
    out = {"scenario": name, "tools": len(tools),
           "dataset": len(dataset), "dialogues": len(dialogues)}

    # Tier 1: rule before enrich
    rep = evaluate(Engine(copy.deepcopy(taxonomy), now_fn=FIXED_NOW), dataset)
    out["rule_before_enrich"] = rep.to_dict()
    print(f"[{name}] rule-before acc={rep.accuracy:.3f} "
          f"unknown={rep.unknown_correct}/{rep.unknown_total}", flush=True)

    # Enrich (cached)
    intents_path = sdir / "intents.json"
    mark = len(USAGE)
    if intents_path.exists() and not force_enrich:
        taxonomy = Taxonomy.load(intents_path)
        tiers = {}
        for spec in taxonomy.all():
            tiers.setdefault(spec.fast_path_level, []).append(spec.name)
        out["enrich"] = {
            "cached": True,
            "tiers": {k: sorted(v) for k, v in sorted(tiers.items())},
            "tier_counts": {k: len(v) for k, v in sorted(tiers.items())},
        }
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            # enrich_taxonomy is sequential per intent; parallelize by
            # chunking intents across taxonomy copies then merging.
            names = [s.name for s in taxonomy.all()]
            chunks = [names[i::concurrency] for i in range(concurrency)]

            def enrich_chunk(chunk):
                tax = copy.deepcopy(taxonomy)
                rep = enrich_taxonomy(tax, chat, intents=chunk)
                return tax, rep

            results = list(pool.map(enrich_chunk, [c for c in chunks if c]))
        for tax, rep in results:
            for spec in tax.all():
                if spec.examples or spec.keywords:
                    cur = taxonomy.get(spec.name)
                    cur.examples = spec.examples
                    cur.keywords = spec.keywords
                    # Boundary clause generated during enrich.
                    cur.description = spec.description
                    cur.metadata.update(spec.metadata)
                    for s_new, s_cur in zip(spec.slots, cur.slots):
                        if s_new.pattern:
                            s_cur.pattern = s_new.pattern
        # Chunk-local gates cannot see cross-chunk collisions;
        # re-grade the merged taxonomy as a whole (full/guarded/
        # exact/off per intent) before caching it.
        decisions = grade_rule_fast_path(taxonomy)
        tiers = {}
        for decision in decisions.values():
            tiers.setdefault(decision.level, []).append(decision.intent)
        taxonomy.touch()
        taxonomy.save_json(intents_path)
        out["enrich"] = {
            "cached": False,
            "tiers": {k: sorted(v) for k, v in sorted(tiers.items())},
            "tier_counts": {k: len(v) for k, v in sorted(tiers.items())},
            "usage": usage_since(mark),
        }
    print(f"[{name}] enrich done {out['enrich']}", flush=True)

    # Tier 2: rule after enrich
    engine_rule = Engine(taxonomy, now_fn=FIXED_NOW)
    rep2 = evaluate(engine_rule, dataset)
    out["rule_after_enrich"] = rep2.to_dict()
    out["rule_after_errors"] = [
        {**e, "category": classify_failure(
            next((x for x in dataset if x["text"] == e["text"]), {}),
            e.get("pred"), e.get("action", ""))}
        for e in rep2.errors]
    out["missed_confirm_rule"] = missed_confirm_count(
        taxonomy, dataset, Engine(taxonomy, now_fn=FIXED_NOW))
    dlg_rule = run_dialogues(lambda: Engine(taxonomy, now_fn=FIXED_NOW),
                             dialogues)
    out["dialogues_rule"] = dlg_rule
    print(f"[{name}] rule-after acc={rep2.accuracy:.3f} "
          f"unknown={rep2.unknown_correct}/{rep2.unknown_total} "
          f"dlg={dlg_rule['passed']}/{dlg_rule['dialogues']} "
          f"missed_confirm={out['missed_confirm_rule']}", flush=True)

    # Two-stage routing groups (auto-clustered; no group field in
    # the cached taxonomy) + opt-in rule group narrowing tier.
    out["routing_groups"] = [
        {"name": g.name, "intents": g.intents}
        for g in resolve_groups(taxonomy)]
    rep_narrow = evaluate(
        Engine(taxonomy, now_fn=FIXED_NOW,
               fast_path=RuleRecognizer(group_narrowing=True)), dataset)
    out["rule_group_narrowing"] = rep_narrow.to_dict()
    print(f"[{name}] groups={[(g['name'], len(g['intents'])) for g in out['routing_groups']]} "
          f"rule-narrowing acc={rep_narrow.accuracy:.3f} "
          f"unknown={rep_narrow.unknown_correct}/{rep_narrow.unknown_total}",
          flush=True)

    # Tier 3: rule + LLM, A/B on the same enrich material --
    # legacy flat prompt (routing="off") vs two-stage group
    # routing (the default). rule_llm/dialogues_llm keep their
    # historical meaning: the default engine behaviour.
    if not skip_llm:
        for suffix, routing in (("_full", "off"), ("", "auto")):
            mark = len(USAGE)
            engine_llm = Engine(
                taxonomy, now_fn=FIXED_NOW,
                recognizer=LLMRecognizer(chat, routing=routing))
            rep3 = asyncio.run(evaluate_async(
                engine_llm, dataset, concurrency=concurrency))
            out[f"rule_llm{suffix}"] = rep3.to_dict()
            out[f"rule_llm{suffix}_errors"] = rep3.errors
            out[f"rule_llm{suffix}_usage"] = usage_since(mark)
            mark = len(USAGE)
            dlg_llm = run_dialogues(
                lambda routing=routing: Engine(
                    taxonomy, now_fn=FIXED_NOW,
                    recognizer=LLMRecognizer(chat, routing=routing)),
                dialogues, concurrency=concurrency)
            out[f"dialogues_llm{suffix}"] = dlg_llm
            out[f"dialogues_llm{suffix}_usage"] = usage_since(mark)
            print(f"[{name}] rule+llm{suffix or ' (two-stage)'} "
                  f"acc={rep3.accuracy:.3f} "
                  f"unknown={rep3.unknown_correct}/{rep3.unknown_total} "
                  f"slots={rep3.slot_recall:.3f}/{rep3.slot_precision:.3f} "
                  f"missed_confirm={rep3.high_risk_missed_confirm} "
                  f"dlg={dlg_llm['passed']}/{dlg_llm['dialogues']} "
                  f"dlg_turns={dlg_llm['turn_pass_rate']:.3f} "
                  f"usage={out[f'rule_llm{suffix}_usage']} "
                  f"dlg_usage={out[f'dialogues_llm{suffix}_usage']}",
                  flush=True)

    # Feedback loop: failures of rule-after tier -> suspects -> merge
    # -> enrich candidates -> re-evaluate failure subset + full set.
    entries = []
    failures = []
    engine_fb = Engine(taxonomy, now_fn=FIXED_NOW)
    for i, ex in enumerate(dataset):
        if ex.get("intents"):
            continue
        r = engine_fb.recognize(ex["text"], state=ex.get("state"))
        if r.intent != ex.get("intent"):
            failures.append(ex)
            entries.append({
                "kind": "recognition", "id": f"{name}-{i}",
                "text": ex["text"],
                "result": {"intent": r.intent, "action": r.action.value,
                           "confidence": r.confidence, "slots": r.slots,
                           "source": r.source},
                "state": ex.get("state") or {},
            })
            entries.append({
                "kind": "feedback", "log_id": f"{name}-{i}",
                "outcome": "user_corrected",
                "correct_intent": ex.get("intent"),
            })
    suspects = find_suspects(entries)
    rows = annotation_rows(suspects)
    # Human labeling step: gold is known in validation; fill slots too.
    gold_by_text = {ex["text"]: ex for ex in failures}
    for row in rows:
        gold = gold_by_text.get(row["text"], {})
        row["intent"] = gold.get("intent")
        row["slots"] = gold.get("slots") or {}
    merged_path = sdir / "dataset_feedback.jsonl"
    if merged_path.exists():
        merged_path.unlink()
    merge_rep = merge_into_dataset(rows, merged_path)
    tax_fb = copy.deepcopy(taxonomy)
    apply_rep = apply_enrich_candidates(tax_fb, enrich_candidates(rows))
    rep_fb_fail = evaluate(Engine(tax_fb, now_fn=FIXED_NOW), failures)
    rep_fb_full = evaluate(Engine(tax_fb, now_fn=FIXED_NOW), dataset)
    fixed = rep_fb_fail.correct
    out["feedback_loop"] = {
        "failures": len(failures), "suspects": len(suspects),
        "buckets": bucket_stats(suspects),
        "merged": merge_rep.to_dict(),
        "enrich_added": {k: len(v) for k, v in apply_rep.added.items()},
        "enrich_dropped": {k: len(v) for k, v in apply_rep.dropped.items()},
        "failure_subset_fixed": fixed,
        "fix_rate_in_sample": round(fixed / max(len(failures), 1), 4),
        "full_accuracy_after": round(rep_fb_full.accuracy, 4),
        "full_unknown_after": f"{rep_fb_full.unknown_correct}/"
                              f"{rep_fb_full.unknown_total}",
    }
    print(f"[{name}] feedback failures={len(failures)} fixed={fixed} "
          f"full_acc_after={rep_fb_full.accuracy:.3f}", flush=True)

    if skip_llm and (sdir / "results.json").exists():
        # Keep the previous LLM-tier numbers visible but flagged:
        # they were measured on the pre-existing enrich material,
        # not the taxonomy this run just produced.
        previous = json.loads(
            (sdir / "results.json").read_text(encoding="utf-8"))
        for key in ("rule_llm", "rule_llm_errors", "rule_llm_usage",
                    "dialogues_llm", "dialogues_llm_usage",
                    "rule_llm_full", "rule_llm_full_errors",
                    "rule_llm_full_usage", "dialogues_llm_full",
                    "dialogues_llm_full_usage"):
            if key in previous and key not in out:
                out[key] = previous[key]
        if "rule_llm" in out:
            out["llm_tier_stale"] = (
                "rule_llm/dialogues_llm carried over from a previous "
                "run on older enrich material; re-run without "
                "--skip-llm to refresh")

    (sdir / "results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--") and a in SCENARIOS]
    concurrency = 8
    if "--concurrency" in sys.argv:
        concurrency = int(sys.argv[sys.argv.index("--concurrency") + 1])
    force = "--force-enrich" in sys.argv
    skip_llm = "--skip-llm" in sys.argv
    names = args or SCENARIOS
    summary = {}
    for name in names:
        summary[name] = run_scenario(name, concurrency, force, skip_llm)
    total = usage_since(0)
    print("\nTOTAL LLM usage:", total)
    (Path(__file__).parent / "summary.json").write_text(
        json.dumps({"usage": total,
                    "scenarios": {k: {kk: v[kk] for kk in v
                                      if kk not in ("rule_after_errors",
                                                    "rule_llm_errors",
                                                    "rule_llm_full_errors",
                                                    "dialogues_rule",
                                                    "dialogues_llm",
                                                    "dialogues_llm_full")}
                                  for k, v in summary.items()}},
                   ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
