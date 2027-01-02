"""Ground ordered intent proposals. No tool calls, scheduling or task state."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from .grounding import ground_backend_slots, parse_slot_values
from .language import negation_scopes_mention
from .models import Action, IntentSpec, RecognitionRequest, SubIntentResult
from .policy import DecisionPolicy, confirm_question
from .result import apply_inheritable, slot_question
from .slots import (
    crosses_alnum_boundary,
    hard_validate_value,
    missing_required,
    validate_slots,
)
from .taxonomy import Taxonomy

# A reference points to a previously grounded value, never model-supplied data.
References = dict[str, tuple[IntentSpec, dict[str, Any]]]


def previous_fields(
    req: RecognitionRequest, taxonomy: Taxonomy, now: datetime
) -> References:
    name = req.state.get("last_intent")
    if not name or not req.allows(name):
        return {}
    spec = taxonomy.get(name)
    if spec is None:
        return {}
    values, _ = apply_inheritable(spec, {}, req.state, now_ts=now.timestamp())
    return {"previous": (spec, values)} if values else {}


def resolve_refs(
    spec: IntentSpec,
    text: str,
    refs: object,
    available: References,
    slots: dict,
    sources: dict,
    now: datetime,
) -> None:
    """Fill explicit backward references only. Current local evidence wins."""
    if not isinstance(refs, dict):
        return
    for target in spec.slots:
        ref = refs.get(target.name)
        if not isinstance(ref, dict):
            continue
        path, raw = ref.get("from"), ref.get("raw")
        if not isinstance(path, str) or not isinstance(raw, str) or not raw.strip():
            continue
        key, _, field = path.partition(".")
        pos = text.find(raw)
        if pos < 0 or negation_scopes_mention(text, pos):
            continue
        # Some models echo the pronoun as a literal slot as well as a ref.
        # Never retain that placeholder when its reference is unresolved.
        if target.name in slots:
            if (
                slots[target.name] != raw
                or sources.get(target.name, {}).get("source") != "llm"
            ):
                continue
            slots.pop(target.name)
            sources.pop(target.name, None)
        if key not in available:
            continue
        if key == "previous" and not target.inheritable:
            continue
        owner, values = available[key]
        src = next((s for s in owner.slots if s.name == field), None)
        if src is None or src.type != target.type or src.unit != target.unit:
            continue
        value = values.get(field)
        if not hard_validate_value(src, value, now) or not hard_validate_value(
            target, value, now
        ):
            continue
        slots[target.name] = value
        sources[target.name] = {"source": "reference", "raw_span": raw, "ref": path}


def extract_parts(
    req: RecognitionRequest,
    parts: list[dict],
    allowed: set[str],
    taxonomy: Taxonomy,
    policy: DecisionPolicy,
    now: datetime,
) -> list[SubIntentResult]:
    """Keep input order and repeated tools. Reject fabricated/overlapping quotes."""
    available = previous_fields(req, taxonomy, now)
    out = []
    cursor = 0
    for index, part in enumerate(parts, 1):
        name, quote = part.get("intent"), part.get("text")
        if not isinstance(name, str) or name not in allowed:
            continue
        spec = taxonomy.get(name)
        if spec is None or not isinstance(quote, str) or not quote.strip():
            continue
        start = req.text.find(quote, cursor)
        if start < 0:
            continue
        cursor = start + len(quote)
        if crosses_alnum_boundary(
            req.text, (start, cursor)
        ) or negation_scopes_mention(req.text, start):
            continue
        score = part.get("confidence", 0.0)
        if type(score) not in (int, float) or not 0 <= score <= 1:
            continue
        values, raw = parse_slot_values(part.get("slots"))
        slots, fragments, _ = ground_backend_slots(
            spec,
            values,
            raw,
            quote,
            now,
            confirm_money=spec.risk == "high" and policy.needs_confirm(spec, 1.0),
        )
        sources = {
            k: {"source": "llm", "raw_span": str(fragments.get(k, v))}
            for k, v in slots.items()
        }
        refs = part.get("refs")
        prior = available.get(str(index - 1))
        if prior and spec.risk == prior[0].risk == "low" and isinstance(refs or {}, dict):
            # Ellipsis: a bare coordinated tool label carries no new arguments.
            # Only accept identical model echoes of shareable direct evidence.
            labels = {spec.label, *spec.keywords}
            if any(quote.startswith(c) and quote[len(c):].strip() in labels
                   for c in ("和", "与", "及", "以及")):
                owner, evidence = prior
                shared = {s.name for s in owner.slots if s.inheritable and not s.pattern}
                refs = dict(refs or {})
                for field in spec.slots:
                    key = field.name
                    if (key not in shared or not field.inheritable or field.type != "string"
                            or field.pattern or field.choices or key not in evidence):
                        continue
                    path = f"{index - 1}.{key}"
                    value = evidence[key]
                    # Accept a quote of the antecedent only for the same field.
                    if key in refs:
                        ref = refs[key]
                        if not isinstance(ref, dict) or ref.get("from") != path:
                            continue
                        cited = ref.get("raw")
                        if (not isinstance(cited, str) or cited not in out[-1].text
                                or not isinstance(value, str) or value not in cited
                                or values.get(key, value) != value):
                            continue
                    elif values.get(key) != value:
                        continue
                    refs[key] = {"from": path, "raw": quote}
        resolve_refs(spec, quote, refs, available, slots, sources, now)
        clean = validate_slots(spec, slots)
        missing = missing_required(spec, clean)
        # Defaults and indirect references are not independent observations.
        available[str(index)] = (
            spec,
            {k: clean[k] for k in clean if sources.get(k, {}).get("source") == "llm"},
        )
        action, question = Action.ESCALATE, None
        if missing:
            action, question = Action.CLARIFY, slot_question(spec, missing)
        elif policy.needs_confirm(spec, score):
            action, question = Action.CONFIRM, confirm_question(spec, clean)
        out.append(
            SubIntentResult(
                id=str(index),
                text=quote,
                intent=name,
                confidence=float(score),
                action=action,
                slots=clean,
                missing_slots=missing,
                clarify_question=question,
                slots_raw={
                    k: v for k, v in fragments.items() if k in clean and v != clean[k]
                },
                slot_sources={k: v for k, v in sources.items() if k in clean},
            )
        )
    return out
