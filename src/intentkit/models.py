"""Core data model. No third-party dependencies, everything is JSON-friendly."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Optional, TypedDict


# Central registry of IntentSpec.metadata keys (architecture audit:
# magic strings scattered across importer/enrich/rule/plugins made
# typos silently no-op). Runtime behaviour switches do NOT belong in
# metadata -- rule_fast_path is an explicit IntentSpec field below.
META_IMPORT_WARNINGS = "import_warnings"
META_ENRICHED_BY = "enriched_by"
# Generation bookkeeping (import source, enrich self-check numbers,
# boundary neighbors) is NOT metadata: it duplicates `tool`, lives
# in the enrich/import report, or is derivable from the description
# boundary clause. Export drops these keys even if a caller set
# them, so taxonomy JSON stays the runtime contract only.
META_EXPORT_DROPPED = frozenset({
    "imported_from_tool", "enrich_self_check", "enrich_boundary",
})


class IntentMetadata(TypedDict, total=False):
    """Known metadata keys; free-form extras remain allowed."""

    import_warnings: list[str]
    enriched_by: str


# Rule fast-path levels (IntentSpec.rule_fast_path). The field keeps
# its historical bool shape for the two ends -- True == "full",
# False == "off" -- so existing taxonomy JSON loads and round-trips
# unchanged; the graded middle levels are strings:
#   True / "full"   host-explicit: multi-keyword hits may skip the
#                   main backend (single keyword still boost-only)
#   "guarded"       never direct; hits only boost into LLM pool
#   "exact"         DEFAULT: whole-utterance exact-example match
#                   directs; keyword/substring/pattern hits only
#                   boost into the LLM Top-K pool (LLM may veto)
#   False / "off"   rule stage never matches this intent
#                   (control plane confirm/cancel/negation stays)
# Assigned by the enrichment gate (tools/enrich.py), which separates
# weak coverage (harmless misses) from cross-fire (stealing other
# intents) instead of disabling the fast path wholesale.
RULE_FAST_PATH_LEVELS = ("full", "guarded", "exact", "off")


def rule_fast_path_level(value: Any) -> str:
    """Normalize a rule_fast_path field value to its level name.
    Raises ValueError on anything that is not a bool or a level."""
    if value is True:
        return "full"
    if value is False:
        return "off"
    if isinstance(value, str) and value in RULE_FAST_PATH_LEVELS:
        return value
    raise ValueError(
        f"rule_fast_path must be a bool or one of "
        f"{RULE_FAST_PATH_LEVELS}, got {value!r}")


def canonical_rule_fast_path(value: Any) -> Any:
    """Stored form of a level: True / "guarded" / "exact" / False
    ("full"/"off" spellings fold back to the historical bools)."""
    level = rule_fast_path_level(value)
    return {"full": True, "off": False}.get(level, level)


class Action(str, Enum):
    EXECUTE = "execute"      # confident enough, slots complete -> run handler
    CLARIFY = "clarify"      # ambiguous or missing slots -> ask the user
    CONFIRM = "confirm"      # understood, but risky -> ask for confirmation
    FALLBACK = "fallback"    # unknown / out of scope -> generic path
    HUMAN = "human"          # hand off to a human
    ESCALATE = "escalate"    # multi-intent / complex request -> host slow-path planner


@dataclass
class SlotSpec:
    name: str
    description: str = ""
    # Human-facing label for clarify/confirm questions (audit #17).
    # Internal names like "apply_refund" should not leak into user-facing
    # text; when unset, questions fall back to the intent name.
    display_name: Optional[str] = None
    required: bool = False
    # Explicitly non-blocking, or imported with a schema default.
    soft_required: bool = False
    # Schema default from the tool definition, when present. A
    # defaulted slot is non-blocking (soft) and the default is
    # filled in at slot-completion time so the caller executes
    # with the same value the tool would have applied.
    default: Any = None
    # P0: a schema default does NOT count as filled unless the
    # tool author explicitly opts in (allow_default=True; the
    # importer sets it for defaults declared in the tool schema).
    # Otherwise a defaulted required slot still clarifies instead
    # of silently executing with a value the user never gave.
    allow_default: bool = False
    # Value type: string (default) / number / integer / money / date /
    # time / datetime / enum / boolean. Typed slots are normalized to
    # tool-ready values (明天 -> ISO date, 三百块 -> 300, 下午三点 ->
    # "15:00") and get a type extractor in the rule layer; untyped
    # (string) slots keep their raw value unchanged. See normalize.py.
    type: str = "string"
    # Optional regex with one capture group (or named group == slot name).
    # Wins over the type extractor when both could match.
    pattern: Optional[str] = None
    # Allowed values; extracted values outside this list are rejected
    choices: Optional[list[str]] = None
    # Bilingual enum aliases: canonical code -> surface forms users
    # actually say ({"annual": ["年假"], "economy": ["经济舱"]}).
    # Tool schemas declare English codes while users speak Chinese;
    # without aliases the extractor returns 年假, validation drops
    # it, and the slot reads as missing (multi-turn attribution:
    # leave_type was the recurring case). Aliases are normalized to
    # the code before validation everywhere (slots.py), shown in
    # LLM prompts as code（中文）, and generated by the importer
    # (schema labels / description pairs) and enrich (LLM).
    choice_aliases: dict[str, list[str]] = field(default_factory=dict)
    # Free-text slot (song name, search query...): when the system is
    # explicitly waiting for this slot, a simple reply may supply its value.
    free_text: bool = False
    # Question to ask when this slot is missing, e.g. "想听什么歌?"
    prompt: Optional[str] = None
    # JSON-Schema value constraints (importer: minimum/maximum/
    # minLength/maxLength). validate_slots drops values outside
    # them back to missing instead of executing a polluted slot
    # (score=9900 sliced out of a ticket id). None = unconstrained.
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    min_length: Optional[int] = None
    max_length: Optional[int] = None
    # Cross-turn slot inheritance (2026-12-21): when the previous
    # executed turn was the SAME intent and this turn did not
    # restate this slot, the engine fills it from the structured
    # last-turn snapshot (state last_intent/last_slots) -- the
    # follow-up shape ("只看国内的" inherits topic). Opt-in per
    # slot: query/filter dimensions (topic/city/category) suit
    # it; amounts, counts and target ids must stay False so a
    # new command never silently reuses them. A value stated
    # this turn always wins; a different intent never inherits.
    inheritable: bool = False
    # Schema-declared unit anchor for numeric slots (e.g. "人" for
    # party_size, "小时" for duration). The framework ships no
    # built-in measure-word table: a bare number binds to a numeric
    # slot only when the schema itself declares the unit that
    # follows it (or a label/awaiting prompt anchors it).
    unit: Optional[str] = None
    # Arbitration contract for rule-vs-backend slot conflicts:
    # "semantic" = rule extraction is only a nomination, grounded
    # backend value wins; "strong" = deterministic format, rule
    # value wins. Declared by host/importer; None = engine infers
    # from type/choices/pattern shape and records the inference
    # in trace. The declaration, not the regex's looks, is the
    # contract when present.
    extraction_kind: Optional[str] = None
    # Companion contract (sufficiency, 2026-12-25): when this slot
    # is filled, at least one named companion slot must also be
    # filled or the turn clarifies instead of executing thin.
    # Host-declared (e.g. reminder content requires time or
    # location); framework only enforces the declaration.
    requires_any_of: list[str] = field(default_factory=list)
    # Pattern provenance: "schema" (tool-declared constraint) or
    # "enrich" (generated extraction rule). Sync preserves only
    # enrich patterns; a schema pattern deleted in the new tool
    # version must not resurrect from the old one.
    pattern_source: Optional[str] = None

    @property
    def blocking(self) -> bool:
        """Hard-required: missing value blocks execute/confirm."""
        return self.required and not self.soft_required

    def canonical_choice(self, value: Any) -> Optional[str]:
        """Map a surface form to its canonical choice code, or None
        when the value is neither a code nor a known alias.
        Case-insensitive for ASCII codes/aliases."""
        if not self.choices or not isinstance(value, str):
            return None
        text = value.strip()
        if text in self.choices:
            return text
        lowered = text.lower()
        for choice in self.choices:
            if choice.lower() == lowered:
                return choice
        for code, aliases in (self.choice_aliases or {}).items():
            if code not in self.choices:
                continue
            for alias in aliases or []:
                if alias == text or alias.lower() == lowered:
                    return code
        return None

    def choice_label(self, code: str) -> str:
        """Prompt rendering: code（中文别名）when aliases exist."""
        aliases = (self.choice_aliases or {}).get(code) or []
        return f"{code}({'/'.join(aliases[:2])})" if aliases else code

    @classmethod
    def from_dict(cls, d: dict) -> "SlotSpec":
        if not isinstance(d, dict):
            raise ValueError(f"slot spec must be an object, got {type(d).__name__}")
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"slot spec: unknown field(s) {sorted(unknown)}")
        return cls(**d)

    def to_dict(self) -> dict:
        # Manual (not asdict): snapshot-frozen specs carry tuples /
        # mapping proxies, which asdict cannot deepcopy.
        d = {
            "name": self.name,
            "description": self.description,
            "display_name": self.display_name,
            "required": self.required,
            "soft_required": self.soft_required,
            "default": copy.deepcopy(self.default),
            "allow_default": self.allow_default,
            "type": self.type,
            "pattern": self.pattern,
            "choices": list(self.choices)
            if self.choices is not None else None,
            "choice_aliases": {
                code: list(surfaces) for code, surfaces
                in (self.choice_aliases or {}).items()},
            "free_text": self.free_text,
            "prompt": self.prompt,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "min_length": self.min_length,
            "max_length": self.max_length,
            "inheritable": self.inheritable,
            "unit": self.unit,
            "extraction_kind": self.extraction_kind,
            "requires_any_of": list(self.requires_any_of or []),
            "pattern_source": self.pattern_source,
        }
        # Slim export: omit every empty/default-valued field;
        # from_dict restores the dataclass defaults, so the
        # round-trip is equivalent with a much smaller file.
        for key in ("description", "display_name", "pattern",
                    "choices", "prompt", "unit", "extraction_kind"):
            if not d.get(key):
                d.pop(key, None)
        # Numeric bounds / schema default: 0 and False are real
        # values, only None means unset.
        for key in ("minimum", "maximum", "min_length",
                    "max_length", "default"):
            if d.get(key) is None:
                d.pop(key, None)
        for key in ("required", "soft_required", "allow_default",
                    "free_text", "inheritable"):
            if not d.get(key):
                d.pop(key, None)
        if d.get("type") == "string":
            d.pop("type", None)
        if not d.get("pattern_source"):
            d.pop("pattern_source", None)
        if not d.get("requires_any_of"):
            d.pop("requires_any_of", None)
        if not d.get("choice_aliases"):
            d.pop("choice_aliases", None)
        return d


@dataclass
class IntentSpec:
    """One intent in the taxonomy. This is the unit you port between systems."""
    name: str
    description: str = ""
    # Human-facing label for clarify/confirm questions (audit #17).
    # Internal names like "apply_refund" should not leak into user-facing
    # text; when unset, questions fall back to the intent name.
    display_name: Optional[str] = None
    examples: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    patterns: list[str] = field(default_factory=list)  # regexes, rule stage
    slots: list[SlotSpec] = field(default_factory=list)
    # low | medium | high -- high-risk intents always confirm by
    # default (payments, deletes, sends...), however confident the
    # recognizer is; see DecisionPolicy.high_risk_always_confirm.
    risk: str = "low"
    # Optional reference to an external tool name (e.g. "music.play").
    # This is only a pointer for the caller's intent->tool mapping layer;
    # the tool definition itself lives outside the framework (DESIGN-v1 §6).
    tool: Optional[str] = None
    # How far the deterministic fast path may go for this intent:
    # True ("full") / "guarded" / "exact" / False ("off") -- see
    # RULE_FAST_PATH_LEVELS above. The enrichment gate grades
    # generated material into these levels instead of the old binary
    # disable: cross-firing material is demoted to guarded/exact/off
    # so it cannot misfire or skip the main backend, while merely
    # weak-coverage material stays full (its misses are harmless).
    # This is a runtime behaviour switch, so it is an explicit
    # field, not a metadata magic key. It is read from this field
    # only; putting it in metadata is a load error (see from_dict).
    rule_fast_path: Any = "exact"
    # Host domain grouping, retained as metadata only: the
    # runtime never consumes it (no group routing, no
    # auto-clustering). Additive field: taxonomy JSON without
    # it loads unchanged.
    group: Optional[str] = None
    # Free-form: permission scope, domain tag, etc. Known keys are
    # the META_* constants / IntentMetadata above.
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        """User-facing name: display_name if set, else the intent name."""
        return self.display_name or self.name

    @property
    def fast_path_level(self) -> str:
        """Normalized rule_fast_path level: full/guarded/exact/off."""
        return rule_fast_path_level(self.rule_fast_path)

    def required_slots(self) -> list[SlotSpec]:
        """Hard-required (blocking) slots only. Soft-required slots
        are declared-required in the schema but never block; see
        SlotSpec.soft_required."""
        return [s for s in self.slots if s.blocking]

    def declared_required_slots(self) -> list[SlotSpec]:
        return [s for s in self.slots if s.required]

    @classmethod
    def from_dict(cls, d: dict) -> "IntentSpec":
        if not isinstance(d, dict):
            raise ValueError(
                f"intent spec must be an object, got {type(d).__name__}"
            )
        d = dict(d)
        # Legacy key from the removed sibling co-retrieval
        # (0.6.6 slim): old taxonomy JSON still loads, ignored.
        d.pop("confusable_with", None)
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(
                f"intent {d.get('name')!r}: unknown field(s) "
                f"{sorted(unknown)}"
            )
        slots = d.get("slots", [])
        if not isinstance(slots, list):
            raise ValueError(
                f"intent {d.get('name')!r}: slots must be a list, "
                f"got {type(slots).__name__}"
            )
        d["slots"] = [SlotSpec.from_dict(s) for s in slots]
        metadata = d.get("metadata")
        if isinstance(metadata, dict) and "rule_fast_path" in metadata:
            raise ValueError(
                f"intent {d.get('name')!r}: rule_fast_path is an "
                f"explicit field, not a metadata key"
            )
        return cls(**d)

    def to_dict(self) -> dict:
        # Manual (not asdict): see SlotSpec.to_dict.
        d = {
            "name": self.name,
            "description": self.description,
            "display_name": self.display_name,
            "examples": list(self.examples),
            "keywords": list(self.keywords),
            "patterns": list(self.patterns),
            "slots": [s.to_dict() for s in self.slots],
            "risk": self.risk,
            "tool": self.tool,
            "rule_fast_path": self.rule_fast_path,
            "group": self.group,
            "metadata": {
                k: copy.deepcopy(v)
                for k, v in dict(self.metadata).items()
                if k not in META_EXPORT_DROPPED and v not in (None, "", [], {})
            },
        }
        # Slim export: omit empty/default-valued fields (see
        # SlotSpec.to_dict). Only non-default state is written.
        for key in ("description", "display_name", "examples",
                    "keywords", "patterns", "slots", "tool",
                    "group", "metadata"):
            if not d.get(key):
                d.pop(key, None)
        if d.get("risk") == "low":
            d.pop("risk", None)
        if d.get("rule_fast_path") == "exact":
            d.pop("rule_fast_path", None)
        return d


@dataclass
class RecognitionRequest:
    text: str
    history: list[dict] = field(default_factory=list)   # [{"role":..,"content":..}]
    # Conversation state owned by the caller, e.g.
    # {"v": 1, "context": {"active_intent": "book_flight", ...}}
    # -- the v1 shape from state.py; treat as opaque.
    state: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)  # channel, user tier...
    # Per-request intent whitelist (RBAC / login state / flow stage):
    # None = whole taxonomy reachable; a tuple (possibly empty) =
    # only these intents may be recognized, confirmed or resumed.
    # Filtering happens before prompt assembly, and again as an
    # engine-level guard, so a disallowed
    # intent is unreachable rather than merely unlisted.
    allowed_intents: Optional[tuple[str, ...]] = None

    def allows(self, intent: Optional[str]) -> bool:
        return (self.allowed_intents is None
                or intent in self.allowed_intents)


# Candidate authority (P0-A control plane): who may turn this
# candidate into an execution. Confidence only ranks WITHIN one
# authority tier; it never promotes across tiers, and backend
# failure only downgrades. authority=None means "unspecified":
# policy treats it as nominate_only, and only an explicit grant
# (built-in LLM, rule accepts(), plugin direct_hit, user confirm,
# or the host installing a recognizer as its main backend) stamps
# direct. An explicit nominate_only/needs_review/veto is never
# upgraded by the engine.
AUTHORITY_DIRECT = "direct"                # may execute (policy gates still apply)
AUTHORITY_NOMINATE_ONLY = "nominate_only"  # at most clarify/escalate
AUTHORITY_NEEDS_REVIEW = "needs_review"    # no execute without review/confirm
AUTHORITY_VETO = "veto"                    # must not execute: fallback/clarify
AUTHORITY_LEVELS = (
    AUTHORITY_DIRECT, AUTHORITY_NOMINATE_ONLY,
    AUTHORITY_NEEDS_REVIEW, AUTHORITY_VETO,
)
# Downgrade-only ordering: a later stage/failure may move a
# candidate down this list, never up.
_AUTHORITY_RANK = {name: i for i, name in enumerate(AUTHORITY_LEVELS)}


def downgrade_authority(current: Optional[str], cap: str) -> str:
    """The weaker of two authority levels (failure caps, never raises)."""
    cur = current if current in _AUTHORITY_RANK else AUTHORITY_NOMINATE_ONLY
    cap = cap if cap in _AUTHORITY_RANK else AUTHORITY_NOMINATE_ONLY
    return cur if _AUTHORITY_RANK[cur] >= _AUTHORITY_RANK[cap] else cap


@dataclass
class Candidate:
    intent: str
    confidence: float         # raw backend score; NOT calibrated (DESIGN-v1 §4)
    source: str = ""          # which recognizer produced it
    evidence: str = ""        # matched keyword / utterance / LLM reason
    slots: dict[str, Any] = field(default_factory=dict)  # slots backend extracted
    authority: Optional[str] = None
    authority_reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TraceStep:
    stage: str
    detail: str
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SubIntentResult:
    """The single requested outcome of a turn, carried in
    ``RecognitionResult.intents`` (exactly one entry; compound
    requests escalate to the host, docs/MULTI-INTENT.md). ``id``
    is stable across turns so the caller can use it as an
    idempotency key."""
    id: str
    text: str = ""                        # source segment wording
    intent: Optional[str] = None          # None == unfulfilled
    confidence: float = 0.0
    action: Action = Action.FALLBACK
    slots: dict[str, Any] = field(default_factory=dict)
    slots_raw: dict[str, Any] = field(default_factory=dict)
    # Per-slot provenance (P0): {slot: {"source":
    # rule|entity|llm|user_clarify, "raw_span": [start, end]|None}}
    # so confirm UIs can show where every parameter came from.
    slot_sources: dict[str, Any] = field(default_factory=dict)
    missing_slots: list[str] = field(default_factory=list)
    clarify_question: Optional[str] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["action"] = self.action.value
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "SubIntentResult":
        d = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        try:
            d["action"] = Action(d.get("action", "fallback"))
        except ValueError:
            d["action"] = Action.FALLBACK
        return cls(**d)


@dataclass
class RecognitionResult:
    intent: Optional[str]                 # None == unknown / out of scope
    confidence: float
    action: Action
    candidates: list[Candidate] = field(default_factory=list)
    # Normalized slot values (typed slots: ISO date / number / ...).
    slots: dict[str, Any] = field(default_factory=dict)
    # Original wording for slots whose normalization changed the value
    # ({"date": "明天"} when slots == {"date": "2026-12-14"}). Only
    # changed entries appear; untyped slots never do. Raw values are
    # per-turn: next_state carries normalized slots only.
    slots_raw: dict[str, Any] = field(default_factory=dict)
    # Per-slot provenance, same shape as SubIntentResult.slot_sources.
    slot_sources: dict[str, Any] = field(default_factory=dict)
    missing_slots: list[str] = field(default_factory=list)
    # Exactly one entry mirroring the top-level outcome above
    # (``intent`` is intents[0].intent). Compound requests are
    # not split here: they escalate to the host (Action.ESCALATE).
    intents: list[SubIntentResult] = field(default_factory=list)
    clarify_question: Optional[str] = None
    source: str = ""                      # stage that made the final call
    # Dialogue state the caller should persist and pass back next
    # turn, in the v1 namespaced shape (see state.py):
    # {"v": 1, "context": {...}, "queue": {...}?}. Treat it as
    # opaque: persist and return it verbatim.
    next_state: dict[str, Any] = field(default_factory=dict)
    trace: list[TraceStep] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    # Log-correlation id of this turn (same value stamped into the
    # router_decision / recognition log records). The host may
    # persist it and pass it back later -- possibly turns later,
    # after the ContextVar has moved on -- via
    # ``Engine.report_outcome(..., turn_id=result.turn_id)`` so
    # the feedback record joins this turn offline. None when
    # logging is off (no sink, no turn is opened).
    turn_id: Optional[str] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["action"] = self.action.value
        d["intents"] = [s.to_dict() for s in self.intents]
        return d

    def explain(self) -> str:
        """Four-line debug summary (decision / candidates+margin /
        trace path / reason) formatted only from fields already on
        the result. Thresholds live in plugins/policy, not here,
        so none are invented; trace details carry stage verdicts."""
        ranked = [c for c in self.candidates if c.intent != "unknown"]
        cand = "no candidates"
        if ranked:
            top = ranked[0]
            cand = f"top1={top.intent}:{top.confidence:.2f}"
            if len(ranked) > 1:
                second = ranked[1]
                cand += (f" top2={second.intent}:{second.confidence:.2f}"
                         f" margin={top.confidence-second.confidence:.2f}")
            if top.evidence:
                cand += f" evidence={top.evidence}"
        # Merge consecutive same-stage entries (step2 verdict +
        # engine adjustment) so the path reads as one step, and
        # qualify margin by its basis: rule/coarse margins are
        # measured on different scores and must not collide with
        # each other or the Candidates margin above.
        gray_agree = any(t.detail.startswith("gray+rule agree")
                         for t in self.trace)
        parts: list[list[str]] = []
        for t in self.trace:
            detail_t = t.detail
            if gray_agree and t.stage == "step2":
                # The plugin verdict was gray_zone; the engine
                # upgraded it on rule agreement. Do not let the
                # final entry read as a raw-score direct_hit.
                detail_t = detail_t.replace(
                    " decision=direct_hit top=", " gray_top=")
            if t.stage == "rule":
                detail_t = detail_t.replace(" margin=",
                                            " rule_margin=")
            elif t.stage == "step2":
                detail_t = detail_t.replace(" margin=",
                                            " coarse_margin=")
            elif t.stage == "step5" and detail_t.startswith("gate: "):
                # action/intent repeat the Decision line; keep
                # only risk/scope/retrieval.
                detail_t = "gate: " + " ".join(
                    tok for tok in detail_t[6:].split()
                    if not tok.startswith(("action=", "intent=")))
            if parts and parts[-1][0] == t.stage:
                parts[-1][1] += f"; {detail_t}"
            else:
                parts.append([t.stage, detail_t])
        path = " -> ".join(f"{stage}({d})" for stage, d in parts) \
            or "no trace"
        detail = " ".join(t.detail for t in self.trace)
        if self.action is Action.CLARIFY and self.missing_slots:
            reason = f"missing slots: {', '.join(self.missing_slots)}"
        elif self.action is Action.CONFIRM:
            reason = "understood but gated: confirmation required"
        elif self.action is Action.FALLBACK:
            reason = "no intent accepted (unknown / out of scope)"
        elif gray_agree:
            reason = "gray+rule agree -> direct; LLM review skipped"
        elif "gray_zone" in detail:
            reason = "coarse gray_zone; LLM reviewed the Top-K subset"
        elif "direct_hit" in detail:
            reason = "coarse direct_hit; LLM review skipped"
        else:
            reason = f"decided by {self.source}" if self.source \
                else "see trace"
        return "\n".join([
            f"Decision: {self.action.value} -> {self.intent or 'unknown'}"
            f" (confidence={self.confidence:.2f},"
            f" source={self.source or '-'})",
            f"Candidates: {cand}", f"Path: {path}",
            f"Reason: {reason}"])
