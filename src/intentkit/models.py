"""Core data model. No third-party dependencies, everything is JSON-friendly."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Optional, TypedDict


# Central registry of IntentSpec.metadata keys (architecture audit:
# magic strings scattered across importer/enrich/rule/plugins made
# typos silently no-op). Runtime behaviour switches do NOT belong in
# metadata -- rule_fast_path is an explicit IntentSpec field below.
META_IMPORTED_FROM_TOOL = "imported_from_tool"
META_IMPORT_WARNINGS = "import_warnings"
META_ENRICHED_BY = "enriched_by"
META_ENRICH_SELF_CHECK = "enrich_self_check"
META_ENRICH_BOUNDARY = "enrich_boundary"


class IntentMetadata(TypedDict, total=False):
    """Known metadata keys; free-form extras remain allowed."""

    imported_from_tool: str
    import_warnings: list[str]
    enriched_by: str
    enrich_self_check: dict[str, Any]
    enrich_boundary: dict[str, Any]


# Rule fast-path levels (IntentSpec.rule_fast_path). The field keeps
# its historical bool shape for the two ends -- True == "full",
# False == "off" -- so existing taxonomy JSON loads and round-trips
# unchanged; the graded middle levels are strings:
#   True / "full"   full rule evidence, may skip the main backend
#   "guarded"       strong evidence only, score capped below the
#                   fast-path accept bar (main backend reviews)
#   "exact"         exact-example / pattern hits only
#   False / "off"   rule stage never matches this intent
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


@dataclass
class SlotSpec:
    name: str
    description: str = ""
    # Human-facing label for clarify/confirm questions (audit #17).
    # Internal names like "apply_refund" should not leak into user-facing
    # text; when unset, questions fall back to the intent name.
    display_name: Optional[str] = None
    required: bool = False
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
    # Free-text slot (song name, search query...): when the system is
    # explicitly waiting for this slot, the whole reply is the value.
    free_text: bool = False
    # Question to ask when this slot is missing, e.g. "想听什么歌?"
    prompt: Optional[str] = None

    @classmethod
    def from_dict(cls, d: dict) -> "SlotSpec":
        if not isinstance(d, dict):
            raise ValueError(f"slot spec must be an object, got {type(d).__name__}")
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"slot spec: unknown field(s) {sorted(unknown)}")
        return cls(**d)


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
    rule_fast_path: Any = True
    # Routing group for two-stage LLM recognition (groups.py):
    # intents sharing a group are presented together after the
    # router picks the group. None = auto-clustered from
    # name/description/keywords/examples at recognizer build time.
    # Additive field: taxonomy JSON without it loads unchanged.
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
        return [s for s in self.slots if s.required]

    @classmethod
    def from_dict(cls, d: dict) -> "IntentSpec":
        if not isinstance(d, dict):
            raise ValueError(
                f"intent spec must be an object, got {type(d).__name__}"
            )
        d = dict(d)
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
        return asdict(self)


@dataclass
class RecognitionRequest:
    text: str
    history: list[dict] = field(default_factory=list)   # [{"role":..,"content":..}]
    # Conversation state owned by the caller, e.g.
    # {"v": 1, "context": {"active_intent": "book_flight", ...}}
    # -- the v1 shape from state.py; treat as opaque.
    state: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)  # channel, user tier...
    # Compound-request splitting (docs/MULTI-INTENT.md). Engine-level
    # default is Engine(multi_intent=...); per-request override
    # via recognize(multi_intent=...).
    multi_intent: bool = True


@dataclass
class Candidate:
    intent: str
    confidence: float         # raw backend score; NOT calibrated (DESIGN-v1 §4)
    source: str = ""          # which recognizer produced it
    evidence: str = ""        # matched keyword / utterance / LLM reason
    slots: dict[str, Any] = field(default_factory=dict)  # slots backend extracted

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
    """One requested outcome inside a (possibly compound) utterance.

    Single-intent results carry exactly one of these in
    ``RecognitionResult.intents``; compound requests carry one per
    segment, in speaking order. ``id`` is stable across queue turns so
    the caller can use it as an idempotency key. ``depends_on`` points
    at a previous sub-intent whose execution result must fill
    ``pending_slots`` -- the framework marks and queues, it does not
    resolve the dependency (docs/MULTI-INTENT.md)."""
    id: str
    text: str = ""                        # source segment wording
    intent: Optional[str] = None          # None == unfulfilled segment
    confidence: float = 0.0
    action: Action = Action.FALLBACK
    slots: dict[str, Any] = field(default_factory=dict)
    slots_raw: dict[str, Any] = field(default_factory=dict)
    missing_slots: list[str] = field(default_factory=list)
    clarify_question: Optional[str] = None
    depends_on: Optional[str] = None      # id of prerequisite sub-intent
    pending_slots: list[str] = field(default_factory=list)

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
    missing_slots: list[str] = field(default_factory=list)
    # Sub-intent queue: one entry for single-intent requests, one per
    # segment for compound requests, in speaking order. ``intent``
    # above is intents[0].intent (the first requested outcome). Execute the
    # EXECUTE entries in order; stop at the first CLARIFY/CONFIRM and
    # ask its question (queue state rides in next_state); FALLBACK
    # entries are explicit unfulfilled requests, never silently dropped.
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

    def to_dict(self) -> dict:
        d = asdict(self)
        d["action"] = self.action.value
        d["intents"] = [s.to_dict() for s in self.intents]
        return d
