"""Immutable per-namespace registry snapshots (atomic hot reload).

A :class:`NamespaceSnapshot` is everything one namespace needs to
serve a request, frozen at build time: the final taxonomy
(registry), the pre-merge base taxonomy, compiled rule patterns,
enrich artifacts, log-feedback examples,
the structural ``schema_hash`` and a monotonically increasing
``registry_version``.

Reload builds a candidate snapshot off to the side (import ->
cached/fresh enrich -> feedback examples -> validate/compile),
and only then swaps one reference on the Engine. ``recognize``
reads that reference exactly once at entry and serves the whole
request from it, so an in-flight request never tears across a
reload and readers never take a lock. Writers (reload / rollback)
serialize on a per-namespace lock held by the Engine.

``registry_version`` and ``schema_hash`` are deliberately
decoupled: the version increments on *every* install (including
example-only appends and rollbacks, whose content may repeat an
older snapshot), while ``schema_hash`` only moves when the
structural contract (intent/risk/slot shape) changes. Live
session state keys on ``schema_hash`` -- appending examples does
not reset pending flows, a contract change smooth-resets via
``schema_drift`` (state.py / engine._prepare_inputs).

Merge order inside a candidate is fixed: base schema first, then
reused/fresh enrich artifacts, then log-feedback examples on top.
Enrich artifacts are cached by
``hash(tool_raw_schema + enrich_prompt_version)`` so an unchanged
tool never re-pays the enrich LLM call across reloads, and a
prompt-version bump invalidates the cache cleanly.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import time
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Mapping, Optional

from .models import IntentSpec, SlotSpec
from .state import schema_hash
from .taxonomy import Taxonomy

# Bump when the enrich prompt (tools/enrich.SYSTEM_PROMPT) changes
# materially; it is part of every enrich cache key.
ENRICH_PROMPT_VERSION = "1"

# Snapshots retained per namespace for rollback (plus the live one).
MAX_SNAPSHOT_HISTORY = 5


class ReloadError(RuntimeError):
    """A reload/rollback was refused; the live snapshot is
    untouched and keeps serving. Raised for enrich-gate failure,
    invalid candidate content, and rollback with no history."""


def enrich_cache_key(tool_raw_schema: Any,
                     enrich_prompt_version: str = ENRICH_PROMPT_VERSION
                     ) -> str:
    """Cache key for one tool's enrich artifact:
    hash(canonical raw tool schema + enrich prompt version)."""
    payload = json.dumps(
        {"tool": tool_raw_schema,
         "enrich_prompt_version": str(enrich_prompt_version)},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def extract_enrich_artifact(spec: IntentSpec) -> dict[str, Any]:
    """The reusable enrich surface of one intent: generated
    examples/keywords/patterns, graded fast-path level, enum
    aliases and enrich metadata. Structural fields (slots, risk)
    are NOT part of the artifact -- they always come from the
    fresh base schema, so a contract change can never be masked
    by a cached artifact."""
    aliases = {}
    slot_patterns = {}
    for slot in spec.slots:
        if slot.choice_aliases:
            aliases[slot.name] = {
                code: list(surfaces)
                for code, surfaces in slot.choice_aliases.items()}
        if slot.pattern:
            slot_patterns[slot.name] = slot.pattern
    return {
        "examples": list(spec.examples),
        "keywords": list(spec.keywords),
        "patterns": list(spec.patterns),
        "rule_fast_path": spec.rule_fast_path,
        # The description carries the generated boundary clause;
        # the cache key already pins the raw tool schema, so
        # restoring it can never pair a stale clause with a
        # changed tool definition.
        "description": spec.description,
        "slot_patterns": slot_patterns,
        "choice_aliases": aliases,
        "metadata": {
            k: copy.deepcopy(v) for k, v in spec.metadata.items()
            if k.startswith("enrich")},
    }


def apply_enrich_artifact(spec: IntentSpec,
                          artifact: Mapping[str, Any]) -> None:
    """Merge one enrich artifact onto a fresh base spec (merge
    step 2). Base material wins position; artifact material is
    appended deduped. The graded fast-path level comes from the
    artifact only when the base left it at the default."""
    for field_name in ("examples", "keywords", "patterns"):
        current = getattr(spec, field_name)
        for item in artifact.get(field_name) or []:
            if item not in current:
                current.append(item)
    # The graded level comes from the artifact when the base is
    # at an import/default level (True or "exact"); an explicit
    # guarded/off base decision is never overridden.
    if spec.rule_fast_path in (True, "exact") and \
            artifact.get("rule_fast_path") is not None:
        spec.rule_fast_path = artifact["rule_fast_path"]
    if artifact.get("description"):
        spec.description = artifact["description"]
    slot_patterns = artifact.get("slot_patterns") or {}
    aliases = artifact.get("choice_aliases") or {}
    for slot in spec.slots:
        # Enrich only ever fills an empty slot pattern; a pattern
        # from the fresh schema always wins.
        if not slot.pattern and slot_patterns.get(slot.name):
            slot.pattern = slot_patterns[slot.name]
        for code, surfaces in (aliases.get(slot.name) or {}).items():
            if slot.choices and code in slot.choices:
                merged = slot.choice_aliases.setdefault(code, [])
                for surface in surfaces:
                    if surface not in merged:
                        merged.append(surface)
    for key, value in (artifact.get("metadata") or {}).items():
        spec.metadata.setdefault(key, copy.deepcopy(value))


def _freeze_taxonomy(taxonomy: Taxonomy) -> Taxonomy:
    """Deep-copy a taxonomy and tuple-freeze the mutable list
    fields so a published snapshot cannot be mutated through the
    caller's references (or through engine.taxonomy)."""
    frozen = copy.deepcopy(taxonomy)
    for spec in frozen.all():
        spec.examples = tuple(spec.examples)  # type: ignore[assignment]
        spec.keywords = tuple(spec.keywords)  # type: ignore[assignment]
        spec.patterns = tuple(spec.patterns)  # type: ignore[assignment]
        spec.slots = tuple(spec.slots)  # type: ignore[assignment]
        for slot in spec.slots:
            if slot.choices is not None:
                slot.choices = tuple(slot.choices)  # type: ignore[assignment]
            slot.choice_aliases = MappingProxyType({
                code: tuple(surfaces)
                for code, surfaces in (slot.choice_aliases or {}).items()
            })  # type: ignore[assignment]
        spec.metadata = MappingProxyType(
            copy.deepcopy(spec.metadata))  # type: ignore[assignment]
    return frozen


def thaw_taxonomy(taxonomy: Taxonomy) -> Taxonomy:
    """Mutable deep copy of a (possibly frozen) taxonomy: tuples
    back to lists, mapping proxies back to dicts. Reload merges
    onto a thawed base; the published snapshot stays frozen."""
    specs = []
    for spec in taxonomy.all():
        slots = [SlotSpec(
            name=s.name, description=s.description,
            display_name=s.display_name, required=s.required,
            soft_required=s.soft_required,
            default=copy.deepcopy(s.default),
            allow_default=s.allow_default, type=s.type,
            pattern=s.pattern,
            choices=list(s.choices) if s.choices is not None else None,
            choice_aliases={
                code: list(surfaces)
                for code, surfaces in (s.choice_aliases or {}).items()},
            free_text=s.free_text, prompt=s.prompt,
            minimum=s.minimum, maximum=s.maximum,
            min_length=s.min_length, max_length=s.max_length,
            inheritable=s.inheritable, unit=s.unit,
            extraction_kind=s.extraction_kind)
            for s in spec.slots]
        specs.append(IntentSpec(
            name=spec.name, description=spec.description,
            display_name=spec.display_name,
            examples=list(spec.examples),
            keywords=list(spec.keywords),
            patterns=list(spec.patterns), slots=slots,
            risk=spec.risk, tool=spec.tool,
            rule_fast_path=spec.rule_fast_path, group=spec.group,
            metadata=copy.deepcopy(dict(spec.metadata))))
    return Taxonomy(
        specs, name=taxonomy.name, version=taxonomy.version)


@dataclass(frozen=True)
class NamespaceSnapshot:
    """One immutable, fully-built namespace registry.

    ``taxonomy`` is the merged, frozen registry requests are
    served from; ``base_taxonomy`` is the pre-merge schema kept
    so the next reload can re-merge cleanly (base -> enrich ->
    feedback) instead of stacking merges. ``context`` is the
    handler bound to ``taxonomy`` (attached by the Engine, which
    owns its construction knobs); it is stateless across requests.
    """

    namespace: str
    registry_version: int
    schema_hash: str
    taxonomy: Taxonomy
    base_taxonomy: Taxonomy
    # intent name -> compiled intent patterns (validation + warm
    # cache; the rule recognizer keeps its own index keyed on the
    # taxonomy identity, which is stable for the snapshot's life).
    compiled_patterns: Mapping[str, tuple] = field(
        default_factory=dict)
    enrich_artifacts: Mapping[str, Mapping[str, Any]] = field(
        default_factory=dict)
    # intent name -> enrich cache fingerprint the artifact above
    # was built under. Bound to the snapshot, never engine-global:
    # rollback reinstalls the target's fingerprints with its
    # artifacts, so a later reload can never pair one version's
    # description with another version's examples.
    enrich_keys: Mapping[str, str] = field(default_factory=dict)
    # intent name -> raw tool schema as registered (cache-key
    # input for the next reload; None for taxonomy-sourced spaces).
    tool_schemas: Mapping[str, Any] = field(default_factory=dict)
    feedback_examples: Mapping[str, tuple[str, ...]] = field(
        default_factory=dict)
    context: Any = None
    created_at: float = field(default_factory=time.time)
    # Intents added by the reload that installed this snapshot
    # (empty on initial load): uncalibrated new tools must not
    # direct_hit until they have calibration evidence (P0).
    new_intents: tuple[str, ...] = ()

    @property
    def snapshot_id(self) -> str:
        """Stable session-binding id for this exact registry
        version; carried in the state envelope so a session is
        pinned to one version and drift is detected, never
        silently served across versions."""
        return (f"{self.namespace}:v{self.registry_version}:"
                f"{self.schema_hash[:12]}")

    def with_version(self, registry_version: int) -> "NamespaceSnapshot":
        """Same content, new registry_version (rollback installs
        old content under a fresh, monotonic version -- versions
        are never reused)."""
        return replace(self, registry_version=registry_version)

    def summary(self) -> dict[str, Any]:
        return {
            "namespace": self.namespace,
            "registry_version": self.registry_version,
            "snapshot_id": self.snapshot_id,
            "new_intents": list(self.new_intents),
            "schema_hash": self.schema_hash,
            "intents": len(self.taxonomy),
            "feedback_examples": sum(
                len(v) for v in self.feedback_examples.values()),
        }


def build_snapshot(
    namespace: str,
    registry_version: int,
    base_taxonomy: Taxonomy,
    merged_taxonomy: Taxonomy,
    *,
    tool_schemas: Optional[Mapping[str, Any]] = None,
    feedback_examples: Optional[Mapping[str, Any]] = None,
    enrich_keys: Optional[Mapping[str, str]] = None,
) -> NamespaceSnapshot:
    """Validate + freeze a merged candidate into a snapshot.

    Raises ReloadError on any invalid content; nothing is
    published until this returns, so a bad candidate can never
    disturb the live snapshot. Validation: full taxonomy
    re-registration (types, duplicates, regex safety via
    Taxonomy.register) and pattern compilation.
    """
    try:
        # Re-register every spec into a fresh taxonomy: the same
        # hard validation as load time, applied to merged content
        # (enrich/feedback material included).
        checked = Taxonomy(
            copy.deepcopy(merged_taxonomy.all()),
            name=merged_taxonomy.name,
            version=merged_taxonomy.version)
        compiled: dict[str, tuple] = {}
        for spec in checked.all():
            compiled[spec.name] = tuple(
                re.compile(p) for p in spec.patterns)
            for slot in spec.slots:
                if slot.pattern:
                    re.compile(slot.pattern)
    except Exception as exc:
        raise ReloadError(
            f"candidate registry for namespace {namespace!r} "
            f"failed validation: {type(exc).__name__}: {exc}") from exc
    frozen = _freeze_taxonomy(checked)
    artifacts = {
        spec.name: MappingProxyType(extract_enrich_artifact(spec))
        for spec in checked.all()}
    feedback = {
        name: tuple(examples)
        for name, examples in (feedback_examples or {}).items()}
    return NamespaceSnapshot(
        namespace=namespace,
        registry_version=registry_version,
        schema_hash=schema_hash(frozen),
        taxonomy=frozen,
        base_taxonomy=_freeze_taxonomy(base_taxonomy),
        compiled_patterns=MappingProxyType(compiled),
        enrich_artifacts=MappingProxyType(artifacts),
        enrich_keys=MappingProxyType(dict(enrich_keys or {})),
        tool_schemas=MappingProxyType(
            copy.deepcopy(dict(tool_schemas or {}))),
        feedback_examples=MappingProxyType(feedback),
    )
