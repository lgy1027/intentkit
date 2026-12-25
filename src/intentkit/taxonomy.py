"""Intent taxonomy: the per-scenario configuration (DESIGN-v1 §3).

One JSON file is a scenario's whole config -- swap the file, swap the
scenario, framework code unchanged. The only accepted shape:

    {"name": "voice-assistant", "version": "1", "intents": [...]}

``name``/``version`` may be omitted; any other top-level key, a bare
list, or unknown fields inside an intent/slot object are load errors
-- config typos fail loudly instead of being silently ignored.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional, Union

from .models import IntentSpec, SlotSpec, canonical_rule_fast_path
from .normalize import SLOT_TYPES
from .slots import check_pattern

UNKNOWN = "unknown"
# Step 4 narrow-subset exit (P1): the request is real but none of
# the Top-K subset matches -- distinct from UNKNOWN (chitchat /
# out-of-domain). Only offered when the LLM sees a narrowed subset;
# the engine may expand once to Rank 6-10, else it lands as
# UNKNOWN. Reserved like UNKNOWN: never a real intent name.
# (Expand bucket is Rank K+1..2K, never full scope.)
NONE_OF_ABOVE = "none_of_above"
_RISK_LEVELS = ("low", "medium", "high")


def _str_list(spec: IntentSpec, field_name: str) -> list[str]:
    """examples/keywords/patterns must be list[str]. A bare string here
    is a common config typo that would otherwise silently degrade into
    per-character matching (audit #11) -- fail loudly instead."""
    value = getattr(spec, field_name)
    if isinstance(value, tuple):
        value = list(value)
        setattr(spec, field_name, value)
    if not isinstance(value, list) or not all(
        isinstance(v, str) for v in value
    ):
        raise ValueError(
            f"intent {spec.name}: {field_name} must be a list of strings, "
            f"got {type(value).__name__}"
        )
    return value


def _validate_slot(spec: IntentSpec, slot: SlotSpec) -> None:
    owner = f"intent {spec.name} slot {getattr(slot, 'name', '?')!r}"
    if not isinstance(slot, SlotSpec):
        raise ValueError(f"intent {spec.name}: slots must be SlotSpec objects")
    if not isinstance(slot.name, str) or not slot.name:
        raise ValueError(f"intent {spec.name}: slot name must be a non-empty string")
    if not isinstance(slot.description, str):
        raise ValueError(f"{owner}: description must be a string")
    for flag in ("required", "free_text", "soft_required",
                 "inheritable"):
        if not isinstance(getattr(slot, flag), bool):
            raise ValueError(f"{owner}: {flag} must be a bool")
    if slot.default is not None and not isinstance(
            slot.default, (str, int, float, bool)):
        raise ValueError(f"{owner}: default must be a plain scalar or null")
    if slot.type not in SLOT_TYPES:
        raise ValueError(
            f"{owner}: type must be one of {SLOT_TYPES}, got {slot.type!r}"
        )
    if slot.extraction_kind not in (None, "semantic", "strong"):
        raise ValueError(
            f"{owner}: extraction_kind must be 'semantic', 'strong' "
            f"or null, got {slot.extraction_kind!r}"
        )
    if slot.type == "enum" and not slot.choices:
        raise ValueError(f"{owner}: type 'enum' requires choices")
    if slot.pattern is not None:
        check_pattern(slot.pattern, owner)
    if slot.choices is not None:
        if isinstance(slot.choices, tuple):
            slot.choices = list(slot.choices)
        if not isinstance(slot.choices, list) or not all(
            isinstance(c, str) and c for c in slot.choices
        ):
            raise ValueError(f"{owner}: choices must be a list of non-empty strings")
    if slot.default is not None:
        # Fail fast on illegal defaults (Codex P2): a default that
        # violates its own constraints must not load, let alone
        # execute via default fill.
        d = slot.default
        if slot.choices and slot.canonical_choice(d) is None:
            raise ValueError(f"{owner}: default {d!r} not in choices")
        if isinstance(d, (int, float)) and not isinstance(d, bool):
            if slot.minimum is not None and d < slot.minimum:
                raise ValueError(f"{owner}: default below minimum")
            if slot.maximum is not None and d > slot.maximum:
                raise ValueError(f"{owner}: default above maximum")
        if slot.type in ("integer",) and (
                isinstance(d, bool) or not isinstance(d, int)):
            raise ValueError(f"{owner}: default must be an integer")
        if slot.type in ("number", "money") and (
                isinstance(d, bool) or not isinstance(d, (int, float))):
            raise ValueError(f"{owner}: default must be a number")
        if slot.type == "boolean" and not isinstance(d, bool):
            raise ValueError(f"{owner}: default must be a boolean")
        if slot.type in ("string", "enum", "date", "time", "datetime") \
                and not isinstance(d, str):
            raise ValueError(f"{owner}: default must be a string")
        if isinstance(d, str):
            if slot.pattern:
                import re as _re
                if not _re.search(slot.pattern, d):
                    raise ValueError(f"{owner}: default violates pattern")
            if slot.min_length is not None and len(d) < slot.min_length:
                raise ValueError(f"{owner}: default shorter than min_length")
            if slot.max_length is not None and len(d) > slot.max_length:
                raise ValueError(f"{owner}: default longer than max_length")
    if slot.prompt is not None and not isinstance(slot.prompt, str):
        raise ValueError(f"{owner}: prompt must be a string or null")
    aliases = slot.choice_aliases
    if aliases is None:
        slot.choice_aliases = {}
        aliases = slot.choice_aliases
    if not hasattr(aliases, "items"):
        raise ValueError(f"{owner}: choice_aliases must be an object")
    if not isinstance(aliases, dict):
        slot.choice_aliases = {
            code: list(surfaces) for code, surfaces in aliases.items()}
        aliases = slot.choice_aliases
    seen_alias: dict[str, str] = {}
    for code, surfaces in aliases.items():
        if not slot.choices or code not in slot.choices:
            raise ValueError(
                f"{owner}: choice_aliases key {code!r} is not a choice")
        if isinstance(surfaces, tuple):
            surfaces = list(surfaces)
            aliases[code] = surfaces
        if not isinstance(surfaces, list) or not all(
                isinstance(a, str) and a.strip() for a in surfaces):
            raise ValueError(
                f"{owner}: choice_aliases[{code!r}] must be a list of "
                f"non-empty strings")
        for alias in surfaces:
            if alias in slot.choices and alias != code:
                raise ValueError(
                    f"{owner}: alias {alias!r} collides with another "
                    f"choice code")
            owner_code = seen_alias.setdefault(alias.lower(), code)
            if owner_code != code:
                raise ValueError(
                    f"{owner}: alias {alias!r} maps to both "
                    f"{owner_code!r} and {code!r}")


class Taxonomy:
    def __init__(
        self,
        intents: Iterable[IntentSpec] = (),
        name: str = "",
        version: str = "",
    ):
        self.name = name
        self.version = version
        self._intents: dict[str, IntentSpec] = {}
        # Bumped on every register(); recognizers key their prompt/rule
        # caches on it so taxonomy changes invalidate cached structures
        # (audit #15). In-place mutation of a registered spec does NOT
        # bump it -- re-register or rebuild instead.
        self.version_counter = 0
        for spec in intents:
            self.register(spec)

    def register(self, spec: IntentSpec) -> None:
        # Full type validation at load (audit #6/#11): config errors and
        # bad regexes fail here with the intent named, not per-request.
        if not isinstance(spec, IntentSpec):
            raise ValueError(f"expected IntentSpec, got {type(spec).__name__}")
        if not isinstance(spec.name, str) or not spec.name \
                or spec.name in (UNKNOWN, NONE_OF_ABOVE):
            raise ValueError(f"invalid intent name: {spec.name!r}")
        if spec.name in self._intents:
            raise ValueError(f"duplicate intent: {spec.name}")
        if not isinstance(spec.description, str):
            raise ValueError(f"intent {spec.name}: description must be a string")
        if spec.display_name is not None and (
            not isinstance(spec.display_name, str) or not spec.display_name.strip()
        ):
            raise ValueError(
                f"intent {spec.name}: display_name must be a non-empty "
                f"string or null"
            )
        if spec.risk not in _RISK_LEVELS:
            raise ValueError(
                f"intent {spec.name}: risk must be one of {_RISK_LEVELS}, "
                f"got {spec.risk!r}"
            )
        for field_name in ("examples", "keywords", "patterns"):
            _str_list(spec, field_name)
        for pattern in spec.patterns:
            check_pattern(pattern, f"intent {spec.name}")
        if isinstance(spec.slots, tuple):
            spec.slots = list(spec.slots)
        if not isinstance(spec.slots, list):
            raise ValueError(f"intent {spec.name}: slots must be a list")
        for slot in spec.slots:
            _validate_slot(spec, slot)
        slot_names = [s.name for s in spec.slots]
        if len(set(slot_names)) != len(slot_names):
            raise ValueError(f"intent {spec.name}: duplicate slot names")
        for slot in spec.slots:
            companions = slot.requires_any_of
            if isinstance(companions, tuple):
                companions = list(companions)
                slot.requires_any_of = companions
            if not isinstance(companions, list) or not all(
                    isinstance(c, str) and c for c in companions):
                raise ValueError(
                    f"intent {spec.name} slot {slot.name}: "
                    "requires_any_of must be a list of slot names")
            for c in companions:
                if c == slot.name or c not in slot_names:
                    raise ValueError(
                        f"intent {spec.name} slot {slot.name}: "
                        f"requires_any_of {c!r} is not another slot")
        if spec.tool is not None and not isinstance(spec.tool, str):
            raise ValueError(f"intent {spec.name}: tool must be a string or null")
        if spec.group is not None and (
            not isinstance(spec.group, str)
            or not spec.group.strip()
            or spec.group == UNKNOWN
        ):
            raise ValueError(
                f"intent {spec.name}: group must be a non-empty string "
                f"other than {UNKNOWN!r}, or null"
            )
        try:
            # Bool (historical JSON) or graded level string;
            # "full"/"off" fold back to True/False so stored form
            # is canonical and old files round-trip unchanged.
            spec.rule_fast_path = canonical_rule_fast_path(
                spec.rule_fast_path)
        except ValueError as exc:
            raise ValueError(f"intent {spec.name}: {exc}") from exc
        if hasattr(spec.metadata, "items") and not isinstance(spec.metadata, dict):
            spec.metadata = dict(spec.metadata)
        if not isinstance(spec.metadata, dict):
            raise ValueError(f"intent {spec.name}: metadata must be an object")
        self._intents[spec.name] = spec
        self.version_counter += 1

    def remove(self, name: str) -> bool:
        """Delete an intent (tool removed). Returns
        False if it was not there. Bumps version_counter so recognizer
        caches invalidate."""
        if name not in self._intents:
            return False
        del self._intents[name]
        self.version_counter += 1
        return True

    def touch(self) -> None:
        """Mark in-place spec mutation (e.g. enrichment filling
        examples/keywords) so recognizer caches keyed on
        version_counter rebuild instead of serving stale indexes."""
        self.version_counter += 1

    def validate(self) -> list[str]:
        """Soft checks per the taxonomy design rules; returns warnings,
        does not raise. Hard errors (duplicates, bad risk) raise earlier."""
        warnings = []
        for spec in self.all():
            if not spec.description:
                warnings.append(f"{spec.name}: missing description (boundary)")
            if not spec.examples:
                warnings.append(f"{spec.name}: no examples")
            for slot in spec.slots:
                if slot.blocking and not slot.prompt:
                    warnings.append(
                        f"{spec.name}.{slot.name}: required slot without prompt"
                    )
        return warnings

    def get(self, name: Optional[str]) -> Optional[IntentSpec]:
        return self._intents.get(name) if name else None

    def names(self) -> list[str]:
        return list(self._intents)

    def all(self) -> list[IntentSpec]:
        return list(self._intents.values())

    def __len__(self) -> int:
        return len(self._intents)

    def __contains__(self, name: str) -> bool:
        return name in self._intents

    # --- portability -----------------------------------------------------
    def to_dict(self) -> dict:
        d: dict = {}
        if self.name:
            d["name"] = self.name
        if self.version:
            d["version"] = self.version
        d["intents"] = [s.to_dict() for s in self.all()]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Taxonomy":
        if not isinstance(d, dict):
            raise ValueError(f"taxonomy must be an object, got {type(d).__name__}")
        # "conflict_neighbors" is a legacy key from the removed
        # sibling co-retrieval (0.6.6 slim): ignored on load.
        unknown = set(d) - {"name", "version", "intents",
                            "conflict_neighbors"}
        if unknown:
            raise ValueError(f"taxonomy: unknown field(s) {sorted(unknown)}")
        intents = d.get("intents", [])
        if not isinstance(intents, list):
            raise ValueError("taxonomy intents must be a list")
        name, version = d.get("name", ""), d.get("version", "")
        if not isinstance(name, str) or not isinstance(version, str):
            raise ValueError("taxonomy name/version must be strings")
        return cls(
            (IntentSpec.from_dict(i) for i in intents),
            name=name, version=version,
        )

    def save_json(self, path: Union[str, Path]) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Taxonomy":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
