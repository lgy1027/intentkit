"""Tool-list importer: external tool registry -> intent definitions (DESIGN-v1 §6).

In a general agent, intents ≈ tools. Hand-maintaining both lists drifts;
instead generate the taxonomy draft from the tool registry (the source of
truth stays outside the framework), then hand-enrich examples / keywords /
risk on the generated draft.

Accepted tool shapes (mixed lists are fine):

    MCP style:    {"name": "web_search", "description": "...",
                   "inputSchema": {"type": "object",
                                   "properties": {...}, "required": [...]}}
    OpenAI style: {"type": "function",
                   "function": {"name": "...", "description": "...",
                                "parameters": {...JSON Schema...}}}
    Plain style:  {"name": "...", "description": "...",
                   "parameters": {...JSON Schema...}}

Mapping: tool name -> intent name (normalized), description -> intent
description, required parameters -> required slots, optional parameters ->
optional slots, ``tool`` field references the original tool name. A
tool-declared ``risk`` is preserved; tools without one use the
``import_tools(..., risk=...)`` default (``"low"`` unless overridden).
The tool definition itself never enters the framework.

Malformed schemas degrade with warnings, never silently (audit #10):
a ``required`` parameter missing from ``properties`` still becomes a
required slot, boolean/non-dict property schemas are tolerated, and
every such repair is recorded in ``spec.metadata[META_IMPORT_WARNINGS]``
so the draft reviewer can see what the source schema got wrong.
Name-normalization collisions and unusable names raise with the
original tool names in the message.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Union

from .models import META_IMPORT_WARNINGS, IntentSpec, SlotSpec
from .taxonomy import Taxonomy

_NON_WORD = re.compile(r"[^0-9a-zA-Z_]+")
RISK_LEVELS = ("low", "medium", "high")


def _validate_risk(risk: object, *, source: str) -> str:
    if risk not in RISK_LEVELS:
        raise ValueError(
            f"{source} risk must be one of {RISK_LEVELS}, got {risk!r}")
    return str(risk)


def normalize_intent_name(tool_name: str) -> str:
    """'music.play' / 'Web-Search' -> 'music_play' / 'web_search'."""
    name = _NON_WORD.sub("_", str(tool_name).strip()).strip("_").lower()
    if not name:
        raise ValueError(
            f"cannot derive intent name from tool name {tool_name!r}: "
            f"it contains no ASCII letters/digits/underscores; "
            f"rename the tool or hand-write the intent"
        )
    if name == "unknown":
        raise ValueError(
            f"tool name {tool_name!r} normalizes to 'unknown', which is "
            f"reserved for out-of-scope; rename the tool"
        )
    if name[0].isdigit():
        name = "tool_" + name
    return name


_FORMAT_TYPES = {"date": "date", "date-time": "datetime", "time": "time"}


def _choice_aliases(prop: dict, enum, description: str) -> dict:
    """Enum code -> surface aliases from schema labels or
    description pairs (annual=年假 / annual（年假）/ 年假(annual)).
    Generated aliases from enrich merge on top of these."""
    if not enum:
        return {}
    choices = [str(c) for c in enum]
    aliases: dict[str, list[str]] = {}

    def add(code: str, surface: object) -> None:
        if code not in choices or not isinstance(surface, str):
            return
        surface = surface.strip(" \t，,、;；/()（）")
        if surface and surface != code \
                and surface not in aliases.setdefault(code, []):
            aliases[code].append(surface)

    for key in ("choice_aliases", "x-enum-labels", "enum_labels",
                "enumLabels"):
        labels = prop.get(key)
        if isinstance(labels, dict):
            for code, surface in labels.items():
                if isinstance(surface, (list, tuple)):
                    for item in surface:
                        add(str(code), item)
                else:
                    add(str(code), surface)
    descriptions = prop.get("enumDescriptions") or prop.get(
        "enum_descriptions")
    if isinstance(descriptions, (list, tuple)):
        for code, surface in zip(choices, descriptions, strict=False):
            add(code, surface)
    if description:
        for code in choices:
            esc = re.escape(code)
            for pattern in (
                    rf"{esc}\s*[=：:]\s*([^\s，,、;；/()（）]+)",
                    rf"{esc}\s*[（(]([^)）]+)[)）]",
                    rf"([^\s，,、;；/()（）]+)\s*[（(]{esc}[)）]"):
                for match in re.finditer(pattern, description):
                    add(code, match.group(1))
    return {code: surfaces for code, surfaces in aliases.items()
            if surfaces}


def _infer_slot_type(prop: dict, enum) -> str:
    """JSON Schema type/format -> slot type. Unknown shapes stay
    string (the safe, un-normalized default)."""
    if enum:
        return "enum"
    schema_type = prop.get("type", "string")
    if schema_type in ("number", "integer", "boolean"):
        return schema_type
    if schema_type == "string":
        return _FORMAT_TYPES.get(str(prop.get("format", "")), "string")
    return "string"


def _unwrap(tool: dict) -> tuple[str, str, dict, object, object]:
    """Return (name, description, json_schema, group, risk) for any
    supported shape. ``group`` (or its common alias ``category``)
    is the tool registry's own domain grouping, when it has one;
    it becomes IntentSpec.group (host metadata, not consumed at
    runtime). ``risk`` is
    the tool's own declared risk level, or None when undeclared."""
    if not isinstance(tool, dict):
        raise ValueError(f"tool entry must be a dict, got {type(tool).__name__}")
    if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
        fn = tool["function"]
        return (fn.get("name", ""), fn.get("description", ""),
                fn.get("parameters") or {},
                fn.get("group", fn.get("category",
                                     tool.get("group",
                                              tool.get("category")))),
                fn.get("risk", tool.get("risk")))
    schema = tool.get("inputSchema") or tool.get("parameters") or {}
    return (tool.get("name", ""), tool.get("description", ""), schema,
            tool.get("group", tool.get("category")), tool.get("risk"))


def tool_to_intent(tool: dict, risk: str = "low") -> IntentSpec:
    """Convert one tool definition into an intent definition draft.

    ``risk`` is the default for a tool that does not declare its own
    ``risk``; a valid tool-declared level always wins.
    """
    default_risk = _validate_risk(risk, source="import")
    name, description, schema, group, declared_risk = _unwrap(tool)
    effective_risk = (
        default_risk if declared_risk is None else
        _validate_risk(declared_risk, source=f"tool {name!r}"))
    if not name or not isinstance(name, str):
        raise ValueError(f"tool entry missing a string name: {tool!r}")
    if not isinstance(description, str):
        description = str(description or "")
    warnings: list[str] = []
    if not isinstance(schema, dict):
        warnings.append(
            f"schema is {type(schema).__name__}, not an object; "
            f"treated as no parameters"
        )
        schema = {}
    properties = schema.get("properties") or {}
    if not isinstance(properties, dict):
        warnings.append("properties is not an object; treated as empty")
        properties = {}
    raw_required = schema.get("required") or []
    if not isinstance(raw_required, (list, tuple)):
        warnings.append("required is not a list; treated as empty")
        raw_required = []
    required: list[str] = []
    for item in raw_required:
        if isinstance(item, str) and item:
            if item not in required:
                required.append(item)
        else:
            warnings.append(f"required entry {item!r} is not a name; ignored")

    slots: list[SlotSpec] = []
    for param, prop in properties.items():
        if prop is True:
            prop = {}  # boolean schema "anything allowed"
        elif prop is False:
            warnings.append(
                f"parameter {param!r}: boolean schema false (never "
                f"valid); kept as a plain slot for manual review"
            )
            prop = {}
        elif not isinstance(prop, dict):
            warnings.append(
                f"parameter {param!r}: schema is "
                f"{type(prop).__name__}, not an object; treated as plain"
            )
            prop = {}
        param_desc = prop.get("description", "")
        if not isinstance(param_desc, str):
            param_desc = str(param_desc or "")
        enum = prop.get("enum")
        if enum is not None and not isinstance(enum, (list, tuple)):
            warnings.append(f"parameter {param!r}: enum is not a list; ignored")
            enum = None
        slot_type = _infer_slot_type(prop, enum)
        default = prop.get("default")
        if default is not None and not isinstance(
                default, (str, int, float, bool)):
            warnings.append(
                f"parameter {param!r}: non-scalar default ignored")
            default = None
        # JSON-Schema value constraints ride into SlotSpec so
        # validate_slots can drop polluted values (score sliced
        # out of a ticket id) back to missing. Malformed
        # constraints degrade with a warning, never silently.
        def _num(key, _prop=prop, _param=param):
            value = _prop.get(key)
            if value is None:
                return None
            if isinstance(value, bool) or not isinstance(
                    value, (int, float)):
                warnings.append(
                    f"parameter {_param!r}: {key} {value!r} is not "
                    "a number; ignored")
                return None
            return value

        def _len(key, _prop=prop, _param=param):
            value = _prop.get(key)
            if value is None:
                return None
            if isinstance(value, bool) or not isinstance(value, int) \
                    or value < 0:
                warnings.append(
                    f"parameter {_param!r}: {key} {value!r} is not "
                    "a non-negative integer; ignored")
                return None
            return value

        minimum = _num("minimum")
        maximum = _num("maximum")
        if prop.get("exclusiveMinimum") is True and minimum is not None:
            minimum = minimum + 1 if slot_type == "integer" \
                else minimum
        if prop.get("exclusiveMaximum") is True and maximum is not None:
            maximum = maximum - 1 if slot_type == "integer" \
                else maximum
        schema_pattern = prop.get("pattern")
        if schema_pattern is not None and (
                not isinstance(schema_pattern, str)
                or not schema_pattern):
            warnings.append(
                f"parameter {param!r}: pattern is not a non-empty "
                "string; ignored")
            schema_pattern = None
        # Arbitration contract declared at import time, so the
        # engine never has to guess from the regex's looks: an
        # explicit x-extraction-kind wins; otherwise typed/enum/
        # anchored-or-format-shaped pattern slots are strong and
        # plain string slots are semantic.
        declared_kind = prop.get("x-extraction-kind")
        if declared_kind not in ("semantic", "strong"):
            if declared_kind is not None:
                warnings.append(
                    f"parameter {param!r}: x-extraction-kind "
                    f"{declared_kind!r} is not 'semantic'/'strong'; "
                    "ignored")
            pattern_text = schema_pattern or ""
            strong_pattern = (
                pattern_text.startswith("^")
                and pattern_text.endswith("$")) or any(
                    marker in pattern_text for marker in (
                        r"\d", "[A-Za-z]", "[0-9]", "[a-z]", "[A-Z]"))
            declared_kind = (
                "strong" if (enum or slot_type != "string"
                             or strong_pattern) else "semantic")
        declared_required = param in required
        soft = declared_required and default is not None
        slots.append(SlotSpec(
            name=param,
            description=param_desc,
            required=declared_required,
            soft_required=soft,
            default=default,
            # A default declared in the tool's own schema is the
            # author's explicit opt-in (P0 allow_default).
            allow_default=default is not None,
            type=slot_type,
            choices=[str(c) for c in enum] if enum else None,
            choice_aliases=_choice_aliases(prop, enum, param_desc),
            # Free-text string params can be filled by a whole reply when
            # the engine is explicitly waiting for them (multi-turn).
            # Typed params fill via the type extractor / normalization.
            free_text=slot_type == "string",
            prompt=f"请提供{param_desc or param}"
            if declared_required and not soft else None,
            pattern=schema_pattern,
            pattern_source="schema" if schema_pattern else None,
            minimum=minimum, maximum=maximum,
            min_length=_len("minLength"),
            max_length=_len("maxLength"),
            extraction_kind=declared_kind,
            unit=prop.get("unit") or prop.get("x-unit")
            if isinstance(prop.get("unit") or prop.get("x-unit"), str) else None,
        ))

    # Required parameters absent from properties must not vanish
    # (audit #10): the tool will still demand them at call time, so
    # the intent keeps them as required slots and flags the repair.
    for param in required:
        if param not in properties:
            warnings.append(
                f"required parameter {param!r} missing from properties; "
                f"kept as a required slot without schema info"
            )
            slots.append(SlotSpec(
                name=param,
                description="",
                required=True,
                free_text=True,
                extraction_kind="semantic",
                prompt=f"请提供{param}",
            ))

    if group is not None and not (
            isinstance(group, str) and group.strip()
            and group.strip() != "unknown"):
        warnings.append(
            f"group/category {group!r} is not a non-empty string; ignored"
        )
        group = None

    # Hard-required slots first: they drive the clarify order.
    slots.sort(key=lambda s: (not s.blocking, not s.required))
    # No imported_from_tool bookkeeping: `tool=name` below already
    # carries the source tool. Only repair warnings are metadata.
    metadata: dict[str, Any] = {}
    if warnings:
        metadata[META_IMPORT_WARNINGS] = warnings
    return IntentSpec(
        name=normalize_intent_name(name),
        description=description,
        slots=slots,
        risk=effective_risk,
        tool=name,
        group=group.strip() if isinstance(group, str) else None,
        metadata=metadata,
    )


def import_tools(
    tools: Union[Iterable[dict], dict],
    name: str = "",
    version: str = "",
    risk: str = "low",
) -> Taxonomy:
    """Build a Taxonomy draft from a tool list (or {"tools": [...]}).

    ``risk`` (``"low"`` / ``"medium"`` / ``"high"``, default
    ``"low"``) applies to tools that do not declare their own
    ``risk``. Pass ``risk="high"`` when the whole imported toolset
    should confirm before executing.
    """
    default_risk = _validate_risk(risk, source="import")
    if isinstance(tools, dict):
        tools = tools.get("tools") or []
    specs: list[IntentSpec] = []
    seen: dict[str, str] = {}  # normalized intent name -> original tool name
    for tool in tools:
        spec = tool_to_intent(tool, risk=default_risk)
        original = spec.tool or spec.name
        if spec.name in seen:
            raise ValueError(
                f"tool names {seen[spec.name]!r} and {original!r} both "
                f"normalize to intent name {spec.name!r}; rename one tool"
            )
        seen[spec.name] = original
        specs.append(spec)
    return Taxonomy(specs, name=name, version=version)


def tools_to_taxonomy_dict(
    tools: Union[Iterable[dict], dict],
    name: str = "",
    version: str = "",
    risk: str = "low",
) -> dict[str, Any]:
    """Same as import_tools, returning the JSON-serializable dict."""
    return import_tools(
        tools, name=name, version=version, risk=risk).to_dict()
