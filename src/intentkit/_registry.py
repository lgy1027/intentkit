"""Per-namespace snapshot construction, publication and rollback."""
from __future__ import annotations

import copy
import threading
from typing import Any, Callable, Iterable, Optional

from .importer import import_tools
from .models import IntentSpec
from .snapshot import (
    ENRICH_PROMPT_VERSION,
    MAX_SNAPSHOT_HISTORY,
    NamespaceSnapshot,
    ReloadError,
    apply_enrich_artifact,
    build_snapshot,
    enrich_cache_key,
    extract_enrich_artifact,
    thaw_taxonomy,
)
from .taxonomy import Taxonomy


def import_registry(tools: Any) -> tuple[Taxonomy, dict[str, Any]]:
    raw = tools.get("tools") if isinstance(tools, dict) else tools
    if raw is None:
        raise ValueError("expected a list of tools or a tools envelope")
    items = list(raw)
    taxonomy = import_tools(items)
    schemas = {}
    for tool in items:
        fn = tool.get("function") if tool.get("type") == "function" else None
        name = (fn or tool).get("name")
        if isinstance(name, str):
            schemas[name] = copy.deepcopy(tool)
    return taxonomy, {s.name: schemas[s.tool] for s in taxonomy.all()
                      if s.tool is not None and s.tool in schemas}


class Registry:
    """Publish a fully prepared snapshot only after a successful update."""

    def __init__(self, namespace: str, taxonomy: Taxonomy,
                 attach: Callable[[NamespaceSnapshot], None],
                 prepare: Callable[[Taxonomy], None],
                 tool_schemas: Optional[dict[str, Any]] = None):
        self._namespace = namespace
        self._attach = attach
        self._prepare = prepare
        self._write_lock = threading.Lock()
        self.history: list[NamespaceSnapshot] = []
        self.current = build_snapshot(namespace, 1, taxonomy, taxonomy,
                                      tool_schemas=tool_schemas or {})
        self._attach(self.current)

    def _install(self, snap: NamespaceSnapshot) -> None:
        self._attach(snap)
        try:
            self._prepare(snap.taxonomy)
        except Exception as exc:
            raise ReloadError("plugin index preparation failed") from exc
        self.history.append(self.current)
        self.history = self.history[-MAX_SNAPSHOT_HISTORY:]
        self.current = snap

    def reload(
        self,
        taxonomy: Optional[Taxonomy] = None,
        *,
        tools: Optional[Any] = None,
        enrich_chat: Optional[Any] = None,
        enrich_prompt_version: str = ENRICH_PROMPT_VERSION,
        tool_schemas: Optional[dict[str, Any]] = None,
        feedback_examples: Optional[dict[str, list[str]]] = None,
        calibrated_intents: Optional[Iterable[str]] = None,
    ) -> NamespaceSnapshot:
        if isinstance(calibrated_intents, (str, bytes, dict)):
            raise TypeError("calibrated_intents must be a collection of intent names")
        released = set(calibrated_intents if calibrated_intents is not None else ())
        if not all(isinstance(name, str) and name.strip() for name in released):
            raise ValueError("calibrated_intents must contain non-empty strings")
        with self._write_lock:
            prev = self.current
            schemas = dict(tool_schemas) if tool_schemas is not None else dict(prev.tool_schemas)
            if tools is not None:
                base, schemas = import_registry(tools)
            else:
                base = taxonomy if taxonomy is not None else thaw_taxonomy(prev.base_taxonomy)

            # 自动继承的反馈随工具删除。显式传入的未知名称仍按配置错误处理。
            fb = feedback_examples if feedback_examples is not None else {
                name: examples for name, examples in prev.feedback_examples.items()
                if name in base
            }
            merged = thaw_taxonomy(base)

            if tools is not None:
                uncached_specs: list[IntentSpec] = []
                new_keys: dict[str, str] = {}
                for spec in merged.all():
                    new_raw = schemas.get(spec.name)
                    if new_raw is None:
                        continue
                    ckey = enrich_cache_key(new_raw, enrich_prompt_version)
                    # Fingerprints live on the snapshot that built
                    # the artifact (prev), never engine-global:
                    # rollback reinstalls that snapshot, so its
                    # fingerprints roll back with it.
                    if (spec.name in prev.enrich_artifacts
                            and prev.enrich_keys.get(spec.name) == ckey):
                        apply_enrich_artifact(spec, prev.enrich_artifacts[spec.name])
                        new_keys[spec.name] = ckey
                    else:
                        uncached_specs.append(spec)
                if uncached_specs and enrich_chat is not None:
                    from .tools.enrich import enrich_taxonomy
                    # Enrich in the FULL merged taxonomy, targeting
                    # only the uncached intents: example/keyword/
                    # pattern collision checks and the LOO gate see
                    # every cached intent, so a new tool cannot
                    # exact-collide with a cached one unseen.
                    try:
                        report = enrich_taxonomy(
                            merged, enrich_chat,
                            intents=[s.name for s in uncached_specs])
                    except Exception as exc:
                        raise ReloadError(f"enrich failed: {exc}") from exc
                    if not report.gate_passed or any(r.status == "failed" for r in report.intents):
                        raise ReloadError("enrich gate failed")
                    # Only a successful enrich earns the fingerprint;
                    # an unenriched reload (no chat) must not poison
                    # the cache with an empty artifact.
                    for spec in uncached_specs:
                        new_keys[spec.name] = enrich_cache_key(
                            schemas[spec.name], enrich_prompt_version)
            elif taxonomy is None:
                # Feedback-only reload: base is prev base, so the
                # enrich layer must be reapplied or recognition
                # material silently vanishes. Artifacts/keys carry.
                for spec in merged.all():
                    if spec.name in prev.enrich_artifacts:
                        apply_enrich_artifact(
                            spec, prev.enrich_artifacts[spec.name])
                new_keys = dict(prev.enrich_keys)
            else:
                new_keys = {}

            # Capture enrich artifacts BEFORE feedback merge so
            # feedback examples never enter the enrich cache.
            pre_feedback_artifacts = {
                spec.name: extract_enrich_artifact(spec)
                for spec in merged.all()}
            if fb:
                for intent_name, ex_list in fb.items():
                    target = merged.get(intent_name)
                    if target is None:
                        raise ReloadError(f"unknown intent {intent_name!r} in feedback_examples")
                    existing = set(target.examples)
                    for ex in ex_list:
                        if ex not in existing:
                            target.examples.append(ex)
                            existing.add(ex)
            names = set(merged.names())
            pending = (set(prev.new_intents) & names) | (names - set(prev.taxonomy.names()))
            cand = build_snapshot(
                self._namespace, self.current.registry_version + 1, base, merged,
                tool_schemas=schemas, feedback_examples=fb,
                enrich_keys=new_keys,
                enrich_artifacts=pre_feedback_artifacts,
                # Calibration protection is persistent state, not
                # a one-reload diff: carried forward until the
                # host explicitly releases via calibrated_intents.
                new_intents=tuple(sorted(pending - released)),
            )
            self._install(cand)
            return cand

    def rollback(
        self,
        steps: int = 1,
        *,
        to_version: Optional[int] = None,
    ) -> NamespaceSnapshot:
        with self._write_lock:
            if to_version is not None:
                target = next((s for s in self.history if s.registry_version == to_version), None)
                if target is None:
                    raise ReloadError(f"version {to_version} is not in snapshot history")
            else:
                if steps < 1:
                    raise ValueError("rollback steps must be >= 1")
                if len(self.history) < steps:
                    raise ReloadError(f"cannot rollback {steps} step(s): only {len(self.history)} snapshot(s)")
                target = self.history[-steps]
            # Enrich fingerprints are snapshot-bound, so they roll
            # back with the artifacts they describe.
            reinstalled = target.with_version(self.current.registry_version + 1)
            self._install(reinstalled)
            return reinstalled
