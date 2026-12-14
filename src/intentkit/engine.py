"""Engine: the facade other agents talk to (DESIGN-v1 §4, §9).

    taxonomy = Taxonomy.load("voice-assistant.json")
    engine = Engine(taxonomy, recognizer=LLMRecognizer(chat_fn))

    result = engine.recognize("我想听歌", state={})
    # action=clarify, clarify_question="想听什么歌?"
    result = engine.recognize("晴天", state=result.next_state)
    # intent=play_music, slots={"song": "晴天"}, action=execute

Four steps, fixed order:
  1. context check   pending confirm / slot filling / cancel (no model)
  2. fast path       deterministic stage (rule recognizer by default),
                     unambiguous -> done; replaceable via the
                     FastPathRecognizer protocol, or disabled
  3. main recognizer LLM by default; any Recognizer backend can replace it
  4. decision policy confidence + margin + slots + risk -> action

With no recognizer given, the engine runs fast-path-only (step 2
decides). The framework is stateless: persist result.next_state,
pass it back. State structure/versioning/signing live in state.py;
the multi-intent queue in queue.py; the residual probe in probe.py;
slot grounding in slots.py. Engine itself only orchestrates and
seals inputs/outputs (architecture audit: it had absorbed all of
those responsibilities and reached 1340 lines).

State trust (audit #1): when state round-trips through an untrusted
channel (HTTP body, MCP tool arguments filled by a host model, a
frontend), pass ``state_secret`` -- next_state is then HMAC-signed
and unsigned/tampered state is discarded. Without a secret the
caller is trusted to keep state server-side (library embedding);
pending_confirm is still re-validated before executing either way.
Production deployments exposing state to clients MUST set a secret
(the wsgi/mcp adapters read INTENTKIT_STATE_SECRET).

Input bounds (audit #6): text longer than ``max_text_chars``
(default 2000) is truncated before recognition, with a trace note.

Thread safety (audit #15): one Engine may serve concurrent calls --
per-call state travels in arguments/return values. The registry is
an immutable NamespaceSnapshot (snapshot.py): recognize reads the
snapshot reference once at entry and serves the whole request from
it, so reload/rollback swap one pointer and never tear an in-flight
request; readers take no lock, writers serialize per namespace.
The recognizer / chat_fn must itself be thread-safe.

Namespaces: one Engine can host several hard-isolated namespaces
(register_tools / load_namespace). Shared at Engine level: the main
recognizer (LLM connection pool / embedder live inside it), the
fast path, policy, ReplayGuard and the HMAC secret (a namespace may
override the secret). Isolated per namespace: taxonomy/registry,
schema_hash, rule/enrich artifacts (they live on the taxonomy),
routing-group index (keyed by taxonomy identity) and log entries
(forced ``namespace`` tag). ``recognize(..., namespace="tenant-a")``
routes to that space; omitting it uses "default" when a default
space is registered, else this engine's own space. An unregistered
namespace raises NamespaceNotFoundError -- never a silent fallback
to another tenant's registry. State issued by one namespace is
strict-rejected by another (envelope ``ns`` check), and replay
nonces are consumed under ``f"{namespace}:{nonce}"`` keys.

Async: recognize_async() is the same contract for asyncio callers.
Compound/queue/probe orchestration is one generator implementation
driven sync or async; only the step-3 backend call is awaited, so a
~1s model call never blocks the loop. ``timeout`` bounds each
main-backend call: on timeout the turn degrades to fast-path
candidates with a trace note; cancellation always propagates.
"""
from __future__ import annotations

import asyncio
import contextvars
import copy
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Callable, Optional, Union

from .context import ContextHandler, build_result, slot_question, vague_request
from .feedback import (
    LogSink,
    MaskFn,
    Outcome,
    build_feedback_entry,
    build_log_entry,
)
from .models import (
    Action,
    RecognitionRequest,
    RecognitionResult,
    TraceStep,
)
from .importer import import_tools
from .multi import (
    MAX_SEGMENTS,
    has_dependency_marker,
    is_conditional,
    request_like,
    split_strong,
    split_weak,
    weak_split_ok,
)
from .policy import DecisionPolicy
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
from .probe import ResidualProbe
from .queue import QueueManager
from .recognizers.base import (
    Calibrator,
    FastPathRecognizer,
    Recognizer,
    StageResult,
    normalize_candidates,
)
from .recognizers.llm import llm_call_budget
from .recognizers.rule import RuleRecognizer
from .normalize import extract_typed
from .slots import (
    extract_slots_detailed,
    ground_backend_slots,
    missing_required,
    normalize_slots,
    validate_slots,
)
from .state import (
    DEFAULT_NAMESPACE,
    DEFAULT_PENDING_CONFIRM_TTL_SECONDS,
    DEFAULT_STATE_TTL_SECONDS,
    InMemoryReplayGuard,
    ReplayGuard,
    SessionState,
    StateCodec,
    has_pending_confirm,
    merge_recent_entities,
    new_nonce,
    normalize_context_entities,
    pending_confirm_intents,
    schema_hash,
)
from .taxonomy import UNKNOWN, Taxonomy

# The snapshot serving the current request, set once at recognize
# entry (owner id + snapshot, so nested calls into another engine
# or namespace cannot cross-read). ContextVar: async tasks and the
# segment thread pool (copy_context) inherit it; reload swaps the
# Engine's reference without touching in-flight requests.
_ACTIVE_SNAPSHOT: contextvars.ContextVar = contextvars.ContextVar(
    "intentkit_active_snapshot", default=None)

# Sentinel distinguishing "fast_path not given" (install the default
# rule recognizer) from fast_path=None (stage disabled).
_UNSET = object()


class NamespaceNotFoundError(KeyError):
    """Raised when recognize/register/drop names a namespace that
    was never registered on this Engine. Deliberately loud: silently
    falling back to another namespace would cross tenant registries,
    enrich artifacts and log streams."""


class Engine:
    """Orchestrator. Components (context / queue / probe / state
    codec / fast path / main recognizer / policy / calibrator) are
    composed here and depend only on protocols or plain data.

    All knobs are explicit keyword arguments -- the single way to
    configure an Engine (no config object, no **overrides channel);
    unknown arguments raise TypeError from the signature itself.
    """

    def __init__(
        self,
        taxonomy: Taxonomy,
        recognizer: Optional[Recognizer] = None,
        policy: Optional[DecisionPolicy] = None,
        fast_path: Any = _UNSET,
        calibrator: Optional[Calibrator] = None,
        # Fast-path acceptance bar. Placeholder, uncalibrated -- set
        # from a labeled set. Applied to the default rule recognizer,
        # or to an injected fast path exposing accept_* attributes.
        rule_accept_confidence: Optional[float] = None,
        rule_accept_margin: Optional[float] = None,
        max_clarify_attempts: int = 2,
        topic_switch_threshold: float = 0.85,
        # Topic-switch probe while awaiting a free-text slot:
        # fast-path-only by default so waiting for a value never
        # wakes the main backend.
        probe_with_backend: bool = False,
        # HMAC secret for signing next_state; see module docstring.
        state_secret: Optional[Union[str, bytes]] = None,
        # Hard cap on input length; longer text is truncated.
        max_text_chars: int = 2000,
        # Reference clock for relative date/time slot normalization.
        # None = local now; evaluation/tests pin it.
        now_fn: Optional[Callable[[], datetime]] = None,
        # Default per-call timeout (seconds) for the main backend on
        # the async path; None = no timeout. Sync ignores it.
        backend_timeout: Optional[float] = None,
        # Compound-request splitting + queue (docs/MULTI-INTENT.md).
        multi_intent: bool = True,
        # Per-turn LLM call hard cap (P95 B+A+D): None derives
        # 3 for flat routing / 4 for two-stage routing from the
        # recognizer; whole + segment + probe + pending calls all
        # count. Over-cap calls degrade explicitly (trace +
        # metadata["llm_calls"]), never silently spend.
        max_llm_calls: Optional[int] = None,
        # Parallel compound-segment recognition cap (order kept).
        segment_max_parallel: int = 3,
        # Residual probe for connector-less compounds: never
        # silently drop a second request behind a fast-path execute.
        residual_probe: bool = True,
        # Recognition logging for the feedback loop (feedback.py).
        # Default off = zero overhead. Entries contain raw user
        # text/slots: enabling is a retention decision. mask_fn
        # rewrites strings before they reach the sink.
        log_sink: Optional[LogSink] = None,
        mask_fn: Optional[MaskFn] = None,
        # State envelope (state.py): namespace this engine issues
        # state under; state from another namespace is strict-
        # rejected. TTLs bound issued state (pending_confirm gets
        # the short one); None disables expiry for that class.
        namespace: str = DEFAULT_NAMESPACE,
        state_ttl_seconds: Optional[float] = DEFAULT_STATE_TTL_SECONDS,
        pending_confirm_ttl_seconds: Optional[float] = (
            DEFAULT_PENDING_CONFIRM_TTL_SECONDS),
        # Replay guard for high-risk confirm->execute: default
        # in-memory LRU; inject a shared-store guard for multi-
        # process; None disables (TTL-only protection, documented
        # in state.ReplayGuard).
        replay_guard: Any = _UNSET,
        # Epoch-seconds clock for envelope expiry; tests pin it.
        state_now_fn: Optional[Callable[[], float]] = None,
    ):
        self.probe_with_backend = probe_with_backend
        self.max_text_chars = max(1, int(max_text_chars))
        self.backend_timeout = backend_timeout
        self.multi_intent = multi_intent
        if max_llm_calls is not None and max_llm_calls < 0:
            raise ValueError("max_llm_calls must be >= 0 or None")
        self.max_llm_calls = max_llm_calls
        self.segment_max_parallel = max(1, int(segment_max_parallel))
        self.residual_probe = residual_probe
        self._log_sink = log_sink
        self._mask_fn = mask_fn
        # Knobs retained so register_tools/load_namespace can spawn
        # sibling namespace engines sharing this engine's backends.
        self._max_clarify_attempts = max_clarify_attempts
        self._topic_switch_threshold = topic_switch_threshold
        self._state_secret = state_secret
        self._secret_overridden = False
        self._namespaces: dict[str, "Engine"] = {}
        if not isinstance(namespace, str) or not namespace.strip():
            raise ValueError("namespace must be a non-empty string")
        self.namespace = namespace
        self.state_ttl_seconds = state_ttl_seconds
        self.pending_confirm_ttl_seconds = pending_confirm_ttl_seconds
        self._state_now = state_now_fn or time.time
        self._replay_guard: Optional[ReplayGuard] = (
            InMemoryReplayGuard(now_fn=self._state_now)
            if replay_guard is _UNSET else replay_guard)
        # A fast-path recognizer passed as the main recognizer IS the
        # fast path; don't run it twice. Detected via the protocol
        # marker, not a concrete-class isinstance.
        if fast_path is _UNSET and recognizer is not None \
                and getattr(recognizer, "is_fast_path", False):
            fast_path, recognizer = recognizer, None
        if fast_path is _UNSET:
            fast_path = RuleRecognizer(
                accept_confidence=(
                    0.90 if rule_accept_confidence is None
                    else rule_accept_confidence),
                accept_margin=(
                    0.08 if rule_accept_margin is None
                    else rule_accept_margin),
            )
        elif fast_path is not None:
            if rule_accept_confidence is not None and \
                    hasattr(fast_path, "accept_confidence"):
                fast_path.accept_confidence = rule_accept_confidence
            if rule_accept_margin is not None and \
                    hasattr(fast_path, "accept_margin"):
                fast_path.accept_margin = rule_accept_margin
        self.recognizer = recognizer
        self.fast_path: Optional[FastPathRecognizer] = fast_path
        self.policy = policy or DecisionPolicy()
        self.calibrator = calibrator
        self.now_fn = now_fn or datetime.now
        self._codec = StateCodec(state_secret)
        # Snapshot registry (snapshot.py): live snapshot + bounded
        # rollback history + per-namespace writer lock + enrich
        # artifact cache. Readers never lock; reload/rollback do.
        self._write_lock = threading.Lock()
        self._snapshot: Optional[NamespaceSnapshot] = None
        self._snapshot_history: list[NamespaceSnapshot] = []
        self._next_registry_version = 1
        self._enrich_cache: dict[str, dict[str, Any]] = {}
        self._install_snapshot(self._build_candidate(
            taxonomy, tool_schemas=None, feedback_examples={},
            enrich_chat=None, gate_threshold=0.8,
            enrich_prompt_version=ENRICH_PROMPT_VERSION))

    # ------------------------------------------------------ snapshots
    def _serving_snapshot(self) -> NamespaceSnapshot:
        """The snapshot this call serves from: the one pinned at
        recognize entry when inside a request, else the live one."""
        active = _ACTIVE_SNAPSHOT.get()
        if active is not None and active[0] == id(self):
            return active[1]
        assert self._snapshot is not None
        return self._snapshot

    @property
    def taxonomy(self) -> Taxonomy:
        """The live (or in-flight pinned) snapshot's frozen
        registry. Mutating it is not supported -- reload instead."""
        return self._serving_snapshot().taxonomy

    @taxonomy.setter
    def taxonomy(self, taxonomy: Taxonomy) -> None:
        self._install_snapshot(self._build_candidate(
            taxonomy, tool_schemas=None, feedback_examples={},
            enrich_chat=None, gate_threshold=0.8,
            enrich_prompt_version=ENRICH_PROMPT_VERSION))

    @property
    def _context(self) -> ContextHandler:
        return self._serving_snapshot().context

    @property
    def _queue(self) -> QueueManager:
        return self._serving_snapshot().queue

    @property
    def _residual(self) -> ResidualProbe:
        return self._serving_snapshot().residual

    @property
    def registry_version(self) -> int:
        """Live snapshot's registry_version (increments on every
        install, including rollbacks; decoupled from schema_hash)."""
        return self._serving_snapshot().registry_version

    def snapshot(self, namespace: Optional[str] = None
                 ) -> NamespaceSnapshot:
        """The namespace's live immutable snapshot."""
        space = self._resolve_namespace(namespace)
        assert space._snapshot is not None
        return space._snapshot

    def snapshot_history(self, namespace: Optional[str] = None
                         ) -> list[NamespaceSnapshot]:
        """Retained previous snapshots, oldest first (<= 5)."""
        space = self._resolve_namespace(namespace)
        return list(space._snapshot_history)

    def _attach_handlers(self, snap: NamespaceSnapshot
                         ) -> NamespaceSnapshot:
        """Bind context / queue / residual handlers to the
        snapshot's frozen taxonomy (stateless across requests)."""
        from dataclasses import replace as _replace
        taxonomy = snap.taxonomy
        context = ContextHandler(
            taxonomy,
            probe=self._probe,
            max_clarify_attempts=self._max_clarify_attempts,
            topic_switch_threshold=self._topic_switch_threshold,
            policy=self.policy,
            now_fn=self.now_fn,
            probe_is_backend=bool(self.probe_with_backend
                                  and self.recognizer is not None),
            adjudicator=self._adjudicate_pending
            if self.recognizer is not None and hasattr(
                self.recognizer, "adjudicate_pending") else None,
            async_adjudicator=self._adjudicate_pending_async
            if self.recognizer is not None and (
                hasattr(self.recognizer, "adjudicate_pending_async")
                or hasattr(self.recognizer, "adjudicate_pending")) else None,
        )
        return _replace(
            snap, context=context,
            queue=QueueManager(taxonomy, self.now_fn,
                               policy=self.policy),
            residual=ResidualProbe(taxonomy, self.policy, self.now_fn))

    def _install_snapshot(self, snap: NamespaceSnapshot) -> None:
        """Publish a built snapshot: one pointer swap. The
        previous live snapshot joins the bounded rollback history.
        Caller holds _write_lock (construction excepted)."""
        snap = self._attach_handlers(snap)
        if self._snapshot is not None:
            self._snapshot_history.append(self._snapshot)
            del self._snapshot_history[:-MAX_SNAPSHOT_HISTORY]
        self._snapshot = snap
        self._next_registry_version = snap.registry_version + 1

    def _build_candidate(self, base_taxonomy, *, tool_schemas,
                         feedback_examples, enrich_chat,
                         gate_threshold, enrich_prompt_version,
                         reuse_artifacts=True) -> NamespaceSnapshot:
        """Build (never publish) a candidate snapshot off to the
        side. Merge order is fixed: base schema -> enrich
        artifacts (cache reuse first, fresh enrich for misses when
        a chat fn is given) -> feedback examples. Any failure --
        invalid content, enrich gate -- raises ReloadError and
        the live snapshot keeps serving untouched."""
        merged = thaw_taxonomy(base_taxonomy)
        raw_by_intent = dict(tool_schemas or {})
        # Cache lookup per intent; taxonomy-sourced spaces key on
        # the structural contract instead of a raw tool schema.
        cache_keys: dict[str, str] = {}
        for spec in merged.all():
            raw = raw_by_intent.get(spec.name)
            if raw is None:
                raw = {"intent": spec.name,
                       "description": spec.description,
                       "slots": [s.to_dict() for s in spec.slots],
                       "risk": spec.risk}
            cache_keys[spec.name] = enrich_cache_key(
                raw, enrich_prompt_version)
        misses: list[str] = []
        if reuse_artifacts:
            for spec in merged.all():
                artifact = self._enrich_cache.get(cache_keys[spec.name])
                if artifact is not None:
                    apply_enrich_artifact(spec, artifact)
                elif not spec.examples or not spec.keywords:
                    misses.append(spec.name)
        elif enrich_chat is not None:
            misses = [s.name for s in merged.all()
                      if not s.examples or not s.keywords]
        if enrich_chat is not None and misses:
            # Lazy import: offline tools stay out of `import
            # intentkit`; only an enriching reload pays for them.
            from .tools.enrich import enrich_taxonomy
            report = enrich_taxonomy(
                merged, enrich_chat, only_missing=True,
                intents=misses, gate_threshold=gate_threshold)
            if not report.gate_passed:
                raise ReloadError(
                    f"enrich gate failed for namespace "
                    f"{self.namespace!r} (threshold "
                    f"{gate_threshold}); reload aborted, live "
                    f"snapshot v{self.registry_version} unchanged. "
                    + report.summary())
            for name in misses:
                spec = merged.get(name)
                if spec is not None:
                    self._enrich_cache[cache_keys[name]] = \
                        extract_enrich_artifact(spec)
        elif reuse_artifacts:
            # Seed the cache from material already on the specs
            # (hand-enriched taxonomy / previously enriched tools)
            # so the next reload reuses instead of regenerating.
            for spec in merged.all():
                if spec.examples or spec.keywords:
                    self._enrich_cache.setdefault(
                        cache_keys[spec.name],
                        extract_enrich_artifact(spec))
        feedback = self._normalize_feedback(
            feedback_examples, merged)
        for name, examples in feedback.items():
            spec = merged.get(name)
            assert spec is not None
            for example in examples:
                if example not in spec.examples:
                    spec.examples.append(example)
        return build_snapshot(
            self.namespace, self._next_registry_version,
            base_taxonomy, merged, tool_schemas=raw_by_intent,
            feedback_examples=feedback)

    @staticmethod
    def _normalize_feedback(feedback_examples, taxonomy
                            ) -> dict[str, tuple[str, ...]]:
        if not feedback_examples:
            return {}
        if not isinstance(feedback_examples, dict):
            raise ReloadError(
                "feedback_examples must be a mapping of intent "
                "name -> example utterances")
        out: dict[str, tuple[str, ...]] = {}
        for name, examples in feedback_examples.items():
            if name not in taxonomy:
                raise ReloadError(
                    f"feedback_examples: unknown intent {name!r}")
            if isinstance(examples, str) or not hasattr(
                    examples, "__iter__"):
                raise ReloadError(
                    f"feedback_examples[{name!r}] must be a list "
                    "of strings")
            cleaned = tuple(
                e.strip() for e in examples
                if isinstance(e, str) and e.strip())
            if cleaned:
                out[name] = cleaned
        return out

    @property
    def state_secret_set(self) -> bool:
        return self._codec.secret_set

    def set_state_secret(self, secret: Optional[Union[str, bytes]]) -> None:
        """Set/replace the state-signing secret (adapters use this to
        pick up INTENTKIT_STATE_SECRET from the environment).
        Propagates to registered namespaces that did not override
        their own secret at registration time."""
        self._codec.set_secret(secret)  # validates; may raise
        self._state_secret = secret
        for child in self._namespaces.values():
            if not child._secret_overridden:
                child.set_state_secret(secret)

    # ------------------------------------------------------ namespaces
    def _resolve_namespace(self, namespace: Optional[str]) -> "Engine":
        """namespace=None -> the registered "default" space when one
        exists, else this engine's own space (the pre-namespace
        behaviour, zero breakage). Explicit names must be this
        engine's own namespace or a registered one."""
        if namespace is None:
            return self._namespaces.get(DEFAULT_NAMESPACE, self)
        if not isinstance(namespace, str) or not namespace.strip():
            raise ValueError("namespace must be a non-empty string")
        if namespace == self.namespace:
            return self
        child = self._namespaces.get(namespace)
        if child is None:
            raise NamespaceNotFoundError(
                f"namespace {namespace!r} is not registered on this "
                f"engine (registered: {self.list_namespaces()}); "
                "register it with register_tools/load_namespace first")
        return child

    def list_namespaces(self) -> list[str]:
        """This engine's own namespace first, then registered ones
        in registration order."""
        return [self.namespace, *self._namespaces]

    def register_tools(
        self,
        tools: Any,
        namespace: Optional[str] = None,
        *,
        state_secret: Any = _UNSET,
    ) -> Taxonomy:
        """Register a tool list as a namespace's registry (importer
        converts tools -> intent definitions; enrich artifacts live
        on that taxonomy and stay inside the namespace).

        ``namespace=None`` registers "default". Re-registering an
        existing namespace replaces its registry (hot update): the
        schema_hash changes, so in-flight state from the old
        contract smooth-resets instead of misrouting. Other
        namespaces are untouched. ``state_secret`` overrides the
        shared HMAC secret for this namespace only."""
        tool_list = tools.get("tools") if isinstance(tools, dict) \
            else list(tools)
        taxonomy = import_tools(tool_list)
        raw_by_tool = {}
        for tool in tool_list:
            if isinstance(tool, dict):
                fn = tool.get("function") \
                    if tool.get("type") == "function" else None
                raw_name = (fn or tool).get("name")
                if isinstance(raw_name, str):
                    raw_by_tool[raw_name] = copy.deepcopy(tool)
        tool_schemas = {
            spec.name: raw_by_tool[spec.tool]
            for spec in taxonomy.all() if spec.tool in raw_by_tool}
        return self._register_taxonomy(
            taxonomy, namespace, state_secret,
            tool_schemas=tool_schemas)

    def load_namespace(
        self,
        source: Any,
        namespace: Optional[str] = None,
        *,
        state_secret: Any = _UNSET,
    ) -> Taxonomy:
        """Register a namespace from a Taxonomy, a taxonomy dict, or
        a path to a taxonomy JSON file. Same isolation/replacement
        semantics as register_tools."""
        if isinstance(source, Taxonomy):
            taxonomy = source
        elif isinstance(source, dict):
            taxonomy = Taxonomy.from_dict(source)
        elif isinstance(source, (str,)) or hasattr(source, "__fspath__"):
            taxonomy = Taxonomy.load(source)
        else:
            raise TypeError(
                "load_namespace source must be a Taxonomy, dict, or "
                f"path, got {type(source).__name__}")
        return self._register_taxonomy(taxonomy, namespace, state_secret)

    def _register_taxonomy(self, taxonomy, namespace, state_secret,
                           tool_schemas=None):
        name = DEFAULT_NAMESPACE if namespace is None else namespace
        if not isinstance(name, str) or not name.strip():
            raise ValueError("namespace must be a non-empty string")
        if name == self.namespace:
            with self._write_lock:
                self._install_snapshot(self._build_candidate(
                    taxonomy, tool_schemas=tool_schemas,
                    feedback_examples=self._kept_feedback(taxonomy),
                    enrich_chat=None, gate_threshold=0.8,
                    enrich_prompt_version=ENRICH_PROMPT_VERSION))
            if state_secret is not _UNSET:
                self._secret_overridden = True
                self.set_state_secret(state_secret)
            return self.taxonomy
        existing = self._namespaces.get(name)
        if existing is not None:
            # Re-register = hot update of the same space: history,
            # enrich cache and rollback survive.
            with existing._write_lock:
                existing._install_snapshot(existing._build_candidate(
                    taxonomy, tool_schemas=tool_schemas,
                    feedback_examples=existing._kept_feedback(taxonomy),
                    enrich_chat=None, gate_threshold=0.8,
                    enrich_prompt_version=ENRICH_PROMPT_VERSION))
            if state_secret is not _UNSET:
                existing._secret_overridden = True
                existing.set_state_secret(state_secret)
            return existing.taxonomy
        child = Engine(
            taxonomy,
            recognizer=self.recognizer,
            policy=self.policy,
            fast_path=self.fast_path,
            calibrator=self.calibrator,
            max_clarify_attempts=self._max_clarify_attempts,
            topic_switch_threshold=self._topic_switch_threshold,
            probe_with_backend=self.probe_with_backend,
            state_secret=(self._state_secret
                          if state_secret is _UNSET else state_secret),
            max_text_chars=self.max_text_chars,
            now_fn=self.now_fn,
            backend_timeout=self.backend_timeout,
            multi_intent=self.multi_intent,
            max_llm_calls=self.max_llm_calls,
            segment_max_parallel=self.segment_max_parallel,
            residual_probe=self.residual_probe,
            log_sink=self._log_sink,
            mask_fn=self._mask_fn,
            namespace=name,
            state_ttl_seconds=self.state_ttl_seconds,
            pending_confirm_ttl_seconds=self.pending_confirm_ttl_seconds,
            replay_guard=self._replay_guard,
            state_now_fn=self._state_now,
        )
        child._secret_overridden = state_secret is not _UNSET
        if tool_schemas:
            # Rebuild the initial snapshot with raw tool schemas
            # recorded (enrich cache keys); still version 1.
            child._snapshot = None
            child._snapshot_history = []
            child._next_registry_version = 1
            child._install_snapshot(child._build_candidate(
                taxonomy, tool_schemas=tool_schemas,
                feedback_examples={}, enrich_chat=None,
                gate_threshold=0.8,
                enrich_prompt_version=ENRICH_PROMPT_VERSION))
        self._namespaces[name] = child
        return child.taxonomy

    def _kept_feedback(self, taxonomy) -> dict:
        """Current feedback examples that still name a live intent
        (a registry replacement drops feedback for removed tools
        instead of failing the install)."""
        if self._snapshot is None:
            return {}
        return {
            name: examples
            for name, examples
            in self._snapshot.feedback_examples.items()
            if name in taxonomy}

    def drop_namespace(self, namespace: Optional[str] = None) -> bool:
        """Remove a registered namespace. ``namespace=None`` drops
        "default". This engine's own namespace cannot be dropped
        (it is the engine); unregistered names raise
        NamespaceNotFoundError instead of silently succeeding."""
        name = DEFAULT_NAMESPACE if namespace is None else namespace
        if name == self.namespace:
            raise ValueError(
                f"cannot drop this engine's own namespace {name!r}")
        if name not in self._namespaces:
            raise NamespaceNotFoundError(
                f"namespace {name!r} is not registered on this engine "
                f"(registered: {self.list_namespaces()})")
        del self._namespaces[name]
        return True

    # ------------------------------------------------- hot reload
    def reload(
        self,
        tools: Any = None,
        *,
        taxonomy: Optional[Taxonomy] = None,
        namespace: Optional[str] = None,
        enrich_chat: Optional[Callable] = None,
        gate_threshold: float = 0.8,
        feedback_examples: Optional[dict] = None,
        enrich_prompt_version: str = ENRICH_PROMPT_VERSION,
    ) -> NamespaceSnapshot:
        """Atomically hot-reload one namespace's registry.

        Source, in priority order: ``tools`` (tool list, importer
        converts), ``taxonomy`` (Taxonomy/dict/path), or neither
        (re-merge the current base -- the feedback-append path).
        The candidate is built and validated off to the side --
        base schema -> enrich artifacts (cache reuse by
        hash(raw tool schema + enrich_prompt_version); fresh
        enrich only for cache misses when ``enrich_chat`` is
        given) -> ``feedback_examples`` (mapping intent ->
        utterances; None keeps the current feedback set) -- and
        published with one pointer swap. In-flight requests keep
        serving from the snapshot they pinned at entry; readers
        never lock. Writers serialize on the namespace lock.

        ``registry_version`` increments on every install;
        ``schema_hash`` only moves on structural contract change,
        so example-only reloads keep live pending flows, while a
        contract change smooth-resets old state (schema_drift).
        Enrich-gate failure or invalid content raises ReloadError
        and the live snapshot keeps serving untouched. Returns
        the installed snapshot."""
        space = self._resolve_namespace(namespace)
        if space is not self:
            return space.reload(
                tools, taxonomy=taxonomy, enrich_chat=enrich_chat,
                gate_threshold=gate_threshold,
                feedback_examples=feedback_examples,
                enrich_prompt_version=enrich_prompt_version)
        with self._write_lock:
            current = self._snapshot
            assert current is not None
            tool_schemas = None
            if tools is not None:
                tool_list = tools.get("tools") \
                    if isinstance(tools, dict) else list(tools)
                base = import_tools(tool_list)
                raw_by_tool = {}
                for tool in tool_list:
                    if isinstance(tool, dict):
                        fn = tool.get("function") \
                            if tool.get("type") == "function" else None
                        raw_name = (fn or tool).get("name")
                        if isinstance(raw_name, str):
                            raw_by_tool[raw_name] = copy.deepcopy(tool)
                tool_schemas = {
                    spec.name: raw_by_tool[spec.tool]
                    for spec in base.all()
                    if spec.tool in raw_by_tool}
            elif taxonomy is not None:
                if isinstance(taxonomy, Taxonomy):
                    base = taxonomy
                elif isinstance(taxonomy, dict):
                    base = Taxonomy.from_dict(taxonomy)
                elif isinstance(taxonomy, str) or hasattr(
                        taxonomy, "__fspath__"):
                    base = Taxonomy.load(taxonomy)
                else:
                    raise TypeError(
                        "reload taxonomy must be a Taxonomy, dict, "
                        f"or path, got {type(taxonomy).__name__}")
            else:
                base = thaw_taxonomy(current.base_taxonomy)
                tool_schemas = dict(current.tool_schemas)
            feedback = (
                {name: list(examples) for name, examples
                 in current.feedback_examples.items()
                 if name in base}
                if feedback_examples is None else feedback_examples)
            candidate = self._build_candidate(
                base, tool_schemas=tool_schemas,
                feedback_examples=feedback,
                enrich_chat=enrich_chat,
                gate_threshold=gate_threshold,
                enrich_prompt_version=enrich_prompt_version)
            self._install_snapshot(candidate)
            assert self._snapshot is not None
            return self._snapshot

    def rollback(
        self,
        namespace: Optional[str] = None,
        *,
        to_version: Optional[int] = None,
    ) -> NamespaceSnapshot:
        """Roll one namespace back to a retained snapshot (the
        most recent previous one, or ``to_version``). O(1)
        pointer swap under the writer lock; the restored content
        is installed under a fresh monotonic registry_version --
        versions are never reused, schema_hash returns to the
        restored contract. Raises ReloadError when no matching
        snapshot is retained (history keeps the last 5)."""
        space = self._resolve_namespace(namespace)
        if space is not self:
            return space.rollback(to_version=to_version)
        with self._write_lock:
            if to_version is None:
                if not self._snapshot_history:
                    raise ReloadError(
                        f"namespace {self.namespace!r} has no "
                        "retained snapshot to roll back to")
                target = self._snapshot_history.pop()
            else:
                for index in range(
                        len(self._snapshot_history) - 1, -1, -1):
                    if self._snapshot_history[index] \
                            .registry_version == to_version:
                        target = self._snapshot_history.pop(index)
                        break
                else:
                    raise ReloadError(
                        f"namespace {self.namespace!r} retains no "
                        f"snapshot with registry_version "
                        f"{to_version} (retained: "
                        f"{[s.registry_version for s in self._snapshot_history]})")
            restored = target.with_version(
                self._next_registry_version)
            # Install without pushing the outgoing snapshot into
            # history: rollback consumes history, it is not a
            # redo stack.
            self._snapshot = self._attach_handlers(restored)
            self._next_registry_version = \
                restored.registry_version + 1
            return self._snapshot

    # ------------------------------------------------------------------ API
    def recognize(
        self,
        text: str,
        history: Optional[list[dict]] = None,
        state: Optional[dict[str, Any]] = None,
        metadata: Optional[dict[str, Any]] = None,
        multi_intent: Optional[bool] = None,
        residual_probe: Optional[bool] = None,
        allowed_intents: Optional[Any] = None,
        namespace: Optional[str] = None,
    ) -> RecognitionResult:
        """``allowed_intents``: per-request whitelist (RBAC / login
        state / flow stage). None = whole taxonomy; an iterable of
        intent names = only those are reachable (recognized,
        confirmed, queued, resumed); empty = nothing reachable.
        Unknown names raise ValueError (config typo must fail loud,
        not silently widen or narrow access). ``namespace`` routes
        to a registered namespace (None = "default" when registered,
        else this engine's own space); unregistered names raise
        NamespaceNotFoundError."""
        space = self._resolve_namespace(namespace)
        if space is not self:
            return space.recognize(
                text, history=history, state=state, metadata=metadata,
                multi_intent=multi_intent,
                residual_probe=residual_probe,
                allowed_intents=allowed_intents)
        # Pin the live snapshot once: the whole request serves
        # from it even if a reload swaps the pointer mid-flight.
        token = _ACTIVE_SNAPSHOT.set((id(self), self._snapshot))
        try:
            if self._log_sink is None:
                return self._recognize(
                    text, history, state, metadata, multi_intent,
                    residual_probe, allowed_intents)
            start = time.perf_counter()
            result = self._recognize(
                text, history, state, metadata, multi_intent,
                residual_probe, allowed_intents)
            self._emit_log(text, state, metadata, result,
                           (time.perf_counter() - start) * 1000)
            return result
        finally:
            _ACTIVE_SNAPSHOT.reset(token)

    def _recognize(self, text, history, state, metadata,
                   multi_intent, residual_probe,
                   allowed_intents=None) -> RecognitionResult:
        text, history, state, metadata, notes, envelope = \
            self._prepare_inputs(
                text, history, state, metadata, allowed_intents)
        with llm_call_budget(self._call_budget_limit()) as budget:
            result = self._drive_sync(self._recognize_gen(
                text, history, state, metadata,
                self.multi_intent if multi_intent is None else multi_intent,
                self.residual_probe if residual_probe is None
                else residual_probe))
        return self._seal_result(
            result, notes, state, metadata, envelope, budget=budget)

    async def recognize_async(
        self,
        text: str,
        state: Optional[dict[str, Any]] = None,
        history: Optional[list[dict]] = None,
        metadata: Optional[dict[str, Any]] = None,
        timeout: Optional[float] = None,
        multi_intent: Optional[bool] = None,
        residual_probe: Optional[bool] = None,
        allowed_intents: Optional[Any] = None,
        namespace: Optional[str] = None,
    ) -> RecognitionResult:
        """Async twin of recognize(): identical contract and result.
        ``timeout`` bounds each main-backend call in seconds
        (None = Engine's backend_timeout; <= 0 disables); on timeout
        the turn degrades to fast-path candidates with a trace note.
        CancelledError propagates to the caller. ``namespace``
        routing matches recognize()."""
        space = self._resolve_namespace(namespace)
        if space is not self:
            return await space.recognize_async(
                text, state=state, history=history, metadata=metadata,
                timeout=timeout, multi_intent=multi_intent,
                residual_probe=residual_probe,
                allowed_intents=allowed_intents)
        token = _ACTIVE_SNAPSHOT.set((id(self), self._snapshot))
        try:
            if self._log_sink is None:
                return await self._recognize_async(
                    text, state, history, metadata, timeout,
                    multi_intent, residual_probe, allowed_intents)
            start = time.perf_counter()
            result = await self._recognize_async(
                text, state, history, metadata, timeout,
                multi_intent, residual_probe, allowed_intents)
            self._emit_log(text, state, metadata, result,
                           (time.perf_counter() - start) * 1000)
            return result
        finally:
            _ACTIVE_SNAPSHOT.reset(token)

    async def _recognize_async(self, text, state, history, metadata,
                               timeout, multi_intent, residual_probe,
                               allowed_intents=None
                               ) -> RecognitionResult:
        text, history, state, metadata, notes, envelope = \
            self._prepare_inputs(
                text, history, state, metadata, allowed_intents)
        with llm_call_budget(self._call_budget_limit()) as budget:
            result = await self._drive_async(
                self._recognize_gen(
                    text, history, state, metadata,
                    self.multi_intent if multi_intent is None
                    else multi_intent,
                    self.residual_probe if residual_probe is None
                    else residual_probe),
                self._resolve_timeout(timeout))
        return self._seal_result(
            result, notes, state, metadata, envelope, budget=budget)

    def _call_budget_limit(self) -> Optional[int]:
        if self.max_llm_calls is not None:
            return self.max_llm_calls
        if self.recognizer is None:
            return None
        routing = getattr(self.recognizer, "routing", None)
        return 4 if routing in ("auto", "two_stage") else 3

    # --------------------------------------------------- log feedback
    def _emit_log(self, text, state, metadata, result, latency_ms):
        """Hand one entry to the sink; stamp result.metadata["log_id"]
        so the caller can report the outcome against it. Sink/mask
        failures never break the turn."""
        try:
            entry = build_log_entry(
                text=text if isinstance(text, str) else str(text or ""),
                state=state, metadata=metadata, result=result,
                latency_ms=latency_ms, mask_fn=self._mask_fn,
                namespace=self.namespace)
            result.metadata["log_id"] = entry["id"]
            self._log_sink(entry)
        except Exception:
            pass

    def report_outcome(
        self,
        log_id: str,
        outcome: Union[Outcome, str],
        correct_intent: Optional[str] = None,
        note: Optional[str] = None,
        namespace: Optional[str] = None,
    ) -> bool:
        """Report what happened after a recognition (executed /
        confirm rejected / cancelled / user corrected ...), keyed by
        the ``log_id`` stamped into ``result.metadata``. The caller
        owns the conversation loop, so signals like cancel or
        topic-switch are reported here, never guessed by the
        framework. Returns False (no-op) when logging is off.
        ``namespace`` tags the feedback entry with the namespace the
        recognition ran in (forced tag, same as log entries)."""
        space = self._resolve_namespace(namespace)
        if space is not self:
            return space.report_outcome(
                log_id, outcome, correct_intent=correct_intent,
                note=note)
        if self._log_sink is None:
            return False
        entry = build_feedback_entry(
            log_id=str(log_id), outcome=Outcome(outcome),
            correct_intent=correct_intent, note=note,
            namespace=self.namespace)
        try:
            self._log_sink(entry)
        except Exception:
            return False
        return True

    def _resolve_timeout(
        self, timeout: Optional[float]
    ) -> Optional[float]:
        effective = self.backend_timeout if timeout is None else timeout
        if effective is None or effective <= 0:
            return None
        return float(effective)

    def _prepare_inputs(self, text, history, state, metadata,
                        allowed_intents=None):
        """Input guards (audit #18) + state verify/parse. Returns the
        flat internal state view and trace notes for discarded state.
        ``allowed_intents`` (or metadata["allowed_intents"] for
        adapters) is validated here and rides in metadata so every
        pipeline stage -- context, queue, probe, recognizers --
        filters on the same whitelist."""
        if text is None:
            text = ""
        elif not isinstance(text, str):
            text = str(text)
        if not isinstance(history, list):
            history = []
        if not isinstance(state, dict):
            state = {}
        if not isinstance(metadata, dict):
            metadata = {}
        metadata = dict(metadata)
        if allowed_intents is None:
            allowed_intents = metadata.get("allowed_intents")
        if allowed_intents is not None:
            if isinstance(allowed_intents, str) or not hasattr(
                    allowed_intents, "__iter__"):
                raise ValueError(
                    "allowed_intents must be an iterable of intent "
                    f"names, got {type(allowed_intents).__name__}")
            allowed = []
            for name in allowed_intents:
                if not isinstance(name, str) or name not in self.taxonomy:
                    raise ValueError(
                        f"allowed_intents: unknown intent {name!r}")
                if name not in allowed:
                    allowed.append(name)
            metadata["allowed_intents"] = allowed
        notes: list[str] = []
        envelope: dict[str, Any] = {}
        # Envelope validation, fixed order (state.py): (1) HMAC,
        # (2) namespace -- strict reject; (3) expiry, (4) schema
        # hash -- smooth reset to a first turn. Step (5), replay
        # consumption, happens in _seal_result at the moment a
        # high-risk confirm is released to execute.
        state, sig_ok = self._codec.verify(state)
        if not sig_ok:
            notes.append("signature invalid; incoming state discarded")
            envelope["rejected_reason"] = "signature_invalid"
            return text, history, {}, metadata, notes, envelope
        session, problem = SessionState.parse(state)
        if problem is not None:
            notes.append(f"{problem}; incoming state discarded")
            envelope["rejected_reason"] = "malformed_state"
            return text, history, {}, metadata, notes, envelope
        envelope.update(session.envelope)
        if envelope.get("ns") is not None \
                and envelope["ns"] != self.namespace:
            notes.append(
                f"state namespace {envelope['ns']!r} != engine "
                f"namespace {self.namespace!r}; incoming state "
                "discarded")
            envelope["rejected_reason"] = "namespace_mismatch"
            return text, history, {}, metadata, notes, envelope
        if envelope.get("exp") is not None \
                and self._state_now() >= envelope["exp"]:
            notes.append("state expired; pending/queue/entities "
                         "cleared, treating as first turn")
            envelope["reset_reason"] = "expired"
            return text, history, {}, metadata, notes, envelope
        if envelope.get("schema_hash") is not None and \
                envelope["schema_hash"] != \
                self._serving_snapshot().schema_hash:
            notes.append("taxonomy schema drift; pending/queue/"
                         "entities cleared, treating as first turn")
            envelope["reset_reason"] = "schema_drift"
            return text, history, {}, metadata, notes, envelope
        return text, history, session.flat(), metadata, notes, envelope

    def _seal_result(
        self, result: RecognitionResult, notes: list[str],
        prior_state: Optional[dict] = None,
        metadata: Optional[dict] = None,
        envelope: Optional[dict] = None,
        budget: Any = None,
    ) -> RecognitionResult:
        for note in reversed(notes):
            result.trace.insert(0, TraceStep("state", note))
        if budget is not None:
            snapshot = budget.snapshot()
            result.metadata = {
                **result.metadata, "llm_calls": snapshot}
            if snapshot["exceeded"]:
                result.trace.append(TraceStep(
                    "llm_budget",
                    f"max_llm_calls={snapshot['limit']} exhausted; "
                    f"{snapshot['exceeded']} call(s) degraded "
                    "explicitly, not spent"))
        envelope = envelope or {}
        result.metadata = {
            **result.metadata,
            "namespace": self.namespace,
            "registry_version":
                self._serving_snapshot().registry_version}
        if envelope.get("reset_reason"):
            result.metadata = {
                **result.metadata,
                "state_reset_reason": envelope["reset_reason"]}
        if envelope.get("rejected_reason"):
            result.metadata = {
                **result.metadata,
                "state_rejected_reason": envelope["rejected_reason"]}
        # Allowed-intents final guard (defense in depth): stage
        # filtering should already make disallowed intents
        # unreachable, but a custom backend/context path must never
        # deliver one as execute/confirm/clarify. Demote explicitly.
        allowed = (metadata or {}).get("allowed_intents")
        if isinstance(allowed, (list, tuple)):
            allowed_set = set(allowed)
            result.candidates = [
                c for c in result.candidates
                if c.intent == UNKNOWN or c.intent in allowed_set]
            revoked = []
            for sub in result.intents or []:
                if sub.intent and sub.intent not in allowed_set \
                        and sub.action != Action.FALLBACK:
                    revoked.append(sub.intent)
                    sub.action = Action.FALLBACK
                    sub.status = "fallback"
                    sub.clarify_question = None
            if result.intent and result.intent not in allowed_set:
                if result.intent not in revoked:
                    revoked.append(result.intent)
                result.intent = None
                result.action = self.policy.fallback_action
                result.clarify_question = None
                result.missing_slots = []
                result.next_state = {}
            elif revoked:
                # A queued sub-intent was revoked: its flow state
                # must not ride into next_state either.
                queue_state = result.next_state.get("queue")
                if isinstance(queue_state, dict):
                    items = [
                        item for item in queue_state.get("items") or []
                        if not (isinstance(item, dict)
                                and item.get("intent") in revoked)]
                    result.next_state = {
                        **result.next_state,
                        "queue": {**queue_state, "items": items,
                                  "remaining": len(items)}}
            if revoked:
                result.trace.append(TraceStep(
                    "allowed_intents",
                    f"revoked disallowed intent(s): {revoked}"))
                result.metadata = {
                    **result.metadata,
                    "allowed_intents_revoked": revoked}
        # Envelope step (5): replay guard. Only a high-risk
        # confirm->execute transition consumes the incoming nonce,
        # and only at the release moment -- unrelated turns during
        # pending, clarifications and low-risk executes never
        # consume, so a captured state replayed after a legitimate
        # confirmation is refused here.
        replay_blocked = False
        if self._replay_guard is not None \
                and envelope.get("nonce") \
                and result.action == Action.EXECUTE \
                and result.intent \
                and result.intent in pending_confirm_intents(
                    prior_state or {}):
            spec = self.taxonomy.get(result.intent)
            if spec is not None and spec.risk == "high":
                exp = envelope.get("exp")
                ttl = (exp - self._state_now()) if exp is not None \
                    else (self.pending_confirm_ttl_seconds or 0)
                if not self._replay_guard.consume(
                        f"{self.namespace}:{envelope['nonce']}",
                        max(0.0, ttl)):
                    replay_blocked = True
                    result.action = Action.FALLBACK
                    result.clarify_question = None
                    result.missing_slots = []
                    result.next_state = {}
                    for sub in result.intents or []:
                        if sub.intent == result.intent and \
                                sub.action == Action.EXECUTE:
                            sub.action = Action.FALLBACK
                            sub.status = "fallback"
                            sub.clarify_question = None
                    result.trace.append(TraceStep(
                        "state",
                        "replay of consumed confirm state blocked"))
                    result.metadata = {
                        **result.metadata, "replay_blocked": True}
        # Result entities into state: host-projected tool results
        # (metadata context_entities / result_entities) plus this
        # turn's executed/confirmed slots, FIFO-capped. Read-only
        # projection for reference resolution; raw tool returns
        # never enter state (see state.normalize_context_entities).
        prior_entities = (prior_state or {}).get("recent_entities")
        supplied: list[dict] = []
        for key in ("context_entities", "result_entities"):
            supplied += normalize_context_entities(
                (metadata or {}).get(key))
        derived: list[dict] = []
        for sub in result.intents or []:
            if sub.action not in (Action.EXECUTE, Action.CONFIRM) \
                    or not sub.intent:
                continue
            spec = self.taxonomy.get(sub.intent)
            label = spec.label if spec else sub.intent
            for name, value in (sub.slots or {}).items():
                if isinstance(value, (str, int, float)) \
                        and not isinstance(value, bool) \
                        and str(value).strip():
                    derived.append({
                        "type": name, "value": value,
                        "display": f"{label}:{value}"})
        entities = [] if replay_blocked else merge_recent_entities(
            prior_entities, supplied + derived)
        if entities:
            result.next_state = {
                **result.next_state, "recent_entities": entities}
            result.metadata = {
                **result.metadata, "recent_entities": entities}
        session = SessionState.from_flat(result.next_state)
        if session.context or session.queue:
            ttl = (self.pending_confirm_ttl_seconds
                   if has_pending_confirm(result.next_state)
                   else self.state_ttl_seconds)
            issued: dict[str, Any] = {
                "ns": self.namespace,
                "schema_hash": self._serving_snapshot().schema_hash,
                "nonce": new_nonce(),
            }
            if ttl is not None:
                issued["exp"] = self._state_now() + float(ttl)
            session.envelope = issued
        result.next_state = self._codec.sign(session.to_dict())
        return result

    def _begin(self, text, history, state, metadata):
        """Shared head of both paths: input bounds + request build."""
        trace: list[TraceStep] = []
        text = text.strip()
        if len(text) > self.max_text_chars:
            trace.append(TraceStep(
                "input",
                f"text truncated {len(text)} -> {self.max_text_chars} chars",
            ))
            text = text[: self.max_text_chars]
        allowed = (metadata or {}).get("allowed_intents")
        request = RecognitionRequest(
            text=text, history=history, state=state, metadata=metadata,
            allowed_intents=tuple(allowed)
            if isinstance(allowed, (list, tuple)) else None,
        )
        return request, trace

    # ------------------------------------------- orchestration generator
    # Compound splitting, residual probing and queue turns are one
    # generator implementation: it yields ("single", text, history,
    # state, metadata) jobs (or ("batch", [job, ...]) for parallel
    # segment recognition, order preserved) and receives
    # RecognitionResults. The sync/async drivers below fulfil jobs
    # through the single-intent pipeline, so the two paths cannot
    # drift (architecture audit).
    #
    # Whole-first (P95 B): a comma long sentence is recognized as a
    # whole first; it splits only on an explicit parallel connector
    # / multi-action feature AND a confirmed uncovered residual
    # (strong probe signal, or a distinct fast-path intent on a
    # request-like/short explicit segment). Short explicit compounds
    # whose every segment already reads as a request split directly
    # and recognize segments in parallel (A). A rejected split
    # reuses the whole result -- no segment-trial-then-rerun.

    _PENDING_KEYS = ("active_intent", "pending_confirm", "pending_clarify")

    def _recognize_gen(self, text, history, state, metadata, multi,
                       probe=True):
        queue = state.get("queue") if isinstance(state, dict) else None
        if isinstance(queue, dict) and (
                queue.get("items") or queue.get("in_flight")):
            return (yield from self._queue.turn_gen(
                text, history, state, metadata))
        if not multi or any(k in state for k in self._PENDING_KEYS) \
                or is_conditional(text):
            return (yield ("single", text, history, state, metadata))
        notes: list[dict] = []
        cache: dict[str, RecognitionResult] = {}
        segment_metadata = {**(metadata or {}), "segment": True}

        def segment_job(segment, carry_state=False):
            # A single unsplit utterance keeps the conversation state
            # (last_intent / suspended / awaiting_clarification) so
            # change-of-mind and reference turns reach the context
            # layer; compound segments start clean.
            return ("single", segment, history,
                    state if carry_state else {},
                    metadata if carry_state else segment_metadata)

        def fast_top(segment):
            if self.fast_path is None:
                return None
            try:
                stage = self.fast_path.recognize(
                    RecognitionRequest(
                        text=segment, history=history,
                        metadata=segment_metadata,
                        allowed_intents=tuple(
                            (metadata or {}).get("allowed_intents"))
                        if isinstance(
                            (metadata or {}).get("allowed_intents"),
                            (list, tuple)) else None),
                    self.taxonomy)
            except Exception:
                return None
            return stage.top()

        def segment_evidence(segment) -> bool:
            if request_like(segment) or has_dependency_marker(segment):
                return True
            top = fast_top(segment)
            if not top or top.confidence < 0.90:
                return False
            # Keyword stacking in a narrative clause ("购物车"
            # repeated) is not request evidence; exact/example/
            # pattern hits and short segments are.
            reason = top.evidence or ""
            return len(segment) <= 20 or "example" in reason \
                or "pattern" in reason

        def flatten_weak(parts):
            flat = []
            for part in parts:
                weak_parts = split_weak(part)
                if len(weak_parts) >= 2 and all(
                        segment_evidence(p) for p in weak_parts):
                    flat.extend(weak_parts)
                else:
                    flat.append(part)
            return flat

        strong_parts = split_strong(text)
        strong = len(strong_parts) >= 2
        weak_parts = [] if strong else split_weak(text)
        weak = len(weak_parts) >= 2
        direct_parts = None
        if strong:
            candidate = flatten_weak(strong_parts)
            if all(segment_evidence(p) for p in candidate):
                direct_parts = candidate
        elif weak and len(text) <= 40:
            # Weak direct split must reserve one call for the whole
            # fallback if validation fails; routed segments cost 2
            # calls each, so routed weak compounds go whole-first.
            seg_routing = getattr(self.recognizer, "segment_routing",
                                  None) or getattr(
                                      self.recognizer, "routing", None)
            seg_cost = 2 if seg_routing in ("auto", "two_stage") else 1
            cap = self._call_budget_limit()
            if all(segment_evidence(p) for p in weak_parts) and (
                    cap is None
                    or seg_cost * len(weak_parts) + 1 <= cap):
                direct_parts = list(weak_parts)
        if direct_parts is not None:
            while len(direct_parts) > MAX_SEGMENTS:
                direct_parts[-2:] = [
                    direct_parts[-2] + "，" + direct_parts[-1]]
            jobs = []
            for part in direct_parts:
                if part not in cache:
                    jobs.append(segment_job(part))
            if jobs:
                results = yield ("batch", jobs)
                for job, result in zip(jobs, results):
                    cache[job[1]] = result
            entries = []
            for part in direct_parts:
                entries.extend((yield from self._expand_gen(
                    part, cache[part], probe, notes, cache,
                    segment_job, metadata)))
            return (yield from self._queue.compound_result_gen(
                text, entries, strong, history, state, metadata,
                probe_notes=notes))

        # Whole first.
        whole = yield segment_job(text, carry_state=True)
        cache[text] = whole
        entries = yield from self._expand_gen(
            text, whole, probe, notes, cache, segment_job, metadata)
        if len(entries) >= 2:
            return (yield from self._queue.compound_result_gen(
                text, entries, strong, history, state, metadata,
                probe_notes=notes, whole_result=whole))
        explicit_parts = strong_parts if strong else weak_parts
        if explicit_parts and whole.intent:
            # Explicit connector but no probe signal: split only if
            # a segment carries a distinct fast-path intent on a
            # request-like/short segment (confirmed residual).
            residual = False
            for part in explicit_parts:
                top = fast_top(part)
                if top and top.intent != whole.intent \
                        and top.confidence >= 0.86 \
                        and len(part) <= 30 \
                        and (request_like(part) or len(part) <= 20):
                    residual = True
                    break
            if residual:
                parts = list(explicit_parts)
                while len(parts) > MAX_SEGMENTS:
                    parts[-2:] = [parts[-2] + "，" + parts[-1]]
                if len(parts) == 2:
                    # Recognize only the uncovered segment; the
                    # whole result stands for the other side.
                    tops = [fast_top(p) for p in parts]
                    uncovered = [
                        i for i, top in enumerate(tops)
                        if top and top.intent != whole.intent]
                    if len(uncovered) == 1:
                        idx = uncovered[0]
                        if parts[idx] not in cache:
                            cache[parts[idx]] = yield segment_job(
                                parts[idx])
                        entries = [
                            (parts[0], whole if idx == 1
                             else cache[parts[0]]),
                            (parts[1], whole if idx == 0
                             else cache[parts[1]]),
                        ]
                        return (yield from
                                self._queue.compound_result_gen(
                                    text, entries, strong, history,
                                    state, metadata,
                                    probe_notes=notes,
                                    whole_result=whole))
                jobs = [segment_job(p) for p in parts
                        if p not in cache]
                if jobs:
                    results = yield ("batch", jobs)
                    for job, result in zip(jobs, results):
                        cache[job[1]] = result
                entries = []
                for part in parts:
                    entries.extend((yield from self._expand_gen(
                        part, cache[part], probe, notes, cache,
                        segment_job, metadata)))
                return (yield from self._queue.compound_result_gen(
                    text, entries, strong, history, state, metadata,
                    probe_notes=notes, whole_result=whole))
        return (yield from self._queue.compound_result_gen(
            text, entries, strong, history, state, metadata,
            probe_notes=notes, whole_result=whole))

    def _expand_gen(self, part, result, probe, notes, cache, segment_job,
                    metadata=None):
        """Drive ResidualProbe.expand_gen, fulfilling its segment
        yields through the shared segment cache."""
        allowed = (metadata or {}).get("allowed_intents")
        gen = self._residual.expand_gen(
            part, result, probe, 0, notes,
            allowed=set(allowed)
            if isinstance(allowed, (list, tuple)) else None)
        try:
            segment = next(gen)
        except StopIteration as done:
            return done.value
        while True:
            if segment not in cache:
                cache[segment] = yield segment_job(segment)
            try:
                segment = gen.send(cache[segment])
            except StopIteration as done:
                return done.value

    def _drive_sync(self, gen) -> RecognitionResult:
        try:
            job = next(gen)
        except StopIteration as done:
            return done.value
        while True:
            if job[0] == "batch":
                # Parallel segments (A): thread pool, order kept,
                # per-job context copy so the shared call budget
                # and contextvars ride into worker threads.
                jobs = job[1]
                with ThreadPoolExecutor(
                        max_workers=min(
                            self.segment_max_parallel, len(jobs))) as pool:
                    futures = [
                        pool.submit(
                            contextvars.copy_context().run,
                            self._recognize_single,
                            j[1], j[2], j[3], j[4])
                        for j in jobs]
                    result = [f.result() for f in futures]
            else:
                _tag, text, history, state, metadata = job
                result = self._recognize_single(
                    text, history, state, metadata)
            try:
                job = gen.send(result)
            except StopIteration as done:
                return done.value

    async def _drive_async(self, gen, timeout) -> RecognitionResult:
        try:
            job = next(gen)
        except StopIteration as done:
            return done.value
        while True:
            if job[0] == "batch":
                semaphore = asyncio.Semaphore(
                    self.segment_max_parallel)

                async def run_one(j):
                    async with semaphore:
                        return await self._recognize_single_async(
                            j[1], j[2], j[3], j[4], timeout)

                result = list(await asyncio.gather(
                    *(run_one(j) for j in job[1])))
            else:
                _tag, text, history, state, metadata = job
                result = await self._recognize_single_async(
                    text, history, state, metadata, timeout)
            try:
                job = gen.send(result)
            except StopIteration as done:
                return done.value

    # ------------------------------------------------------ single intent
    def _recognize_single(self, text, history, state, metadata) -> RecognitionResult:
        request, trace = self._begin(text, history, state, metadata)
        outcome = self._context.handle(request)
        if outcome.result is not None:
            outcome.result.trace = trace + outcome.result.trace
            return self._merge_suspended(outcome.result, state,
                                         outcome.suspended)
        stage = outcome.precomputed or self._recognize_backend(request, trace)
        return self._merge_suspended(
            self._finish(request, stage, trace), state, outcome.suspended)

    @staticmethod
    def _merge_suspended(result, prior_state, suspended):
        """Attach a flow suspended by a topic switch to the fresh
        result's state, and carry an earlier suspension forward for
        at most two turns (topic answer, then resume) unless the
        result already consumed it or the flow was cancelled."""
        if suspended:
            result.next_state = {**result.next_state,
                                 "suspended": suspended}
            return result
        prior = prior_state.get("suspended") \
            if isinstance(prior_state, dict) else None
        if not isinstance(prior, dict) or not prior:
            return result
        if "suspended" in result.next_state:
            return result
        if result.action not in (Action.EXECUTE, Action.CLARIFY,
                                 Action.CONFIRM):
            return result
        turns = prior.get("turns")
        turns = turns if isinstance(turns, int) else 0
        if turns >= 2:
            return result
        pending = prior.get("pending_confirm")
        suspended_intent = prior.get("active_intent") or (
            pending.get("intent") if isinstance(pending, dict) else None)
        if result.intent and result.intent == suspended_intent:
            return result  # resumed/consumed by this very result
        result.next_state = {
            **result.next_state,
            "suspended": {**prior, "turns": turns + 1},
        }
        return result

    @staticmethod
    def _prior_slot_pool(state, metadata=None):
        """(slots by name, prior intent, mid-flow?) from conversation
        state, for slot inheritance by name. Pending/active flows
        outrank the last executed intent."""
        pool: dict[str, Any] = {}
        prior_intent = None
        mid_flow = False
        if not isinstance(state, dict):
            return pool, prior_intent, mid_flow
        supplied = []
        for key in ("context_entities", "result_entities"):
            supplied += normalize_context_entities(
                (metadata or {}).get(key))
        for entity in normalize_context_entities(
                state.get("recent_entities")) + supplied:
            # Read-only entity mapping: a slot named like the entity
            # type inherits its value on reference turns. Flow slots
            # below override these.
            pool[entity["type"]] = entity["value"]
        if isinstance(state.get("last_slots"), dict):
            pool.update(state["last_slots"])
            prior_intent = state.get("last_intent")
        suspended = state.get("suspended")
        if isinstance(suspended, dict):
            if isinstance(suspended.get("slots"), dict):
                pool.update(suspended["slots"])
                prior_intent = suspended.get("active_intent") or prior_intent
                mid_flow = True
            pending = suspended.get("pending_confirm")
            if isinstance(pending, dict) \
                    and isinstance(pending.get("slots"), dict):
                pool.update(pending["slots"])
                prior_intent = pending.get("intent") or prior_intent
                mid_flow = True
        clarify = state.get("pending_clarify")
        if isinstance(clarify, dict):
            candidates = clarify.get("candidates")
            if isinstance(candidates, list) and candidates \
                    and isinstance(candidates[0], dict):
                if isinstance(candidates[0].get("slots"), dict):
                    pool.update(candidates[0]["slots"])
                prior_intent = candidates[0].get("intent") or prior_intent
                mid_flow = True
        if isinstance(state.get("slots"), dict) and state.get("active_intent"):
            pool.update(state["slots"])
            prior_intent = state.get("active_intent")
            mid_flow = True
        pending = state.get("pending_confirm")
        if isinstance(pending, dict) and isinstance(pending.get("slots"), dict):
            pool.update(pending["slots"])
            prior_intent = pending.get("intent") or prior_intent
            mid_flow = True
        return pool, prior_intent, mid_flow

    async def _recognize_single_async(
        self, text, history, state, metadata, timeout
    ) -> RecognitionResult:
        request, trace = self._begin(text, history, state, metadata)
        outcome = await self._context.handle_async(
            request, lambda req: self._probe_async(req, timeout))
        if outcome.result is not None:
            outcome.result.trace = trace + outcome.result.trace
            return self._merge_suspended(outcome.result, state,
                                         outcome.suspended)
        stage = outcome.precomputed or await self._recognize_backend_async(
            request, trace, timeout)
        return self._merge_suspended(
            self._finish(request, stage, trace), state, outcome.suspended)

    def _finish(
        self, request: RecognitionRequest, stage: StageResult,
        trace: list[TraceStep],
    ) -> RecognitionResult:
        # Step 4: slots + decision policy (on calibrated confidences
        # when a calibrator is configured)
        candidates = normalize_candidates(stage.candidates)
        if request.allowed_intents is not None:
            candidates = [
                c for c in candidates
                if c.intent == UNKNOWN or request.allows(c.intent)]
        if self.calibrator is not None and candidates:
            candidates = normalize_candidates(self.calibrator.apply(candidates))
            describe = getattr(self.calibrator, "describe", None)
            trace.append(TraceStep(
                "calibration",
                describe() if callable(describe) else "calibration applied",
            ))
        # Best real intent; an unknown ranked first is handled by the
        # policy (near-tie adopts the real intent, clear win falls back).
        top = next((c for c in candidates if c.intent != UNKNOWN), None)
        spec = self.taxonomy.get(top.intent) if top else None
        slots: dict[str, Any] = {}
        slots_raw: dict[str, Any] = {}
        missing: list[str] = []
        if spec is not None:
            now = self.now_fn()
            backend_slots, backend_raw, dropped = ground_backend_slots(
                spec, {**stage.slots, **(top.slots if top else {})},
                stage.slots_raw, request.text, now,
            )
            if dropped:
                trace.append(TraceStep(
                    "slots",
                    f"dropped ungrounded backend slots: {dropped}"))
            detailed = extract_slots_detailed(spec, request.text, now)
            rule_slots = {n: v for n, (v, _r, _s) in detailed.items()}
            merged = validate_slots(
                spec, {**rule_slots, **backend_slots})
            slots, normalized_raw, failed = normalize_slots(
                spec, merged, now)
            if failed:
                trace.append(TraceStep(
                    "slots",
                    f"normalization failed, kept raw value: {failed}"))
            # Raw wording: rule extraction fragment, overridden by the
            # backend's raw fragment where the backend value won.
            slots_raw = {
                n: r for n, (v, r, _s) in detailed.items()
                if n in slots and r != slots[n] and n not in backend_slots
            }
            slots_raw.update({
                n: r for n, r in backend_raw.items()
                if n in slots and r != slots[n]
            })
            slots_raw.update({
                n: r for n, r in normalized_raw.items() if n not in slots_raw
            })
            missing = missing_required(spec, slots)
            if missing:
                # Temporal string slots ("明天7点闹钟" for a time
                # slot typed string with an HH:MM pattern): extract
                # the temporal value the pattern cannot see.
                declared = {s.name: s for s in spec.slots}
                for name in list(missing):
                    slot = declared[name]
                    if slot.type == "string" and (
                            name in ("time", "datetime", "date",
                                     "start_time", "end_time", "remind_at")
                            or "时间" in (slot.description or "")
                            or "日期" in (slot.description or "")):
                        for temporal in ("datetime", "time", "date"):
                            found = extract_typed(temporal, request.text, now)
                            if found is not None:
                                slots[name] = found[0]
                                slots_raw[name] = found[1]
                                break
                missing = missing_required(spec, slots)
            if missing:
                # Slot inheritance by name: a reference/change reply
                # ("把它调暗一点" / "那催一下派送吧" / "就订第一家，
                # 明天入住") or a mid-flow switch inherits required
                # slots the previous flow already established
                # (room / order_id / service...). Same-intent
                # restatements always inherit; a different intent
                # inherits only mid-flow or with an explicit
                # reference/change marker, so an unrelated new
                # command never silently reuses stale values.
                pool, prior_intent, mid_flow = self._prior_slot_pool(
                    request.state, request.metadata)
                marker = any(m in request.text for m in (
                    "它", "那个", "这个", "刚才", "第一", "第二", "第三",
                    "最便宜", "这家", "那家", "这班", "那班", "改", "换",
                    "还是", "也", "再", "就订", "就买", "就挂", "就选",
                    "继续", "接着"))
                if pool and (spec.name == prior_intent or mid_flow
                             or marker):
                    inherited = [n for n in missing if n in pool]
                    if inherited:
                        candidate_slots = validate_slots(spec, {
                            **slots,
                            **{n: pool[n] for n in inherited},
                        })
                        # Only keep inheritance that actually fills.
                        kept = [n for n in inherited
                                if n in candidate_slots]
                        if kept:
                            slots = candidate_slots
                            slots, _raw, _failed = normalize_slots(
                                spec, slots, now)
                            missing = missing_required(spec, slots)
                            trace.append(TraceStep(
                                "context",
                                f"inherited slots {kept} from prior flow"))

        labels = {s.name: s.label for s in self.taxonomy.all()}
        action, question, _selected = self.policy.decide(
            candidates, spec, missing, labels=labels)
        if action in (Action.FALLBACK, Action.HUMAN) and (
                top is None
                or top.confidence < self.policy.clarify_threshold) \
                and vague_request(request.text):
            # Request-shaped but object-less ("帮我订一下"): clarify
            # instead of falling back. No intent is claimed; the
            # next turn is recognized fresh (awaiting_clarification
            # is informational state for the caller / LLM prompt).
            result = build_result(
                spec=None,
                confidence=top.confidence if top else 0.0,
                action=Action.CLARIFY,
                candidates=candidates, slots={}, missing=[],
                question="你想具体做什么？再说清楚一点",
                source=top.source if top else "",
                trace=trace + [TraceStep(
                    "context", "vague request -> clarify")],
                prior_state=request.state,
                clarify_text=request.text,
            )
            result.next_state = {"awaiting_clarification": True}
            return result
        ambiguous = action == Action.CLARIFY and self.policy.is_ambiguous(candidates)
        clarify_candidates = None
        if action == Action.CLARIFY and spec is not None and (ambiguous or not missing):
            # Remember who we asked about so the reply can be answered
            # (audit #9). Ambiguity is asked before missing slots.
            ranked = [c for c in candidates if c.intent != UNKNOWN]
            chosen = ranked[:2] if ambiguous else ranked[:1]
            clarify_candidates = []
            for cand in chosen:
                cand_spec = self.taxonomy.get(cand.intent)
                cand_slots = (
                    slots if cand is top or cand_spec is None
                    else normalize_slots(
                        cand_spec,
                        validate_slots(cand_spec, {
                            n: v for n, (v, _r, _s) in
                            extract_slots_detailed(
                                cand_spec, request.text, self.now_fn()
                            ).items()
                        }),
                        self.now_fn(),
                    )[0]
                )
                clarify_candidates.append({
                    "intent": cand.intent,
                    "confidence": cand.confidence,
                    "slots": cand_slots,
                })
        elif action == Action.CLARIFY and missing and spec is not None:
            question = slot_question(spec, missing)

        return build_result(
            spec=spec,
            confidence=top.confidence if top else 0.0,
            action=action,
            candidates=candidates,
            slots=slots,
            slots_raw=slots_raw,
            missing=missing,
            question=question,
            source=top.source if top else "",
            trace=trace,
            prior_state=request.state,
            clarify_candidates=clarify_candidates,
            clarify_text=request.text,
        )

    # ------------------------------------------------------------- backends

    # ------------------------------------------------------------- backends
    def _adjudicate_pending(self, request, pending):
        try:
            return self.recognizer.adjudicate_pending(
                request, self.taxonomy, pending)
        except Exception:
            return None

    async def _adjudicate_pending_async(self, request, pending):
        method = getattr(
            self.recognizer, "adjudicate_pending_async", None)
        try:
            if callable(method):
                return await asyncio.wait_for(
                    method(request, self.taxonomy, pending),
                    self.backend_timeout)
            return await asyncio.wait_for(
                asyncio.to_thread(
                    self.recognizer.adjudicate_pending,
                    request, self.taxonomy, pending),
                self.backend_timeout)
        except Exception:
            # Timeout/backend failure: conservative degradation in
            # the context layer. CancelledError propagates.
            return None

    def _probe(self, request: RecognitionRequest) -> StageResult:
        """Topic-switch probe for the context layer. Fast-path-only by
        default: distinguishing a slot value from a new command should
        not cost a main-backend call every turn."""
        if self.probe_with_backend and self.recognizer is not None:
            return self._recognize_backend(request, [])
        if self.fast_path is not None:
            return self.fast_path.recognize(request, self.taxonomy)
        return StageResult()

    async def _probe_async(
        self, request: RecognitionRequest, timeout: Optional[float]
    ) -> StageResult:
        if self.probe_with_backend and self.recognizer is not None:
            return await self._recognize_backend_async(request, [], timeout)
        if self.fast_path is not None:
            return self.fast_path.recognize(request, self.taxonomy)
        return StageResult()

    def _fast_path_stage(
        self, request: RecognitionRequest, trace: list[TraceStep]
    ) -> tuple[StageResult, bool]:
        """Step 2, shared by both paths. Returns (stage, decided):
        decided means the main backend must not be woken -- no main
        backend configured, or the fast path accepts its own result."""
        if self.fast_path is None:
            trace.append(TraceStep("fast_path", "disabled"))
            return StageResult(), self.recognizer is None
        start = time.perf_counter()
        stage = self.fast_path.recognize(request, self.taxonomy)
        top = stage.top()
        trace.append(TraceStep(
            getattr(self.fast_path, "name", "fast_path"),
            f"top={top.intent} conf={top.confidence:.3f} margin={stage.margin():.3f}"
            if top else "no candidates",
            round((time.perf_counter() - start) * 1000, 2),
        ))
        decided = self.recognizer is None or self.fast_path.accepts(stage)
        return stage, decided

    def _merge_backend_stage(
        self, fast_stage: StageResult, stage: StageResult,
        trace: list[TraceStep], start: float,
    ) -> StageResult:
        """Step 3 tail, shared: trace + fast-path/backend merge."""
        if not isinstance(stage, StageResult):
            stage = StageResult()
        trace += list(stage.trace)
        top = stage.top()
        trace.append(TraceStep(
            getattr(self.recognizer, "name", "recognizer"),
            f"top={top.intent} conf={top.confidence:.3f}" if top else "no candidates",
            round((time.perf_counter() - start) * 1000, 2),
        ))
        if not stage.candidates and fast_stage.candidates:
            # Main backend found nothing; keep the fast-path candidates
            # so the policy can still clarify instead of blindly
            # falling back.
            return StageResult(
                candidates=fast_stage.candidates,
                slots={**fast_stage.slots, **stage.slots},
                slots_raw={**fast_stage.slots_raw, **stage.slots_raw},
                trace=list(stage.trace),
            )
        return StageResult(
            candidates=stage.candidates,
            slots={**fast_stage.slots, **stage.slots},
            slots_raw={**fast_stage.slots_raw, **stage.slots_raw},
            trace=list(stage.trace),
        )

    def _recognize_backend(
        self, request: RecognitionRequest, trace: list[TraceStep]
    ) -> StageResult:
        """Step 2 (fast path) then step 3 (main recognizer)."""
        fast_stage, decided = self._fast_path_stage(request, trace)
        if decided:
            return fast_stage
        start = time.perf_counter()
        try:
            stage = self.recognizer.recognize(request, self.taxonomy)
        except Exception as exc:  # backend failure must not kill the turn
            trace.append(TraceStep(
                getattr(self.recognizer, "name", "recognizer"),
                f"backend error: {type(exc).__name__}; using fast-path candidates",
            ))
            return fast_stage
        return self._merge_backend_stage(fast_stage, stage, trace, start)

    async def _recognize_backend_async(
        self, request: RecognitionRequest, trace: list[TraceStep],
        timeout: Optional[float],
    ) -> StageResult:
        """Async twin of _recognize_backend: identical fast-path stage
        and merge; only the main-backend call is awaited (with timeout
        degradation to fast-path candidates; cancellation propagates)."""
        fast_stage, decided = self._fast_path_stage(request, trace)
        if decided:
            return fast_stage
        start = time.perf_counter()
        try:
            stage = await asyncio.wait_for(
                self._call_recognizer_async(request), timeout)
        except asyncio.TimeoutError:
            trace.append(TraceStep(
                getattr(self.recognizer, "name", "recognizer"),
                f"backend timeout after {timeout}s; using fast-path candidates",
                round((time.perf_counter() - start) * 1000, 2),
            ))
            return fast_stage
        except Exception as exc:  # backend failure must not kill the turn
            # CancelledError is a BaseException: it propagates past
            # this handler, as cancellation must.
            trace.append(TraceStep(
                getattr(self.recognizer, "name", "recognizer"),
                f"backend error: {type(exc).__name__}; using fast-path candidates",
            ))
            return fast_stage
        return self._merge_backend_stage(fast_stage, stage, trace, start)

    async def _call_recognizer_async(
        self, request: RecognitionRequest
    ) -> StageResult:
        recognizer = self.recognizer
        recognize_async = getattr(recognizer, "recognize_async", None)
        if callable(recognize_async):
            return await recognize_async(request, self.taxonomy)
        # Sync-only backend: offload so it cannot block the loop.
        return await asyncio.to_thread(
            recognizer.recognize, request, self.taxonomy)

