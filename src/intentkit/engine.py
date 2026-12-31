"""Engine: clean, stateless 6-step cascade orchestrator.

Pipeline (per-scenario split, Li 2026-12-25):
  0. context short-circuit (pending confirm / slot-fill clarify / cancel / escape)
  1. exact rule fast path (RuleRecognizer): a decisive hit on a
     NO-slot tool executes directly, zero LLM; a decisive hit on
     a slotted tool is only a strong nomination (guaranteed a
     Top-K seat), never a direct execution
  2. pluggable coarse Top-K retrieval (SetFit / Embedding / BM25 / Decision)
     -- narrowing only for slotted tools; direct_hit executes
     only no-slot tools when a backend is configured
  3. layered slot extraction after tool is fixed (rules -> single-schema LLM)
     -- fixed-tool path: no-slot direct, or no-backend degrade
  4. LLM decides the tool + extracts parameters on Top-K for
     slotted tools (with optional 1-shot none_of_above expansion)
  5. policy execution gate + state envelope sealing + feedback logging
"""
from __future__ import annotations

import asyncio
import contextvars
import inspect
import math
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Callable, Iterable, Optional, Union

from ._registry import Registry, import_registry
from .authority import authorize_final, cap_authority, grant_unspecified, stamp_direct
from .context import (
    ContextHandler,
    PendingFill,
    resolve_relative_slots,
)
from .feedback import (
    LogSink,
    Outcome,
    begin_turn,
    build_feedback_entry,
    build_log_entry,
    current_turn_id,
    end_turn,
    resolve_mask_fn,
)
from .grounding import ground_backend_slots
from .models import (
    AUTHORITY_DIRECT,
    AUTHORITY_NOMINATE_ONLY,
    AUTHORITY_VETO,
    Action,
    Candidate,
    IntentSpec,
    RecognitionRequest,
    RecognitionResult,
    TraceStep,
    downgrade_authority,
)
from .normalize import normalize_value
from .policy import DecisionPolicy, confirm_question
from .recognizers.base import (
    DIRECT_HIT,
    GRAY_ZONE,
    LOW_CONFIDENCE,
    Calibrator,
    Recognizer,
    StageResult,
    _install_turn_async,
    _reset_turn_async,
    copy_candidates,
    copy_stage,
    current_cancel_event,
    normalize_candidates,
    offload_sync,
    prepare_plugins,
    validate_calibrated_candidates,
    validate_stage_result,
)
from .recognizers.llm import llm_call_budget
from .recognizers.rule import RuleRecognizer
from .result import apply_inheritable, build_result, slot_question
from .semantic import extract_parts, previous_fields, resolve_refs
from .slots import (
    extract_slots_detailed,
    has_correction,
    missing_required,
    slot_raw_strings,
    slot_source,
    validate_slots,
)
from .snapshot import (
    ENRICH_PROMPT_VERSION,
    NamespaceSnapshot,
    thaw_taxonomy,
)
from .state import (
    DEFAULT_NAMESPACE,
    DEFAULT_PENDING_CONFIRM_TTL_SECONDS,
    DEFAULT_STATE_TTL_SECONDS,
    InMemoryReplayGuard,
    ReplayGuard,
    SessionState,
    StateCodec,
    consume_chain,
    context_schema_hash,
    is_placeholder_secret,
)
from .taxonomy import NONE_OF_ABOVE, UNKNOWN, Taxonomy

_ACTIVE_SNAPSHOT: contextvars.ContextVar = contextvars.ContextVar(
    "intentkit_active_snapshot", default=None)
_UNSET = object()


def _needs_params(spec) -> bool:
    """Per-scenario split boundary (Li, 2026-12-25): a tool counts
    as needing parameters only when it has a required slot.
    Optional slots have tool-layer defaults and do not force the
    LLM path -- an all-optional tool may direct-execute."""
    return any(s.required for s in spec.slots)


def _optional_filled(spec, text, now) -> bool:
    """All-optional tool may direct-execute only when the user did
    not actually state an optional value this turn; a stated
    optional value must be extracted carefully (LLM), defaults
    only cover the unstated case (2026-12-25)."""
    optional = [s for s in spec.slots if not s.required]
    if not optional:
        return False
    det = extract_slots_detailed(spec, text, now)
    if any(s.name in det for s in optional):
        return True
    # Semantic optional slot + residual text beyond the trigger:
    # rule extraction cannot prove the user stated no value
    # ("看科技新闻" topic=科技), so do not direct-execute and
    # silently drop it. Exact trigger-only text may direct.
    if any(Engine._is_semantic_slot(s) for s in optional):
        stripped = text.strip()
        # Only bare keywords are parameter-free triggers; an
        # example may itself carry a parameter value
        # ("看科技新闻"), so example equality proves nothing.
        triggers = {t.strip() for t in (spec.keywords or [])
                    if isinstance(t, str) and t.strip()}
        if stripped not in triggers:
            return True
    return False

class NamespaceNotFoundError(KeyError):
    """Raised when recognize/reload/drop names an unregistered namespace."""


class Engine:
    """Stateless intent-recognition orchestrator with namespace isolation and atomic hot-reload."""

    def __init__(
        self,
        taxonomy: Taxonomy,
        recognizer: Optional[Recognizer] = None,
        policy: Optional[DecisionPolicy] = None,
        fast_path: Any = _UNSET,
        calibrator: Optional[Calibrator] = None,
        rule_accept_confidence: Optional[float] = None,
        rule_accept_margin: Optional[float] = None,
        max_clarify_attempts: int = 2,
        topic_switch_threshold: float = 0.85,
        state_secret: Optional[Union[str, bytes]] = None,
        max_text_chars: int = 2000,
        now_fn: Optional[Callable[[], datetime]] = None,
        backend_timeout: Optional[float] = None,
        max_llm_calls: Optional[int] = None,
        log_sink: Optional[LogSink] = None,
        # None = default_mask (masked by default); False = raw
        # retention, explicit opt-in only; callable = host mask.
        mask_fn: Any = None,
        namespace: str = DEFAULT_NAMESPACE,
        state_ttl_seconds: Optional[float] = DEFAULT_STATE_TTL_SECONDS,
        pending_confirm_ttl_seconds: Optional[float] = DEFAULT_PENDING_CONFIRM_TTL_SECONDS,
        replay_guard: Any = _UNSET,
        state_now_fn: Optional[Callable[[], float]] = None,
        retrieval_min_tools: int = 8,
        coarse_retriever: Optional[Recognizer] = None,
        escalate_multi: bool = False,
        max_stage_candidates: int = 16,
        async_max_workers: int = 8,
        _async_executor: Any = None,
        _tool_schemas: Optional[dict[str, Any]] = None,
    ):
        if int(retrieval_min_tools) < 1:
            raise ValueError("retrieval_min_tools must be >= 1")
        if max_llm_calls is not None and max_llm_calls < 0:
            raise ValueError("max_llm_calls must be >= 0 or None")
        if int(max_stage_candidates) < 1:
            raise ValueError("max_stage_candidates must be >= 1")
        self.max_stage_candidates = int(max_stage_candidates)
        if isinstance(async_max_workers, bool) \
                or int(async_max_workers) < 1:
            raise ValueError("async_max_workers must be >= 1")
        self.async_max_workers = int(async_max_workers)
        # Bounded pool for async-path sync segments (context/fast/
        # coarse/sync backend/sync chat_fn). Threads spawn lazily
        # on first submit; namespaces share the parent's pool so
        # the bound is per-Engine-tree, not per-namespace. A timed
        # -out thread cannot be killed -- it keeps its slot until
        # it returns (cooperative cancel_requested() + late-result
        # expiry in _await_deadline); the bound stops pile-up.
        self._async_executor = _async_executor or ThreadPoolExecutor(
            max_workers=self.async_max_workers,
            thread_name_prefix="intentkit-async")
        if not isinstance(namespace, str) or not namespace.strip():
            raise ValueError("namespace must be a non-empty string")

        self.retrieval_min_tools = int(retrieval_min_tools)
        self.max_text_chars = max(1, int(max_text_chars))
        self.backend_timeout = backend_timeout
        self.max_llm_calls = max_llm_calls
        self._log_sink = log_sink
        self._mask_fn = resolve_mask_fn(mask_fn)
        self._max_clarify_attempts = max_clarify_attempts
        self._topic_switch_threshold = topic_switch_threshold
        self._state_secret = state_secret
        self._secret_overridden = False
        self._namespaces: dict[str, Engine] = {}
        self._namespace = namespace.strip()
        for _name, _ttl in (
                ("state_ttl_seconds", state_ttl_seconds),
                ("pending_confirm_ttl_seconds",
                 pending_confirm_ttl_seconds)):
            if _ttl is not None and (
                    isinstance(_ttl, bool)
                    or not isinstance(_ttl, (int, float))
                    or not math.isfinite(_ttl) or _ttl <= 0):
                raise ValueError(
                    f"{_name} must be None (no expiry) or a "
                    "positive finite number")
        self._state_ttl_seconds = state_ttl_seconds
        self._pending_confirm_ttl_seconds = pending_confirm_ttl_seconds
        self._state_now_fn = state_now_fn or time.time
        self._replay_guard: Optional[ReplayGuard] = (
            InMemoryReplayGuard(now_fn=self._state_now_fn)
            if replay_guard is _UNSET else replay_guard
        )

        self.recognizer = recognizer
        self.coarse_retriever = coarse_retriever
        self.escalate_multi = bool(escalate_multi)
        self.policy = policy or DecisionPolicy()
        self.calibrator = calibrator
        self.now_fn = now_fn or datetime.now
        self._state_codec = StateCodec(state_secret)

        if fast_path is _UNSET:
            self.fast_path: Any = RuleRecognizer()
        else:
            self.fast_path = fast_path
        if self.fast_path is not None:
            if rule_accept_confidence is not None and hasattr(self.fast_path, "accept_confidence"):
                self.fast_path.accept_confidence = rule_accept_confidence
            if rule_accept_margin is not None and hasattr(self.fast_path, "accept_margin"):
                self.fast_path.accept_margin = rule_accept_margin

        self._registry = Registry(self._namespace, taxonomy, self._attach_handlers,
                                  self._prepare_indexes, _tool_schemas)

    def _prepare_indexes(self, taxonomy: Taxonomy) -> None:
        prepare_plugins(taxonomy, (self.fast_path, self.coarse_retriever, self.recognizer))

    def warmup(self, namespace: Optional[str] = None) -> None:
        """可选的启动预热。热更新自动准备索引，不需要调用此方法。"""
        space = self._resolve_namespace(namespace)
        space._prepare_indexes(space.taxonomy)

    def _serving_snapshot(self) -> NamespaceSnapshot:
        active = _ACTIVE_SNAPSHOT.get()
        if active is not None and active[0] == id(self):
            return active[1]
        return self._registry.current

    @property
    def namespace(self) -> str:
        return self._namespace

    @property
    def taxonomy(self) -> Taxonomy:
        return self._serving_snapshot().taxonomy

    @taxonomy.setter
    def taxonomy(self, taxonomy: Taxonomy) -> None:
        self.reload(taxonomy)

    @property
    def _context(self) -> ContextHandler:
        return self._serving_snapshot().context

    @property
    def registry_version(self) -> int:
        return self._serving_snapshot().registry_version

    def snapshot(self, namespace: Optional[str] = None) -> NamespaceSnapshot:
        return self._resolve_namespace(namespace)._serving_snapshot()

    def snapshot_history(self, namespace: Optional[str] = None) -> list[NamespaceSnapshot]:
        space = self._resolve_namespace(namespace)
        return list(space._registry.history)

    def _attach_handlers(self, snap: NamespaceSnapshot) -> None:
        object.__setattr__(
            snap,
            "context",
            ContextHandler(
                snap.taxonomy,
                self.policy,
                fast_path=self.fast_path,
                max_clarify_attempts=self._max_clarify_attempts,
                topic_switch_threshold=self._topic_switch_threshold,
                now_fn=self.now_fn,
                state_now_fn=self._state_now_fn,
            ),
        )

    # ------------------------------------------------------- namespace & reload
    @property
    def state_secret_set(self) -> bool:
        return self._state_codec.secret_set

    @property
    def state_secret_is_placeholder(self) -> bool:
        return is_placeholder_secret(self._state_secret)

    def set_state_secret(self, secret: Optional[Union[str, bytes]]) -> None:
        self._state_secret = secret
        self._secret_overridden = True
        self._state_codec.set_secret(secret)
        for space in self._namespaces.values():
            if not space._secret_overridden:
                space._state_secret = secret
                space._state_codec.set_secret(secret)

    def _resolve_namespace(self, namespace: Optional[str]) -> "Engine":
        if namespace is None:
            if DEFAULT_NAMESPACE in self._namespaces:
                return self._namespaces[DEFAULT_NAMESPACE]
            return self
        if not isinstance(namespace, str) or not namespace.strip():
            raise NamespaceNotFoundError(f"invalid namespace {namespace!r}")
        key = namespace.strip()
        if key in self._namespaces:
            return self._namespaces[key]
        if key == self._namespace:
            return self
        raise NamespaceNotFoundError(f"namespace {namespace!r} is not registered")

    def list_namespaces(self) -> list[str]:
        return [self._namespace] + sorted(k for k in self._namespaces if k != self._namespace)

    def register_tools(
        self,
        tools: Any,
        namespace: Optional[str] = None,
        *,
        state_secret: Any = _UNSET,
    ) -> Taxonomy:
        taxonomy, tool_schemas = import_registry(tools)
        if namespace is None and self._namespace == DEFAULT_NAMESPACE and DEFAULT_NAMESPACE not in self._namespaces:
            if state_secret is not _UNSET:
                self._state_secret = state_secret
                self._secret_overridden = True
                self._state_codec.set_secret(state_secret)
            self.reload(taxonomy, tool_schemas=tool_schemas)
            return self.taxonomy
        return self._register_taxonomy(taxonomy, namespace, state_secret, tool_schemas=tool_schemas)

    def load_namespace(
        self,
        taxonomy: Taxonomy,
        namespace: Optional[str] = None,
        *,
        state_secret: Any = _UNSET,
    ) -> Taxonomy:
        return self._register_taxonomy(taxonomy, namespace, state_secret)

    def _register_taxonomy(
        self,
        taxonomy: Taxonomy,
        namespace: Optional[str],
        state_secret: Any,
        *,
        tool_schemas: Optional[dict[str, Any]] = None,
    ) -> Taxonomy:
        key = DEFAULT_NAMESPACE if namespace is None else namespace.strip()
        if not key:
            raise ValueError("namespace must be a non-empty string")
        secret = self._state_secret if state_secret is _UNSET else state_secret
        if key in self._namespaces:
            space = self._namespaces[key]
            if state_secret is not _UNSET:
                space._state_secret = secret
                space._secret_overridden = True
                space._state_codec.set_secret(secret)
            space.reload(taxonomy, tool_schemas=tool_schemas)
            return space.taxonomy

        space = Engine(
            taxonomy,
            recognizer=self.recognizer,
            policy=self.policy,
            fast_path=self.fast_path,
            calibrator=self.calibrator,
            max_clarify_attempts=self._max_clarify_attempts,
            topic_switch_threshold=self._topic_switch_threshold,
            state_secret=secret,
            max_text_chars=self.max_text_chars,
            now_fn=self.now_fn,
            backend_timeout=self.backend_timeout,
            max_llm_calls=self.max_llm_calls,
            log_sink=self._log_sink,
            # Resolved form: None here means raw opt-in, which
            # the constructor spells False (None = default_mask).
            mask_fn=self._mask_fn if self._mask_fn is not None
            else False,
            namespace=key,
            state_ttl_seconds=self._state_ttl_seconds,
            pending_confirm_ttl_seconds=self._pending_confirm_ttl_seconds,
            replay_guard=self._replay_guard,
            state_now_fn=self._state_now_fn,
            retrieval_min_tools=self.retrieval_min_tools,
            coarse_retriever=self.coarse_retriever,
            escalate_multi=self.escalate_multi,
            max_stage_candidates=self.max_stage_candidates,
            async_max_workers=self.async_max_workers,
            _async_executor=self._async_executor,
            _tool_schemas=tool_schemas,
        )
        space._secret_overridden = state_secret is not _UNSET
        self._namespaces[key] = space
        return space.taxonomy

    def drop_namespace(self, namespace: Optional[str] = None) -> bool:
        key = DEFAULT_NAMESPACE if namespace is None else str(namespace).strip()
        if key == self._namespace:
            raise ValueError(f"cannot drop home namespace {key!r}")
        if key not in self._namespaces:
            raise NamespaceNotFoundError(f"namespace {namespace!r} is not registered")
        self._namespaces.pop(key)
        return True

    def reload(
        self,
        taxonomy: Optional[Taxonomy] = None,
        *,
        namespace: Optional[str] = None,
        tools: Optional[Any] = None,
        enrich_chat: Optional[Any] = None,
        enrich_prompt_version: str = ENRICH_PROMPT_VERSION,
        tool_schemas: Optional[dict[str, Any]] = None,
        feedback_examples: Optional[dict[str, list[str]]] = None,
        calibrated_intents: Optional[Iterable[str]] = None,
    ) -> NamespaceSnapshot:
        space = self._resolve_namespace(namespace)
        return space._registry.reload(
            taxonomy, tools=tools, enrich_chat=enrich_chat,
            enrich_prompt_version=enrich_prompt_version,
            tool_schemas=tool_schemas, feedback_examples=feedback_examples,
            calibrated_intents=calibrated_intents)

    def rollback(
        self,
        steps: int = 1,
        *,
        to_version: Optional[int] = None,
        namespace: Optional[str] = None,
    ) -> NamespaceSnapshot:
        space = self._resolve_namespace(namespace)
        return space._registry.rollback(steps, to_version=to_version)

    # ------------------------------------------------------- observability
    def _emit_log(self, text: str, state: Any, metadata: Any, result: RecognitionResult, latency_ms: float) -> None:
        if self._log_sink is None:
            return
        try:
            entry = build_log_entry(
                text=text, result=result, state=state, metadata=metadata,
                latency_ms=latency_ms, mask_fn=self._mask_fn,
                namespace=self._namespace, turn_id=result.turn_id,
            )
            self._log_sink(entry)
            result.metadata["log_id"] = entry["id"]
        except Exception:
            pass

    def report_outcome(
        self,
        log_id: Any = None,
        outcome: Optional[Union[Outcome, str]] = None,
        *,
        correct_intent: Optional[str] = None,
        turn_id: Optional[str] = None,
        note: Optional[str] = None,
        namespace: Optional[str] = None,
    ) -> bool:
        space = self._resolve_namespace(namespace)
        if space is not self:
            return space.report_outcome(
                log_id, outcome, correct_intent=correct_intent,
                turn_id=turn_id, note=note,
            )
        if self._log_sink is None:
            return False
        if isinstance(log_id, Outcome) and outcome is None:
            outcome = log_id
            log_id = None
        elif (isinstance(log_id, str) and log_id.startswith("turn_")
              and isinstance(outcome, Outcome) and turn_id is None):
            warnings.warn(
                "report_outcome() received turn_id as its first positional argument; "
                "use report_outcome(Outcome.X, turn_id=result.turn_id)",
                UserWarning, stacklevel=2,
            )
            turn_id = log_id
            log_id = None
        if outcome is None:
            raise TypeError("report_outcome() requires an Outcome")
        if isinstance(outcome, str):
            outcome = Outcome(outcome)
        if not log_id and not turn_id:
            return False
        try:
            entry = build_feedback_entry(
                log_id=log_id, outcome=outcome, correct_intent=correct_intent,
                turn_id=turn_id, note=note, namespace=self._namespace,
                mask_fn=self._mask_fn,
            )
            self._log_sink(entry)
            return True
        except Exception:
            return False

    # ------------------------------------------------------- state envelope
    def _prepare_inputs(
        self,
        text: str,
        history: Optional[list[dict]],
        state: Optional[dict[str, Any]],
        metadata: Optional[dict[str, Any]],
        allowed_intents: Optional[Any],
    ):
        notes: list[TraceStep] = []
        raw_text = "" if text is None else str(text)
        if len(raw_text) > self.max_text_chars:
            raw_text = raw_text[: self.max_text_chars]
            notes.append(TraceStep("input_guard", f"truncated to {self.max_text_chars} chars"))

        history = list(history) if isinstance(history, (list, tuple)) else []
        metadata = dict(metadata) if isinstance(metadata, dict) else {}
        metadata.pop("_escalate_multi", None)
        metadata.pop("_reference_slots", None)

        allowed_tuple: Optional[tuple[str, ...]] = None
        raw_allowed = allowed_intents if allowed_intents is not None else metadata.get("allowed_intents")
        if raw_allowed is not None:
            # Whitelist is list/tuple/set of intent names only. A
            # bare string used to split into a character set
            # ("pay" -> ('p', 'a', 'y')), silently rewriting the
            # whitelist -- and metadata can arrive from untrusted
            # adapter payloads. Anything malformed fails closed to
            # an empty whitelist (nothing reachable), never to a
            # coerced or unrestricted one.
            if isinstance(raw_allowed, (list, tuple, set, frozenset)) \
                    and all(isinstance(x, str) for x in raw_allowed):
                allowed_tuple = tuple(
                    sorted(raw_allowed)
                    if isinstance(raw_allowed, (set, frozenset))
                    else raw_allowed)
            else:
                allowed_tuple = ()
                notes.append(TraceStep(
                    "input_guard",
                    "malformed allowed_intents -> empty whitelist"))

        raw_state = state if isinstance(state, dict) else {}
        envelope_info: dict[str, Any] = {}
        flat_state: dict[str, Any] = {}
        reset_reason: Optional[str] = None

        if raw_state:
            verified, sig_ok = self._state_codec.verify(raw_state)
            if not sig_ok:
                reset_reason = "signature_invalid"
                notes.append(TraceStep("state_guard", "invalid state signature -> reset"))
            else:
                parsed, err = SessionState.parse(verified)
                if err:
                    reset_reason = "malformed"
                    notes.append(TraceStep("state_guard", f"{err} -> reset"))
                else:
                    env = parsed.envelope
                    snap = self._serving_snapshot()
                    if env.get("ns") and env["ns"] != self._namespace:
                        reset_reason = "namespace_mismatch"
                        notes.append(TraceStep("state_guard", "cross-namespace state -> rejected"))
                    elif isinstance(env.get("exp"), (int, float)) and env["exp"] <= self._state_now_fn():
                        reset_reason = "expired"
                        notes.append(TraceStep("state_guard", "expired state -> reset"))
                    elif env.get("schema_hash") and env["schema_hash"] not in (
                            snap.schema_hash, context_schema_hash(snap.taxonomy, parsed.context)):
                        reset_reason = "schema_drift"
                        notes.append(TraceStep("state_guard", "schema_drift -> reset"))
                    else:
                        flat_state = parsed.flat()
                        envelope_info = dict(env)

        request = RecognitionRequest(
            text=raw_text, history=history, state=flat_state,
            metadata=metadata, allowed_intents=allowed_tuple,
        )
        return request, flat_state, envelope_info, notes, reset_reason


    def _seal_result(
        self,
        result: RecognitionResult,
        prior_flat: dict[str, Any],
        prior_env: dict[str, Any],
        notes: list[TraceStep],
        reset_reason: Optional[str] = None,
    ) -> RecognitionResult:
        if notes:
            result.trace = [*notes, *result.trace]
        if reset_reason in ("signature_invalid", "namespace_mismatch", "malformed"):
            result.metadata["state_rejected_reason"] = reset_reason
        elif reset_reason:
            result.metadata["state_reset_reason"] = reset_reason

        if (result.action == Action.EXECUTE and result.intent
                and self._replay_guard is not None
                and not consume_chain(
                    self._replay_guard, result.intent, prior_flat, prior_env,
                    namespace=self._namespace, signed=self._state_codec.secret_set,
                    now=self._state_now_fn(), state_ttl=self._state_ttl_seconds)):
            result.trace.append(TraceStep("replay_guard", "nonce replay blocked -> fallback"))
            result = build_result(
                spec=None, confidence=0.0, action=self.policy.fallback_action,
                candidates=[], slots={}, missing=[], question=None,
                source=result.source, trace=result.trace, metadata={"replay_blocked": True},
            )

        snap = self._serving_snapshot()
        result.metadata["registry_version"] = snap.registry_version

        if not result.next_state:
            result.next_state = {}
            return result

        result.next_state = self._state_codec.seal(
            result.next_state, prior_flat, prior_env, namespace=self._namespace,
            schema_hash=context_schema_hash(snap.taxonomy, result.next_state) or snap.schema_hash,
            snapshot_id=snap.snapshot_id,
            now=self._state_now_fn(), state_ttl=self._state_ttl_seconds,
            confirm_ttl=self._pending_confirm_ttl_seconds)
        return result

    def _finish_turn(self, req, result, flat_state, env_info, notes, reset_reason,
                     budget, state, metadata, start):
        """Authorize, seal and log exactly once for sync and async calls."""
        result = authorize_final(req, result, flat_state, taxonomy=self.taxonomy,
                                 policy=self.policy, now_fn=self.now_fn)
        result.metadata["llm_calls"] = budget.used if budget else 0
        sealed = self._seal_result(result, flat_state, env_info, notes, reset_reason)
        sealed.turn_id = current_turn_id()
        self._emit_log(req.text, state, metadata, sealed, (time.perf_counter() - start) * 1000)
        return sealed

    # ------------------------------------------------------- public recognize
    def recognize(
        self,
        text: str,
        history: Optional[list[dict]] = None,
        state: Optional[dict[str, Any]] = None,
        metadata: Optional[dict[str, Any]] = None,
        allowed_intents: Optional[Any] = None,
        namespace: Optional[str] = None,
    ) -> RecognitionResult:
        space = self._resolve_namespace(namespace)
        if space is not self:
            return space.recognize(
                text, history=history, state=state, metadata=metadata,
                allowed_intents=allowed_intents,
            )
        token = _ACTIVE_SNAPSHOT.set((id(self), self._registry.current))
        start = time.perf_counter()
        turn_token = begin_turn()
        try:
            req, flat_state, env_info, notes, reset_reason = self._prepare_inputs(
                text, history, state, metadata, allowed_intents)
            with llm_call_budget(self._call_budget_limit()) as budget:
                result = self._run_pipeline(req, flat_state)
            return self._finish_turn(
                req, result, flat_state, env_info, notes, reset_reason,
                budget, state, metadata, start)
        finally:
            end_turn(turn_token)
            _ACTIVE_SNAPSHOT.reset(token)

    async def recognize_async(
        self,
        text: str,
        state: Optional[dict[str, Any]] = None,
        history: Optional[list[dict]] = None,
        metadata: Optional[dict[str, Any]] = None,
        timeout: Optional[float] = None,
        allowed_intents: Optional[Any] = None,
        namespace: Optional[str] = None,
    ) -> RecognitionResult:
        space = self._resolve_namespace(namespace)
        if space is not self:
            return await space.recognize_async(
                text, state=state, history=history, metadata=metadata,
                timeout=timeout, allowed_intents=allowed_intents,
            )
        token = _ACTIVE_SNAPSHOT.set((id(self), self._registry.current))
        start = time.perf_counter()
        turn_token = begin_turn()
        try:
            req, flat_state, env_info, notes, reset_reason = self._prepare_inputs(
                text, history, state, metadata, allowed_intents)
            eff_timeout = self.backend_timeout if timeout is None else (timeout if timeout > 0 else None)
            # Per-turn total budget (deadline), not per backend call:
            # context/fast/coarse sync segments and every backend
            # call share it, so a slow plugin cannot stack timeouts.
            deadline = (asyncio.get_running_loop().time() + eff_timeout
                        if eff_timeout else None)
            cancel_event = threading.Event()
            async_tokens = _install_turn_async(
                cancel_event, self._async_executor)
            try:
                with llm_call_budget(self._call_budget_limit()) as budget:
                    result = await self._run_pipeline_async(
                        req, flat_state, deadline)
            except asyncio.CancelledError:
                cancel_event.set()
                raise
            finally:
                _reset_turn_async(async_tokens)
            if deadline is not None and result.action == Action.EXECUTE \
                    and asyncio.get_running_loop().time() > deadline:
                # Belt: any sync segment that overran the budget
                # on-loop cannot land its EXECUTE late.
                result = self._timeout_fallback(
                    req, list(result.trace), flat_state)
            return self._finish_turn(
                req, result, flat_state, env_info, notes, reset_reason,
                budget, state, metadata, start)
        finally:
            end_turn(turn_token)
            _ACTIVE_SNAPSHOT.reset(token)

    def _call_budget_limit(self) -> Optional[int]:
        if self.max_llm_calls is not None:
            return self.max_llm_calls
        return 4

    # ------------------------------------------------------- 6-step pipeline
    def _semantic_fill_targets(self, pending: PendingFill, text: str) -> None:
        """Keep exact replies local. Review semantic fragments of longer replies
        in the same fixed-tool call as the other open fields."""
        if not pending.detailed or getattr(self.recognizer, "extracts_slots", False) is not True:
            return
        for slot in pending.spec.slots:
            hit = pending.detailed.get(slot.name)
            if (hit and self._is_semantic_slot(slot)
                    and str(hit[1]).strip() != text.strip()
                    and slot_source(text, hit[1], hit[2])["source"] != "user_correction"):
                pending.detailed.pop(slot.name)
                pending.targets.append(slot.name)

    def _step0_context(self, req: RecognitionRequest, flat_state: dict[str, Any]) -> Optional[RecognitionResult]:
        pending = self._context.handle(req, flat_state)
        if not isinstance(pending, PendingFill):
            return pending
        fill = getattr(self.recognizer, "fill_slots", None)
        backend = None
        if fill:
            self._semantic_fill_targets(pending, req.text)
        if pending.targets and fill:
            try:
                backend = fill(req, pending.spec, pending.targets)
            except Exception:
                backend = ({}, {})
        return self._context.finish_slot_fill(req, pending, backend)

    @staticmethod
    def _remaining(deadline: Optional[float]) -> Optional[float]:
        if deadline is None:
            return None
        return max(0.0, deadline - asyncio.get_running_loop().time())

    async def _await_deadline(self, coro, deadline):
        """Await under the turn deadline with expiry semantics:
        on timeout/cancel the cooperative flag is set (sync
        workers polling cancel_requested() bail out; queued work
        is skipped) and TimeoutError propagates -- a result that
        lands after the deadline is discarded, never executed."""
        remaining = self._remaining(deadline)
        try:
            result = await (asyncio.wait_for(coro, remaining)
                            if remaining is not None else coro)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            event = current_cancel_event()
            if event is not None:
                event.set()
            raise
        if deadline is not None \
                and asyncio.get_running_loop().time() > deadline:
            event = current_cancel_event()
            if event is not None:
                event.set()
            raise asyncio.TimeoutError()
        return result

    def _timeout_fallback(self, req, trace, flat_state):
        """Deadline expiry result: never execute a late verdict."""
        trace.append(TraceStep(
            "timeout", "deadline exceeded -> fallback "
            "(late result discarded)"))
        return build_result(
            spec=None, confidence=0.0,
            action=self.policy.fallback_action,
            candidates=[], slots={}, missing=[], question=None,
            source="timeout", trace=trace,
            prior_state=flat_state, clarify_text=req.text)

    async def _offload_terminal(self, call, trace, deadline,
                                grace: bool = False):
        """Run a sync terminal segment (calibrator / fill_slots /
        finalize -- plugin code included) off-loop under the turn
        deadline. Returns (timed_out, value); on timeout the
        worker's late result is discarded by the caller, never
        executed. Trace is copied in/out so a discarded worker
        cannot mutate the live trace."""
        local = list(trace)
        if grace and deadline is not None:
            # Deterministic degrade/finalize after a backend
            # timeout gets a small bounded grace so rule
            # candidates survive as clarify; the recognize_async
            # belt still discards any EXECUTE past the deadline.
            deadline = max(
                deadline,
                asyncio.get_running_loop().time() + 0.1)
        try:
            value = await self._await_deadline(
                offload_sync(call, local, allow_cancelled=grace),
                deadline)
        except asyncio.TimeoutError:
            return True, None
        trace[:] = local
        return False, value

    async def _step0_context_async(
        self, req: RecognitionRequest, flat_state: dict[str, Any],
        deadline: Optional[float],
    ) -> Optional[RecognitionResult]:
        # context.handle is sync plugin-adjacent work (fast_path
        # escape check): run it off-loop under the turn deadline.
        # A timed-out worker thread cannot be killed; its result
        # is discarded and the turn falls back without executing.
        try:
            pending = await self._await_deadline(
                offload_sync(self._context.handle, req, flat_state),
                deadline)
        except asyncio.TimeoutError:
            return build_result(
                spec=None, confidence=0.0,
                action=self.policy.fallback_action,
                candidates=[], slots={}, missing=[], question=None,
                source="context",
                trace=[TraceStep(
                    "context", "timeout -> fallback (state preserved)")],
                prior_state=flat_state, clarify_text=req.text)
        if not isinstance(pending, PendingFill):
            return pending
        fill_async = getattr(self.recognizer, "fill_slots_async", None)
        fill = getattr(self.recognizer, "fill_slots", None)
        backend = None
        if fill_async or fill:
            self._semantic_fill_targets(pending, req.text)
        if pending.targets and (fill_async or fill):
            args = (req, pending.spec, pending.targets)
            try:
                coro = fill_async(*args) if fill_async else offload_sync(fill, *args)
                backend = await self._await_deadline(coro, deadline)
            except Exception:
                backend = ({}, {})
        finish_deadline = deadline
        if finish_deadline is not None:
            # Fill may have timed out (backend discarded); the
            # deterministic finish still runs in bounded grace
            # to clarify with known slots. EXECUTE past the
            # original deadline is discarded by the caller belt.
            finish_deadline = max(
                finish_deadline,
                asyncio.get_running_loop().time() + 0.1)
        try:
            return await self._await_deadline(
                offload_sync(self._context.finish_slot_fill,
                             req, pending, backend,
                             allow_cancelled=True),
                finish_deadline)
        except asyncio.TimeoutError:
            return build_result(
                spec=None, confidence=0.0,
                action=self.policy.fallback_action,
                candidates=[], slots={}, missing=[], question=None,
                source="context",
                trace=[TraceStep(
                    "context", "timeout -> fallback (state preserved)")],
                prior_state=flat_state, clarify_text=req.text)

    async def _step1_fast_path_async(
        self, req: RecognitionRequest, trace: list[TraceStep],
        deadline: Optional[float],
    ) -> Optional[StageResult]:
        if self.fast_path is None:
            return None
        local_trace: list[TraceStep] = []
        try:
            stage = await self._await_deadline(
                offload_sync(self._step1_fast_path, req, local_trace),
                deadline)
        except asyncio.TimeoutError:
            trace.append(TraceStep(
                "rule", "timeout -> empty stage (worker discarded)"))
            return StageResult()
        trace.extend(local_trace)
        return stage

    async def _step2_coarse_async(
        self, req: RecognitionRequest, trace: list[TraceStep],
        deadline: Optional[float],
    ) -> Optional[StageResult]:
        if self.coarse_retriever is None:
            return None
        local_trace: list[TraceStep] = []
        try:
            stage = await self._await_deadline(
                offload_sync(self._step2_coarse, req, local_trace),
                deadline)
        except asyncio.TimeoutError:
            trace.append(TraceStep(
                "step2", "timeout -> low_confidence (worker discarded)"))
            return StageResult(decision=LOW_CONFIDENCE)
        trace.extend(local_trace)
        return stage

    def _step1_fast_path(self, req: RecognitionRequest, trace: list[TraceStep]) -> Optional[StageResult]:
        if self.fast_path is None:
            return None
        t0 = time.perf_counter()
        try:
            stage = validate_stage_result(
                self.fast_path.recognize(req, self.taxonomy),
                self.max_stage_candidates)
        except Exception as exc:
            ms = (time.perf_counter() - t0) * 1000
            trace.append(TraceStep(
                "rule", f"error={type(exc).__name__} -> empty stage", ms))
            return StageResult()
        ms = (time.perf_counter() - t0) * 1000
        if stage is None:
            trace.append(TraceStep("rule", "junk stage -> empty stage", ms))
            return StageResult()
        top = stage.top()
        trace.append(TraceStep("rule", f"top={top.intent if top else None} conf={top.confidence if top else 0:.3f}", ms))
        return stage

    def _fast_accepts(self, stage: StageResult) -> bool:
        """accepts() is plugin code too: an exception or junk
        verdict means not decisive, never a crashed turn."""
        try:
            return bool(self.fast_path.accepts(copy_stage(stage)))
        except Exception:
            return False

    def _scoped_count(self, req: RecognitionRequest) -> int:
        return sum(1 for s in self.taxonomy.all() if req.allows(s.name))

    def _step2_coarse(self, req: RecognitionRequest, trace: list[TraceStep]) -> Optional[StageResult]:
        # Lightweight scoring always runs when a coarse plugin is
        # configured: the UNKNOWN/chitchat gate is independent of
        # the funnel size switch. Below retrieval_min_tools the
        # caller uses the stage ONLY for that gate -- no direct
        # tool hit, no Top-K restriction (LLM sees full scope).
        if self.coarse_retriever is None:
            return None
        t0 = time.perf_counter()
        try:
            stage = validate_stage_result(
                self.coarse_retriever.recognize(req, self.taxonomy),
                self.max_stage_candidates)
            ms = (time.perf_counter() - t0) * 1000
            if stage is None:
                trace.append(TraceStep(
                    "step2", "junk stage -> low_confidence", ms))
                return StageResult(decision=LOW_CONFIDENCE)
            top = stage.top()
            trace.append(TraceStep(
                "step2",
                f"decision={stage.decision} top={top.intent if top else None} conf={top.confidence if top else 0:.3f}",
                ms,
            ))
            answers = stage.answers if isinstance(
                stage.answers, dict) else {}
            if "anchor_coverage" in answers:
                trace.append(TraceStep(
                    "step2",
                    f"anchor_coverage={answers['anchor_coverage']} "
                    f"uncovered={answers.get('anchor_uncovered') or []}"))
            return stage
        except Exception as exc:
            ms = (time.perf_counter() - t0) * 1000
            trace.append(TraceStep("step2", f"error={type(exc).__name__} -> low_confidence", ms))
            return StageResult(decision=LOW_CONFIDENCE)

    def _unknown_short_circuit(
        self, req: RecognitionRequest, flat_state: dict[str, Any],
        coarse_stage: Optional[StageResult],
        fast_stage: Optional[StageResult], trace: list[TraceStep],
    ) -> Optional[RecognitionResult]:
        """UNKNOWN + DIRECT_HIT from Step 2 -> fallback, skip Step 4.

        Guards (all skeleton, no language rules): an active
        confirm/clarify state always wins (follow-up short replies
        score near zero lexically); a rule candidate means some
        tool evidence exists; digits are strong-format evidence
        (amounts / ids) a lexical miss must not swallow."""
        if coarse_stage is None or coarse_stage.decision != DIRECT_HIT:
            return None
        top = coarse_stage.top()
        if top is None or top.intent != UNKNOWN:
            return None
        if flat_state.get("pending_confirm") or flat_state.get("active_intent"):
            trace.append(TraceStep("step2", "unknown_direct skipped: active context"))
            return None
        if flat_state.get("last_intent"):
            # Recent executed intent: follow-up short replies
            # ("明天呢" / "只看国内的") score near zero lexically
            # but are continuations, not chitchat. Same 300s
            # window as inheritable slots.
            ts = flat_state.get("inheritable_ts")
            if not isinstance(ts, (int, float)) or \
                    0.0 <= self.now_fn().timestamp() - float(ts) <= 300.0:
                trace.append(TraceStep(
                    "step2", "unknown_direct skipped: recent last_intent"))
                return None
        if fast_stage is not None and fast_stage.candidates:
            trace.append(TraceStep("step2", "unknown_direct skipped: rule candidate"))
            return None
        if any(ch.isdigit() for ch in req.text):
            trace.append(TraceStep("step2", "unknown_direct skipped: digit evidence"))
            return None
        trace.append(TraceStep(
            "step2", f"unknown_direct conf={top.confidence:.3f} -> fallback (skip llm)"))
        return build_result(
            spec=None, confidence=top.confidence,
            action=self.policy.fallback_action,
            candidates=[top], slots={}, missing=[], question=None,
            source=top.source or "coarse", trace=trace,
            metadata={"unknown_short_circuit": True},
            clarify_text=req.text,
        )

    def _rank_limit(self) -> Optional[int]:
        """Only rankers that opt in may expose low-confidence candidates."""
        limit = getattr(self.coarse_retriever, "bounded_top_k", None)
        if type(limit) is int and limit > 0:
            return min(limit, self.max_stage_candidates)
        return None

    def _coarse_outcome(
        self, req: RecognitionRequest, flat_state: dict[str, Any],
        coarse_stage: Optional[StageResult],
        fast_stage: Optional[StageResult], trace: list[TraceStep],
        rule_nominee: Optional[str] = None,
    ) -> tuple[Optional[list[str]], Optional[RecognitionResult]]:
        """Shared Step 2 branching for sync/async pipelines.

        Returns (restrict, terminal_result). Below
        retrieval_min_tools only the UNKNOWN gate applies."""
        short = self._unknown_short_circuit(
            req, flat_state, coarse_stage, fast_stage, trace)
        if short is not None:
            return None, short
        if coarse_stage is None:
            return None, None
        top = coarse_stage.top()
        if (top is not None and top.intent in (UNKNOWN, NONE_OF_ABOVE)
                and self._rank_limit() is None):
            # Short-circuit was guard-blocked (or decision was not
            # direct): the LLM must see the full scope, never an
            # empty restriction derived from the unknown verdict.
            return None, None
        if self._scoped_count(req) < self.retrieval_min_tools:
            trace.append(TraceStep(
                "step2",
                f"funnel skipped (scope < {self.retrieval_min_tools}); unknown gate only"))
            return None, None
        leaked = [
            c.intent for c in coarse_stage.candidates
            if c.intent not in (UNKNOWN, NONE_OF_ABOVE) and not req.allows(c.intent)
        ]
        if leaked:
            trace.append(TraceStep("step2", f"WARNING: leaked disallowed count={len(leaked)}"))
        allowed_cands = [
            c for c in coarse_stage.candidates
            if c.intent not in (UNKNOWN, NONE_OF_ABOVE) and req.allows(c.intent)
        ]
        top_c = allowed_cands[0] if allowed_cands else None
        # DIRECT_HIT belongs to the plugin's actual top candidate.
        # If allowed_intents excluded it, the runner-up must not
        # inherit the verdict: degrade to gray-zone backend review.
        original_top = coarse_stage.top()
        direct_eligible = (
            top_c is not None and original_top is not None
            and original_top.intent == top_c.intent)
        if coarse_stage.decision == DIRECT_HIT and direct_eligible and top_c is not None:
            spec = self.taxonomy.get(top_c.intent)
            if spec is not None:
                keep_review = self.escalate_multi and self.recognizer is not None
                if rule_nominee is not None and spec.name != rule_nominee \
                        and self.recognizer is not None:
                    # Evidence conflict: rules decisively nominated a
                    # slotted tool, coarse wants to direct-execute a
                    # different (no-slot) tool. Neither layer may
                    # settle it alone -- the LLM decides with both
                    # in the pool.
                    keep_review = True
                    trace.append(TraceStep(
                        "step2",
                        f"coarse direct {spec.name} conflicts with "
                        f"rule nominate {rule_nominee} -> llm decides"))
                if (self.recognizer is not None and (_needs_params(spec)
                        or _optional_filled(spec, req.text, self.now_fn()))):
                    # Per-scenario split: a slotted tool is never
                    # decided by the narrowing layer. The coarse
                    # direct_hit becomes a nomination inside the
                    # Top-K; the LLM decides + extracts.
                    keep_review = True
                    trace.append(TraceStep(
                        "step2",
                        f"coarse nominate {spec.name} "
                        "(slotted -> llm decides)"))
                elif _needs_params(spec):
                    trace.append(TraceStep(
                        "step2",
                        f"degraded no-backend: coarse direct "
                        f"{spec.name} rule-extract path"))
                if spec.name in self._serving_snapshot().new_intents:
                    # Uncalibrated new tool: no direct execution
                    # until calibration evidence exists.
                    keep_review = True
                    trace.append(TraceStep(
                        "step2",
                        f"coarse direct {spec.name} blocked: "
                        "new intent uncalibrated -> llm decides"))
                if spec.risk == "high" and not keep_review:
                    if any(ch in req.text for ch in ("吗", "呢", "？", "?")):
                        keep_review = True
                    else:
                        det = extract_slots_detailed(spec, req.text, self.now_fn())
                        sl = validate_slots(spec, {k: v for k, (v, _r, _s) in det.items()})
                        if missing_required(spec, sl):
                            keep_review = True
                if not keep_review:
                    return None, self._step3_and_5_fixed_tool(
                        req, stamp_direct(allowed_cands, "coarse_direct_hit", expected=top_c.intent),
                        top_c.source or "coarse", trace,
                        trusted_direct=True)
        limit = self._rank_limit()
        if limit is not None:
            # Preserve ranking even below the direct/gray thresholds. Never
            # turn a failed/empty retrieval into a full-catalog model call.
            pool = [c.intent for c in allowed_cands
                    if c.authority != AUTHORITY_VETO and c.intent in self.taxonomy]
            if (rule_nominee and rule_nominee not in pool[:limit]
                    and not any(c.intent == rule_nominee and c.authority == AUTHORITY_VETO
                                for c in allowed_cands)):
                pool.insert(0, rule_nominee)
            if not pool:
                trace.append(TraceStep("step2", "no usable ranked candidates -> fallback"))
                return None, build_result(
                    spec=None, confidence=0.0, action=self.policy.fallback_action,
                    candidates=[], slots={}, missing=[], question=None, source="coarse",
                    trace=trace, prior_state=flat_state, clarify_text=req.text)
            trace.append(TraceStep("step2", f"bounded shortlist={min(limit, len(pool))} limit={limit}"))
            return pool[:limit], None
        restrict = None
        if coarse_stage.decision in (DIRECT_HIT, GRAY_ZONE) and allowed_cands:
            restrict = self._boost_rule_candidates(
                req, [c.intent for c in allowed_cands], fast_stage, trace)
            if coarse_stage.decision == DIRECT_HIT and top_c is not None \
                    and top_c.intent not in restrict:
                # Same guaranteed seat the rule nominee gets: a
                # coarse direct nomination (slotted, demoted to
                # review) must not be squeezed out of the pool it
                # was demoted into.
                restrict = [top_c.intent, *restrict][:self.max_stage_candidates]
                trace.append(TraceStep(
                    "step2",
                    f"coarse nominate {top_c.intent} guaranteed top-k seat"))
        return restrict, None

    def _apply_calibrator(self, cands: list[Candidate], trace: list[TraceStep]) -> list[Candidate]:
        if self.calibrator is None or not cands:
            return cands
        fn = getattr(self.calibrator, "apply", None) or getattr(self.calibrator, "calibrate", None)
        if fn is None:
            return cands
        # Plugin boundary fail-closed: calibrator
        # output must keep the same intent set with finite scores
        # and may only weaken authority (veto -> direct or veto ->
        # unspecified-then-granted are both upgrades). Anything
        # else voids the calibrator output and downgrades authority
        # to nominate_only; never crash, never direct.
        try:
            # Snapshot first, hand the plugin copies: in-place
            # mutation must not rewrite the veto/authority
            # the same-set gate compares against.
            snapshot = copy_candidates(cands)
            out = validate_calibrated_candidates(
                snapshot, fn(copy_candidates(snapshot)))
        except Exception:
            out = None
        if out is None:
            trace.append(TraceStep(
                "calibration",
                "calibrator output invalid (score/set/authority) "
                "-> voided, authority capped nominate_only"))
            return [Candidate(c.intent, c.confidence, c.source, c.evidence,
                              dict(c.slots),
                              authority=downgrade_authority(
                                  c.authority, AUTHORITY_NOMINATE_ONLY),
                              authority_reason="calibrator_invalid")
                    for c in cands]
        trace.append(TraceStep("calibration", f"top={out[0].intent if out else None} conf={out[0].confidence if out else 0:.3f}"))
        return out

    def _decision_candidates(
        self, req: RecognitionRequest, candidates: list[Candidate], trace: list[TraceStep],
    ) -> list[Candidate]:
        scoped = [
            c for c in normalize_candidates(candidates)
            if c.intent in (UNKNOWN, NONE_OF_ABOVE)
            or (req.allows(c.intent) and self.taxonomy.get(c.intent) is not None)
        ]
        return normalize_candidates(self._apply_calibrator(scoped, trace)) if self.calibrator else scoped

    @staticmethod
    def _slot_kind(slot) -> tuple[bool, str]:
        """(is_semantic, basis) for rule-vs-backend arbitration.

        A declared ``extraction_kind`` is the contract and wins
        outright. Undeclared slots fall back to inference --
        typed values, enum choices and anchored/format-shaped
        patterns (order ids) are strong; literal-alternation
        patterns ("(深圳|广州)") are semantic nominations -- and
        the basis string records which path decided, so shadow
        data can measure how often inference is load-bearing."""
        declared = getattr(slot, "extraction_kind", None)
        if declared in ("semantic", "strong"):
            return declared == "semantic", f"declared:{declared}"
        if slot.choices or slot.type not in ("string", "enum"):
            return False, "inferred:strong"
        pattern = slot.pattern or ""
        if pattern.startswith("^") and pattern.endswith("$"):
            return False, "inferred:strong"
        if any(marker in pattern for marker in (
                r"\d", "[A-Za-z]", "[0-9]", "[a-z]", "[A-Z]")):
            return False, "inferred:strong"
        return True, "inferred:semantic"

    @classmethod
    def _is_semantic_slot(cls, slot) -> bool:
        return cls._slot_kind(slot)[0]

    def _merge_grounded_slots(
        self, spec, text, slots, raw_slots, sources, grounded, grounded_raw, trace,
    ) -> None:
        """Keep a corrected or strong local value unless the evidence favors
        the backend. Keep the value, raw fragment and source in sync."""
        declared = {s.name: s for s in spec.slots}
        correction = has_correction(text)
        for name, value in grounded.items():
            if name in slots:
                if slots[name] == value:
                    continue
                semantic, basis = self._slot_kind(declared[name])
                if sources[name]["source"] == "user_correction":
                    trace.append(TraceStep(
                        "slots", f"{name}: correction value wins over backend ({basis})"))
                    continue
                if not (correction or semantic):
                    trace.append(TraceStep(
                        "slots", f"{name}: rule value wins over backend ({basis})"))
                    continue
                trace.append(TraceStep(
                    "slots", f"{name}: backend value wins over rule "
                    f"({'correction' if correction else basis})"))
            slots[name] = value
            fragment = grounded_raw.get(name, value)
            sources[name] = {"source": "llm", "raw_span": str(fragment)}
            raw_slots.pop(name, None)
            if fragment != value:
                raw_slots[name] = str(fragment)

    @staticmethod
    def _finalize_slots(
        req: RecognitionRequest, spec: IntentSpec, slots: dict[str, Any],
        sources: dict[str, Any], now: datetime, trace: list[TraceStep],
    ) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
        """Apply the same inheritance, relative values and validation on both paths."""
        slots, inherited_names = apply_inheritable(spec, slots, req.state, now_ts=now.timestamp())
        for k in inherited_names:
            sources[k] = {"source": "inherited", "raw_span": str(slots[k])}
        slots, sources = resolve_relative_slots(spec, req.text, slots, sources, req.state)
        slots = validate_slots(spec, slots)
        missing = missing_required(spec, slots)
        for sl in spec.slots:
            if sl.type != "string" and sl.name in slots and isinstance(slots[sl.name], str):
                if not normalize_value(sl.type, slots[sl.name], now)[1]:
                    trace.append(TraceStep("slots", f"{sl.name}: normalization failed for {slots[sl.name]!r}"))
        return slots, sources, missing

    def _step3_and_5_fixed_tool(
        self,
        req: RecognitionRequest,
        candidates: list[Candidate],
        source: str,
        trace: list[TraceStep],
        trusted_direct: bool = False,
    ) -> RecognitionResult:
        cands = self._decision_candidates(req, candidates, trace)
        top = next((c for c in cands if c.intent not in (UNKNOWN, NONE_OF_ABOVE)), None)
        if top is None:
            return self._step5_gate(req, cands, None, 0.0, {}, {}, {}, [], source, trace)
        spec = self.taxonomy.get(top.intent)
        if spec is None:
            return self._step5_gate(req, cands, None, 0.0, {}, {}, {}, [], source, trace)
        confidence = top.confidence
        now = self.now_fn()
        detailed = extract_slots_detailed(spec, req.text, now)
        slots = {k: v for k, (v, _r, _s) in detailed.items()}
        raw_slots = slot_raw_strings(detailed)
        sources = {k: slot_source(req.text, r, s) for k, (_v, r, s) in detailed.items()}
        slots, sources, missing = self._finalize_slots(
            req, spec, slots, sources, now, trace)
        return self._step5_gate(req, cands, spec, confidence, slots, raw_slots, sources, missing, source, trace, trusted_direct=trusted_direct)

    def _step5_gate(
        self,
        req: RecognitionRequest,
        candidates: list[Candidate],
        spec: Optional[IntentSpec],
        confidence: float,
        slots: dict[str, Any],
        slots_raw: dict[str, str],
        slot_sources: dict[str, Any],
        missing: list[str],
        source: str,
        trace: list[TraceStep],
        cap_execute: bool = False,
        trusted_direct: bool = False,
        backend_selected: bool = False,
    ) -> RecognitionResult:
        # Inspect the final winner, after scope filtering and calibration.
        # A backend grant applies only to the tool actually selected by it.
        if (spec is not None and not backend_selected
                and spec.name in self._serving_snapshot().new_intents):
            trusted_direct = False
            cap_execute = True
            candidates = cap_authority(candidates, AUTHORITY_NOMINATE_ONLY, "uncalibrated")
            trace.append(TraceStep("calibration", f"{spec.name} pending review"))
        if spec is not None and not req.allows(spec.name):
            spec = None
        # No-backend degrade must be a real degrade: without an
        # LLM to decide + extract, a semantic slot value bound
        # by rules alone is a nomination, never a direct
        # execution. Strong-format slots are exempt -- a
        # deterministic parser (date/amount/id/enum) does not
        # guess which mention the user meant the way free-text
        # binding does. Inherited/default values were not
        # rule-bound this turn and are exempt; a high-risk
        # CONFIRM already puts the value in front of the user.
        no_backend_semantic = []
        if self.recognizer is None and spec is not None:
            no_backend_semantic = [
                sl.name for sl in spec.slots
                if sl.name in slots and self._is_semantic_slot(sl)
                and (slot_sources.get(sl.name) or {}).get("source")
                in ("rule", "user_correction", "relative",
                    "explicit_total")]
        labels = {s.name: s.label for s in self.taxonomy.all()}
        if trusted_direct and spec is not None and candidates and \
                candidates[0].authority != AUTHORITY_DIRECT:
            # Explicit nominate/needs_review/veto beats any direct
            # claim: fall through to the policy cap.
            trusted_direct = False
        if trusted_direct and spec is not None:
            # Plugin direct_hit: raw scores are plugin-owned and
            # incomparable with policy bars (SetFit direct 0.26 <
            # clarify 0.45), so trust the plugin's three-state
            # call; only the missing-slot and confirm gates apply.
            if missing:
                action, question = Action.CLARIFY, slot_question(spec, missing)
            elif self.policy.needs_confirm(spec, confidence):
                action = Action.CONFIRM
                question = confirm_question(spec, slots)
            elif no_backend_semantic:
                action = Action.CLARIFY
                question = f"你是想「{spec.label}」吗?"
                trace.append(TraceStep(
                    "step5",
                    "degraded no-backend: semantic rule fills "
                    f"{no_backend_semantic} -> clarify (nominate)"))
            else:
                action, question = Action.EXECUTE, None
            options = None
            trace.append(TraceStep("step5", f"action={action.value} intent={spec.name} trusted_direct=true"))
            return build_result(
                spec=spec, confidence=confidence, action=action,
                candidates=candidates, slots=slots, missing=missing,
                question=question, source=source, trace=trace,
                prior_state=req.state,
                clarify_text=req.text, clarify_options=options, slots_raw=slots_raw, slot_sources=slot_sources,
                now_ts=self.now_fn().timestamp(),
            )
        action, question, _ = self.policy.decide(candidates, spec, missing, labels=labels, slots=slots)
        if cap_execute and action == Action.EXECUTE and spec is not None:
            # Backend failure must only downgrade authority: the
            # fallback candidate may ask, never execute.
            action = Action.CLARIFY
            question = f"你是想「{spec.label}」吗?"
            trace.append(TraceStep("step5", "execute capped to clarify: review required"))
        if action == Action.EXECUTE and spec is not None \
                and no_backend_semantic \
                and not self.policy.needs_confirm(spec, confidence):
            action = Action.CLARIFY
            question = f"你是想「{spec.label}」吗?"
            trace.append(TraceStep(
                "step5",
                "degraded no-backend: semantic rule fills "
                f"{no_backend_semantic} -> clarify (nominate)"))
        options = None
        if action == Action.CLARIFY and self.policy.is_ambiguous(candidates):
            options = [c.intent for c in candidates if c.intent not in (UNKNOWN, NONE_OF_ABOVE) and c.authority != AUTHORITY_VETO][:2]
        elif spec is not None and not missing and action == Action.EXECUTE and self.policy.needs_confirm(spec, confidence):
            action = Action.CONFIRM
            question = confirm_question(spec, slots)
        elif action == Action.CLARIFY and spec is not None and missing:
            question = slot_question(spec, missing)

        trace.append(TraceStep("step5", f"action={action.value} intent={spec.name if spec else None}"))
        return build_result(
            spec=spec, confidence=confidence, action=action,
            candidates=candidates, slots=slots, missing=missing,
            question=question, source=source, trace=trace,
            prior_state=req.state,
            clarify_text=req.text, clarify_options=options, slots_raw=slots_raw, slot_sources=slot_sources,
            now_ts=self.now_fn().timestamp(),
        )

    def _finalize_backend_stage(
        self,
        req: RecognitionRequest,
        stage: StageResult,
        source: str,
        trace: list[TraceStep],
        restrict: Optional[list[str]] = None,
        cap_execute: bool = False,
        grant_reason: Optional[str] = None,
    ) -> RecognitionResult:
        stage_cands = stage.candidates
        if restrict is not None:
            # Hard filter: restrict_to is the funnel contract,
            # not prompt advice -- a backend returning an intent
            # outside the Top-K subset (e.g. lifted from history)
            # must not execute it. unknown/none_of_above pass.
            keep = set(restrict)
            stage_cands = [
                c for c in stage_cands
                if c.intent in (UNKNOWN, NONE_OF_ABOVE) or c.intent in keep
            ]
            if len(stage_cands) != len(stage.candidates):
                trace.append(TraceStep(
                    "step4",
                    f"restrict filtered {len(stage.candidates) - len(stage_cands)} out-of-subset candidate(s)"))
        if cap_execute:
            stage_cands = cap_authority(
                stage_cands, AUTHORITY_NOMINATE_ONLY, "backend_failure_cap")
        cands = self._decision_candidates(req, stage_cands, trace)
        if grant_reason and not cap_execute:
            # Grant only after restrict/allowed filtering and
            # calibration: the first ELIGIBLE candidate re-runs
            # full policy (margin/threshold/authority) in step 5;
            # runners-up never inherit a filtered top's grant.
            cands = grant_unspecified(cands, grant_reason)
        top = next((c for c in cands if c.intent not in (UNKNOWN, NONE_OF_ABOVE)), None)
        if top is None:
            return self._step5_gate(req, cands, None, 0.0, {}, {}, {}, [], source, trace)
        spec = self.taxonomy.get(top.intent)
        if spec is None:
            return self._step5_gate(req, cands, None, 0.0, {}, {}, {}, [], source, trace)

        now = self.now_fn()
        original_top = stage.top()
        same_tool = original_top is not None and original_top.intent == spec.name
        backend_selected = grant_reason == "host_recognizer" and same_tool
        owns_semantics = backend_selected and (
            stage.extracts_slots or getattr(self.recognizer, "extracts_slots", False) is True)
        # A classifier-only plugin may rely on local extraction. A slot-aware
        # backend owns semantic roles, even when it omitted one. Explicit
        # replacement spans still take precedence over a stale model value.
        semantic = (frozenset(s.name for s in spec.slots if self._is_semantic_slot(s))
                    if owns_semantics else frozenset())
        correction = bool(semantic) and has_correction(req.text)
        excluded = frozenset() if correction else semantic
        detailed = (extract_slots_detailed(spec, req.text, now, exclude=excluded)
                    if len(excluded) < len(spec.slots) else {})
        sources = {k: slot_source(req.text, r, span) for k, (_, r, span) in detailed.items()}
        if correction:
            for name in semantic.intersection(detailed):
                if sources[name]["source"] != "user_correction":
                    detailed.pop(name)
                    sources.pop(name)
        slots = {k: v for k, (v, _r, _s) in detailed.items()}
        raw_slots = slot_raw_strings(detailed)
        if stage.slots and same_tool:
            grounded, fragments, _ = ground_backend_slots(
                spec, stage.slots, stage.slots_raw, req.text, now,
                confirm_money=spec.risk == "high" and self.policy.needs_confirm(spec, 1.0))
            self._merge_grounded_slots(
                spec, req.text, slots, raw_slots, sources, grounded, fragments, trace)
        if self.escalate_multi and backend_selected and stage.refs:
            resolve_refs(spec, req.text, stage.refs, previous_fields(req, self.taxonomy, now),
                         slots, sources, now)
        slots, sources, missing = self._finalize_slots(
            req, spec, slots, sources, now, trace)
        return self._step5_gate(
            req, cands, spec, top.confidence, slots, raw_slots, sources,
            missing, source, trace, cap_execute=cap_execute, backend_selected=backend_selected)

    def _expand_tail(
        self, req: RecognitionRequest,
        coarse_stage: Optional[StageResult], trace: list[TraceStep],
    ) -> list[str]:
        """Plugin expand contract: answers["expand"] =
        {"tail": [{"intent", "score"}, ...], "min_score": bar}.
        Expansion spends its one extra call only when Rank K+1
        (tail[0]) clears the plugin-owned min_score bar."""
        if self.max_llm_calls is not None and self.max_llm_calls < 2:
            return []
        if self.max_llm_calls is None and self._rank_limit() is not None:
            # Bounded retrieval is single-pass unless the host budgets a retry.
            return []
        if coarse_stage is None or not isinstance(coarse_stage.answers, dict):
            return []
        expand = coarse_stage.answers.get("expand")
        if not isinstance(expand, dict):
            return []
        tail = expand.get("tail") or []
        if not tail:
            return []
        first = tail[0]
        first_score = first.get("score") if isinstance(first, dict) else None
        min_score = expand.get("min_score")
        if isinstance(first_score, (int, float)) and isinstance(min_score, (int, float)) \
                and float(first_score) < float(min_score):
            trace.append(TraceStep(
                "expand",
                f"expanded=false expand_skip_reason=below_min_score score={float(first_score):.3f} min={float(min_score):.3f}"))
            return []
        names: list[str] = []
        for item in tail:
            name = item.get("intent") if isinstance(item, dict) else item
            if isinstance(name, str) and name not in (UNKNOWN, NONE_OF_ABOVE) \
                    and name not in names and req.allows(name) \
                    and self.taxonomy.get(name) is not None:
                names.append(name)
        return names[:self._rank_limit() or self.max_stage_candidates]

    @staticmethod
    def _stage_source(stage: StageResult, default: str) -> str:
        top = stage.top()
        return (top.source if top and top.source else None) or default

    def _scoped_taxonomy(self, req: RecognitionRequest, restrict: Optional[list[str]]) -> Taxonomy:
        if restrict is None and req.allowed_intents is None:
            return self.taxonomy
        thawed = thaw_taxonomy(self.taxonomy)
        specs = [
            s for s in thawed.all()
            if req.allows(s.name) and (restrict is None or s.name in restrict)
        ]
        return Taxonomy(specs, name=self.taxonomy.name)

    def _supports_restrict_to(self, fn: Any) -> bool:
        try:
            return "restrict_to" in inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False

    def _backend_request(self, req: RecognitionRequest) -> RecognitionRequest:
        if not self.escalate_multi:
            return req
        previous = previous_fields(req, self.taxonomy, self.now_fn()).get("previous")
        return RecognitionRequest(
            text=req.text, history=req.history, state=req.state,
            metadata={**req.metadata, "_escalate_multi": True,
                      "_reference_slots": list(previous[1]) if previous else []},
            allowed_intents=req.allowed_intents)

    def _call_recognizer(self, req: RecognitionRequest, restrict: Optional[list[str]]) -> StageResult:
        eff_req = self._backend_request(req)
        if self.recognizer is None:
            return StageResult()
        recognize: Callable[..., StageResult] = self.recognizer.recognize
        if restrict is not None and self._supports_restrict_to(recognize):
            return recognize(eff_req, self.taxonomy, restrict_to=restrict)
        return recognize(eff_req, self._scoped_taxonomy(eff_req, restrict))

    async def _call_recognizer_async(self, req: RecognitionRequest, restrict: Optional[list[str]]) -> StageResult:
        eff_req = self._backend_request(req)
        recognize_async = getattr(self.recognizer, "recognize_async", None)
        if callable(recognize_async):
            if restrict is not None and self._supports_restrict_to(recognize_async):
                return await recognize_async(eff_req, self.taxonomy, restrict_to=restrict)
            return await recognize_async(eff_req, self._scoped_taxonomy(eff_req, restrict))
        result = await offload_sync(self._call_recognizer, req, restrict)
        return result if isinstance(result, StageResult) else StageResult()

    def _build_escalate_result(
        self,
        req: RecognitionRequest,
        llm_stage: StageResult,
        coarse_stage: Optional[StageResult],
        source: str,
        trace: list[TraceStep],
        restrict: Optional[list[str]] = None,
    ) -> RecognitionResult:
        # Only validated sub-intents may carry slots. The ranked tool list
        # remains a slot-free nomination list, including for legacy plugins.
        ranked = [*llm_stage.candidates, *(coarse_stage.candidates if coarse_stage else [])]
        veto = {c.intent for c in ranked if c.authority == AUTHORITY_VETO}
        allowed = {name for name in self.taxonomy.names() if req.allows(name)
                   and name not in veto and (restrict is None or name in restrict)}
        parts = extract_parts(req, llm_stage.intents, allowed, self.taxonomy,
                              self.policy, self.now_fn())
        merged = [c for c in ranked if c.intent in allowed]
        present = {c.intent for c in merged}
        for part in parts:
            if part.intent and part.intent not in present:
                merged.append(Candidate(part.intent, part.confidence, source))
                present.add(part.intent)
        # Keep every supported proposal visible to the planner even when
        # high-scoring alternatives would fill the candidate cap.
        selected = {p.intent for p in parts}
        ranked = normalize_candidates(merged)
        if len(ranked) > self.max_stage_candidates:
            keep = sorted(ranked, key=lambda c: c.intent not in selected)[:self.max_stage_candidates]
            ranked = normalize_candidates(keep)
        cands = [
            Candidate(c.intent, c.confidence, c.source, c.evidence,
                      authority=AUTHORITY_NOMINATE_ONLY,
                      authority_reason="escalate_handoff")
            for c in ranked
        ]
        trace.append(TraceStep("step5", f"action=escalate reason=multi_intent candidates={len(cands)}"))
        return RecognitionResult(
            intent=None,
            confidence=cands[0].confidence if cands else 0.0,
            action=Action.ESCALATE,
            candidates=cands, intents=parts,
            next_state={},
            source=source,
            trace=trace,
            metadata={"escalate_reason": "multi_intent"},
        )

    def _boost_rule_candidates(
        self,
        req: RecognitionRequest,
        restrict: list[str],
        fast_stage: Optional[StageResult],
        trace: list[TraceStep],
    ) -> list[str]:
        if fast_stage is None:
            return restrict
        # Bounded boost: rule保送 may add candidates, but the LLM
        # pool stays a constant-size funnel (<= max_stage_candidates) regardless of
        # taxonomy size; vetoed candidates never boost in.
        room = max(0, self.max_stage_candidates - len(restrict))
        ranked = sorted(
            (c for c in fast_stage.candidates
             if c.intent not in (UNKNOWN, NONE_OF_ABOVE)
             and req.allows(c.intent)
             and c.intent not in restrict
             and c.authority != AUTHORITY_VETO
             and math.isfinite(c.confidence)),
            key=lambda c: c.confidence, reverse=True)
        boosted = [c.intent for c in ranked[:room]]
        if boosted:
            restrict = [*restrict, *boosted]
            trace.append(TraceStep("step2", f"boosted_by=rule {boosted}"))
        if len(ranked) > len(boosted):
            trace.append(TraceStep(
                "step2",
                f"boost_capped dropped={len(ranked) - len(boosted)}"))
        return restrict


    def _fast_terminal(self, req, fast_stage, trace):
        """Shared sync/async: decisive fast stage -> (terminal,
        rule_nominee). Per-scenario split: a no-slot tool
        executes directly (zero LLM); a slotted tool is only
        nominated -- the pipeline continues to coarse narrowing
        and the LLM decides + extracts. With no backend
        configured the fixed-tool degrade path runs instead
        (semantic rule fills are capped to clarify in Step 5)."""
        if fast_stage is not None and self._fast_accepts(fast_stage):
            top = fast_stage.top()
            spec = self.taxonomy.get(top.intent) if top else None
            if spec is not None and req.allows(spec.name):
                if self.escalate_multi and self.recognizer is not None:
                    trace.append(TraceStep("rule", "multi enabled: rule hit nominated for review"))
                    return None, spec.name
                if spec.name in self._serving_snapshot().new_intents:
                    trace.append(TraceStep(
                        "rule",
                        f"rule nominate {spec.name} "
                        "(new intent uncalibrated -> llm decides)"))
                    return None, spec.name
                if (self.recognizer is not None and (_needs_params(spec)
                        or _optional_filled(spec, req.text, self.now_fn()))):
                    trace.append(TraceStep(
                        "rule",
                        f"rule nominate {spec.name} "
                        f"evidence={top.evidence!r} "
                        f"conf={top.confidence:.3f} "
                        f"margin={fast_stage.margin():.3f} "
                        "(slotted -> llm decides)"))
                    return None, spec.name
                if _needs_params(spec):
                    trace.append(TraceStep(
                        "rule",
                        f"degraded no-backend: rule direct "
                        f"{spec.name} evidence={top.evidence!r} "
                        f"conf={top.confidence:.3f} "
                        f"margin={fast_stage.margin():.3f}"))
                return self._step3_and_5_fixed_tool(
                    req, stamp_direct(
                        fast_stage.candidates, "rule_accepts",
                        expected=top.intent),
                    "rule", trace), None
        return None, None

    def _pre_backend(self, req, flat_state, fast_stage, coarse_stage,
                     trace, rule_nominee=None):
        """Shared sync/async Step-2 outcome: (restrict, terminal).
        Terminal covers unknown short-circuit, coarse direct hit,
        and the no-backend rule/coarse finalize."""
        restrict, terminal = self._coarse_outcome(
            req, flat_state, coarse_stage, fast_stage, trace,
            rule_nominee=rule_nominee)
        if terminal is not None:
            return restrict, terminal
        if self.recognizer is None:
            trace.append(TraceStep(
                "step2",
                "degraded no-backend: rule/coarse finalize "
                "(semantic rule fills capped to clarify)"))
            best_stage = (coarse_stage
                          if (coarse_stage and coarse_stage.candidates)
                          else (fast_stage or StageResult()))
            return restrict, self._finalize_backend_stage(
                req, best_stage, "rule", trace,
                grant_reason=("rule_no_backend"
                              if best_stage is fast_stage else None))
        if restrict is not None and self._rank_limit() is not None:
            return restrict, None
        if rule_nominee is not None:
            # The rule nomination is guaranteed a seat in the
            # LLM pool: narrowing must not squeeze out the one
            # tool deterministic evidence already vouched for.
            if restrict is None:
                trace.append(TraceStep(
                    "step2",
                    f"rule nominate {rule_nominee} "
                    "in llm pool (full scope)"))
            elif rule_nominee in restrict:
                trace.append(TraceStep(
                    "step2",
                    f"rule nominate {rule_nominee} in top-k"))
            else:
                restrict = [rule_nominee, *restrict]
                dropped = restrict[self.max_stage_candidates:]
                restrict = restrict[:self.max_stage_candidates]
                trace.append(TraceStep(
                    "step2",
                    f"rule nominate {rule_nominee} "
                    "guaranteed top-k seat"
                    + (f" dropped={dropped}" if dropped else "")))
        return restrict, None

    def _backend_error_result(self, req, coarse_stage, fast_stage,
                              trace):
        """Shared sync/async backend failure degradation."""
        best_stage = (coarse_stage
                      if (coarse_stage and coarse_stage.candidates)
                      else (fast_stage or StageResult()))
        return self._finalize_backend_stage(
            req, best_stage, self._stage_source(best_stage, "rule"),
            trace, cap_execute=True)

    def _llm_stage_gate(self, req, llm_stage, coarse_stage, fast_stage,
                        trace, ms):
        """Shared sync/async post-backend gate: returns a terminal
        result when the backend stage is empty (degrade to
        coarse/fast candidates, capped), else None after tracing
        the top candidate."""
        if llm_stage.trace:
            trace.extend(llm_stage.trace)
        if self.escalate_multi and llm_stage.multi:
            trace.append(TraceStep("llm", f"multi proposals={len(llm_stage.intents)}", ms))
            return None
        if not llm_stage.candidates and (
                (coarse_stage and coarse_stage.candidates)
                or (fast_stage and fast_stage.candidates)):
            return self._backend_error_result(
                req, coarse_stage, fast_stage, trace)
        top_l = llm_stage.top()
        trace.append(TraceStep(
            "llm",
            f"top={top_l.intent if top_l else None} "
            f"conf={top_l.confidence if top_l else 0:.3f}", ms))
        return None

    def _finalize_llm_stage(self, req, llm_stage, coarse_stage, trace,
                            restrict):
        """Shared sync/async tail: escalate handoff or finalize."""
        final_top = llm_stage.top()
        backend_src = (
            (final_top.source if final_top and final_top.source else None)
            or getattr(self.recognizer, "name", "llm"))
        if self.escalate_multi and llm_stage.multi:
            return self._build_escalate_result(
                req, llm_stage, coarse_stage, backend_src, trace,
                restrict=restrict)
        return self._finalize_backend_stage(
            req, llm_stage, backend_src, trace, restrict=restrict,
            grant_reason="host_recognizer")

    def _run_pipeline(self, req: RecognitionRequest, flat_state: dict[str, Any]) -> RecognitionResult:
        # Step 0: context short-circuit
        ctx_res = self._step0_context(req, flat_state)
        if ctx_res is not None:
            return ctx_res

        trace: list[TraceStep] = []
        # Step 1: exact rules
        fast_stage = self._step1_fast_path(req, trace)
        terminal, rule_nominee = self._fast_terminal(
            req, fast_stage, trace)
        if terminal is not None:
            return terminal

        # Step 2: coarse retrieval
        coarse_stage = self._step2_coarse(req, trace)
        restrict, terminal = self._pre_backend(
            req, flat_state, fast_stage, coarse_stage, trace,
            rule_nominee=rule_nominee)
        if terminal is not None:
            return terminal

        t0 = time.perf_counter()
        try:
            llm_stage = validate_stage_result(
                self._call_recognizer(req, restrict),
                self.max_stage_candidates)
            if llm_stage is None:
                raise TypeError("backend returned junk stage")
        except Exception as exc:
            trace.append(TraceStep("llm", f"error ({type(exc).__name__}) -> fallback", (time.perf_counter() - t0) * 1000))
            return self._backend_error_result(
                req, coarse_stage, fast_stage, trace)
        ms = (time.perf_counter() - t0) * 1000
        terminal = self._llm_stage_gate(
            req, llm_stage, coarse_stage, fast_stage, trace, ms)
        if terminal is not None:
            return terminal
        top_l = llm_stage.top()

        # Optional 1-shot none_of_above tail expansion
        if (not (self.escalate_multi and llm_stage.multi)
                and top_l is not None and top_l.intent == NONE_OF_ABOVE
                and coarse_stage is not None and isinstance(coarse_stage.answers, dict)):
            tail = self._expand_tail(req, coarse_stage, trace)
            if tail:
                trace.append(TraceStep("expand", f"expanded=true tail={len(tail)}"))
                try:
                    llm_stage = validate_stage_result(
                        self._call_recognizer(req, list(tail)),
                        self.max_stage_candidates)
                    if llm_stage is None:
                        raise TypeError("backend returned junk stage")
                    restrict = list(tail)
                except Exception as exc:
                    trace.append(TraceStep("expand", f"error ({type(exc).__name__}) -> fallback"))
                    return self._finalize_backend_stage(req, StageResult(), "llm", trace)
                trace.extend(llm_stage.trace)
                # The first pass rejected the shortlist. Empty expansion results
                # (including handled backend errors) must not revive it.
                if not llm_stage.candidates and not (self.escalate_multi and llm_stage.multi):
                    trace.append(TraceStep("expand", "empty result -> fallback"))
                    return self._finalize_backend_stage(req, StageResult(), "llm", trace)

        return self._finalize_llm_stage(
            req, llm_stage, coarse_stage, trace, restrict)

    async def _run_pipeline_async(
        self,
        req: RecognitionRequest,
        flat_state: dict[str, Any],
        deadline: Optional[float],
    ) -> RecognitionResult:
        ctx_res = await self._step0_context_async(req, flat_state, deadline)
        if ctx_res is not None:
            return ctx_res

        trace: list[TraceStep] = []
        fast_stage = await self._step1_fast_path_async(req, trace, deadline)
        # Terminal sync segments run plugin code (accepts /
        # calibrator / fill_slots): offload under the deadline,
        # a late EXECUTE is discarded, never landed.
        timed_out, fast_out = await self._offload_terminal(
            lambda tr: self._fast_terminal(req, fast_stage, tr),
            trace, deadline)
        if timed_out:
            return self._timeout_fallback(req, trace, flat_state)
        terminal, rule_nominee = fast_out
        if terminal is not None:
            return terminal

        coarse_stage = await self._step2_coarse_async(req, trace, deadline)
        timed_out, pre = await self._offload_terminal(
            lambda tr: self._pre_backend(
                req, flat_state, fast_stage, coarse_stage, tr,
                rule_nominee=rule_nominee),
            trace, deadline)
        if timed_out:
            return self._timeout_fallback(req, trace, flat_state)
        restrict, terminal = pre
        if terminal is not None:
            return terminal

        t0 = time.perf_counter()
        try:
            llm_stage = validate_stage_result(
                await self._await_deadline(
                    self._call_recognizer_async(req, restrict), deadline),
                self.max_stage_candidates)
            if llm_stage is None:
                raise TypeError("backend returned junk stage")
        except Exception as exc:
            reason = "timeout" if isinstance(exc, asyncio.TimeoutError) else f"error ({type(exc).__name__})"
            trace.append(TraceStep("llm", f"{reason} -> fallback", (time.perf_counter() - t0) * 1000))
            # Late backend result discarded; degrade to rule/
            # coarse candidates capped at clarify (never execute).
            timed_out, terminal = await self._offload_terminal(
                lambda tr: self._backend_error_result(
                    req, coarse_stage, fast_stage, tr),
                trace, deadline, grace=True)
            if timed_out:
                return self._timeout_fallback(req, trace, flat_state)
            return terminal

        ms = (time.perf_counter() - t0) * 1000
        timed_out, terminal = await self._offload_terminal(
            lambda tr: self._llm_stage_gate(
                req, llm_stage, coarse_stage, fast_stage, tr, ms),
            trace, deadline)
        if timed_out:
            return self._timeout_fallback(req, trace, flat_state)
        if terminal is not None:
            return terminal
        top_l = llm_stage.top()

        # Optional 1-shot none_of_above tail expansion
        if (not (self.escalate_multi and llm_stage.multi)
                and top_l is not None and top_l.intent == NONE_OF_ABOVE
                and coarse_stage is not None and isinstance(coarse_stage.answers, dict)):
            tail = self._expand_tail(req, coarse_stage, trace)
            if tail:
                trace.append(TraceStep("expand", f"expanded=true tail={len(tail)}"))
                try:
                    llm_stage = validate_stage_result(
                        await self._await_deadline(
                            self._call_recognizer_async(
                                req, list(tail)), deadline),
                        self.max_stage_candidates)
                    if llm_stage is None:
                        raise TypeError("backend returned junk stage")
                    restrict = list(tail)
                except Exception as exc:
                    reason = "timeout" if isinstance(exc, asyncio.TimeoutError) else f"error ({type(exc).__name__})"
                    trace.append(TraceStep("expand", f"{reason} -> fallback"))
                    timed_out, terminal = await self._offload_terminal(
                        lambda tr: self._finalize_backend_stage(
                            req, StageResult(), "llm", tr),
                        trace, deadline, grace=True)
                    if timed_out:
                        return self._timeout_fallback(
                            req, trace, flat_state)
                    return terminal
                trace.extend(llm_stage.trace)
                # The first pass rejected the shortlist. Empty expansion results
                # (including handled backend errors) must not revive it.
                if not llm_stage.candidates and not (self.escalate_multi and llm_stage.multi):
                    trace.append(TraceStep("expand", "empty result -> fallback"))
                    timed_out, terminal = await self._offload_terminal(
                        lambda tr: self._finalize_backend_stage(
                            req, StageResult(), "llm", tr),
                        trace, deadline, grace=True)
                    if timed_out:
                        return self._timeout_fallback(
                            req, trace, flat_state)
                    return terminal

        timed_out, terminal = await self._offload_terminal(
            lambda tr: self._finalize_llm_stage(
                req, llm_stage, coarse_stage, tr, restrict),
            trace, deadline)
        if timed_out:
            return self._timeout_fallback(req, trace, flat_state)
        return terminal
