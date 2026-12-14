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
per-call state travels in arguments/return values. Two conditions:
the taxonomy must not be mutated concurrently, and the recognizer /
chat_fn must itself be thread-safe.

Async: recognize_async() is the same contract for asyncio callers.
Compound/queue/probe orchestration is one generator implementation
driven sync or async; only the step-3 backend call is awaited, so a
~1s model call never blocks the loop. ``timeout`` bounds each
main-backend call: on timeout the turn degrades to fast-path
candidates with a trace note; cancellation always propagates.
"""
from __future__ import annotations

import asyncio
import time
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
from .multi import MAX_SEGMENTS, is_conditional, split_strong, split_weak, weak_split_ok
from .policy import DecisionPolicy
from .probe import ResidualProbe
from .queue import QueueManager
from .recognizers.base import (
    Calibrator,
    FastPathRecognizer,
    Recognizer,
    StageResult,
    normalize_candidates,
)
from .recognizers.rule import RuleRecognizer
from .normalize import extract_typed
from .slots import (
    extract_slots_detailed,
    ground_backend_slots,
    missing_required,
    normalize_slots,
    validate_slots,
)
from .state import SessionState, StateCodec
from .taxonomy import UNKNOWN, Taxonomy

# Sentinel distinguishing "fast_path not given" (install the default
# rule recognizer) from fast_path=None (stage disabled).
_UNSET = object()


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
        # Residual probe for connector-less compounds: never
        # silently drop a second request behind a fast-path execute.
        residual_probe: bool = True,
        # Recognition logging for the feedback loop (feedback.py).
        # Default off = zero overhead. Entries contain raw user
        # text/slots: enabling is a retention decision. mask_fn
        # rewrites strings before they reach the sink.
        log_sink: Optional[LogSink] = None,
        mask_fn: Optional[MaskFn] = None,
    ):
        self.taxonomy = taxonomy
        self.probe_with_backend = probe_with_backend
        self.max_text_chars = max(1, int(max_text_chars))
        self.backend_timeout = backend_timeout
        self.multi_intent = multi_intent
        self.residual_probe = residual_probe
        self._log_sink = log_sink
        self._mask_fn = mask_fn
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
        self._context = ContextHandler(
            taxonomy,
            probe=self._probe,
            max_clarify_attempts=max_clarify_attempts,
            topic_switch_threshold=topic_switch_threshold,
            policy=self.policy,
            now_fn=self.now_fn,
            probe_is_backend=bool(probe_with_backend
                                  and recognizer is not None),
        )
        self._queue = QueueManager(taxonomy, self.now_fn, policy=self.policy)
        self._residual = ResidualProbe(taxonomy, self.policy, self.now_fn)

    @property
    def state_secret_set(self) -> bool:
        return self._codec.secret_set

    def set_state_secret(self, secret: Optional[Union[str, bytes]]) -> None:
        """Set/replace the state-signing secret (adapters use this to
        pick up INTENTKIT_STATE_SECRET from the environment)."""
        self._codec.set_secret(secret)

    # ------------------------------------------------------------------ API
    def recognize(
        self,
        text: str,
        history: Optional[list[dict]] = None,
        state: Optional[dict[str, Any]] = None,
        metadata: Optional[dict[str, Any]] = None,
        multi_intent: Optional[bool] = None,
        residual_probe: Optional[bool] = None,
    ) -> RecognitionResult:
        if self._log_sink is None:
            return self._recognize(text, history, state, metadata,
                                   multi_intent, residual_probe)
        start = time.perf_counter()
        result = self._recognize(text, history, state, metadata,
                                 multi_intent, residual_probe)
        self._emit_log(text, state, metadata, result,
                       (time.perf_counter() - start) * 1000)
        return result

    def _recognize(self, text, history, state, metadata,
                   multi_intent, residual_probe) -> RecognitionResult:
        text, history, state, metadata, notes = self._prepare_inputs(
            text, history, state, metadata)
        result = self._drive_sync(self._recognize_gen(
            text, history, state, metadata,
            self.multi_intent if multi_intent is None else multi_intent,
            self.residual_probe if residual_probe is None
            else residual_probe))
        return self._seal_result(result, notes)

    async def recognize_async(
        self,
        text: str,
        state: Optional[dict[str, Any]] = None,
        history: Optional[list[dict]] = None,
        metadata: Optional[dict[str, Any]] = None,
        timeout: Optional[float] = None,
        multi_intent: Optional[bool] = None,
        residual_probe: Optional[bool] = None,
    ) -> RecognitionResult:
        """Async twin of recognize(): identical contract and result.
        ``timeout`` bounds each main-backend call in seconds
        (None = Engine's backend_timeout; <= 0 disables); on timeout
        the turn degrades to fast-path candidates with a trace note.
        CancelledError propagates to the caller."""
        if self._log_sink is None:
            return await self._recognize_async(
                text, state, history, metadata, timeout,
                multi_intent, residual_probe)
        start = time.perf_counter()
        result = await self._recognize_async(
            text, state, history, metadata, timeout,
            multi_intent, residual_probe)
        self._emit_log(text, state, metadata, result,
                       (time.perf_counter() - start) * 1000)
        return result

    async def _recognize_async(self, text, state, history, metadata,
                               timeout, multi_intent, residual_probe
                               ) -> RecognitionResult:
        text, history, state, metadata, notes = self._prepare_inputs(
            text, history, state, metadata)
        result = await self._drive_async(
            self._recognize_gen(
                text, history, state, metadata,
                self.multi_intent if multi_intent is None
                else multi_intent,
                self.residual_probe if residual_probe is None
                else residual_probe),
            self._resolve_timeout(timeout))
        return self._seal_result(result, notes)

    # --------------------------------------------------- log feedback
    def _emit_log(self, text, state, metadata, result, latency_ms):
        """Hand one entry to the sink; stamp result.metadata["log_id"]
        so the caller can report the outcome against it. Sink/mask
        failures never break the turn."""
        try:
            entry = build_log_entry(
                text=text if isinstance(text, str) else str(text or ""),
                state=state, metadata=metadata, result=result,
                latency_ms=latency_ms, mask_fn=self._mask_fn)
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
    ) -> bool:
        """Report what happened after a recognition (executed /
        confirm rejected / cancelled / user corrected ...), keyed by
        the ``log_id`` stamped into ``result.metadata``. The caller
        owns the conversation loop, so signals like cancel or
        topic-switch are reported here, never guessed by the
        framework. Returns False (no-op) when logging is off."""
        if self._log_sink is None:
            return False
        entry = build_feedback_entry(
            log_id=str(log_id), outcome=Outcome(outcome),
            correct_intent=correct_intent, note=note)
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

    def _prepare_inputs(self, text, history, state, metadata):
        """Input guards (audit #18) + state verify/parse. Returns the
        flat internal state view and trace notes for discarded state."""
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
        notes: list[str] = []
        state, sig_ok = self._codec.verify(state)
        if not sig_ok:
            notes.append("signature invalid; incoming state discarded")
            return text, history, {}, metadata, notes
        session, problem = SessionState.parse(state)
        if problem is not None:
            notes.append(f"{problem}; incoming state discarded")
            return text, history, {}, metadata, notes
        return text, history, session.flat(), metadata, notes

    def _seal_result(
        self, result: RecognitionResult, notes: list[str]
    ) -> RecognitionResult:
        for note in reversed(notes):
            result.trace.insert(0, TraceStep("state", note))
        serialized = SessionState.from_flat(result.next_state).to_dict()
        result.next_state = self._codec.sign(serialized)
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
        request = RecognitionRequest(
            text=text, history=history, state=state, metadata=metadata,
        )
        return request, trace

    # ------------------------------------------- orchestration generator
    # Compound splitting, residual probing and queue turns are one
    # generator implementation: it yields ("single", text, history,
    # state, metadata) jobs and receives RecognitionResults. The
    # sync/async drivers below fulfil jobs through the single-intent
    # pipeline, so the two paths cannot drift (architecture audit).

    _PENDING_KEYS = ("active_intent", "pending_confirm", "pending_clarify")

    def _recognize_gen(self, text, history, state, metadata, multi,
                       probe=True):
        queue = state.get("queue") if isinstance(state, dict) else None
        if isinstance(queue, dict) and queue.get("items"):
            return (yield from self._queue.turn_gen(
                text, history, state, metadata))
        if not multi or any(k in state for k in self._PENDING_KEYS) \
                or is_conditional(text):
            return (yield ("single", text, history, state, metadata))
        strong_parts = split_strong(text)
        strong = len(strong_parts) >= 2
        parts = strong_parts if strong else [text]
        while len(parts) > MAX_SEGMENTS:
            parts[-2:] = [parts[-2] + "，" + parts[-1]]
        entries = []          # (segment_text, single_result)
        notes: list[dict] = []
        cache: dict[str, RecognitionResult] = {}

        def segment_job(segment, carry_state=False):
            # A single unsplit utterance keeps the conversation state
            # (last_intent / suspended / awaiting_clarification) so
            # change-of-mind and reference turns reach the context
            # layer; compound segments start clean.
            return ("single", segment, history,
                    state if carry_state else {}, metadata)

        for part in parts:
            weak_parts = split_weak(part)
            if len(weak_parts) >= 2:
                subs = []
                for p in weak_parts:
                    if p not in cache:
                        cache[p] = yield segment_job(p)
                    subs.append(cache[p])
                if weak_split_ok(self.taxonomy, weak_parts, subs):
                    for p, r in zip(weak_parts, subs):
                        entries.extend((yield from self._expand_gen(
                            p, r, probe, notes, cache, segment_job)))
                    continue
            if part not in cache:
                cache[part] = yield segment_job(
                    part, carry_state=len(parts) == 1)
            entries.extend((yield from self._expand_gen(
                part, cache[part], probe, notes, cache, segment_job)))
        return (yield from self._queue.compound_result_gen(
            text, entries, strong, history, state, metadata,
            probe_notes=notes))

    def _expand_gen(self, part, result, probe, notes, cache, segment_job):
        """Drive ResidualProbe.expand_gen, fulfilling its segment
        yields through the shared segment cache."""
        gen = self._residual.expand_gen(part, result, probe, 0, notes)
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
            _tag, text, history, state, metadata = job
            result = self._recognize_single(text, history, state, metadata)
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
    def _prior_slot_pool(state):
        """(slots by name, prior intent, mid-flow?) from conversation
        state, for slot inheritance by name. Pending/active flows
        outrank the last executed intent."""
        pool: dict[str, Any] = {}
        prior_intent = None
        mid_flow = False
        if not isinstance(state, dict):
            return pool, prior_intent, mid_flow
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
                    request.state)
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

