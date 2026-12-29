> **历史快照** · 本文记录当时的设计或实验。当前用法见 [项目首页](../../README.md) 和 [API](../API.md)。

# IntentKit 0.7.0 Migration Guide (`refactor/clean-core`)

0.7.0 narrows `intentkit` into a clean, thin 6-step intent-recognition middleware and removes heavy multi-turn Dialogue Management (DM) and heuristic patch baggage.

## Unreleased changes after 0.7.0

### Plugin and prompt migration

- Classifiers keep their local extraction behavior. A semantic extractor can set `extracts_slots = True` or return `StageResult(..., extracts_slots=True)` for a single decision. A cascade uses the winning stage’s flag. Recheck missing-field behavior if a backend previously relied on loose text patterns to supply omitted values.
- `LLMRecognizer` now renders the parameter role, constraints and optional `IntentSpec.metadata["input_example"]`. Rebuild prompt-keyed caches when measuring the new prompts. A replay using old prompts measures downstream logic only.
- Review which state values may reach the model. The optional `context_mask` callback applies to state values. Separately control history, user text, examples and logging.
- Check `engine.snapshot().new_intents` after a reload. Once validated, release specific tools with `engine.reload(calibrated_intents=["reserve"])`. Passing a bare string raises an error. Feedback refreshes retain pending tools.

### Tool parameters

- **Declare extraction rules explicitly.** Names such as `order_id`, `invoice_title`, `phone` and `duration_minutes` no longer select a parser. Use `pattern`, `choices`, a supported type, or semantic extraction. A model-generated identifier must be grounded in the user input.
- **Bind numeric units in the schema.** For example, use `SlotSpec("duration_minutes", type="integer", pattern=r"(\d+)分钟")`. A bare digit pattern cannot distinguish a count from a duration. A directed answer or an explicit field label can bind a quantity. A `money` field also recognizes currency markers.
- **Review required fields before reimporting tools.** The importer preserves `required` for `reason`, `remark`, `note` and similar names. Remove optional fields from the tool's `required` list. Only required fields with a declared default are automatically marked `soft_required`. Reimport or update stored intent definitions to pick up this change.
- **Handle missing values.** Failed conversions in rule extraction leave typed fields empty. Expect `CLARIFY` for missing required values.

### Per-scenario pipeline split (breaking)

- **Slotted tools are decided by the LLM.** A rule hit or coarse `direct_hit` on a tool with required slots (strong-format included) is now only a nomination guaranteed a Top-K seat; the backend decides the tool and extracts parameters in one call. Tools with no required slots (all-optional included) still execute directly with zero LLM, unless the user stated an optional value this turn. Sufficiency: `SlotSpec.requires_any_of` companions must be present or the turn clarifies. Expect LLM calls/turn to rise on parameterized traffic that previously direct-hit.
- **No-backend degrade is a real degrade.** With no recognizer configured, a semantic slot bound by rules alone clarifies (nomination) instead of executing; strong-format slots may still execute. Pure-rule hosts relying on semantic-slot direct execution must configure a backend or declare the slot `extraction_kind="strong"` where that is honest.

### Security defaults (breaking)

- **Adapters refuse unsigned state.** `make_wsgi_app` / `MCPServer` raise `ValueError` when no real state secret is configured (placeholder values such as `secret`/`changeme` count as missing). Pass `allow_unsigned_state=True` only for local development. WSGI `GET /intents` is now off by default; `expose_intents=True` re-enables it.
- **Logs are masked by default.** `Engine(mask_fn=None)` and `SetFitRecognizer(mask_fn=None)` now mean `default_mask`, not raw text. Hosts that relied on raw logs for feedback reflux will see masked logs after upgrading and reflux quality may drop; pass `mask_fn=False` to explicitly keep raw text.
- **Built-in endpoint clients cap response size** (decision model 1MiB, chat completions 4MiB); oversize responses raise `ValueError` in offline tools and degrade to fallback/clarify on runtime paths.
- **Importer risk default is unchanged:** undeclared tools default to `risk="low"` (maintainer decision). Irreversible tools must declare `risk: "high"` explicitly.

### Conversation state and calls

- Finish or discard old clarification sessions before rollout. Even with `v=1`, an active clarification without a valid `context.clarify_kind` is rejected as malformed and recognition restarts on the current input. Pass back the complete `next_state` unchanged. The kinds are `slot_fill`, `disambiguation` and `intent_confirmation`.
- A reply can supply several parameters for the selected tool. Short, simple free-text replies and exact rule answers skip the model. Other replies can incur one `fill_slots` or `fill_slots_async` call. Empty results and errors allow a plain free-text answer to be used, while ambiguous compound replies still need clarification.

## Removed Modules
- `intentkit.queue` (multi-intent execution queue & topic suspend stack)
- `intentkit.probe` (residual probe loop)
- `intentkit.multi` (compound sentence splitting)
- `intentkit.groups` (intent-group two-stage routing & auto-clustering)

## `Engine(...)` & `Action` Breaking Changes
Removed constructor parameters (`Engine.__init__`):
- `rule_keyword_direct`
- `probe_with_backend`
- `multi_intent`
- `segment_max_parallel`
- `residual_probe`

Added constructor option:
- `escalate_multi: bool = False` — when `True`, Step 4 LLM multi-intent utterances return `Action.ESCALATE` with Top-K `candidates` for the host's slow-path planner (see `docs/MULTI-INTENT.md`). Default `False` preserves prior single-intent host behavior.

Added `Action` enum member:
- `Action.ESCALATE = "escalate"` — all built-in adapters (`Dispatcher`, `LangGraph`, `MCPServer`, `WSGI`) support it.

`multi_intent` and `residual_probe` are also removed from `Engine.recognize(...)` / `Engine.recognize_async(...)` (they were accepted and ignored), as is the `RecognitionRequest.multi_intent` field.

Also removed:

- `LLMRecognizer` parameters `routing`, `segment_routing`, `routing_chat`, `async_routing_chat`, `routing_min_intents`, `routing_fallback_confidence` and the two-stage group-routing path. Classification is one LLM call over the coarse Top-K subset (or the flat list). `IntentSpec.group` stays as host metadata (importer pass-through, serialization round-trip unchanged) and is never consumed at runtime; `snapshot.groups` and the `IntentGroup` export are gone.
- `RuleRecognizer` parameters `group_narrowing` / `group_narrowing_top_groups`; the rule stage scores every intent.
- `LLMRecognizer(output_mode=...)` and the verbose `SYSTEM_PROMPT`; classification always asks for the compact single-decision JSON. The parser still accepts the legacy verbose candidates shape.
- `SubIntentResult.depends_on` / `pending_slots` / `status` (always default, no producer). `RecognitionResult.intents` stays, exactly one entry mirroring the top-level outcome. `Dispatcher.dispatch_all` no longer splits compound results; `Dispatcher.dispatch` re-checks `action == EXECUTE`, non-empty intent and dict `slots` before running a handler.

## `SessionState` (`v=1`) Changes
- Removed `queue`, `suspended`, `recent_entities`, `last_turn_ts`, and `pending_clarify` ambiguity-disambiguation state.
- Kept `pending_confirm`, `active_intent` (slot-filling clarify), `last_intent`, and `inheritable_slots` + `inheritable_ts` (same-intent `inheritable=True` slot inheritance with a 300s TTL).
- Kept HMAC-SHA256 signing, `ReplayGuard`, TTL expiration, and `schema_hash` drift reset.

## Behavioral Notes
- **6-step cascade**: `Step 0 context` → `Step 1 RuleRecognizer` → `Step 2 coarse_retriever` (with rule keyword boost into the candidate pool) → `Step 3 fixed-tool slot extraction` → `Step 4 LLM fallback` (passing `restrict_to` subset guidance + `none_of_above` expansion) → `Step 5 DecisionPolicy gate + state seal`.
- **Multi-intent / compound orchestration**: Left to the host agent.

- Schema hash now covers enum aliases and `requires_any_of`; existing session states invalidate and reset on upgrade. Illegal slot defaults fail at load.
