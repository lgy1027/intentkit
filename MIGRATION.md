# IntentKit 0.7.0 Migration Guide (`refactor/clean-core`)

0.7.0 narrows `intentkit` into a clean, thin 6-step intent-recognition middleware and removes heavy multi-turn Dialogue Management (DM) and heuristic patch baggage.

## Unreleased changes after 0.7.0

### Tool parameters

- **Declare extraction rules explicitly.** Names such as `order_id`, `invoice_title`, `phone` and `duration_minutes` no longer select a parser. Use `pattern`, `choices`, a supported type, or semantic extraction. A model-generated identifier must be grounded in the user input.
- **Bind numeric units in the schema.** For example, use `SlotSpec("duration_minutes", type="integer", pattern=r"(\d+)分钟")`. A bare digit pattern cannot distinguish a count from a duration. A directed answer or an explicit field label can bind a quantity. A `money` field also recognizes currency markers.
- **Review required fields before reimporting tools.** The importer preserves `required` for `reason`, `remark`, `note` and similar names. Remove optional fields from the tool's `required` list. Only required fields with a declared default are automatically marked `soft_required`. Reimport or update stored intent definitions to pick up this change.
- **Handle missing values.** Failed conversions in rule extraction leave typed fields empty. Expect `CLARIFY` for missing required values.

### Conversation state and calls

- Finish or discard old clarification sessions before rollout. Even with `v=1`, an active clarification without a valid `context.clarify_kind` is rejected as malformed and recognition restarts on the current input. Pass back the complete `next_state` unchanged. The kinds are `slot_fill`, `disambiguation` and `intent_confirmation`.
- A reply can supply several parameters for the selected tool. Short, simple free-text replies and exact rule answers skip the model. Other replies can incur one `fill_slots` or `fill_slots_async` call. Empty results and errors allow a plain free-text answer to be used, while ambiguous compound replies still need clarification.

## Removed Modules
- `intentkit.queue` (multi-intent execution queue & topic suspend stack)
- `intentkit.probe` (residual probe loop)
- `intentkit.multi` (compound sentence splitting)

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

`multi_intent` and `residual_probe` on `Engine.recognize(...)` and `Engine.recognize_async(...)` remain accepted as deprecated no-op keyword arguments and are ignored.

## `SessionState` (`v=1`) Changes
- Removed `queue`, `suspended`, `recent_entities`, `last_turn_ts`, and `pending_clarify` ambiguity-disambiguation state.
- Kept `pending_confirm`, `active_intent` (slot-filling clarify), `last_intent`, and `inheritable_slots` + `inheritable_ts` (same-intent `inheritable=True` slot inheritance with a 300s TTL).
- Kept HMAC-SHA256 signing, `ReplayGuard`, TTL expiration, and `schema_hash` drift reset.

## Behavioral Notes
- **6-step cascade**: `Step 0 context` → `Step 1 RuleRecognizer` → `Step 2 coarse_retriever` (with rule keyword boost into the candidate pool) → `Step 3 fixed-tool slot extraction` → `Step 4 LLM fallback` (passing `restrict_to` subset guidance + `none_of_above` expansion) → `Step 5 DecisionPolicy gate + state seal`.
- **Multi-intent / compound orchestration**: Left to the host agent.
