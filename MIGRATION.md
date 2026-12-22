# IntentKit 0.7.0 Migration Guide (`refactor/clean-core`)

0.7.0 narrows `intentkit` into a clean, thin 6-step intent-recognition middleware and removes heavy multi-turn Dialogue Management (DM) and heuristic patch baggage.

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
