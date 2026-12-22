# IntentKit 0.7.0 Migration Guide (`refactor/clean-core`)

0.7.0 trims `intentkit` back into a clean, thin 6-step intent-recognition middleware and removes heavy multi-turn Dialogue Management (DM) and heuristic patch baggage.

## Removed Modules
- `intentkit.queue` (multi-intent execution queue & topic suspend stack)
- `intentkit.probe` (residual probe loop)
- `intentkit.multi` (compound sentence splitting)

## `Engine(...)` Breaking Changes
Removed DM/patch constructor arguments:
- `probe_with_backend`
- `multi_intent_min_chars`
- `multi_intent_max_segments`
- `segment_budget`
- `inherit_ttl_seconds`
- `residual_probe_threshold`

(`multi_intent` and `residual_probe` on `Engine.recognize` / `recognize_async` remain accepted as no-op signatures for adapter compatibility and are ignored.)

## `SessionState` (`v=1`) Changes
- Removed `queue`, `suspended`, `recent_entities`, `last_turn_ts` DM structures.
- Kept `pending_confirm`, `active_intent` (slot-filling clarify), `last_intent`, and `inheritable_slots` + `inheritable_ts` (same-intent `inheritable=True` slot inheritance with a 300s TTL).
- Kept HMAC-SHA256 signing, `ReplayGuard`, TTL expiration, and `schema_hash` drift reset.

## Behavioral Notes
- **6-step cascade**: `Step 0 context` → `Step 1 RuleRecognizer` → `Step 2 coarse_retriever` (with rule keyword boost into the candidate pool) → `Step 3 fixed-tool slot extraction` → `Step 4 LLM fallback` (passing `restrict_to` subset guidance + `none_of_above` expansion) → `Step 5 DecisionPolicy gate + state seal`.
- **Multi-intent / compound orchestration**: Left to the host agent.
