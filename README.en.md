# intentkit

[中文](README.md) · [Design](docs/DESIGN.md) ·
[Pipeline](docs/PIPELINE.md) · [Features](docs/FEATURES.md) ·
[Usage](docs/USAGE.md) · [Integration](docs/INTEGRATION.md) ·
[API](docs/API.md) ·
[8-scenario validation](docs/VALIDATION-8-SCENARIOS.md) ·
[Changelog](CHANGELOG.md) · MIT License

**A generic intent-recognition framework: one utterance in, a structured
decision out — intent, slots, confidence, and an action
(execute / clarify / confirm / fallback / human).**
Built for general agents, voice assistants, and vertical-domain agents.
**The framework is scenario-agnostic; scenario differences live in
config and data, never in code.** Zero-dependency core, Python ≥ 3.10.
Current version: v0.6.1.

The framework is a contract + an intent-definition format + an
evaluation loop. Classifiers are replaceable implementations behind the
contract, not the product. Intent definitions live inside the framework;
tool definitions stay outside, joined by a thin mapping layer — an
intent is what the user wants, a tool is how the system does it, and the
two are not one-to-one.

![intentkit architecture](docs/architecture.png)

Since v0.5.0 the runtime is a **six-step cascade** in which each step
narrows the tool scope and the LLM is only a fallback: session
short-circuit + scope trimming → exact rules → pluggable coarse Top-K
(SetFit / embedding / BM25 / decision model) → layered slot extraction
once the tool is fixed → LLM sees only the Top-K → state-machine
execution gate. The SetFit front-router plugin (ONNX) ships as an
artifact bundle bound to the tool set (`toolset_hash` in the manifest;
hash drift automatically demotes direct hits to the gray zone), with
`router_mode` off / shadow / active (default shadow) and a
`router_decision` log stream for retraining on real traffic. GLiNER
gray-zone disambiguation was measured and rejected (CPU latency ~7s,
~734MB incremental RSS — an order of magnitude over budget); the gray
zone goes to a decision model (Jev-style) or the LLM. Design rationale
and ADRs: [docs/DESIGN.md](docs/DESIGN.md); pipeline spec and
measurements: [docs/PIPELINE.md](docs/PIPELINE.md). Most docs are in
Chinese; this README mirrors the Chinese one.

> Note: the built-in language rules (connectors, negation, cancel/confirm
> phrases, Chinese numeral/date normalization) currently target Chinese.
> The contract, backends, and evaluation loop are language-agnostic.

## Features

- **Contract first**: utterance + context state in, structured decision
  out. The framework is stateless — the caller persists `next_state` —
  so it embeds as a library, a service, or inside any agent.
- **Cascade pipeline, LLM as fallback only**: session short-circuit →
  exact rules → coarse Top-K → layered slot extraction → LLM on the
  Top-K only → execution gate. Step 2 is a pluggable slot (SetFit ONNX,
  ~121MB incremental RSS / embedding / BM25 / decision model); the
  three-state verdict (direct / gray / low) and its thresholds belong
  to the plugin, and the engine may only demote, never promote. Any
  chat model wraps as a `chat_fn`; the framework imports no provider
  SDK. Tool sets of ≤10 skip the coarse stage entirely.
- **Multi-turn context**: slot filling, change-of-mind inheritance,
  same-type entity correction, reference resolution, cancel priority,
  topic switching, confirmation rejection; state can be HMAC-signed
  against forgery.
- **Multi-intent dual-channel (0.7.0)**: queue splitting and residual
  probes were removed from the core library; multi-step / dependency
  orchestration lives in the host planner. With
  `Engine(..., escalate_multi=True)` (default `False`), Step 4 LLM
  flags explicit multi-intent requests with `Action.ESCALATE` and
  passes Top-K `candidates` to the host slow-path planner.
- **Safe defaults**: high-risk intents always confirm; slot grounding
  and hard validation reject hallucinated values (every slot carries
  its source and raw span); prompt-injection isolation; ReDoS guards
  at taxonomy load time.
- **Tool changes don't break it**: a tool-list importer plus LLM-driven
  auto-enrichment with a graded gate, so a brand-new tool set goes live
  with zero hand-written examples.
- **Evaluation & feedback loop**: JSONL labeled-set evaluation,
  confidence calibration, and a production log → suspect errors →
  annotation → example backfill loop, including the SetFit
  `router_decision` stream (shadow disagreements become retraining
  data).
- **Offline lint, explain & report**: `intentkit lint` flags colliding
  tool descriptions, missing descriptions/examples, and rule-regex
  cross-talk; `result.explain()` shows in four lines why an utterance
  routed the way it did; `intentkit report` turns shadow reflux logs
  into a cutover verdict (PASS / FAIL / insufficient data). All
  offline/formatting only, zero runtime cost.
- **Large-taxonomy slimming**: coarse Top-K narrowing before one LLM
  call; no group-router hop. `IntentSpec.group` is host metadata
  only and is never consumed at runtime.
- **Multi-tenancy & hot reload**: namespace hard isolation plus
  `allowed_intents` allowlist trimming; the registry is an immutable
  snapshot, `reload` builds and validates off to the side and swaps
  atomically (in-flight requests never tear, reads are lock-free),
  keeping the last 5 snapshots for `rollback`.

## Quick start

```bash
# The PyPI distribution name is pyintentkit (import name stays
# intentkit; "intentkit" on PyPI is a different project, see
# docs/PACKAGE-NAME.md).
pip install pyintentkit
# or from a clone: pip install .
# optional SetFit front-router plugin:
pip install "pyintentkit[setfit]"
```

Minimal example (rule backend, zero dependencies):

```python
from intentkit import Engine, Taxonomy

taxonomy = Taxonomy.from_dict({"name": "demo", "intents": [
    {"name": "play_music", "description": "Play a named song or artist",
     "examples": ["我想听歌"], "keywords": ["听歌"],
     "slots": [{"name": "song", "required": True, "free_text": True,
                "prompt": "想听什么歌?"}]},
    {"name": "apply_refund", "description": "Apply for a refund",
     "risk": "high", "examples": ["我要退款"], "keywords": ["退款"],
     "slots": [{"name": "order_id", "required": True,
                "pattern": "[A-Z]{2}\\d{6}", "prompt": "请提供订单号"}]},
]})
engine = Engine(taxonomy)

r = engine.recognize("我想听歌")
# play_music / clarify / "想听什么歌?"
r = engine.recognize("晴天", state=r.next_state)
# play_music / execute / {"song": "晴天"}
r = engine.recognize("我要退款，订单AB123456")
# apply_refund / confirm (high risk always confirms)
```

To add the LLM fallback, pass `recognizer=LLMRecognizer(chat_fn)` where
`chat_fn` is `(system_prompt, user_prompt) -> str`. To add a coarse
front-router, pass `coarse_retriever=...` (e.g.
`SetFitRecognizer(artifact_dir)` from `intentkit.recognizers.plugins`;
see [docs/API.md](docs/API.md) §5.2/§6.1). Async hosts use
`await engine.recognize_async(...)` with the same contract, plus
timeout-to-rule-fallback and cancellation propagation.

From source:

```bash
PYTHONPATH=src python3 examples/basic.py
PYTHONPATH=src python3 examples/voice-assistant/run_eval.py
PYTHONPATH=src python3 -m unittest discover -s tests   # 482 tests
```

## How it works

Six fixed steps per turn: **0 session short-circuit + scope trim**
(waiting states — slot filling / confirmation / clarification — check
cancel and new-intent escape hatches first; namespace and
`allowed_intents` trim the scope; deterministic turns resolve here,
no model call) → **1 exact rules** (high-confidence keyword / example /
regex hits with slots filled and low risk decide directly) →
**2 coarse Top-K** (pluggable plugin narrows the scope to Top-K,
default K=5: direct hit decides, gray zone carries the Top-K onward,
low confidence falls through; skipped when the scope has ≤10 tools) →
**3 layered slot extraction** (only once the tool is fixed:
rules/typed parsing → optional NER plugin → a light LLM call seeing
just that one tool's schema) → **4 LLM fallback** (gray-zone
disambiguation and complex semantics, seeing only the Top-K; if it
answers `none_of_above` and the Rank-6 score clears the plugin's own
threshold, the tail Rank 6–10 is offered exactly once) →
**5 execution gate** (confidence + margin + slot completeness + risk →
action). High-risk intents always confirm by default: confidence
measures "did we understand", not "may we act".

Intent definitions are one JSON file per scenario: name, description
(with boundaries), examples, keywords, typed slots (number / money /
date / time / enum / … normalized to tool-ready values, e.g.
三百块 → 300, 明天 → ISO date), risk level, and an optional `tool`
reference. Changing scenarios means changing the file.

When tools change, only the taxonomy data layer needs regeneration:
`import_tools(tools)` turns an MCP/OpenAI-style tool registry into
intent drafts (a tool-declared `risk` wins; undeclared tools default
to `low`, overridable with `import_tools(..., risk="medium"|"high")`
or CLI `--risk`), `enrich_taxonomy(taxonomy, chat_fn)` auto-generates
examples/keywords/boundary notes with cross-checks and a graded gate
(full / guarded / exact / off), and the LLM backend works from
descriptions immediately. Production logs feed back through
`intentkit.tools` feedback tooling into the evaluation set and the
taxonomy examples.

## Validation at real scale

Eight realistic scenarios (e-commerce support, enterprise office,
smart home / in-car voice, finance, general assistant, healthcare,
travel, devops), 39–43 tools each (328 total), zero hand-written
enrichment, test phrasings authored independently of the generated
examples: 2,142 single-turn samples + 320 multi-turn dialogues.
Full report: [docs/VALIDATION-8-SCENARIOS.md](docs/VALIDATION-8-SCENARIOS.md)
(Chinese).

| Metric | Result |
|---|---|
| Single-turn accuracy (rule + LLM) | 0.957–0.992 across scenarios |
| Single-turn accuracy (rules only, after enrich) | 0.385–0.498 (0.515 overall) |
| Multi-turn dialogues fully passing (LLM) | 236/320 = 73.8% (v0.4; was 65/320 before fixes) |
| High-risk missed confirmations | 0 (all tiers) |
| Two-stage routing prompt tokens (historical tier, removed) | −45.1%, accuracy delta ≤ 0.004 |
| Feedback-loop in-sample repair rate | 0.77–0.94 |

Cascade acceptance (v0.5.0, synthetic set, bge + deepseek-flash):
multi-turn 247/320, **61.6% of turns resolved with zero LLM calls**,
single-turn strict accuracy 0.9648, blind set 17/20, mis-executions
and missed confirmations 0. SetFit front-router measured top1 0.855,
direct-hit 53.5% at 0.956 precision, P50 11.6ms, ~121MB incremental
RSS (v0.6.0) — good enough to front the cascade, not good enough to
skip the gray-zone fallback, which is why it ships in shadow mode
first.

Honest limits, up front:

- **The rule tier is not the workhorse at 40-tool scale.** With dense
  near-synonym intents, generated examples cannot cover the colloquial
  long tail; the fast path is a cost/latency optimization for frequent
  intents. Numbers from 10-tool scenarios do not extrapolate.
- Test phrasings are independently authored synthetic data, not real
  user logs; the figures above are regression baselines, not
  production accuracy. Real coverage comes from running the feedback
  loop in production — that is the current bottleneck.
- Multi-turn full-dialogue pass rate (73.8% at v0.4) is still the
  weakest number; remaining failures are itemized in the report.

Three 10-intent reference scenarios (voice assistant, general agent,
vertical service) ship in `examples/` as regression fixtures on the
same core code, config-only changes.

## Architecture

Dependencies point one way: adapters → Engine → components → contract;
offline tools depend on the runtime contract, never the reverse. The
Engine only orchestrates and seals inputs/outputs; queue, residual
probe, state signing, slot grounding, policy, and grouping are separate
components. Sync and async share one generator-driven orchestration.
Optional adapters (dispatcher, LangGraph-shaped nodes, WSGI HTTP, MCP
stdio server) import no target framework; the MCP adapter targets
Hermes/OpenClaw-style clients but has not yet been verified against a
real Hermes/OpenClaw install (protocol layer is unit-tested; see
[docs/mcp-adapter.md](docs/mcp-adapter.md)). Details in the
[Chinese README](README.md) and [docs/DESIGN.md](docs/DESIGN.md).

## Milestones

- **v0.3.0**: breaking cleanup — all backward-compat layers removed;
  current names and formats are the only ones.
- **v0.4.0**: production boundary layer — pending four-state verdicts,
  `allowed_intents`, state envelope (TTL / schema_hash / replay
  guard), namespace isolation, atomic hot reload.
- **v0.5.0**: cascade pipeline — front layers filter most turns, LLM
  fallback only; pluggable coarse Top-K, layered slot extraction,
  hot-reload version pin, slot sources + hard validation.
- **v0.6.0**: SetFit front-router plugin + artifact bundle
  (`toolset_hash` binding, router_mode off/shadow/active) +
  `router_decision` log reflux; GLiNER measured and rejected.
- **v0.6.1** (current): `none_of_above` Top-K expansion exit,
  same-type entity correction; queue-dependency execution explicitly
  out of scope. 482 tests.
- **Next**: real-traffic shadow comparison, then switch SetFit to
  active and recalibrate thresholds; PyPI release (distribution
  name pyintentkit, see docs/PACKAGE-NAME.md).

## Docs

- [docs/DESIGN.md](docs/DESIGN.md) — design: positioning, contract, ADRs
- [docs/PIPELINE.md](docs/PIPELINE.md) — six-step cascade spec, SetFit/GLiNER measurements
- [docs/FEATURES.md](docs/FEATURES.md) — feature tour by capability
- [docs/INTEGRATION.md](docs/INTEGRATION.md) — integration: mapping table, four shapes, Hermes/OpenClaw, production checklist
- [docs/USAGE.md](docs/USAGE.md) — end-to-end usage flow
- [docs/API.md](docs/API.md) — interface reference: northbound API, config, plugin SPI, artifact bundle, log formats
- [docs/VALIDATION-8-SCENARIOS.md](docs/VALIDATION-8-SCENARIOS.md) — validation report
- [docs/MULTI-INTENT.md](docs/MULTI-INTENT.md) — dual-channel escalation & host orchestration guide
- [docs/SLOT-NORMALIZATION.md](docs/SLOT-NORMALIZATION.md) — typed slots
- [docs/mcp-adapter.md](docs/mcp-adapter.md) — MCP stdio adapter
- [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md)

## License

[MIT](LICENSE) © 2026 Li (lgy1027)
