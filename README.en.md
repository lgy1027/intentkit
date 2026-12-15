# intentkit

[中文](README.md) · [Design](docs/DESIGN-v1.md) ·
[8-scenario validation](docs/VALIDATION-8-SCENARIOS.md) ·
[Changelog](CHANGELOG.md) · MIT License

**A generic intent-recognition framework: one utterance in, a structured
decision out — intent, slots, confidence, and an action
(execute / clarify / confirm / fallback / human).**
Built for general agents, voice assistants, and vertical-domain agents.
**The framework is scenario-agnostic; scenario differences live in
config and data, never in code.** Zero-dependency core, Python ≥ 3.10.

The framework is a contract + an intent-definition format + an
evaluation loop. Classifiers are replaceable implementations behind the
contract, not the product. Intent definitions live inside the framework;
tool definitions stay outside, joined by a thin mapping layer — an
intent is what the user wants, a tool is how the system does it, and the
two are not one-to-one.

> Note: the built-in language rules (connectors, negation, cancel/confirm
> phrases, Chinese numeral/date normalization) currently target Chinese.
> The contract, backends, and evaluation loop are language-agnostic.

## Features

- **Contract first**: utterance + context state in, structured decision
  out. The framework is stateless — the caller persists `next_state` —
  so it embeds as a library, a service, or inside any agent.
- **Two backends**: a rule fast path (deterministic commands,
  millisecond latency) plus an LLM main backend (wrap any chat model
  as a `chat_fn`; the framework imports no provider SDK). Embedding,
  decision-model, and cascade recognizers are optional plugins behind
  the same protocol.
- **Multi-turn context**: slot filling, change-of-mind inheritance,
  reference resolution, cancel priority, topic switching, confirmation
  rejection; state can be HMAC-signed against forgery.
- **Multi-intent**: compound requests are split and queued; a residual
  scan probe makes sure the second request in a connector-less compound
  sentence is never silently dropped.
- **Safe defaults**: high-risk intents always confirm; slot grounding
  rejects hallucinated values; prompt-injection isolation; ReDoS
  guards at taxonomy load time.
- **Tool changes don't break it**: a tool-list importer plus LLM-driven
  auto-enrichment with a graded gate, so a brand-new tool set goes live
  with zero hand-written examples.
- **Evaluation & feedback loop**: JSONL labeled-set evaluation,
  confidence calibration, and a production log → suspect errors →
  annotation → example backfill loop.
- **Large-taxonomy slimming**: intent-group two-stage routing cuts LLM
  prompt tokens by ~45%.

## Quick start

```bash
# NOTE: "intentkit" on PyPI is a different project (see
# docs/PACKAGE-NAME.md); this project is not on PyPI yet.
pip install git+https://github.com/lgy1027/intentkit.git
# or from a clone: pip install .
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

To add the LLM backend, pass `recognizer=LLMRecognizer(chat_fn)` where
`chat_fn` is `(system_prompt, user_prompt) -> str`. Async hosts use
`await engine.recognize_async(...)` with the same contract, plus
timeout-to-rule-fallback and cancellation propagation.

From source:

```bash
PYTHONPATH=src python3 examples/basic.py
PYTHONPATH=src python3 examples/voice-assistant/run_eval.py
PYTHONPATH=src python3 -m unittest discover -s tests   # 298 tests
```

## How it works

Four fixed steps per turn: **context check** (pending confirmation /
slot filling / cancel / topic switch, no model call) → **rule fast
path** (exact examples, regex, unambiguous keywords) → **main backend**
(default: LLM structured output returning ranked intents + slots) →
**decision policy** (confidence + margin + slot completeness + risk →
action). High-risk intents always confirm by default: confidence
measures "did we understand", not "may we act".

Intent definitions are one JSON file per scenario: name, description
(with boundaries), examples, keywords, typed slots (number / money /
date / time / enum / … normalized to tool-ready values, e.g.
三百块 → 300, 明天 → ISO date), risk level, and an optional `tool`
reference. Changing scenarios means changing the file.

When tools change, only the taxonomy data layer needs regeneration:
`import_tools(tools)` turns an MCP/OpenAI-style tool registry into
intent drafts, `enrich_taxonomy(taxonomy, chat_fn)` auto-generates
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
| Two-stage routing prompt tokens | −45.1%, accuracy delta ≤ 0.004 |
| Feedback-loop in-sample repair rate | 0.77–0.94 |

Honest limits, up front:

- **The rule tier is not the workhorse at 40-tool scale.** With dense
  near-synonym intents, generated examples cannot cover the colloquial
  long tail; the fast path is a cost/latency optimization for frequent
  intents, and the LLM backend carries the load.
- Test phrasings are independently authored synthetic data, not real
  user logs; real coverage comes from running the feedback loop in
  production.
- Multi-turn full-dialogue pass rate is still only about half; cancel /
  confirm-reject phrasing and connector-less compound splitting are
  known weak spots, itemized in the report.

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
stdio server) import no target framework. Details in the
[Chinese README](README.md) and [docs/DESIGN-v1.md](docs/DESIGN-v1.md).

## Docs

- [docs/DESIGN.md](docs/DESIGN.md) — design principles and the tool boundary
- [docs/DESIGN-v1.md](docs/DESIGN-v1.md) — contract, definition format, flow
- [docs/USAGE.md](docs/USAGE.md) — end-to-end usage flow
- [docs/VALIDATION-8-SCENARIOS.md](docs/VALIDATION-8-SCENARIOS.md) — validation report
- [docs/MULTI-INTENT.md](docs/MULTI-INTENT.md) — multi-intent research & design
- [docs/SLOT-NORMALIZATION.md](docs/SLOT-NORMALIZATION.md) — typed slots
- [docs/mcp-adapter.md](docs/mcp-adapter.md) — MCP stdio adapter
- [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md)

## License

[MIT](LICENSE) © 2026 Li (lgy1027)
