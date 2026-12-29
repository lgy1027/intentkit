# IntentKit

[简体中文](README.md) · [Guide](docs/USAGE.md) · [API](docs/API.md) · [Integration](docs/INTEGRATION.md)

IntentKit turns a user utterance into an intent, validated parameters, missing fields and a suggested action. Your application owns the conversation store, business authorization and tool execution. The core uses only the Python standard library and requires Python 3.10 or later.

## Quick start

Run `python -m pip install -e .` from the repository root to use this checkout, or install the distribution with `python -m pip install pyintentkit`. Import it as `intentkit`.

This offline example uses Chinese inputs. The user requests an airport drop-off for the day after tomorrow, changes it to a pickup tomorrow, then supplies the airport name.

```python
from intentkit import Action, Engine, IntentSpec, SlotSpec, Taxonomy

rides = IntentSpec(
    name="ride",
    description="预约机场接送",
    examples=["后天送机", "明天接机"],
    slots=[
        SlotSpec("direction", choices=["接机", "送机"], required=True),
        SlotSpec("date", type="date", required=True),
        SlotSpec("airport", required=True, free_text=True),
    ],
)
engine = Engine(Taxonomy([rides]))
state = {}
for text in ["后天送机", "明天接机", "浦东机场"]:
    result = engine.recognize(text, state=state)
    state = result.next_state
    print(result.action.value, result.slots)

assert result.action is Action.EXECUTE
assert result.slots["direction"] == "接机"
assert result.slots["airport"] == "浦东机场"
```

The first two turns return `clarify`. The last returns `execute` with the updated date, pickup direction and airport. No order is placed. Replace the session state with `next_state` on every turn, including `{}`. Configure `state_secret` for state that crosses an untrusted boundary. Check business permissions before acting on a top-level `execute`.

## Integration options

- Use `Engine(taxonomy)` for local rules or `import_tools(tools)` to draft definitions from tool schemas.
- Set `recognizer=LLMRecognizer(chat)` for semantic extraction. Add `coarse_retriever` to shortlist tools.
- Set `escalate_multi=True` with a supporting backend to pass compound requests to the host planner.

## Documentation

The detailed guides are in Chinese. Start with the [feature index](docs/FEATURES.md), [pipeline](docs/PIPELINE.md), [multi-turn guide](docs/MULTI-TURN.md), [slot validation](docs/SLOT-NORMALIZATION.md), [multi-intent handoff](docs/MULTI-INTENT.md) or [MCP adapter](docs/mcp-adapter.md).

See [architecture](docs/DESIGN.md), [security](SECURITY.md), [contributing](CONTRIBUTING.md) and [changes](CHANGELOG.md).

## Validation

All 202,149 offline cross-intent comparisons across nine catalogs matched the standalone intent, action and slots. The probe includes only examples whose standalone intent matched the label. It measures state interference and does not estimate production accuracy. See [validation](docs/VALIDATION.md).

[MIT License](LICENSE)
