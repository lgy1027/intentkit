"""Check local documentation without calling any provider."""

import ast
import inspect
import re
from pathlib import Path

import pytest

from intentkit import Action, Engine

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
API = (DOCS / "API.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "page",
    [
        "README.md",
        "README.en.md",
        "docs/USAGE.md",
        "docs/INTEGRATION.md",
        "docs/SLOT-NORMALIZATION.md",
        "docs/MULTI-INTENT.md",
        "docs/PIPELINE.md",
        "docs/PLUGINS.md",
    ],
)
def test_offline_examples(page, monkeypatch):
    monkeypatch.chdir(ROOT)
    source = (ROOT / page).read_text(encoding="utf-8")
    examples = re.findall(r"^```python\n(.*?)^```", source, re.M | re.S)
    assert examples, page
    for block in examples:
        exec(compile(block, page, "exec"), {})


def test_local_links():
    failures = []
    for page in [*ROOT.glob("*.md"), *DOCS.rglob("*.md")]:
        for link in re.findall(r"\]\(([^)\s]+)\)", page.read_text(encoding="utf-8")):
            path, _, anchor = link.partition("#")
            if ":" in path:
                continue
            target = page.parent / path if path else page
            if not target.exists():
                failures.append((page.name, link))
            elif anchor and target.suffix == ".md":
                headings = re.findall(
                    r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.M
                )
                if anchor not in {
                    re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-")
                    for h in headings
                }:
                    failures.append((page.name, link))
    assert not failures, failures


def test_engine_parameters_and_defaults():
    table = API.split("## 4. 配置参考", 1)[1].split("\n`DecisionPolicy`", 1)[0]
    documented = {}
    for line in table.splitlines():
        if not line.startswith("| `"):
            continue
        _, names, defaults, *_ = line.split("|")
        keys = re.findall(r"`(\w+)`", names)
        values = re.findall(r"`([^`]+)`", defaults)
        for i, key in enumerate(keys):
            documented[key] = values[min(i, len(values) - 1)] if values else None
    params = {
        k: v
        for k, v in inspect.signature(Engine).parameters.items()
        if not k.startswith("_")
    }
    assert set(documented) == set(params)
    for name, param in params.items():
        if name in {"taxonomy", "fast_path", "replay_guard"}:
            continue
        assert ast.literal_eval(documented[name]) == param.default, name


def test_actions():
    for page in [DOCS / "API.md", DOCS / "INTEGRATION.md"]:
        text = page.read_text(encoding="utf-8")
        assert all(f"| `{action.value}` |" in text for action in Action), page
