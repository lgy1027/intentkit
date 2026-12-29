"""在 intentkit 仓库根目录执行，只有本地模拟后端，无网络调用。"""
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event

sys.path[:0] = [str(Path.cwd() / folder) for folder in ("src", "tests")]
from intentkit import Action, Engine, IntentSpec, SlotSpec, Taxonomy
from intentkit.importer import import_tools
from intentkit.recognizers.base import DIRECT_HIT
from intentkit.tools.enrich import sync_tools
from test_param_tool_llm_routing import Backend, FakeCoarse


def catalog(add=True):
    specs = [IntentSpec(name="old", description="旧工具")]
    if add:
        specs.append(IntentSpec(name="new", description="新工具", examples=["打卡"],
                                keywords=["打卡"], rule_fast_path="full"))
    return Taxonomy(specs)


def test_reload_does_not_calibrate():
    engine = Engine(catalog(False), recognizer=Backend("new"),
                    coarse_retriever=FakeCoarse([("new", .99)], DIRECT_HIT),
                    retrieval_min_tools=1)
    engine.reload(taxonomy=catalog())
    engine.reload(feedback_examples={})
    result = engine.recognize("帮我处理一下")
    assert result.source != "fake_coarse" or result.action != Action.EXECUTE


def test_inflight_decision_uses_pinned_snapshot():
    entered, resume = Event(), Event()

    class Slow(FakeCoarse):
        def recognize(self, request, taxonomy):
            entered.set()
            assert resume.wait(5)
            return super().recognize(request, taxonomy)

    engine = Engine(catalog(False), recognizer=Backend("new"),
                    coarse_retriever=Slow([("new", .99)], DIRECT_HIT),
                    retrieval_min_tools=1)
    engine.reload(taxonomy=catalog())
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(engine.recognize, "帮我处理一下")
        assert entered.wait(5)
        engine.reload(taxonomy=catalog(False))
        resume.set()
        result = future.result()
    assert result.source != "fake_coarse" or result.action != Action.EXECUTE


def test_optional_value_in_exact_example():
    tax = Taxonomy([IntentSpec(name="news", description="查看新闻",
        examples=["看新闻", "看科技新闻"], keywords=["新闻"], rule_fast_path="full",
        slots=[SlotSpec("topic", display_name="主题", required=False, free_text=True)])])
    engine = Engine(tax, recognizer=Backend("news", {"topic": "科技"}))
    result = engine.recognize("看科技新闻")
    assert result.action != Action.EXECUTE or result.slots.get("topic") == "科技"


def tool(prop):
    return {"name": "lookup", "risk": "low", "description": "查单",
            "inputSchema": {"type": "object", "properties": {"code": prop},
                            "required": ["code"]}}


def test_integer_default_is_valid():
    try:
        tax = import_tools([tool({"type": "integer", "default": "oops"})])
    except ValueError:
        return
    result = Engine(tax, recognizer=Backend("lookup")).recognize("查单")
    assert result.action != Action.EXECUTE or type(result.slots.get("code")) is int


def test_removed_schema_pattern_is_gone():
    tax = import_tools([tool({"type": "string", "pattern": "^A[0-9]+$"})])
    sync_tools(tax, [tool({"type": "string"})], enrich=False)
    assert tax.get("lookup").slots[0].pattern is None


def test_reload_keeps_custom_metadata():
    tax = Taxonomy([IntentSpec(name="foo", description="示例", metadata={"tags": []})])
    engine = Engine(tax)
    engine.reload(taxonomy=tax)
    assert engine.taxonomy.get("foo").metadata == {"tags": []}
