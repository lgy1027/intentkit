# IntentKit

[English](README.en.md) · [使用指南](docs/USAGE.md) · [API](docs/API.md) · [接入 Agent](docs/INTEGRATION.md)

IntentKit 是一个 Python 意图识别库。输入一句用户请求，得到意图、参数、缺失字段和下一步动作。宿主据此追问、请求确认、调用工具或转交规划器。

适用于工具调用型 Agent、对话助手和语音应用。核心只依赖 Python 标准库，支持 Python 3.10 及以上版本。

可组合规则、词法检索、向量召回和模型抽参。宿主更新工具清单时，框架在发布前准备索引并复用已有工具向量。

## 快速开始

发行包名为 `pyintentkit`，导入名为 `intentkit`。在仓库根目录运行 `python -m pip install -e .` 可使用当前源码。安装发行版用 `python -m pip install pyintentkit`。

本文介绍当前仓库实现，包含[尚未发布的变更](CHANGELOG.md)。要使用混合召回、逐级精排和索引预热，请按上面的源码方式安装。

下面的例子无需模型或网络。用户先要后天送机，随后改成明天接机，最后补充机场。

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

前两轮返回 `clarify`，最后一轮返回 `execute`。日期按运行当天换算。示例只打印识别结果，不会创建订单。

每轮都用 `next_state` 覆盖会话状态，包括 `{}`。只有顶层 `action` 为 `execute` 时，宿主才应进入业务授权和工具调用流程。状态经过客户端等不可信通道时，请配置 `state_secret`。

## 选择接入方式

| 需求 | 入口 |
|---|---|
| 少量明确指令、本地运行 | `Engine(taxonomy)` 使用内置规则 |
| 理解自由表达、抽取语义参数 | 给 `recognizer` 传入 `LLMRecognizer(chat)` |
| 工具较多，需要缩小候选范围 | 配置 `coarse_retriever`，再由主后端判断 |
| 词法和语义共同召回 | 用 `FusionRecognizer` 合并排名，按需用 `CascadeRecognizer` 精排 |
| 已有工具清单 | `import_tools(tools)` 生成意图定义，检查风险级别和参数约束 |

## 一次请求如何处理

先校验状态并处理上轮追问，再按需走规则、候选召回、本地提取或主后端。最后检查执行权限和必填参数，返回结构化结果。详见[识别流程图](docs/PIPELINE.md)。

## 文档

- [八种插件与装配示例](docs/PLUGINS.md) · [工具热更新](docs/USAGE.md#工具热更新) · [本地模型部署](docs/INTEGRATION.md#本地向量模型部署)
- [功能索引](docs/FEATURES.md) · [使用指南](docs/USAGE.md) · [API 与默认值](docs/API.md)
- [多轮会话](docs/MULTI-TURN.md) · [参数提取与校验](docs/SLOT-NORMALIZATION.md) · [多意图交接](docs/MULTI-INTENT.md)
- [宿主接入](docs/INTEGRATION.md) · [MCP](docs/mcp-adapter.md) · [安全策略](SECURITY.md)
- [架构设计](docs/DESIGN.md) · [验证方法与结果](docs/VALIDATION.md) · [贡献指南](CONTRIBUTING.md) · [变更记录](CHANGELOG.md)

## 验证范围

[本地召回实验](docs/VALIDATION.md#不同工具规模的召回表现)中，200 个工具、1,772 条已知意图样本下，BM25 与 BGE 融合的 Recall@8 为 **99.10%**，预热后插件查询 P95 为 **5.16 ms**。该测试不包含 LLM 或最终执行决策。

在 9 套意图库的 202,149 组离线跨意图对照中，携带历史状态和独立识别得到相同的意图、动作及参数。仅纳入独立识别命中标注意图的样本。该结果衡量历史状态的干扰，不能推算线上准确率。

[MIT License](LICENSE)
