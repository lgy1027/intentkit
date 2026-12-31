# 使用指南

先运行[首页示例](../README.md)。它不需要模型或外部服务。本页介绍从工具定义到接入模型的最短路径。参数默认值统一见 [API 配置参考](API.md#4-配置参考)。

## 安装和加载

在仓库根目录执行 `python -m pip install -e .`。开发和测试使用 `python -m pip install -e ".[dev]"`。可选 SetFit 运行时使用 `python -m pip install -e ".[setfit]"`。

```python
from intentkit import Engine, Taxonomy

catalog = Taxonomy.load("examples/validation/assistant/intents.json")
engine = Engine(catalog)
result = engine.recognize("查提醒", allowed_intents=["list_reminders"])
assert result.intent == "list_reminders"
print(result.action.value, result.slots)
```

从其他目录启动时请使用实际文件路径。`Taxonomy.from_dict(data)` 接收字典，`save_json(path)` 写入 JSON。

## 从已有工具生成定义

```bash
intentkit import tools.json -o intents.json
intentkit lint intents.json
```

导入器支持常见 function 和 MCP 工具描述。检查生成结果里的 `tool`、`risk`、必填字段、类型和导入警告。为相近意图补充能区分边界的说法，为缺失参数设置用户能理解的 `prompt`。先在一份新文件上检查结果，再替换业务配置。

| 命令 | 使用时机 |
|---|---|
| `intentkit import` | 导入工具描述，生成意图定义草稿 |
| `intentkit lint` | 检查意图之间的相似性和定义质量 |
| `intentkit enrich` | 通过配置的模型补充示例、关键词等，使用前确认输入适合发送 |
| `intentkit eval` | 对标注集运行离线评估 |
| `intentkit report` | 分析日志，检查候选路由效果 |

各子命令支持 `--help`。更多输入格式和退出码见 [API](API.md)。

## 接入模型

模型由宿主提供。同步回调接收系统提示和用户消息，返回字符串。以下用固定响应验证接线，实际部署时替换 `chat`。

```python
import json
from intentkit import Action, Engine, IntentSpec, LLMRecognizer, SlotSpec, Taxonomy

def chat(system, user):
    return json.dumps({"intent": "weather", "confidence": 0.97,
                       "slots": {"city": "北京"}})

weather = IntentSpec("weather", "查询天气", slots=[
    SlotSpec("city", required=True, free_text=True)
])
engine = Engine(Taxonomy([weather]), recognizer=LLMRecognizer(chat))
result = engine.recognize("北京天气怎么样")
assert result.action is Action.EXECUTE
assert result.slots == {"city": "北京"}
```

`LLMRecognizer(async_chat=...)` 支持异步回调，使用 `await engine.recognize_async(text, state=state, timeout=3.0)`。同步入口需要同步回调。`timeout` 是异步调用的整轮时间预算。超时不会强制停止已经在线程中运行的同步代码。

## 选择识别路径

先按[插件选型表](PLUGINS.md)选择实现，再用业务样本比较召回率和延迟。

- 只配置意图库时使用本地规则。`fast_path=None` 禁用规则快通道，也会影响多轮切换判断。
- 配置主后端后，有必填参数的工具通常先被提名，再交主后端判断。无参工具仍可能直达。
- 工具较多时可注入 `coarse_retriever`。先看候选召回和延迟，再决定是否收窄候选。详见[识别流程](PIPELINE.md)和[影子评估](SHADOW.md)。
- 需要处理复合请求时，使用支持该契约的主后端并开启 `escalate_multi=True`。见[多意图交接](MULTI-INTENT.md)。

## BM25 与 Embedding 混合召回

工具既有固定术语又有同义表达时，可以用 `FusionRecognizer` 并行查询两路，
再将去重后的 Top-K 交给主后端。下面用本地向量回调演示装配，接入时替换为实际编码器。

```python
from intentkit import Engine, IntentSpec, RecognitionRequest, Taxonomy
from intentkit.recognizers.plugins import BM25Recognizer, EmbeddingRecognizer, FusionRecognizer

def embed(texts):
    return [[1.0, 0.0] if "天气" in t or "下雨" in t else [0.0, 1.0] for t in texts]

catalog = Taxonomy([IntentSpec("weather", "查天气"), IntentSpec("music", "播放音乐")])
fusion = FusionRecognizer(
    recognizers=[BM25Recognizer(top_k=10), EmbeddingRecognizer(embed, top_k=10)],
    top_k=8,
)
stage = fusion.recognize(RecognitionRequest("会下雨吗"), catalog)
assert stage.top().intent == "weather"
assert stage.decision == "gray_zone"
```

已有主后端 `backend` 时，使用
`Engine(catalog, coarse_retriever=fusion, recognizer=backend, retrieval_min_tools=1)`。
示例只有两个工具，因此将启用门槛降到 1。默认门槛为 8。
各路都会运行，适合关注候选召回率的场景。希望前级命中后跳过后续调用时使用
`CascadeRecognizer`。接入前用业务样本比较 Recall@K、延迟和向量调用成本。

## 先召回再精排

完整可运行的示例见[插件指南](PLUGINS.md#可运行的混合召回与精排)。以下配置接在上面的向量示例之后。由宿主提供 `decision_client` 和 `chat_fn`，前者返回意图概率，后者负责最终识别。示意代码不调用外部服务。

```text
from intentkit import Engine, LLMRecognizer
from intentkit.recognizers.plugins import (
    BM25Recognizer, EmbeddingRecognizer, FusionRecognizer,
    CascadeRecognizer, DecisionModelRecognizer, Stage,
)

fusion = FusionRecognizer([BM25Recognizer(top_k=20),
                           EmbeddingRecognizer(embed, top_k=20)], top_k=15)
router = CascadeRecognizer([
    Stage(fusion),
    Stage(DecisionModelRecognizer(decision_client, top_k=5), input_scope="previous"),
], review_only=True)
engine = Engine(catalog, fast_path=None, coarse_retriever=router,
                recognizer=LLMRecognizer(chat_fn), retrieval_min_tools=1)
```

精排最多看到 15 个工具和一个 unknown 选项。精排成功后最多 5 个工具交主后端，精排失败时沿用上游候选。没有可用候选时跳过精排。启用收窄且无规则提名时，空候选触发兜底。

默认情况下，规则直达可能跳过粗筛，规则提名也可能占用一个候选席位。示例禁用规则并将粗筛门槛设为 1，方便验证范围。上下文短路仍然有效。级联内部每阶段默认最多保留 16 个候选，最终范围还受引擎上限约束。

## 工具热更新

宿主发现工具增删或定义变化时调用 `engine.reload(tools=tools)`，传完整清单。维护手写意图库时用 `engine.reload(taxonomy=catalog)`。新请求使用新快照，处理中请求沿用原快照。跨进程发布由宿主协调。
新增工具需校准后才能解除直接执行限制。仅用户权限变化时传入本轮白名单即可。详见 [API](API.md#35-状态热更新多租户)。

配置 BM25 或 Embedding 后，热更新会在发布前自动准备索引，Fusion 和 Cascade 会把准备请求传给子插件。首次启动仍按需加载。希望在接收流量之前完成首次建索引时，可在启动阶段调用一次 `engine.warmup()`。

Embedding 按文本复用仍在内存中的工具向量。只删除工具时，无需重新编码其余已缓存的文本。更改描述或示例时只编码未命中的文本。首次建库、缓存已释放或更换编码器时仍需编码。模型升级请新建识别器，避免复用同一回调背后已经改变含义的向量。

使用远程向量服务时，请在回调中设置超时。准备索引耗时计入同步的 `reload()`，准备失败会抛出 `ReloadError` 并继续使用原快照。每次用户查询仍需编码当前输入。

## 排查识别结果

| 现象 | 先检查 |
|---|---|
| 一直追问 | `missing_slots`、当前参数约束、`clarify_question` 和上一轮状态 |
| 上一轮丢失 | 是否覆盖保存状态、密钥和命名空间是否一致、`metadata` 中的重置原因 |
| 规则命中仍然调用模型 | `rule_fast_path`、必填槽、语义参数、多意图开关以及新增意图是否待校准 |
| 候选有目标工具却无法执行 | 顶层动作、候选权限、风险策略及 `trace` |

下一步阅读[宿主接入](INTEGRATION.md)、[多轮对话](MULTI-TURN.md)和[验证方法](VALIDATION.md)。
