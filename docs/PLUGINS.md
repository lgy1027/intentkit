# 识别器与插件选型

先用 `Engine(taxonomy)` 跑通规则基线。需要理解自由表达时接入主后端。工具较多或候选描述占用过多模型输入时，再比较不同召回方案。以下示例面向仓库源码，不需要联网。

## 三个接入位置

| Engine 参数 | 默认行为 | 插件需要做什么 |
|---|---|---|
| `fast_path` | 内置 Rule，显式传 `None` 关闭 | 用 `recognize` 生成候选，用 `accepts` 判断证据是否充分。还用于多轮换题探测 |
| `coarse_retriever` | 关闭 | 限定主后端可见范围，或给出直达建议。配置后即使工具较少也可能运行 |
| `recognizer` | 关闭 | 选定意图，可同时返回参数和原文证据。复杂补槽可提供 `fill_slots` |

识别器接收 `RecognitionRequest` 和 `Taxonomy`，返回 `StageResult`。有些还支持 `recognize_async`。宿主只根据 `Engine` 返回的顶层动作判断下一步。插件的直接命中仍受权限、风险和参数检查约束。

## 八种实现

| 实现 | 适用情况 | 最小装配与限制 |
|---|---|---|
| `RuleRecognizer` | 固定指令、正则和关键词 | `RuleRecognizer()`。默认分数线 0.90、分差 0.08，关键词单独直达默认关闭 |
| `LLMRecognizer` | 选工具和语义抽参 | `LLMRecognizer(chat=chat_fn)`。回调接收两个字符串，返回 JSON 文本。异步可传 `async_chat` |
| `BM25Recognizer` | 工具名、术语或关键词辨识度高 | `BM25Recognizer(top_k=8)`。纯本地，工具候选不直达。满足条件时可判定闲聊 |
| `EmbeddingRecognizer` | 同义改写、词面重叠少 | `EmbeddingRecognizer(embed, top_k=8)`。宿主提供批量向量回调，低分排名仍可用于收窄 |
| `SetFitRecognizer` | 标签稳定且已有训练产物 | `SetFitRecognizer(artifact_dir=path, router_mode="shadow")`。目录推理需 ONNX Runtime 和匹配的编码器、词表及分类头 |
| `DecisionModelRecognizer` | 接入独立分类服务 | `DecisionModelRecognizer(client)`。可用于粗筛或主后端。默认允许历史，不发送会话状态 |
| `FusionRecognizer` | 希望同时保留词法和语义证据 | `FusionRecognizer([bm25, vectors], top_k=8)`。并行调用同步子插件，按排名融合，只提名 |
| `CascadeRecognizer` | 先廉价判断，必要时再精排 | `CascadeRecognizer([Stage(first), Stage(second)])`。默认独立判断，用 `input_scope="previous"` 继承上游范围 |

规则、LLM 从 `intentkit` 导入，其余六种及 `Stage` 从 `intentkit.recognizers.plugins` 导入。完整阈值和返回字段见 [API](API.md#52-粗筛插件契约)。更换模型时用自己的标注集重测阈值。

## 可运行的混合召回与精排

这个例子使用合成向量和固定回调，验证候选传递。三个工具中先召回两个，决策模型选一个，再由主后端复核。真实部署可分别替换 `embed`、`client` 和 `chat`。

```python
import json
from intentkit import Action, Engine, IntentSpec, LLMRecognizer, Taxonomy
from intentkit.recognizers.plugins import (
    BM25Recognizer, CascadeRecognizer, DecisionModelRecognizer,
    EmbeddingRecognizer, FusionRecognizer, Stage,
)

catalog = Taxonomy([
    IntentSpec("weather", "天气预报"),
    IntentSpec("rain", "降雨提醒"),
    IntentSpec("music", "播放歌曲"),
])

def embed(texts):
    return [[1.0, 0.0] if "天" in t or "雨" in t else [0.0, 1.0] for t in texts]

seen = []
def client(state, questions):
    seen.append(set(questions["intent"]["criteria"]))
    return {"intent": {"probabilities": {"weather": 0.96, "rain": 0.04}}}

calls = []
def chat(system, user):
    calls.append(user)
    return json.dumps({"intent": "weather", "confidence": 0.98})

fusion = FusionRecognizer([BM25Recognizer(), EmbeddingRecognizer(embed)], top_k=2)
router = CascadeRecognizer([
    Stage(fusion),
    Stage(DecisionModelRecognizer(client, top_k=1), input_scope="previous"),
], review_only=True)
engine = Engine(catalog, fast_path=None, coarse_retriever=router,
                recognizer=LLMRecognizer(chat), retrieval_min_tools=1)
engine.warmup()
result = engine.recognize("天气预报")
assert seen == [{"weather", "rain", "unknown"}]
assert len(calls) == 1
assert result.intent == "weather" and result.action is Action.EXECUTE
```

示例禁用规则，避免命中后提前返回。`review_only=True` 仅限制当前级联的工具结论。若精排失败，级联可保留前一阶段的两个候选，因此下游收到的候选数可能超过精排配置的 1。实际候选范围见[数据流](PIPELINE.md#候选如何传递)。

## 接入前的检查

- **外部调用**。为向量和决策回调设置超时。Fusion 每个实例最多同时运行四个任务，子插件需要支持并发。建议先比较 [Recall@K 和 P95](VALIDATION.md#不同工具规模的召回表现)，再决定是否增加精排。
- **数据范围**。自定义插件先用 `request.allows(name)` 过滤，再截取 Top-K。`DecisionModelRecognizer` 的 `client(state, questions)` 接收原话或含上下文的对象，按需关闭 `include_history`。日志脱敏与模型输入分开配置。
- **训练产物**。SetFit 的 `off` 跳过模型，`shadow` 记录预测并返回低置信结论，`active` 参与路由。工具集漂移时旧分类头无法识别新增类别。先核对[产物格式](API.md#61-setfit-产物包)和[旁路验证](SHADOW.md)。
- **目录更新**。BM25 和 Embedding 支持 `prepare(taxonomy)`，Fusion 和 Cascade 将调用传递给子插件。SetFit 的模型加载和训练不属于这项预热。见[工具热更新](USAGE.md#工具热更新)。
