# 多意图提取与跨意图引用

配置 `Engine(taxonomy, recognizer=backend, escalate_multi=True)`。默认关闭。
开启后，常规新请求由主后端一次判断单意图或多意图，并提取参数。规则命中与粗筛的工具直达
改为提名，因此部分无参指令也会调用模型。明确的会话控制、固定工具补槽和闲聊短路仍走原路径。
单意图候选未命中时仍可按插件规则扩容一次。可用 `max_llm_calls=1` 限制内置模型调用。

## 可运行示例

下面用本地回调模拟模型，替换为自己的 `chat` 即可接入真实服务。

```python
import json
from intentkit import Action, Engine, IntentSpec, LLMRecognizer, SlotSpec, Taxonomy

taxonomy = Taxonomy([
    IntentSpec(name="weather", description="查天气", slots=[
        SlotSpec("city", required=True, inheritable=True)]),
    IntentSpec(name="hotel", description="查酒店", slots=[
        SlotSpec("destination", required=True, inheritable=True)]),
])

def chat(system, user):
    return json.dumps({"multi": True, "intents": [
        {"intent": "weather", "text": "查北京天气", "confidence": 0.96,
         "slots": {"city": "北京"}},
        {"intent": "hotel", "text": "再看那里的酒店", "confidence": 0.94,
         "refs": {"destination": {"from": "1.city", "raw": "那里"}}}
    ]})

engine = Engine(taxonomy, recognizer=LLMRecognizer(chat),
                escalate_multi=True, max_llm_calls=1)
result = engine.recognize("查北京天气，再看那里的酒店")
assert result.action is Action.ESCALATE
assert result.intents[1].slots == {"destination": "北京"}
assert result.metadata["llm_calls"] == 1
```

## 插件契约

自定义后端在 `recognize` 或 `recognize_async` 中返回 `StageResult(intents=[...])`，
数组元素与示例中的字典相同。非空列表自动表示多意图。仅做检测的插件返回 `multi=True` 时仍可升级，
但没有结构化子项。插件可从 `request.metadata.get("_escalate_multi")` 判断本轮是否启用。

- 每项包含 `intent`、`text`、`confidence`、可选的 `slots` 和 `refs`。
  `text` 必须是原话中按顺序出现、互不重叠的连续片段。允许重复工具。
  类型槽位可写为 `{"raw":"两个小时","value":2}`。引擎只在该片段中校验直接给出的参数。
- 同轮引用使用从 1 开始的原始序号，如 `1.city`。只能引用前面已经核实的直接值，不能引用
  默认值、其他引用或未执行的工具结果。引擎校验引用原话、字段类型、单位与目标约束。
  不明确共享的参数留空。引用来源见 `slot_sources[field]["ref"]`。
- 同轮并列省略仅接受一种保守情况。后一片段只含连接词和工具标签或关键词，模型明确重复
  前一项同名字段的原值或显式引用该字段并引用包含该值的原文，且两个工具都是低风险、两个字段都是允许继承的普通文本时，
  才可复用上一项的直接证据。省略字段、存在冲突或另有明确引用时，不自动补猜。
- 跨轮时，宿主把上一次单意图执行决策的 `next_state` 原样传回。源字段和目标字段都需
  `inheritable=True`，有效期 300 秒，并受会话有效期和白名单限制。
  例如“订去那里的机票”可返回
  `{"intent":"flight","confidence":0.95,"refs":{"destination":{"from":"previous.city","raw":"那里"}}}`。
  在单意图插件结果上用 `StageResult(..., refs=...)`。模型只需引用可用字段名，
  真实值由框架从状态读取。不要为金额、鉴权凭证等敏感字段开启继承。

## 宿主接手

- 复合请求顶层为 `ESCALATE`，`intent=None`、`slots={}`、`next_state={}`。
  `result.intents` 按原话顺序保留通过范围和证据检查的子项。
  缺参提示 `CLARIFY`，风险确认提示 `CONFIRM`，其余交接项为 `ESCALATE`。
  这些提示不会自动创建会话或授予执行权限。
- `result.candidates` 仅提供不带参数的工具建议。未知、被禁止、超出候选范围或片段无效的子项
  会被过滤，数量受 `max_stage_candidates` 限制。宿主应结合原话核对遗漏，不要把序号当幂等键。
- `Dispatcher` 只调用一次规划器或兜底处理器。宿主负责参数追问、业务授权、确认、执行顺序、
  结果回填和后续状态。例如“查最近订单，再把它退掉”，订单号必须由宿主查询得到，退款前仍需确认。
