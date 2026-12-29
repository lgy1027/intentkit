# 参数提取、规范化与冲突处理

`SlotSpec` 定义每个参数的提取线索、类型和约束。工具需要哪些字段由业务定义决定。字段名本身不会开启手机号、订单号等专用解析器。

## 声明参数

| 参数 | 建议 |
|---|---|
| 订单编号 | `type="string"` 配合 `pattern`，保留前导零 |
| 人数和时长 | `type="integer"`，声明 `unit` 和上下界。同一句内有多个数字时，用明确的捕获组绑定 |
| 日期时间 | `date`、`time`、`datetime`，相对日期由 `Engine(now_fn=...)` 提供计算基准 |
| 金额 | `money`，结合单位、范围及风险确认。宿主负责币种和结算精度 |
| 枚举 | `choices` 声明规范值，`choice_aliases` 从规范值映射到口语别名 |
| 开关 | `boolean`，检查否定表达和当前字段归属 |
| 自由文本 | `free_text=True` 允许定向追问时接受明确短答。复杂表达可交给语义后端 |

完整字段与默认值见 [API 附录 A](API.md#附录-a-意图与槽位字段)。

## 可运行示例

```python
from datetime import datetime
from intentkit import Engine, IntentSpec, SlotSpec, Taxonomy

reserve = IntentSpec("reserve", "预订会议室", examples=["明天预订会议室"], slots=[
    SlotSpec("date", type="date", required=True),
    SlotSpec("people", type="integer", required=True, minimum=1,
             pattern=r"(\d+)人", unit="人"),
])
engine = Engine(Taxonomy([reserve]), now_fn=lambda: datetime(2026, 1, 1))
first = engine.recognize("明天预订会议室")
assert first.missing_slots == ["people"]
second = engine.recognize("4人", state=first.next_state)
assert second.slots == {"date": "2026-01-02", "people": 4}
```

## 如何判断一个值能否使用

1. 本地规则按照模式、枚举和类型提取。无法可靠分配给多个字段的同一片段会被舍弃，定向追问可优先选择正在询问的字段。
2. 主后端提供的值需要通过原文核对、类型和约束检查。语义后端未提供的语义字段不会随意用整句补齐。详细约定见[插件契约](PIPELINE.md#语义参数与插件契约)。
3. 同意图继承只填空缺。显式改口或明确重述时，本轮有证据的参数可以替换旧值。普通补槽保护已有值。待确认时更换参数必须重新确认，见[多轮会话](MULTI-TURN.md)。
4. 仅在 `allow_default=True` 且默认值通过校验时才采用默认值。`requires_any_of` 可要求某字段出现时还需至少一个伴随字段。缺少必要信息时查看 `missing_slots`。

`slots` 保存规范值，`slots_raw` 可能只包含部分原始片段，`slot_sources` 记录可用的来源信息。不要依赖每个字段都同时存在于这三份数据中。
