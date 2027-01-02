> **历史快照** · 本文记录当时的设计或实验。当前用法见 [项目首页](../../README.md) 和 [API](../API.md)。

# 槽位抽取与规范化（2026-12-13）

> 本文保留早期规范化实验和 v0.6.1 结论。当前语义抽参、强格式校验与默认值约束请见 [PIPELINE](previous-PIPELINE.md#语义参数与插件契约) 和 [API 附录 A](../API.md#附录-a-意图与槽位字段)。
## 诊断（动手前，规则后端，三场景标注集）

| 场景 | clarify 构成 | gold 槽位 | 主要缺槽 |
|---|---|---|---|
| 语音助手 124 条 | 13 条全是缺槽，0 歧义 | 44/50 | song 9、city 2、time 2 |
| 通用 Agent 102 条 | 54 条中 53 缺槽、1 歧义 | 21/22 | from/to_city 各 8、query/task/text 各 7 |
| 垂域客服 100 条 | 29 条中 28 缺槽、1 歧义 | 14/16 | order_id 各意图合计 23、new_address 6 |

结论：

1. **clarify 几乎全是缺槽，不是歧义或低置信**（95/96）。意图层已不是
   瓶颈；缺的多为自由文本槽（歌名、搜索词、任务描述、城市），规则
   本来就抽不出来，要靠 LLM 或多轮追问——这部分行为是对的。
2. **gold 槽位标注稀疏**（通用 102 条只标 22 个槽值），
   slot_precision 低主要是标注不穷举，不是多抽。规则预测槽位中
   真正的错误值（wrong）三场景为 0，问题是漏抽与值形态。
3. **值形态不可直接用**：日期是「明天」、时间是「下午3点」、音量是
   字符串 "50"——工具参数要 ISO 日期、24 小时时间、数字。规范化
   此前完全缺失，调用方每个都要自己写一遍。
4. 类型化槽位（日期/时间/数量/金额）此前靠手写 pattern，且 pattern
   容易只捕获半截（如提醒时间 pattern 先命中「下午」而非「下午3点」）。

## 设计

- `SlotSpec.type`：string（默认）/ number / integer / money / date /
  time / datetime / enum / boolean。**只有声明了 type 的槽位被
  规范化**；未声明槽位行为与之前逐字一致，旧 taxonomy 与 gold 不受影响。
- 规范化形态：number/money → int/float（三百块→300、¥1,200→1200、
  3.5万→35000）；integer → int（两个人→2）；date → YYYY-MM-DD
  （明天/下周五/下个月1号）；time → HH:MM（下午三点→15:00、
  晚上8点半→20:30）；datetime → YYYY-MM-DDTHH:MM，纯日期输入保留
  YYYY-MM-DD（不发明粒度），纯时间锚定参考日期；boolean → True/False；
  enum → choices 原值。
- 相对日期需要参考时间：`Engine(now_fn=...)` 可注入，默认本地当前
  时间；评估脚本固定 `FIXED_NOW=2026-12-13 09:00`，gold 相对日期
  按此标注，保证可复现。
- 契约：`result.slots` 给规范化值；`result.slots_raw` 给原话片段，
  **只收录规范化改变了值的槽位**。`next_state` 只存规范化值
  （规范化幂等，state 回流再规范化无副作用）；slots_raw 是单轮信息。
- 规则提取的值无法转换为声明类型时留空，缺少必填参数则追问。
- 抽取：typed 槽位无 pattern 时自动获得类型抽取器；pattern 优先，
  pattern 未命中或转换失败时留空。数字抽取排除日期/时间
  表达式内部的数字（下周五≠5 人、2026≠数量）。
- LLM：prompt 中槽位带类型，typed 槽位要求返回
  `{"raw": 原话片段, "value": 规范化值}`；引擎校验 raw 逐字出现在
  用户输入中，并优先用自己的解析器从 raw 重新规范化（不信任模型
  算术）。无 raw 时，规范化值必须能被引擎从原文抽出同一值才保留。
- 多轮补槽：用户补的值同样规范化（整句 typed 填充 + 结构化抽取）。
- 导入器：JSON Schema `type`/`format` 推断槽位类型
  （integer/number/boolean、format date/date-time/time、enum）。

## 场景更新

- 语音：level=integer、闹钟 time=datetime、city/device/action/
  direction=enum；gold 更新为规范化值（level 50、闹钟 ISO 时间）。
- 通用：导入器推断 max_results/passengers=integer；enrichment 声明
  book_flight.date=date、check_calendar.date=date、
  create_reminder.time=datetime、target_language=enum；gold 日期
  更新为 ISO。提醒时间 pattern 修正为捕获完整时间表达。
- 垂域：无日期/数量/金额槽位（order_id 为字符串），不声明 type，
  行为不变。

## 结果（规则后端，固定参考时间）

| 场景 | accuracy | unknown | slot_recall | slot_precision |
|---|---|---|---|---|
| 语音助手 | 0.952（不变） | 14/14 | 0.880（不变） | 0.898（不变） |
| 通用 Agent | 0.941（不变） | 24/24 | 0.955（不变） | 0.512（原 0.538） |
| 垂域客服 | 0.920（不变） | 17/17 | 0.875（不变） | 0.583（不变） |

通用 slot_precision 微降是类型抽取多抽了正确但未标注的槽
（日历日期、提醒时间、机票一张→passengers=1），gold 不穷举，
按既有口径与 recall 一起读。action 分布三场景不变。

## 落地结论（v0.6.1）

上文的类型化槽位与规范化已落地；此后抽参演进为分层抽参
（六步级联 Step 3，见 [PIPELINE.md](previous-PIPELINE.md)）：工具锁定后才
抽参——规则五类（枚举/ID/日期时间/金额数量/pattern）先填，
未提及必填槽零 LLM 追问，提及但规则抽不出才用单 schema LLM
填参（null 即追问，绝不回头重选工具）。每槽记录来源
`slot_sources`（rule/entity/llm/user_clarify + raw_span），LLM
填参过硬校验（类型/枚举/范围/原文跨度），schema 默认值不算
已填（除非 `allow_default`）。Span 掩码与自由文本全句守卫防
槽位污染；同类实体纠正（「不是北京是上海」）单槽原子覆盖。
