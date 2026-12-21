# intentkit 新特性（0.6.4）

intentkit 是一个通用意图识别框架：**一句话进来，结构化决策出去**——
意图、槽位、置信度，以及下一步动作
`execute / clarify / confirm / fallback / human`。
它服务通用 Agent、语音助手和各类垂域 Agent；框架通用，场景差异只落在
配置和数据上，不落在代码上。核心零依赖，Python ≥ 3.10。

框架本身无状态：调用方把每轮返回的 `result.next_state` 存下来，
下一轮原样传回 `state=`。意图定义在框架里，工具定义在外面，
中间由调用方做一层薄映射——意图是用户想干什么，工具是系统怎么干，
两者不是一一对应的。

本文按能力逐项说明各版本特性（当前 v0.6.4）：每项先讲
**解决什么问题**，再给**最小代码示例**，最后写清
**适用边界 / 代价**。章节标题标注版本归属：§1–§10 为 0.3.0
基线能力，文末依次是 0.4.0 生产级边界层与 0.5.0 六步级联、
0.6.0 SetFit 前置路由、0.6.1 扩容出口与实体纠正，文末另有
0.6.2–0.6.4 的可观测与结构性修复。注意 0.5.0
起运行时架构已翻转为级联流水线（LLM 只兜底），§1 的「四步」
是 0.3.0 时的形状，现行六步见文末 0.5.0 节与
[PIPELINE.md](PIPELINE.md)。
更完整的契约与流程见 [README](../README.md)、
[设计文档](DESIGN.md) 与 [接口文档](API.md)；八场景验证的
完整报告见 [VALIDATION-8-SCENARIOS.md](VALIDATION-8-SCENARIOS.md)。

下文示例共用两个约定，不再重复定义：

- `taxonomy` 是已加载的意图定义（`Taxonomy.load("intents.json")`
  或 `Taxonomy.from_dict({...})`，格式见 README「意图定义」节）；
- `chat_fn` 是任意聊天模型包一层后的函数，签名
  `(system_prompt, user_prompt) -> str`。框架不 import 任何模型 SDK。

## 1. 规则 + LLM 双后端（0.3.0）

### 解决什么问题

确定性指令（「查订单 AB123456」「我要退款」）不该每条都花一次模型调用，
但口语长尾（省略、错别字、换说法）规则又覆盖不了。
0.3.0 时识别是固定四步：上下文检查 → 规则快通道 → 主后端 →
决策策略。规则无歧义命中就直接定，拿不准才落到 LLM 主后端，
一次调用返回意图排名 + 槽位。（0.5.0 起翻转为六步级联：
会话短路 → 精确规则 → 粗筛 Top-K → 分层抽参 → LLM 只看
Top-K 兜底 → 执行门，见文末 0.5.0 节；本节的双后端装配
方式不变，`recognizer=` 仍是 LLM 兜底的入口。）冷启动零数据时只靠意图描述就能识别；
高频确定性指令则走毫秒级快通道，零 token 成本。

决策策略与后端分离：置信度 + margin + 槽位完整性 + 风险 → action。
**高风险意图默认一律 `confirm`**，置信度再高也不直接 execute——
置信度量的是「听懂没有」，不是「能不能动手」。

### 最小示例

```python
from intentkit import Engine, LLMRecognizer, Taxonomy

taxonomy = Taxonomy.from_dict({"name": "demo", "intents": [
    {"name": "play_music", "description": "播放指定的歌曲或歌手",
     "examples": ["我想听歌"], "keywords": ["听歌"],
     "slots": [{"name": "song", "required": True, "free_text": True,
                "prompt": "想听什么歌?"}]},
    {"name": "apply_refund", "description": "申请退款", "risk": "high",
     "examples": ["我要退款"], "keywords": ["退款"],
     "slots": [{"name": "order_id", "required": True,
                "pattern": "[A-Z]{2}\\d{6}", "prompt": "请提供订单号"}]},
]})

# 只用规则后端:零依赖、零成本,覆盖确定性指令
engine = Engine(taxonomy)
r = engine.recognize("我要退款，订单AB123456")
# apply_refund / confirm(高风险一律确认) / {"order_id": "AB123456"}

# 接 LLM 主后端:规则先行,拿不准才调模型
engine = Engine(taxonomy, recognizer=LLMRecognizer(chat_fn))
r = engine.recognize("刚买的东西不想要了，能退吗")
```

快通道也可以注入自定义实现或关闭：`Engine(taxonomy, recognizer=..., fast_path=None)`
表示每轮都走主后端。预授权部署若要关掉高风险必确认，
用 `DecisionPolicy(high_risk_always_confirm=False)` 回到旧的
`high_risk_threshold` 置信度线（`from intentkit import DecisionPolicy`，
以 `Engine(taxonomy, policy=...)` 传入）。

### 适用边界 / 代价

- 规则档在近义意图密集、工具数大的场景覆盖不了口语长尾，
  定位是高频意图的成本 / 延迟优化，不是主力（验证数字见文末）。
- LLM 档每条约 1 秒级延迟并产生 token 成本；意图描述写清边界
  （含「不含什么」）是识别质量的前提。
- 槽位有 grounding 校验防 LLM 幻觉，用户输入有 prompt 注入隔离；
  但模型输出仍需靠评估集回归，不能只看单条演示。

## 2. 两级路由（大 taxonomy 的 prompt 瘦身）（0.3.0）

### 解决什么问题

意图数涨到 40 个时，扁平的意图清单占每次 LLM 调用的大头
（验证规模约 4000–6000 prompt token）。两级路由先用一份瘦身的
分组名单选组，再只带组内意图的完整描述 / 示例 / 槽位选意图，
把 prompt 压下来，同时让近义意图在第二级能看到边界对照。

分组来自意图的 `group` 字段（工具导入器会透传工具清单的
`group` / `category`）；没写的意图按名称 / 描述 / 关键词 / 示例
确定性自动聚类。路由器拿不准时并上第二组；路由器判 unknown /
低置信、或第二级 top 为 unknown / 低置信，一律回退全量清单 prompt——
路由只可能在难例上多花一次调用，不会静默把答案窄掉。
对话上下文指向的意图（改口 / 指代）永远进第二级子集。

### 最小示例

```python
from intentkit import Engine, LLMRecognizer, RuleRecognizer

# 默认 routing="auto":taxonomy ≥ 16 个意图时自动两级路由,
# 小 taxonomy 走原扁平路径,契约不变,路由决策写进 trace
engine = Engine(taxonomy, recognizer=LLMRecognizer(chat_fn))

# 强制开 / 全关
LLMRecognizer(chat_fn, routing="two_stage")
LLMRecognizer(chat_fn, routing="off")

# 规则档可 opt-in 按组缩小全量打分范围(精确/正则命中永不窄掉)
engine = Engine(taxonomy, recognizer=LLMRecognizer(chat_fn),
                fast_path=RuleRecognizer(group_narrowing=True))
```

意图定义里显式写组（可选，不写则自动聚类）：

```json
{"name": "apply_refund", "description": "申请退款", "group": "售后"}
```

### 适用边界 / 代价

- 收益随 taxonomy 规模增长；< 16 个意图默认不路由，没有收益也没有代价。
- 难例回退全量 prompt 时多一次调用，延迟敏感部署可 `routing="off"`，
  或只对大 taxonomy 开。
- 八场景验证中 prompt token 约 -45.1%、准确率差 ≤ 0.004（见文末表）。

## 3. 多轮上下文：补槽 / 改口 / 指代 / 取消 / 确认 / 话题切换（0.3.0）

### 解决什么问题

真实对话里用户很少一句话说全：「想听歌」→「晴天」是歌名；
「改成 24 度」要继承上一意图和槽位只改一处；
「就订第一家」接的是上一轮的歧义追问；
「不用了，已经交了」是取消，不能被吞成槽值；
确认环节用户会说「订吧」也会说「太贵了不订了」；
聊到一半「先查天气」，原流程要能挂起、之后恢复。
这些都由上下文检查在调模型之前处理，不花模型调用。

### 最小示例

调用方只做一件事：存 `next_state`，下一轮原样传回。

```python
r = engine.recognize("我想听歌")
# play_music / clarify / "想听什么歌?"
r = engine.recognize("晴天", state=r.next_state)
# play_music / execute / {"song": "晴天"}

r = engine.recognize("我要退款，订单AB123456")
# apply_refund / confirm
r = engine.recognize("确认", state=r.next_state)   # 确认后才 execute
```

各现象的处理口径：

| 现象 | 例子 | 处理 |
|---|---|---|
| 补槽 | 「想听歌」→「晴天」；「客厅26度」 | 自由文本整句作槽值；typed + 自由文本混合槽一次补齐 |
| 改口 | 「改成24度」 | 继承上一意图 + 槽位，只更新变更槽；高风险重新确认 |
| 指代 | 「就订第一家」「第二个」 | 接歧义追问的候选序数 |
| 取消 | 「不用了，已经交了」 | 取消优先于自由文本填槽；但歌名《算了》仍是槽值 |
| 确认 / 拒绝 | 「确认下单」「订吧」/「太贵了不订了」 | 待确认回复在上下文层判定，拒绝只取消该意图 |
| 话题切换 | 「先查天气」后「好，提醒定明天9点」 | 原流程挂起，新话题处理完可恢复 |

state 经过不可信通道时（HTTP 请求体、MCP 工具参数、前端回传），
必须给 Engine 传 `state_secret`（或给 wsgi / mcp 适配器设环境变量
`INTENTKIT_STATE_SECRET`），`next_state` 会带 HMAC 签名，
伪造 / 篡改的 state 整包丢弃：

```python
import os
engine = Engine(taxonomy, recognizer=LLMRecognizer(chat_fn),
                state_secret=os.environ["INTENTKIT_STATE_SECRET"])
```

### 适用边界 / 代价

- `next_state` 是不透明值，调用方不要改内部结构；无 `v`、版本不识别
  或带未知顶层键的 state 一律整包丢弃并在 trace 说明，不猜、不升级。
- state 信封（`ns`/`schema_hash`/`exp`/`nonce`，签名整体覆盖）：
  验签与跨命名空间严格拒绝，过期与 schema 漂移平滑重置为首轮，
  高风险确认放行消费 nonce 防重放（默认内存 LRU，可注入共享存储；
  `replay_guard=None` 降级为仅 TTL）。TTL 普通 1800s、待确认 300s。
  `schema_hash` 只含结构契约，追加示例不重置会话。详见 USAGE §7。
- 话题切换探针默认只用规则，不唤醒主后端（等槽位不该每轮花一次
  模型调用）；`Engine(..., probe_with_backend=True)` 可开启，
  代价是等槽轮次也可能调模型。
- 多轮是当前最弱项：八场景多轮剧本整段通过 236/320（73.8%，v0.4 gold 口径修正与多轮修复后），
  剩余失败以槽位对齐为主，复合无连接词漏拆仍是已知短板，见文末。

## 4. 多意图队列 + 残余探针（0.3.0）

### 解决什么问题

一句话多个请求（「查一下上海天气，顺便播报新闻」）若只认一个意图，
其余请求会被静默丢弃。intentkit 按连接词拆段、每段走单意图识别、
结果排队列；无连接词的复合句（「查订单AB123456把这单退了」）
由残余扫描探针兜底：单意图命中将 execute 时扫描未被主意图匹配 /
槽位覆盖的残余文本，发现另一意图的强信号就提议拆分并逐段校验，
校验失败也降级为明示的 clarify / confirm 队列项，绝不静默 execute。

### 最小示例

```python
result = engine.recognize("查一下我的订单AB123456,顺便申请退货AB123456")
# result.intent == "query_order"            (第一个子意图)
# result.intents == [SubIntentResult(query_order, execute, ...),
#                    SubIntentResult(apply_refund, confirm, ...)]
# result.action == confirm, clarify_question 只问退款那件
result = engine.recognize("确认", state=result.next_state)  # 高风险队列推进（裸「好」不确认）
```

`result.intents` 是子结果列表（单意图时只有一个元素，行为不变），
每项有稳定 `id`（可作幂等键）、原文片段、intent / action / slots。
调用方按顺序执行 `execute` 项，遇到第一个 `clarify` / `confirm`
停下问用户；`fallback` 项是明示的未办成项（`metadata["unfulfilled"]`），
不静默丢弃。`Dispatcher.dispatch_all(result)` 按此顺序分发（见第 10 节）。

槽位依赖（「订最便宜的那班」）标 `depends_on` + `pending_slots`，
框架只标记排队；Agent 执行完前置项后注入结果：

```python
result = engine.recognize(
    "好", state=result.next_state,
    metadata={"queue_fill": {sub_id: {"flight_id": "CA1832"}}})
```

### 适用边界 / 代价

- 拆分防过度：强连接词（顺便 / 另外 / 还有 / 然后 / ；）允许一段
  识别失败并明示未办成；弱连接词要求每段都识别出意图，否则回退
  单意图。「查一下天气和新闻」不拆（并列宾语）；条件依赖
  （「如果不下雨就订票」）不拆，规划归 Agent。
- 高风险子意图单独确认，不打包；确认拒绝只取消它自己；
  整句取消取消整个队列；话题切换放弃队列并在 metadata 明示
  `dropped_queue`。
- 残余探针默认开，探针命中信息在 `metadata["residual_probe"]` 与
  trace 里；严格单意图部署可关：
  `Engine(..., residual_probe=False)` 或单次
  `recognize(..., residual_probe=False)`；多意图整体同理用
  `multi_intent=False`。探针防误拆覆盖并列宾语、否定、槽位值内
  关键词等情形，但复合无连接词漏拆仍是已知短板。

## 5. 槽位类型与规范化（0.3.0）

### 解决什么问题

用户说「三百块」「明天下午三点」，工具参数要的是 `300` 和
`"2026-12-14T15:00"`。每个调用方自己写一遍中文数字 / 日期时间
解析既重复又易错。槽位声明 `type` 后，框架把值规范化成工具可
直接用的形态；未声明类型的槽位保持原值不变。

### 最小示例

```json
{"name": "set_reminder", "description": "创建提醒",
 "examples": ["提醒我开会"],
 "slots": [
   {"name": "time", "type": "datetime", "required": true,
    "prompt": "什么时候提醒?"},
   {"name": "amount", "type": "money"},
   {"name": "count", "type": "integer"},
   {"name": "enabled", "type": "boolean"},
   {"name": "level", "type": "enum", "choices": ["低", "中", "高"]}
 ]}
```

类型共九种：`string`（默认）/ `number` / `integer` / `money` /
`date` / `time` / `datetime` / `enum` / `boolean`。规范化形态：

| 输入 | 类型 | `result.slots` |
|---|---|---|
| 三百块 / 3.5万 | money | `300` / `35000` |
| 明天 | date | ISO 日期，如 `"2026-12-14"` |
| 下午三点 | time | `"15:00"` |
| 明天下午三点 | datetime | `"2026-12-14T15:00"` |

`result.slots` 给规范化值，`result.slots_raw` 给原话片段
（只收录被规范化改变的槽位）。相对日期的参考时间用
`Engine(now_fn=...)` 注入（默认本地当前时间），评估时固定它保证可复现：

```python
from datetime import datetime
engine = Engine(taxonomy, now_fn=lambda: datetime(2026, 12, 13, 9, 0))
```

### 适用边界 / 代价

- 只有声明了 `type` 的槽位会被规范化；纯日期输入保留日期粒度，
  不发明时间。规范化失败保留原值并写 trace，不丢槽。
- typed 槽位无 `pattern` 时自动获得类型抽取器，`pattern` 优先；
  工具导入器会从 JSON Schema 的 type / format 推断槽位类型。
- LLM 后端对 typed 槽位返回 `{"raw": 原话片段, "value": 规范化值}`，
  引擎校验 raw 逐字出现并用自己的解析器重新规范化，不信任模型算术。
- 设计与诊断细节见 [SLOT-NORMALIZATION.md](SLOT-NORMALIZATION.md)。

## 6. 自动 enrichment 与门禁分级（full / guarded / exact / off）（0.3.0）

### 解决什么问题

换工具集时失效的只有 taxonomy 数据层：每意图的示例 / 关键词 /
槽位正则都是工具专属的。`import_tools` 只能生成骨架
（名 / 描述 / 槽位），没有示例和关键词时规则快通道什么都认不出，
全部落到 LLM。enrichment 把这一层自动化：LLM 从意图描述生成
示例（默认 10 条，含口语、带槽位值、错别字等配比）/ 关键词 /
结构化槽位正则，并为近义意图对生成区分边界写入描述；
生成结果过交叉校验（重复或高度重叠的示例、其它意图的强信号
关键词、非法 / 过拟合正则一律丢弃并记录），再过分级门禁。

门禁对每条生成示例做留一交叉验证，分清两种失败：弱覆盖
（漏检，无害，流量落到 LLM）与串扰（被识别成别的意图，危险）。
意图字段 `rule_fast_path` 据此分四级：

| 级别 | 存储值 | 含义 |
|---|---|---|
| full | `True` | 通过率 ≥ 0.8 或串扰率 ≤ 1/6，快通道可直接定 |
| guarded | `"guarded"` | 有串扰但能泛化：只认强证据，分数封顶 0.89 低于快通道接受线，必经 LLM 复核 |
| exact | `"exact"` | 串扰且零泛化：只保留剪枝后的精确示例子集与正则 |
| off | `False` | 只走 LLM；残余探针仍能检出它作第二请求 |

### 最小示例

```python
from intentkit import import_tools
from intentkit.tools import enrich_taxonomy, sync_tools

# 全新工具集:导入骨架 -> 自动补全 -> 门禁 -> 上线
taxonomy = import_tools(new_tools)   # MCP / OpenAI function 风格都吃
report = enrich_taxonomy(taxonomy, chat_fn)   # 同 LLMRecognizer 的 chat_fn
print(report.summary())                        # 每意图通过率/丢弃/warning
assert report.gate_passed
taxonomy.save_json("intents.json")

# 增量:加/删工具,只 enrich 新意图,老意图人工素材不动,
# 删掉的工具对应意图一并清理;无 chat_fn 时结构照常同步并 warning
report = sync_tools(taxonomy, new_tools, chat_fn)
```

异步版 `enrich_taxonomy_async` / `sync_tools_async` 约定与
`LLMRecognizer` 一致。并行分块 enrich 后，用
`grade_rule_fast_path(taxonomy)` 对合并结果全量重分级
（块内门禁看不见跨块碰撞）。CLI 走 OpenAI 兼容端点环境变量：

```bash
INTENTKIT_LLM_BASE_URL=... INTENTKIT_LLM_MODEL=... INTENTKIT_LLM_API_KEY=... \
python3 -m intentkit.tools.enrich --tools tools.json \
    --taxonomy intents.json --out intents.json --sync
# 退出码 0=门禁通过,2=门禁未过(文件照写,弱意图已标记/禁用),1=错误
```

### 适用边界 / 代价

- 已有人工 enrichment 的意图默认不覆盖（`only_missing=True`）。
- 门禁验的是「生成素材自洽且不串扰」，不是真实用户说法覆盖率；
  生成示例偏正式、口语长尾覆盖不足时，规则档准确率上不去
  （见文末），真实覆盖要靠日志回流（下一节）。
- enrich 本身要花模型调用（每意图一次量级）；换工具后 LLM 后端
  只看描述即可用，enrich 是为快通道补数据，不是上线前置条件。

## 7. 日志回流闭环（0.3.0）

### 解决什么问题

合成标注集只能当回归基线，真实说法覆盖率靠线上日志补。
闭环五步：记录 → 筛疑似错误 → 人工标注 → 合并评估集 →
回灌 enrich 示例 → 再评估。没有这条回路，规则档的长尾永远补不齐，
LLM 档的错误也不可见地复发。

### 最小示例

```python
import re
from intentkit import Engine, Outcome
from intentkit.tools import JsonlLogSink

# 1. 记录(默认关,零开销;开启即留存用户原文,先定留存策略)
engine = Engine(taxonomy, recognizer=LLMRecognizer(chat_fn),
                log_sink=JsonlLogSink("logs.jsonl"),
                mask_fn=lambda s: re.sub(r"\d", "*", s))  # 可选脱敏
result = engine.recognize(text, state=state,
                          metadata={"session_id": session_id})
# 调用方回传结果:取消/拒绝确认/话题切换只有对话循环层看得见,
# 框架不猜,由调用方或适配器上报
engine.report_outcome(Outcome.USER_CORRECTED, turn_id=result.turn_id,
                      correct_intent="play_music")
```

```python
from intentkit.tools import (load_log, find_suspects, bucket_stats,
    export_annotation, merge_into_dataset, compare_evaluation,
    enrich_candidates, apply_enrich_candidates, load_dataset)

# 2. 筛疑似错误:拒绝确认/取消/转人工/话题切换/用户纠正/
#    correct_intent 与预测不一致/低置信 execute/fallback 后同
#    session 重述;同文本同 state 去重计数
suspects = find_suspects(load_log("logs.jsonl"))
print(bucket_stats(suspects))        # 按意图/错误类型分桶
# 3. 导出待标注(预测预填,出处在 _feedback),人工改 intent/slots
export_annotation(suspects, "annotation.jsonl")
# 4. 合并进评估集(去重,报告新增数),对比合并前后指标
before = load_dataset("dataset.jsonl")
print(merge_into_dataset("annotation.jsonl", "dataset.jsonl"))
print(compare_evaluation(engine, before, load_dataset("dataset.jsonl"))["delta"])
# 5. 已确认说法回灌 taxonomy 示例(经 enrich 串扰过滤),再评估
rows = load_dataset("annotation.jsonl")
print(apply_enrich_candidates(taxonomy, enrich_candidates(rows)).to_dict())
```

每条识别日志含时间、原文、传入 state 摘要与脱敏后的 state
（供离线重放；state 签名 `_sig` 永不入日志）、结果、后端来源、
trace、延迟。核心只定义 `log_sink` 回调协议，不绑文件 IO；
`JsonlLogSink` 是现成的 JSONL 文件实现，sink 抛错不会打断识别。
`mask_fn` 对原文与槽位字符串打码，掩码函数自身抛错时该字段记
`[mask-error]`，不裸奔。

### 适用边界 / 代价

- 开启日志即留存用户原文与槽位值，是数据留存决策：先定留存策略
  与脱敏，再开 sink。日志默认关，关时零开销，
  `report_outcome` 返回 `False` 空转。
- 合并标注后 accuracy 先降是正常的——新增样本正是昨天的错误；
  价值在于它们从此可见地回归，而不是静默复发。
- 未人工确认的预填行不会进 enrich 候选（拿模型自己的猜测当
  示例教不了它）；回灌要过串扰过滤，一轮回灌补不齐长尾。

## 8. 置信度校准（0.3.0）

### 解决什么问题

各后端分数不是同一个量（规则分、余弦、LLM 自报），原始分数
不能直接当概率用，决策策略的阈值也就无从标定。
`intentkit.tools.calibration` 提供 Platt 校准：在标注集上拟合，
之后策略层看到的是校准后置信度。

### 最小示例

```python
from intentkit import Engine, LLMRecognizer
from intentkit.tools import calibration_report, fit_calibrator, load_dataset

dataset = load_dataset("dataset.jsonl")   # JSONL 标注集,格式见 README「评估」
report = calibration_report(engine, dataset)
print(report["ece_before"], report["ece_holdout_after"])  # 校准前后 ECE
print(report["coverage"], report["warnings"])

calibrator = fit_calibrator(engine, dataset)
engine = Engine(taxonomy, recognizer=LLMRecognizer(chat_fn),
                calibrator=calibrator)
```

`calibration_report` 给出校准前后 ECE，含 split-half holdout
（偶数位拟合、奇数位测量），避免只看样本内数字自欺。

### 适用边界 / 代价

- 没传 `calibrator` 时不做校准；默认阈值是占位值，不是标定值，
  要用自己的标注集设线。
- 校准有选择偏差：只拟合后端真正给出预测的样本（上下文硬编码
  分数、规则快通道命中在有主后端时都排除），
  `coverage` / `warnings` 会把收了多少、丢了多少写明。
- 拟合出的校准器只作用于拟合来源的候选，不扭曲其他阶段分数；
  斜率约束 a≥0，反相关数据拟合为常数概率而不是翻转语义。
- 小标注集上拟合只是机制验证，真实校准要靠线上日志。

## 9. 异步 API（0.3.0）

### 解决什么问题

接入 FastAPI / LangGraph 等事件循环宿主时，同步模型调用
（约 1 秒）会堵住事件循环。`recognize_async` 契约与同步版
完全一致（state 签名、槽位规范化、策略、trace 同一份共享实现），
只有主后端调用是真异步。

### 最小示例

```python
from intentkit import Engine, LLMRecognizer

async def chat_fn(system, user): ...        # 任意异步聊天客户端
engine = Engine(taxonomy,
                recognizer=LLMRecognizer(async_chat=chat_fn),
                backend_timeout=3.0)        # 可选:后端默认超时(秒)

async def main():
    result = await engine.recognize_async("我想听歌", state={})
    result = await engine.recognize_async("晴天", state=result.next_state,
                                          timeout=5.0)  # 单次覆盖
    return result
```

### 适用边界 / 代价

- 同步 `chat_fn` 也能在异步路径用：自动 `asyncio.to_thread` 卸载，
  不堵循环；反过来只有 `async_chat` 的识别器不能服务同步
  `recognize()`（引擎降级为规则候选，不崩）。自定义后端实现
  `recognize_async()` 即可被直接 await，只实现同步 `recognize()`
  的后端会被卸载到线程。
- 超时语义：`timeout` 约束每次主后端调用（单次参数 >
  `Engine(backend_timeout=...)` 默认；`timeout<=0` 关闭）。
  超时不抛异常给调用方：本轮降级为规则候选结果，trace 记录
  `backend timeout ...; using fast-path candidates`。
  同步版没有超时（同步调用无法抢占，要在 `chat_fn` / 客户端层设）。
- 取消语义：`CancelledError` 一律向上传播，不吞成降级结果。
  被超时 / 取消的同步 `chat_fn` 线程会跑完才结束，只是结果被丢弃。
- 规则快通道与上下文检查在异步路径仍是同步执行（毫秒级）；
  `probe_with_backend=True` 时话题切换探针同样走异步后端。

## 10. 适配器：Dispatcher / LangGraph / WSGI / MCP（0.3.0）

### 解决什么问题

识别出决策只是第一步，还要接进宿主系统：意图到 handler 的分发、
图编排的节点与路由、HTTP 服务、MCP 客户端工具。适配器都是薄层，
不 import 目标框架，返回宿主期望形状的普通 callable / dict，
核心保持可移植，适配器删掉不影响核心。

### 最小示例

**Dispatcher**（意图 → handler，复合请求按队列顺序分发）：

```python
from intentkit.adapters import Dispatcher

dispatcher = Dispatcher(
    handlers={"play_music": lambda r, ctx: play(r.slots["song"])},
    clarify=lambda r, ctx: ask(r.clarify_question),
    fallback=lambda r, ctx: general_answer(r),
)
outcomes = dispatcher.dispatch_all(result)  # execute 顺序执行,
# 第一个 clarify/confirm 停下,fallback 明示未办成并继续
```

只有 `execute` 会跑 handler；`clarify` / `confirm` 走 clarify handler；
`fallback` / `human` 走 fallback handler，未注册且无 fallback 时
抛 `LookupError`。

**LangGraph**（节点 + 条件边路由，不 import LangGraph）：

```python
from intentkit.adapters import make_router, make_triage_node
# 异步图用 make_async_triage_node(engine, timeout=...)

graph.add_node("triage", make_triage_node(engine))
graph.add_conditional_edges("triage", make_router(
    {"apply_refund": "refund_agent", "__clarify__": "ask_user"},
    default="general_agent"))
```

节点读 `state["messages"][-1]` 或 `state["text"]`，写回
`intent` / `intent_confidence` / `intent_action` / `slots` /
`intents` / `missing_slots` / `clarify_question` / `intent_state`；
调用方把 `intent_state` 持久化进图状态，下一轮自动续上多轮上下文。

**WSGI**（零依赖 HTTP 服务，任意 WSGI server 托管）：

```python
from intentkit.adapters import make_wsgi_app

app = make_wsgi_app(engine)
# POST /recognize  {"text": "...", "state": {...}} -> 识别结果 JSON
# GET  /intents    -> taxonomy JSON
```

**MCP**（stdio server，对接 Hermes / OpenClaw 等 MCP 客户端）：

```bash
INTENTKIT_STATE_SECRET=... \
python3 -m intentkit.adapters.mcp --taxonomy intents.json
# 可选 LLM 后端:INTENTKIT_LLM_BASE_URL / INTENTKIT_LLM_MODEL /
# INTENTKIT_LLM_API_KEY(任意 OpenAI 兼容接口)
```

宿主模型可调用两个工具：`recognize {text, state?, history?}` 与
`list_intents {}`。编程方式嵌入则
`from intentkit.adapters.mcp import MCPServer, serve_stdio`。

### 适用边界 / 代价

- WSGI 是同步协议，保持同步；异步宿主直接调 `recognize_async`，
  不要在事件循环里包 WSGI。WSGI / MCP 的 `state` 来自不可信通道，
  生产必须设 `INTENTKIT_STATE_SECRET`（或 `Engine(state_secret=...)`）。
- MCP 是软接入：调不调用 `recognize`、听不听结果仍由宿主模型决定，
  适合先验证意图层价值；硬路由（clarify 短路、execute 限工具）
  需要宿主的插件 hook。协议层有单元测试覆盖，
  宿主侧配置字段需按所用客户端版本核对，见
  [mcp-adapter.md](mcp-adapter.md)。
- 工具执行、回复生成、多步规划都在宿主那边，框架只出决策。

## 八场景验证数字（0.4.0 基线）

为验证「换工具不失效」，做了八个真实形态场景的端到端验证：
电商客服、企业办公、智能家居/车载、金融理财、通用助理、医疗健康、
出行旅行、开发者运维，每场景 39–43 个工具（共 **328 个**），
零人工 enrichment，测试说法与 enrich 生成示例独立编写
（口语 / 省略 / 错别字），**2142 条单轮 + 320 条多轮剧本**。
完整报告见 [VALIDATION-8-SCENARIOS.md](VALIDATION-8-SCENARIOS.md)。

| 指标 | 结果 |
|---|---|
| 单轮准确率（规则 + LLM） | 0.957–0.992（八场景） |
| 单轮准确率（enrich 后纯规则） | 合计 0.515 |
| 多轮剧本整段通过（LLM） | 236/320 = 73.8%（v0.4） |
| 高风险漏确认 | 0 |
| 两级路由 prompt token | -45.1%，准确率差 ≤ 0.004 |
| 日志回流样本内修复率 | 0.77–0.94 |

诚实边界，写在前面：

- **规则档在 40 工具规模下不是主力**：近义意图密集时生成示例
  覆盖不了口语长尾，规则快通道的定位是高频意图的成本 / 延迟优化，
  主力是 LLM 后端；10 工具小场景的规则数字不可外推到 40 工具。
- 测试集为独立编写的**合成说法，不是真实用户日志**；
  真实覆盖率要靠日志回流闭环在生产中迭代，样本内修复率
  也不能当作线上修复率读。
- 多轮整段通过率 73.8%（236/320，v0.4），仍是最弱项；剩余失败以
  槽位对齐为主，复合无连接词漏拆是已知短板，报告里逐项列了失败模式。

## 相关文档

- [README](../README.md) — 契约、快速开始、意图定义格式
- [DESIGN.md](DESIGN.md) — 设计文档：定位、契约、ADR
- [PIPELINE.md](PIPELINE.md) — 六步级联定稿与 SetFit/GLiNER 实测
- [API.md](API.md) — 接口文档：北向 API、插件 SPI、产物包与日志格式
- [DESIGN-v1.md](DESIGN-v1.md) — 设计 v1（历史）：契约、流程、里程碑
- [USAGE.md](USAGE.md) — 完整使用流程（离线准备 → 装配 → 运行时 → 上线闭环）
- [VALIDATION-8-SCENARIOS.md](VALIDATION-8-SCENARIOS.md) — 八场景验证与修复复测报告
- [MULTI-INTENT.md](MULTI-INTENT.md) — 多意图调研、选型与残余探针
- [SLOT-NORMALIZATION.md](SLOT-NORMALIZATION.md) — 槽位类型与规范化诊断 / 设计
- [mcp-adapter.md](mcp-adapter.md) — MCP stdio 适配器

## Pending 四态裁决与结果实体（2026-12-14）

- 启发式填槽快通道门禁：短输入（≤24 字）、无改口/取消/新动作
  特征词、确定性抽中缺失槽、抽中值残余覆盖率 >60%，四条全过
  才直接填槽；取消捷径要求剥离取消词后残余为 0（纯取消）。
- 未过快通道且有 LLM 后端时升级四态裁决：
  `FILL_OR_CORRECT`（合并原始说法 origin_text 与本轮回复补抽/
  改口）/ `CANCEL` / `SWITCH_INTENT`（挂起 pending）/
  `CANCEL_AND_SWITCH`。无后端时保守降级：特征句不整句吞为
  自由文本槽值。同步/异步一致。
- 结果实体入 state：宿主以 `metadata={"context_entities":
  [{"type","value","display"}]}` 投影工具结果（只读标量投影，
  不解析原始返回值）；已执行/待确认槽位自动成为实体。
  `recent_entities` 定容 10 条 FIFO，喂指代消解（「把这个金额
  还了」）与 LLM 上下文。

## 枚举别名 / 必填分级 / allowed_intents（2026-12-14）

- **枚举双语归一**：`SlotSpec.choice_aliases`（code → 中文说法，
  如 `annual → 年假`）。Importer 从 schema 标签
  （`x-enum-labels` / `enumDescriptions`）与描述配对
  （`annual=年假`）解析；enrich 生成并校验合并
  （`enrich_choice_aliases` 可对已 enrich 的 taxonomy 批量补，
  一批一调用）。抽取、校验、后端 grounding 一律先归一到 code；
  LLM prompt 以 `annual(年假)` 对照呈现并要求填 code。
- **必填槽分级（导入期）**：`reason/remark/note` 类说明字段与
  带 schema `default` 的字段导入为 `soft_required`，永不阻塞
  execute/confirm，default 在槽位补全时填入；核心字段保持
  hard-required，运行态 confirm 门控不绕过。
- **allowed_intents 白名单**：`recognize(text,
  allowed_intents=[...])`（异步同名；适配器可走
  `metadata["allowed_intents"]`）。按角色/登录态/流程阶段裁剪：
  两级路由分组与 prompt 拼装前过滤，规则/LLM/pending 裁决/
  残余探针/队列全覆盖，引擎末端再兜底撤销；中途降权时
  pending confirm、队列项显式降 fallback，永不执行。
  未知意图名抛 `ValueError`，空列表 = 无意图可达。
- **复合句共享实体继承**：队列推进时后项缺槽依次按同名、
  槽名族（date/start_date、city/to_city 等方向敏感族，唯一值
  才继承）、前段原话抽取补齐；补齐后高风险仍 confirm。

## Namespace 隔离（2026-12-14）

一个 Engine 托管多个硬隔离 namespace（多 Agent / 多业务线 /
prod-canary 灰度），不传 namespace 落 `"default"`，旧 API 零破坏：

```python
engine.register_tools(shop_tools, namespace="shop")
engine.load_namespace("bank-intents.json", namespace="bank")
result = engine.recognize("我要退款", namespace="shop")
engine.list_namespaces()          # ["default", "shop", "bank"]
engine.drop_namespace("bank")
```

- **Engine 级共享**：主 recognizer（LLM 连接池 / Embedder 在其
  内部）、规则快通道、policy、ReplayGuard、HMAC 密钥
  （`register_tools(..., state_secret=...)` 可按 namespace 覆盖，
  父级轮换密钥不覆盖已覆写的 namespace）。
- **Namespace 级硬隔离**：注册表（同名工具不同契约互不干扰）、
  `schema_hash`、规则/Enrich 产物（挂在各自 taxonomy 上）、
  分组索引（按 taxonomy 身份键控）、日志回流（条目强制带
  `namespace` 标签，`report_outcome(..., namespace=...)` 同步）。
- **联动**：跨 namespace 的 state 严格拒绝
  （`state_rejected_reason="namespace_mismatch"`）；单 namespace
  重注册（热更新）只改自己的 `schema_hash`，在飞 state 平滑
  重置，另一 namespace 不受影响；ReplayGuard 键为
  `f"{namespace}:{nonce}"`，同 nonce 跨 namespace 不碰撞。
- **显式报错**：未注册 namespace 调用 `recognize` /
  `recognize_async` / `drop_namespace` 抛
  `NamespaceNotFoundError`，绝不静默回退到别的租户注册表；
  本 Engine 自身 namespace 不可 drop。

## 原子热更新（2026-12-14，v0.4.0）

单 namespace 注册表是不可变 `NamespaceSnapshot`（注册表 /
编译规则 / 分组索引 / enrich 产物 / `schema_hash` /
`registry_version`）：

```python
engine.reload(tools=new_tools, enrich_chat=chat_fn)  # 或 taxonomy= / 仅回灌
engine.reload(feedback_examples={"apply_refund": ["退钱吧"]})
engine.rollback()                 # 回到上一快照
engine.snapshot().summary()       # 当前快照版本/哈希/规模
engine.snapshot_history()         # 保留的最近 5 个快照
```

- **旁路构建、指针替换**：候选快照离线完成导入 → enrich →
  回灌合并 → 全量校验/编译，成功才换引用；`recognize` 入口
  取一次引用整请求钉住，在飞请求不撕裂，读路径无锁；
  per-namespace 写锁串行化 reload/rollback，双 namespace
  互不影响。
- **版本与哈希解耦**：`registry_version` 每次安装递增
  （含回滚，回滚内容用新版本号、永不复用）；`schema_hash`
  只随结构契约变化——追加示例不重置 pending，契约变更让
  旧 state 以 `schema_drift` 平滑重置。结果 `metadata` 带
  `namespace` / `registry_version` 可观测。
- **enrich 增量复用**：产物缓存键
  `hash(tool_raw_schema + enrich_prompt_version)`，未变工具
  不重付 LLM 调用；缓存未命中且给了 `enrich_chat` 才新
  enrich，门禁不过抛 `ReloadError` 中止、旧快照继续服务。
- **合并顺序固定**：基础 Schema → 复用/新 enrich 产物 →
  叠加回灌示例（`feedback_examples`），回灌永远在最上层。
- **迁移**：`engine.taxonomy` 为冻结快照，原地改 taxonomy
  不再自动生效，变更一律走 `reload`（见 CHANGELOG 迁移说明）。

## P95 延迟优化（2026-12-14，v0.4.0）

尾延迟真凶是调用次数串行累加（带逗号长句被弱拆分试探出
6–10 跳），不是单跳慢。整句优先（确有未覆盖残余才拆）+
片段并行（并发上限 3）+ 收紧二次全量兜底 +
`max_llm_calls` 硬上限（全量档 3、两级档 4，超限显式降级
并在 `metadata["llm_calls"]` 记账）。验收：全量档 P95
5.81s→2.88s、两级路由 11.16s→3.97s，严格准确率
0.949/0.953 不降，高风险误执行 0，多轮整段升至 73.8%。
诊断与验收表见 [P95-DIAGNOSIS.md](P95-DIAGNOSIS.md)，
与原生 Function Calling 的公平对比见
[BENCHMARK-FC.md](BENCHMARK-FC.md)。

## 六步级联流水线（2026-12-15，v0.5.0）

### 解决什么问题

0.4 之前 LLM 是主判官、规则在旁边打补丁，前置只滤掉约四成
请求。0.5.0 把架构翻转：**每一步缩小工具范围，LLM 只处理
最后的灰区**。六步固定顺序：

0. **会话短路 + 作用域裁剪**：等待态（补槽/确认/澄清）先检测
   取消与新意图逃生舱；按 namespace 与 `allowed_intents`
   裁掉无关工具；确定性轮次在此解决，0 LLM。
1. **精确规则**：关键词/示例/正则高置信命中且槽齐、低风险
   直接定工具；缺槽或有歧义带候选往下走。
2. **粗筛 Top-K（可插拔）**：embedding / BM25 / 决策模型 /
   BERT/SetFit 同接口，缩到 Top-K（默认 K=5）。三态结论
   （`direct_hit` / `gray_zone` / `low_confidence`）与阈值归
   插件，引擎只许单向降级（高风险 direct 降 gray 复核、
   插件异常降 low）。作用域内工具 <8 时整级跳过
   （`retrieval_min_tools=8` 默认）。
3. **定工具后分层抽参**：工具定死才抽参——规则/类型解析 →
   可选 NER 插件 → 轻量 LLM 只看这 1 个工具 schema 纯填参。
   工具未定前边缩边抽会产生脏槽位，所以顺序不能反。
4. **LLM 兜底**：只处理灰区消歧与复杂语义，只看 Top-K，
   一次调用选工具 + 填参，绝不看全量工具集。
5. **状态机执行门**：置信/margin/缺槽/风险 → action；
   高风险强制 confirm。

配套 P0 补强：热更新版本 pin（state 信封带 `snapshot_id`，
pending/队列工具被删改名安全取消 + clarify，不映射近似
工具）；参数来源与硬校验（`slot_sources` 随结果与 pending
state，confirm 带 `confirm_display`，LLM 补抽不合格丢弃转
clarify，schema default 需 `allow_default` 才算已填）；
clarify 单缺槽直通填槽；embedding 前口语去噪。

### 最小示例

```python
from intentkit import Engine, LLMRecognizer
from intentkit.recognizers.plugins import BM25Recognizer

# 粗筛插件经 coarse_retriever 注入;不传则无第 2 步(小工具集本就跳过)
engine = Engine(taxonomy, recognizer=LLMRecognizer(chat_fn),
                coarse_retriever=BM25Recognizer(top_k=8))
# BM25 零依赖但永不 direct_hit(词法不判语义),只输出 gray/low
```

插件契约与内置插件清单见 [API.md](API.md) §5.2；定稿与
逐段实测见 [PIPELINE.md](PIPELINE.md)。

### 适用边界 / 代价

- 验收（合成集，bge + deepseek-flash）：多轮 247/320、
  **零 LLM 轮次 61.6%**、漏确认 0；盲测 17/20、误执行 0；
  单轮 strict 0.9648；453 测试。合成集是回归基线，
  不是生产准确率。
- 粗筛分数跨插件不可比（余弦/概率/BM25 不是一个量），
  换插件必须按其自有阈值重标定；默认阈值只是各自标定点。
- 默认包仍零重依赖：embedding/BERT/决策模型由调用方注入
  或走 extras，本地模型只填粗筛槽位。

## SetFit 前置路由 + 产物包 + 日志回流（2026-12-16，v0.6.0）

### 解决什么问题

第 2 步粗筛需要一个能真判语义、又足够轻的本地分类器。
真 SetFit 实测 top1 0.855、direct 53.5%@精度 0.956——
够当前置路由，不够跳过灰区兜底。GLiNER 做灰区消歧实测
淘汰（P50 约 7.0s、增量 RSS 约 734MB，数量级超标）。
组合锁定：**SetFit 前置 + 灰区 Jev/LLM + 真实日志回流**。

### 最小示例

```bash
pip install "pyintentkit[setfit]"   # ONNX 编码器走 extra,懒加载,不进默认依赖
```

```python
from intentkit import AsyncJsonlLogSink, Engine, LLMRecognizer
from intentkit.recognizers.plugins import SetFitRecognizer

engine = Engine(
    taxonomy, recognizer=LLMRecognizer(chat_fn),
    coarse_retriever=SetFitRecognizer("artifacts/setfit-v1"),
    log_sink=AsyncJsonlLogSink("logs.jsonl"),  # 非阻塞有界队列
)
```

- **产物包**：与工具集同版本发布的不可变单元
  （`manifest.json` + 编码器 ONNX + `vocab.txt` + `head.bin`）。
  manifest 含 `toolset_hash`（工具 id+描述+参数名的 SHA-256）、
  `ordered_tool_ids`、阈值（缺省 direct 0.25 / gray 0.10 /
  margin 0.05，合成集标定点）、`router_mode`。工具变了
  hash 漂移 → 禁 direct、压 `gray_zone`，已删标签先掩掉；
  产物损坏/模型缺失/onnxruntime 缺席一律降 gray，
  不抛进轮次。新增工具走 CI 重训。
- **router_mode 三档回滚**：`off` 不加载恒 low；`shadow`
  只算只记、路由零影响（**默认**，先影子跑真实流量重标
  阈值）；`active` 正常三态路由。构造参数可覆盖 manifest。
- **日志回流**：每轮一条 `router_decision` JSONL（双 hash、
  decision、top1/margin），与 §7 的 `recognition`/`feedback`
  同流、`kind` 区分；shadow 分歧样本标注后重训。
  `AsyncJsonlLogSink` 有界队列 + 后台线程，溢出丢弃计数，
  不阻塞主链路。格式见 [API.md](API.md) §6。

### 适用边界 / 代价

- 验收：增量 RSS 121MB、P50 11.6ms、四场景全过、469 测试。
- 阈值是合成集标定点，**切 active 前必须用真实日志重标**；
  在此之前默认 shadow 是有意为之，不是保守。
- 产物包与工具集强绑定：工具集频繁变更的部署要把重训
  纳入 CI，否则长期停留在 gray（等于没上前置路由）。

## none_of_above 扩容出口 + 同类实体纠正（2026-12-16，v0.6.1）

### 解决什么问题

两个 P1 最小补强，只补一项半，防臃肿：

- **Top-K 截断会把正确答案切在外面**。第 4 步 LLM 在窄子集
  里可明确回答 `none_of_above`（都不匹配）；粗筛插件随
  Top-K 返回扩容尾巴（Rank K+1..K+5 + 自有 `min_score`
  门槛），Rank K+1 原始分达门槛才增量扩容一次、只传尾巴，
  二次仍 none 落 unknown/clarify；总排名 ≤5 不扩。
  trace 记 `expanded` / `expand_skip_reason`。
  embedding/BM25/SetFit/决策模型四类插件契约统一带尾巴。
- **补槽时用户改口报新实体**（「订单 AB123456」→「不对，
  CD789012」）以前要绕一圈。现支持同类实体纠正：补槽/待确认
  中裸类型实体单槽原子覆盖，条件是类型强锁定 + 无强动作
  信号 + 无缺失同类槽；待确认覆盖后重新 confirm；多个同类
  槽无标记时 clarify 不覆盖——宁可多问一句，不错覆盖。
  trace 记 `slot_overwritten`。

队列依赖执行**明确不做**：只输出有序子意图 +
`depends_on`/`pending_slots` 标记，DAG 调度/结果映射/事务
归 Agent 规划层（见 §4 与 [API.md](API.md) §3.4）。

### 适用边界 / 代价

- 验收：新增 13 条单测，482 测试全过。none 触发率与扩容
  收益未在三套 LLM 验收集上复跑，等真实日志验证——
  这是已知缺口，不装已验证。
- 扩容只发生一次且只传尾巴，成本上限可控；插件不返回
  尾巴时行为与 0.6.0 一致。

## 可观测与结构性修复（2026-12-18，v0.6.2–0.6.4）

### 解决什么问题

框架侧功能收口后，补的是「接真实流量时能不能看清、会不会
静默丢数据」：

- **explain() / lint（0.6.2）**：`result.explain()` 四行调试摘要
  （决策/候选与 margin/trace 路径/原因）；`intentkit lint` 零依赖
  检查意图定义重叠与正则冲突，定义期就暴露近义意图。
- **shadow 健康报告（0.6.3）**：`intentkit report` 读日志给出
  PASS / FAIL / INSUFFICIENT_DATA 三态与分歧样本导出；日志补
  `raw_decision`、冻结 `top1_risk`、`turn_id` 精确 join；
  `AsyncJsonlLogSink` 轮转 + 丢弃计数。回流只教一种写法：
  `report_outcome(Outcome..., turn_id=result.turn_id)`，
  `log_id` 降为 legacy 兼容键。
- **确认门与单关键词结构修复（0.6.4）**：疑问形/裸「好」不能
  确认高风险动作；单关键词分封顶 0.74 永不直达执行；否定词
  单一真源；控制面判定读原始文本。详见 CHANGELOG。

### 适用边界 / 代价

- 以上全部是机制与结构修复，**不含任何阈值再标定**：识别数字
  仍为合成集口径，真实 shadow 日志进来前不调阈值、不扩功能。

## 未发布：三个通用机制（真实集成第二轮）

- **LLM compact 输出**：`LLMRecognizer(output_mode="compact")`
  为默认，分类只输出单决策 JSON，灰区延迟不再被
  candidates+reason 长文吃掉；`"verbose"` 保留旧格式。
- **跨轮槽位继承**：`SlotSpec(inheritable=True)` 的槽位在
  同意图追问未重述时从上轮结构化快照补齐（「只看国内的」
  继承 topic），本轮新值优先，跨意图不继承。
- **纯否定防穿透**：纯否定命令（「不用调音量啦」）落
  unknown，不穿透到同名词兄弟意图；带替代指令正常识别。
