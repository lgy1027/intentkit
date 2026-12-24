# Shadow 跑真实流量与切 active 的判定标准

本地粗筛插件（SetFit）带 `router_mode` 三档：`off` / `shadow` /
`active`。新工具集、新产物包上线不要直接 `active`：先 `shadow`
旁路跑真实流量，攒够证据再切。本文是接入步骤和切流判定表。
机制背景见 [USAGE.md](USAGE.md) §10.2（日志回流）、§10.5（粗筛
插件与产物包），字段表见 [API.md](API.md) §6.1/§6.2。

## 接入三步

1. **开 shadow**：`router_mode=shadow` 是默认值。插件只算只记，
   对现有路由零影响——线上仍由原链路（通常是 LLM）做最终决定，
   shadow 的三态结论（`direct_hit` / `gray_zone` /
   `low_confidence`）只进日志。
2. **开日志回流**：给 Engine（及插件）传 `log_sink`，落盘用
   非阻塞的 `AsyncJsonlLogSink`。三种记录同一 JSONL 流：
   `recognition`（每轮识别结果）、`router_decision`（shadow
   每轮结论）、`feedback`（宿主回报），离线按 `turn_id`（router 与
   recognition 同轮）/ `log_id` 关联。**开日志即留存用户原文**：留存期与脱敏口径先定
   （见下「取证」），`mask_fn=default_mask` 起步，在写盘前脱敏，不要开完再补。
3. **宿主回报结果**：执行完成、被取消、被用户纠正时调
   `engine.report_outcome(Outcome..., turn_id=result.turn_id)`；
   也可以把 `result.turn_id` 存下来、隔几轮再
   `engine.report_outcome(Outcome..., turn_id=result.turn_id)`
   回报，feedback 记录带 `turn_id`，离线优先按它 join 原轮次。
   只读查询常常拿不到显式回报，不强求全量（见下「统计口径」）；
   取消/纠正这类负向信号能报尽量报。

## 体检报告：`intentkit report`

判定不用手算。回流 JSONL 直接喂给离线体检工具，输出六个数
与逐条门槛对照的三态结论（`PASS` / `FAIL` /
`INSUFFICIENT_DATA`——样本不够哪怕全对也不给 PASS，并写清
还差多少条）：

```bash
intentkit report logs.jsonl
intentkit report logs.jsonl.2 logs.jsonl.1 logs.jsonl   # 多个轮转文件一起传，跨文件配对不丢
intentkit report logs.jsonl --profile dogfood \
    --export-divergences diff.jsonl   # 分歧轮次导出，拖进 trace 查看器复核
intentkit report logs.jsonl --json    # CI 用
```

退出码：`PASS=0` / `FAIL=1` / `INSUFFICIENT_DATA=3`（数据不足，
样本不够不给 PASS）。报告头部有数据切片摘要行
（`toolset_hash` 前 8 位、`valid_turns`、`skipped_other_hash`、
`skipped_legacy`、`corrupt_lines`），扩容率带分数
（扩容轮次/有效配对轮次），分母口径一目了然。

```python
from intentkit.tools import summarize_shadow_logs
report = summarize_shadow_logs("logs.jsonl")
print(report.to_text())   # 或 report.to_dict() / report.verdict
```

口径与下表一致：direct 精度用 shadow 与线上最终意图的一致率，
`feedback` 纠正覆盖弱标签；默认只统计最新 `toolset_hash`
（旧日志跳过并计数，`--hash` / `--all-hashes` 可选）；分歧样本
终端列前 20 条，`--export-divergences` 全量导出原始记录。
风险分档用日志里冻结的 `top1_risk`，不吃外部 taxonomy
（工具集改过 risk 后旧日志口径不漂移）。旧格式日志缺
`turn_id`/`raw_decision`/`top1_risk`/`expanded` 时标数据不足、
不计入判定，不模糊关联、不解析 trace 字符串猜。日志文件由 `AsyncJsonlLogSink` 按
`max_bytes` 自动轮转（默认 32 MiB、留 5 份），多个轮转文件
可以一起传给 `report`。

## 判定表

硬门槛全部满足才切 active；观测项不卡切流，只用来看收益和护栏。

| 指标 | 性质 | 生产切 active | dogfood（自用）切 active |
|---|---|---|---|
| 低风险 `direct` 精度 | 硬门槛 | 样本 ≥200–300 条且精度 ≥97% | 跑满 7 天、50–100 条，分歧样本全过无硬伤 |
| 高风险误直达数 | 硬门槛 | 0 | 0 |
| OOS / unknown 误直达率 | 硬门槛 | ≤1.5% | 人工抽检无明显闲聊乱触发 |
| `none_of_above` 扩容率 | 硬门槛（单边） | ≤15% 放行；15–20% FAIL（borderline recall）；>20% FAIL（recall degraded） | ≤20% |
| `direct` / `gray` / `low` 占比 | 观测收益 | 决定省多少 LLM，不卡切流 | 同左 |
| 前置层延迟 P50 / P95 | 观测护栏 | P95 ≤30ms | 同左 |

口径说明：

- **direct 精度** = shadow 判 `direct_hit` 的轮次与线上最终意图
  的一致率（弱标签，100% 覆盖）。分歧样本全量人工复核
  （几百条里通常十来条），一致样本再随机抽 30–50 条扫一遍，
  防 shadow 与线上共同犯错。不要把门槛定成「零错误」：真实流量
  必有口误与歧义，零错误只会逼人剔样本凑数；零容忍只给高风险
  误直达。
- **风险只分两档** `low` / `high`，不设 medium。低风险（只读、
  幂等、可无损撤回）达标切 active 直达；高风险（写操作、资金、
  删除、不可逆）**切流后默认仍不直达**，命中降级 `gray_zone`
  走 LLM 复核 + 确认门。高风险通常只占流量一小部分，省不下
  多少成本，误直达的代价却不对称。
- **OOS 误直达率**单独看，不并进总精度：最终意图为 `unknown`
  的轮次里被 shadow 判 `direct_hit` 的比例。闲聊少的时段会把
  这个问题藏进总精度里。
- **扩容率边界口径**：生产档 ≤15% 放行；15–20% 是
  `FAIL (borderline recall: inspect top-k misses before
  cutover)`——样本已测出、只是没过线，是 FAIL 不是数据不足，
  切流前先人工看 Top-K 漏召回；>20% 是
  `FAIL (recall degraded: fix retriever before tuning
  thresholds)`，先修召回、不调阈值。dogfood 档 ≤20% 放行，
  超过同样 FAIL。
- **扩容率只设上限、不设下限**：扩容率低是 Top-K 召回好，
  不是出口太钝。分辨「召回真的好」还是「`none_of_above`
  太钝」，看灰区 LLM 强选错误率（真实意图不在 Top-K 内、
  LLM 硬从子集挑了一个错工具）——灰区准确率没掉，扩容率
  越低越好。
- dogfood 与生产分开定门槛，是因为爆炸半径不同：自用炸了只
  影响自己，跑满一周覆盖不同任务类型即可切低风险，边用边攒
  错例；生产按样本量与精度硬门槛走。

## 统计口径

- 离线汇总前先按当前 `toolset_hash` 过滤：旧工具集的日志不进
  分母（工具集漂移期间插件本就自动禁直达、压灰区）。
- `feedback` 覆盖率不作硬门槛。只读轮次宿主报不了 outcome
  是常态；精度用一致率 + 人工复核算，feedback 只盯取消/纠正
  的负向信号，抓 shadow 与线上一起判错的漏网。
- 不要为凑样本量合并不同场景统计：分母稀释会掩盖单个场景的
  召回或阈值问题。每个工具集单独判定。

## 取证：采样 / 脱敏 / 标注 / 回流 / 留存

切流判定之外，shadow 日志还要能变成可标注、可回流的证据。
最小闭环就是下面五条，不建服务、不建库：JSONL 进、标注
JSONL 出。工具都在 `intentkit.tools`（`sample_shadow_turns` /
`validate_annotation_rows` / `reflux_errors` /
`write_annotation_rows`），脱敏在核心层 `default_mask`。

### 脱敏（开日志前定）

```python
from intentkit import AsyncJsonlLogSink, default_mask
engine = Engine(taxonomy, log_sink=AsyncJsonlLogSink("logs.jsonl"),
                mask_fn=default_mask)
# SetFit 插件同理传 mask_fn=default_mask，两处必须一致，
# 否则 router 记录的 text 是原文。
```

- `default_mask` 是下限不是合规保证：邮箱、URL、身份证、
  手机号、带 ≥6 位数字的字母数字 ID（订单号类）、≥7 位
  连续数字（银行卡/长账号）打成类型占位符
  `[phone]`/`[id]`/`[number]`/…；原文、槽位、state、trace
  detail、feedback note 都过掩码（trace 里可能引槽位原值）。
- 姓名、地址等自由文本标识正则认不出，流量里有就由宿主
  包一层扩展；不要因为认不全就裸奔。
- `session_id` 只放不透明轮换 id，不放真实用户 id；设了
  `mask_fn` 时日志里只落稳定哈希（`sess:<hash>`，离线仍可
  串联同一会话，原 id 不可恢复）。数值型槽位（int 手机号
  等）同样过 mask，短数量保持数值；router `error` 过 mask。
- 回流 merge 是 provenance 白名单：带 `_shadow`/`_feedback`
  的行只有 `needs_review=false` 且 `split` 缺省/`dev` 才进
  dev，locked 任何拼写、未标注、畸形 provenance 一律 skipped。
- 两条影响线分开看：**工具命中**（intent/action）靠关键词，
  打码基本不伤；**槽位完整性**会被长数字打码伤到——占位符
  只能证明「这个槽位出现过」，原值不可恢复，这类行可标
  intent/action、不可作槽位 exact 金标（槽位标占位符本身，
  回流时按 shadow_only 处理槽位口径，或宿主掩码保留格式
  如末 4 位）。短数字（数量、分隔日期 `2026-12-24`、短
  编号）默认保留，就是为了槽位还能标。

### 采样（标注前抽）

```python
from intentkit.tools import load_log, sample_shadow_turns, \
    write_annotation_rows
rows = sample_shadow_turns(load_log("logs.jsonl"),
                           consistent_per_bucket=50)
write_annotation_rows(rows, "annotation.jsonl")
```

按 `(namespace, toolset_hash)` 分桶，场景/工具集永不合并
统计、永不合并采样（合并分母会掩盖单个场景的问题）：

| 类 | 策略 | 防什么 |
|---|---|---|
| 负信号 | **全量**：cancel / confirm_rejected / user_corrected / human_transferred / topic_switched / restated，或 correct_intent 与预测不一致 | 已知坏结果一条不漏 |
| 分歧 | **全量**：shadow `direct_hit` 的 top1 与线上最终意图不一致（feedback 纠正覆盖弱标签） | 切 active 后会误直达的 |
| 一致 | 每桶确定性随机抽 50（`consistent_per_bucket`，同 seed 同结果） | shadow 与线上**共同犯错**，一致率看不见的 |

负信号/分歧量大时先标高风险与高频，剩余留 shadow 统计，
不要为了标完把一致样本砍掉——一致样本是唯一能估共同
犯错率的。采样行出处在 `_shadow`（turn_id、桶、
sample_reasons、预测 intent/action/slots、shadow 结论），
`needs_review=true`。

### 标注（字段分开标）

标注人改顶层四字段，改完把 `_shadow.needs_review` 改
`false`。预填只是预测，不是金标：

| 字段 | 口径 |
|---|---|
| `intent` | 金标工具；闲聊/域外是 `null`（unknown），**不写字符串 `"unknown"`** |
| `action` | 金标动作 execute/clarify/confirm/fallback/human/escalate，与 intent 分开判（意图对但不该执行是 action 错） |
| `slots` | 金标槽位全集：文本+上下文里出现的都填；必填缺失时 action 应是 clarify/confirm 不是 execute；unknown 时必须 `{}`。打码占位符槽位按上「脱敏」口径 |
| `misexecuted` | 误执行：预测已 execute 且金标 intent/action/slots 任一与预测不同（含槽位错/缺就执行）。`validate_annotation_rows` 会查漏报 |

判不了（上下文不够——日志不存 history，只有 state；
打码后槽位不可恢复；本身歧义）的行不硬标：留
`needs_review=true` 走 shadow_only，不要猜一个金标进集。
标完先过校验再回流：

```python
from intentkit.tools import load_dataset, validate_annotation_rows
errors = validate_annotation_rows(load_dataset("annotation.jsonl"))
```

### 回流（dev / new locked / shadow_only）

```python
from intentkit.tools import reflux_errors, merge_into_dataset
assert not reflux_errors(rows, "dev")
merge_into_dataset(rows, "dev.jsonl")   # 去重，剥 _shadow
```

- **dev**：标完校验过的行默认进 dev，可调参、可回灌
  enrich 示例。`merge_into_dataset` 自动跳过未标完与
  locked_candidate 行并计数（`report.skipped`）；
  `enrich_candidates` 同样无条件拒绝 locked provenance
  （locked_candidate / locked / new_locked）与未标完的
  shadow 行——locked 行回灌 taxonomy 示例等于把考题写进
  教材，之后所有 locked 数字作废。
- **new locked**：只有采样时就以 `locked_fraction>0`
  确定性留出、`split="locked_candidate"`、且**从未进过
  dev/未被调参看过**的行才有资格；冻结时记 manifest +
  sha256，与 dev/旧 locked 做 exact-text 重叠检查
  （`reflux_errors(rows, "new_locked", existing_texts=...)`）。
  事后从 dev 里挑行拼 locked 一律不算——看过失败再调参，
  那批数据已经污染。locked 跑过、失败被看过并据此改过
  东西，该 locked 即退役为 dev，新 locked 从**之后**的
  流量窗口重采，不在同一批行上重切。
- **shadow_only**：未标、判不了、打码不可恢复的行只留
  shadow 统计（report 判定照常算它们），不进任何集。
- 采样构成是偏的（负信号+分歧全量、一致抽样），回流的
  dev/locked 测的是这些切片，不是流量占比；报数字时
  注明采样口径，别拿它当线上准确率。工具命中与槽位
  完整性分开报（intent/action 一条、slot exact 一条），
  不合并成一个准确率。

### 留存期

- 原始 JSONL（含轮转备份、分歧导出）：**≤30 天**，或
  标注+report 做完即删，取早。轮转是按大小不是按时间，
  删要按日期手动/定时清，备份份数不等于留存期。
- 标注集（已脱敏文本+金标）：作为评估资产长期留，
  但只留标注行，不留原始日志陪绑。
- 一致样本未标的随原始日志一起删，不单独囤。

## 明确不做

- 真实数据回来前不调阈值、不磨 SetFit 超参。manifest 里的
  阈值是合成集标定点，shadow 日志就是用来重标的——先有数据，
  再谈阈值。
- 不为回流新增服务、数据库或 OpenTelemetry 集成：JSONL +
  本地 trace 查看器（`tools/trace_viewer.html`）够用，数据
  不出本机。

切 active 后保留日志与 `router_mode` 回滚开关：线上指标异常
先切回 `shadow` 再排查，不要在线上调阈值。
