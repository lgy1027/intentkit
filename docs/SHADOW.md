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
   recognition 同轮）/ `log_id` 关联。**开日志即留存用户原文**：留存期与脱敏口径先定，
   `mask_fn` 在写盘前脱敏，不要开完再补。
3. **宿主回报结果**：执行完成、被取消、被用户纠正时调
   `engine.report_outcome(result.metadata["log_id"], Outcome...)`；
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

## 明确不做

- 真实数据回来前不调阈值、不磨 SetFit 超参。manifest 里的
  阈值是合成集标定点，shadow 日志就是用来重标的——先有数据，
  再谈阈值。
- 不为回流新增服务、数据库或 OpenTelemetry 集成：JSONL +
  本地 trace 查看器（`tools/trace_viewer.html`）够用，数据
  不出本机。

切 active 后保留日志与 `router_mode` 回滚开关：线上指标异常
先切回 `shadow` 再排查，不要在线上调阈值。
