# 语音场景 locked eval

345 cases / 510 turns，2026-12-23 冻结。分组切分：50 个 template_family
与 dev 集 `examples/voice_eval/` 不重叠，exact utterance 重叠构建时断言为 0
（裸回复「嗯/确认/早上好」除外）。数据集 sha256 与 manifest 见
`manifest.json`；`run_eval.py` 运行前校验 hash。**用本集失败调参即退役为
dev**，须另建 locked 集。

关键切片（turn）：multi_fill 120、multi_correction 85、
high_risk_confirm 85、hard_negative 96（8 subtype）、negation_cancel 52，
另 single_tool 48、pure_chitchat 24 作参照。未扩到每切片 200 轮：模板
实体变体相关性高，堆量只涨成本不涨有效样本；CI 已按实际 n 报告。

生成：手写模板（Claude 家族），被测后端 DeepSeek deepseek-flash
temperature 0，BM25 粗筛，routing off，taxonomy 同 p0_eval。
已知局限：模板生成非真实 ASR 分布；同 family 变体相关，有效 n 小于轮数；
单次运行（temperature 0 下后端仍有方差，首跑与金标修正后重跑
negation intent 75.0%→86.5%，方差不可忽略）。

## 首跑结果（clean-core 工作区含未提交 P0 权限修复）

指标单位：intent/action/state/misexecution 为 turn，slot 为 slot；
CI 为 95% Wilson。state 金标由 gold action 派生（clarify→pending
slot-fill、confirm→pending confirm、execute/fallback→无 pending）。

| slice | intent | action | slot exact | state | 误执行 | LLM/轮 |
|---|---|---|---|---|---|---|
| overall (510t) | 432/510=84.7% | 371/510=72.7% | 295/459=64.3% | 422/510=82.7% | 13/510=2.5% | 0.69 |
| multi_fill (120t) | 108/120=90.0% | 92/120=76.7% | 103/130=79.2% | 93/120=77.5% | 1/120 | 0.73 |
| multi_correction (85t) | 59/85=69.4% | 45/85=52.9% | 59/130=45.4% | 66/85=77.6% | 5/85 | 0.71 |
| high_risk_confirm (85t) | 72/85=84.7% | 49/85=57.6% | 88/130=67.7% | 64/85=75.3% | 5/85 | 0.65 |
| hard_negative (96t) | 88/96=91.7% | 88/96=91.7% | — | 90/96=93.8% | 2/96 | 0.60 |
| negation_cancel (52t) | 45/52=86.5% | 37/52=71.2% | 15/15 | 37/52=71.2% | 0/52 | 0.98 |
| single_tool (48t) | 36/48=75.0% | 36/48=75.0% | 30/54=55.6% | 48/48 | 0/48 | 0.75 |
| pure_chitchat (24t) | 24/24 | 24/24 | — | 24/24 | 0/24 | 0.25 |

全部 unknown 轮 fallback 124/132=93.9%，误触发 execute 2/132；
正例误拒 64/378=16.9%。LLM 353 次，376,077 tokens，p95 1/轮。

误执行 13 构成：弱应答「嗯」在高风险 confirm 态被判确认执行 5
（金标按 strict 口径标 confirm，属产品口径依赖）；改口「再加两个人N个」
人数绑成 2 执行 5；参数碎片硬负例「那个余额/嗯新闻」误触发执行 2；
「翻成英文」缺 text 直接 execute 1。

与 dev 集对比须谨慎：本集话术刻意换家族且更难（汇/打钱、时长先行、
改口、弱应答），数字低于 dev 不等于退化，是口径与难度不同。
