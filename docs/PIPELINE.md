# intentkit 流水线定稿（一页纸）

> 2026-12-15 定稿。定位：意图识别框架，只做一件事——把一句话变成
> 「哪个工具 + 参数 + 要不要确认」。每一步缩小工具范围，
> 分场景（2026-12-25 Li 定）：无参工具命中直接执行零 LLM；有参工具前置只收窄、LLM 定工具+抽参。“需要参数”只看必填槽：全可选槽工具算无参可直达，但本轮实际说了可选值仍走 LLM 抽取，默认值只兜没说的情况。充分性按契约判：`SlotSpec.requires_any_of` 声明伴随槽（如提醒 content 需 time/location 至少一个），缺失追问不薄执行；语义必填 free-text 值恰等于工具触发词视为信息量为零追问。状态归框架，理解归模型；确认门在代码里，不在 prompt 里。

## 六步

| 步 | 职责 | 输入 | 输出 | 成本 |
|---|---|---|---|---|
| 0 会话短路 + 作用域裁剪 | 等待态（补槽/确认/澄清）先检测取消与新意图（逃生舱）：命中则清状态、挂起旧流程、重进流水线；按 namespace 与 `allowed_intents` 裁掉无关工具组；补槽/确认/取消的确定性轮次在此解决 | text + state + namespace/allowed | 已解决的结果，或裁剪后的工具作用域 + 待识别文本 | 确定性回复 0 次模型调用，补槽按需 1 次 |
| 1 精确规则 | 关键词/示例/正则高置信命中：无槽工具直接执行；有槽工具只作强提名（证据/margin 进 trace，保送 Top-K 不被粗筛挤掉），不直接定工具 | 文本 + 作用域内工具 | 执行（无槽），或提名+候选集 | µs，0 LLM |
| 2 粗筛 Top-K（可插拔） | 只收窄：把作用域缩到 Top-K 并给校准置信；`direct_hit` 只许无槽工具直接执行，有槽工具降为 Top-K 内提名交 LLM 定；灰区带 Top-K 往下；低置信 → 兜底/拒识 | 文本 + 作用域内工具 | Top-K 候选 + 置信 | 本地推理 ms 级，0 LLM |
| 3 定工具后分层抽参 | 仅剩两条定工具路径：无槽直达（无参可抽）与无后端降级（规则/类型解析抽参，语义槽规则填值只提名 clarify、强格式可直达）；有后端时有参工具抽参在 Step 4 一次完成，规则值作提名与接地后端值仲裁 | 文本 + 单工具 schema | 槽位 + missing_slots | 规则 0 LLM |
| 4 LLM 定工具+抽参 | 有参工具一律在此定（强格式槽不例外）：只看收窄后的 Top-K（规则提名保送在内），一次调用完成选工具 + 填参；LLM 改选其他工具以 LLM 为准；绝不看全量工具集（<8 工具全集例外） | 文本 + Top-K schema | 工具 + 槽位，或澄清 | 1 次 LLM |
| 5 状态机执行门 | 置信/margin/缺槽/风险 → execute / clarify / confirm / fallback；高风险强制 confirm，确认前不 execute；execute 原子清 pending | 工具 + 槽位 + 置信 + state | action + next_state | µs，0 LLM |

抽参不在缩小范围的过程中做：工具未定前同一字符串归属不同
（「下周五」在查订单是筛选日、在改预约是目标时间），边缩边抽
产生脏槽位。前置只允许零歧义提取：Step 0 追问态定向抽参、
UUID/标准日期/邮箱等格式特征缓存，Step 3 定完工具后复用。

## 插件机制

插件只换实现，不改流水线；默认包零重依赖（核心纯标准库）。

- **Step 2 粗筛可插拔**：embedding、BM25、决策模型
  （Jev / Laya / Julia 类）、BERT/SetFit 分类器同接口——
  输入文本 + 候选工具集，输出带置信的 Top-K。现有
  `EmbeddingRecognizer`、`DecisionModelRecognizer` 归入此类；
  BM25 为零依赖实现，embedding/BERT/决策模型由调用方注入
  模型或走 extras，不进默认依赖。Step B 定稿：首期砍 RRF
  混合，先单上一个粗筛插件测基线；BM25 永不 direct 工具
  （词法不判语义），但词面零重叠时返回 UNKNOWN+DIRECT_HIT，
  引擎短路 fallback 跳过 Step 4 分类 LLM（闲聊门控；活跃
  确认/澄清上下文、规则候选、数字证据存在时无条件跳过
  短路；`unknown_direct_max_score=None` 可关）。锚点守卫：
  查询中只要有一个宿主声明锚点字（display_name / keywords /
  枚举别名），零重叠结论降级 low_confidence 交 LLM——实体
  不在示例里的短指令（新城市/歌名）会丢光所有 bigram，
  锚点字是仅存的工具证据，不许当闲聊误杀。锚点覆盖是
  比例门：作用域内 ≥90%（`unknown_anchor_coverage_min`）
  工具声明查询语种锚点词、且未覆盖工具全为低风险才许判
  闲聊——一个导入骨架（只有 description）不许关掉整个大
  工具集的闲聊短路，未覆盖的中高风险工具则一律挡门；
  覆盖率与未覆盖工具名进 trace，shadow 据此定价调阈。
  插件契约：截断 Top-K 前按 allowed_intents 裁剪（引擎后置
  过滤防呆+warning）；三态结论归插件、阈值自带（分数跨插件
  不可比），引擎只按三态分流且只许单向降级（高风险 direct
  降 gray 交 LLM 复核、空候选/插件异常降 low）；embedding
  索引键 = 种子文本内容指纹（不用 id(taxonomy)、不传
  registry_version），无 examples 回退 name+description；
  插件无状态，answers 随 StageResult 返回，索引原子替换。
- **Step 3 NER 可选插件**：框架不自带 NER 训练；企业可接入
  现成的人名/地名/型号等稳定实体识别器，排在规则之后、
  单 schema LLM 之前。不接插件时该层跳过，行为不变。
- 小模型分类器（Tier 2）等真实日志攒够（数百条
  `(query, top_k, chosen_tool)`）再以插件形式接管 Step 2，
  不阻塞定型。

## 规模自适应

按作用域内工具数自动短路，不教条走满六步：

- **<8 个工具**（`retrieval_min_tools=8` 默认）：跳过 Step 2
  漏斗（不 direct 工具、不限制 Top-K），Step 4 在全集上选；
  但轻量打分照跑，只做 UNKNOWN 闲聊门控——门控与漏斗规模
  开关独立。
- **8–50**：Step 2 粗筛 Top-K 后再定工具/兜底；相似工具
  冲突在注册期检测预警（相似比数量更伤准确率）。
- **50+**：预筛选必需；namespace/分组先裁域再粗筛。

## 验收指标（基线 → 目标）

| 指标 | 现状（v0.4.1 本地） | Step A | Step B | Step C |
|---|---|---|---|---|
| 多轮整段（自有 320） | 255/320 = 79.7% | ≥88% 目标，如实报告差距 | — | — |
| 单轮准确率（256） | 0.969 | ≥0.969 不退化 | ≥0.965 | 填参 ≥ 现基线 |
| 前置拦截率（常规 / 盲测） | 39.8% / 26.6% | 报告口径不变 | ≥60% / ≥45% | 零 LLM 全链路 ≥50% |
| LLM 调用/轮 | 0.77 | 不升 | ≤0.45，兜底 token −50% | 单 schema ≤ 原全量 40% |
| 高风险误执行 / 漏确认 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 前置 P99 | — | — | ≤25ms | — |

每套验收逐段预测落盘；合成集数字是回归基线，不是线上承诺，
真实数据校准阈值（τ_high / τ_low / margin）后才算数。

## 明确不做

- 通用小模型 NER/抽槽训练框架（NER 只留插件口）。
- 复杂多轮 DAG / 可视化编排器；状态机只留确认、追问、逃生舱。
- 默认依赖云端 embedding API（远程往返做路由是负优化）；
  首期 BERT/SetFit 进默认依赖。
- 每步一次 LLM 的深流水线；小工具集上强行检索；
  几十个工具用分层检索。
- 把确认状态放进 prompt；无标注管线硬训专用模型。
- 影子路由、SlotValidator、trust_tier 等新抽象——真实数据
  证明现有门禁不够再议（ADR-12）。

## Step A 实测（2026-12-15）

逃生舱 + 规模开关 + Step 5 门 trace 落地后复测
（`examples/validation/results-step-a/`，逐段预测落盘）：
多轮整段 257/320 = 80.3%（轮 603/674，漏确认 0，
0.77 调用/轮；同日三跑 250/250/257，方差带内），单轮 0.9688（248/256，误执行 0），
416 测试全过。**88% 目标未达**：逃生舱修好 asst-19 /
office-09 / ecom-22 三段吞句，topic_switch 28→31/42，
但 compound_queue 17/32、change_mind 30/42 与槽位继承
缺口把总分压在 78–80% 方差带。88% 需要 Step B/C 的粗筛与分层抽参，
不是 Step A 单独能到的——目标保留，差距如实记录。

## Step B 实测（2026-12-15，本地无语义模型替代口径）

插件契约五点 + BM25 + 引擎三态分流落地，433 测试全过。
**本地 bge-small-zh 模型下载需审批、未执行**，验收用可注入
embed_fn 的零依赖字符 n-gram hashing embedder（词法、非语义，
是下限不是 bge 水平）+ 离线标定脚本
`examples/calibrate_step_b.py` 替代验证；fastembed 已装、
脚本支持 `--embed fastembed`，审批后可直接复跑。

离线标定（2168 条单轮+盲测轮）：hashing embedding top1 0.746 /
Top5 召回 0.952，direct≥0.65+margin≥0.03 时占比 13.4%、
精度 0.948；BM25 top1 0.817 / Top5 0.967、P99 0.77ms
（词法在合成集上强于 hashing，但按契约永不 direct_hit）。

验收（`examples/validation/results-step-b/`，direct 0.65 /
gray 0.55 / margin 0.03，逐段预测落盘）：多轮 252/320
（基线 257，方差带内）、盲测 16/20、单轮 strict 0.9688
与基线持平，误执行/漏确认 0。零 LLM 轮占比多轮 50.6%
（基线 trace 口径 48.2%）、盲测 51.6%（≥45% 达标）；
LLM 0.75 次/轮（基线 0.77），**离 ≥60% 拦截 / ≤0.45 次
目标还远**——hashing direct 占比太低且缺槽 direct 被降级
gray 交 LLM 填参（Step C 分层抽参未落地前的必然代价，
首跑未降级时多轮掉到 238/320 已证伪）。灰区 Top-K 限制
使单次 prompt token 3494（基线 5257，−34%）。
Step 2 暖机单线程 P99：hashing(512 维) 8.5ms、BM25 0.5ms；
验收并发 8 线程下 P99 被 GIL 放大，不作数。

结论：机制与契约成立，拦截率目标要靠真语义模型（bge）
direct 占比 + Step C 抽参后才能验；在此之前不宣称达标。

## Step C 实测（2026-12-15，bge 真口径）

定稿落地：bge 阈值取精度 0.95 档（direct ≥0.80 / margin ≥0.05，
gray 下限 0.70——再低 Top-K 限制伤 LLM 准确率）；种子向量
L2 归一化连续 float32 矩阵一次 matmul（numpy 可选加速，无则
纯 Python 同口径；在线/离线共用同一插件与 models/ 缓存）；
direct 缺槽分流（没说→零 LLM clarify，enum 带选项；说了规则
没抽出→单 schema LLM 补抽，只传唯一工具 schema+原文，未提及
返回 null 后 clarify，禁止回退重选）；规则抽参五类（pattern ID
含通用 *_id token、enum+别名、单布尔开关词、数字+单位、显式/
简单相对日期，另加低风险槽描述示例值抽取）；高风险 direct
满足宽 margin（≥0.10）+无咨询触发词+关键槽确定性填满才跳过
复核直达 confirm，其余保留复核；Step B 的 20 轮无 Step 2
记录查清为 rule_upgrade 绕过粗筛，已收口为 coarse 交叉校验
（一致→Step 3 分流，不一致→窄集复核），规则直出同样交叉校验；
灰区与规则同 top（规则 conf ≥0.85、coarse margin ≥0.03）双信号
一致按 direct 走 Step 3 门禁；边界邻居（enrich_boundary）
薄 margin direct 降级复核。

验收（`examples/validation/results-step-c/`，逐段预测落盘，
全量/单 schema 调用分开统计）：

| 套件 | 结果 | 零 LLM | 调用/轮（分类+填参） |
|---|---|---|---|
| 多轮 320 | 248/320，轮 588/674，漏确认 0 | 61.3% ✅ | 0.62（367+54） |
| 园区盲测 20 | 17/20，轮 61/64，误执行 0 | 57.8% | 0.78（44+5） |
| 单轮 256 | strict 0.9648，误执行 0 | 19.9% | 0.88（197+29） |

Step 2 点积（420 种子 × 512 维，暖机单线程）：P50 0.06ms；
共享 VM 调度抖动使 P99 测得 1.5–4.1ms 不稳定，点积本身远低于
2ms。442 测试全过。

**未达标如实记录**：单轮 strict 0.9648 距 ≥0.965 差 1 条；
单轮零 LLM 19.9%（目标 ≥25%）、盲测零 LLM 57.8%（目标 ≥60%）、
调用/轮三套均 >0.55。五轮迭代证明这组目标在 direct 精度
0.95 档下互相挤压：放宽双信号门禁可涨零 LLM 但单轮 strict
掉到 0.953 且出现误执行，已回退。安全线（误执行/漏确认双 0）
与多轮零 LLM ≥60% 守住；其余差距留待真实日志标定/小模型
插件，不靠降阈值凑数。

## P0 补强（封板前必做，Gemini 定稿）

1. **热更新版本 pin**：state 信封新增 `snapshot_id`
   （`namespace:v{registry_version}:{schema_hash[:12]}`），会话
   绑定发出时的注册表版本，请求全链路同一快照（入口 pin）。
   热更新后 pending/队列引用的工具被删/改名 → 安全取消 +
   clarify，绝不映射近似工具、绝不执行；引用仍有效且契约
   未变 → 重建到新快照；过期/未知 pin 先查引用再重建。
   reload 新增的未标定工具默认不 direct（粗筛与规则路径都
   降级 LLM 复核，无 LLM 时压置信走 clarify）。不做版本
   回滚树（保留既有 5 快照 rollback）。
2. **参数来源 + 硬校验**：每槽记录
   `slot_sources[slot] = {source: rule|entity|llm|user_clarify,
   raw_span}`，随 pending/confirm state 持久化，confirm 结果
   带 `metadata.confirm_display`（值+来源）供 UI 展示。
   单 schema LLM 补抽过 pattern/enum/type/range/length 硬
   校验，不合格丢弃回 missing → clarify。schema default
   默认不算已填，仅 `allow_default=True`（导入器对工具
   schema 自带 default 自动 opt-in）才填。
3. **两个轻量手段**：clarify 追问下一轮直通填槽（单缺槽 +
   规则命中覆盖 ≥60% + 硬校验过 → 跳过 probe 与 LLM 裁决；
   否定/取消/切换/新动作标记一律回退原路径；
   `probe_with_backend` opt-in 不直通）；embedding 前口语
   去噪（清洗你好/请问一下/麻烦帮我看看/谢谢等虚词前后缀，
   只剥词缀且保留 ≥2 字实义）。

P0 验收（`examples/validation/results-p0/`，bge 真口径，
逐段预测落盘，453 测试全过）：多轮 247/320（轮 584/674，
零 LLM 61.6% ≥60% 不退化，0.61 调用/轮，漏确认 0）；
园区盲测 17/20（轮 61/64，零 LLM 54.7%，0.78 调用/轮，
高危 execute 1 次为明确确认，误执行 0）；单轮 strict
0.9648（≥0.96，误执行 0，0.89 调用/轮）。首跑盲测曾掉到
14/20，归因两处并已修：旧 enrich 产物 intents.json 的
schema default 未带 `allow_default`（已按工具 schema 来源
补标 17 处）；肯定答复（确认，就这样）被直通误填自由槽
（已加 affirm 门禁）。

## Step 4 落地（2026-12-16，未发版，等批准 0.6.0）

计划第 1–3 步结论：真 SetFit top1 0.855 / direct 53.5%@0.956
（盲测 0.644 零提升，Gemini 判定数据分布瓶颈、不刷超参）；
GLiNER 灰区归因实体可消歧 26% 触发实测，但 FP16 ONNX
P50 7.0s、增量 RSS ~734MB、direct 14.6%，三项数量级超标
淘汰。组合定稿：SetFit 前置 + Jev/LLM 灰区 + 真实日志回流。

落地（`recognizers/plugins/setfit.py`，默认包仍零依赖，
onnxruntime 为 `intentkit[setfit]` 可选 extra、懒加载）：

- **插件**：ONNX 编码器 + 纯 Python WordPiece 分词（大小写
  敏感，与 bge 训练口径一致，200 条种子与 HF 分词 0 差异）
  + float32 二进制逻辑回归头。direct/gray/low 三态阈值在
  manifest（默认 direct ≥0.25 / margin ≥0.05 / gray ≥0.10，
  Step 1 标定点）；作用域裁剪在 Top-K 截断前；任何加载/
  推理异常降级 gray_zone（引擎再降为全集 LLM 复核），
  不打断识别轮次。单线程推理（内存优先）。
- **产物包**：`manifest.json`（schema_version / model_version /
  toolset_hash / ordered_tool_ids / thresholds / router_mode /
  files / metrics）+ encoder ONNX（保留源文件名，外部权重
  引用内嵌）+ vocab.txt + head.bin。toolset_hash = SHA-256
  （排序后的工具 id + 描述 + 参数名；示例/关键词不入 hash）。
  启动/每轮校验 live hash：漂移禁 direct、压 gray 交 LLM，
  已删工具标签在截断前掩掉。`router_mode` 三档回滚：
  off 不加载模型返回 low（= 无插件行为）；shadow 只算只记
  返回 low（路由零影响）；active 才路由。默认 shadow。
- **日志回流钩子**：每轮一条 `router_decision` JSONL
  （id/ts/namespace/text（可脱敏）/router_mode/model_version/
  双 hash/hash_match/status/decision/candidates/top1/margin/
  latency/final_intent/outcome（离线 join 回填））；
  `AsyncJsonlLogSink` 有界队列 + 后台线程非阻塞写，溢出
  丢弃计数，绝不拖慢识别。灰区与误 direct 样本由此回流
  重训（2–3 分钟/场景）。

验收（`examples/validation/run_setfit_acceptance.py`，
ecommerce 真产物，逐项落盘 `results-step4/`）：四场景全过
（hash 匹配 direct / 低置信 gray·low / hash 漂移 gray /
模型损坏 gray）；干净进程增量 RSS 121MB（≤200MB）、
P50 11.6ms（≤25ms，共享 VM 1.5 核；Step 1 独占测 4.1ms）；
shadow 与无插件路由逐条一致；469 测试全过（453+16 新增）。
**三套 LLM 验收未重跑**（无 chat helper 且约 900 次调用
成本）：不退化证据为 shadow/off 路由恒等（构造保证）+
Step 1 direct 精度 0.956；切 active 前应先 shadow 跑真实
流量、用回流日志重标阈值，再决定是否跑三套验收。

## P1 最小补强（2026-12-16，未发版，等批准）

五能力评审 P1/P2 三项只做一项半，防臃肿：队列依赖执行
明确不做（见下），只补 Top-K 扩容出口与同类实体纠正。

- **Top-K `none_of_above` 出口**：Step 4 LLM 看窄子集时多一个
  出口——明确请求但子集都不匹配填 `none_of_above`，与
  `unknown`（闲聊/域外）区分，不再硬选最接近的。粗筛插件
  契约新增第 5 点：随 Top-K 返回 Rank K+1–2K 尾巴 + 插件自有
  `min_score` 阈值（分数跨插件不可比，阈值随尾巴走；
  embedding/SetFit 用 gray 下限，BM25 用 gray_min_score，
  决策模型用 gray_threshold）。扩容条件全满足才扩：首轮
  top 明确 `none_of_above` + Rank K+1 原始分达阈值；增量调用
  只传 Rank K+1–2K（+ 出口），最多扩 1 次；二次仍
  `none_of_above` 落 unknown/clarify，不第三次、不回头硬选
  Top-K；总排名 ≤5（无尾巴）不扩。trace 记
  `expanded=true/false` 与 `expand_skip_reason`
  （`rank6_below_threshold` / `candidates_le_5`）。
  `none_of_above` 是保留名，永不作为结果 intent 泄漏
  （决策层按 unknown 处理）。
- **同类实体纠正**：活跃补槽/待确认中，裸类型实体
  （「后天」「200块」「不是100，是200块」）满足全条件才
  单槽原子覆盖，零 LLM：槽位类型强锁定（typed/enum/pattern，
  纯自由文本不锁）、无新意图强动作信号、无缺失同类槽
  （有则那是补槽不是纠正）、值硬校验过且主导整句（或带
  显式纠正标记）。待确认中覆盖后重新 confirm，旧的「好」
  不覆盖新参数。多同类已填槽（出发/结束日期）无标记 →
  clarify 问哪个、什么都不覆盖；点名（「结束日期改成后天」）
  只覆盖该槽。trace 记 `slot_overwritten 槽: 旧 -> 新`，
  来源记 `user_clarify` + raw_span。
- **复合编排不做**：`intents` 恰一项镜像顶层结果，复合请求
  以 `Action.ESCALATE` 交宿主；依赖解析、DAG 调度、结果映射、
  事务/回滚归 Agent 规划层。理由同
  「明确不做」的复杂多轮 DAG——意图识别框架不长成编排器。

验收：扩容四路径（扩成功/ Rank6 未达阈值/ ≤5 不扩/二次
none 落 unknown）+ 纠正四类（补槽覆盖/待确认重确认/强动作
阻断/多同类 clarify 与点名覆盖）单测 13 条
（`tests/test_p1_expand_correction.py`，含异步扩容与 BM25
尾巴契约），482 测试全过（469+13）。三套 LLM 验收未重跑：
扩容只在首轮明确 none 时多一次增量调用、纠正是确定性
Step 0 路径，离线数字待真实日志验证 none 触发率后评估。
