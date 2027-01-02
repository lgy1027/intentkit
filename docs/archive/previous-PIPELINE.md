> **历史快照** · 本文记录当时的设计或实验。当前用法见 [项目首页](../../README.md) 和 [API](../API.md)。

# IntentKit 识别流程 · 0.7.0 工作区

**一次请求返回一个结构化决策。** 宿主保存会话状态、校验业务权限并调用工具。
规则、检索、主后端与校准器可以独立替换。图中的 3、4 是可选分支，阶段编号沿用代码和 trace。

```mermaid
flowchart TD
    I["用户输入、history、state、允许的工具"] --> S["固定命名空间快照并校验状态"]
    S --> C{"0 上下文能处理吗？"}
    C -->|确认、取消或明确回答| F["最终授权与状态封装"]
    C -->|复杂补槽| X["固定已选工具，按需调用一次 fill_slots"]
    X --> F
    C -->|新请求或切换话题| R{"1 规则命中且可直达？"}
    R -->|是| L["3 本地提取与规范化"]
    R -->|否，保留提名| B{"2 可选粗筛"}
    B -->|允许直达或未配置主后端| L
    B -->|候选子集或允许的全集| M["4 主后端选工具并提取参数"]
    B -->|明确闲聊且通过检查| F
    M --> G["核对原文、合并参数与上下文"]
    L --> D["5 策略判断和风险确认"]
    G --> D
    D --> F
    F --> H["宿主按 action 分流，保存 next_state"]
```

## 六步

| 阶段 | 主要工作 |
|---|---|
| 0 上下文 | 处理确认、取消、补槽与话题切换。复杂补槽可调用一次固定工具的提取器 |
| 1 规则 | 明确的无参工具可直达。带必填参数的工具命中后获得候选席位 |
| 2 粗筛 | 可选插件在允许范围内召回候选。默认不足 8 个工具时仅保留闲聊检查 |
| 3 本地路径 | 处理已确定工具的参数及无主后端时的降级 |
| 4 主后端路径 | 通常一次选择工具并提取参数。子集未命中且满足扩容条件时可追加一次调用 |
| 5 决策 | 核验参数和候选权限，决定执行、追问、确认、兜底、转人工或交给规划器 |

例如，工具有两个必填参数「人数」和「时长」。用户说“订两个小时，四个人”，模型负责判断
数字的归属，框架按声明的单位、原文和范围校验。只说“订两个小时”时，保留时长并追问人数。
下一轮“四个人”可以在本地完成。只有 `execute` 允许宿主进入工具调用流程。

**直达条件**。启用 `escalate_multi=True` 并配置主后端时，规则和粗筛的工具命中均交主后端复核，支持一次提取多个意图和引用。以下为默认单意图路径。配置主后端时，只要有 `required=True` 的槽位，即使带默认值，规则或粗筛
命中也只能提名。无必填槽时，若规则抽到可选值，或有语义槽且输入不等于裸关键词，
仍交由主后端复核。单纯匹配示例不能证明用户没给参数。直达仍受最终授权和风险策略约束。

**候选范围**。粗筛在 `allowed_intents` 内工作。命中子集之外的明确请求可返回
`none_of_above`。只有插件提供合格的候补列表且预算允许，才追加一次尾部调用。
`unknown` 表示没有可匹配的工具。开启 `escalate_multi=True` 后，后端标记的多意图
交给宿主规划器。详见[多意图交接](../MULTI-INTENT.md)。

## 语义参数与插件契约

内置 `LLMRecognizer` 在同一次请求中选择工具并解释参数。参数说明包括名称、显示名、
必填性、单位、上下界、枚举和伴随条件。推荐先写清相似字段的角色。对于仍易混淆的工具，
可在 `IntentSpec.metadata` 中提供一条人工编写的调用示例。使用合成数据，避免客户信息。

```python
from intentkit import IntentSpec, SlotSpec

reserve = IntentSpec(
    name="reserve", description="预订共享空间",
    slots=[
        SlotSpec("people", type="integer", display_name="人数", unit="人",
                 required=True, minimum=1),
        SlotSpec("duration", type="integer", display_name="时长", unit="小时",
                 required=True, minimum=1),
    ],
    metadata={"input_example": {
        "text": "订两小时，来四个人",
        "slots": {"people": 4, "duration": 2},
    }},
)
```

- **纯分类插件**继续返回 `StageResult(candidates=...)`。引擎保留原有规则抽取和无后端降级行为。
- **抽参插件**可声明类属性 `extracts_slots = True`。只在部分请求抽参时，可逐次返回
  `StageResult(..., extracts_slots=True)`。级联只传递最终采纳阶段的能力。
  当后端选中的工具与最终工具一致时，语义槽缺失会保持缺失，除非存在明确纠正、
  声明的默认值或可继承值。强格式值仍校验并可本地补充。插件返回空槽时也适用。
- **补槽**仍由原有 `fill_slots` / `fill_slots_async` 处理。支持抽参的后端可在一次调用中复核
  复杂回复的语义片段。固定工具的补槽提示仅发送当前工具相关的已填字段，默认隐藏
  自由文本值和金额，展示枚举及经过格式处理的日期、布尔、普通数值。
  传入 `LLMRecognizer(chat, context_mask=redact)` 时，宿主的 `redact(str) -> str`
  负责上下文值的脱敏，包括自由文本。此设置不处理用户原话、对话历史或工具定义。
- **高风险**默认强制确认。只有单一金额、原话数值明确且有指向对象的表达时，
  无币种标记的金额才可作为待确认值。多个数字、单位冲突或无法核对的模型值仍需补充。
- **热更新**会保留新增工具的待校准状态。宿主完成校准后使用
  `engine.reload(calibrated_intents=["reserve"])` 显式解除，裸字符串会被拒绝。
  引擎会对校准重排后的最终候选再次检查。

## 插件机制

插件只换实现，不改流水线；默认包零重依赖（核心纯标准库）。

- **Step 2 粗筛可插拔**：embedding、BM25、决策模型
  （Jev / Laya / Julia 类）、BERT/SetFit 分类器同接口——
  输入文本 + 候选工具集，输出带置信的 Top-K。现有
  `EmbeddingRecognizer`、`DecisionModelRecognizer` 归入此类；
  BM25 使用倒排索引，分数相同按工具名排序。灰区尚有空位时可按中文锚点重合补充候选，
  不挤占已有词法命中，也不授予执行权限。可用 `PYTHONPATH=src python examples/semantic_eval/benchmark.py`
  在 10、50、100、500 个合成工具上测候选召回率与延迟。该测试只测检索。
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
  插件按 `allowed_intents` 裁剪后再截 Top-K。模型分数的含义随插件变化，
  插件自行决定直达、灰区和低置信，框架可按风险、权限和证据降低执行权限。
- **主后端与校准器**的实现协议见 [API §5](../API.md#5-插件-spi)。
  若需要专用实体识别器，可将它封装在自定义后端中，通过 `StageResult` 返回槽值。
  当前没有独立的 `ner=` 构造参数。

## 规模自适应

- 默认 `retrieval_min_tools=8`。允许范围小于门槛时，已配置的粗筛仍可参与闲聊判定，
  但不能直达业务工具或限制主后端的候选范围。
- 达到门槛后，Embedding 即使低分也只传 Top-K。规则提名计入 K，没有可用候选时直接兜底。
  默认只分类一次。需要扩容时显式设置 `max_llm_calls >= 2`。其他检索器可通过 `bounded_top_k` 选择相同行为。
  未配置粗筛时不会自动启用检索器。BM25 默认 `top_k=8`，与引擎的规模门槛相互独立。
- 大工具集建议先限定命名空间或白名单，再根据候选召回、误执行、延迟和 Token 成本选择插件和 K。

---

> **历史实验与早期计划**。以下保留 0.4–0.6 阶段的数据与设计背景。
> 当前行为以上面的流程和 [API](../API.md) 为准，旧实验分数不能代表本工作区。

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
