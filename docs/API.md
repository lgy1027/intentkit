# intentkit 接口文档

当前仓库源码（版本字段为 0.7.0，含未发布变更） · Python ≥ 3.10 · 核心零依赖 · MIT

一句话进来，结构化决策出去：调哪个工具、参数是什么、能不能直接执行。
用法叙事见 [USAGE.md](USAGE.md)，设计见 [PIPELINE.md](PIPELINE.md)。

**术语**（全文统一）

| 词 | 含义 |
|---|---|
| 意图 intent | 用户想干什么，对应一个可路由动作 |
| 槽位 slot | 意图的参数，如城市、金额 |
| 工具 tool | 系统怎么干，定义在框架外，意图用 `tool` 字段指向它 |
| 粗筛 | 流水线第 2 步：把候选从全部工具缩小到 Top-K |
| 北向 / 南向 | 接入方调用框架 / 框架调用接入方的后端与插件 |

两条总原则：**配置错误大声失败**（装配期抛异常），**运行期故障显式降级**
（trace 记录、不崩轮次、不误执行）。详见 §7。

公开入口见附录 C。内部模块和私有参数可能随实现调整，版本变化见[变更记录](../CHANGELOG.md)。

## 1. 快速开始

安装（发行包名 `pyintentkit`，`import intentkit` 不变；PyPI 上的 `intentkit` 是另一个项目，勿装）：

```bash
pip install pyintentkit
pip install "pyintentkit[setfit]"  # 可选：SetFit 粗筛
```

下面是宿主伪代码。`TOOLS`、模型回调、消息流和业务处理函数由应用提供。可直接运行的例子见[使用指南](USAGE.md)。

```python
from intentkit import Action, Engine, LLMRecognizer, import_tools

taxonomy = import_tools(TOOLS)                 # 工具清单 -> 意图定义
engine = Engine(taxonomy, recognizer=LLMRecognizer(chat_fn))

state = None
for user_text in incoming_messages:
    result = engine.recognize(user_text, state=state)
    state = result.next_state                  # 无条件存回，下一轮传回
    if result.action is Action.EXECUTE:
        authorize_and_run(taxonomy.get(result.intent).tool, result.slots)
    elif result.action in (Action.CLARIFY, Action.CONFIRM):
        send_to_user(result.clarify_question)   # 追问 / 确认，等下一轮
    elif result.action is Action.ESCALATE:
        plan_with_host(user_text, result.intents, result.candidates)
    elif result.action is Action.HUMAN:
        hand_off(user_text, result)
    else:
        fallback(user_text)
```

`chat_fn(system_prompt, user_prompt) -> str` 是你包的任意聊天模型
（`temperature=0`，原样返回文本）；框架负责拼 prompt 和解析。
默认只启用规则。语音助手在前面加 ASR、后面加 TTS，
中间这段不变。

---

## 2. 核心概念

当前有六个阶段，其中本地处理与主后端识别是两条路径。[流程图](PIPELINE.md)展示了分支条件。

| 阶段 | 主要工作 |
|---|---|
| 0 上下文 | 处理确认、取消、补槽与话题切换。复杂补槽可调用一次固定工具的提取器 |
| 1 规则 | 明确的无参工具可直达。带必填参数的工具命中后获得候选席位 |
| 2 粗筛 | 可选插件在允许范围内召回候选。默认不足 8 个工具时仅保留闲聊检查 |
| 3 本地路径 | 处理已确定工具的参数及无主后端时的降级 |
| 4 主后端路径 | 通常一次选择工具并提取参数。子集未命中且满足扩容条件时可追加一次调用 |
| 5 决策 | 核验参数和候选权限，决定执行、追问、确认、兜底、转人工或交给规划器 |

**三个边界**：框架通用，场景差异只在配置数据；意图定义在框架里、
工具定义在外面；框架无状态，会话状态由接入方存取，工具执行归接入方。

**六种 action**

| 值 | 含义 | 做什么 |
|---|---|---|
| `execute` | 参数和执行权限通过检查 | 宿主完成业务授权后执行。**只有它能调工具** |
| `clarify` | 歧义、意图待核实或缺槽 | 发 `clarify_question`，下一轮回复带 state 再识别 |
| `confirm` | 风险或候选权限要求确认 | 发确认问题；下一轮「确认/算了」框架自己解析 |
| `fallback` | unknown / 低置信 | 通用 LLM 或引导换说法。**不要凭 `intent` 执行** |
| `human` | 转人工 | text/intent/slots/历史交坐席 |
| `escalate` | 多意图请求 | 交给宿主规划器，`dispatch_all()` 与 `dispatch()` 均保留候选列表 |

`clarify` 返回的 `next_state.context` 必须包含 `clarify_kind`。宿主应原样回传状态。缺失或无效的类型会使状态被重置。

- `disambiguation` 保存两个有序的 `clarify_options`。用户可以回复“第二个”、意图名或显示名。选择后仍需补齐必填槽并通过风险确认。
- `intent_confirmation` 等待用户肯定或否定当前意图。否定会终止本次请求，含糊回复会再次追问，超过次数上限后回退。
- `slot_fill` 通过 `awaiting_slot` 指定已声明且尚未填写的槽位，支持显式追问可选参数。
  简单答复可本地处理。复杂回复可通过 `fill_slots` 或 `fill_slots_async` 一次提取多个字段。
  只从本轮回复提取新值，先前已填参数用于辅助理解。明确纠正可以替换旧值。
  无法可靠绑定必填参数时继续追问。

闲聊占多数的宿主可使用 `Engine(taxonomy)` 做本地识别，保留并回传会话状态。
未命中时由宿主把 `FALLBACK` 交给主对话模型。若配置了 `LLMRecognizer`，
未被规则或上下文处理的消息通常还会产生一次分类调用。

同步和异步路径对主后端异常或空结果均限制执行权限。引擎在决策前过滤
`restrict_to` 之外的候选。扩容失败不会执行已被排除的候选。
候选排序调整后，执行门还会检查最终工具是否仍在等待校准。

---

## 3. 北向 API

### 3.1 意图定义

一个 taxonomy = 一个场景的全部配置。两种来源：工具清单导入（推荐），
或手写 JSON。

```python
from intentkit import Taxonomy, import_tools

taxonomy = import_tools(tools, name="", version="", risk="low")  # MCP/OpenAI/plain 三种工具形状可混排
taxonomy = Taxonomy.load("intents.json")             # 或 from_dict({...})
taxonomy.get("play_music"); taxonomy.names(); len(taxonomy)
```

导入映射：工具名归一化为意图名（`music.play` → `music_play`），
`required` 参数 → 必填槽，枚举/类型/约束透传，`tool` 保留原名。
产物是骨架：工具自身声明的 `risk` 优先保留，未声明的工具使用
`import_tools(..., risk=...)`，可取 `"low"` / `"medium"` / `"high"`，
默认 `"low"`；仅未声明风险的工具会受 `risk="high"` 影响。个别高危
工具则在工具定义里声明或导入后改 `spec.risk`。再补示例/关键词
（原地改后调 `taxonomy.touch()`）。畸形 schema 逐项修复并记入
`spec.metadata["import_warnings"]`，不静默。

意图与槽位字段见附录 A。未知字段、重名、保留名（`unknown` /
`none_of_above`）、非法 `risk`/槽类型/正则都是加载错误（`ValueError`）。

### 3.2 装配 Engine

```text
Engine(taxonomy, recognizer=None, policy=None, coarse_retriever=None, ...)
```

常用参数（全表见 §4）：

- `recognizer`：主后端，常用 `LLMRecognizer(chat_fn)`；不传 = 纯规则。
- `coarse_retriever`：第 2 步粗筛插件（§5.2）。允许范围不足 8 个工具时默认只保留闲聊检查。
- `policy`：`DecisionPolicy` 决策阈值；默认是未校准占位值，上线前用标注集定线。
- `state_secret`：state 经过不可信通道（HTTP 体、前端回传）时必须设。
- `log_sink` / `mask_fn`：日志回流与脱敏（§6.2），日志默认关、
  脱敏默认开（`mask_fn=False` 才留原文）。

一个 Engine 可并发 `recognize()`（前提：后端/插件自身线程安全）；
注册表是不可变快照，热更新换指针不撕裂在飞请求。

### 3.3 识别 recognize

```text
result = engine.recognize(text, history=None, state=None, metadata=None,
                          allowed_intents=None, namespace=None)
result = await engine.recognize_async(text, state=None, history=None, metadata=None,
                                      timeout=None, allowed_intents=None, namespace=None)
```

| 参数 | 说明 |
|---|---|
| `text` | 用户输入，超 `max_text_chars`（默认 2000）截断并在 trace 注明 |
| `history` | `[{"role", "content"}]`，可选 |
| `state` | 上轮 `next_state`；首轮 `None` |
| `metadata` | 透传；`session_id` 进日志，`allowed_intents` 可作为白名单入口 |
| `allowed_intents` | 传意图名的列表、元组、集合或冻结集合。未知名字不匹配工具，格式错误按空白名单处理 |
| `namespace` | 路由到已注册空间（§3.5）；未注册抛 `NamespaceNotFoundError` |
| `timeout` | 仅异步版每轮总预算；超时降级不执行、不抛异常，迟到结果过期作废 |

**结果 `RecognitionResult`**（`to_dict()` 给 JSON 形状）：

| 字段 | 说明 |
|---|---|
| `intent` | 命中意图；兜底或多意图交接等情形可为 `None` |
| `action` | 六值之一（execute / clarify / confirm / fallback / human / escalate） |
| `slots` / `missing_slots` | 规范化参数 / 缺失的硬必填槽 |
| `clarify_question` | clarify/confirm 时问用户的话 |
| `confidence` / `candidates` | 置信度 / 候选排名（各后端分数不可比） |
| `intents` | 子意图列表。多意图交接时按原文顺序保留已验证子项，可能为空。执行权限只看顶层 `action` |
| `next_state` | 存回会话，下一轮原样传回 |
| `slot_sources` | 参数来源和可用证据，如 `source`、`raw_span` |
| `slots_raw` | 部分字段规范化前的文本片段 |
| `turn_id` | 用于关联本轮识别和后续反馈 |
| `trace` / `metadata` | 路由步骤、诊断信息、`llm_calls` 等 |

排查路由时用 `result.explain()`：四行纯文本（决策 / 候选 top1-top2
与 margin / trace 路径 / 分流原因），只格式化结果上已有字段，
不新增采集。阈值在插件与 policy 里，结果上没有，explain 不编造。

### 3.4 多意图与快慢双通道

多意图编排由宿主规划器处理。
开启 `escalate_multi=True` 时，主后端可返回 `StageResult(intents=[...])` 或单意图 `refs`。复合请求返回 `Action.ESCALATE`，按顺序读取 `result.intents`，候选列表仍不携带参数。详见[插件格式和跨轮引用](MULTI-INTENT.md)。

### 3.5 状态、热更新、多租户

`engine.warmup(namespace=None) -> None` 可在启动时为选定空间准备索引；不切换快照或增加版本号。自定义插件可选实现 `prepare(taxonomy) -> None`，只读传入目录，按目录区分索引，失败时抛出异常。热更新与回滚在发布前自动调用该方法，无需额外参数。未实现该方法的插件按原方式运行。

**state** 是不透明值：只按会话存取、原样传回，不读不改不自造。
信封带命名空间、结构哈希、过期、nonce 与可选 HMAC 签名；
验签/命名空间失败整包拒绝，过期/工具契约漂移平滑重置按首轮，
默认对确认和澄清链的执行检查重放。细节见[多轮会话](MULTI-TURN.md)。

**热更新**：`engine.reload(tools=...)` 旁路构建校验后原子发布，
在飞请求用入场快照服务完；门禁失败抛 `ReloadError`，活快照不受影响。
按命名空间保留 5 个历史快照，可用 `engine.rollback()` 回滚。仅刷新
`feedback_examples` 时保留已有 enrich 内容，传入空映射可撤回反馈样例。

宿主在工具清单变化时主动调用 `reload(tools=完整清单)`。移除工具时自动清理该工具继承的反馈，显式提交未知工具的反馈仍会报错。用户权限变化只需传 `allowed_intents`。
快照的 `schema_hash` 表示全目录，状态信封的同名字段按当前上下文涉及的工具计算，包括消歧选项。无关工具增删不打断新签发的会话。相关工具被删除或风险、参数契约改变时仍会重置。

`engine.reload(..., calibrated_intents=["reserve"])` 显式解除指定工具的待校准保护。
参数接受意图名集合或序列，裸字符串、空名称和非字符串元素会被拒绝。可用
`engine.snapshot().new_intents` 查看待校准项。它们跨刷新保留，
不能仅凭规则或粗筛直接执行。模型选中后仍需通过权限、参数和风险检查。

**多租户**：`register_tools(tools, namespace="a")` / `load_namespace(...)`
在一个 Engine 托管多个隔离空间（taxonomy/哈希/日志隔离，后端与 policy 共享）。

**结果回传**：`engine.report_outcome(Outcome.EXECUTED, turn_id=result.turn_id)`；
或存下 `result.turn_id` 隔几轮再
`engine.report_outcome(Outcome.EXECUTED, turn_id=result.turn_id)`
（feedback 记录带 `turn_id`，离线 join 优先用它）
把执行结果回流日志（§6.2）；日志未开时 no-op 返回 `False`。

---

### 3.6 离线 import（工具描述导出意图定义）

```bash
intentkit import tools.json -o taxonomy.json
intentkit import tools.json --risk high -o taxonomy.json # 未声明 risk 的工具默认 high
intentkit import tools.json --enrich -o taxonomy.json   # 连 keywords/examples 草稿一起生成
intentkit import tools.json --enrich --prompt-file p.txt -o taxonomy.json # 换自己的生成提示词
intentkit import tools.json > taxonomy.json             # 不带 -o：taxonomy 打 stdout，报告走 stderr
```

输入是已有工具描述 JSON，格式自动识别：裸工具数组、
`{"tools": [...]}` 包装（MCP `tools/list` 形状）、或单个工具对象；
每个工具可为 MCP（`inputSchema`）/ OpenAI function / plain
（`parameters`）形状，可混排。产物即 §3.1 的导入骨架：
`--risk low|medium|high` 给未声明 `risk` 的工具设默认值，默认
`low`，工具自身声明的 `risk` 优先；schema 修复警告打印在报告里并
保留在 `metadata.import_warnings`。`--name` / `--version` 写入产物。
`--enrich` 额外跑 `enrich_taxonomy` 生成 keywords/examples 草稿，
LLM 端点走 `INTENTKIT_LLM_*` 环境变量，未设则直接报错不写文件
（不静默降级成骨架）。生成提示词有内置默认
（`intentkit.tools.enrich.SYSTEM_PROMPT`），宿主可整段替换：
CLI 用 `--prompt-file <文件>`（仅与 `--enrich` 一起用，文件缺失/
为空直接报错），Python API 用
`enrich_taxonomy(..., system_prompt="...")`（`sync_tools` 同名
参数透传）；替换时须保留默认提示词的输出 JSON 约定，否则解析/
过滤/门禁无素材可处理。keywords 生成口径为覆盖优先：口语动词
变体为主、至少一半须是 examples 的原样子串；生成后框架再从
examples 贪心挖掘口语子串补齐覆盖（报告 `mined_kw` 明示）。
`--out` 与输入同文件会被拒绝。
退出码：成功 0 / enrich 门禁未过但已写文件 1 / 用法、IO、导入错误 2。

### 3.7 离线 lint（工具定义体检）

```python
from intentkit.tools import lint_taxonomy
report = lint_taxonomy(taxonomy)                 # 词法 TF-IDF，阈值 0.60
report = lint_taxonomy(taxonomy, embed_fn=embed) # 语义余弦，阈值 0.85
print(report.to_text())   # 或 report.to_dict() 拿结构化结果
```

```bash
intentkit lint taxonomy.json [--threshold 0.6] [--top 15] [--json]
```

三项检查：描述两两相似（只列最严重的 Top-15 对，附重合词；
边界段（`【边界】`/`边界：`/`注意：`/`Not for:` 等）不计入，避免惩罚已写清边界的描述）、缺描述/缺示例、
规则正则交叉实测（A 的示例命中 B 的正则、共用同一条正则）。
离线工具，零运行时开销；有警告时 CLI 退出码为 1。

### 3.8 离线 shadow 体检（切流判定）

```python
from intentkit.tools import summarize_shadow_logs
report = summarize_shadow_logs(
    "logs.jsonl", profile="prod")
print(report.to_text())      # 六个数 + 逐条门槛 + 分歧样本
report.verdict               # "PASS" | "FAIL" | "INSUFFICIENT_DATA"
report.export_divergences("diff.jsonl")  # 分歧原始记录，查看器可开
```

```bash
intentkit report logs.jsonl [logs.jsonl.1 ...] \
    [--profile prod|dogfood] [--hash <id>|--all-hashes] \
    [--export-divergences diff.jsonl] [--json]
```

吃回流 JSONL（recognition / router_decision / feedback 同流），
按 [SHADOW.md](SHADOW.md) 门槛给三态结论；样本不足强制
`INSUFFICIENT_DATA`。CLI 退出码 PASS=0 / FAIL=1 / 数据不足=3。
`AsyncJsonlLogSink(path, max_bytes=32MiB, backups=5)` 自动轮转，
丢弃计数看 `sink.dropped_count`（溢出/写失败打 warning）。

### 3.9 离线 eval 验收（准确率契约门禁）

```python
from intentkit.tools import run_gate
report = run_gate(engine, examples)  # blind_eval 行: text/intent/slots/action
print(report.summary())              # 意图准确率+误执行+Recall@K
report.gate_passed                   # 高风险误执行=0 且误执行率<=2%
report.export_failures("failures.jsonl")  # trace viewer 可开
```

```bash
intentkit eval taxonomy.json blind_eval.jsonl [--top-k 8] \
    [--max-misexec-rate 0.02] [--no-coarse] \
    [--export-failures failures.jsonl] [--json]
```

LLM 后端走 `INTENTKIT_LLM_*` 环境变量（未设则规则+BM25 粗筛）。
退出码 PASS=0 / FAIL=1 / 错误=2。槽位/动作等细分指标用
`evaluate()`，不在门禁里。
冲突边界建议见 `tools.suggest_conflict_boundaries(taxonomy, chat)`
（只对 lint 冲突对生成建议文本返回、不写 taxonomy，人工审后写入）。

## 4. 配置参考

`Engine` 公开参数建议按关键字传入。未知参数抛出 `TypeError`。

| 参数 | 默认 | 说明 |
|---|---|---|
| `taxonomy` | 必填 | 意图定义 |
| `recognizer` | `None` | 主后端；默认只启用规则，可另外配置粗筛 |
| `policy` | `None` | 自动创建 `DecisionPolicy`（见下） |
| `fast_path` | 内置规则 | 第 1 步；`None` 禁用 |
| `coarse_retriever` | `None` | 第 2 步粗筛插件 |
| `escalate_multi` | `False` | Step 4 检测到多意图时是否返回 `Action.ESCALATE` 升级宿主慢通道 |
| `retrieval_min_tools` | `8` | 工具数低于此跳过粗筛漏斗（闲聊门控仍跑） |
| `calibrator` | `None` | 置信度校准 |
| `rule_accept_confidence` / `rule_accept_margin` | `None` / `None` | 不覆盖快通道自身设置。内置规则默认 0.90 / 0.08 |
| `max_clarify_attempts` | `2` | 补槽、消歧、意图核实和确认的无进展追问上限，见[超限处理](MULTI-TURN.md#什么时候停止追问) |
| `topic_switch_threshold` | `0.85` | 待处理会话中规则探测话题切换及重述的置信度阈值 |
| `state_secret` | `None` | state HMAC 密钥；空串抛错 |
| `state_ttl_seconds` / `pending_confirm_ttl_seconds` | `1800` / `300` | 普通状态与待确认状态的期限（秒）。同链追问不延长父期限，`None` 仅关闭本阶段期限 |
| `replay_guard` | 内存实现 | 待确认和澄清链执行防重放；`None` 关闭 |
| `max_text_chars` | `2000` | 输入硬上限 |
| `max_llm_calls` | `None` | 省略时内置调用预算为 4，按轮统计。自定义后端需自行约束外部调用 |
| `backend_timeout` | `None` | 异步每轮总预算默认超时（秒） |
| `async_max_workers` | `8` | 异步路径同步段有界线程池大小（namespace 共享）；超时线程不强杀，靠 `cancel_requested()` 协作取消 + 迟到结果作废 + 排队任务跳过 |
| `max_stage_candidates` | `16` | 每阶段候选上限（插件边界 cap，防粗筛撑爆 LLM 漏斗） |
| `now_fn` / `state_now_fn` | `None` / `None` | 默认分别使用 `datetime.now` 和 `time.time`。前者解析相对时间，后者判断状态期限 |
| `log_sink` / `mask_fn` | `None` | 日志回流 / 脱敏（None=default_mask，False=原文） |
| `namespace` | `"default"` | 本引擎签发 state 的命名空间 |

`DecisionPolicy`（候选+槽位+风险 → action，纯函数）：

```python
DecisionPolicy(execute_threshold=0.75, clarify_threshold=0.45,
               margin_threshold=0.08, high_risk_always_confirm=True,
               high_risk_threshold=0.92, fallback_action=Action.FALLBACK)
```

内置后端：

```text
RuleRecognizer(accept_confidence=0.90, accept_margin=0.08,
               keyword_direct=False)
LLMRecognizer(chat=None, max_candidates=3, async_chat=None,
              prompt_policy_hints="", *, context_mask=None)
```

传入 `chat`、`async_chat` 中的至少一个。同步调用要求提供 `chat`。
`context_mask` 接受字符串并返回供模型读取的上下文值，作用于会话状态。
它不处理本轮原话、历史消息和工具描述。日志脱敏使用独立的 `Engine(taxonomy, mask_fn=...)`。
配置参数示例和补槽可见性见[语义参数与插件契约](PIPELINE.md#语义参数与插件契约)。
模型输出按不可信输入逐字段校验；
窄子集下模型可答 `none_of_above`（明确请求但子集无匹配），
按预算扩容一次或返回兜底动作，永不作为结果 intent 泄漏。
`prompt_policy_hints` 是宿主注入的优先级约定（如「查询类优先于
办理类」），拼进分类系统提示；框架提示词
本身不含业务域先验，默认空。
分类只要求模型输出单决策 `{"intent","confidence","slots"}`，
单候选下
`policy.is_ambiguous` 返回 `False`，LLM 路径不触发 margin
模糊澄清（「你是想 A 还是 B」）——近距二选一的澄清只剩
规则/粗筛多候选路径。

---

## 5. 插件 SPI

装配与调用示例见[插件指南](PLUGINS.md)。

主后端返回意图候选，可同时提供槽值、原文证据和多意图标志。引擎裁决最终动作。
协议都是结构化 Protocol，鸭子类型即可，无需继承。

### 5.1 后端协议

```python
class MyRecognizer:
    name = "my-backend"
    def recognize(self, request, taxonomy) -> StageResult: ...

class MyAsyncRecognizer:
    name = "my-async-backend"
    async def recognize_async(self, request, taxonomy) -> StageResult: ...

class MyFastPath:                # 第 1 步快通道
    name = "my-fast-path"; is_fast_path = True
    def recognize(self, request, taxonomy) -> StageResult: ...
    def accepts(self, stage) -> bool: ...   # 接受规则证据，是否直达仍受参数和权限约束
```

要点：**无状态 per-call**（可能并发调用，不存 `self`，额外答案走
`StageResult.answers`）；只有同步版的后端在异步路径自动丢线程池。
`request` 含 `text/history/state/metadata/allowed_intents`；
`StageResult` 提供 `candidates`、`decision`、`answers`、`slots`、`slots_raw`、
`trace`、`multi`、`extracts_slots`、`intents` 和 `refs`。引擎会规范化候选并限制数量。

- 仅分类的插件保持原签名即可，默认依赖本地抽取。
- 实现语义抽参的后端可设置类属性 `extracts_slots = True`，或按次返回
  `StageResult(..., extracts_slots=True)`。后端选中最终工具时，未返回的语义字段
  不会用一般模式匹配补猜。明确纠正、声明的默认值、合法继承和强格式规则仍可生效。
  级联保留最终胜出阶段的能力标志。
- 如需补槽，提供 `fill_slots(request, spec, missing)` 或对应异步方法
  `fill_slots_async`，返回 `(slots, slots_raw)`。声明类级能力可让复杂回答的语义片段也进入复核。
  只有单次结果声明能力时，后续新一轮不会自动继承这个标志。

### 5.2 粗筛插件契约

粗筛只缩小作用域、永不抽参。分数跨插件不可比（余弦/概率/BM25
不是一个量），所以阈值归插件、结论以三态上交，引擎只能单向降级：

| `decision` | 引擎动作 |
|---|---|
| `direct_hit` | 有主后端时，带必填槽或检测到可选参数的工具只作提名。其他命中仍需通过最终决策 |
| `gray_zone` | LLM 只在 Top-K 子集内选+填参 |
| `low_confidence` | 声明 `bounded_top_k` 的检索器保留有界候选，其余插件按全作用域处理 |

**有界召回**。直接传入 `coarse_retriever` 的插件可通过正整数属性 `bounded_top_k` 声明低分排序仍可用。Embedding 默认采用自身 `top_k`，引擎同时应用 `max_stage_candidates`。规则提名占用一个席位。有界召回默认不追加尾部分类，显式设置 `max_llm_calls >= 2` 后才允许按插件门槛扩容。其他插件的诊断候选不自动参与。

五条契约：①先按 `allowed_intents` 裁作用域再截 Top-K；
②三态自决，原始分留 candidate 供标定；③无状态 per-call；
④失败即抛错，引擎降为 `low_confidence`，有界检索器无候选时按策略兜底；
⑤可用 `answers["expand"]` 返回候补 `tail` 和插件自定的 `min_score`。
LLM 在子集答 `none_of_above` 且 Rank K+1 达门槛才扩容一次，
扩容只传候补。Fusion 不返回扩容尾部，含 previous 的级联也会移除该字段。

**混合召回**。从 `intentkit.recognizers.plugins` 导入
`FusionRecognizer(recognizers, top_k=8)`。传入非空的同步识别器序列，
配置到 `coarse_retriever`。每个实例最多并行运行 4 个任务，子插件应支持并发并自行设置外部请求超时。
配置示例见[使用指南](USAGE.md)。

- 各路先按允许范围过滤并去重，从第 1 名起按等权 RRF 累加 `1 / (60 + rank)`。
  按理论最高分归一化，同分按意图名排序。分数只用于排名，不代表执行概率。
- 普通 `low_confidence` 诊断候选不参与，声明 `bounded_top_k` 的排名仍可用。
  融合仅返回提名，不透传参数、直接命中或扩容尾部。
- 单路异常时继续使用其他结果。有效候选返回 `gray_zone`，无候选返回 `low_confidence`。
  启用收窄时仍受引擎候选上限及规则提名约束，空结果且无规则提名时兜底。

常用构造示意（`intentkit.recognizers.plugins`，回调由宿主提供）：

```text
BM25Recognizer(top_k=8, k1=1.5, b=0.75, gray_min_score=1.0,
               unknown_direct_max_score=0.0,
               unknown_anchor_coverage_min=0.9)  # 零依赖，永不 direct 工具；零重叠且锚点覆盖达标才 direct UNKNOWN
EmbeddingRecognizer(embed, top_k=8, direct_threshold=0.80,
                    gray_threshold=0.70, direct_margin=0.05)          # embed: list[str]->向量
DecisionModelRecognizer(client, top_k=8, direct_threshold=0.85,
                        gray_threshold=0.40, direct_margin=0.15,
                        include_history=True, include_state=False)  # Jev/Laya 风格
SetFitRecognizer(artifact_dir, top_k=8, threads=1)                    # §6.1
FusionRecognizer(recognizers, top_k=8)
CascadeRecognizer(stages=[Stage(recognizer, accept_confidence=0.85, accept_margin=0.10,
                                input_scope="all")], review_only=False)
```

`Stage.input_scope` 默认为 `"all"`，沿用请求原本的权限范围。
后续阶段设为 `"previous"` 时，同时裁剪意图库和请求白名单，并要求上游继续执行下一阶段。
精排异常、低置信、空结果或首选越界时保留上游结果。显式回到 `"all"` 可再次查看原始允许范围。
使用 `review_only=True` 将级联的工具判断限制为提名，详见[组合示例](USAGE.md#先召回再精排)。

以下为默认级联行为。默认阈值是各自标定点，换向量器/模型必须重标定。`CascadeRecognizer`
透传每阶段的三态 `decision`/`answers`（含 expand 尾巴）/`slots_raw`/`multi`，
冲突按证据强度仲裁、不按位置：工具 `direct_hit` 立即停并透传
（不再用原始分二次判定）；UNKNOWN `direct_hit`（闲聊结论）不挡
后续语义插件救援短指令，后续无工具结论时才成立；`gray_zone`
继续下一阶段并取代旧结论；`low_confidence` 只表示本阶段收窄
不了，永不抹掉前面的 gray Top-K，其诊断候选（如 shadow 路由）
不漏进路由。无三态的普通阶段沿用
`accept_confidence`/`accept_margin`。槽位同理仲裁：语义/自由
文本槽以接地后的后端值为准（规则只是提名），强格式槽以
规则值为准，纠正永远胜出。语义/强格式由
`SlotSpec.extraction_kind`（`semantic`/`strong`）声明——宿主
手写或 importer 按 schema 声明（`x-extraction-kind` 可覆盖）；
未声明时引擎按类型/枚举/pattern 形状推断，trace 记
`declared:`/`inferred:` 依据。并列备选
（“经济舱和商务舱都可以”）两边都不许替用户选，落 clarify。
`DecisionModelRecognizer` 默认不把 dialogue state 发给 client
（state 含槽位明文与签名）；`include_state=True` 显式开启时
签名 `_sig` 仍剥离。`CascadeRecognizer` 阶段间 session 隔离：
每阶段拿请求深拷贝，槽位归作出候选结论的阶段所有、后阶段
取代时整组替换不跨阶段合并（`answers` 漏斗指引仍合并）。

候选带执行权限 `Candidate.authority`（`direct` / `nominate_only` /
`needs_review` / `veto`，`None`=未声明）与 `authority_reason`。
policy 只封顶：只有 `direct` 可执行（仍过缺槽/高风险确认门），
`nominate_only`/未声明至多 clarify，`needs_review` 先 confirm，
`veto` 落 fallback；confidence 只在同一权限层内排序、不跨层升权，
后端失败只降权。`direct` 由内置 LLM、规则 `accepts()`、粗筛
`direct_hit`、用户确认，或宿主把识别器装为主后端时盖章；
识别器显式声明的 `nominate_only`/`needs_review`/`veto` 永不被引擎升级。
所有路径封存前过单一最终授权校验：非 `direct` 的 EXECUTE
一律降级，authority 在管线变换中单调不增（消歧选项携带各自
authority，veto 不进选项、needs_review 选中仍须 confirm）；
粗筛 `direct_hit` 只属于插件实际 top，被排除时次选降级评审；
`pending_confirm` 带稳定 `confirm_id` 单次消费，重问/分叉只
执行一次；NaN/inf/越界分数丢弃不钳制；enum/bool 必填槽位须
有原文接地；用户纠正值赢规则/旧状态值；rule boost 后 LLM
候选池 ≤16。
多轮状态新增最小槽位账本 `slot_ledger`（value/evidence/source/status，
相对量另记 base/delta/resolved）：「再加两个人」按账本基线解析，
无基线则 clarify 不把增量当绝对值；高风险确认弱应答（「嗯」）只重问不执行，
`pending_confirm` 带绝对过期时间、重问不顺延，`origin_text` 只写一次。

---

## 6. 产物包与日志

### 6.1 SetFit 产物包

与工具集同版本发布的不可变单元：`manifest.json` + 编码器 ONNX
（文件名内嵌权重引用，改名会断）+ `vocab.txt` + `head.bin`。

manifest 关键字段：`schema_version`（当前 1）、`model_version`、
`toolset_hash`、`ordered_tool_ids`（分类头标签序）、`thresholds`
（缺省 direct 0.25 / gray 0.10 / margin 0.05，合成集标定点，
须在真实日志重标）、`router_mode`、`embedding_dim`、`files`、`metrics`。

- **hash 绑定**：`toolset_hash` 是工具集（id+描述+参数名）的 SHA-256。
  检测到哈希变化时，将直接命中降为 `gray_zone`，并过滤已删除标签。新增类别需要重新训练和发布产物。
- **router_mode 三档**：`off` 不加载恒 low；`shadow` 只算只记、路由零影响
  （默认，先影子跑真实流量重标阈值）；`active` 正常三态路由。构造参数可覆盖。
- 产物损坏/模型缺失/onnxruntime 缺席都降级 gray，不抛进轮次。

### 6.2 日志回流

默认关；开启后默认 `default_mask` 脱敏，保留原文须显式
`mask_fn=False`，也可传自定义 `mask_fn`（入 sink 前脱敏）
（采样/标注/回流/留存规则见 SHADOW.md「取证」）。

```python
from intentkit import AsyncJsonlLogSink, Outcome, default_mask
engine = Engine(taxonomy, recognizer=LLMRecognizer(chat_fn),
                log_sink=AsyncJsonlLogSink("logs.jsonl"),
                mask_fn=default_mask)
engine.report_outcome(Outcome.USER_CORRECTED, turn_id=result.turn_id,
                      correct_intent="play_music")
```

同一日志流三种记录（`kind` 区分）。每轮一个 `turn_id` 同时写进
`recognition` 与 `router_decision`（也盖在
`RecognitionResult.turn_id` 上供宿主存下），离线精确 join；
宿主保存 `result.turn_id`，以此关联反馈与识别记录。

| kind | 内容 |
|---|---|
| `recognition` | 每轮识别记录，可结合 `turn_id`、结果、trace 和延迟排查分流 |
| `feedback` | `report_outcome` 一条：log_id、turn_id（宿主传了才有）、outcome（executed/cancelled/user_corrected 等）、correct_intent |
| `router_decision` | SetFit 每轮一条：turn_id、双 hash、decision（实际路由结论，shadow 下恒 low_confidence）、raw_decision（原始三态，shadow 验收看它）、top1/top1_confidence/top1_risk/margin（判 unknown 时也保留粗筛 top1 分数）、status、latency，及同 recognition 的观察字段 |

`AsyncJsonlLogSink` 有界队列+后台线程，溢出/写失败计入
`dropped_count` 并打 warning，`max_bytes` 自动轮转（默认
32 MiB、留 5 份），不阻塞主链路。
本地查看用 `tools/trace_viewer.html`（单文件拖入 JSONL，数据不出本机）。

---

## 7. 错误与降级

**装配/配置期——大声失败，修配置：**

| 情形 | 异常 |
|---|---|
| taxonomy 形状/未知字段/重名/保留名/非法 risk、槽类型、正则 | `ValueError` |
| 工具名不可归一化/碰撞 | `ValueError` |
| Engine 未知参数 | `TypeError` |
| 空 namespace、空 `state_secret`、`retrieval_min_tools<1` | `ValueError` |
| 未注册 namespace | `NamespaceNotFoundError`（KeyError 子类） |
| reload 门禁失败、rollback 无历史 | `ReloadError`，活快照不受影响 |

**运行期——显式降级，trace/metadata 记录：**

| 情形 | 降级 |
|---|---|
| 粗筛抛错/产物损坏 | 收窄已启用时，有界检索器只保留有效规则提名，无提名则兜底。普通插件降为低置信 |
| 粗筛 hash 漂移 | 禁直达压 `gray_zone` |
| 主后端抛错/返回畸形 | 丢畸形字段，退规则候选 |
| 异步超时 / 内置模型调用超上限 | 超时不得执行，超限调用不发出 |
| LLM 槽值不在原文/越界/非枚举 | 丢弃不可信值，缺少必填参数时追问 |
| state 验签/命名空间失败 | 整包拒绝 |
| state 过期/契约漂移 | 平滑重置按首轮 |
| 重复执行同一待确认或澄清链 | 配置的兜底动作 + `replay_blocked` |
| 日志 sink/mask 抛错 | 吞掉不打断轮次 |

---

## 附录 A. 意图与槽位字段

`IntentSpec`：

| 字段 | 默认 | 说明 |
|---|---|---|
| `name` | 必填 | 唯一；`unknown`/`none_of_above` 保留 |
| `description` | `""` | 写清边界与近义区别，LLM 主要看它 |
| `display_name` | `None` | 用户可见名，话术优先用它 |
| `examples` / `keywords` / `patterns` | `[]` | 示例说法 / 关键词 / 正则（加载期校验） |
| `slots` | `[]` | 槽位定义 |
| `risk` | `"low"` | `low`/`medium`/`high`；high 默认一律 confirm |
| `tool` | `None` | 外部工具名指针 |
| `rule_fast_path` | `"exact"` | 只接受字符串 `full`/`guarded`/`exact`/`off` |
| `group` | `None` | 宿主分组元数据；运行时不消费（导入器透传、序列化往返不变） |
| `metadata` | `{}` | 可在 `input_example` 提供一条含 `text`、`slots` 的合成调用示例 |

`SlotSpec`：

| 字段 | 默认 | 说明 |
|---|---|---|
| `name` | 必填 | 对应工具参数名 |
| `description` / `display_name` | `""` / `None` | 说明 / 用户可见名 |
| `required` / `soft_required` | `False` | 硬必填阻塞执行；软必填只收集不阻塞 |
| `default` / `allow_default` | `None` / `False` | 默认值；不允许时仍追问，不静默用没给的值 |
| `type` | `"string"` | string/number/integer/money/date/time/datetime/enum/boolean |
| `pattern` | `None` | 正则，一个捕获组或命名组=槽名 |
| `choices` / `choice_aliases` | `None` / `{}` | 枚举允许值 / 码→用户说法别名 |
| `free_text` | `False` | 定向追问时允许简单回答直接填值 |
| `prompt` | `None` | 缺槽追问话术 |
| `minimum`/`maximum`/`min_length`/`max_length` | `None` | 约束；越界回退缺失 |
| `inheritable` | `False` | 同意图追问时允许短期继承。金额、数量、标识符通常保持关闭 |
| `unit` | `None` | 数量单位，如“人”“小时”，帮助区分同类型字段 |
| `extraction_kind` | `None` | `semantic` 交给抽参后端理解，`strong` 允许强格式解析，省略时由类型和模式推断 |
| `pattern_source` | `None` | `schema` 或 `enrich`，记录正则来源，供增量同步使用 |
| `requires_any_of` | `[]` | 当前字段有值时，列表中至少还需一个同工具的其他字段 |

规则按工具声明的 `pattern`、枚举和类型提取参数。参数名只标识字段。
例如 `invoice_title` 不会自动匹配订单号，`phone` 也需要显式声明匹配规则。
数字后面的量词本身不能确定参数归属。建议用 `pattern=r"(\d+)分钟"` 等显式声明单位。
多个数字参数缺少明确绑定时，规则层留空，交由模型或后续定向追问补全。
模型返回的编号即使格式正确，也必须有用户原文依据。

## 附录 B. state 信封

```json
{"v": 1, "ns": "default", "schema_hash": "...", "exp": 1234567890.0,
 "nonce": "...", "snapshot_id": "default:v3:abc123...",
 "context": {}, "_sig": "..."}
```

结构哈希覆盖意图、风险、工具引用、槽位类型、枚举别名、默认值、范围和伴随约束等。
只追加示例不会重置会话。签名或命名空间不匹配时拒绝旧状态，过期或结构漂移时重置。
状态按会话隔离，原样存取。确认或澄清链上的执行还受防重放检查。

## 附录 C. 顶层导出与适配器

`from intentkit import ...`：`Engine`、`Taxonomy`、`IntentSpec`、
`SlotSpec`、`RecognitionResult`、`SubIntentResult`、`Candidate`、
`TraceStep`、`Action`、`DecisionPolicy`、`Recognizer`、
`AsyncRecognizer`、`FastPathRecognizer`、`Calibrator`、`StageResult`、
`RuleRecognizer`、`LLMRecognizer`、`import_tools`、
`tools_to_taxonomy_dict`、`AsyncJsonlLogSink`、`Outcome`、
`ReplayGuard`、`UNKNOWN`、`NONE_OF_ABOVE`、`NamespaceNotFoundError`、
`ReloadError`、`__version__` 等。插件在 `intentkit.recognizers.plugins`，
离线工具在 `intentkit.tools`。

可选适配器（`intentkit.adapters`，不 import 目标框架）：
`Dispatcher`（按 action 分发 handler）、`make_triage_node`（LangGraph）、
`make_wsgi_app`（HTTP）、`intentkit.adapters.mcp`（MCP stdio）。

适配器的安全配置与动作分发见[接入指南](INTEGRATION.md)。
