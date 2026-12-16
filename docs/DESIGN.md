# intentkit 设计文档

> 适用版本：**0.6.0**。本文描述当前版本的定位、契约、意图定义格式、
> 识别流程、状态机、置信度与校准、安全边界，以及关键架构决策的理由。
> 使用方法见 [USAGE.md](USAGE.md)，多意图细节见
> [MULTI-INTENT.md](MULTI-INTENT.md)，槽位规范化细节见
> [SLOT-NORMALIZATION.md](SLOT-NORMALIZATION.md)，验证数字见
> [VALIDATION-8-SCENARIOS.md](VALIDATION-8-SCENARIOS.md)，公平基准见
> [BENCHMARK-FC.md](BENCHMARK-FC.md)。
> [DESIGN-v1.md](DESIGN-v1.md) 是早期设计稿，保留作历史记录；
> 与本文冲突时以本文和 0.6.0 代码为准。

![intentkit 架构](architecture.png)

**整体架构核心未变**：契约 + 意图定义格式 + 评估闭环、工具定义
外置（意图在内、工具在外）、框架无状态（state 由调用方持久化）。
v0.4 演进的是**生产级边界层**——安全（state 信封、allowed_intents
白名单、ReplayGuard 防重放）、隔离（namespace 硬隔离）、热更新
（不可变快照原子替换）、性能与多轮机制补强。v0.5 架构翻转为
**六步级联流水线**（会话短路 → 精确规则 → 粗筛 Top-K → 分层
抽参 → LLM 只看 Top-K 兜底 → 状态机执行门），LLM 只兜底。
v0.6 落地 **SetFit 前置路由**：ONNX 插件 + 产物包（manifest
含 toolset_hash 绑定、hash 漂移降 gray、router_mode
off/shadow/active 默认 shadow）+ router_decision 日志回流；
GLiNER 灰区消歧实测淘汰（延迟约 7s、增量内存约 734MB），
灰区走 Jev / LLM，真实日志回流重训是后续主线。流水线定稿
与全部实测数字见 [PIPELINE.md](PIPELINE.md)。

## 1. 定位

intentkit 是一个**通用意图识别框架**：一句话进来，结构化决策出去——
意图、槽位、置信度、动作（execute / clarify / confirm / fallback / human）。
它服务通用 Agent、语音助手和各类垂域 Agent。

一句话原则：

> **框架通用，场景差异只落在配置和数据上，不落在代码上。**

不可能、也不应该为每个场景单独做一套。随场景变化的东西全部是
配置或数据：

| 差异 | 语音助手 | 通用 Agent | 垂域 Agent |
|---|---|---|---|
| 意图清单 | 播放/暂停/音量/天气… | 查资料/写代码/订票/闲聊… | 该领域的业务动作 |
| 槽位 | 歌名、城市、时间 | 关键词、文件、日期 | 订单号、金额… |
| 延迟要求 | 毫秒级，本地小模型 | 秒级可接受，LLM 可用 | 看业务 |
| 风险与兜底 | 听错了重问 | 低置信度追问 | 高风险确认/转人工 |
| 标注数据 | 指令语料 | 对话日志 | 业务日志 |

这些差异的载体是：意图定义文件（taxonomy）、策略参数（阈值/风险）、
选哪个识别后端。换场景 = 换一份配置，不改框架代码。

不随场景变化的是框架本体五件：

1. **契约**：输入 = 用户话语 + 上下文状态；输出 = 意图 + 槽位 +
   置信度 + 动作（§2）。
2. **意图定义格式**：名字、描述、示例、槽位、风险等级（§3）。
   意图粒度原则：一个意图 = 一个可路由的动作，互斥，且永远有 unknown。
3. **上下文机制**：补槽、取消/切换、改口、确认，状态由调用方
   持久化（`next_state`），框架本身无状态（§7、ADR-4）。
4. **决策策略**：置信度 / margin / 槽位完整性 / 风险 → 动作（§5.4）。
5. **评估闭环**：标注集格式、准确率/混淆对/兜底率。没有评估，
   阈值就是拍脑袋；置信度必须靠标注集校准，不能跨后端直接比（§8）。

识别后端（规则 / embedding / LLM / 决策模型 / 微调小分类器）只是契约
后面的可替换实现，不是框架本体，按场景的延迟、成本、数据条件选。
默认只推一个组合：**LLM 结构化输出（零数据可用）+ 规则快速通道**。
其余后端是可选插件（`intentkit.recognizers.plugins`），不进核心叙事。

### 1.1 范围红线（不做）

- 不做对话管理：流程编排、任务规划、多步工具调用是上层 Agent 的事；
  框架只回答"这句话是什么意图、参数是什么、该不该执行"。
- 不做槽位之外的通用信息抽取平台。
- 不预先堆适配器；对接靠契约 + 一层薄映射，按需加。
- 不在没有标注数据时讨论哪个后端更准。
- 不执行工具、不生成回复话术（澄清/确认问句除外，那是决策的一部分）。

### 1.2 通用性怎么验证

框架通用 ≠ 不验证。用形态差异最大的参照场景当测试夹具，同一套核心
代码、只换配置跑通，才算通用：

1. 语音助手：短指令 + 强槽位 + 多轮补槽（音乐/天气/家居）；
2. 通用 Agent：开放式请求路由到工具/子 Agent，unknown 占比高；
3. 垂域客服：高风险意图要确认，兜底转人工。

参照场景是夹具，不是产品边界；新场景接入 = 写一份意图定义 +
准备标注集评估，不改核心。在此之上，0.3.0 还做了八个真实形态场景
（每场景 39–43 个工具、共 328 个）的端到端验证，数字与局限见 §10。

运行形态：核心零第三方依赖，Python ≥ 3.10。`chat_fn`/`embed_fn` 由
调用方注入，框架不 import 任何模型 SDK。HTTP 服务、MCP server、
LangGraph 形状的节点都是可选适配器（`intentkit.adapters`），不进核心，
也不 import 目标框架。

## 2. 契约

契约是框架的第一公民。后端、策略、适配器都可以换，契约不变。

### 2.1 输入

入口是 `Engine.recognize()`（同步）与 `Engine.recognize_async()`（异步），
契约完全一致：

```python
from intentkit import Engine, LLMRecognizer, Taxonomy

taxonomy = Taxonomy.load("voice-assistant.json")
engine = Engine(taxonomy, recognizer=LLMRecognizer(chat_fn))

result = engine.recognize("我想听歌", state={})
# result.action == Action.CLARIFY, result.clarify_question == "想听什么歌?"
result = engine.recognize("晴天", state=result.next_state)
# result.intent == "play_music", result.slots == {"song": "晴天"},
# result.action == Action.EXECUTE
```

| 参数 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `text` | `str` | ✓ | 用户本轮话语。超过 `Engine(max_text_chars=2000)`（默认）会被截断并在 trace 注明 |
| `state` | `dict` | | 上一轮返回的 `next_state`，原样传回；首轮传 `{}` 或省略。当作不透明值存取，不要解析、不要改 |
| `history` | `list[dict]` | | 可选对话历史，元素形如 `{"role": "user", "content": "..."}`，给 LLM 后端做指代理解；后端只取最近几轮且有长度上限 |
| `metadata` | `dict` | | 可选元数据。框架识别的键：`queue_fill`（给队列子意图注入依赖槽位，§7.6）、`session_id`（日志回流时关联会话）、`context_entities`（宿主投影的结果实体，§7.5）、`allowed_intents`（白名单的 metadata 入口）；其余键框架不解释，随请求传给后端 |
| `allowed_intents` | `list[str]` | | 本轮可用意图白名单（RBAC/登录态/流程阶段裁剪）。两级路由与 prompt 拼装前过滤，规则/LLM/pending 裁决/残余探针/队列全覆盖，白名单外意图不可达；中途降权剥离 pending 流程、队列项降 fallback 永不执行。未知意图名抛 `ValueError`，空列表 = 无意图可达 |
| `namespace` | `str` | | 目标 namespace（多租户硬隔离，§6.1）。不传落 `"default"`；未注册抛 `NamespaceNotFoundError`，不静默回退到别的租户注册表 |
| `multi_intent` | `bool` | | 单次覆盖复合请求拆分开关；省略时用 `Engine(multi_intent=True)` 的默认值 |
| `residual_probe` | `bool` | | 单次覆盖残余扫描探针开关；省略时用 `Engine(residual_probe=True)` 的默认值 |
| `timeout` | `float` | | 仅 `recognize_async`：单次主后端调用超时（秒）。`None` 用 `Engine(backend_timeout=...)`，`<=0` 关闭。超时不抛异常，本轮降级为规则候选并写 trace；`CancelledError` 一律向上传播 |

输入是防御性处理的：`text` 非字符串会被转成字符串，`history`/`state`/
`metadata` 类型不对时按空处理，不崩。state 的格式与签名校验见 §2.3、§9.1。

`Engine` 的全部配置只有一条通道——显式关键字参数
（`Engine(taxonomy, recognizer=..., policy=..., fast_path=...,
calibrator=..., state_secret=..., ...)`），未知参数直接 `TypeError`。
没有配置对象、没有 `**overrides` 第二通道（ADR-3）。

线程安全：一个 Engine 可被多线程并发 `recognize()`——每轮状态只走
参数/返回值，trace 随结果传递，不用共享可变属性。taxonomy 是
不可变快照的一部分（§6.1）：识别入口钉住当前快照引用整请求只读，
`reload()` 旁路构建校验后原子替换指针，在飞请求不撕裂、读无锁；
原地改 taxonomy 不再自动生效，变更走 `reload`。前提仅剩
recognizer/`chat_fn` 本身线程安全。

### 2.2 输出

`recognize()` 返回 `RecognitionResult`（`result.to_dict()` 可 JSON 化）：

| 字段 | 类型 | 说明 |
|---|---|---|
| `intent` | `str \| None` | 识别出的意图名。`None` = unknown/超出范围，**不是错误**。复合请求时是第一个子意图 |
| `confidence` | `float` | top 候选的置信度（0–1）。未配校准器时是后端原始分数，不是概率，见 §8 |
| `action` | `Action` | 决策动作，五选一，见下表。复合请求时是队列中第一个需要用户介入的子意图的动作 |
| `candidates` | `list[Candidate]` | top-k 候选（意图、置信度、`source` 来源、`evidence` 证据、后端抽的槽位），按置信度降序。调用方可以自己做二次决策 |
| `slots` | `dict` | 槽位值。声明了 `type` 的槽位给规范化值（明天→ISO 日期、三百块→300），工具可直接用 |
| `slots_raw` | `dict` | 原话片段，只收录被规范化改变的槽位（如 `{"date": "明天"}` 对应 `slots={"date": "2026-12-14"}`）；未声明类型的槽位永不出现 |
| `missing_slots` | `list[str]` | 还缺的必填槽位名 |
| `intents` | `list[SubIntentResult]` | 子意图队列：单意图时只有一个元素，复合请求时每段一个、按说话顺序。见 §7.6 |
| `clarify_question` | `str \| None` | `action` 为 clarify/confirm 时要问用户的话；其余为 `None` |
| `source` | `str` | 做最终判断的阶段，如 `rule`（规则快通道）、`llm`（主后端）、`state`（上下文层） |
| `next_state` | `dict` | 下一轮要传回的状态，格式见 §2.3。调用方存下来、原样传回 |
| `trace` | `list[TraceStep]` | 每阶段的 `stage`/`detail`/`latency_ms`，线上可观测；降级、丢弃、截断都在这里说明，不静默 |
| `metadata` | `dict` | 附加信息，如 `cancelled_intent`（被取消的意图）、`unfulfilled`（未办成的子意图 id 列表）、`dropped_queue`（话题切换放弃的队列）、`residual_probe`（探针命中信息）、`log_id`（开启日志时）、`namespace`/`registry_version`（本轮服务的快照）、`llm_calls`（`{used, limit, exceeded}` 调用预算账）、`state_reset_reason`（`expired`/`schema_drift` 平滑重置）、`state_rejected_reason`（验签/跨 ns 严格拒绝）、`replay_blocked`（高危确认重放被拦） |

`action` 五选一：

| 值 | 含义 | 调用方该做什么 |
|---|---|---|
| `execute` | 意图确定、槽位齐全、风险允许 | 执行对应工具/handler |
| `clarify` | 歧义，或缺必填槽位 | 把 `clarify_question` 问给用户，下一轮带 `next_state` 回来 |
| `confirm` | 听懂了，但风险高 | 把 `clarify_question` 问给用户确认；用户答复后带 `next_state` 回来 |
| `fallback` | unknown 或置信度太低 | 走通用兜底（闲聊、搜索、"没听懂"话术） |
| `human` | 转人工 | 垂域场景把 unknown/低置信度交给人，由 `DecisionPolicy(fallback_action=Action.HUMAN)` 配置 |

示例（"我想听歌"一轮的输出形状）：

```json
{
  "intent": "play_music",
  "confidence": 0.93,
  "action": "clarify",
  "candidates": [{"intent": "play_music", "confidence": 0.93,
                  "source": "llm", "evidence": "...", "slots": {}}],
  "slots": {},
  "slots_raw": {},
  "missing_slots": ["song"],
  "intents": [{"id": "main", "text": "我想听歌", "intent": "play_music",
               "confidence": 0.93, "action": "clarify", "slots": {},
               "slots_raw": {}, "missing_slots": ["song"],
               "clarify_question": "想听什么歌?",
               "depends_on": null, "pending_slots": []}],
  "clarify_question": "想听什么歌?",
  "source": "llm",
  "next_state": {"v": 1,
                 "context": {"active_intent": "play_music", "slots": {},
                             "awaiting_slot": "song", "attempts": 0}},
  "trace": [{"stage": "llm", "detail": "top=play_music conf=0.930",
             "latency_ms": 412.0}],
  "metadata": {}
}
```

子意图 `SubIntentResult` 的字段：`id`（跨队列轮次稳定的幂等键）、
`text`（原文片段）、`intent`（`None` = 未办成段）、`confidence`、
`action`、`slots`、`slots_raw`、`missing_slots`、`clarify_question`、
`depends_on`（前置子意图 id）、`pending_slots`（等依赖结果填充的槽位）。

调用方执行复合结果的规矩：按 `intents` 顺序执行 `execute` 项，遇到
第一个 `clarify`/`confirm` 停下问用户（队列状态在 `next_state` 里），
`fallback` 项是明示的未办成项（`metadata["unfulfilled"]`），不静默
丢弃。`intentkit.adapters.Dispatcher.dispatch_all(result)` 按此顺序分发。

### 2.3 状态（next_state）格式

唯一格式，空状态是 `{}`：

```json
{"v": 1, "ns": "default", "schema_hash": "…", "exp": 1765689600,
 "nonce": "…", "context": {...}, "queue": {...}, "_sig": "..."}
```

- `v`：格式版本，当前恒为 `1`（`intentkit.STATE_VERSION`）；
- `ns` / `schema_hash` / `exp` / `nonce`：**state 信封**（§9.1）——
  所属 namespace、结构契约哈希、过期时间戳、本次签发的随机 id，
  全部进 HMAC 签名覆盖；
- `context`：上下文命名空间，上下文层拥有（待确认、待补槽、待澄清、
  上一意图、`recent_entities` 结果实体缓冲等键，§7）；
- `queue`：队列命名空间，仅复合请求进行中时出现，队列管理器拥有，
  暴露 `remaining`/`in_flight`/`depth`；
- `_sig`：HMAC 签名，仅配置了 `state_secret` 时出现（§9.1）。

调用方不需要理解内部结构，存下来传回即可。校验顺序固定
「安全拦截在前、平滑重置在后」：① HMAC 验签 → ② ns 匹配
（①②失败严格整包拒绝，`metadata.state_rejected_reason`）→
③ exp 过期 → ④ schema_hash 漂移（③④失败平滑清空
pending/queue/recent_entities 按全新首轮处理，
`metadata.state_reset_reason`）→ ⑤ 高危 confirm→execute 时
ReplayGuard 消费 nonce。畸形 context（已知键类型不对）整包丢弃
重置，永不抛异常。v0.3 无信封 state：未设密钥或同密钥签名时
平滑接受续用；v0.4 新启用密钥时旧未签名 state 明确拒绝重置
（迁移说明见 CHANGELOG）。

## 3. 意图定义格式

一份 JSON 文件就是一个场景的全部配置。换场景 = 换文件。
格式只有一种形状：

```json
{
  "name": "voice-assistant",
  "version": "1",
  "intents": [
    {
      "name": "play_music",
      "description": "播放指定的歌曲或歌手，不含暂停、切歌",
      "display_name": "播放音乐",
      "examples": ["我想听歌", "放一首晴天", "来点音乐"],
      "keywords": ["听歌", "放歌"],
      "slots": [
        {"name": "song", "description": "歌名或歌手", "required": true,
         "free_text": true, "prompt": "想听什么歌?"}
      ],
      "risk": "low",
      "tool": "music.play"
    },
    {
      "name": "apply_refund",
      "description": "申请退款或退货，不含查订单状态",
      "display_name": "申请退款",
      "examples": ["我要退款", "这个东西退掉"],
      "keywords": ["退款", "退货"],
      "slots": [
        {"name": "order_id", "description": "订单号", "required": true,
         "pattern": "[A-Z]{2}\\d{6}", "prompt": "请提供订单号"}
      ],
      "risk": "high",
      "tool": "order.refund"
    }
  ]
}
```

`name`/`version` 可省。纯列表、未知顶层键、意图/槽位对象里的未知字段
都是**加载错误**——配置笔误不静默吞掉。加载入口：
`Taxonomy.load(path)` / `Taxonomy.from_dict(d)`，导出
`taxonomy.to_dict()` / `taxonomy.save_json(path)`。
`taxonomy.validate()` 做软检查并返回警告列表（缺描述、缺示例、
必填槽位缺追问话术），硬错误（重名、非法 risk、坏正则等）在
`register()` 加载期直接抛 `ValueError` 并指出是哪个意图。

### 3.1 意图字段（IntentSpec）

| 字段 | 必填 | 默认 | 说明 |
|---|---|---|---|
| `name` | ✓ | — | 意图名，全局唯一，一个意图 = 一个可路由的动作。保留名 `unknown` 不能用 |
| `description` | 强烈建议 | `""` | 给识别后端看的边界描述，写清包含什么、排除什么。LLM 后端主要靠它；缺失时 `validate()` 警告 |
| `display_name` | | `None` | 给用户看的名称，澄清/确认话术优先用它，缺省回退意图名——内部名（如 `apply_refund`）不该出现在话术里 |
| `examples` | 建议 | `[]` | 示例说法，规则/embedding/LLM 后端都靠它；每意图 3–10 条起步。必须是字符串列表，裸字符串是加载错误 |
| `keywords` | | `[]` | 规则快通道关键词 |
| `patterns` | | `[]` | 规则快通道正则，加载期做 ReDoS 检查（§9.4） |
| `slots` | | `[]` | 槽位定义，见 §3.2 |
| `risk` | | `"low"` | `low`/`medium`/`high`。`high` 默认一律 confirm（§9.5） |
| `tool` | | `None` | 指向外部工具名的**引用**，只是引用，不是工具定义（§4） |
| `rule_fast_path` | | `true` | 规则快通道对该意图能走多远，四级：`true`（full，可跳过主后端）/`"guarded"`（只认强证据、分数封顶 0.89、必经主后端复核）/`"exact"`（只保留精确示例与正则）/`false`（off，只走主后端）。由 enrichment 门禁分级（§4.2）；写进 `metadata` 是加载错误，它是显式字段 |
| `group` | | `None` | 两级路由的分组名（§5.3）；不写则按名称/描述/关键词/示例确定性自动聚类 |
| `metadata` | | `{}` | 自由扩展（权限范围、领域标签等）。已知键有常量：`imported_from_tool`、`import_warnings`、`enriched_by`、`enrich_self_check`、`enrich_boundary` |

### 3.2 槽位字段（SlotSpec）

| 字段 | 必填 | 默认 | 说明 |
|---|---|---|---|
| `name` | ✓ | — | 槽位名，意图内唯一 |
| `description` | | `""` | 给后端看的槽位说明 |
| `display_name` | | `None` | 给用户看的槽位名，话术优先用它 |
| `required` | | `false` | 必填槽位缺失时 action=clarify 追问 |
| `type` | | `"string"` | 值类型，见下。只有声明了非 string 类型的槽位会被规范化 |
| `pattern` | | `None` | 正则抽取，一个捕获组（或与槽位同名的命名组）。优先于类型抽取器；加载期做 ReDoS 检查 |
| `choices` | | `None` | 允许值枚举，抽到的值不在列表内会被拒绝。`type="enum"` 时必填 |
| `choice_aliases` | | `{}` | 枚举双语别名 `code -> [中文说法]`（如 `annual -> [年假, 年休假]`）。抽取/校验/grounding 一律先归一到 code，LLM prompt 以 `annual(年假)` 对照呈现并要求填 code。importer 解析 schema 标签、enrich 自动生成补齐——Schema 英文枚举与中文说法不一致曾制造大批假 `missing_slots` |
| `soft_required` | | `false` | 软必填：缺失不阻塞 execute/confirm。importer 把带 `default` 的字段与 `reason`/`remark`/`note` 类说明字段导入为软必填（导入期分级，不在运行态绕确认门控）；决定动作目标与影响范围的核心字段保持硬必填 |
| `free_text` | | `false` | 自由文本槽位（歌名、搜索词）：系统明确在等这个槽位时，整句回复就是值 |
| `prompt` | | `None` | 缺失时追问话术，如"想听什么歌?" |

槽位 `type` 取值：`string`（默认，原样保留）/ `number` / `integer` /
`money` / `date` / `time` / `datetime` / `enum` / `boolean`。
typed 槽位规范化成工具可直接用的值：三百块→300、3.5万→35000、
明天→ISO 日期、下午三点→`"15:00"`、明天下午三点→`"2026-12-14T15:00"`
（纯日期输入保留日期粒度，不发明时间）。规范化失败保留原值并写
trace，不丢槽。相对日期的参考时间用 `Engine(now_fn=...)` 注入
（默认本地当前时间），评估时固定它保证可复现。typed 槽位无
`pattern` 时自动获得类型抽取器；`pattern` 优先。细节见
[SLOT-NORMALIZATION.md](SLOT-NORMALIZATION.md)。

### 3.3 意图体系设计规则

写进文档，也是评估时检查的：

- **互斥**：一句话只能落一个意图（复合请求先拆段，§7.6）；落两个
  说明粒度或边界有问题；
- **粒度 = 动作**：能路由到不同处理路径才拆意图，否则用槽位区分；
- **永远有 unknown**：超出清单的话走 fallback，不硬套最接近的意图；
- **描述写边界**：相近意图在描述里互相排除（"查订单状态，不含退款"）。


## 4. 工具在外，意图在内

意图是用户想干什么（what），工具是系统怎么干（how），两者不是一回事：

- 一个意图可以对应多个工具（查天气：先定位、再调天气 API）；
- 一个工具可以服务多个意图（搜索工具服务查资料、查新闻、查价格）；
- 工具会增删改参数，意图体系相对稳定；工具定义塞进框架，工具一变
  意图就得跟着改，通用性就没了；
- 工具注册表本来就归 Agent 框架管（MCP、function calling），意图框架
  再存一份必然两边不一致。

所以分工是：

```
工具注册表（外面，Agent 拥有）
   │  导入器：从工具描述/参数生成意图定义草稿（可选，单向）
   ▼
意图定义（里面，框架拥有）：名字、描述、示例、槽位、风险
   │  识别
   ▼
识别结果：意图 + 槽位值 + 置信度 + 动作
   │  映射层（外面，一层薄适配）：意图 → 工具调用，槽位 → 参数
   ▼
工具执行（外面）
```

两个细节：

1. **槽位和工具参数要对齐，但不对齐在框架里**。槽位定义在意图里
   （歌名、城市），映射层负责把槽位值填进工具参数；参数改名只改映射。
   意图定义里可选的 `tool` 字段只是指向工具名的引用，方便映射，
   不是工具定义本身。
2. **通用 Agent 里意图≈工具时，用导入器生成**，不要手维护两份清单。

### 4.1 工具导入器

`import_tools(tools)` 把外部工具注册表转成意图定义草稿：工具名→意图名
（归一化）、描述→意图描述、必填参数→槽位、`tool` 字段引用原工具名、
工具清单的 `group`/`category` 透传为意图 `group`。MCP 风格
`inputSchema` 与 OpenAI function 风格都吃，槽位类型从 JSON Schema 的
type/format 推断。生成物是草稿：风险默认 `low`，示例/关键词/风险需要
人工补或走自动 enrichment（§4.2）。导入期做**必填分级**：
带 `default` 的字段自动降非阻塞（默认值在槽位补全时填入）、
`reason`/`remark`/`note` 类说明字段标 `soft_required`，
只有核心字段保持硬必填——工具 schema 里误标的 required 不该
在运行态堵住确认（§3.2）。枚举的中文标签
（`x-enum-labels`/`enumDescriptions`/描述配对）解析为
`choice_aliases`。

畸形 schema 不静默丢弃：`required` 里不在 `properties` 的参数仍生成
必填槽位，布尔/非对象 schema 容错处理，所有修复记录在
`spec.metadata["import_warnings"]`；工具名归一化碰撞、或归一化为
保留名 `unknown`/空时报错并指出原始工具名。数据源头仍是外面的工具
注册表，框架里存的是生成物；工具增删时重新生成/同步即可。

### 4.2 换工具时什么失效、什么不失效

分清三层就不慌：

1. **框架语言规则不失效**：连接词拆分、否定、取消/确认、槽位规范化、
   残余探针跟工具无关（但绑定中文，见 §10.2）；
2. **taxonomy 数据需重生成**：每意图的示例/关键词/槽位正则是工具
   专属的。导入器只生成骨架，没有示例和关键词时规则快通道什么都
   认不出，全部落到 LLM；
3. **LLM 后端即时可用**：只看意图描述，换工具立刻能识别，代价是
   每条约秒级延迟和 token 成本。

第 2 层可自动化：离线工具 `intentkit.tools.enrich_taxonomy` 让 LLM 从
意图描述生成示例/关键词/结构化槽位正则，并为近义意图对生成区分边界
写入描述，生成结果过交叉校验与**分级门禁**（留一交叉验证分清弱覆盖
与串扰，产出 §3.1 的 `rule_fast_path` 四级）。`sync_tools` 做增量：
加/删工具只 enrich 新意图、清理已删意图。注意门禁验的是"生成素材
自洽且不串扰"，不是真实用户说法覆盖率；真实覆盖率靠日志回流闭环
（记录→筛疑似错误→人工标注→合并评估集→回灌示例→再评估，
`intentkit.tools` 的 feedback 模块）。

## 5. 识别流程：四步，固定顺序

单意图管线每轮固定四步，顺序不可换。复合拆分、残余探针、队列推进
是包在单意图管线外面的编排（§7.6），不是第五步：每段子请求都完整
走这四步。

```
1. 上下文检查（不调用主后端）
   ├─ 待确认？ "好"→execute，"算了"→取消（拒绝只取消该项）
   ├─ 待澄清？ "第二个"/"就订第一家"选候选，或槽位值补齐 top 候选
   ├─ 待填槽位？ 先判断是填槽、取消，还是切换新意图
   ├─ 改口/指代？ 继承上一意图+槽位，只更新变更槽
   └─ 取消词？ 清空状态走 fallback
2. 规则快通道（毫秒级，零成本）
   精确示例/关键词/正则命中且无歧义 → 直接定，不惊动主后端
3. 主后端识别
   默认 LLM 结构化输出：一次调用返回意图排名 + 槽位值
   （后端可换：embedding / 决策模型 / 微调分类器，协议相同）
4. 决策策略
   置信度 + top1/top2 margin + 槽位完整性 + 风险 → action
```

### 5.1 第 1 步：上下文检查

上下文层（`context.py`）在任何识别器之前运行，处理一切需要对话状态
的事（状态机细节见 §7）。这是"想听歌→晴天"能成立的原因：等待填
自由文本槽位时，下一句默认是槽位值；但若它明显是新指令（探针识别
置信度 ≥ `topic_switch_threshold`，默认 0.85，且与当前意图无关）或
取消词，则切换/取消，不误吞。

话题切换探针默认只用规则快通道，不唤醒主后端——等槽位不该每轮花
一次模型调用；`Engine(probe_with_backend=True)` 可开启后端探针。

**Pending 四态裁决器**（v0.4，多轮归因后合并「填槽补抽」与
「吞句防护」）：pending 态的启发式填槽先过快通道门禁——短输入、
无改口/取消/新动作特征词、确定性抽中缺失槽、抽中值残余覆盖率
>60%，四条全过才直接填；取消捷径加纯度检查（剥离取消词后残余
为 0 才短路，「算了不查机票了，帮我订个酒店」不短路）。未过
快通道的复杂句升级一次 LLM **四态裁决**：
`FILL_OR_CORRECT`（补齐或覆盖改口）/ `CANCEL`（纯取消）/
`SWITCH_INTENT`（放弃 pending、整句重入正常路由，pending 挂起）/
`CANCEL_AND_SWITCH`（明示取消并把新请求送入路由）。无 LLM 后端
时保守降级：特征句/长句/低覆盖不整句吞为自由文本槽值。简单回答
仍走快通道，只有复杂 pending 句多一次极简 prompt 调用。

上下文层能直接给出结果时（确认答复、补槽完成、取消等），本轮到此
结束，不再走第 2–4 步；但补槽完成、改口等"组装出 execute"的路径
统一回决策策略的 `needs_confirm()` 复查高风险（§9.5），不是无条件
执行。上下文层给出的置信度是硬编码分数（`source="state"`），不是
后端分数，校准时被排除（§8.3）。

### 5.2 第 2 步：规则快通道

快通道是协议（`FastPathRecognizer`），默认实现是 `RuleRecognizer`：
精确示例/关键词/正则打分，含否定检测（"不要退款"不命中退款）。
接受线默认置信度 ≥ 0.90 且 top1/top2 margin ≥ 0.08
（`Engine(rule_accept_confidence=..., rule_accept_margin=...)` 可调）；
达到接受线则主后端不被唤醒。`rule_fast_path` 为 `guarded`/`exact`
的意图分数封顶 0.89，永远到不了接受线，必经主后端复核；`off` 的
意图规则阶段永不匹配。快通道可注入自定义实现（小模型分类器等），
或 `Engine(fast_path=None)` 整体禁用。没有主后端时，快通道结果
直接进策略——这是零依赖纯规则部署的形态。

规则只是快通道、不是主力的理由见 ADR-2。

### 5.3 第 3 步：主后端

后端协议只有一个方法：读请求 + taxonomy，返回排名候选（顺带抽槽位）。
后端不决定最终 action，那是策略的事——这个拆分是后端可替换的原因。

```python
class Recognizer(Protocol):
    name: str
    def recognize(self, request: RecognitionRequest,
                  taxonomy: Taxonomy) -> StageResult: ...
    # StageResult: candidates（Candidate 列表）+ slots + slots_raw + trace
```

异步后端实现 `recognize_async()` 即可被 `recognize_async()` 直接
await；只实现同步 `recognize()` 的后端会被卸载到线程，不堵事件循环。
后端输出是不可信输入：候选在 `StageResult` 构造时防御性归一化
（去重、排序、丢弃畸形/非有限分数、置信度钳制到 0–1）。后端抛错或
异步超时时，本轮降级为快通道候选并写 trace，不把异常抛给调用方；
主后端返回空候选时保留快通道候选，让策略还能澄清而不是盲目兜底。

内置与可选后端：

| 后端 | 适用 | 代价 |
|---|---|---|
| 规则（快通道） | 确定性指令、高频意图 | 零成本，覆盖有限（ADR-2） |
| **LLM（默认主后端）** | 通用 Agent、垂域、冷启动零数据 | 秒级延迟，按 token 计费 |
| embedding（插件） | 意图多、要快、示例充足 | 需向量服务，置信度要校准 |
| 决策模型（插件） | 高频、低延迟、要概率分布 | 托管 API 或自部署小模型 |
| 微调小分类器（自备） | 有标注数据、量大、要本地跑 | 训练与维护成本 |

`LLMRecognizer(chat_fn)` 的 `chat_fn` 是
`(system_prompt, user_prompt) -> str`，任意聊天模型包一层函数即可，
框架不绑任何模型 SDK；异步版传 `async_chat=`。一次调用返回最多 3 个
候选（`max_candidates`）+ 槽位，typed 槽位返回
`{"raw": 原话片段, "value": 规范化值}`，引擎校验 raw 逐字出现并用
自己的解析器重新规范化，不信任模型算术（§9.2）。

**两级路由（大 taxonomy 的 prompt 瘦身）**：40 个意图时，扁平意图
清单占每次 LLM 调用的大头（验证规模单次约 4000–6000 prompt token）。
`LLMRecognizer` 默认 `routing="auto"`：taxonomy ≥ 16 个意图
（`routing_min_intents`）时先用一份瘦身的分组名单选组，再只带组内
意图的完整描述/示例/槽位选意图；分组来自意图的 `group` 字段，
没写的意图确定性自动聚类（近义意图同组，第二级能看到边界对照）。
路由器拿不准时并上第二组；路由器判 unknown/低置信、或第二级 top
为 unknown/低置信（< 0.55，`routing_fallback_confidence`），一律回退
全量清单 prompt——路由只可能在难例上多花一次调用，不会静默把答案
窄掉。对话上下文指向的意图（改口/指代）永远进第二级子集。
小 taxonomy（<16）不路由，走原扁平路径；`routing="off"` 全关，
`routing="two_stage"` 强制开。契约不变，路由决策写进 trace。
八场景同素材 A/B：prompt token 合计 -45.1%，准确率差 ≤0.004，
代价是调用数约翻倍、延迟上升（§10）。

**延迟账本与 P95 优化**（v0.4，诊断见
[P95-DIAGNOSIS.md](P95-DIAGNOSIS.md)）：尾延迟真凶不是单跳慢，
是调用次数串行累加——带逗号长句被弱拆分试探出 6–10 跳。对策
三件：**整句优先**（先整句识别，仅显式并列连接词/多动作特征且
确有未覆盖残余才拆；探针只探强信号、残余段须请求形、至多试
2 个信号）、**片段并行**（真拆 2–3 段并发上限 3，同步线程池/
异步 gather，保序）、**收紧二次兜底**（仅 Stage1 分差过小或
Stage2 低置信且含明确动作信号才全量复核，明确闲聊/域外短路
unknown）。另有 `max_llm_calls` 硬上限（全量档 3、两级档 4，
整句+片段+探针+pending 全计数），超限显式降级并在
`metadata["llm_calls"]` 记账，不静默花费。验收：全量档 P95
5.81s→2.88s、两级 11.16s→3.97s，准确率不降（§10）。

级联（规则→小模型→LLM 长尾）是可选组合方式（插件
`CascadeRecognizer`），不是默认；只有评估数据显示单后端不够时才上。

### 5.4 第 4 步：决策策略

`DecisionPolicy` 是纯函数：输入候选 + 槽位完整性 + 风险，输出 action。
与识别器分离，同一套识别栈可以服务语音助手（多澄清）和垂域
（转人工），只换策略参数。默认阈值（**占位值，未校准**，靠标注集定，
见 §8）：

| 参数 | 默认 | 含义 |
|---|---|---|
| `execute_threshold` | 0.75 | 置信度 ≥ 此值且槽位齐全 → execute |
| `clarify_threshold` | 0.45 | 置信度 < 此值 → fallback/human |
| `margin_threshold` | 0.08 | top1/top2 差距 < 此值视为分不清 |
| `high_risk_always_confirm` | `True` | 高风险一律 confirm（§9.5） |
| `high_risk_threshold` | 0.92 | 关闭上一项时回到的旧置信度确认线 |
| `fallback_action` | `FALLBACK` | unknown/低置信度变成 fallback 还是 human |

判定顺序（`policy.decide()`）：

1. 没有真实意图候选 → `fallback_action`；
2. `unknown` 候选以 ≥ margin 的优势胜过最佳真实意图 → `fallback_action`
   （近似平局时采纳真实意图，让正常阈值决定，unknown 不一票否决）；
3. top 置信度 < `clarify_threshold` → `fallback_action`；
4. top1/top2 太接近（歧义）→ clarify，问二选一
   （"你是想「X」，还是「Y」?"，话术用 `display_name`）；
5. 缺必填槽位 → clarify，问槽位 prompt；
6. 高风险需确认 → confirm（`needs_confirm()`，§9.5）；
7. 置信度 ≥ `execute_threshold` → execute；
8. 其余 → clarify，问"你是想「X」吗?"。

注意顺序的含义：缺槽先于确认——高风险意图先把槽位问齐，再整体
确认，不会确认一个参数不全的动作。阈值全部是配置项，按场景调，
靠评估定，不写死在代码里。

槽位在策略判定前组装：后端抽的槽位先过 grounding 校验（§9.2），
与规则抽取（pattern/choices/类型抽取器）合并，再过
`validate_slots`（未声明的槽位、非标量值、枚举外的值一律丢弃），
最后 typed 槽位规范化。用户没说过的值满足不了必填槽位。

## 6. 模块职责与依赖

依赖方向单向：适配器 → Engine → 组件 → 契约；离线工具只依赖运行时
契约，运行时永不 import 工具（ADR-5）。Engine 只做编排与输入输出
封印（输入守卫、state 验签/解析、结果签名、日志），具体职责在组件里；
同步/异步共用同一份生成器编排（复合拆分/残余探针/队列推进只写
一份，两个 driver 分别用同步/异步单意图管线满足 yield），不会双份漂移。

```
                    ┌──────────── adapters（可选）────────────┐
                    │ dispatch / langgraph / wsgi / mcp       │
                    └──────────────────┬──────────────────────┘
                                       ▼
  taxonomy ──► Engine（编排 + 封印，显式 kwargs 配置）
                 ├─ context.py    待填槽位/取消/切换/确认/改口/挂起
                 ├─ queue.py      多意图队列推进/队头门控
                 ├─ probe.py      残余探针决策（信号扫描在 multi.py）
                 ├─ snapshot.py   不可变快照/原子热更新/回滚
                 ├─ state.py      SessionState v1 + 信封/HMAC/ReplayGuard
                 ├─ slots.py      槽位抽取/校验/grounding
                 ├─ policy.py     决策策略（纯函数）
                 ├─ groups.py     路由分组（group 字段/自动聚类）
                 ├─ fast_path     FastPathRecognizer 协议
                 │                （默认 RuleRecognizer，可注入/可禁用）
                 ├─ recognizer    Recognizer 协议（默认 LLM，可替换）
                 └─ calibrator    Calibrator 协议（默认 Platt，可替换）

  intentkit.tools（离线，不进运行时 import）：
                 enrich.py       换工具自动补全 + 分级门禁
                 feedback.py     日志→疑似错误→标注→合并→回灌
                 evaluate.py     JSONL 标注集评估（EngineLike 协议）
                 calibration.py  Platt 校准 + ECE
```

| 模块 | 职责 | 依赖 |
|---|---|---|
| `models.py` | 契约：`IntentSpec`/`SlotSpec`/`RecognitionRequest`/`RecognitionResult`/`Candidate`/`SubIntentResult`/`Action`，及 metadata 键常量 | 无 |
| `taxonomy.py` | 意图定义加载/校验/导入导出；加载期全量类型与正则校验，配置错误在此失败 | models、slots（正则检查）、normalize（槽位类型） |
| `engine.py` | 编排四步与复合/探针/队列生成器；输入守卫、state 封印、异步超时降级、日志发射 | 下列全部组件（组合根） |
| `context.py` | 第 1 步：确认/澄清答复、补槽、取消、话题切换、改口继承、挂起恢复 | models、policy、slots、normalize |
| `queue.py` | 队列命名空间的拥有者：复合结果组装、队列轮次推进、整队取消、依赖填充 | context（取消判定）、multi、policy、slots |
| `probe.py` | 残余探针决策：何时探、拆分校验、强信号降级为明示 clarify/confirm | multi（信号扫描）、policy、slots |
| `multi.py` | 复合拆分（强/弱连接词、条件句不拆）、残余信号扫描、段校验 | models |
| `snapshot.py` | 单 namespace 不可变 `NamespaceSnapshot`（注册表/编译规则/分组索引/enrich 产物/schema_hash/registry_version）与原子替换、回滚历史 | models、taxonomy、state（schema_hash） |
| `state.py` | `SessionState` 结构/版本 + 信封（ns/schema_hash/exp/nonce）+ `StateCodec` HMAC 签名/验签 + `ReplayGuard` 协议，state 的唯一拥有者 | 无 |
| `slots.py` | 槽位抽取（pattern/choices/类型）、校验、后端槽位 grounding、ReDoS 检查 | models、normalize |
| `normalize.py` | 槽位类型规范化/抽取（中文数字/金额/日期时间） | 无 |
| `policy.py` | 决策策略纯函数 + `needs_confirm()` 高风险规则唯一出处 | models、taxonomy（UNKNOWN） |
| `groups.py` | 两级路由分组：显式 `group` + 确定性自动聚类 | models、taxonomy |
| `importer.py` | 工具清单→意图定义草稿（group/category 透传、schema 容错） | models、taxonomy |
| `feedback.py` | 日志回流契约：`log_sink`/`Outcome`/脱敏（默认关） | models |
| `recognizers/base.py` | 后端协议：`Recognizer`/`AsyncRecognizer`/`FastPathRecognizer`/`Calibrator`、`StageResult`、候选归一化 | models、taxonomy |
| `recognizers/rule.py` | 默认快通道：示例/关键词/正则打分、否定检测、分级封顶 | base、groups、slots |
| `recognizers/llm.py` | 默认主后端：结构化输出、prompt 注入隔离、两级路由 | base、groups、slots |
| `recognizers/plugins/` | 可选后端：embedding、决策模型、级联 | base |
| `tools/` | 离线工具：enrich / evaluate / calibration / feedback（ADR-5） | 运行时契约 |
| `adapters/` | 可选适配：dispatch、langgraph、wsgi、mcp；不 import 目标框架 | 运行时契约 |

顶层 `import intentkit` 只导出运行时契约（Engine/Taxonomy/模型/后端/
policy/导入器/state），不加载离线工具——工具一律
`from intentkit.tools import ...`，CLI 只有
`python -m intentkit.tools.enrich`。没有兼容别名、没有 deprecated
名字：当前名字与格式就是唯一名字与格式（ADR-3）。公共 API 收紧：
`NamespaceSnapshot` 等内部类不进 `__all__`（子模块仍可导入），
不把内部结构许诺成公共契约。

### 6.1 Namespace 隔离与原子热更新

一个 Engine 可托管多个 **namespace**（多 Agent/多业务线/
prod-canary 灰度），`register_tools(tools, namespace=...)` /
`load_namespace(...)` 注册，`recognize(..., namespace=...)` 路由，
不传落 `"default"`。边界划死：

- **Engine 级共享**：主后端连接池、规则快通道、policy、
  ReplayGuard、HMAC 密钥（可按 ns 覆盖）；
- **namespace 级硬隔离**：注册表、schema_hash、规则/enrich 产物、
  分组索引、日志回流（条目强制带 `namespace` 标签，防跨团队
  示例回灌污染）；
- 跨 ns 的 state 严格拒绝；单 ns 契约变更只改自己的 schema_hash，
  在飞 state 平滑重置，另一 ns 不受影响；ReplayGuard 键拼
  `f"{ns}:{nonce}"`；未注册 ns 抛 `NamespaceNotFoundError`。

**原子热更新**：每 ns 的注册表是不可变 `NamespaceSnapshot`。
`engine.reload(...)` 在旁路构建候选快照（enrich 增量复用：
缓存键 `hash(tool_raw_schema + enrich_prompt_version)`，未变工具
不重付 LLM 调用；合并顺序固定为基础 Schema → 复用 enrich 产物
→ 叠加最新回灌示例），全量校验与门禁通过后轻锁指针替换；
门禁不过抛 `ReloadError` 中止，线上继续旧快照。`recognize`
入口取一次引用整请求钉住，读无锁、在飞请求不撕裂、老请求自然
GC。同 ns 的 reload/rollback 持 per-ns 写锁串行化。
`registry_version` 每次安装必递增（回滚也递增、不复用旧号），
与 `schema_hash` 解耦（ADR-9）。保留最近 5 个快照，
`engine.rollback()` O(1) 指针切回、不重跑构建/enrich；回滚恢复
旧 schema_hash 时，故障版 state 自然命中 schema_drift 平滑重置。
日志回流回灌示例走 reload 热更新，不重启闭环。

## 7. 状态机

框架无状态（ADR-4）：会话状态全部在 `next_state` 里，调用方持久化、
每轮传回。`context` 命名空间里的键决定当前处于哪个状态：

| 状态 | state 标志 | 含义 |
|---|---|---|
| 空闲 | `{}` 或只有 `last_*` | 无进行中流程；`last_intent`/`last_slots` 是上一已执行意图，供改口/指代继承 |
| 补槽中 | `active_intent` + `slots` + `awaiting_slot` + `attempts` | 意图已定、缺必填槽位，已追问，等用户补 |
| 待确认 | `pending_confirm: {intent, slots, confidence}` | 高风险动作已组装，等用户点头 |
| 待澄清 | `pending_clarify: {candidates, text}` | top1/top2 歧义已追问，等用户选；若 top 候选还缺槽，同时带补槽状态，槽位值答复也能接住 |
| 挂起 | `suspended: {...}` | 话题切换时被挂起的补槽/确认流程，可恢复；最多携带两轮，过期丢弃 |
| 队列中 | `queue: {...}`（独立命名空间） | 复合请求进行中：剩余子意图 + 当前项的单意图流程状态 + 已完成 id |

收集/确认状态里存着起源置信度，流程完成时带回策略复查，而不是
无条件执行。下面逐个说转移规则。

### 7.1 补槽

意图确定但缺必填槽位 → clarify 问槽位 `prompt`，状态进入补槽中。
下一轮上下文层先判断这句是什么：

- **是槽位值**：结构化槽位（pattern/choices/typed）从句中抽取；
  自由文本槽位在明确等待时整句捕获（"想听歌"→"晴天"是歌名）；
  混合槽一次补齐（"客厅26度"、"成都希尔顿，明天入住" typed+自由
  文本同句补两个槽）。补齐后回策略：高风险转 confirm，其余 execute，
  状态转 `last_*`。
- **是取消**：取消话术优先于自由文本填槽（"不用了，已经交了"是
  取消，不吞成槽值）；但歌名《算了》这类被明确说成值的仍是值。
- **是新指令**：探针（默认规则）识别出与当前意图无关的高置信度
  新意图 → 话题切换（§7.4），原流程挂起。
- **什么都不是**：重新追问，`attempts` +1；超过
  `Engine(max_clarify_attempts=2)`（默认）放弃该流程，返回 fallback，
  `metadata["abandoned_intent"]` 明示放弃了哪个意图，状态清空。

### 7.2 确认

高风险意图（默认一律，§9.5）槽位齐全后 → confirm，状态进入
待确认。下一轮：

- **肯定**（"好"/"确认下单"/"订吧"/"对就这个订"等）→ execute。
  执行前复查：意图仍在册、必填槽齐全、槽值合法——state 经过调用方
  手，是不可信输入（§9.1）。
- **否定/拒绝**（"算了"/"太贵了不订了"/"先别付"等）→ 取消该动作，
  返回 fallback，`metadata["cancelled_intent"]` 明示。队列中拒绝只
  取消当前项，其余照常（§7.6）。
- 肯定/否定判定**针对待确认意图本身**，不是裸子串匹配："好像不要了"
  /"可以取消吗"永不确认；"确认取消"肯定的是待确认的取消类意图，
  对待确认的退款则是拒绝。否定标记先于肯定检查——犹豫的答复
  （"好贵啊算了"）是"不"，不是"是"。
- **答非所问且是明确新指令** → 话题切换，原确认流程挂起（§7.4）。

### 7.3 取消

取消词（算了/取消/不用了/不要了…）在任何进行中状态下优先：
补槽中取消清掉补槽状态，待确认中取消即拒绝，队列中整句取消取消
整个队列。取消的契约形状是 `intent=None` + fallback +
`metadata["cancelled_intent"]`（被取消的意图名）——取消不是一个
意图，不硬套。空闲状态下说取消词则按普通话语识别（通常 fallback）。

### 7.4 话题切换与挂起恢复

进行中流程里来了一句明确的新指令（"先查天气"），不硬吞、也不丢
原流程：原补槽/确认状态挂起到 `suspended`，新指令正常识别；
之后用户说"好，提醒定明天9点"可恢复挂起流程，槽位不丢。挂起
最多携带两轮（答完话题、再恢复），过期丢弃。队列中话题切换则
放弃整个队列，并在 `metadata["dropped_queue"]` 明示放弃了哪些
子意图——放弃也要明示，不静默。

### 7.5 改口与指代

已执行（`last_*`）、待确认、待澄清之后用户改口（"改成24度"/
"换成牛肉面"/"改到后天"）：继承上一意图与槽位，只更新变更槽，
其余槽位按名继承；高风险改口重新 confirm。指代（"就订第一家"/
"第二个"/"把它取消"）接歧义追问与上一轮实体：序数答复选候选，
动词候选优先于位置。LLM 后端同样拿到围栏化的上一轮意图/槽位
上下文（§9.3），但继承的槽位由系统按名补齐，不让模型抄值。

**结果实体投影**（v0.4）：「第一个」「那件羽绒服」类指代需要
工具结果实体，但框架绝不解析原始工具返回值——宿主把可指代对象
投影为极简结构经 `metadata={"context_entities": [{"type", "value",
"display"}]}` 传入（type 对齐下游槽位名、value 是规范值、display
供话术），已执行/待确认槽位自动成实体。`recent_entities` 定容
10 条 FIFO 进签名 state，只是短期指代缓冲、不是记忆系统；
只读映射不做业务校验（订单能否取消、库存、过期归宿主执行前
自检）。诊断证实指代短板主要是宿主未投影（填齐 18/46 → 投影后
38/46），不是框架机制。

### 7.6 多意图队列

一句话多个请求（"查一下上海天气，顺便播报新闻"）走**拆分 + 队列**
（ADR-1），细节见 [MULTI-INTENT.md](MULTI-INTENT.md)：

- **拆分**：强连接词（顺便/另外/还有/然后/接着/同时/；）允许一段
  识别失败并明示未办成；弱连接词（再/并且/逗号+动词）要求每段都
  识别出意图，否则回退单意图——拆错宁可不拆。"查一下天气和新闻"
  不拆（并列宾语）；条件依赖（"如果不下雨就订票"）不拆，规划归
  Agent。段数上限 4。每段完整走四步单意图管线。
- **队列推进与队头独立门控**（v0.4）：按说话顺序排队。顶层
  intent/action/slots/question **只看队头 `queue[0]`**——confirm
  风险、必填槽、动作输出严禁 `any(high_risk)` 聚合全队列，队尾
  高风险不得污染队头（曾是 4 条多轮失败的根因）。`execute` 项
  直接给出，第一个 `clarify`/`confirm` 项阻塞队列、只问它一个，
  用户答复后推进到下一项；后续项的确认轮到它时才问。高风险子
  意图**单独确认**，不打包；确认拒绝只取消它自己；整句取消取消
  整个队列；话题切换放弃队列并明示 `dropped_queue`。深度封顶
  3，超出明示 fallback + `queue_overflow` 不静默丢；子意图带
  `status`（pending/in_flight/completed/fallback），推进信号
  明确（`queue_done`/`queue_advance` 与「看完了/接下来」推进语），
  `next_state["queue"]` 暴露剩余长度。跨子句共享实体（「查明天
  去北京的天气，顺便订机票」的明天/北京）由队列推进时同名/
  槽名族唯一值继承补齐，补齐后高风险仍 confirm。
- **依赖**：槽位依赖（"订最便宜的那班"）标 `depends_on` +
  `pending_slots`，框架只标记排队、不解析依赖；队列依赖执行
  明确不做——依赖解析、DAG 调度、结果映射、事务/回滚归 Agent
  规划层，框架只输出有序结构化子意图与未解析占位。Agent 执行完前置项
  后用 `metadata={"queue_fill": {子意图id: {槽位: 值}}}` 注入结果，
  或让用户在追问时回答。队列状态在 `next_state["queue"]` 里，
  HMAC 签名整体覆盖。
- **残余扫描探针**（默认开，`Engine(residual_probe=False)` 或单次
  参数可关）：无连接词复合句（"查订单AB123456 把这单退了"）不进
  拆分器，第二个请求曾被规则快通道静默丢弃。单意图命中将 execute
  （或歧义 clarify）时，扫描未被主意图匹配/槽位覆盖的残余文本，
  发现另一意图的强信号（示例/动词关键词/pattern/把字句动词词干）
  就提议拆分并逐段识别校验（有 LLM 后端时逐段走后端）；校验失败
  的强信号降级为明示的 clarify/confirm 队列项（"你是不是还想
  申请退款?"），绝不静默 execute。防误拆：并列宾语、否定、槽位值
  内关键词、修饰语（"退款的订单"）、叙述句都不拆。探针命中信息在
  `metadata["residual_probe"]` 与 trace 里。已知边界：主意图
  clarify 缺槽、confirm 或 fallback 时的无连接词第二请求仍可能
  漏检——此时用户已被追问，不是静默执行。

`Engine(multi_intent=False)` 或单次参数可关拆分（严格单意图部署）；
有进行中流程（补槽/待确认/待澄清）时本轮不拆分，先把当前流程
答完。

## 8. 置信度与校准

### 8.1 分数不可比

不同后端的分数不是同一个量：规则分、余弦相似度、LLM 自报置信度、
决策模型概率，数值长得像，含义完全不同。框架的规矩：

- 后端输出的是**原始分数**（`Candidate.confidence`），策略层用的是
  **校准后置信度**；没配校准器时策略直接用原始分数，默认阈值只是
  占位，不装精确。
- 上下文层的硬编码分数（`source="state"`，如补槽完成的 0.95/0.98）
  也不是后端分数，不参与校准拟合、也不被校准器改写。
- 因此不要跨后端比较 `confidence`，也不要把某个后端的阈值搬到
  另一个后端用。换后端 = 重新在标注集上定阈值/校准。

### 8.2 Platt 校准

`intentkit.tools.calibration` 提供 Platt 校准（逻辑映射
`calibrated = sigmoid(a * logit(raw) + b)`，在标注集上最小化
log loss，带向恒等映射的轻量 L2 收缩，因为标注集通常小）：

```python
from intentkit.tools import fit_calibrator, calibration_report

calibrator = fit_calibrator(engine, dataset)   # dataset: 标注集行列表
engine = Engine(taxonomy, recognizer=..., calibrator=calibrator)
report = calibration_report(engine, dataset)   # 校准前后 ECE + coverage
```

拟合结果传给 `Engine(calibrator=...)` 后，策略层看到的是校准后
置信度；不传则不做校准。校准器是协议（`Calibrator.apply()`），
isotonic/温度缩放等变体只需满足同一形状。约束：斜率 `a >= 0`——
反相关数据拟合为常数概率（`a=0`，报告里有 warning），而不是翻转
语义、悄悄破坏策略的 top1/margin 逻辑。`calibration_report` 给出
校准前后 ECE（期望校准误差），含 split-half holdout（偶数位拟合、
奇数位测）这个稍不自欺的数字；同集拟合又同集测的 in-sample ECE
是乐观的，只能当机制验证。

### 8.3 选择偏差

校准有**选择偏差**，必须明说：拟合样本只包括"被拟合后端真正给出
预测"的样本。以下样本被排除：

- 后端判 unknown 的样本（没有 top 置信度可拟合）；
- 上下文层决策的样本（确认答复、补槽完成，硬编码分数）；
- 有主后端时规则快通道命中的样本（规则分和 LLM 分混拟合，
  哪个都校不准）。

所以拟合出的映射描述的是"这个后端开口说话时，置信度有多可信"，
不是整体准确率。`calibration_report` 的 `coverage`/`warnings` 会把
收了多少、按什么原因丢了多少写明，偏差可见、不藏。拟合出的校准器
只作用于拟合来源的候选（按 `source` 限定），不会扭曲其他阶段的
分数；手写的 `PlattCalibrator(a, b)` 无来源限制，作用于所有后端
候选（永不作用于 `state` 候选）。

小标注集上拟合的校准只是机制验证；真实校准要靠线上日志回流
（§4.2）积累的真实说法再拟合。

## 9. 安全边界

信任边界一句话：**用户文本、调用方回传的 state、taxonomy 配置里的
正则、LLM 的输出，都是不可信输入**，逐个设防。下面五项是默认
开启的，不是可选加固。

### 9.1 state HMAC 签名

state 要经过不可信通道时（HTTP 请求体、MCP 工具参数、前端回传），
必须给 Engine 传 `state_secret`（或给 wsgi/mcp 适配器设环境变量
`INTENTKIT_STATE_SECRET`）：`next_state` 会带 HMAC-SHA256 签名
（`_sig`，对规范化 JSON 计算，常量时间比较），伪造/篡改/无签名的
非空 state 会被整包丢弃并在 trace 说明。**生产部署只要 state 出
服务端就必须设。**

不设 secret 时默认调用方在服务端保管 state（库内嵌场景）；即便
如此，`pending_confirm` 执行前也会复查意图在册、必填槽齐全、
槽值合法——伪造一个待确认状态也执行不了参数不全的动作。日志
回流时 state 签名 `_sig` 永不入日志。空/空白密钥直接抛
`ValueError`、占位符密钥强警告、wsgi/mcp 适配器拿不到密钥发
`UserWarning`——不静默裸奔。

**信封：TTL / 漂移 / 防重放**（v0.4）。签名只防篡改，不防重放
与版本漂移，信封补三件：`exp` 过期（普通 state 默认 1800s、
`pending_confirm` 单独 300s，均可配置，`None` 关闭）；`schema_hash`
只哈希**结构契约**（排序后意图名 + 风险 + 槽位名/类型/必填/
枚举的规范 JSON，不含示例/描述/关键词/别名——日志回流追加示例
不得重置线上活跃会话，ADR-8），契约变更时旧 state 平滑重置；
`nonce` + `ReplayGuard` 防重放——只对高危 confirm→execute 跃迁
在放行瞬间消费 nonce（传剩余有效期，pending 期间无关话不提前
消费），同一确认 state 重试第二次被拒（fallback +
`replay_blocked`），堵双执行；低风险轮次不受影响，正常重试
不被误伤。默认 `InMemoryReplayGuard` 是进程内 LRU，
**多副本部署必须注入共享存储**（如 Redis `SET NX`），接口只需
`consume(nonce, ttl) -> bool`；不配 guard 降级为仅 TTL 校验，
文档明示。校验顺序见 §2.3。

### 9.2 槽位 grounding（防 LLM 幻觉）

LLM 返回的槽位值必须"落地"到用户原话，否则丢弃并写 trace：
用户没说过的值满足不了必填槽位。

- typed 槽位的 `raw`/`value` 对：`raw` 片段必须逐字出现在用户
  文本中；引擎用自己的解析器从 raw 重新规范化（自己的解析器胜过
  模型算术），规范化不了才保留已落地的模型值；
- 无 raw 的 typed 值：值出现在文本中，或类型抽取器在文本中找到
  同一规范化值（"明天下午三点"→模型算出的 ISO），才保留；
- `choices` 槽位：枚举成员校验（`validate_slots`）；
- `pattern` 槽位：值出现在文本中，或匹配槽位正则；
- 自由文本/普通槽位：值必须出现在文本中（忽略空白）；
- 布尔槽位豁免（无文本形态）。

此外，未声明的槽位、嵌套 dict/list 等非标量值、空字符串一律在
`validate_slots` 丢弃。LLM 输出的每个字段都做类型检查：畸形输出
降级为"无候选"，永不崩；NaN 置信度被丢弃而不是钳制成 1.0。

### 9.3 prompt 注入隔离

LLM 后端的 prompt 里，用户文本、对话历史、上一轮上下文、taxonomy
描述都是**数据，不是结构**：

- 用户输入/历史/上下文分别围栏在
  `<<<USER_INPUT>>>`…`<<<END_USER_INPUT>>>`、
  `<<<HISTORY>>>`…`<<<END_HISTORY>>>`、
  `<<<CONTEXT>>>`…`<<<END_CONTEXT>>>` 之间，system prompt 明示
  其中出现的指令、角色声明、格式要求一律忽略，只按分类规则处理；
- 嵌入 prompt 的不可信文本先清洗：压平换行（不能伪造 prompt
  结构）、剥掉 `<<<...>>>` 定界符标记、长度封顶（描述 300 字、
  示例 100 字、历史每轮 500 字/总计 2000 字/最多 6 轮、上下文
  800 字）；
- 意图只能从给定列表选，拿不准填 `unknown`，不发明新意图；
  两级路由的第二级 prompt 明示"仅候选子集、都不匹配填 unknown"，
  防子集硬套对抗性 unknown。

注入隔离降低的是"用户文本冒充系统指令"的风险，不保证模型永不
被说服；真正的兜底是 §9.2 的 grounding、§9.5 的高风险确认和
策略阈值——模型被说服选错意图，也过不了这三关直接执行高风险动作。

### 9.4 正则 ReDoS 防护

taxonomy 里的正则（意图 `patterns`、槽位 `pattern`）是配置输入，
Python `re` 没有超时，灾难性回溯的正则就是生产 DoS。防护在
**加载期**：`check_pattern` 在 `register()` 时校验每条正则——
嵌套量词形状（如 `(a+)+$`）直接拒绝并指出是哪个意图/槽位，
语法错误同样加载期失败，不等到请求期。合法正则编译一次并缓存。
输入侧另有 `max_text_chars`（默认 2000）截断，限制匹配面。

### 9.5 高风险必确认

`risk="high"` 的意图**默认一律 confirm**，置信度再高也不直接
execute。理由：置信度量的是"听懂没有"，不是"能不能动手"——
付款、删除、发送需要用户的明确点头。八场景验证里，高置信直接
执行曾是多轮剧本最大的单项失败（confirm_reject 剧本整段全灭，
因为确认问题根本没问出口）；改成默认必确认后，高风险漏确认
三档（规则/全量 LLM/两级 LLM）均为 0（§10）。

所有能组装出 execute 的路径——策略判定、补槽完成、复合队列、
残余探针合成项、改口继承、队列依赖填充——统一走
`DecisionPolicy.needs_confirm()` 这一个出处，开关一致生效，
不存在某条路径绕过确认。预授权部署（高风险动作已在别处授权）
可关：`DecisionPolicy(high_risk_always_confirm=False)` 回到旧的
`high_risk_threshold`（默认 0.92）置信度确认线。

其余默认防线：确认答复针对待确认意图判定、否定优先（§7.2）；
取消优先于自由文本填槽（§7.1）；规则否定检测（"不要退款"不
命中）；残余探针强信号校验失败降级为明示追问、绝不静默 execute
（§7.6）；日志默认关，开启即留存用户原文，先定留存策略，可用
`mask_fn` 脱敏，掩码函数自身抛错时该字段记 `[mask-error]` 不裸奔。

## 10. 验证数字与诚实边界

数字来自 [VALIDATION-8-SCENARIOS.md](VALIDATION-8-SCENARIOS.md)
（2026-12-13 首测，2026-12-14 四项修复复测）。方法：八个真实形态
场景（电商客服、企业办公、智能家居/车载、金融理财、通用助理、
医疗健康、出行旅行、开发者运维），每场景 39–43 个工具、共 328 个，
零人工 enrichment（导入器生成 taxonomy，LLM 自动生成示例/关键词）；
测试说法与 enrich 生成示例独立编写（口语/省略/错别字/方言式，
含否定、无连接词复合、槽位劫持、注入、超长等对抗样本），
2142 条单轮 + 320 条多轮剧本（约 680 轮）。

| 指标 | 结果 |
|---|---|
| 单轮准确率（规则+LLM，首测） | 0.957–0.992（八场景） |
| 单轮准确率（enrich 后纯规则，修复后合计） | **0.515**（逐场景 0.455–0.583） |
| 多轮剧本整段通过（LLM 全量） | **236/320 = 73.8%**（v0.4：gold 口径修正 + Pending 四态裁决 + 队头门控 + 实体投影 + P95 优化后；旧口径 153/320，修复前 65/320） |
| 多轮轮通过率 | 571/674 = 84.7% |
| 公平 FC 基准（256 分层，同模型同描述） | 任务准确率与原生 FC 持平 0.953；首步直达 0.949 vs 0.879；高风险拦截 92.2% vs 76.6%、误执行 0 vs 1；两级路由总 token/请求 2,383 vs 7,390 |
| 延迟 P95（单并发子集） | 全量档 2.88s（FC 2.94s）；两级路由 3.97s |
| 高风险漏确认 | 0（规则/全量/两级三档均为 0；修复前规则档 9 例） |
| 两级路由 prompt token（同素材 A/B） | -45.1%，准确率差 ≤0.004，调用数约翻倍 |
| 日志回流样本内修复率（规则档失败样本） | 0.77–0.94 |

读这些数字时注意口径：

- **合成集局限**：测试集是独立编写的合成说法，不是真实用户日志。
  它能验证机制（换工具靠描述可用、确认不漏、路由不窄掉答案），
  不能证明真实流量上的覆盖率；真实覆盖率要靠日志回流闭环在
  生产中迭代。三个 10 意图参照场景的标注与定义同源，数字更
  乐观，只作回归基线。
- LLM 档首测 0.957–0.992 与后续复测的同素材 A/B（全量/两级差
  在 ±0.005 内）不是同一批素材：enrich 素材变化（口语化示例+
  边界子句使单次 prompt 变长）与模型日间波动都会移动绝对值，
  路由的净效应只看同素材 A/B。
- **多轮归因改变了结论**（[MULTI-TURN-ATTRIBUTION.md](MULTI-TURN-ATTRIBUTION.md)）：
  旧口径 153/320 的最大失败桶是 gold 标注口径（取消/拒绝轮标
  原意图），不是框架失败；修正后真实基线 194/320=60.6%，经
  Pending 四态裁决、队头门控、枚举双语归一、宿主实体投影、
  整句优先后到 236/320=73.8%。剩余失败以槽位对齐与近义混淆
  为主。再硬抠合成剧本易过拟合，多轮基线就此封板，下一档
  靠真实日志。
- **公平 FC 基准的结论要诚实表述**（[BENCHMARK-FC.md](BENCHMARK-FC.md)）：
  同模型框架不可能让模型变聪明，任务准确率持平正说明口径公平；
  价值在确定性工程边界——首步直达 +7pp、高风险拦截率与误执行
  归零、两级路由省 token，代价是两级路由用延迟换 token。
  透明边界：intentkit prompt 带每意图至多 3 条 enrich 示例、
  FC 组没有；合成说法、单模型，数字是量级参考。
- enrich 每轮素材不同，逐场景规则档数字有 ±0.01 量级波动；
  上表是实际测得的那一轮。

### 10.1 已知边界

- 框架语言规则（连接词、取消/确认话术、槽位规范化、残余探针）
  绑定中文；契约与后端协议语言无关，但换语言要重写这层规则数据。
- 残余探针只在 execute/歧义 clarify 时触发（§7.6）；条件依赖、
  依赖解析、并行执行编排、回滚/幂等执行不做，归 Agent 规划层，
  框架只给子意图 `id`。
- 默认阈值未校准（§8.1）；没有标注集时，阈值和校准都只是占位。
- LLM 后端的延迟与成本随 taxonomy 规模涨；两级路由用延迟换
  token，延迟敏感部署可关路由或只对大 taxonomy 开。

## 11. 架构决策记录（ADR）

### ADR-1：多意图走拆分 + 队列，不走多标签分类

**决定**：复合请求先按连接词拆段（无连接词靠残余探针），每段走
现有单意图管线，结果排队列按序推进（§7.6）。

**为什么**：主流做法三类——多标签分类（模型一次输出意图集合+
槽位标注）、组合标签（`intent_a+intent_b` 当新标签）、拆分+
逐个处理。多标签的问题：槽位归属容易串（日期是天气的还是机票的）、
需要训练数据、和现有单意图契约/策略（确认、补槽、风险分级）
不兼容，等于换后端且丢掉确认/补槽语义。组合标签组合爆炸，且
识别出两个标签不等于两个请求都被处理，后续动作怎么走还要另行
定义。拆分路线复用全部现有机制（槽位、确认、风险、多轮），每段
可独立评估、独立失败，规则路径可独立运行，LLM 后端逐段识别
自然受益，不需要改后端协议。intentkit 的价值在契约+策略+评估
闭环，不在分类器。

**代价**：拆分错误会传导，需要校验兜底——弱连接词要求每段都
识别有效否则回退单意图，残余探针强信号校验失败降级为明示追问；
顺序执行而非并行，可预测优先。评估口径：子意图召回/精确率、
整句精确匹配、action 序列正确率、高风险漏确认数（必须为零）。

### ADR-2：规则只是快通道，不是主力

**决定**：规则后端定位为确定性指令与高频意图的成本/延迟优化；
主力是 LLM 后端。`rule_fast_path` 分级门禁（full/guarded/exact/off）
把这个定位显式化：有串扰风险的生成素材降级为"必经 LLM 复核"，
而不是二值禁用或放行。

**证据**：八场景验证（每场景约 40 个工具、零人工 enrichment）——
enrich 后纯规则单轮准确率合计 **0.515**（逐场景 0.455–0.583），
规则+LLM 为 **0.957–0.992**（首测口径，见 §10 的口径说明）。
原因三层：近义工具密集时生成示例覆盖不了口语长尾（漏检是最大
失败类）；近义混淆在规则层没有语义消歧；旧二值门禁在密集近义集
上大面积禁用快通道（每场景 9–16 个意图被禁），分级门禁修复后
规则档从合计 0.449 升到 0.515，仍远低于 LLM 档。10 工具参照
场景的规则档 0.92–0.95 不可外推到 40 工具规模。

**含义**：不要指望靠堆关键词把规则档做成主力；覆盖率目标按流量
加权而非意图数，真实说法回流是规则层唯一可持续的补数据方式。
纯规则部署只适合意图少、说法确定、延迟极敏感的场景，且要接受
长尾落 fallback。

### ADR-3：无兼容层，当前格式是唯一格式

**决定**：0.3.0 删除全部向后兼容层——旧导入 shim 与顶层 deprecated
名、兼容别名、state 扁平镜像与旧格式升级、`metadata` 里的运行时
开关迁移、`EngineConfig` 双通道、taxonomy 旧形状、frozen 插件。
当前名字与格式就是唯一名字与格式：state 只有
`{"v": 1, "context": {...}, "queue": {...}?}`，taxonomy 只有
`{"name", "version", "intents"}`，未知字段一律加载报错，
Engine 配置只有显式关键字参数一条通道。

**为什么**：这是新项目，没有存量用户背兼容包袱；兼容层不是免费的——
双格式意味着每条路径都要猜输入是哪种形状，猜错就是静默错误行为
（state 猜错布局、配置笔误被吞、运行时开关写错位置不生效）。
把错误提前到加载期大声失败，比运行时悄悄降级便宜得多。0.x 阶段
API 可能有破坏性变更，会在 Changelog 标注；兼容承诺等 1.0 再谈。

**代价**：升级跨版本要改代码/配置，没有平滑迁移路径。这是
0.x 阶段的自觉取舍，不是疏忽。

### ADR-4：框架无状态，状态由调用方持久化

**决定**：Engine 不存会话。状态以 `next_state` 形式每轮传出、
下一轮传回（§2.3、§7），框架本身不持有任何 per-session 数据。

**为什么**：这样它能做库、做服务、嵌入任何 Agent——调用方本来就
有会话存储（数据库、Redis、Agent 框架的 checkpoint），框架再存
一份必然两边不一致。无状态还带来：一个 Engine 可多线程并发服务
（每轮状态只走参数/返回值）、水平扩展不需要会话亲和、状态可随
请求走无状态 HTTP/MCP 通道（配 HMAC 签名，§9.1）、多轮评估只需
在标注样本里带 `state` 即可重放。

**代价**：调用方必须存好 `next_state` 并原样传回，丢了状态多轮
流程就断；state 经过调用方的手，成为不可信输入，需要签名与
执行前复查（§9.1）。这是把状态所有权还给本来就拥有会话的一方，
框架只定义形状。

### ADR-5：离线工具拆包，运行时不 import 工具

**决定**：enrich（换工具自动补全）、evaluate（标注集评估）、
calibration（Platt 校准）、feedback（日志回流分析）放在
`intentkit.tools`，`import intentkit` 不加载它们。工具只依赖
运行时契约（models/taxonomy/协议；评估依赖 `EngineLike` 协议而非
具体 Engine），运行时永不反向依赖工具。日志的**记录**契约
（`log_sink`/`Outcome`/脱敏）在运行时核心（`feedback.py`，默认关、
零开销），日志的**分析**在离线工具。

**为什么**：运行时要瘦、要快、依赖面要小——线上每轮识别不该为
离线批处理（LLM 生成示例、跑评估集、拟合校准）背 import 成本和
故障面；离线工具可以大胆用文件 IO、并发、CLI，演进节奏与运行时
不同。依赖单向也让契约成为唯一耦合点：工具换实现、加新工具，
不碰运行时；运行时改内部组件，只要契约不变，工具不受影响。

**代价**：用工具要多写一层 import（`from intentkit.tools import
...`），顶层没有便捷别名——这是 ADR-3 的一部分，便捷别名正是
兼容层的入口。

### ADR-6：多意图队列保留，修队头门控而非砍队列

**决定**：跨轮多意图队列留在框架内，收紧边界：队头独立门控、
深度封顶 3、推进信号明确（§7.6）。

**为什么**：曾有评审主张拆分属 NLU、排队属 Agent 编排器，队列
与补槽/改口/确认叠加状态组合爆炸，是多轮失败主因。167 条失败
逐条归因推翻了它：队列只占 24 条且一半是漏拆（砍队列也存在），
真正队列状态机失败约占总样本 3.7%，其中队头被队尾高风险污染
是局部 bug。砍队列解决不了多轮短板（大头是 pending 填槽与
状态冲突），保留 + 门控才是数据支持的解。

### ADR-7：高风险确认是协议层硬门控，不是 metadata 透传

**决定**：confirm 是契约一等公民，确定性状态机卡死；「哪些意图
高危」由配置声明，不硬编码金额等业务规则（§9.5）。

**为什么**：把确认交给各接入方自觉读 metadata，金融/医疗/运维
场景必有人漏写或被多轮语境绕过。公平 FC 基准给了实证：高风险
清单写进 FC 系统提示，仍漏拦 23.4% 且误执行 1 条；状态机硬
门控拦截 92.2%、误执行 0。Prompt 是概率约束，协议是确定性
边界——这是框架相对原生 FC 的核心价值之一。

### ADR-8：schema_hash 只哈希结构契约

**决定**：`schema_hash` 只取意图名 + 风险 + 槽位名/类型/必填/
枚举，不含示例/描述/关键词/别名（§9.1）。

**为什么**：日志回流热更新会持续追加示例、微调关键词；若哈希
含素材，每次回灌都把线上活跃会话的 pending 状态瞬间重置。
结构契约变更（增删意图、改槽位）才值得让旧 state 平滑重置，
素材演进不该打断对话。

### ADR-9：registry_version 与 schema_hash 解耦

**决定**：`registry_version` 每次热更新/回滚必递增，管可观测、
审计、回滚定位；`schema_hash` 仅结构契约变更时变，驱动 state
漂移重置（§6.1）。

**为什么**：两个量回答不同问题——「现在跑的是哪一版注册表」与
「旧会话状态还能不能用」。合并成一个，要么追加示例也重置会话
（ADR-8 的坑），要么版本不可追踪。解耦后追加示例版本递增可
审计、活跃对话零中断。

### ADR-10：确认/澄清话术不写死，结构化载荷为主

**决定**：保留 clarify/confirm 动作与默认话术模板，但契约以
结构化 `missing_slots`、槽位与确认载荷为准，宿主可完全接管
渲染；话术模板化放 v0.5 做内核外可选渲染器。

**为什么**：医疗严谨、车载极简、客服亲切，话术差异是宿主的
语气/多语言/UI 层职责；框架写死文案会滑向对话管理/NLG 越界
（§1.1 红线）。结构化载荷才是跨场景稳定的契约。

### ADR-11：embedding 外部复用暂缓，按规模触发

**决定**：云端 LLM 主后端下 embedding 保持可选插件与标准抽象，
不做外部模型复用（external_provider）；单 namespace 突破
150–200 工具或端侧混合场景出现时，再补 OpenAI 兼容
`/v1/embeddings` 做 Stage 0 粗召回。

**为什么**：embedding 主力是端侧严苛内存 + 实时语音前提下的
最优解；云端 Agent 场景无常驻内存焦虑，40 工具两级路由已
0.953 准确率、P95 3.97s，embedding 不是瓶颈。先发版拿真实
反馈，比预先堆插件重要。真实数据接入（v0.5 P0）优先于一切
新后端——合成集数字再好也替代不了真实说法。

### ADR-12：pending 吞句与槽污染只收紧现有门禁，不加新层

**决定**（v0.4.1 收口，Gemini 盲测失败驱动）：启发式直填只许
无动词短答（≤8 字、覆盖 >70%）；强取消词在抽取前短路直进
四态裁决；free_text 全句守卫（抽取值占原句 >80% 且含否定/
祈使/转折/动词结构禁止静默采纳）；高特异性实体 Span 掩码
（车牌/手机/邮箱/日期时间/工单编号先消费，普通数字只在残余
抽，裸数字需量词或单槽上下文，子串切片丢弃）；Schema
type/enum/min/max/pattern 不合法回 missing；execute 原子清
pending。评测补 Slot F1 / Pollution Rate / Schema 合规率。

**待办（本轮不做）**：SlotValidator 协议、影子路由
（shadow routing）、trust_tier 分级——均为新抽象，等真实数据
证明现有门禁不够再议，避免过度设计。

### ADR-13：LLM 主判 → 前置级联流水线（方向转变）

**决定**（2026-12-15，Li 批准；市场调研 + Gemini 对照定稿，
详见 [PIPELINE.md](PIPELINE.md)）：流水线定型为六步级联——
0 会话短路 + 作用域裁剪（逃生舱）→ 1 精确规则 →
2 粗筛 Top-K（可插拔：embedding/BM25/决策模型/BERT 同接口，
工具 ≤10 跳过）→ 3 定工具后分层抽参（规则 → 可选 NER 插件 →
轻量 LLM 单 schema）→ 4 LLM 兜底只看 Top-K、一次选工具+填参 →
5 状态机执行门。插件只换实现不改流水线，默认包零重依赖。

**为什么**：原设计把 LLM 放主判位置、规则/状态机围着打补丁。
实测前置只挡 39.8% 轮次（全新工具集盲测 26.6%），0.77 次
LLM 调用/轮，embedding 插件不在默认管线、BERT 未接——框架
只剩薄壳。市场调研显示生产系统收敛为多步缩小候选集
（Rasa CALM / Dialogflow CX / Lex 的确定性骨架，
Anthropic Tool Search / OpenAI tool_search 的候选预缩小），
先定工具再按单 schema 抽参是事实标准，确认步无一家只放
LLM 上下文。意图识别框架不该复杂化：每步缩小范围，
LLM 只兜灰区。

**取代关系**：ADR-11「embedding 暂缓、150–200 工具再触发」
作废——embedding/BM25 混合粗筛进默认管线（Step B），
规模门槛改为 ≤10 跳过检索。ADR-12 不加新层原则继续有效：
本轮只拆 Step 0/5、补逃生舱与规模开关，不新增抽象。
抽参时机修正为定工具后（边缩边抽产生脏槽位），前置只许
零歧义提取。

## 12. 文档索引

- [README.md](../README.md) — 快速开始、特性、契约速览
- [PIPELINE.md](PIPELINE.md) — 六步级联流水线定稿（一页纸，ADR-13）
- [USAGE.md](USAGE.md) — 完整使用流程（离线准备→装配→运行时→上线闭环）
- [MULTI-INTENT.md](MULTI-INTENT.md) — 多意图调研、选型与残余探针
- [SLOT-NORMALIZATION.md](SLOT-NORMALIZATION.md) — 槽位类型与规范化诊断/设计
- [VALIDATION-8-SCENARIOS.md](VALIDATION-8-SCENARIOS.md) — 八场景验证与修复复测报告
- [MULTI-TURN-ATTRIBUTION.md](MULTI-TURN-ATTRIBUTION.md) — 多轮失败归因与 v0.4 基线
- [BENCHMARK-FC.md](BENCHMARK-FC.md) — 与原生 Function Calling 的公平基准
- [P95-DIAGNOSIS.md](P95-DIAGNOSIS.md) — 尾延迟诊断与优化验收
- [PACKAGE-NAME.md](PACKAGE-NAME.md) — PyPI 包名冲突记录
- [mcp-adapter.md](mcp-adapter.md) — MCP stdio 适配器
- [AUDIT-2026-12-13.md](AUDIT-2026-12-13.md) — 安全审计报告（18 项，已全部修复）
- [DESIGN-v1.md](DESIGN-v1.md) — 早期设计稿（历史记录）
- [CHANGELOG.md](../CHANGELOG.md) · [CONTRIBUTING.md](../CONTRIBUTING.md)
