# intentkit 对接说明:把意图层接进你的 Agent

适用版本:**0.6.1**(Python ≥ 3.10,核心零依赖)。
本文面向把 intentkit 接进自有 Agent / 语音助手 / 垂域系统的开发者,
讲清四件事:对接全流程、运行时契约、意图→工具映射表、四种集成形态,
最后是 Hermes / OpenClaw 接入与生产上线清单。
接口签名与字段契约以 [API.md](API.md) 为准,本文讲对接方法;
运行时是六步级联流水线(会话短路 → 精确规则 → 粗筛 Top-K →
分层抽参 → LLM 只看 Top-K 兜底 → 执行门,LLM 只兜底),
定稿与实测见 [PIPELINE.md](PIPELINE.md)。

先划清边界,后面所有设计都从这条边界来:

- **intentkit 只出决策,不干活**:输入用户话语 + 会话状态,输出结构化
  决策(意图、槽位、置信度、动作)。工具执行、回复生成、多步规划、
  权限校验都在你的 Agent 侧。
- **意图定义在框架里,工具定义在外面**:意图是"用户想干什么",工具是
  "系统怎么干",两者不是一一对应。中间一层薄映射表由你维护(见 §3),
  换工具只改映射表和 taxonomy 数据,不改框架代码。
- **框架无状态**:多轮上下文(补槽、确认、复合队列)全部装在返回的
  `next_state` 里,由调用方按会话存取(见 §2.3)。所以同一套契约能做
  库、做 HTTP 服务、做 MCP server,四种形态只是传输层不同。

## 0. 先选集成形态

| 形态 | 入口 | 适合 | 代价 |
|---|---|---|---|
| Python 库 + Dispatcher | `Engine` + `intentkit.adapters.Dispatcher` | 同进程的 Python Agent,要最细控制(队列、queue_fill、日志回传) | 宿主必须是 Python |
| LangGraph 节点 | `make_triage_node` / `make_async_triage_node` + `make_router` | 已在用 LangGraph,想把意图分流做成图里一个节点 | 同上;状态键约定见 §4.2 |
| WSGI HTTP 服务 | `make_wsgi_app`, `POST /recognize`、`GET /intents` | 跨语言宿主、独立部署、多实例共享一个意图服务 | 多一跳网络;state 出服务端,必须签名(§6.1) |
| MCP stdio server | `python -m intentkit.adapters.mcp` | Hermes / OpenClaw / Claude Code 等 MCP 客户端,零宿主代码先验证价值 | 软接入:调不调用由主模型决定(§5) |

四种形态共用同一份运行时契约(§2)和映射表(§3),选错了换形态不用
重写业务逻辑。适配器都不 import 目标框架,只是形状对齐的普通
callable / dict。

## 1. 对接全流程:离线准备 → 装配 → 运行时 → 闭环

```
离线准备(接入时一次,之后迭代)     装配(进程启动时)
  定意图清单 → 生成 intents.json     选后端(规则 / 规则+LLM 兜底
  → 补示例/槽位/风险 → 写映射表  →   + 可选粗筛插件)Engine(...)
  → 标注评估集 → 跑评估达标
                                        │
运行时(每轮对话)                        ▼
  取会话 state → recognize(text, state) → 存回 next_state
  → 按 action 分流(execute 调工具 / clarify 追问 / confirm 确认
    / fallback 兜底 / human 转人工)
                                        │
上线闭环                                ▼
  记录日志 → 筛疑似错误 → 人工标注 → 合并评估集 → 回灌示例 → 再评估
  (含 SetFit router_decision:shadow 分歧标注后重训产物包)
```

流程图版见 [USAGE.md](USAGE.md);下面是每步的对接要点。

### 1.1 离线准备

1. **定意图清单**。粒度 = 一个可路由的动作,意图之间互斥,永远保留
   unknown(不匹配任何意图,`intent: null`,不是错误)。描述要写清
   边界——"播放指定的歌曲或歌手,不含暂停、切歌"比"播放音乐"有用
   得多,LLM 后端和 enrichment 都靠描述干活。
2. **生成意图定义 `intents.json`**。已有工具清单时不要手维护两份:
   `import_tools(tools)` 吃 MCP 风格 `inputSchema` 和 OpenAI function
   风格两种形状,工具名→意图名、描述→意图描述、必填参数→槽位、
   `tool` 字段引用原工具名,生成骨架草稿;没有工具清单就手写
   (格式见 [README](../README.md)「意图定义」节)。畸形 schema 的
   修复记录在 `spec.metadata["import_warnings"]`,上线前看一遍。
3. **补齐四样**:示例说法、边界描述、槽位与缺槽追问话术(`prompt`)、
   风险等级(`risk: "high"` 的意图一律先 confirm,见 §2.2)。
   工具集大(几十个)时用自动 enrichment 代替手补:

   ```python
from intentkit import import_tools
from intentkit.tools import enrich_taxonomy, sync_tools

taxonomy = import_tools(new_tools)          # 骨架
report = enrich_taxonomy(taxonomy, chat_fn) # LLM 生成示例/关键词/正则
print(report.summary())                     # 每意图通过率/丢弃/warning
assert report.gate_passed                   # 分级门禁:串扰的意图被降级
taxonomy.save_json("intents.json")

# 之后加/删工具:增量同步,只 enrich 新意图,老意图人工素材不动
report = sync_tools(taxonomy, new_tools, chat_fn)
   ```

   门禁验的是"生成素材自洽且不串扰",不是真实说法覆盖率——覆盖率靠
   §1.4 的日志闭环补。CLI 形态(`python -m intentkit.tools.enrich`,
   退出码 0=门禁通过 / 2=未过但文件照写 / 1=错误)见 README。
4. **写映射表**(Agent 侧,§3)。这一步和第 2 步一起做:每个意图落到
   哪个工具/子 Agent、每个槽位落到哪个参数,写不出来的意图说明粒度
   定错了。
5. **标注评估集 + 跑评估**。JSONL,每意图约 10 条起,unknown 占两成
   左右,多轮样本带 `state`(形状见 README「评估」节):

   ```python
from intentkit.tools import evaluate, load_dataset
report = evaluate(engine, load_dataset("dataset.jsonl"))
print(report.summary())  # 准确率/每意图 P/R/混淆对/槽位/action 分布/延迟
   ```

   LLM 后端评估用并发版 `evaluate_async(engine, dataset,
   concurrency=4)`。不达标就改定义/补示例/调阈值,循环到达标再上线;
   `intents.json` 和标注集一起进版本管理(§6.6)。

### 1.2 装配(进程启动时,一次)

```python
import os
from intentkit import Engine, LLMRecognizer, Taxonomy

def chat_fn(system_prompt: str, user_prompt: str) -> str:
    ...  # 任意聊天模型包一层:(system, user) -> str,框架不 import 模型 SDK

engine = Engine(
    Taxonomy.load("intents.json"),
    recognizer=LLMRecognizer(chat_fn),   # LLM 只兜底;不传 = 纯规则,零成本零依赖
    # coarse_retriever=SetFitRecognizer("artifacts/setfit-v1"),  # 可选第 2 步粗筛,见下
    state_secret=os.environ.get("INTENTKIT_STATE_SECRET") or None,
    backend_timeout=3.0,                 # 仅异步路径生效,见 §6.2
)
```

装配期要定的事:

- **后端**:六步级联里规则快通道(确定性指令,毫秒级)永远在,
  LLM 只在第 4 步看粗筛后的 Top-K 兜底,不再是主判官。
  纯规则适合指令集封闭的场景;意图几十个、说法开放时靠
  粗筛 + LLM 兜底,规则档定位是高频意图的成本/延迟优化
  (八场景验证的诚实边界见
  [VALIDATION-8-SCENARIOS.md](VALIDATION-8-SCENARIOS.md))。
- **粗筛插件(可选,第 2 步)**:`coarse_retriever=` 注入
  SetFit / embedding / BM25 / 决策模型(同接口,三态结论与
  阈值归插件,引擎只许单向降级;契约见 [API.md](API.md)
  §5.2)。作用域内工具 <8 时整级跳过,不用为小工具集
  上插件。SetFit 走 `intentkit[setfit]` extra + 产物包
  (manifest 含 `toolset_hash` 绑定,hash 漂移自动降 gray),
  `router_mode` 默认 shadow——先影子跑真实流量、重标阈值
  再切 active,不要一上来就 active。
- **策略**:默认 `DecisionPolicy` 高风险一律 confirm。预授权部署
  (用户已明确授权自动执行)才考虑
  `DecisionPolicy(high_risk_always_confirm=False)`。
- **state 签名**:state 只要出服务端(HTTP 请求体、MCP 工具参数、
  前端回传)就必须设 `state_secret`(§6.1)。纯库内嵌、state 只在
  服务端内存/DB 里流转可以不设。
- **日志**:默认关。开 `log_sink` 即留存用户原文,先定脱敏与留存
  策略再开(§6.3)。
- Engine 配置只有一条通道——显式关键字参数,未知参数直接
  `TypeError`,拼写错误不会静默失效。

### 1.3 运行时(每轮对话)

每轮三件事:**传** `text` + 会话 `state` 进去,**存**回 `next_state`,
**按 `action` 分流**。复合请求(一句话多个请求)时按 `result.intents`
队列顺序逐项分流,细节在 §2.4、§3.3。最小对话循环:

```python
state = store.get(session_id) or {}          # 你的会话存储
result = engine.recognize(text, state=state,
                          metadata={"session_id": session_id})
store.put(session_id, result.next_state)     # 含 {}:流程结束也要覆盖存回

if result.action == "execute":
    reply = run_mapped_tool(result)          # 查映射表,槽位填参数(§3)
elif result.action in ("clarify", "confirm"):
    reply = result.clarify_question          # 原样问用户,等下一轮
elif result.action == "human":
    reply = hand_off_to_human(result)
else:                                        # fallback
    reply = general_llm_reply(text, result)  # 兜底:通用模型/默认话术
```

框架内每轮固定六步:会话短路+作用域裁剪(待确认/待填槽/取消/
改口/指代,不调模型)→ 精确规则 → 粗筛 Top-K(可插拔,<8 个
工具跳过)→ 定工具后分层抽参 → LLM 只看 Top-K 兜底(答
`none_of_above` 且 Rank K+1 达插件门槛时扩容一次)→ 执行门。
所以补槽、确认这类轮次不花模型调用,"想听歌"→"晴天"第二轮
是纯上下文处理;合成集上零 LLM 轮次占 61.6%(v0.5.0 验收,
回归基线口径)。

### 1.4 上线闭环

合成标注集只能当回归基线,真实说法覆盖率靠线上日志回流:

1. **记录**:`Engine(..., log_sink=JsonlLogSink("logs.jsonl"),
   mask_fn=...)`,每条日志含原文(可脱敏)、state 摘要、结果、trace、
   延迟;`result.metadata["log_id"]` 是这条记录的键。
2. **回传结果**:取消/拒绝确认/话题切换只有对话循环层看得见,框架
   不猜,由你上报:
   `engine.report_outcome(log_id, Outcome.USER_CORRECTED,
   correct_intent="play_music")`。
3. **筛疑似错误 → 人工标注 → 合并评估集 → 回灌示例 → 再评估**:
   `intentkit.tools` 的 `find_suspects` / `export_annotation` /
   `merge_into_dataset` / `apply_enrich_candidates` 串起这条流水线,
   完整代码见 README「日志回流闭环」节。合并后 accuracy 先降是正常
   的——新增样本正是昨天的错误,价值在于它们从此可见地回归。
4. **SetFit 影子回流**(用了粗筛插件时):`router_decision`
   记录与识别日志同流(`AsyncJsonlLogSink` 非阻塞写入),
   shadow 分歧样本标注后重训产物包、重标阈值,再切
   `router_mode="active"`;工具集变更后旧产物包 hash 漂移
   自动降 gray,重训纳入 CI(见 [API.md](API.md) §6)。
5. **置信度校准**(可选):各后端原始分数不是概率。标注集够大后用
   `intentkit.tools.calibration.fit_calibrator` 拟合 Platt 校准,
   `Engine(calibrator=...)` 后策略层看到的是校准后置信度。

## 2. 运行时契约

同步 `engine.recognize(...)` 与异步 `await engine.recognize_async(...)`
契约完全一致(签名差异只有异步版多了 `timeout`),HTTP / MCP 形态
就是这份契约的 JSON 序列化(`result.to_dict()`)。

### 2.1 请求字段

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `text` | `str` | 是 | 用户本轮话语。超长输入按 `max_text_chars`(默认 2000)截断。空字符串只在队列 `queue_fill` 推进时有意义(§3.3),HTTP/MCP 形态拒绝空 text |
| `state` | `dict` | 否 | 上一轮的 `next_state` 原样传回;首轮传 `{}` 或不传。责任划分见 §2.3 |
| `history` | `list[{"role","content"}]` | 否 | 最近几轮对话,给主后端作上下文。补槽/确认不依赖它,靠 `state` |
| `metadata` | `dict` | 否 | 调用方透传:`session_id` 等会进日志;`queue_fill` 是框架识别的特殊键(§3.3)。MCP 形态不暴露此字段 |
| `multi_intent` / `residual_probe` | `bool` | 否 | 单次覆盖 Engine 级开关:复合拆分 / 无连接词残余探针。严格单意图部署可关 |

异步版另有 `timeout`(秒):约束每次主后端调用,单次参数优先于
`Engine(backend_timeout=...)`,`timeout<=0` 关闭。超时不抛异常,
本轮降级为规则候选结果,trace 里有记录;`CancelledError` 一律向
上传播。同步版没有超时(同步调用无法抢占),要在 `chat_fn` /
客户端层设。

### 2.2 响应字段

```json
{
  "intent": "play_music",
  "confidence": 0.93,
  "action": "clarify",
  "slots": {},
  "slots_raw": {},
  "missing_slots": ["song"],
  "clarify_question": "想听什么歌?",
  "candidates": [{"intent": "play_music", "confidence": 0.93,
                  "source": "llm", "evidence": "...", "slots": {}}],
  "intents": [{"id": "...", "text": "我想听歌", "intent": "play_music",
               "confidence": 0.93, "action": "clarify", "slots": {},
               "slots_raw": {}, "missing_slots": ["song"],
               "clarify_question": "想听什么歌?",
               "depends_on": null, "pending_slots": []}],
  "source": "llm",
  "next_state": {"v": 1, "context": {"active_intent": "play_music",
                 "slots": {}, "awaiting_slot": "song", "attempts": 0}},
  "trace": [{"stage": "rule", "detail": "...", "latency_ms": 0.03}],
  "metadata": {}
}
```

| 字段 | 说明 |
|---|---|
| `intent` | 顶层意图 = `intents[0].intent`(第一个请求)。`null` = unknown/超出范围,**不是错误**,按 fallback/human 处理 |
| `confidence` | 决策置信度。未接校准器时是后端原始分,**不要当概率用**,更不要拿它做业务阈值之外的承诺 |
| `action` | 见下表。分流只看它,不看 confidence |
| `slots` | 规范化后的槽位值(声明了 `type` 的槽位:三百块→300、明天→ISO 日期、下午三点→"15:00"),工具可直接用。可选槽位没抽到就不出现,用 `.get()` 取,不要假设键存在 |
| `slots_raw` | 原话片段,只收录被规范化改变的槽位(`{"date": "明天"}` 对应 `slots={"date": "2026-12-14"}`),给话术复述和审计用 |
| `missing_slots` | 还缺的必填槽位名列表,clarify 时非空 |
| `clarify_question` | clarify/confirm 时要问用户的话,原样发出即可(优先用意图的 `display_name`,内部名不进话术) |
| `candidates` | 后端候选排名(含 `source`/`evidence`),给日志与调试;业务分流不要绕过 `action` 直接看候选 |
| `intents` | 子意图队列:单意图时 1 项,复合请求时每段 1 项,按说话顺序。字段见 §2.4 |
| `source` | 做出最终决策的阶段(context / rule / llm / residual_probe 等),观测用 |
| `next_state` | 下一轮的 `state`,不透明值,原样存取(§2.3) |
| `trace` | 每阶段的 `stage`/`detail`/`latency_ms`,排障与成本分析用;`detail` 是人读文本,不要对它做字符串匹配的业务逻辑 |
| `metadata` | 框架回传的标记:`log_id`(开了日志时)、`unfulfilled`(未办成子意图 id 列表)、`dropped_queue` / `cancelled_queue`(队列被话题切换/整句取消放弃时明示,不静默丢)、`residual_probe`(探针命中信息) |

`action` 五种取值与调用方动作:

| action | 含义 | 你要做的 |
|---|---|---|
| `execute` | 意图明确、必填槽齐全、风险允许 | 查映射表执行。**只有 execute 能执行工具** |
| `clarify` | 缺槽,或意图歧义 | 发 `clarify_question`,等用户下一轮(带 `next_state`) |
| `confirm` | 高风险意图(默认一律),或策略要求确认 | 发 `clarify_question` 等用户表态;下一轮"好/算了"由上下文层处理,你不要自己解析确认语 |
| `fallback` | unknown、低置信、被取消、未办成的子请求 | 通用兜底(主模型自由回复/默认话术);复合队列里是明示的未办成项,要向用户交代 |
| `human` | 策略判定转人工(如垂域 unknown 全转人工) | 转人工通道,带上 intent/slots/trace 供坐席参考 |

注意:`fallback`/`human` 的结果**可以带着 intent 名**(被取消的
队列项、未办成项),绝不能因为"有 intent"就执行——分流先看
`action`,再看 `intent`。Dispatcher 已按此实现(§4.1)。

### 2.3 state 责任划分

`next_state` 唯一格式 `{"v": 1, "context": {...}, "queue": {...}?}`,
空状态是 `{}`;设了 `state_secret` 时另带 `_sig` HMAC 签名。

框架负责:

- 生成/推进状态:待填槽位、待确认、挂起的话题、复合队列都在里面;
- 校验入站 state:无 `v`、版本不识别、带未知顶层键、签名不符的
  state **整包丢弃**并在 trace 说明,不猜、不升级、不部分采信;
  即使没设 secret,`pending_confirm` 执行前也会复查意图在册、
  必填槽齐全、槽值合法,伪造 state 绕不过确认;
- 保证同一 `next_state` 下一轮传回行为确定(相对日期规范化除外,
  参考时钟可用 `Engine(now_fn=...)` 注入)。

调用方负责:

- **按会话存取**:一个会话一份 state,每轮用返回的 `next_state`
  覆盖旧值(包括 `{}`——流程结束/取消后不覆盖,旧流程会"复活")。
  存储介质随意(内存/Redis/DB/checkpointer),值当不透明 JSON 存,
  不要改、不要拼、不要跨会话/跨用户/跨 taxonomy 版本复用;
- **同会话串行**:框架无状态不等于会话可并发——同一会话两轮并发
  recognize 会各自基于旧 state 推进,后存的覆盖先存的。按 session
  加锁或串行队列;不同会话之间无共享,可全并行(§6.5);
- **过期清理**:state 没有内置 TTL。会话结束/超时后删掉即可,删掉
  等价于新会话;长期挂起的补槽流程要不要过期是产品决策;
- **不可信通道必签名**:state 经过 HTTP 请求体、MCP 工具参数、
  前端回传时,设 `INTENTKIT_STATE_SECRET`(§6.1),否则等于让
  调用方自己写"已确认"。

### 2.4 复合请求与子意图队列

一句话多个请求("查一下我的订单AB123456,顺便申请退货AB123456")
走拆分 + 队列:`result.intents` 每段一项,顶层 `intent`/`action`
反映队首/整体(有子项要 confirm 时顶层就是 confirm,
`clarify_question` 只问那一件)。每项字段:

| 字段 | 说明 |
|---|---|
| `id` | 稳定 id,跨队列轮次不变——**幂等键**(§3.2) |
| `text` | 该段原文片段 |
| `intent` / `confidence` / `action` / `slots` / `slots_raw` / `missing_slots` / `clarify_question` | 同顶层语义,逐项分流 |
| `depends_on` | 依赖的前置子意图 id(槽位要等前置执行结果,如"订最便宜的那班"),无依赖为 `null` |
| `pending_slots` | 等前置结果填充的槽位名(§3.3) |

执行规则:**按顺序执行 `execute` 项,遇到第一个 `clarify`/`confirm`
停下问用户**(队列剩余部分在 `next_state` 里,下一轮继续推进);
`fallback` 项是明示的未办成项(`metadata["unfulfilled"]`),跳过但
要向用户交代,不静默丢弃。高风险子意图单独确认,不打包;确认拒绝
只取消它自己;整句取消("算了")取消整个队列;话题切换放弃队列并
在 `metadata["dropped_queue"]` 明示。`Dispatcher.dispatch_all`
已实现这套顺序(§4.1)。拆分防过度与残余探针的细节见
[MULTI-INTENT.md](MULTI-INTENT.md);条件依赖("如果不下雨就订票")
不拆,规划归你的 Agent。

## 3. 映射表:意图 → 工具,槽位 → 参数

映射表是你的代码,不是框架配置。`intents.json` 里的 `tool` 字段只
是一个指向外部工具名的引用字符串,框架不解析、不调用。推荐把映射
写成一张显式表,一眼能审、能测、能跟工具清单做一致性校验:

```python
# mapping.py —— Agent 侧维护,工具改名只改这里
ROUTES = {
    # 意图名: (工具名, {槽位名: 工具参数名})
    "query_order":  ("orders.get",    {"order_id": "id"}),
    "apply_refund": ("orders.refund", {"order_id": "id", "reason": "reason"}),
    "play_music":   ("music.play",    {"song": "query"}),
    "book_flight":  ("flights.book",  {"from_city": "origin",
                                       "to_city": "destination",
                                       "date": "depart_date"}),
}

def build_args(intent: str, slots: dict) -> dict:
    _, param_map = ROUTES[intent]
    return {param: slots[slot] for slot, param in param_map.items()
            if slot in slots}
```

映射表设计要点:

- **一对多 / 多对一都正常**:一个意图可按槽位值分发到不同工具
  (如 `pay` 按 `method` 分流),多个意图也可落到同一工具的不同
  参数组合。表里写不下就写函数,但保持"意图名是唯一入口"。
- **槽位 ≠ 参数全集**:工具参数里还有会话/用户/权限类上下文
  (user_id、租户、幂等键),这些从你的会话上下文注入,**永远不要
  让用户话语填**。反过来,槽位抽到了但工具不需要的,丢弃并记日志,
  多半是 taxonomy 该修了。
- **规范化值直接用,校验仍归你**:`slots` 里 typed 槽位已是
  ISO 日期/数字/金额,但范围、权限、业务规则(日期不能是过去、
  金额上限、订单归属)是工具侧的职责。槽位 grounding 防的是 LLM
  幻觉出原话里没有的值,不等于授权。
- **一致性校验进 CI**:启动时或测试里断言 `ROUTES` 覆盖 taxonomy
  全部意图、槽位名都在对应意图的槽位定义里;`GET /intents` /
  MCP `list_intents` 就是给跨进程场景做这件事的。意图改名是
  breaking change(§6.6)。

### 3.1 执行分流的完整形状

```python
def handle_turn(session_id: str, text: str) -> str:
    state = store.get(session_id) or {}
    result = engine.recognize(text, state=state,
                              metadata={"session_id": session_id})
    store.put(session_id, result.next_state)

    replies = []
    for sub in result.intents:                 # 单意图时只有一项
        if sub.action == "execute":
            if already_executed(session_id, sub.id):   # 幂等,§3.2
                continue
            tool, _ = ROUTES[sub.intent]
            out = call_tool(tool, build_args(sub.intent, sub.slots),
                            idempotency_key=sub.id, session=session_id)
            mark_executed(session_id, sub.id)
            replies.append(out.summary)
        elif sub.action in ("clarify", "confirm"):
            replies.append(sub.clarify_question)
            break                              # 停在这里,队列等下一轮
        elif sub.action == "fallback":
            replies.append(f"「{sub.text}」这件没办成")  # 明示,不静默
        elif sub.action == "human":
            replies.append(hand_off(session_id, sub))
            break
    return "\n".join(replies)
```

### 3.2 幂等 id

每个子意图的 `id` 在队列存续期间稳定:同一请求被 clarify/confirm
挡住几轮,推进到 execute 时还是同一个 id。框架**不**做执行去重,
重试、重复投递、进程重启后重放都可能让同一个 execute 出现两次,
所以:

- 以 `(session_id, sub.id)` 为键记录已执行项,执行前先查;
- 把 `sub.id` 作为幂等键透传给下游工具/支付/下单接口,下游也去重;
- 先记"执行中"再调工具还是先调后记,取决于工具语义;高风险工具
  两者都要(本地记录 + 下游幂等键)。

### 3.3 depends_on 与 queue_fill:槽位等前置结果

"查一下明天去上海的航班,订最便宜的那班"——第二个子意图的槽位
要等第一个的执行结果。框架只**标记排队**,不解析依赖:后项带
`depends_on=<前项id>` 和 `pending_slots=[...]`,前项 execute 后,
你把结果注入下一轮的 `metadata["queue_fill"]` 推进队列:

```python
result = engine.recognize("查一下日历,顺便订一张明天去北京的机票",
                          state=state)
# ... 执行 execute 项,拿到出发城市等结果后:
flight = result.intents[1]
result = engine.recognize(
    "", state=result.next_state,               # 空 text = 纯队列推进
    metadata={"queue_fill": {flight.id: {"from_city": "上海",
                                         "to_city": "北京"}}})
# result.intents[0] 现在是 book_flight,action 为 execute/confirm
store.put(session_id, result.next_state)
```

注入的值会合并进该子意图槽位、清掉对应 `pending_slots`/
`missing_slots`;补齐后若是 clarify 态,按策略转 execute 或
confirm(高风险照样确认,queue_fill 不是绕过确认的后门)。
不注入也可以——队列会以 clarify 形式问用户,用户回答同样能补齐。

形态限制:`queue_fill` 走 `metadata`,只有 Python 库形态(和
LangGraph 节点背后的 Engine)能传;WSGI 形态要求 `text` 非空,
不能空推进;MCP 工具不暴露 `metadata`。依赖型复合请求是核心
场景时,优先库形态。

## 4. 四种集成形态

以下代码都假设 `engine` 已按 §1.2 装配、`intents.json` 就绪。

### 4.1 Python 库 + Dispatcher

`Dispatcher` 是意图→handler 的分发表:handler 签名
`(result, context) -> Any`,`context` 是你透传的会话对象。

```python
from intentkit.adapters import Dispatcher

dispatcher = Dispatcher(
    handlers={
        "query_order":  lambda r, ctx: orders.get(id=r.slots["order_id"]),
        "apply_refund": lambda r, ctx: orders.refund(id=r.slots["order_id"]),
        "play_music":   lambda r, ctx: music.play(query=r.slots["song"]),
    },
    clarify=lambda r, ctx: r.clarify_question,   # clarify/confirm 都走它
    fallback=lambda r, ctx: general_reply(ctx),  # fallback/human/无 handler
)
# 也可后注册:dispatcher.register("book_flight", handler)

result = engine.recognize(text, state=state)
store.put(session_id, result.next_state)
reply = dispatcher.dispatch(result, context=session_ctx)
```

分发语义(与 §2.2 一致,写死在实现里):

- `clarify`/`confirm` 且设了 `clarify` handler → 走它;没设则落到
  `fallback`,再没有就抛 `LookupError`——生产环境两个都设上;
- **只有 `execute` 且意图在 handlers 里才执行 handler**;
  `fallback`/`human` 即使带着 intent 名也绝不执行;
- 复合请求用 `dispatch_all(result, context)`:按队列顺序执行
  execute 项,返回 `[(sub_intent, handler_return), ...]`;
  第一个 clarify/confirm 项交给 clarify handler 后**停止**
  (后续项留在队列状态里);fallback 项交 fallback handler 后
  **继续**往后。单意图时行为等同 `dispatch`。

异步宿主(FastAPI 等)直接 `await engine.recognize_async(...)`,
Dispatcher 本身是同步分发,handler 是协程时自己 await 返回值即可。

### 4.2 LangGraph 节点 + router

适配器不 import LangGraph,返回形状对齐的普通函数。状态约定:
读 `state["text"]`,或 `state["messages"][-1]`(str /
`{"content": ...}` / 带 `.content` 的对象);写回
`intent` / `intent_confidence` / `intent_action` / `slots` /
`intents`(子意图队列 dict 列表)/ `missing_slots` /
`clarify_question` / `intent_state`(即 `next_state`,靠
checkpointer 跨轮持久化,这是你的 state 存储)。

```python
from intentkit.adapters import (make_triage_node, make_async_triage_node,
                                make_router)

# 同步图
graph.add_node("triage", make_triage_node(engine))
graph.add_conditional_edges("triage", make_router({
    "apply_refund": "refund_agent",
    "query_order":  "order_agent",
    "__clarify__":  "ask_user",       # clarify/confirm 的去向
}, default="general_agent"))          # unknown/fallback/未映射意图

# 异步图(ainvoke/astream):节点是协程,主后端不堵事件循环
graph.add_node("triage", make_async_triage_node(engine, timeout=3.0))
```

注意 router 的语义:clarify/confirm → `mapping["__clarify__"]`
(没写则 default);其余按 `intent` 查表,查不到走 default。
它**不**区分 fallback/human——需要转人工节点时,自己写一个
读 `state["intent_action"]` 的条件边函数,或在 default 节点里
再分流。复合队列的逐项执行也不在 router 里:下游节点读
`state["intents"]` 按 §3.1 的顺序处理,`intent_state` 必须原样
留在图状态里,下一轮 triage 节点自动接续补槽/确认/队列。

### 4.3 WSGI HTTP 服务

零依赖 WSGI app,任意 WSGI 服务器可跑;异步宿主不要用它,直接调
`recognize_async`。

```python
from intentkit.adapters import make_wsgi_app

app = make_wsgi_app(engine)   # engine 未设 secret 时自动读环境变量
                              # INTENTKIT_STATE_SECRET(生产必须设,§6.1)

# 本地开发:wsgiref;生产:gunicorn/uwsgi 等,前面挂 TLS 与鉴权
from wsgiref.simple_server import make_server
make_server("127.0.0.1", 8000, app).serve_forever()
```

接口只有两个:

```bash
# 识别:请求体 {text, state?, history?, metadata?} → RecognitionResult JSON
curl -s localhost:8000/recognize -H 'Content-Type: application/json' -d '{
  "text": "我想听歌", "state": {},
  "metadata": {"session_id": "s-123"}}'
# → {"intent": "play_music", "action": "clarify",
#    "clarify_question": "想听什么歌?", "next_state": {...}, ...}
# 下一轮把 next_state 原样放进 state 传回

# 同步 taxonomy:给调用方建/校验映射表
curl -s localhost:8000/intents
# → {"name": "...", "version": "...", "intents": [...]}
```

错误形状:`text` 缺失/为空或 JSON 非法 → `400 {"error": ...}`;
未知路径 → `404 {"error": "not found"}`。识别本身不抛业务错误:
unknown 是 `200` + `intent: null` + `action: "fallback"`。

生产提醒:这个 app **没有鉴权、限流、CORS**,`/intents` 会暴露
完整意图清单——只监听内网或挂在反向代理后面做 TLS/鉴权/限流,
不要裸奔公网。WSGI 是同步协议,主后端延迟(约 1 秒级)会占住
worker,按并发量配 worker 数;`chat_fn` 客户端层设好超时
(同步路径框架不抢占,§6.2)。

### 4.4 MCP stdio server

把 engine 包成 stdio MCP server,宿主注册后主模型可调用两个工具:
`recognize {text, state?, history?}` → 识别结果 JSON;
`list_intents {}` → taxonomy JSON(建映射表用)。协议层是
newline-delimited JSON-RPC 2.0(initialize / ping / tools/list /
tools/call),零依赖。

```bash
# 默认纯规则后端;加 LLM 主后端给 server 进程设三个环境变量
# (任意 OpenAI 兼容接口:DeepSeek / 通义 / 本地 vLLM、Ollama)
INTENTKIT_LLM_BASE_URL=https://api.deepseek.com \
INTENTKIT_LLM_MODEL=deepseek-flash \
INTENTKIT_LLM_API_KEY=... \
INTENTKIT_STATE_SECRET=<随机长串> \
PYTHONPATH=/path/to/intentkit/src \
python3 -m intentkit.adapters.mcp --taxonomy /path/to/intents.json
```

环境变量一览:

| 变量 | 必填 | 说明 |
|---|---|---|
| `INTENTKIT_STATE_SECRET` | 生产必须 | `next_state` HMAC 签名。`state` 是宿主模型填的工具参数,属不可信输入,不设等于允许伪造"已确认" |
| `INTENTKIT_LLM_BASE_URL` + `INTENTKIT_LLM_MODEL` | 二选一 | 两个都设才启用 LLM 主后端(请求 `{base}/chat/completions`,temperature 0,客户端超时 60 秒);只设一个等于没设,静默走纯规则——配完用一条规则认不出的说法验一下 |
| `INTENTKIT_LLM_API_KEY` | 视接口 | 只进 server 进程环境,不经工具参数;本地无鉴权接口可省 |
| `PYTHONPATH` | 源码运行才需 | pip 安装后不需要 |

客户端配置的通用形状(command / args / env 三样),Hermes /
OpenClaw 等的字段名随版本变化,按你装的版本文档对号入座:

```json
{
  "mcpServers": {
    "intentkit": {
      "command": "python3",
      "args": ["-m", "intentkit.adapters.mcp",
               "--taxonomy", "/path/to/intents.json"],
      "env": {
        "PYTHONPATH": "/path/to/intentkit/src",
        "INTENTKIT_STATE_SECRET": "<随机长串>",
        "INTENTKIT_LLM_BASE_URL": "https://api.deepseek.com",
        "INTENTKIT_LLM_MODEL": "deepseek-flash",
        "INTENTKIT_LLM_API_KEY": "..."
      }
    }
  }
}
```

工具结果同时带 `content`(JSON 文本)和 `structuredContent`
(同一份 dict)。多轮靠宿主/模型把 `next_state` 按会话存下、
下一轮原样传回 `state`——这是软接入的固有弱点:模型忘了传,
补槽流程就断。自己写 MCP 客户端时把 state 存客户端侧、每轮
自动注入,不要指望模型自觉。更细的说明见
[mcp-adapter.md](mcp-adapter.md)。

## 5. Hermes / OpenClaw 接入

两种深度:**软接入**(MCP,零宿主代码,先验证价值)和**硬路由**
(插件 hook,意图层真正说了算)。建议顺序就是这个:先软后硬。

> **验证状态说明**:MCP 适配器的协议层(initialize / tools/list /
> tools/call / 多轮 state)有单元测试覆盖,但**尚未在真实
> Hermes / OpenClaw 上实机验证**;下文 hook 名(`pre_llm_call`、
> `before_prompt_build` 等)与配置字段是按这类宿主的通用插件形状
> 给的思路,**字段名、参数形状、返回值约定随宿主版本变化**,
> 落地时以你所装版本的插件文档为准,不要照抄字段名。

### 5.1 软接入:MCP 配置

按 §4.4 的配置形状在宿主里注册 intentkit server 即可,要填的
就是 command / args / env 三样,`--taxonomy` 指向你的
`intents.json`,env 里带上 `INTENTKIT_STATE_SECRET` 和(可选的)
LLM 三件套。注册后主模型能调用 `recognize` / `list_intents`。

软接入的定位要摆正:**调不调用、听不听结果,由主模型决定**。
它适合回答"意图层在这个场景有没有用"(clarify 追问是否比模型
自由发挥更稳、execute 的槽位是否够填工具),不适合做安全边界:
高风险确认、工具白名单这类硬约束,模型绕得过去就等于没有。
验证期建议在宿主的系统提示里明确约定调用纪律,例如"每条用户
消息先调 recognize;action=clarify/confirm 时原样问
clarify_question 并把 next_state 存入会话;action=execute 时
只用 slots 填对应工具参数"——但这仍是提示层约定,不是保证。

### 5.2 硬路由:插件 hook 思路

宿主提供"主模型调用前"类 hook 时(不同宿主名字不同,常见形状
如 `pre_llm_call`、`before_prompt_build`、消息入站 hook),
把 recognize 放在 hook 里,决策就不再经过模型自觉:

```python
# 伪代码:hook 名/参数/返回值按宿主版本文档适配,此处只表达思路
def pre_llm_call(ctx):                    # 或 before_prompt_build(ctx)
    state = store.get(ctx.session_id) or {}
    result = engine.recognize(ctx.user_text, state=state,
                              metadata={"session_id": ctx.session_id})
    store.put(ctx.session_id, result.next_state)

    if result.action in ("clarify", "confirm"):
        return ctx.reply_and_stop(result.clarify_question)  # 短路,不进主模型
    if result.action == "execute":
        tool, _ = ROUTES[result.intent]
        ctx.restrict_tools([tool])        # 本轮只放行映射到的工具
        ctx.inject_context(               # 意图+槽位注入 prompt 上下文
            f"intent={result.intent} slots={result.slots}")
        return ctx.proceed()
    if result.action == "human":
        return ctx.hand_off(result)
    return ctx.proceed()                  # fallback:主模型自由处理
```

硬路由要点:

- **state 存 hook 侧,不经模型**:按 session_id 存服务端,模型
  接触不到 state,也就伪造不了;即便如此仍设
  `INTENTKIT_STATE_SECRET`,纵深防御。
- **clarify/confirm 短路**是硬路由最大的收益:缺槽追问不烧主模型
  token,话术确定,高风险确认绕不过去。
- **execute 限工具**把"模型选工具"降为"模型填参数":映射表决定
  工具,槽位决定参数,模型只组织回复;更严的场景 hook 里直接
  执行工具、只把结果交给模型润色(注意 §3.2 幂等,hook 可能
  被宿主重试)。
- **失败策略先想清**:recognize 异常/超时时,通用场景 fail-open
  (放行主模型 + 记日志),高风险域 fail-closed(转人工/拒绝)。
  框架内主后端失败已降级为规则候选不抛异常(§6.2),hook 层
  再兜一层自己的异常。
- **延迟预算**:hook 在每条消息的必经路径上。规则快通道和上下文
  轮次是毫秒级,落到 LLM 主后端约 1 秒级;给 hook 设总超时,
  超时按上面的失败策略走,不要拖死宿主的消息循环。

## 6. 生产清单

上线前逐项过一遍;每项后面是"不做的后果"。

### 6.1 state 签名:`INTENTKIT_STATE_SECRET`

- [ ] state 出服务端(HTTP/MCP/前端回传)时已设 secret:库形态传
  `Engine(state_secret=...)`,WSGI/MCP 形态设环境变量
  `INTENTKIT_STATE_SECRET`(适配器自动拾取,engine 已显式设的
  优先)。生成:`python3 -c "import secrets;
  print(secrets.token_urlsafe(32))"`,只进环境/密钥管理,不进
  代码仓库、不经工具参数、不打日志。
- [ ] 多实例部署时所有实例同一 secret,否则 A 实例签的 state
  到 B 实例被整包丢弃,表现为"补槽流程随机断"。
- [ ] 轮换 secret = 存量 state 全部失效(整包丢弃,用户流程
  重启)。挑低峰轮换,或接受这个代价并提前告知;框架不做
  双 secret 过渡。
- 不设的后果:调用方/模型可伪造 `pending_confirm` 等状态。
  框架执行前会复查意图在册、必填槽齐全、槽值合法,但"用户已
  确认"这件事本身无从复查——高风险意图的确认门等于虚设。

### 6.2 超时与降级

- [ ] 异步路径设 `Engine(backend_timeout=...)` 或单次
  `timeout=`:超时降级为规则候选结果(trace 记录
  `backend timeout ...; using fast-path candidates`),不抛
  异常给调用方;降级结果的 action 可能从 execute 变
  clarify/fallback,分流代码本来就按 action 走,无需特判。
- [ ] 同步路径在 `chat_fn`/HTTP 客户端层设超时(框架无法抢占
  同步调用);MCP 适配器内置客户端超时 60 秒,嫌长就自己包
  Engine 用库形态。被超时/取消的同步 `chat_fn` 线程会跑完
  才结束,只是结果被丢弃——线程池大小要考虑这一点。
- [ ] 主后端抛异常(网络/限流/模型返回畸形)同样降级为规则
  候选,不打断本轮;监控 trace 里的 `backend error` 占比,
  持续降级等于只剩规则档在跑,准确率会掉到规则档水平。
- [ ] 降级不是静默的:trace + `source` 字段能区分本轮是规则
  还是 LLM 定的,告警和复盘都靠它。

### 6.3 日志脱敏与留存

- [ ] 开 `log_sink` 前先定策略:日志默认关、零开销;一开就
  留存用户原文、槽位、state 摘要(签名 `_sig` 永不入日志)。
  给 `mask_fn` 对原文与槽位字符串打码(如数字掩码),掩码
  函数自身抛错时该字段记 `[mask-error]`,不会裸奔。
- [ ] 留存期与删除机制:JSONL 文件(`JsonlLogSink`)或自有
  sink 都要配轮转/过期删除;日志是回流闭环的原料(§1.4),
  留多久 = 能回溯多久的错例,和隐私要求一起定。
- [ ] `report_outcome` 回传接上(取消/拒绝确认/用户纠正),
  否则疑似错误筛选少一半信号。sink 抛错不会打断识别,
  但要监控 sink 本身的健康,别默默丢日志。
- [ ] 应用层日志同样注意:`result.to_dict()` 含原文槽位和
  next_state,打进普通日志前先脱敏;`trace.detail` 可能含
  匹配证据,按同等级别处理。

### 6.4 成本控制:快通道与两级路由

每轮成本结构:上下文轮次(补槽/确认/取消)不调模型;规则快
通道命中的确定性指令不调模型;粗筛 direct 命中的不调模型;
只有灰区轮次花一次 LLM 兜底调用,且只带 Top-K 的 schema。
控制手段按性价比排序:

- [ ] **粗筛前置 + shadow 先行**:工具数几十个时上 SetFit
  (或 embedding/BM25)粗筛把 LLM 调用压到灰区;先
  `router_mode="shadow"` 用真实日志重标阈值再切 active。
  合成集标定点(direct 0.25 / gray 0.10 / margin 0.05)
  不能直接当生产阈值。

- [ ] **规则快通道覆盖高频意图**:示例/关键词补得越准,落到
  LLM 的比例越低。enrichment 的分级门禁(`rule_fast_path`
  四级:full/guarded/exact/off)决定每个意图的快通道权限,
  guarded 意图分数封顶、必经 LLM 复核,不要为了省钱手动
  把串扰意图改成 full。
- [ ] **两级路由**(大 taxonomy):`LLMRecognizer` 默认
  `routing="auto"`,意图 ≥16 时先选组再选意图,prompt token
  约 -45%(八场景实测,准确率差 ≤0.004);路由器拿不准自动
  回退全量清单,不会静默窄掉答案。分组来自意图 `group`
  字段(导入器透传工具清单的 `group`/`category`),没写则
  自动聚类;近义意图尽量同组,第二级才能看到边界对照。
  `routing="off"` 全关,`"two_stage"` 强制开。
- [ ] **话题切换探针保持默认**:等槽位时探针只用规则,不唤醒
  主后端(`probe_with_backend=True` 才开)——等一个槽位值
  不该每轮花一次模型调用。
- [ ] **输入截断**:`max_text_chars` 默认 2000,长粘贴不会
  把 prompt 撑爆;history 只传最近几轮,别把整段会话塞进去。
- [ ] 监控每轮 `trace` 延迟与 `source` 分布:LLM 调用占比
  突然升高,通常是 taxonomy 改动让快通道失效了。

### 6.5 线程安全与并发

- [ ] 一个 Engine 可多线程并发 `recognize()`:每轮状态只走
  参数/返回值。两个前提:taxonomy 不得并发修改(`register()`
  与识别并发不支持,换 taxonomy 就新建 Engine 再原子切换
  引用),且 `chat_fn` 本身线程安全(内置规则/LLM 后端是;
  包了非线程安全客户端的由你负责,加锁或连接池)。
- [ ] 同会话串行(§2.3):框架线程安全不解决同会话 state
  竞态,那是会话层的锁。
- [ ] 异步宿主用 `recognize_async`:同步 `chat_fn` 会自动
  `asyncio.to_thread` 卸载;只有 `async_chat` 的识别器不能
  服务同步 `recognize()`(降级为规则候选,不崩,但等于没接
  LLM——装配时对齐两边)。

### 6.6 taxonomy 版本管理

- [ ] `intents.json` 进版本管理,`name`/`version` 字段随
  变更递增;标注集与 taxonomy 同仓同版本,评估报告能对应
  到具体版本。跨进程场景用 `GET /intents` / `list_intents`
  在启动时校验调用方映射表与服务端 taxonomy 一致。
- [ ] 意图改名/删意图是 breaking change:映射表、标注集、
  存量 state 里的 `active_intent` 都指向旧名。存量 state
  遇到已删意图会被复查挡下、流程重启,不会误执行;但用户
  体验是"聊一半重来",大改挑低峰并预期这批会话重置。
- [ ] 工具清单变更走 `sync_tools` 增量同步 + 门禁,不要手改
  生成素材;门禁未过(退出码 2)时弱意图已被标记/禁用,
  看 report 再决定是否上线,不要无视。
- [ ] 上线流程:改 taxonomy → 跑评估(与上一版本对比
  accuracy/action 分布/高风险漏确认)→ 灰度(新旧 Engine
  并存按流量切)→ 全量。回滚 = 切回旧 Engine + 旧
  taxonomy;state 格式 v1 不随 taxonomy 变,回滚不丢会话
  (意图名对不上的除外,同上)。

### 6.7 上线前最后检查

- [ ] 高风险意图清单逐个验:置信度再高也是 confirm,复合
  队列里单独确认,queue_fill 补齐后仍确认。
- [ ] unknown 样本验:超出范围的话术得到 `intent: null` +
  fallback/human,而不是硬套一个意图执行。
- [ ] 复合请求验:多请求逐项执行、clarify 处停下、fallback
  项向用户交代、整句取消干净。
- [ ] state 篡改验:改一字节 `next_state` 传回,应被整包
  丢弃(trace 有说明),不执行、不报错。
- [ ] 后端故障验:断开 LLM(错 key/停服务),本轮降级为
  规则候选且 trace 可见,服务不崩。
- [ ] 幂等验:同一 execute 重放两次,工具只真正执行一次。

## 相关文档

- [README](../README.md) — 契约、意图定义格式、后端与评估细节
- [API.md](API.md) — 接口文档:签名与字段契约以它为准
- [PIPELINE.md](PIPELINE.md) — 六步级联定稿、插件契约与实测
- [DESIGN.md](DESIGN.md) — 设计文档与 ADR
- [FEATURES.md](FEATURES.md) — 按能力逐项的特性说明
- [USAGE.md](USAGE.md) — 使用流程图(离线→装配→运行时→闭环)
- [mcp-adapter.md](mcp-adapter.md) — MCP stdio 适配器专篇
- [MULTI-INTENT.md](MULTI-INTENT.md) — 多意图拆分、队列与残余探针
- [SLOT-NORMALIZATION.md](SLOT-NORMALIZATION.md) — 槽位类型与规范化
- [VALIDATION-8-SCENARIOS.md](VALIDATION-8-SCENARIOS.md) —
  八场景验证与诚实边界
