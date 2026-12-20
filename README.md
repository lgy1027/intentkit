# intentkit

[English](https://github.com/lgy1027/intentkit/blob/main/README.en.md) · [设计文档](https://github.com/lgy1027/intentkit/blob/main/docs/DESIGN.md) · [新特性](https://github.com/lgy1027/intentkit/blob/main/docs/FEATURES.md) ·
[使用说明](https://github.com/lgy1027/intentkit/blob/main/docs/USAGE.md) · [对接说明](https://github.com/lgy1027/intentkit/blob/main/docs/INTEGRATION.md) ·
[八场景验证报告](https://github.com/lgy1027/intentkit/blob/main/docs/VALIDATION-8-SCENARIOS.md) ·
[Changelog](https://github.com/lgy1027/intentkit/blob/main/CHANGELOG.md) · MIT License

**通用意图识别框架:一句话进来,结构化决策出去——意图、槽位、
置信度、动作(execute / clarify / confirm / fallback / human)。**
服务通用 Agent、语音助手和各类垂域 Agent。
**框架通用,场景差异只落在配置和数据上,不落在代码上。**
核心零依赖,Python ≥ 3.10。

框架 = 契约 + 意图定义格式 + 评估闭环。分类器是可替换实现,不是本体。
意图定义在框架里,工具定义在外面,中间一层薄映射——意图是用户想干
什么,工具是系统怎么干,两者不是一一对应的。

![intentkit 架构](https://raw.githubusercontent.com/lgy1027/intentkit/main/docs/architecture.png)

整体架构核心未变(契约 + 意图定义 + 评估闭环、工具外置、框架
无状态)。当前为六步级联流水线:会话短路 → 精确规则 →
粗筛 Top-K(SetFit / embedding / BM25 / 决策模型可插拔)→
分层抽参 → LLM 只看 Top-K 兜底 → 状态机执行门,LLM 只兜底、
前置逐级缩小工具范围。SetFit 前置插件(ONNX)以产物包形式
随工具集发布,manifest 含 toolset_hash 绑定、hash 漂移自动
降 gray,router_mode off/shadow/active 三档(默认 shadow);
每轮 router_decision 日志回流,shadow 分歧样本标注后重训。
GLiNER 灰区消歧实测淘汰(CPU 延迟约 7s、增量内存约 734MB,
数量级超标),灰区走 Jev / LLM。设计理由与 ADR 见
[docs/DESIGN.md](https://github.com/lgy1027/intentkit/blob/main/docs/DESIGN.md),流水线定稿与实测见
[docs/PIPELINE.md](https://github.com/lgy1027/intentkit/blob/main/docs/PIPELINE.md)。

## 特性

- **契约先行**:输入话语 + 上下文状态,输出结构化决策;框架无状态,
  调用方存 `next_state`,可做库、做服务、嵌入任何 Agent;
- **级联流水线,LLM 只兜底**:会话短路 → 精确规则 → 粗筛
  Top-K → 分层抽参 → LLM 只看 Top-K 兜底 → 执行门;
  SetFit(ONNX,增量内存约 121MB)/ embedding / BM25 /
  决策模型为 Step 2 可插拔插件,三态结论归插件、阈值自带,
  引擎只许单向降级;任意聊天模型包一层 `chat_fn`,
  框架不 import 任何模型 SDK;
- **多轮上下文**:补槽、改口继承、同类实体纠正、指代、取消优先、话题切换、
  确认拒绝,状态可 HMAC 签名防伪造;
- **多意图**:复合请求拆分 + 队列,残余扫描探针保证无连接词
  复合句的第二个请求不被静默丢弃;
- **安全默认**:高风险意图一律 confirm;槽位 grounding 防 LLM
  幻觉;prompt 注入隔离;正则 ReDoS 加载期防护;
- **换工具不失效**:工具清单导入器 + LLM 自动 enrichment +
  分级门禁,新工具集零人工补数据即可上线;
- **评估与回流闭环**:JSONL 标注集评估、置信度校准、线上日志
  → 疑似错误 → 标注 → 回灌示例;
- **离线体检与排查**:`intentkit lint` 查工具描述撞车、缺描述/示例、
  规则正则串扰;`result.explain()` 四行看清一句话为什么这么分流;
  `intentkit report` 把 shadow 回流日志算成切流判定
  (PASS / FAIL / 数据不足);都是离线/纯格式化,零运行时开销;
- **大 taxonomy 瘦身**:意图分组两级路由,prompt token 约 -45%;
- **多租户与热更新**:namespace 硬隔离 + `allowed_intents`
  白名单裁剪;注册表是不可变快照,`reload` 旁路构建校验后
  原子替换(在飞请求不撕裂、读无锁),保留最近 5 个快照可
  `rollback`;enrich 产物按工具 schema 哈希增量复用,
  门禁不过旧快照继续服务。

## 契约

输入:用户话语 + 上下文状态(+ 可选历史)。输出结构化决策:

```json
{
  "intent": "play_music",
  "confidence": 0.93,
  "action": "clarify",
  "slots": {},
  "slots_raw": {},
  "missing_slots": ["song"],
  "clarify_question": "想听什么歌?",
  "candidates": [{"intent": "play_music", "confidence": 0.93, "source": "llm"}],
  "next_state": {"v": 1,
                 "context": {"active_intent": "play_music", "slots": {},
                             "awaiting_slot": "song", "attempts": 0}},
  "trace": [{"stage": "rule", "latency_ms": 0.03}]
}
```

- `intent: null` = unknown/超出范围,不是错误;
- `action`:execute / clarify / confirm / fallback / human;
- 框架无状态:调用方把 `next_state` 存下来,下一轮原样传回。
- `next_state` 带信封 `{"v": 1, "ns": ..., "schema_hash": ...,
  "exp": ..., "nonce": ..., "context": {...}, "queue": {...}?}`
  (空状态是 `{}`),调用方当不透明值存取。验签失败/跨 namespace
  严格拒绝,过期/结构漂移平滑重置,高危确认防重放。

**state 安全**:state 要经过不可信通道时(HTTP 请求体、MCP 工具参数、
前端回传),必须给 Engine 传 `state_secret`(或给 wsgi/mcp 适配器设
环境变量 `INTENTKIT_STATE_SECRET`),`next_state` 会带 HMAC 签名,
伪造/篡改的 state 会被整包丢弃。生产部署只要 state 出服务端就必须设。
不设 secret 时默认调用方在服务端保管 state(库内嵌场景);即便如此,
`pending_confirm` 执行前也会复查意图在册、必填槽齐全、槽值合法。
空字符串密钥会直接报错、占位符密钥(如 `secret`/`changeme`)会
强警告——它们等于没签名。wsgi/mcp 适配器在没拿到密钥时会发出
`UserWarning`,不要忽略。

> ⚠️ **多副本部署必读**:高风险确认的防重放默认是进程内
> `InMemoryReplayGuard`(内存 LRU)。**多进程/多副本部署时每个
> 副本各记各的,同一份确认 state 打到不同副本可重放执行。**
> 生产多副本必须注入共享存储实现(如 Redis `SET NX` + 过期):
> `Engine(..., replay_guard=MyRedisGuard())`,接口只需
> `consume(nonce, ttl) -> bool`。单进程可直接用默认实现。

## 快速开始

```bash
# PyPI 发行包名为 pyintentkit(import 名仍为 intentkit;
# PyPI 上的 intentkit 是另一个项目,见 docs/PACKAGE-NAME.md):
pip install pyintentkit
# 或克隆后从源码: pip install .
```

最小示例(规则后端,零依赖直接跑;接 LLM 见下):

```python
from intentkit import Engine, Taxonomy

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
engine = Engine(taxonomy)

r = engine.recognize("我想听歌")
# play_music / clarify / "想听什么歌?"
r = engine.recognize("晴天", state=r.next_state)
# play_music / execute / {"song": "晴天"}
r = engine.recognize("我要退款，订单AB123456")
# apply_refund / confirm(高风险一律确认) / {"order_id": "AB123456"}
```

注册工具、白名单、高风险确认、热更新与回滚串联(15 行内):

```python
from intentkit import Engine, Taxonomy
engine = Engine(Taxonomy())
engine.register_tools([
 {"name": "apply_refund", "description": "申请退款", "inputSchema": {"type": "object", "required": ["order_id"], "properties": {"order_id": {"type": "string", "description": "订单号"}}}},
 {"name": "query_weather", "description": "查询天气", "inputSchema": {"type": "object", "properties": {}}}])
tax = Taxonomy.from_dict(engine.taxonomy.to_dict())
refund = tax.get("apply_refund"); refund.risk = "high"
refund.examples, refund.keywords = ["我要退款"], ["退款"]
refund.slots[0].pattern = r"(AB\d+)"
tax.get("query_weather").examples = ["查天气"]
engine.reload(taxonomy=tax)                # 原子热更新
r = engine.recognize("我要退款，订单AB123456", allowed_intents=["apply_refund"])
engine.reload(feedback_examples={"apply_refund": ["退钱吧"]})
engine.rollback()                          # 回到上一快照
```

接 LLM 主后端只需传 `recognizer=LLMRecognizer(chat_fn)`,
`chat_fn` 是 `(system_prompt, user_prompt) -> str`。完整演示与评估:

```bash
PYTHONPATH=src python3 examples/basic.py
PYTHONPATH=src python3 examples/voice-assistant/run_eval.py
PYTHONPATH=src python3 examples/general-agent/run_eval.py
PYTHONPATH=src python3 examples/vertical-service/run_eval.py
PYTHONPATH=src python3 -m unittest discover -s tests
```

接 LLM 只需环境变量(OpenAI 兼容端点,标准库发请求,零依赖):

```bash
export INTENTKIT_LLM_BASE_URL=https://api.deepseek.com/v1
export INTENTKIT_LLM_MODEL=deepseek-flash
export INTENTKIT_LLM_API_KEY=...        # 你的 key,只走环境变量
export INTENTKIT_STATE_SECRET=$(python3 -c "import secrets;print(secrets.token_hex(32))")
```

```python
import json, os, urllib.request
from intentkit import Engine, LLMRecognizer, Taxonomy

def chat_fn(system, user):
    req = urllib.request.Request(
        os.environ["INTENTKIT_LLM_BASE_URL"].rstrip("/") + "/chat/completions",
        data=json.dumps({"model": os.environ["INTENTKIT_LLM_MODEL"],
                         "temperature": 0,
                         "messages": [{"role": "system", "content": system},
                                      {"role": "user", "content": user}]}).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + os.environ["INTENTKIT_LLM_API_KEY"]})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)["choices"][0]["message"]["content"]

taxonomy = Taxonomy.load("examples/voice-assistant/intents.json")
engine = Engine(taxonomy, recognizer=LLMRecognizer(chat_fn),
                state_secret=os.environ["INTENTKIT_STATE_SECRET"])

result = engine.recognize("我想听歌", state={})
# action=clarify, clarify_question="想听什么歌?"
result = engine.recognize("晴天", state=result.next_state)
# intent=play_music, slots={"song": "晴天"}, action=execute
```

`chat_fn` 是 `(system_prompt, user_prompt) -> str`,任意聊天模型包一层
函数即可,框架不 import 任何模型 SDK。不传 recognizer 则规则后端
单独运行(零成本、零依赖,覆盖确定性指令)。

**线程安全**:一个 Engine 可被多线程并发 `recognize()`——每轮状态
只走参数/返回值,trace 随 StageResult 传递,不用共享可变属性。前提:
taxonomy 不得并发修改(`register()` 与识别并发不支持,换 taxonomy
就新建 Engine),且 recognizer/`chat_fn` 本身线程安全(内置规则与
LLM 后端是;包了非线程安全客户端的 `chat_fn` 由调用方负责)。

## 意图定义:一个文件一个场景

```json
{
  "name": "voice-assistant",
  "version": "1",
  "intents": [{
    "name": "play_music",
    "description": "播放指定的歌曲或歌手,不含暂停、切歌",
    "examples": ["我想听歌", "放一首晴天"],
    "keywords": ["听歌", "放歌"],
    "slots": [{"name": "song", "required": true, "free_text": true,
               "prompt": "想听什么歌?"}],
    "risk": "low",
    "tool": "music.play"
  }]
}
```

换场景 = 换文件。`tool` 只是指向外部工具名的引用,工具定义和
意图→工具映射都在调用方。设计规则:意图互斥、粒度等于可路由的
动作、永远有 unknown、描述写清边界。格式只有一种:
`{"name", "version", "intents"}`(name/version 可省);纯列表、
未知顶层键、意图/槽位对象里的未知字段都是加载错误,配置笔误
不静默吞掉。可选 `display_name` 是给用户看的名称,澄清/确认话术优先
用它,缺省回退意图名——内部名(如 `apply_refund`)不该出现在话术里。

**槽位类型与规范化**:槽位可声明 `type`(string 默认 / number /
integer / money / date / time / datetime / enum / boolean)。
只有声明了 type 的槽位会被规范化成工具可直接用的值:三百块→300、
3.5万→35000、明天→ISO 日期、下午三点→"15:00"、明天下午三点→
"2026-12-14T15:00"(纯日期输入保留日期粒度,不发明时间)。
`result.slots` 给规范化值,`result.slots_raw` 给原话片段(只收录
被规范化改变的槽位);规范化失败保留原值并写 trace,不丢槽。
相对日期的参考时间用 `Engine(now_fn=...)` 注入(默认本地当前
时间),评估时固定它保证可复现。typed 槽位无 pattern 时自动获得
类型抽取器(pattern 优先);LLM 后端对 typed 槽位返回
`{"raw": 原话片段, "value": 规范化值}`,引擎校验 raw 逐字出现并
用自己的解析器重新规范化,不信任模型算术。导入器从 JSON Schema
的 type/format 推断槽位类型。诊断与设计细节见
[docs/SLOT-NORMALIZATION.md](https://github.com/lgy1027/intentkit/blob/main/docs/SLOT-NORMALIZATION.md)。

## 识别流程(四步,固定顺序)

1. **上下文检查**(不调模型):待确认回复("确认下单"/"订吧"/"太贵了
   不订了")、待填槽位("想听歌"→"晴天"是歌名;混合槽"客厅26度"/
   "成都希尔顿，明天入住" typed+自由文本一次补齐)、取消优先于
   自由文本填槽("不用了，已经交了"取消,不吞成槽值;歌名《算了》
   仍是值)、改口继承("改成24度"继承上一意图+槽位只改变更槽,
   高风险重新确认)、指代("就订第一家"/"第二个"接歧义追问)、
   话题切换挂起原流程("先查天气"后"好，提醒定明天9点"可恢复);
   话题切换探针默认只用规则,不唤醒主后端(等槽位不该每轮花一次
   模型调用),`probe_with_backend=True` 可开启;
2. **规则快通道**:精确示例/正则/多关键词无歧义命中,直接定;
3. **主后端**:默认 LLM 结构化输出,一次调用返回意图排名 + 槽位;
4. **决策策略**:置信度 + margin + 槽位完整性 + 风险 → action。
   **高风险意图默认一律 confirm**,置信度再高也不直接 execute
   (置信度量的是"听懂没有",不是"能不能动手");补槽完成、复合
   队列、残余探针、改口各路径统一走
   `DecisionPolicy.needs_confirm()`。预授权部署可关:
   `DecisionPolicy(high_risk_always_confirm=False)` 回到旧的
   `high_risk_threshold` 置信度线。

后端选型:规则(确定性指令)/ LLM(默认,冷启动零数据)/ embedding、
决策模型、微调小分类器(可选插件,见下)。级联是可选组合,不是默认。

**两级路由(大 taxonomy 的 prompt 瘦身)**:40 个意图时,扁平意图
清单占每次 LLM 调用的大头(验证规模约 4000-6000 prompt token)。
`LLMRecognizer` 默认 `routing="auto"`:taxonomy ≥16 个意图时先用
一份瘦身的分组名单选组,再只带组内意图的完整描述/示例/槽位选
意图;分组来自意图的 `group` 字段(工具导入器透传工具清单的
`group`/`category`),没写的意图按名称/描述/关键词/示例确定性
自动聚类(`resolve_groups`,近义意图同组,第二级能看到边界对照)。
路由器拿不准时并上第二组;路由器判 unknown/低置信、或第二级
top 为 unknown/低置信,一律回退全量清单 prompt——路由只可能在
难例上多花一次调用,不会静默把答案窄掉。对话上下文指向的意图
(改口/指代)永远进第二级子集。小 taxonomy(<16,含三个 10 意图
参照场景)不路由,走原扁平路径;`routing="off"` 全关,
`routing="two_stage"` 强制开。契约不变,路由决策写进 trace。
规则档可 opt-in `RuleRecognizer(group_narrowing=True)` 按组缩小
全量打分范围(精确/正则命中永不窄掉),默认关。

**置信度校准**:各后端分数不是同一个量(规则分、余弦、LLM 自报),
原始分数不能直接当概率用。`intentkit.tools.calibration` 提供 Platt 校准:
`fit_calibrator(engine, dataset)` 在标注集上拟合,拟合结果传给
`Engine(calibrator=...)` 后,策略层看到的是校准后置信度;
`calibration_report` 给出校准前后 ECE(含 split-half holdout)。
没传 calibrator 时不做校准。注意:小标注集上拟合的校准
只是机制验证,真实校准要靠线上日志。校准有选择偏差:只拟合后端
真正给出预测的样本(上下文硬编码分数、规则快通道命中在有主后端
时都排除),`calibration_report` 的 `coverage`/`warnings` 会把
收了多少、丢了多少写明。拟合出的校准器只作用于拟合来源的候选,
不会扭曲其他阶段的分数;斜率约束 a>=0,反相关数据拟合为常数
概率而不是翻转语义。

## 异步 API

接入 FastAPI / LangGraph 等事件循环宿主时用 `recognize_async`,
契约与同步版完全一致(state 签名、槽位规范化、策略、trace 同一份
共享实现),只有第 3 步主后端调用是真异步——模型调用约 1 秒,
不堵事件循环:

```python
from intentkit import Engine, LLMRecognizer

async def chat_fn(system, user): ...        # 任意异步聊天客户端
engine = Engine(taxonomy,
                recognizer=LLMRecognizer(async_chat=chat_fn),
                backend_timeout=3.0)        # 可选:后端默认超时(秒)

result = await engine.recognize_async("我想听歌", state={})
result = await engine.recognize_async("晴天", state=result.next_state,
                                      timeout=5.0)  # 单次覆盖
```

- 同步 `chat_fn` 也能在异步路径用:自动 `asyncio.to_thread` 卸载,
  不堵循环;反过来只有 `async_chat` 的识别器不能服务同步
  `recognize()`(引擎会降级为规则候选,不崩)。自定义后端实现
  `recognize_async()` 即可被直接 await,只实现同步 `recognize()`
  的后端会被卸载到线程。
- **超时语义**:`timeout` 约束每次主后端调用(单次参数 >
  `Engine(backend_timeout=...)` 默认;`timeout<=0` 关闭)。超时不抛
  异常给调用方:本轮降级为规则候选结果,trace 记录
  `backend timeout ...; using fast-path candidates`。同步版没有超时
  (同步调用无法抢占,要在 `chat_fn`/客户端层设)。
- **取消语义**:`CancelledError` 一律向上传播,不吞成降级结果。
  被超时/取消的同步 `chat_fn` 线程会跑完才结束,只是结果被丢弃。
- 规则快通道与上下文检查在异步路径仍是同步执行(毫秒级);
  `probe_with_backend=True` 时话题切换探针同样走异步后端。

## 多意图复合请求

一句话多个请求("查一下上海天气,顺便播报新闻")走**拆分 + 队列**:
按连接词拆段,每段走现有单意图识别,结果排队列。设计与调研见
[docs/MULTI-INTENT.md](https://github.com/lgy1027/intentkit/blob/main/docs/MULTI-INTENT.md)。

```python
result = engine.recognize("查一下我的订单AB123456,顺便申请退货AB123456")
# result.intent == "query_order"            (第一个子意图)
# result.intents == [SubIntentResult(query_order, execute, ...),
#                    SubIntentResult(apply_refund, confirm, ...)]
# result.action == confirm, clarify_question 只问退款那件
result = engine.recognize("确认", state=result.next_state)  # 高风险队列推进（裸「好」不确认）
```

- `result.intents` 是子结果列表(单意图时只有一个元素,行为不变),
  每项有稳定 `id`(幂等键)、原文片段、intent/action/slots。
  调用方按顺序执行 `execute` 项,遇到第一个 `clarify`/`confirm`
  停下问用户(队列状态在 `next_state` 里,签名整体覆盖),
  `fallback` 项是明示的未办成项(`metadata["unfulfilled"]`),
  不静默丢弃。`Dispatcher.dispatch_all(result)` 按此顺序分发。
- 拆分防过度:强连接词(顺便/另外/还有/然后/；)允许一段识别失败
  并明示未办成;弱连接词(再/逗号+动词)要求每段都识别出意图,
  否则回退单意图。"查一下天气和新闻"不拆(并列宾语)。
  条件依赖("如果不下雨就订票")不拆,规划归 Agent。
- 槽位依赖("订最便宜的那班")标 `depends_on` + `pending_slots`,
  框架只标记排队;Agent 执行完前置项后用
  `metadata={"queue_fill": {子意图id: {槽位: 值}}}` 注入结果,
  或让用户在追问时回答。
- 高风险子意图**单独确认**(复合队列里一律 confirm,不打包);
  确认拒绝只取消它自己;整句取消("算了")取消整个队列;
  话题切换放弃队列并在 metadata 明示 `dropped_queue`。
- **残余扫描探针**(默认开):无连接词复合句("查订单AB123456
  把这单退了")不进拆分器,第二个请求曾被规则快通道静默丢弃。
  单意图命中将 execute(或歧义 clarify)时,扫描未被主意图匹配/
  槽位覆盖的残余文本,发现另一意图的强信号(示例/动词关键词/
  pattern/把字句动词词干)就提议拆分并逐段识别校验(有 LLM
  后端时逐段走后端);校验失败的强信号降级为明示的
  clarify/confirm 队列项("你是不是还想申请退款?"),绝不静默
  execute。防误拆:并列宾语、否定、槽位值内关键词、修饰语
  ("退款的订单")、主谓宾语("看看退款政策")、叙述句
  ("投诉配送员态度不好")都不拆;三场景单意图集误拆率 0。
  `Engine(residual_probe=False)` 或
  `recognize(residual_probe=False)` 可关(严格单意图部署)。
  探针命中信息在 `metadata["residual_probe"]` 与 trace 里。
- 同步/异步 API 一致;`Engine(multi_intent=False)` 或
  `recognize(multi_intent=False)` 可关。

## 评估

标注集 JSONL,多轮样本带 `state`,unknown 标 `intent: null`:

```json
{"text": "晴天", "intent": "play_music", "slots": {"song": "晴天"},
 "state": {"v": 1, "context": {"active_intent": "play_music",
                               "awaiting_slot": "song"}}}
```

```python
from intentkit.tools import evaluate, load_dataset
report = evaluate(engine, load_dataset("dataset.jsonl"))
print(report.summary())   # 准确率/每意图 P/R/混淆对/槽位/action 分布/延迟
```

LLM 后端评估可用并发版 `evaluate_async(engine, dataset,
concurrency=4)`(信号量限并发,默认 4 是对 API 限流的保守值;
结果按数据集顺序聚合,延迟在拿到信号量后计时,不含排队)。
`examples/run_eval_llm.py --concurrency N` 即走此路径并报告墙钟
耗时与逐调用耗时之和的对比。

每意图指标包含 predicted-only 意图(幻觉到 unknown 样本上的意图
precision=0 可见,不藏);槽位同时报 `slot_recall` 与
`slot_precision`/`slot_f1`,多报槽位会扣分,槽位值
类型严格比较(1 != "1")。注意 slot_precision 假设 gold 槽位标注
穷举,只标一部分时正确多抽的槽位也会扣分,要和 recall 一起读。
gold 意图误写成字符串 `"unknown"` 会被归一为 null 并在
`report.warnings` 提示。

## 工具导入器

通用 Agent 里意图≈工具时,不要手维护两份清单:
`import_tools(tools)` 把外部工具注册表(MCP 风格 `inputSchema` 与
OpenAI function 风格都吃)转成意图定义草稿——工具名→意图名、
描述→意图描述、必填参数→槽位、`tool` 字段引用原工具名——再人工补
示例/关键词/风险。畸形 schema 不静默丢弃:`required` 里不在
`properties` 的参数仍生成必填槽位,布尔/非对象 schema 容错处理,
所有修复记录在 `spec.metadata[META_IMPORT_WARNINGS]`;工具名归一化
碰撞或归一化为保留名 `unknown`/空时报错并指出原始工具名。完整流程见
[examples/general-agent](https://github.com/lgy1027/intentkit/blob/main/examples/general-agent/README.md)
的 `generate_intents.py`。工具定义始终留在外面。

## 换工具 / 加工具:自动 enrichment

换工具时失效的只有一层,分清三层就不慌:

1. **框架语言规则不失效**:连接词拆分、否定、取消/确认、槽位
   规范化、残余探针跟工具无关(但绑定中文);
2. **taxonomy 数据需重生成**:每意图的示例/关键词/槽位正则 是
   工具专属的。`import_tools` 只生成骨架(名/描述/槽位),没有
   示例和关键词时规则快通道什么都认不出,全部落到 LLM;
3. **LLM 后端即时可用**:只看意图描述,换工具立刻能识别,代价是
   每条约 1 秒级延迟和 token 成本。

`enrich.py` 把第 2 层自动化:LLM 从意图描述生成示例(默认 10 条:
短说法/口语长说法/带槽位值/错别字变体/疑问催促式配比)/关键词
(动词短语 + 核心名词词根)/结构化槽位正则,并为近义意图对生成
区分边界写入描述(`【边界】与X的区别:...`,LLM 后端与下一轮
enrich 都能看到),生成结果过交叉校验(与其它意图示例重复或
高度重叠的示例、其它意图的强信号关键词、非法/过拟合/匹配一切
的正则一律丢弃并记录),再过**分级门禁**:每条生成示例留一交叉
验证,分清两种失败——弱覆盖(漏检,无害,流量落到 LLM)与串扰
(被识别成别的意图,危险)。显式字段 `rule_fast_path` 分四级:
`True`(full,通过率 ≥0.8 或串扰率 ≤1/6)/`"guarded"`(有串扰
但能泛化:只认强证据,分数封顶 0.89 低于快通道接受线,必经
LLM 复核;孤立 2 字词根对高风险意图只作提示)/`"exact"`(串扰
且零泛化:只保留剪枝后的精确示例子集与正则)/`False`(off,
只走 LLM;残余探针仍能检出它作第二请求)。旧 JSON 的布尔值
照常加载。示例覆盖不足时还会从示例里挖掘高频子串补关键词
(如"发票""库存"),挖掘结果在报告里明示。已有人工 enrichment
的意图默认不覆盖(`only_missing=True`)。并行分块 enrich 后用
`grade_rule_fast_path(taxonomy)` 对合并结果全量重分级。

```python
from intentkit import import_tools
from intentkit.tools import enrich_taxonomy, sync_tools

# 全新工具集:导入骨架 -> 自动补全 -> 门禁 -> 上线
taxonomy = import_tools(new_tools)
report = enrich_taxonomy(taxonomy, chat_fn)   # 同 LLMRecognizer 的 chat_fn
print(report.summary())                        # 每意图通过率/丢弃/warning
assert report.gate_passed
taxonomy.save_json("intents.json")

# 增量:加/删工具,只 enrich 新意图,老意图人工素材不动,
# 删掉的工具对应意图一并清理;无 chat_fn 时结构照常同步并 warning
report = sync_tools(taxonomy, new_tools, chat_fn)
```

异步版 `enrich_taxonomy_async` / `sync_tools_async` 约定与
`LLMRecognizer` 一致(`async_chat` 直接 await,同步 `chat_fn`
自动丢线程池)。CLI 走 OpenAI 兼容端点环境变量(同 MCP 适配器):

```bash
INTENTKIT_LLM_BASE_URL=... INTENTKIT_LLM_MODEL=... INTENTKIT_LLM_API_KEY=... \
PYTHONPATH=src python3 -m intentkit.tools.enrich --tools tools.json \
    --taxonomy intents.json --out intents.json --sync
# 退出码 0=门禁通过,2=门禁未过(文件照写,弱意图已标记/禁用),1=错误
```

注意门禁验的是"生成素材自洽且不串扰",不是真实用户说法覆盖率;
真实日志回流后仍要用标注集评估校准,见「日志回流闭环」节。

## 日志回流闭环

合成标注集只能当回归基线;真实说法覆盖率靠线上日志回流补。
闭环五步:记录 → 筛疑似错误 → 人工标注 → 合并评估集 → 回灌
enrich 示例 → 再评估。

```python
from intentkit import Engine, Outcome
from intentkit.tools import JsonlLogSink

# 1. 记录(默认关,零开销;开启即留存用户原文,先定留存策略)
engine = Engine(taxonomy, recognizer=..., log_sink=JsonlLogSink("logs.jsonl"),
                mask_fn=lambda s: re.sub(r"\d", "*", s))  # 可选脱敏
result = engine.recognize(text, state=state,
                          metadata={"session_id": session_id})
# 调用方回传结果:取消/拒绝确认/话题切换只有对话循环层看得见,
# 框架不猜,由调用方或适配器上报
engine.report_outcome(Outcome.USER_CORRECTED, turn_id=result.turn_id,
                      correct_intent="play_music")
```

每条识别日志含时间、原文、传入 state 摘要与脱敏后的 state
(供离线重放;state 签名 `_sig` 永不入日志)、结果
(intent/action/slots/confidence/candidates/子意图队列)、后端
来源、trace、延迟。核心只定义 `log_sink` 回调协议,不绑文件
IO;`JsonlLogSink` 是现成的 JSONL 文件实现,sink 抛错不会打断
识别。`mask_fn` 对原文与槽位字符串打码,掩码函数自身抛错时
该字段记 `[mask-error]`,不裸奔。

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

注意:合并后 accuracy 先降是正常的——新增样本正是昨天的错误;
价值在于它们从此可见地回归,而不是静默复发。未人工确认的
预填行不会进 enrich 候选(拿模型自己的猜测当示例教不了它)。

### 链路追踪查看器

回流日志不用对着 JSONL 肉眼排障:[tools/trace_viewer.html](https://github.com/lgy1027/intentkit/blob/main/tools/trace_viewer.html)
是零依赖单文件页面,浏览器直接打开,把 `JsonlLogSink` /
`AsyncJsonlLogSink` 写出的 JSONL 拖进去(或粘贴)即可本地渲染,
不上传、不联网、不进默认包依赖。识别(`recognition`)、粗筛
(`router_decision`)、反馈(`feedback`)三种记录混排在一个文件里
也能看。

左侧列表可按文本/意图/id/session 搜索,按记录类型与状态
(action / decision / outcome)过滤,按时间或耗时排序,每页
100 条;顶部有条数与平均/P95 耗时。点开一条,右侧详情依次是:
决策摘要(意图/动作/槽位,或粗筛结论/hash 是否漂移)、六步
链路瀑布(每步 trace 的耗时条,慢步橙色,未命中的步灰显)、
候选排名与阈值分差(Top1/Top2/margin;粗筛记录对照默认标定
阈值 direct ≥ 0.25、margin ≥ 0.05、gray ≥ 0.10 给参考线,
实际阈值以产物包 manifest 为准)、`none_of_above` 扩容对比
(扩容尾巴候选、未扩容原因、二次仍 none)、同类实体纠正
`slot_overwritten` 高亮,以及可折叠复制的 Raw JSON。
页面内置一份示例数据,没日志时先点「载入示例数据」看效果。

## 八场景验证(真实规模)

为验证"换工具不失效",做了八个真实形态场景的端到端验证:电商客服、
企业办公、智能家居/车载、金融理财、通用助理、医疗健康、出行旅行、
开发者运维,每场景 39–43 个工具(共 328 个),零人工 enrichment,
测试说法与 enrich 生成示例独立编写(口语/省略/错别字),2142 条单轮
+ 320 条多轮剧本。完整报告:[docs/VALIDATION-8-SCENARIOS.md](https://github.com/lgy1027/intentkit/blob/main/docs/VALIDATION-8-SCENARIOS.md)。

| 指标 | 结果 |
|---|---|
| 单轮准确率(规则+LLM) | 0.957–0.992(八场景) |
| 单轮准确率(enrich 后纯规则) | 0.385–0.498,合计 0.515 |
| 多轮剧本整段通过(LLM) | 236/320 = 73.8%(gold 口径修正+多轮修复后;修复前 65/320) |
| 高风险漏确认 | 0(三档均为 0) |
| 两级路由 prompt token | -45.1%,准确率差 ≤0.004 |
| 日志回流样本内修复率 | 0.77–0.94 |

出处:deepseek-flash,temperature 0,2026-12-13 建集、
2026-12-14 修复复测;2142 条单轮 + 320 条多轮,均为独立编写的
合成说法(非真实用户日志),同源合成集只作回归基线,不代表
生产准确率。

诚实边界,写在前面:

- **规则档在 40 工具规模下不是主力**:近义意图密集时生成示例
  覆盖不了口语长尾,规则快通道的定位是高频意图的成本/延迟优化,
  主力是 LLM 后端;
- 测试集为独立编写的合成说法,不是真实用户日志;真实覆盖率要靠
  日志回流闭环在生产中迭代;
- 内置语言规则与规范化当前针对中文(zh-CN)优化;英文/多语场景
  请直接依赖 Embedding / SetFit / LLM 级联阶段,规则快通道不保证
  覆盖;
- 多轮整段通过率 73.8%,剩余失败以槽位对齐(必填口径/
  枚举归一)与指代宿主投影缺失为主,归因见
  [docs/MULTI-TURN-ATTRIBUTION.md](https://github.com/lgy1027/intentkit/blob/main/docs/MULTI-TURN-ATTRIBUTION.md)。

## 公平基准:与原生 Function Calling 对比

"为什么不直接让主 Agent 用 Function Calling 选工具?"我们做了
同模型、同工具描述的公平对比(强提示 FC:高风险清单+确认规则
写进系统提示;八场景分层 256 条单轮,deepseek-flash)。
完整报告:[docs/BENCHMARK-FC.md](https://github.com/lgy1027/intentkit/blob/main/docs/BENCHMARK-FC.md)。

- **任务上限持平**:任务准确率三组同为 0.953——FC 先选前置
  只读查询、多走一轮也能办成,intentkit 不声称上限更高;
- **首步直达 +7pp**:第一步选对动作工具 0.949 vs FC 0.879,
  差在步数与可控性,不在最终能不能办成;
- **高风险拦截 76.6% → 92.2%,误执行 0**:FC 靠提示自觉确认
  (64 条高风险中 1 条被直接执行),intentkit 确认是协议层
  确定性门控;
- **两级路由省 token**:优化后复跑总 token/请求 2,383 vs
  FC 7,390,严格准确率 0.953 不降;
- **延迟账本(P95 优化后复跑)**:全量档 P50 1.67s /
  P95 **2.88s**(FC 2.94s,0.93 调用/请求);两级路由
  P50 2.77s / P95 **3.97s**(1.73 调用/请求)。延迟敏感选
  全量档,成本敏感选两级路由——明确取舍,不是免费午餐。
  尾延迟诊断与优化验收见
  [docs/P95-DIAGNOSIS.md](https://github.com/lgy1027/intentkit/blob/main/docs/P95-DIAGNOSIS.md)。

透明边界:intentkit prompt 带每意图至多 3 条 enrich 示例,
FC 组没有;合成说法、单模型单次运行,数字是量级参考。
出处:deepseek-flash,temperature 0,2026-12-14;八场景分层
256 条单轮(160 常规 / 64 高风险 / 32 unknown,固定种子
20261214);准确率/token 为并发 4 主跑口径,延迟为单并发
(concurrency=1)32 条/组顺序执行口径。

## 参照场景

通用性靠夹具验证,不靠假设。三个形态差异最大的场景,同一套核心
代码只换配置(规则后端,无外部模型;标注与定义同源,数字乐观,
只作回归基线):

| 场景 | 意图 | 标注 | unknown | accuracy | slot | action 分布 |
|---|---|---|---|---|---|---|
| [语音助手](https://github.com/lgy1027/intentkit/blob/main/examples/voice-assistant/README.md) | 10 | 124 | 14 | 0.952 | 0.880 | execute 91 / clarify 13 / fallback 20 |
| [通用 Agent](https://github.com/lgy1027/intentkit/blob/main/examples/general-agent/README.md) | 10 | 102 | 24 | 0.941 | 0.955 | clarify 54 / execute 16 / confirm 2 / fallback 30 |
| [垂域客服](https://github.com/lgy1027/intentkit/blob/main/examples/vertical-service/README.md) | 10 | 100 | 17 | 0.920 | 0.875 | execute 40 / clarify 29 / human 19 / confirm 8 / fallback 4 |

通用 Agent 的 clarify 占一半是真实信号:自由文本槽位规则抽不出来,
要靠 LLM 主后端。垂域 unknown 全部转人工,没有硬套意图。

每场景另有 26 条复合样本(`dataset_multi.jsonl`,含无连接词难例):
残余探针上线后三场景子意图召回 1.000(探针前 0.962)、
精确率 1.000、整句精确匹配 1.000、action 序列语音/通用 1.000
垂域 0.923(1 条队列槽位继承补齐后 execute 而 gold 标 clarify,
1 条 gold fallback 与垂域 human 策略的口径差)、
高风险漏确认 0;单意图 accuracy/unknown 不变,单意图集误拆 0。
同源合成集,只作回归基线。

## 可选插件与适配器(不进核心)

- `intentkit.recognizers.plugins`:EmbeddingRecognizer、
  DecisionModelRecognizer(Jev/Laya 式决策模型)、CascadeRecognizer。
- `intentkit.adapters`:Dispatcher(意图→handler)、LangGraph 形状的
  节点/路由(同步 `make_triage_node` / 异步
  `make_async_triage_node`)、WSGI HTTP 服务(WSGI 是同步协议,
  保持同步;异步宿主直接调 `recognize_async`)、MCP stdio server
  (对接 Hermes/OpenClaw 等 MCP 客户端,见
  [docs/mcp-adapter.md](https://github.com/lgy1027/intentkit/blob/main/docs/mcp-adapter.md))。
  都不 import 目标框架。

## 架构与模块职责

依赖方向单向:适配器 → Engine → 组件 → 契约;离线工具只依赖
运行时契约,运行时永不 import 工具。Engine 只做编排与输入输出
封印(1340 行拆到约 700 行),具体职责在组件里;同步/异步共用
同一份生成器编排(复合拆分/残余探针/队列推进只写一份,两个
driver 分别用同步/异步单意图管线满足 yield),不会双份漂移。

```
                    ┌──────────── adapters(可选)────────────┐
                    │ dispatch / langgraph / wsgi / mcp      │
                    └──────────────────┬─────────────────────┘
                                       ▼
  taxonomy ──► Engine(编排+封印,显式 kwargs 配置)
                 ├─ context.py    待填槽位/取消/切换/确认
                 ├─ queue.py      多意图队列推进/序列化
                 ├─ probe.py      残余探针决策(信号扫描在 multi.py)
                 ├─ snapshot.py   不可变快照/原子热更新/回滚
                 ├─ state.py      SessionState v1 + 信封/HMAC/ReplayGuard
                 ├─ slots.py      槽位抽取/校验/grounding
                 ├─ policy.py     决策策略(纯函数)
                 ├─ groups.py     路由分组(group 字段/自动聚类)
                 ├─ fast_path     FastPathRecognizer 协议
                 │                (默认 RuleRecognizer,可注入/可禁用)
                 ├─ recognizer    Recognizer 协议(默认 LLM,可替换)
                 └─ calibrator    Calibrator 协议(默认 Platt,可替换)

  intentkit.tools(离线,不进运行时 import):
                 enrich.py       换工具自动补全+自检门禁
                 feedback.py     日志→疑似错误→标注→合并→回灌
                 evaluate.py     JSONL 标注集评估(EngineLike 协议)
                 calibration.py  Platt 校准 + ECE
```

## 目录

```
src/intentkit/
  models.py       契约:IntentSpec/SlotSpec/Request/Result
                  (+ metadata 键常量;rule_fast_path 为显式字段,
                   写进 metadata 是加载错误)
  taxonomy.py     意图定义加载/校验/导入导出
  engine.py       编排+输入输出封印(组合下列组件)
  context.py      待填槽位/取消/切换/确认
  queue.py        多意图队列推进/序列化
  probe.py        残余探针决策逻辑
  snapshot.py     不可变快照/原子热更新/回滚
  state.py        SessionState 结构/版本 + 信封/签名/ReplayGuard
  policy.py       决策策略(纯函数)
  slots.py        槽位抽取/校验/grounding
  normalize.py    槽位类型规范化/抽取(中文数字/金额/日期时间)
  multi.py        复合请求拆分+残余信号扫描+段校验
  importer.py     工具清单→意图定义草稿(group/category 透传)
  groups.py       两级路由分组:显式 group + 确定性自动聚类
  recognizers/    base.py 协议 / rule.py / llm.py;plugins/(可选后端)
  feedback.py     日志回流契约:log_sink/Outcome/脱敏(默认关)
  tools/          离线工具:enrich / evaluate / calibration / feedback
  adapters/       可选适配
examples/         basic.py + 三个参照场景
tests/            387 个单元测试,零依赖
```

顶层 `import intentkit` 只导出运行时契约(Engine/Taxonomy/模型/
后端/policy/导入器/state),不加载离线工具——工具一律
`from intentkit.tools import ...`,CLI 只有
`python -m intentkit.tools.enrich`。没有兼容别名、没有
deprecated 名字:新项目,当前名字与格式就是唯一名字与格式。
快通道可注入自定义 `FastPathRecognizer` 或 `fast_path=None`
禁用;Engine 配置只有一条通道——显式关键字参数
(`Engine(taxonomy, recognizer=..., state_secret=..., ...)`),
未知参数直接 TypeError。

## 里程碑

- **v0.1**:契约 + 定义格式 + 规则/LLM 后端 + 上下文 + 策略,
  语音助手参照场景 + 第一组评估数字;
- **v0.2**:通用 Agent + 垂域参照场景、工具清单导入器、
  Platt 置信度校准、话题切换探针改规则默认;槽位规范化、
  异步 API、多意图拆分+队列、残余扫描探针、换工具自动
  enrichment、架构解耦重构;
- **v0.3.0(破坏性清理)**:删除全部向后兼容层——旧导入
  shim 与顶层 deprecated 名、兼容别名、state 扁平镜像与旧
  格式升级、metadata 迁移、EngineConfig 双通道、taxonomy
  旧形状、frozen 插件。当前格式为唯一格式;
- **日志回流**:log_sink 记录 + outcome 回传 + 疑似错误筛选/
  标注合并/enrich 回灌闭环(见「日志回流闭环」节);
- **v0.4.0(生产级边界层)**:Pending 四态裁决、队头独立
  门控、allowed_intents 白名单、state 信封(TTL/schema_hash/
  ReplayGuard)、namespace 硬隔离、原子热更新快照、枚举双语
  归一、必填分级、结果实体投影、P95 优化、公平 FC 基准;
- **v0.5.0(级联流水线)**:架构翻转为前置级联、LLM 只兜底,
  Step 2 粗筛可插拔,分层抽参,热更新版本 pin,参数来源
  与硬校验,clarify 直通填槽;
- **v0.6.0(当前,SetFit 前置路由)**:真 SetFit 实测
  top1 0.855 / direct 53.5%@精度 0.956,插件 + 产物包
  (toolset_hash 绑定、router_mode 三档、默认 shadow)+
  router_decision 日志回流;GLiNER 灰区实测淘汰,组合锁定
  SetFit 前置 + 灰区 Jev/LLM + 真实日志回流。469 测试;
- **后续**:真实流量 shadow 对比后切 active 并重标阈值,
  真实数据接入优先;PyPI 发布(发行包名 pyintentkit,
  见 docs/PACKAGE-NAME.md)。

## 文档索引

- [docs/DESIGN.md](https://github.com/lgy1027/intentkit/blob/main/docs/DESIGN.md) — 设计文档:定位、契约、定义格式、状态机、安全边界、ADR
- [docs/PIPELINE.md](https://github.com/lgy1027/intentkit/blob/main/docs/PIPELINE.md) — 六步级联流水线定稿、SetFit/GLiNER 实测与落地验收
- [docs/FEATURES.md](https://github.com/lgy1027/intentkit/blob/main/docs/FEATURES.md) — 新特性:双后端、两级路由、多轮、多意图、enrich、回流、校准、异步、适配器
- [docs/INTEGRATION.md](https://github.com/lgy1027/intentkit/blob/main/docs/INTEGRATION.md) — 对接说明:映射表、四种集成形态、Hermes/OpenClaw、生产清单
- [docs/DESIGN-v1.md](https://github.com/lgy1027/intentkit/blob/main/docs/DESIGN-v1.md) — 设计 v1:契约、定义格式、流程、里程碑
- [docs/USAGE.md](https://github.com/lgy1027/intentkit/blob/main/docs/USAGE.md) — 使用说明:安装、定义意图、装配、action 处理、换工具、评估回流、FAQ
- [docs/API.md](https://github.com/lgy1027/intentkit/blob/main/docs/API.md) — 接口文档:北向 API、配置参考、插件 SPI、产物包、日志格式、错误与降级
- [docs/VALIDATION-8-SCENARIOS.md](https://github.com/lgy1027/intentkit/blob/main/docs/VALIDATION-8-SCENARIOS.md) — 八场景验证与修复复测报告
- [docs/MULTI-TURN-ATTRIBUTION.md](https://github.com/lgy1027/intentkit/blob/main/docs/MULTI-TURN-ATTRIBUTION.md) — 多轮失败归因与 v0.4 基线
- [docs/BENCHMARK-FC.md](https://github.com/lgy1027/intentkit/blob/main/docs/BENCHMARK-FC.md) — 与原生 Function Calling 的公平基准
- [docs/P95-DIAGNOSIS.md](https://github.com/lgy1027/intentkit/blob/main/docs/P95-DIAGNOSIS.md) — 尾延迟诊断与优化验收
- [docs/PACKAGE-NAME.md](https://github.com/lgy1027/intentkit/blob/main/docs/PACKAGE-NAME.md) — PyPI 包名冲突记录
- [docs/MULTI-INTENT.md](https://github.com/lgy1027/intentkit/blob/main/docs/MULTI-INTENT.md) — 多意图调研、选型与残余探针
- [docs/SLOT-NORMALIZATION.md](https://github.com/lgy1027/intentkit/blob/main/docs/SLOT-NORMALIZATION.md) — 槽位类型与规范化诊断/设计
- [docs/mcp-adapter.md](https://github.com/lgy1027/intentkit/blob/main/docs/mcp-adapter.md) — MCP stdio 适配器(Hermes/OpenClaw 等)
- [docs/AUDIT-2026-12-13.md](https://github.com/lgy1027/intentkit/blob/main/docs/AUDIT-2026-12-13.md) — 安全审计报告(18 项,已全部修复)
- [docs/research-2026-12-13.md](https://github.com/lgy1027/intentkit/blob/main/docs/research-2026-12-13.md) — 业界意图识别调研(含 Jev/Laya)
- [CHANGELOG.md](https://github.com/lgy1027/intentkit/blob/main/CHANGELOG.md) · [CONTRIBUTING.md](https://github.com/lgy1027/intentkit/blob/main/CONTRIBUTING.md)

## License

[MIT](https://github.com/lgy1027/intentkit/blob/main/LICENSE) © 2026 Li (lgy1027)
