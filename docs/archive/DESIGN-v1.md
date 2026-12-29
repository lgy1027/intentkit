> **历史快照** · 本文记录当时的设计或实验。当前用法见 [项目首页](../../README.md) 和 [API](../API.md)。

# intentkit 设计 v1

> 历史记录：v1 设计稿，已被 DESIGN.md 取代，为当时快照，不随版本更新；现状见 [PIPELINE.md](../PIPELINE.md) 与 [API.md](../API.md)。


通用意图识别框架:服务通用 Agent、语音助手、垂域 Agent。
框架通用,场景差异只落在配置和数据上,不落在代码上。

## 0. 设计原则

1. **框架 = 契约 + 意图定义格式 + 评估闭环。** 分类器是可替换实现,
   不是本体,不为它堆功能。
2. **意图在里面,工具在外面。** 意图是用户想干什么,工具是系统怎么干;
   中间一层薄映射,工具定义永不进框架。
3. **无状态。** 框架不存会话,状态由调用方持久化、每轮传入传出。
   这样它能做库、做服务、嵌入任何 Agent。
4. **效果可测量。** 没有标注集和评估,就没有阈值、没有优化。
   置信度必须校准,不能跨后端直接比较。
5. **不做对话管理。** 流程编排、任务规划、多步工具调用是上层 Agent
   的事;框架只回答"这句话是什么意图、参数是什么、该不该执行"。

## 1. 架构

```
┌─────────────────────── 调用方(Agent / 语音助手 / 业务系统)──────────────────────┐
│  工具注册表        会话状态存储        意图→工具映射        工具执行 / 回复生成   │
└──────┬──────────────────┬────────────────────▲──────────────────────▲────────────┘
       │ 导入器(可选)      │ state              │ result               │
       ▼                  ▼                    │                      │
┌──────────────────────────── intentkit ───────┴──────────────────────┴────────────┐
│  意图定义(taxonomy 配置)                                                        │
│       │                                                                          │
│  Engine: 上下文检查 ─► 识别后端 ─► 槽位抽取/校验 ─► 决策策略 ─► RecognitionResult │
│              ▲              ▲                                                    │
│         待填槽位/取消    规则(快通道)+ 主后端(LLM 默认,可换)                    │
│                                                                                  │
│  评估:标注集 ─► 准确率/混淆对/兜底率 ─► 阈值校准(离线)                          │
└──────────────────────────────────────────────────────────────────────────────────┘
```

核心五件:契约、意图定义格式、上下文机制、决策策略、评估。
后端和适配器都是插件,不进核心。

## 2. 契约

### 输入

```json
{
  "text": "我想听歌",
  "state": {},
  "history": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
}
```

- `text` 必填;`state` 是上一轮返回的 `next_state`,原样传回;
- `history` 可选,给 LLM 后端做指代理解,默认只取最近几轮。

### 输出

```json
{
  "intent": "play_music",
  "confidence": 0.93,
  "action": "clarify",
  "slots": {},
  "missing_slots": ["song"],
  "clarify_question": "想听什么歌?",
  "candidates": [{"intent": "play_music", "confidence": 0.93, "source": "llm"}],
  "next_state": {"v": 1, "context": {"clarify_kind": "slot_fill", "active_intent": "play_music",
                 "slots": {}, "awaiting_slot": "song", "attempts": 0}},
  "trace": [{"stage": "llm", "latency_ms": 412}]
}
```

- `intent` 为 `null` 表示 unknown/超出范围,不是错误;
- `action` 五选一:`execute`(执行)/`clarify`(追问)/
  `confirm`(高风险确认)/`fallback`(兜底)/`human`(转人工);
- `candidates` 给出 top-k 及各自置信度,调用方可以自己做二次决策;
- `trace` 记录每阶段耗时与来源,线上可观测。

### 状态(next_state)格式

唯一格式 `{"v": 1, "context": {...}, "queue": {...}?}`(空状态
`{}`),调用方不需要理解内部结构,存下来传回即可;无 `v`、版本
不识别或带未知顶层键的 state 整包丢弃并在 trace 说明:

```json
// 收集槽位中
{"v": 1, "context": {"clarify_kind": "slot_fill", "active_intent": "play_music",
 "slots": {"song": "晴天"}, "awaiting_slot": null, "attempts": 0}}
// 已执行完
{"v": 1, "context": {"last_intent": "play_music",
 "last_slots": {"song": "晴天"}}}
// 待确认
{"v": 1, "context": {"pending_confirm":
 {"intent": "refund", "slots": {"order_id": "A123"}}}}
```

## 3. 意图定义格式

一份 JSON(或 YAML)文件就是一个场景的全部配置。换场景 = 换文件。

```json
{
  "name": "voice-assistant",
  "version": "1",
  "intents": [
    {
      "name": "play_music",
      "description": "播放指定的歌曲或歌手",
      "examples": ["放一首晴天", "我想听周杰伦的歌", "来点音乐"],
      "keywords": ["放歌", "听歌"],
      "slots": [
        {"name": "song", "description": "歌名或歌手", "required": true,
         "free_text": true, "prompt": "想听什么歌?"}
      ],
      "risk": "low",
      "tool": "music.play"
    },
    {
      "name": "refund",
      "description": "申请退款或退货",
      "examples": ["我要退款", "这个东西退掉"],
      "slots": [
        {"name": "order_id", "required": true,
         "pattern": "([A-Z]\\d+)", "prompt": "请提供订单号"}
      ],
      "risk": "high",
      "tool": "order.refund"
    }
  ]
}
```

字段说明:

| 字段 | 必填 | 说明 |
|---|---|---|
| `name` | ✓ | 意图名,全局唯一,一个意图 = 一个可路由的动作 |
| `description` | ✓ | 给识别后端看的边界描述,写清包含什么、排除什么 |
| `examples` | 建议 | 示例说法,embedding/LLM 后端都靠它;每意图 3–10 条起步 |
| `keywords`/`patterns` | 可选 | 规则快通道:关键词、正则 |
| `slots` | 可选 | 参数定义,见下 |
| `risk` | 可选 | low/medium/high,决定确认门槛,默认 low |
| `tool` | 可选 | 指向外部工具名的引用,只是引用,不是工具定义 |

槽位字段:`name`、`description`、`required`、`prompt`(缺失时追问话术)、
`pattern`(正则抽取)、`choices`(枚举校验)、`free_text`(自由文本,
等待填槽时整句捕获,如歌名)。

**意图体系设计规则**(写进文档,也是评估时检查的):

- 互斥:一句话只能落一个意图;落两个说明粒度或边界有问题;
- 粒度 = 动作:能路由到不同处理路径才拆意图,否则用槽位区分;
- 永远有 unknown:超出清单的话走 fallback,不硬套;
- 描述写边界:相近意图在描述里互相排除("查订单状态,不含退款")。

## 4. 识别流程

每轮固定四步,顺序不可换:

```
1. 上下文检查(不调用模型)
   ├─ 待确认? "好"→execute,"算了"→取消
   ├─ 待填槽位? 先判断是填槽、取消,还是切换新意图
   └─ 取消词? 清空状态走 fallback
2. 规则快通道(毫秒级,零成本)
   精确示例/关键词/正则命中且无歧义 → 直接定,不惊动模型
3. 主后端识别
   默认 LLM 结构化输出:一次调用返回意图排名 + 槽位值
   (后端可换:embedding / 决策模型 / 微调分类器,接口相同)
4. 决策策略
   置信度 + top1/top2 margin + 槽位完整性 + 风险 → action
```

第 1 步是上下文识别的核心,也是"想听歌→晴天"能成立的原因:
等待填自由文本槽位时,下一句默认是槽位值;但若它明显是新指令
(识别置信度高且与当前意图无关)或取消词,则切换/取消,不误吞。

### 后端接口

后端只做一件事:给候选意图排名,顺带抽槽位。

```python
class Recognizer(Protocol):
    def recognize(self, text: str, taxonomy: Taxonomy,
                  history: list[dict]) -> list[Candidate]: ...
    # Candidate: intent + confidence + slots(可选) + evidence
```

内置后端与选型:

| 后端 | 适用 | 代价 |
|---|---|---|
| 规则 | 确定性指令、快通道 | 零成本,覆盖有限 |
| **LLM(默认)** | 通用 Agent、垂域、冷启动零数据 | 秒级延迟,按 token 计费 |
| embedding | 意图多、要快、示例充足 | 需向量服务,置信度要校准 |
| 决策模型(Jev/Laya/Julia) | 高频、低延迟、要概率分布 | 托管 API 或自部署小模型 |
| 微调小分类器 | 有标注数据、量大、要本地跑 | 训练与维护成本 |

级联(规则→小模型→LLM 长尾)是可选组合方式,不是默认;
只有评估数据显示单后端不够时才上。

### 置信度校准

不同后端的分数不是同一个量(规则分、余弦相似度、LLM 自报、
决策模型概率)。框架的规矩:

- 后端输出的是**原始分数**,策略层用的是**校准后置信度**;
- 校准方法:在标注集上做温度缩放/Platt,产出一份校准参数随配置走;
- 没校准之前,阈值只是占位,文档里明说,不装精确。

## 5. 决策策略

纯函数,输入候选+槽位+风险,输出 action。默认规则:

| 条件 | action |
|---|---|
| unknown 或置信度 < 兜底线 | fallback(垂域可配 human) |
| top1/top2 margin 太小(分不清) | clarify,问二选一 |
| 意图确定但缺必填槽位 | clarify,问槽位 prompt |
| 高风险(默认一律,置信度再高也确认) | confirm |
| 其余 | execute |

阈值全部是配置项,按场景调,靠评估定,不写死在代码里。高风险
一律确认可关(`high_risk_always_confirm=False` 回到置信度确认线),
各执行路径(补槽/队列/探针/改口)统一走 `needs_confirm()`。

## 6. 工具边界

- 工具注册表在外面,归 Agent 框架(MCP/function calling);
- 意图定义里只有可选的 `tool` 引用字段;
- 映射层在外面:意图→工具、槽位→参数,参数改名只改映射;
- **导入器**(可选工具):把工具清单自动转成意图定义草稿——
  工具描述→意图描述,必填参数→槽位;生成物可人工补示例和风险。
  通用 Agent 里意图≈工具时用它,避免手维护两份清单。

## 7. 评估闭环

### 标注集格式(JSONL,一行一条)

```json
{"text": "放一首晴天", "intent": "play_music", "slots": {"song": "晴天"}}
{"text": "今天股票怎么样", "intent": null}
{"text": "晴天", "intent": "play_music", "state": {"v": 1, "context": {"clarify_kind": "slot_fill", "active_intent": "play_music", "awaiting_slot": "song"}}}
```

多轮样本带 `state`,评估上下文识别,不只是单句分类。

### 指标

- 意图准确率、每意图 precision/recall;
- 混淆对 top-N(哪两个意图最容易搞混 → 改描述/补示例);
- 槽位准确率;unknown 的误报/漏报;
- action 分布:execute/clarify/fallback 占比是否健康;
- 延迟 p50/p95、单次成本。

### 迭代方式

改意图定义或换后端 → 跑评估 → 看混淆对 → 改描述/补示例/调阈值 →
再跑。线上低置信度样本回流成待标注集。**评估集是框架的一等公民,
和意图定义文件一起版本管理。**

## 8. 参照场景(验证通用性的夹具)

同一套核心代码,只换配置,三个形态差异最大的场景:

| 场景 | 形态 | 验证什么 |
|---|---|---|
| 语音助手 | 短指令、强槽位、多轮补槽 | 上下文、自由文本槽位、规则快通道 |
| 通用 Agent | 开放请求、unknown 多、意图≈工具 | 导入器、兜底、LLM 后端 |
| 垂域(客服/订单) | 高风险、确认、转人工 | 风险策略、评估与校准 |

每个场景配:一份意图定义 + 一份标注集(各 100 条起步)。
三套都跑通且评估达标,才算框架通用成立。

## 9. API 形态

```python
from intentkit import Engine, Taxonomy

taxonomy = Taxonomy.load("voice-assistant.json")
engine = Engine(taxonomy, recognizer=LLMRecognizer(chat_fn))

result = engine.recognize("我想听歌", state={})
# result.action == "clarify", result.clarify_question == "想听什么歌?"
result = engine.recognize("晴天", state=result.next_state)
# result.action == "execute", result.slots == {"song": "晴天"}
```

- 核心零依赖;`chat_fn`/`embed_fn` 由调用方注入,框架不绑任何模型 SDK;
- HTTP 服务是可选适配(其他语言调用),不进核心;
- LangGraph/Agents SDK 对接 = 把 result 映射到节点/handoff,几行代码,
  给示例不给框架代码。

## 10. 代码结构(瘦身后)

```
src/intentkit/
  models.py       契约:IntentSpec/SlotSpec/Request/Result
  taxonomy.py     意图定义加载/校验/导入导出
  engine.py       四步流程:上下文→规则→后端→策略
  context.py      待填槽位/取消/切换/确认
  policy.py       决策策略(纯函数)
  recognizers/    rule.py / llm.py(默认) / 其余为可选插件
  evaluate.py     标注集评估与校准
  importer.py     工具清单→意图定义草稿(可选)
examples/         三个参照场景:定义文件 + 标注集 + 运行脚本
tests/
```

现有代码处置:models/registry/evaluation/上下文保留并按本设计收紧;
decision 后端、adapters 降为可选插件/示例;多意图、同域加权、
指代改写冻结(有真实需求再开)。

## 11. 里程碑

- **v0.1**:契约 + 定义格式 + 规则/LLM 后端 + 上下文 + 策略,
  语音助手参照场景跑通,评估出第一组数字;
- **v0.2**:通用 Agent + 垂域参照场景,导入器,置信度校准;
- **v0.3**:按评估结果决定是否加小模型/决策模型后端与级联;
  线上日志回流。

## 12. 待定问题

1. 意图定义文件用 JSON 还是 YAML?(JSON 零依赖,YAML 好写但加依赖)
2. LLM 后端默认走哪家/哪个模型?(框架不绑,但示例要选一个)
3. 参照场景标注集谁来标、标多少?(建议先各 100 条,合成+人工改)
4. 开源与否、何时开源?(影响文档和 API 稳定性承诺)
