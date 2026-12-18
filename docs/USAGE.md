# intentkit 使用说明

版本：0.6.2 · Python ≥ 3.10 · 核心零依赖 · MIT License

接口签名与字段契约见 [API.md](API.md)；本文讲用法与流程。

intentkit 是通用意图识别框架：一句话进来，结构化决策出去——意图
（intent）、槽位（slots）、置信度（confidence）、动作（action：
`execute` / `clarify` / `confirm` / `fallback` / `human`）。
服务通用 Agent、语音助手和各类垂域 Agent。

三条边界先说清，后面所有用法都建立在这上面：

- **框架通用，场景差异只落在配置和数据上**：换场景 = 换一份意图定义
  文件（taxonomy），不改框架代码；
- **意图定义在框架里，工具定义在外面**：意图是用户想干什么，工具是
  系统怎么干，两者不是一一对应的，中间一层薄映射由接入方维护；
- **框架无状态**：每轮把会话 `state` 传进来、把返回的 `next_state`
  存回去，存储归接入方。工具执行与回复生成也在接入方。

## 总流程图

![intentkit 使用流程图](usage-flow.png)

（上图为 [usage-flow.png](usage-flow.png)；下方的 mermaid 源码与之
对应，改流程时两处同步。）

```mermaid
flowchart TD
    subgraph OFFLINE["离线准备（接入时一次，之后迭代）"]
        A1["确定场景与意图清单<br/>粒度=可路由动作，互斥，留 unknown"]
        A2["生成意图定义 intents.json<br/>有工具清单→导入器生成草稿<br/>无→手写"]
        A3["补齐：示例说法 / 边界描述<br/>槽位与追问话术 / 风险等级"]
        A4["写映射表（Agent 侧）<br/>意图→工具或子Agent，槽位→参数"]
        A5["标注评估集 dataset.jsonl<br/>含 unknown 与多轮补槽样本"]
        A6["跑评估：准确率 / unknown 召回<br/>槽位准确率 / action 分布 / 延迟"]
        A7{"达标？"}
        A1 --> A2 --> A3 --> A4 --> A5 --> A6 --> A7
        A7 -- "否：改定义/补示例/调阈值" --> A3
    end

    subgraph SETUP["装配（进程启动时）"]
        B1["选后端：规则 / +粗筛插件 / +LLM 兜底<br/>（规模与延迟成本决定）"]
        B2["Engine(taxonomy, recognizer, policy)"]
        A7 -- 是 --> B1 --> B2
    end

    subgraph RUNTIME["运行时（每轮对话）"]
        C1["用户输入 text"]
        C2["Agent 取出会话 state"]
        C3["engine.recognize(text, state)"]
        C4["框架内六步级联：会话短路 → 精确规则 → 粗筛 Top-K<br/>→ 槽位抽取 → LLM 兜底 → 确认门"]
        C5["result：intent / slots / confidence<br/>action / clarify_question / next_state"]
        C6["Agent 存回 next_state"]
        C7{"action"}
        C8["execute：查映射表<br/>槽位填参数，调工具/子Agent"]
        C9["clarify：发 clarify_question<br/>等用户下一轮补槽"]
        C10["confirm：向用户确认<br/>下一轮 好/算了 由上下文层处理"]
        C11["fallback：通用 LLM 兜底"]
        C12["human：转人工"]
        C13["回复用户"]
        C1 --> C2 --> C3 --> C4 --> C5 --> C6 --> C7
        C7 --> C8 --> C13
        C7 --> C9 --> C13
        C7 --> C10 --> C13
        C7 --> C11 --> C13
        C7 --> C12 --> C13
        C13 -. "下一轮带新 state 回到 C1" .-> C1
    end

    B2 --> C3

    subgraph LOOP["上线后闭环"]
        D1["记录每轮：text / result / 用户后续行为"]
        D2["错例与 unknown 样本回流标注集"]
        D3["定期重跑评估，调阈值/校准置信度"]
        D1 --> D2 --> D3
    end

    C5 -.-> D1
    D3 -. "迭代定义与阈值" .-> A3
```

每轮识别在框架内走六步级联（每步收窄工具范围，LLM 只兜底；
设计与实测见 [PIPELINE.md](PIPELINE.md)）：

0. **会话短路 + 作用域过滤**（不调模型）：待确认 / 待补槽回复、
   取消与逃生舱、同类实体纠正、namespace 与 `allowed_intents` 白名单；
1. **精确规则**：示例精确命中 / 正则 / 多关键词无歧义直接定，毫秒级；
2. **粗筛 Top-K**（可插拔）：SetFit / 向量检索 / BM25 / 决策模型
   三态结论——直达跳过 LLM、灰区 LLM 只看 Top-K、低置信 LLM 看
   全作用域。作用域 ≤10 个工具时整级跳过（`retrieval_min_tools=11`）；
3. **分层槽位抽取**：工具定下后先规则抽参，缺参先追问（零 LLM），
   提到了但抽不出才单 schema LLM 填参，填不出回追问、不回头重选工具；
4. **LLM 兜底**：只看 Top-K 子集，一次调用选工具 + 填参；子集无
   匹配答 `none_of_above`，可扩容一次看 Rank 6–10；
5. **确认门**（决策策略）：置信度 + margin + 槽位完整性 + 风险
   → action，高风险一律 confirm。

## 1. 安装

> **PyPI 状态**：PyPI 上的 `intentkit` 是**另一个项目**
> （crestalnetwork 的 Agent 平台），不是本项目；本项目尚未发布
> 到 PyPI，`pip install intentkit` 会装错包。现阶段请用
> `pip install git+https://github.com/lgy1027/intentkit.git`
> 或源码安装。包名核查记录见 `docs/PACKAGE-NAME.md`。

源码安装（推荐，当前唯一可靠方式）：

```bash
git clone <仓库地址> intentkit
cd intentkit
pip install .            # 或开发模式：pip install -e .
```

不安装、直接跑仓库内示例也可以——把 `src` 加进 `PYTHONPATH`：

```bash
PYTHONPATH=src python3 examples/basic.py
PYTHONPATH=src python3 -m unittest discover -s tests
```

核心零依赖：框架不 import 任何模型 SDK。接 LLM 时由接入方提供一个
`chat_fn` 函数（见 §5.2），用哪家模型、哪个客户端都行。SetFit 粗筛
插件需可选 extra（仅 onnxruntime，懒加载）：
`pip install "intentkit[setfit] @ git+https://github.com/lgy1027/intentkit.git"`。

验证安装：

```bash
python3 -c "import intentkit; print(intentkit.__version__)"   # 0.6.2
```

## 2. 快速开始

最小示例（规则后端，零依赖直接跑；已实测输出见注释）：

```python
from intentkit import Engine, Taxonomy

taxonomy = Taxonomy.from_dict({"name": "demo", "intents": [
    {"name": "play_music", "description": "播放指定的歌曲或歌手",
     "display_name": "播放音乐",
     "examples": ["我想听歌"], "keywords": ["听歌"],
     "slots": [{"name": "song", "required": True, "free_text": True,
                "prompt": "想听什么歌?"}]},
    {"name": "apply_refund", "description": "申请退款",
     "display_name": "申请退款", "risk": "high",
     "examples": ["我要退款"], "keywords": ["退款"],
     "slots": [{"name": "order_id", "required": True,
                "pattern": "([A-Z]{2}\\d{6})", "prompt": "请提供订单号"}]},
]})
engine = Engine(taxonomy)

r = engine.recognize("我想听歌")
# r.intent="play_music", r.action=clarify, r.clarify_question="想听什么歌?"
r = engine.recognize("晴天", state=r.next_state)
# r.intent="play_music", r.action=execute, r.slots={"song": "晴天"}

r = engine.recognize("我要退款，订单AB123456")
# r.intent="apply_refund", r.action=confirm（高风险一律确认）
# r.slots={"order_id": "AB123456"}, r.clarify_question="确认要执行「申请退款」吗?"
r = engine.recognize("好", state=r.next_state)
# r.intent="apply_refund", r.action=execute, r.slots={"order_id": "AB123456"}

r = engine.recognize("今天天气怎么样")
# r.intent=None（unknown）, r.action=fallback
```

注意三件事，这就是全部接入契约：

1. 每轮把上轮的 `r.next_state` 原样传回（第一轮不传或传 `{}`）；
2. 按 `r.action` 分流（见 §6），`execute` 时用 `r.slots` 填工具参数；
3. `r.intent is None` 是 unknown / 超出范围，不是错误。

真实项目里意图定义放 JSON 文件，`Taxonomy.load("intents.json")`
加载（格式见 §4）；接 LLM 兜底后端只需多传一个参数：

```python
from intentkit import Engine, LLMRecognizer, Taxonomy

taxonomy = Taxonomy.load("intents.json")
engine = Engine(taxonomy, recognizer=LLMRecognizer(chat_fn))  # chat_fn 见 §5.2
```

不传 `recognizer` 则规则后端单独运行（零成本、零依赖，覆盖确定性
指令；口语长尾覆盖有限，见 §11 常见问题）。工具多时再加粗筛插件
`coarse_retriever=`（§5.1），LLM 只处理灰区。

## 3. 离线准备（接入时一次）

1. **定意图清单**：粒度等于一个可路由动作，意图之间互斥，永远保留
   unknown（不匹配任何意图，不要为了凑数硬套）；
2. **生成意图定义**：已有工具清单（MCP / OpenAI function 格式）时用
   导入器生成草稿（见 §9）；没有就手写 `intents.json`；
3. **补齐四样**：示例说法、边界描述（写清不属于什么）、槽位与缺槽
   追问话术、风险等级（高风险走 confirm）；
4. **写映射表**（在 Agent 侧，不在框架里）：意图 → 工具 / 子 Agent，
   槽位 → 工具参数。工具改名只改这里；
5. **标注评估集**：每意图约 10 条起，unknown 占两成左右，含多轮补槽
   样本（带 state），格式见 §10；
6. **跑评估**：看准确率、unknown 召回、槽位准确率、action 分布、
   延迟。不达标就改定义 / 补示例 / 调阈值，循环到达标。

定义文件和标注集一起版本管理——它们就是这个场景的全部「模型」。

## 4. 定义意图（taxonomy）

一个文件一个场景，换场景 = 换文件。格式只有一种：
`{"name", "version", "intents"}`（`name` / `version` 可省）。
纯列表、未知顶层键、意图 / 槽位对象里的未知字段都是加载错误——
配置笔误不静默吞掉。

```json
{
  "name": "voice-assistant",
  "version": "1",
  "intents": [{
    "name": "play_music",
    "display_name": "播放音乐",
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

加载与保存：

```python
from intentkit import Taxonomy

taxonomy = Taxonomy.load("intents.json")        # 从文件
taxonomy = Taxonomy.from_dict({...})            # 从 dict（如上例）
taxonomy.save_json("intents.json")              # 写回文件
len(taxonomy); taxonomy.names(); taxonomy.get("play_music")
"play_music" in taxonomy
```

### 4.1 意图字段表

| 字段 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `name` | str | 是 | — | 意图名，taxonomy 内唯一；`unknown` / `none_of_above` 是保留名，不能用 |
| `description` | str | 否 | `""` | 意图描述，LLM 后端主要看它；写清边界（不含什么、与近义意图的区别） |
| `display_name` | str | 否 | `None` | 给用户看的名称，澄清 / 确认话术优先用它，缺省回退意图名 |
| `examples` | list[str] | 否 | `[]` | 示例说法；规则快通道精确命中 + LLM prompt 参考 |
| `keywords` | list[str] | 否 | `[]` | 关键词；规则快通道打分用，优先放动词短语 + 核心名词词根 |
| `patterns` | list[str] | 否 | `[]` | 正则列表，规则阶段命中即强信号；加载期做 ReDoS 防护 |
| `slots` | list[SlotSpec] | 否 | `[]` | 槽位定义，见 §4.2 |
| `risk` | str | 否 | `"low"` | `low` / `medium` / `high`；`high` 默认一律 confirm（见 §4.3） |
| `tool` | str | 否 | `None` | 指向外部工具名的引用（如 `"music.play"`）；只是指针，工具定义在外面 |
| `rule_fast_path` | bool / str | 否 | `True` | 规则快通道放行级别：`True`（full）/ `"guarded"` / `"exact"` / `False`（off），见 §9.3；写进 `metadata` 是加载错误 |
| `group` | str | 否 | `None` | 两级路由分组（见 §4.4）；不写则自动聚类 |
| `metadata` | dict | 否 | `{}` | 自由字段（权限域、业务标签等）；框架保留键见 `META_*` 常量 |

### 4.2 槽位字段与类型

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `name` | str | 必填 | 槽位名，与工具参数对应 |
| `description` | str | `""` | 槽位说明，LLM 抽槽时参考 |
| `display_name` | str | `None` | 给用户看的槽位名，话术里用它，不用内部名 |
| `required` | bool | `False` | 必填槽缺失 → `clarify` 追问，不 execute |
| `soft_required` | bool | `False` | 软必填：收集但不阻塞 execute/confirm（reason/note 类、带默认值的字段；导入器自动分级） |
| `default` / `allow_default` | 标量 / bool | `None` / `False` | schema 默认值；`allow_default=False` 时默认值不算已填，必填槽仍追问，不静默用用户没给的值执行（导入器对 schema 声明的默认值设 `True`） |
| `type` | str | `"string"` | 值类型，见下表；只有声明了 type 的槽位会被规范化 |
| `pattern` | str | `None` | 正则（一个捕获组，或命名组 = 槽位名）；优先于类型抽取器 |
| `choices` | list[str] | `None` | 允许值列表，抽到列表外的值会被拒绝 |
| `choice_aliases` | dict | `{}` | 枚举码 → 用户说法别名（如 `{"annual": ["年假"]}`），抽取后归一为码再校验 |
| `free_text` | bool | `False` | 自由文本槽（歌名、搜索词）：系统在等这个槽时，整句回复就是槽值 |
| `prompt` | str | `None` | 缺槽追问话术，如 `"想听什么歌?"`；不写则用通用话术 |
| `minimum`/`maximum`、`min_length`/`max_length` | 数值/整数 | `None` | 值约束；越界值回退为缺失，不执行污染值 |

槽位类型与规范化（`result.slots` 给规范化值，工具可直接用；
`result.slots_raw` 给原话片段，只收录被规范化改变的槽位；
规范化失败保留原值并写 trace，不丢槽）：

| `type` | 规范化示例 | 说明 |
|---|---|---|
| `string`（默认） | 原样保留 | 不规范化；靠 `pattern` / `choices` / `free_text` 抽取 |
| `number` | 三百 → 300，3.5万 → 35000 | 中文数字、万 / 亿单位 |
| `integer` | 三个 → 3 | 整数 |
| `money` | 三百块 → 300 | 金额 |
| `date` | 明天 → ISO 日期 | 相对日期参考 `Engine(now_fn=...)`，默认本地当前时间 |
| `time` | 下午三点 → `"15:00"` | |
| `datetime` | 明天下午三点 → `"2026-12-14T15:00"` | 纯日期输入保留日期粒度，不发明时间 |
| `enum` | 配合 `choices` | 值必须在允许列表内 |
| `boolean` | 是 / 否类表达 → true / false | |

typed 槽位无 `pattern` 时自动获得类型抽取器（`pattern` 优先）。
LLM 后端对 typed 槽位返回 `{"raw": 原话片段, "value": 规范化值}`，
引擎校验 raw 逐字出现并用自己的解析器重新规范化，不信任模型算术；
槽位 grounding 同理防 LLM 幻觉出原文没有的值。细节见
[SLOT-NORMALIZATION.md](SLOT-NORMALIZATION.md)。

### 4.3 risk 与 display_name

- **`risk: "high"`**（付款、删除、发送、退款等不可逆动作）：默认
  **一律 confirm**，置信度再高也不直接 execute——置信度量的是
  「听懂没有」，不是「能不能动手」。补槽完成、复合队列、残余探针、
  改口各路径统一走同一条规则，不会绕过。预授权部署可关：
  `DecisionPolicy(high_risk_always_confirm=False)`（见 §5.3）。
  `medium` / `low` 不触发这条规则，只按置信度策略走。
- **`display_name`**：内部名（如 `apply_refund`）不该出现在用户
  话术里。设了 `display_name: "申请退款"`，确认话术就是
  「确认要执行「申请退款」吗?」；歧义澄清「你是想「播放音乐」，
  还是「暂停播放」?」同理。槽位也有 `display_name`，用法相同。
  建议每个意图都设。

### 4.4 group 与两级路由（大 taxonomy）

意图多时，扁平意图清单占每次 LLM 调用的大头（40 个意图约
4000–6000 prompt token）。`LLMRecognizer` 默认 `routing="auto"`：
taxonomy ≥ 16 个意图时先用一份瘦身的分组名单选组，再只带组内意图
的完整描述 / 示例 / 槽位选意图，prompt token 约 -45%。

- 分组来自意图的 `group` 字段（工具导入器透传工具清单的
  `group` / `category`）；没写的意图按名称 / 描述 / 关键词 / 示例
  确定性自动聚类，近义意图同组，第二级能看到边界对照；
- 路由器拿不准时并上第二组；存疑且话里有明确动作信号（祈使说法
  或命中关键词 / 示例）时回退全量清单 prompt；无动作信号的闲聊 /
  域外判 unknown 直接短路，不为闲聊付全量复查的钱；
- 对话上下文指向的意图（改口 / 指代）永远进第二级子集；
- 小 taxonomy（< 16）不路由，走扁平路径；`routing="off"` 全关，
  `routing="two_stage"` 强制开。路由决策写进 trace。

手工设 `group` 的时机：自动聚类把近义意图拆到了不同组、或业务上
有天然分组（工具清单自带 category）时。分组粒度以「一组内意图能
互相做边界对照」为准，不要一组一个意图。

### 4.5 设计规则（写定义时自查）

- 意图互斥、粒度等于可路由动作；一个意图对应不了明确的下一步
  动作，就再拆或合并；
- 描述写清边界：含什么、不含什么、与最像的那个意图怎么分；
- 示例覆盖口语说法（短说法、长说法、带槽位值、错别字、疑问催促），
  不要只写书面句；
- 必填槽只放「没有它就没法执行」的参数；说明类字段（reason/note）
  与带默认值的字段走软必填（`soft_required`），不阻塞执行；
- 永远有 unknown：评估集里 unknown 样本占两成左右，unknown 召回
  是和准确率同等重要的指标。

## 5. 装配引擎

进程启动时装配一次，之后每轮调用 `recognize`。一个 Engine 可被
多线程并发 `recognize()`——每轮状态只走参数 / 返回值，注册表是
不可变快照。换工具定义走 `engine.reload(...)` 原子热更新（§10.4），
不要原地改 `engine.taxonomy`。前提：`chat_fn` 与插件本身线程安全。

### 5.1 Engine 参数表

配置只有一条通道：显式关键字参数，未知参数直接 `TypeError`。

| 参数 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `taxonomy` | Taxonomy | 必填 | 意图定义（§4） |
| `recognizer` | Recognizer | `None` | 主后端（LLM 兜底）；不传 = 纯规则。常用 `LLMRecognizer(chat_fn)` |
| `policy` | DecisionPolicy | `None` | 决策策略（§5.3）；不传用默认阈值 |
| `fast_path` | FastPathRecognizer | 规则后端 | 快通道；不传 = 内置 `RuleRecognizer`，传 `None` 禁用，传自定义实现替换 |
| `calibrator` | Calibrator | `None` | 置信度校准器（§10.3）；不传不校准 |
| `rule_accept_confidence` | float | `0.90` | 规则快通道接受线（置信度）；占位值，按标注集调 |
| `rule_accept_margin` | float | `0.08` | 规则快通道接受线（top1-top2 间隔） |
| `max_clarify_attempts` | int | `2` | 同一槽位最多追问次数，超限后降级处理 |
| `topic_switch_threshold` | float | `0.85` | 等槽期间判话题切换的置信度线 |
| `probe_with_backend` | bool | `False` | 等槽期间的话题切换探针是否唤醒主后端；默认只用规则（等槽不该每轮花一次模型调用） |
| `state_secret` | str / bytes | `None` | state HMAC 签名密钥（§7）；state 出服务端就必须设 |
| `max_text_chars` | int | `2000` | 输入长度硬上限，超长截断 |
| `now_fn` | callable | 本地当前时间 | 相对日期 / 时间规范化的参考时钟；评估时固定它保证可复现 |
| `backend_timeout` | float | `None` | 异步路径主后端默认超时（秒）；同步版忽略 |
| `multi_intent` | bool | `True` | 复合请求拆分 + 队列（§8）；严格单意图部署可关 |
| `max_llm_calls` | int | `None` | 每轮 LLM 调用硬上限；`None` 按路由档派生（全量 3 / 两级 4），整句+片段+探针+pending 全计数，超限显式降级（trace + `metadata["llm_calls"]`），不静默花费 |
| `segment_max_parallel` | int | `3` | 复合片段并行识别上限（保序；同步线程池 / 异步 gather） |
| `residual_probe` | bool | `True` | 无连接词复合句残余探针（§8）；可关 |
| `log_sink` | callable | `None` | 识别日志回调（§10.2）；默认关、零开销 |
| `mask_fn` | callable | `None` | 日志脱敏函数，对原文与槽位字符串打码 |
| `namespace` | str | `"default"` | 本引擎签发 state 的命名空间（§10.4） |
| `state_ttl_seconds` / `pending_confirm_ttl_seconds` | float | `1800` / `300` | state 信封 TTL；`None` 关闭过期 |
| `replay_guard` | ReplayGuard | 内存 LRU | 高风险确认防重放；多进程注入共享实现，`None` 关闭 |
| `state_now_fn` | callable | `time.time` | 信封过期时钟；测试固定用 |
| `retrieval_min_tools` | int | `11` | 粗筛规模开关：作用域工具数低于此值整级跳过 |
| `coarse_retriever` | Recognizer | `None` | 第 2 步粗筛插件：`BM25Recognizer` / `EmbeddingRecognizer` / `DecisionModelRecognizer` / `SetFitRecognizer`（§10.5） |

后端选型按规模叠：规则（确定性指令、毫秒级、零成本，默认开）→
工具 >10 个加粗筛插件缩小 Top-K（BM25 零依赖永不直达 / 向量检索 /
决策模型 / SetFit 本地小模型，见 §10.5）→ LLM 兜底只处理灰区
（冷启动零数据、口语覆盖好）。六步级联是默认流水线，每级都可关、
可替换（协议见 API.md §5）。

### 5.2 chat_fn 接法（LLM 兜底后端）

`chat_fn` 是 `(system_prompt, user_prompt) -> str`：框架拼好 prompt，
接入方负责调模型、返回模型文本。任意聊天模型包一层函数即可，
框架不 import 任何模型 SDK、不绑定厂商。

```python
from intentkit import Engine, LLMRecognizer, Taxonomy

def chat_fn(system_prompt: str, user_prompt: str) -> str:
    # 用你现有的客户端调任意 OpenAI 兼容接口，返回模型文本即可。
    # 例（伪代码，换成你的 SDK / HTTP 调用）：
    resp = client.chat.completions.create(
        model="your-model",
        messages=[{"role": "system", "content": system_prompt},
                  {"role": "user", "content": user_prompt}],
        temperature=0,
    )
    return resp.choices[0].message.content

engine = Engine(Taxonomy.load("intents.json"),
                recognizer=LLMRecognizer(chat_fn))
```

要点：

- `temperature=0`（或尽量低）：识别要确定性，不要创造性；
- 超时在 `chat_fn` / 客户端层设（同步调用框架无法抢占）；异步路径
  可用 `backend_timeout`（见下）；
- 模型返回什么格式由框架的 prompt 约定，接入方不用解析、不用
  做 JSON 修复——原样返回文本即可；
- `LLMRecognizer` 可选参数：`max_candidates=3`、
  `routing="auto"`（§4.4）、`routing_min_intents=16`。

异步宿主（FastAPI / LangGraph 等事件循环）用 `recognize_async`，
契约与同步版完全一致，只有主后端调用是真异步：

```python
async def chat_fn(system, user): ...        # 任意异步聊天客户端
engine = Engine(taxonomy,
                recognizer=LLMRecognizer(async_chat=chat_fn),
                backend_timeout=3.0)        # 可选：后端默认超时（秒）

async def main():
    result = await engine.recognize_async("我想听歌", state={})
    result = await engine.recognize_async("晴天", state=result.next_state,
                                          timeout=5.0)  # 单次覆盖
    return result
```

- 同步 `chat_fn` 也能在异步路径用（自动丢线程池）；只有
  `async_chat` 的识别器不能服务同步 `recognize()`（引擎降级为
  规则候选，不崩）；
- 超时不抛异常：本轮降级为快通道候选结果，trace 记录
  `backend timeout ...; using fast-path candidates`；
  `timeout<=0` 关闭超时；
- `CancelledError` 一律向上传播，不吞成降级结果。

### 5.3 policy（决策策略）

`DecisionPolicy` 是纯函数：候选 + 槽位完整性 + 风险 → action。
同一套识别栈，语音助手可以多澄清、垂域客服可以转人工，换 policy
即可，不动后端。**默认阈值是占位值，未校准**——各后端分数不是
同一个量（规则分、余弦、LLM 自报），要用标注集（§10）定真实的线。

| 参数 | 默认 | 说明 |
|---|---|---|
| `execute_threshold` | `0.75` | 置信度 ≥ 此值且槽位齐全 → execute |
| `clarify_threshold` | `0.45` | ≥ 此值 → clarify / confirm；低于 → fallback_action |
| `margin_threshold` | `0.08` | top1-top2 间隔小于此值视为歧义 → clarify 让用户二选一；unknown 也要赢过最佳真实意图这个间隔才算 unknown |
| `high_risk_always_confirm` | `True` | 高风险意图一律 confirm（§4.3）；预授权部署设 `False` |
| `high_risk_threshold` | `0.92` | 仅当上一项为 `False` 时生效：高风险置信度低于此线才 confirm |
| `fallback_action` | `Action.FALLBACK` | unknown / 低置信变成什么；垂域场景设 `Action.HUMAN` 转人工 |

```python
from intentkit import Action, DecisionPolicy, Engine

# 垂域客服：认不出就转人工，不走通用兜底
engine = Engine(taxonomy, recognizer=LLMRecognizer(chat_fn),
                policy=DecisionPolicy(fallback_action=Action.HUMAN))
```

### 5.4 recognize 参数与 result 字段

```python
result = engine.recognize(
    text,                    # 用户输入
    state=session_state,     # 上轮 next_state；首轮 None 或 {}
    history=[{"role": "user", "content": "..."}],   # 可选历史
    metadata={"session_id": sid},                    # 可选，透传/日志用
    multi_intent=None,       # 可选，单次覆盖 Engine 设置
    residual_probe=None,     # 可选，单次覆盖 Engine 设置
    allowed_intents=None,    # 可选，本轮意图白名单（§10.4）
    namespace=None,          # 可选，路由到已注册 namespace（§10.4）
)
```

| result 字段 | 类型 | 说明 |
|---|---|---|
| `intent` | str / None | 识别意图；`None` = unknown / 超出范围 |
| `confidence` | float | 置信度（未校准时是后端原始分，见 §10.3） |
| `action` | Action | 五种动作之一（§6） |
| `slots` | dict | 槽位（规范化值，可直接填工具参数） |
| `slots_raw` | dict | 被规范化改变的槽位的原话片段 |
| `slot_sources` | dict | 每槽来源（rule/entity/llm/user_clarify + 原文 span），确认界面展示参数出处 |
| `missing_slots` | list[str] | 缺失的必填槽 |
| `clarify_question` | str / None | clarify / confirm 时要问用户的话 |
| `candidates` | list | 候选排名（intent / confidence / source / evidence） |
| `intents` | list | 子意图列表（§8）；单意图时只有一个元素 |
| `source` | str | 做最终决定的阶段（context / rule / llm 等） |
| `next_state` | dict | 存回会话，下一轮原样传回（§7） |
| `trace` | list | 每阶段的 detail 与 `latency_ms`，排障第一现场 |
| `metadata` | dict | 附加信息（队列状态、log_id、探针命中等） |

排查一句话为什么这么分流，不用翻 trace：`print(result.explain())`
四行看清决策、候选 margin、走过的路径和分流原因。

## 6. 处理五种 action

每轮三件事：传 text 和 state 进去；存回 `next_state`；按 action
分流。标准分支（单意图；多意图见 §8）：

```python
from intentkit import Action

def handle_turn(engine, text, session):
    result = engine.recognize(text, state=session.get("state"))
    session["state"] = result.next_state        # 无条件存回，任何 action 都一样

    if result.action is Action.EXECUTE:
        # 查映射表：意图 -> 工具/子 Agent，槽位 -> 参数
        handler = HANDLERS[result.intent]
        return handler(**result.slots)

    if result.action is Action.CLARIFY:
        # 缺槽或歧义：把问题发给用户，等下一轮补槽/二选一。
        # 下一轮把用户回复 + 已存的 state 再调 recognize 即可，
        # 补槽、改口、取消都由框架上下文层处理，接入方不用写状态机。
        return result.clarify_question

    if result.action is Action.CONFIRM:
        # 高风险：把确认问题发给用户。下一轮「好」-> execute，
        # 「算了」-> 取消，都由上下文层处理；不要自己解析用户回复。
        return result.clarify_question

    if result.action is Action.FALLBACK:
        # unknown / 低置信：通用 LLM 兜底、闲聊、或引导用户换个说法
        return generic_llm_reply(text)

    if result.action is Action.HUMAN:
        # 转人工：把 text、result.intent、result.slots、会话历史
        # 一并交给人工坐席，别让用户重说一遍
        return transfer_to_human(text, result)
```

注意：

- **只有 `execute` 能调工具**。`fallback` / `human` 的 result 可能
  带着意图名（如被取消的队列项），不要凭 `result.intent` 执行；
- clarify / confirm 的话术直接用 `clarify_question`（已用
  `display_name`），想改措辞可以改，但不要改语义——下一轮框架按
  state 里等的东西解析用户回复；
- 可选适配器 `intentkit.adapters.Dispatcher` 把意图 → handler 映射
  封装好了（clarify/confirm 走 clarify handler，execute 查表，
  其余走 fallback）：

```python
from intentkit.adapters import Dispatcher

dispatcher = Dispatcher(
    handlers={"order_status": lambda r, ctx: query_order(r.slots["order_id"])},
    clarify=lambda r, ctx: r.clarify_question,
    fallback=lambda r, ctx: generic_llm_reply(r),
)
reply = dispatcher.dispatch(result)
```

其他接入形态（都不 import 目标框架）：LangGraph 节点
（`make_triage_node` + `make_router`，异步版
`make_async_triage_node`）、WSGI HTTP 服务（`POST /recognize`）、
MCP stdio server（见 [mcp-adapter.md](mcp-adapter.md)）。

## 7. state 存取

- **不透明值**：`next_state` 唯一格式
  `{"v": 1, "ns": ..., "schema_hash": ..., "exp": ..., "nonce": ...,
  "snapshot_id": ..., "context": {...}, "queue": {...}?}`
  （信封 + 上下文），空状态是 `{}`。
  接入方只负责按会话存取、原样传回，**不要读、不要改、不要自己
  构造**。无 `v`、版本不识别、带未知顶层键的 state 一律整包丢弃
  并在 trace 说明——不猜、不升级（无兼容层，当前格式是唯一格式）。
- **存储位置**：服务端会话 / Redis / 数据库都行，JSON 可序列化；
  按会话（用户 × 渠道）隔离，不要跨会话共用。
- **签名密钥**：state 要经过不可信通道时（HTTP 请求体、MCP 工具
  参数、前端回传），必须给 Engine 传 `state_secret`
  （WSGI / MCP 适配器设环境变量 `INTENTKIT_STATE_SECRET`），
  `next_state` 会带 HMAC 签名，伪造 / 篡改的 state 整包丢弃。
  **生产部署只要 state 出服务端就必须设。**

```python
import os
engine = Engine(taxonomy, recognizer=LLMRecognizer(chat_fn),
                state_secret=os.environ["INTENTKIT_STATE_SECRET"])
```

- 密钥从环境变量 / 密钥管理服务读，不要写进代码、不要下发前端；
- 轮换密钥后，旧密钥签的 state 会验签失败被丢弃——效果是进行中的
  多轮流程重置一轮，用户重说一次即可，不会误执行；
- 不设 secret 时默认调用方在服务端保管 state（库内嵌场景）；即便
  如此，待确认执行前也会复查意图在册、必填槽齐全、槽值合法。
- **信封校验顺序固定**：①HMAC 验签 → ②`ns` 命名空间匹配
  （`Engine(namespace=...)`，默认 `"default"`）——①②失败整包严格
  拒绝（`metadata["state_rejected_reason"]`）；③`exp` 过期 →
  ④`schema_hash` 漂移——③④平滑重置（清 pending/queue/实体、
  按首轮处理，`metadata["state_reset_reason"]` 为
  `expired`/`schema_drift`）；⑤高风险 confirm→execute 跃迁时
  经 ReplayGuard 消费 `nonce`，同一 state 重放返回
  `fallback` + `metadata["replay_blocked"]=True`。TTL 默认普通
  1800s、待确认 300s（`state_ttl_seconds` /
  `pending_confirm_ttl_seconds` 可配，`None` 关闭过期）。
  `schema_hash` 只哈希结构契约（意图名+风险+槽名/类型/必填/枚举），
  不含示例/描述——日志回流追加示例不会重置活跃会话。
- **ReplayGuard**：默认进程内内存 LRU（`InMemoryReplayGuard`）；
  多进程部署注入共享存储实现（接口 `consume(nonce, ttl)->bool`，
  如 Redis SET NX + 过期）。`Engine(replay_guard=None)` 关闭防重放，
  保护降级为仅 TTL 过期——被捕获的待确认 state 在过期前可重放，
  生产慎用。只拦高危确认放行瞬间，无关话轮不提前消费 nonce。
- state 被丢弃的排查见 §11。

## 8. 多意图队列处理

一句话多个请求（「查一下上海天气，顺便播报新闻」）走**拆分 +
队列**：按连接词拆段，每段走单意图识别，结果排队列。设计见
[MULTI-INTENT.md](MULTI-INTENT.md)。

```python
result = engine.recognize("查一下我的订单AB123456,顺便申请退货AB123456")
# result.intent == "query_order"（第一个子意图）
# result.intents == [SubIntentResult(query_order, execute, ...),
#                    SubIntentResult(apply_refund, confirm, ...)]
# result.action == confirm，clarify_question 只问退款那件
result = engine.recognize("好", state=result.next_state)   # 队列推进
```

处理规则：

- `result.intents` 是子结果列表（单意图时只有一个元素，行为不变），
  每项有稳定 `id`（幂等键）、原文片段 `text`、intent / action /
  slots / missing_slots / clarify_question；
- **按顺序执行 `execute` 项，遇到第一个 `clarify` / `confirm`
  停下问用户**（队列状态在 `next_state` 里，签名整体覆盖）；
  用户回答后下一轮带 state 再调 `recognize`，队列自动推进；
- `fallback` 项是明示的未办成项（`result.metadata["unfulfilled"]`
  列出其 id），不静默丢弃——要告诉用户哪件没办成；
- 高风险子意图**单独确认**（不打包确认）；确认拒绝只取消它自己；
  整句取消（「算了」）取消整个队列；话题切换放弃队列并在
  `metadata["dropped_queue"]` 明示；
- 槽位依赖（「订最便宜的那班」）标 `depends_on` + `pending_slots`，
  框架只标记排队；Agent 执行完前置项后用
  `metadata={"queue_fill": {子意图id: {槽位: 值}}}` 注入结果，
  或让用户在追问时回答；
- 用 `id` 做幂等：同一子意图不要因为重试执行两次。

手动处理队列：

```python
for sub in result.intents:
    if sub.action is Action.EXECUTE:
        run_tool(sub.intent, sub.slots, idempotency_key=sub.id)
    elif sub.action in (Action.CLARIFY, Action.CONFIRM):
        ask_user(sub.clarify_question)
        break                      # 停下，等用户回答后下一轮推进
    elif sub.action in (Action.FALLBACK, Action.HUMAN):
        tell_user_unfulfilled(sub.text)   # 明示没办成，不静默丢
```

或用 `Dispatcher.dispatch_all(result)` 按同一顺序分发。

拆分防过度：强连接词（顺便 / 另外 / 还有 / 然后 / ；）允许一段
识别失败并明示未办成；弱连接词（再 / 逗号+动词）要求每段都识别出
意图，否则回退单意图。「查一下天气和新闻」不拆（并列宾语）；
条件依赖（「如果不下雨就订票」）不拆，规划归 Agent。

**残余扫描探针**（默认开）：无连接词复合句（「查订单AB123456
把这单退了」）不进拆分器，第二个请求曾被规则快通道静默丢弃。
单意图命中将 execute 时扫描残余文本，发现另一意图强信号就提议
拆分并逐段校验；校验失败的强信号降级为明示的 clarify / confirm
队列项（「你是不是还想申请退款?」），绝不静默 execute。
`Engine(residual_probe=False)` 或单次
`recognize(..., residual_probe=False)` 可关；探针命中信息在
`metadata["residual_probe"]` 与 trace 里。整体关闭多意图：
`Engine(multi_intent=False)`。

## 9. 换工具 / 加工具

通用 Agent 里意图 ≈ 工具时，不要手维护两份清单。换工具时失效的
只有一层，分清三层就不慌：

1. **框架语言规则不失效**：连接词拆分、否定、取消 / 确认、槽位
规范化、残余探针跟工具无关（但绑定中文）；
2. **taxonomy 数据需重生成**：每意图的示例 / 关键词 / 槽位正则
是工具专属的；
3. **LLM 后端即时可用**：只看意图描述，换工具立刻能识别，代价是
每条约 1 秒级延迟和 token 成本。

标准流程：导入骨架 → 自动补全（enrich）→ 分级门禁 → 上线。

### 9.1 import_tools：工具清单 → 意图草稿

```python
from intentkit import import_tools

taxonomy = import_tools(tools) # MCP 风格 inputSchema 与 OpenAI function 风格都吃
taxonomy.save_json("intents.json")
```

转换规则：工具名归一化 → 意图名、描述 → 意图描述、必填参数 →
槽位（从 JSON Schema 的 type / format / enum 推断槽位类型与枚举
别名，约束与默认值透传）、`tool` 字段引用原工具名、`group` /
`category` 透传为路由分组。声明必填但带默认值或属说明类字段
（reason/note 等）自动分级为软必填，不阻塞执行。畸形 schema 不
静默丢弃：`required` 里不在 `properties` 的参数仍生成必填槽位，
所有修复记录在 `spec.metadata[META_IMPORT_WARNINGS]`；工具名
归一化碰撞或归一化为保留名 `unknown` / 空时报错并指出原始工具名。

导入产物只是骨架——没有示例和关键词时规则快通道什么都认不出，
全部落到 LLM。下一步补全。

### 9.2 enrich：LLM 自动补全 + 门禁

```python
from intentkit import import_tools
from intentkit.tools import enrich_taxonomy

taxonomy = import_tools(new_tools)
report = enrich_taxonomy(taxonomy, chat_fn) # 同 LLMRecognizer 的 chat_fn
print(report.summary()) # 每意图通过率 / 丢弃 / warning
assert report.gate_passed
taxonomy.save_json("intents.json")
```

enrich 从意图描述生成示例（默认 10 条：短说法 / 口语长说法 /
带槽位值 / 错别字变体 / 疑问催促式配比）/ 关键词（动词短语 +
核心名词词根）/ 结构化槽位正则，并为近义意图对生成区分边界写入
描述（`与X的区别:...`）。生成结果过交叉校验（与其它意图
示例重复或高度重叠的示例、其它意图的强信号关键词、非法 / 过拟合 /
匹配一切的正则一律丢弃并记录），再过分级门禁（§9.3）。已有人工
enrichment 的意图默认不覆盖（`only_missing=True`）。异步版
`enrich_taxonomy_async` 约定与 `LLMRecognizer` 一致。

### 9.3 rule_fast_path 分级门禁

门禁对每条生成示例做留一交叉验证，分清两种失败——弱覆盖（漏检，
无害，流量落到 LLM）与串扰（被识别成别的意图，危险）——写入
意图的 `rule_fast_path` 字段：

| 级别 | 含义 | 判定 |
|---|---|---|
| `True`（full） | 规则可直接定 | 通过率 ≥ 0.8 或串扰率 ≤ 1/6 |
| `"guarded"` | 只认强证据，分数封顶 0.89 低于快通道接受线，必经 LLM 复核 | 有串扰但能泛化 |
| `"exact"` | 只保留剪枝后的精确示例子集与正则 | 串扰且零泛化 |
| `False`（off） | 只走 LLM（残余探针仍能检出它作第二请求） | — |

并行分块 enrich 后用 `grade_rule_fast_path(taxonomy)` 对合并结果
全量重分级。注意门禁验的是「生成素材自洽且不串扰」，不是真实
用户说法覆盖率；真实覆盖靠日志回流（§10.2）后用标注集评估校准。

### 9.4 sync_tools：增量同步

加 / 删工具时只 enrich 新意图，老意图人工素材不动，删掉的工具
对应意图一并清理；无 `chat_fn` 时结构照常同步并 warning：

```python
from intentkit.tools import sync_tools

report = sync_tools(taxonomy, new_tools, chat_fn)
taxonomy.save_json("intents.json")
```

异步版 `sync_tools_async` 同理。

### 9.5 CLI

走 OpenAI 兼容端点环境变量（同 MCP 适配器）：

```bash
INTENTKIT_LLM_BASE_URL=... INTENTKIT_LLM_MODEL=... INTENTKIT_LLM_API_KEY=... \
PYTHONPATH=src python3 -m intentkit.tools.enrich --tools tools.json \
--taxonomy intents.json --out intents.json --sync
# 退出码 0=门禁通过，2=门禁未过（文件照写，弱意图已标记/禁用），1=错误
```

常用参数：`--tools` 工具清单 JSON、`--taxonomy` 现有 taxonomy、
`--out` 输出路径（必填）、`--sync` 增量同步模式、`--force`
强制重 enrich、`--gate-threshold` 门禁通过率线（默认 0.8）。
CI 里把退出码 2 当警告、1 当失败即可；门禁未过的意图已被降级
（guarded / exact / off），上线不会串扰，只是更多流量落 LLM。

上线前先给工具定义做个体检，查描述撞车、缺描述/示例、规则正则串扰：

```bash
intentkit lint intents.json          # 有警告退出码 1，无警告 0
intentkit lint intents.json --json   # 结构化输出，给 CI 用
```

换工具后别忘了：映射表（意图 → 新工具）同步更新；用新工具集的
标注集重跑评估（§10.1）再上线；旧 state 里的意图名若已被删除，
待确认执行前复查会拦下，不会误执行。

## 10. 评估与日志回流

### 10.1 评估（离线）

标注集 JSONL，多轮样本带 `state`，unknown 标 `intent: null`：

```json
{"text": "晴天", "intent": "play_music", "slots": {"song": "晴天"},
"state": {"v": 1, "context": {"active_intent": "play_music",
"awaiting_slot": "song"}}}
{"text": "今天天气怎么样", "intent": null}
```

```python
from intentkit.tools import evaluate, load_dataset

report = evaluate(engine, load_dataset("dataset.jsonl"))
print(report.summary()) # 准确率/每意图 P/R/混淆对/槽位/action 分布/延迟
```

读报告的要点：

- 每意图指标包含 predicted-only 意图（幻觉到 unknown 样本上的意图
precision=0 可见，不藏）；
- 槽位同时报 `slot_recall` 与 `slot_precision` / `slot_f1`，多报
槽位会扣分，槽位值类型严格比较（1!= "1"）；slot_precision 假设
gold 槽位标注穷举，只标一部分时正确多抽的槽位也会扣分，要和
recall 一起读；
- gold 意图误写成字符串 `"unknown"` 会被归一为 null 并在
`report.warnings` 提示；
- LLM 后端评估用并发版 `evaluate_async(engine, dataset,
concurrency=4)`（信号量限并发，结果按数据集顺序聚合）；
- 评估时用 `Engine(now_fn=lambda: 固定时间)` 固定参考时钟，
相对日期样本才可复现。

参照场景的评估脚本可直接参考：
`examples/voice-assistant/run_eval.py`、
`examples/general-agent/run_eval.py`、
`examples/vertical-service/run_eval.py`。

### 10.2 日志回流（上线后闭环）

合成标注集只能当回归基线；真实说法覆盖率靠线上日志回流补。
闭环五步：记录 → 筛疑似错误 → 人工标注 → 合并评估集 →
回灌 enrich 示例 → 再评估。

```python
import re
from intentkit import Engine, Outcome
from intentkit.tools import JsonlLogSink

# 1. 记录（默认关，零开销；开启即留存用户原文，先定留存策略）
engine = Engine(taxonomy, recognizer=LLMRecognizer(chat_fn),
log_sink=JsonlLogSink("logs.jsonl"),
mask_fn=lambda s: re.sub(r"\d", "*", s)) # 可选脱敏
result = engine.recognize(text, state=state,
metadata={"session_id": session_id})
# 调用方回传结果：取消/拒绝确认/话题切换只有对话循环层看得见，
# 框架不猜，由调用方或适配器上报
engine.report_outcome(result.metadata["log_id"], Outcome.USER_CORRECTED,
correct_intent="play_music")
```

`Outcome` 取值：`EXECUTED` / `CONFIRM_REJECTED` / `CANCELLED` /
`CLARIFY_ANSWERED` / `TOPIC_SWITCHED` / `HUMAN_TRANSFERRED` /
`USER_CORRECTED` / `RESTATED`。日志流三种记录（`kind` 区分）：
`recognition`（每轮一条：时间、原文、传入 state 摘要与脱敏后的
state 供离线重放——state 签名 `_sig` 永不入日志——结果、后端
来源、trace、延迟）、`feedback`（outcome 回传）、
`router_decision`（SetFit 粗筛每轮一条，§10.5），离线按
`id` / `log_id` 关联，字段表见 API.md §6.2。核心只定义 `log_sink`
回调协议，不绑文件 IO；落盘可用同步 `JsonlLogSink` 或非阻塞
`AsyncJsonlLogSink`（有界队列，溢出丢弃计数）。sink 抛错不会
打断识别。`mask_fn` 对原文与槽位字符串打码，掩码函数自身抛错时
该字段记 `[mask-error]`，不裸奔。本地查看日志用
`tools/trace_viewer.html`（零依赖单文件，拖入 JSONL 本地渲染，
数据不出本机）。

```python
from intentkit.tools import (load_log, find_suspects, bucket_stats,
export_annotation, merge_into_dataset, compare_evaluation,
enrich_candidates, apply_enrich_candidates, load_dataset)

# 2. 筛疑似错误：拒绝确认/取消/转人工/话题切换/用户纠正/
# correct_intent 与预测不一致/低置信 execute/fallback 后同
# session 重述；同文本同 state 去重计数
suspects = find_suspects(load_log("logs.jsonl"))
print(bucket_stats(suspects)) # 按意图/错误类型分桶
# 3. 导出待标注（预测预填，出处在 _feedback），人工改 intent/slots
export_annotation(suspects, "annotation.jsonl")
# 4. 合并进评估集（去重，报告新增数），对比合并前后指标
before = load_dataset("dataset.jsonl")
print(merge_into_dataset("annotation.jsonl", "dataset.jsonl"))
print(compare_evaluation(engine, before, load_dataset("dataset.jsonl"))["delta"])
# 5. 已确认说法回灌 taxonomy 示例（经 enrich 串扰过滤），再评估
rows = load_dataset("annotation.jsonl")
print(apply_enrich_candidates(taxonomy, enrich_candidates(rows)).to_dict())
```

注意：合并后 accuracy 先降是正常的——新增样本正是昨天的错误；
价值在于它们从此可见地回归，而不是静默复发。未人工确认的预填行
不会进 enrich 候选（拿模型自己的猜测当示例教不了它）。

### 10.3 置信度校准

各后端分数不是同一个量，原始分数不能直接当概率用。标注集足够
大时可做 Platt 校准：

```python
from intentkit.tools import fit_calibrator, calibration_report

calibrator = fit_calibrator(engine, load_dataset("dataset.jsonl"))
engine = Engine(taxonomy, recognizer=..., calibrator=calibrator)
print(calibration_report(engine, load_dataset("dataset.jsonl")))
```

校准后策略层看到的是校准后置信度。注意选择偏差：只拟合后端真正
给出预测的样本，`calibration_report` 的 `coverage` / `warnings`
会写明收了多少、丢了多少；小标注集上拟合只是机制验证，真实校准
要靠线上日志。

## 10.4 白名单 / namespace / 热更新 / 实体投影

```python
# allowed_intents:按角色/登录态/流程阶段裁剪本轮可用意图
result = engine.recognize("把这单退了", state=state,
                          allowed_intents=["query_order"])  # 退款不可达

# namespace:多租户硬隔离,未注册抛 NamespaceNotFoundError
engine.register_tools(tools_a, namespace="tenant-a")
result = engine.recognize(text, state=state, namespace="tenant-a")

# 原子热更新:旁路构建校验后替换快照,在飞请求不撕裂;
# 门禁不过抛 ReloadError,旧快照继续;保留 5 版可回滚
engine.reload(tools=new_tools, namespace="tenant-a")
engine.rollback(namespace="tenant-a")

# 结果实体投影:宿主把工具结果投影为极简结构,框架只读映射
result = engine.recognize("把第一个取消", state=state, metadata={
    "context_entities": [{"type": "order_id", "value": "AB123456",
                          "display": "第一单 黑色羽绒服"}]})
```

state 信封（TTL/schema_hash/nonce/snapshot_id）与 ReplayGuard
多副本注入见 §7 与 API.md §3.5；设计理由见 DESIGN §6.1 与
ADR-6~11。reload 新增的工具未校准，在有校准证据前粗筛不许直达。

## 10.5 粗筛插件与 SetFit 产物包

工具 >10 个时给 Engine 传 `coarse_retriever=` 启用第 2 步粗筛：
插件只缩小 Top-K、永不抽参，三态结论（`direct_hit` 直达 /
`gray_zone` LLM 只看 Top-K / `low_confidence` LLM 看全作用域）
由插件用自有阈值给出，引擎只单向降级。LLM 在子集答
`none_of_above` 且 Rank 6 分数过插件门槛时，扩容一次看
Rank 6–10。插件契约五条见 API.md §5.2。

```python
from intentkit.recognizers.plugins import BM25Recognizer, SetFitRecognizer

# 零依赖词法粗筛：永不直达，只缩小灰区
engine = Engine(taxonomy, recognizer=LLMRecognizer(chat_fn),
                coarse_retriever=BM25Recognizer())

# SetFit 本地小模型：产物包与工具集同版本发布（需 intentkit[setfit]）
engine = Engine(taxonomy, recognizer=LLMRecognizer(chat_fn),
                coarse_retriever=SetFitRecognizer("artifact/",
                                                   log_sink=sink))
```

SetFit 产物包 = `manifest.json`（`toolset_hash` 绑定工具定义、
阈值、`router_mode`）+ `encoder.onnx` + `vocab.txt` + `head.bin`。
工具集漂移（hash 不一致）自动禁直达、压灰区；`router_mode`
三档 `off`（不加载）/ `shadow`（只算只记、路由零影响，默认）/
`active`（正常路由）是回滚开关——先 shadow 跑真实流量、用回流
日志重标阈值再切 active。接入步骤与切流判定表（direct 精度、
高风险误直达、OOS 误直达率、扩容率上限）见
[SHADOW.md](SHADOW.md)。产物损坏降级灰区，不打崩轮次。
manifest 字段与训练侧辅助见 API.md §6.1，实测数字见 PIPELINE.md。

## 11. 常见问题

排障第一步永远是看 `result.trace`（每阶段做了什么、耗时多少）和
`result.source`（谁做的最终决定）、`result.candidates`（候选排名）。

### 规则认不出（总落 fallback / 总走 LLM）

- 纯规则部署时，规则只认 `examples` 精确命中、`patterns` 正则、
`keywords` 多关键词无歧义命中。口语长尾认不出是预期行为——
规则档的定位是高频意图的成本 / 延迟优化；工具多时叠粗筛插件
缩小 Top-K，灰区交 LLM 兜底（见 [PIPELINE.md](PIPELINE.md)）；
- 检查意图的 `rule_fast_path` 级别：`guarded` / `exact` / `False`
的意图本来就不会被规则直接定（§9.3），看 enrich 报告为什么被
降级，补边界描述后重 enrich；
- 补示例和关键词：示例覆盖口语说法，关键词放动词短语 + 核心名词
词根，不要放全场景都有的泛词；
- 工具导入的骨架没有示例 / 关键词，必须先 enrich（§9.2）；
- 想让规则更敢认：调低 `rule_accept_confidence` /
`rule_accept_margin`，但先用标注集评估串扰代价，不要凭感觉调。

### clarify 太多

- 先分清是哪种 clarify：缺必填槽（`missing_slots` 非空）、歧义
二选一（top1-top2 间隔 < `margin_threshold`）、还是置信度在
`clarify_threshold` 与 `execute_threshold` 之间；
- 缺槽多：检查必填槽是否设得过多（能给默认值的改可选）、槽位
抽取是否跟得上（typed 槽位 / `pattern` / `choices` / `free_text`
是否配对；自由文本槽规则抽不出来是已知信号，要靠 LLM 兜底后端）；
- 歧义多：近义意图的 `description` 边界没写清，或示例互相重叠。
补边界描述、清理重叠示例，比调 `margin_threshold` 更治本；
- 置信度卡在中间带：先校准（§10.3）或用标注集重定
`execute_threshold`，不要直接降线换 execute；
- 同一槽位反复追问有 `max_clarify_attempts`（默认 2）封顶；用户
答非所问时框架会识别话题切换 / 取消，不会无限追问。接入方
不要自己再叠一层追问状态机。

### unknown 被误套成某个意图

- 这是最危险的一类错误（不该动手的动手了）。先看评估报告的
unknown 召回和混淆对，定位被误套的意图；
- 给该意图的 `description` 补边界（不含什么），删掉过泛的
`keywords`（单字、泛词）和与 unknown 样本重叠的示例；
- 提高 `clarify_threshold` 让低置信先澄清而不是 execute；
高风险意图本来就一律 confirm，不要为了少问一次关掉它；
- 评估集里 unknown 样本要占两成左右且覆盖真实的范围外说法
（闲聊、问天气、问别的业务），没有 unknown 样本就测不出误套；
- unknown 不是没胜算：unknown 候选要赢过最佳真实意图
`margin_threshold` 才判 unknown，近义平局会先澄清——误套
execute 说明置信度虚高，考虑校准（§10.3）；
- 垂域场景把 `fallback_action` 设为 `Action.HUMAN`，认不准就
转人工，不硬套。

### state 被丢弃（多轮流程总是重置）

trace 里出现 `incoming state discarded` 就是整包丢弃。逐项查：

- **自己构造 / 修改过 state**：state 是不透明值，只能原样传回
`next_state`。手写 `{"active_intent":...}` 这类扁平结构、
删字段、改值，都会被丢弃（旧格式无兼容层）；
- **签名问题**：设了 `state_secret` 后，没签名的 state（自己造的、
旧版本存的）、密钥不一致（多实例密钥不同、刚轮换密钥）、
state 被前端 / 中间层改过，验签失败整包丢弃。检查所有实例
用同一密钥，密钥从同一环境变量读；
- **JSON 往返变形**：state 存 Redis / 数据库时确保 JSON 序列化
往返不变（不要存成 Python repr、不要丢 `v` 字段）；
- **会话串了**：state 按会话隔离存取，拿错会话的 state 轻则流程
错乱；首轮传 `None` 或 `{}`，不要传上一个用户的；
- 丢弃是安全默认：效果只是多轮流程重置、用户重说一次，不会
误执行。不要为了「别丢」去关签名或自己解析 state。

### 延迟与成本

- 先看 trace 各阶段 `latency_ms`：会话短路 / 规则 / 粗筛是
毫秒级，慢的一定是 LLM 调用（约 1 秒级）；多轮流量大头应被
前置级拦截，LLM 调用占比看日志 `source` 分布；
- 提高前置命中率 = 直接省 LLM 调用：enrich 补示例 / 关键词
（§9.2）、高频意图保持 `rule_fast_path=True`、工具多时开粗筛
（§10.5）；等槽期间默认不唤醒主后端（`probe_with_backend=False`），
别轻易打开；`max_llm_calls` 给每轮调用数封顶；
- 大 taxonomy（≥ 16 意图）两级路由默认开，prompt token 约
-45%；确认没被 `routing="off"` 关掉，`group` 分组合理；
- 异步宿主用 `recognize_async` + `backend_timeout`，超时降级
规则候选而不是挂住请求；同步路径在 `chat_fn` 客户端层设超时；
- 模型选型：识别是结构化分类任务，小模型通常够用；用标注集
对比准确率再决定，不要默认上最大模型；
- 评估 / enrich 是离线批量调用：评估用 `evaluate_async`
限并发，enrich 只跑变更的意图（`sync_tools` / `only_missing`），
不要每次全量重跑；
- 成本核算看日志（§10.2）：按 `source` 统计规则 / LLM 占比，
规则占比上不去就回头补示例，而不是加机器。

## 附：文档索引

- [README](../README.md) — 项目总览、特性、验证数字
- [API.md](API.md) — 接口文档：签名、字段表、插件 SPI、产物包、日志格式
- [PIPELINE.md](PIPELINE.md) — 六步级联定稿与实测
- [DESIGN.md](DESIGN.md) / [DESIGN-v1.md](DESIGN-v1.md) — 设计原则与契约
- [VALIDATION-8-SCENARIOS.md](VALIDATION-8-SCENARIOS.md) — 八场景验证报告
- [MULTI-INTENT.md](MULTI-INTENT.md) — 多意图设计与残余探针
- [SLOT-NORMALIZATION.md](SLOT-NORMALIZATION.md) — 槽位类型与规范化
- [mcp-adapter.md](mcp-adapter.md) — MCP stdio 适配器
- [CHANGELOG.md](../CHANGELOG.md)
