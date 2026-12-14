# intentkit 使用流程

## 总流程图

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
        B1["选后端：规则 / 规则+LLM<br/>（延迟与成本决定）"]
        B2["Engine(taxonomy, recognizer, policy)"]
        A7 -- 是 --> B1 --> B2
    end

    subgraph RUNTIME["运行时（每轮对话）"]
        C1["用户输入 text"]
        C2["Agent 取出会话 state"]
        C3["engine.recognize(text, state)"]
        C4["框架内四步：上下文检查 → 规则快通道<br/>→ 主后端 → 决策策略"]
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

## 每步做什么

### 离线准备

1. **定意图清单**：粒度等于一个可路由动作，意图之间互斥，永远保留 unknown（不匹配任何意图）。
2. **生成意图定义**：Agent 已有工具清单（MCP / OpenAI function 格式）时用导入器生成草稿——工具名变意图名、描述变意图描述、必填参数变槽位；没有就手写 `intents.json`。
3. **补齐四样**：示例说法、边界描述（写清不属于什么）、槽位与缺槽追问话术、风险等级（高风险走 confirm）。
4. **写映射表**（在 Agent 侧，不在框架里）：意图 → 工具/子 Agent，槽位 → 工具参数。工具改名只改这里。
5. **标注评估集**：每意图约 10 条起，unknown 占两成左右，含多轮补槽样本（带 state）。
6. **跑评估**：看准确率、unknown 召回、槽位准确率、action 分布、延迟。不达标就改定义/补示例/调阈值，循环到达标。

### 装配

按场景延迟选后端：语音等低延迟场景用规则或小模型；通用 Agent 用规则+LLM。
`Engine(Taxonomy.load("intents.json"), recognizer=LLMRecognizer(chat_fn))`，
`chat_fn` 由接入方提供（任意 OpenAI 兼容接口），框架核心零依赖、不绑定厂商。

### 运行时

每轮三件事：传 text 和会话 state 进去；把返回的 `next_state` 存回会话；
按 `action` 分流（execute 调工具 / clarify 追问 / confirm 确认 / fallback 兜底 / human 转人工）。
框架无状态，state 存储归 Agent；工具执行与回复生成也在 Agent 侧。

接入形态三选一：Python 库（Dispatcher 映射 handler）、LangGraph 节点
（`make_triage_node` + `make_router`）、HTTP 服务（`POST /recognize`）。

### 上线后闭环

记录每轮识别结果与用户后续行为；错例和 unknown 样本回流标注集；
定期重跑评估，用真实数据校准置信度与阈值。定义文件和标注集一起版本管理。
