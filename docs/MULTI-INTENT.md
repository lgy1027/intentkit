# 双通道编排指南：单意图快通道 + 多意图慢通道升级（0.7.0）

> 0.7.0 起，`intentkit` 移除了内置的复合句连接词拆句（`multi.py`）、执行队列（`queue.py`）与残余扫描探针（`probe.py`），将多意图编排与依赖调度交由上层宿主 Agent 的规划器负责，采用**快慢双通道**协同模式。

---

## 1. 为什么不把多意图队列放进 `intentkit`？

1. **条件依赖无法前置识别**（如“余额够了再转账”）：必须看前一步工具返回结果才能决定下一步分支。
2. **结果依赖缺少入参**（如“查最近一笔订单，然后把它退掉”）：`order_id` 在原句里根本不存在，只能先执行查询再拿结果去填参数。
3. **连接词拆句脆弱**：自然口语与 ASR 文本里，“顺便 / 然后 / ，”极易误拆、断指代、丢失时序逻辑。

因此，`intentkit` 专注做好**单意图快筛 + 槽位追问 + 高危确认门**；多意图与前后依赖由宿主慢通道规划器（如 Parallel Tool Calling / ReAct / LangGraph）处理。

---

## 2. 快慢双通道架构与 `Action.ESCALATE`

为避免复合句（如“查下订单，顺便把发票发我邮箱”）在单意图模式下被静默丢弃一半，`Engine` 提供可选开关 `escalate_multi=True`（默认 `False`，保持现有单意图宿主行为不变）：

```text
用户输入
   │
   ▼
intentkit（快通道）
   ├── 单意图明确 ──► execute / clarify / confirm / fallback / human
   └── Step 4 LLM 检测到明确多意图（escalate_multi=True）
          │
          ▼
     Action.ESCALATE
       - metadata["escalate_reason"] = "multi_intent"
       - result.candidates = 粗筛 Top-K + LLM 候选（已过滤 disallowed）
          │
          ▼
宿主慢通道规划器（Planner）
   └── 只挂载 result.candidates 对应的 Top-K 工具集，做 Parallel Tool Calls / 多步调度
```

### 设计原则
- **零额外模型调用**：`multi` 标记只在已经进入 Step 4 的 LLM 调用时顺带输出，不唤醒额外探针，也不在规则层用连接词乱拆。
- **透传 Top-K 缩小工具面**：`Action.ESCALATE` 返回时将 Step 2 粗筛出的 Top-K 候选一并放入 `result.candidates`，宿主慢通道无需重新把几百个工具全塞进 Planner prompt。候选字段白名单：只含漏斗内（restrict + `allowed_intents`）、非 veto、已知工具的提名（`authority=nominate_only`，不带槽位）；`Dispatcher` 对 escalate 拒绝执行 intent handler，规划器拿到的是同口径白名单副本。

### 已知边界（Known Boundary）
- **直达路径绕过检测**：`multi` 标记只在请求进入 **Step 4（LLM）** 时才会生成；若某条复合句在 **Step 1（精确规则）** 或 **Step 2（粗筛 `DIRECT_HIT`）** 直接命中并短路，则不会经过 Step 4，因而也不会触发 `Action.ESCALATE`（会按单意图直接处理）。
- 这是快慢双通道架构下**刻意保留的取舍**（不在快通道复活连接词探针，保持直达路径零额外开销与 0 误拆）。若业务要求对所有复合句 100% 拦截升级，需在宿主入口或前置规划层处理。

---

## 3. 接入方式

### 3.1 Python 库接入

```python
from intentkit import Action, Engine, LLMRecognizer

engine = Engine(
    taxonomy,
    recognizer=LLMRecognizer(chat_fn),
    coarse_retriever=retriever,
    escalate_multi=True,  # 宿主有慢通道规划器时显式开启（默认 False）
)

result = engine.recognize(user_text, state=session_state, history=history)
if result.action == Action.ESCALATE:
    # 将 Top-K 候选工具交给宿主慢通道 Planner（ReAct / LangGraph / Parallel Tool Calls）
    candidate_tools = [c.intent for c in result.candidates]
    return slow_path_planner(user_text, history=history, candidate_tools=candidate_tools)
```

### 3.2 内置适配器支持
- **`Dispatcher`**：新增 `escalate=` 回调（未传时回退 `fallback=`）。
- **`LangGraph`**：`make_router({"__escalate__": "planner_node", ...})` 直接路由到慢通道规划节点，且 `state["candidates"]` 携带 Top-K 候选。
- **`MCPServer` / `WSGI`**：`recognize` 返回的 JSON 包含 `action: "escalate"`、`candidates` 与 `metadata.escalate_reason`。
