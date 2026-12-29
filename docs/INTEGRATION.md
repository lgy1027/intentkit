# 接入宿主应用

最小接入只需要一个引擎、一份按会话隔离的状态存储，以及一个按动作分流的入口。工具的实际执行和业务权限检查归宿主。

## 每轮处理

下面使用内存字典模拟串行会话。示例不调用外部服务。

```python
from intentkit import Action, Engine, IntentSpec, SlotSpec, Taxonomy

music = IntentSpec("play", "播放音乐", examples=["播放音乐"], slots=[
    SlotSpec("song", required=True, free_text=True, prompt="想听哪首歌？")
])
engine = Engine(Taxonomy([music]))
sessions = {}

def turn(session_id, text):
    result = engine.recognize(text, state=sessions.get(session_id, {}))
    sessions[session_id] = result.next_state
    return result

assert turn("a", "播放音乐").action is Action.CLARIFY
assert turn("b", "稻香").action is not Action.EXECUTE
answer = turn("a", "稻香")
assert answer.action is Action.EXECUTE
assert answer.slots == {"song": "稻香"}
```

生产中以租户、用户和会话的组合隔离状态。同一会话串行处理或用版本检查避免迟到响应覆盖新状态。不要把所有用户共用的状态放在引擎上。会话结束时清理宿主存储，框架内置的[过期与重放检查](MULTI-TURN.md)不会替宿主删除记录。

## 按顶层动作分流

| `result.action.value` | 宿主处理 |
|---|---|
| `execute` | 使用允许的映射表查找处理器，校验业务权限、参数和幂等键后调用 |
| `clarify` | 展示 `clarify_question`，继续当前会话 |
| `confirm` | 让用户核对操作对象和完整参数，保留状态等待回复 |
| `fallback` | 根据是否取消、未命中或失败决定引导用户或交给通用回复逻辑 |
| `human` | 交人工处理，只传递必要信息 |
| `escalate` | 一次性交给宿主规划器，核对 `intents` 和 `candidates`。不要逐项执行 |

可用 `intentkit.adapters.Dispatcher` 注册处理器。`handlers` 按意图名映射，接收 `(result, context)`。`clarify` 回调同时接收追问和确认，`escalate` 接收过滤后的交接结果。未匹配且无兜底处理器会抛出 `LookupError`。`dispatch_all` 每轮返回一组含单个结果对的列表。详见[多意图交接](MULTI-INTENT.md)。

## 接口与部署选择

| 场景 | 接入方式 |
|---|---|
| Python 服务 | `engine.recognize(text, state=state, allowed_intents=allowed)`，白名单由可信宿主计算 |
| 异步服务 | `await engine.recognize_async(text, state=state, timeout=3.0)`，超时后检查返回动作 |
| LangGraph | `make_triage_node` 或 `make_async_triage_node`，持久化 `intent_state`。`make_router` 根据 `intent_action` 路由，支持 `__clarify__`、`__escalate__`、`__human__`、`__fallback__` |
| WSGI | `make_wsgi_app(engine)` 提供 `POST /recognize`。正文含 `text`，可选 `history`、`state`。`GET /intents` 默认关闭，显式设置 `expose_intents=True` 才开放 |
| MCP | [启动 stdio 服务](mcp-adapter.md)，提供 `recognize` 和 `list_intents` |

## 上线检查

- **签名与会话**。普通 Python 引擎通过 `Engine(taxonomy, state_secret=...)` 设置密钥。WSGI 和 MCP 默认要求有效密钥，也可从服务端环境读取 `INTENTKIT_STATE_SECRET`。不同副本使用相同密钥。状态签名不能替代登录、租户隔离或业务鉴权。
- **执行与重试**。只有顶层 `execute` 可以进入工具调用。默认防重放缓存不跨进程。涉及副作用的工具应使用业务幂等键，多副本可注入共享 `ReplayGuard`。
- **数据边界**。不要将未经检查的客户端 `metadata` 直接交给 Python 入口。WSGI 仅透传符合条件的 `metadata.session_id`。原话、参数、历史和状态可能含敏感信息，应控制日志、模型请求和数据保留范围。
- **发布与回滚**。固定每轮使用的命名空间。用 `engine.snapshot()` 查看版本，`engine.reload(...)` 发布，`engine.rollback()` 回滚。多进程需要宿主协调更新。详见 [API](API.md#35-状态热更新多租户)。
- **反馈**。启用日志后保存 `result.turn_id`，待业务结果明确再调用 `engine.report_outcome(Outcome.EXECUTED, turn_id=result.turn_id)`。识别器返回 `execute` 并不说明工具已经成功。
