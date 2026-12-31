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


## 本地向量模型部署

`EmbeddingRecognizer(embed)` 接收批量回调。输入为文本列表，输出为同顺序、同数量、同维度的有限数值向量。查询和工具定义必须使用同一编码器。首建索引可能一次传入全部工具文本，建议在回调内分批。若使用远程服务，在回调中设置请求超时，并确认工具描述、示例和用户输入可发送给该服务。

在仓库根目录完成[模型文件准备](VALIDATION.md#复现实验)后，可将下面的函数保存到本地脚本，传入已有的意图库和主后端。这里复用仓库评测脚本的编码器，安装 SDK 本身不会安装 examples 目录。

```text
from pathlib import Path
from examples.semantic_eval.benchmark_fusion import encoder
from intentkit import Engine
from intentkit.recognizers.plugins import BM25Recognizer, EmbeddingRecognizer, FusionRecognizer

def build_engine(catalog, backend):
    encode = encoder(Path("models/bge-small-zh-v1.5"))

    def embed(texts):
        return [v for i in range(0, len(texts), 4) for v in encode(texts[i:i+4])]

    fusion = FusionRecognizer([BM25Recognizer(), EmbeddingRecognizer(embed)])
    engine = Engine(catalog, coarse_retriever=fusion, recognizer=backend)
    engine.warmup()
    return engine
```

预热可放在应用接收流量之前。`reload(tools=tools)` 同步准备新索引，无需再次预热。高频变更时，将更新放到独立于用户请求的宿主路径，并记录发布耗时及首查耗时。

### 内存预算

以下为 Windows 单进程、Ryzen 9 8945HX、ONNX Runtime CPU 4 线程、200 个工具时的工作集实测，包含 Python、依赖、模型、索引和运行时缓冲。每个批量配置在独立进程测量。批量指编码器一次处理的文本数，不是并发请求数。

| 每批文本数 | 预热前 | 查询后 | 连续 6 次热更新后 | 进程峰值 |
|---:|---:|---:|---:|---:|
| 4 | 167.1 MiB | 257.5 MiB | 294.4 MiB | 301.2 MiB |
| 32 | 166.6 MiB | 506.2 MiB | 541.3 MiB | 548.2 MiB |

模型文件约 90.39 MiB。一次独立测量中，加载依赖后进程工作集为 61.1 MiB，加载模型后为 161.7 MiB。该工具集的 float32 索引矩阵约 6.83 MiB。磁盘大小、单个矩阵大小和进程峰值各有不同用途。

内存较紧时可从每批 4 条开始实测。多进程可能分别加载模型，历史快照也会持有索引。以上仅为单机观测，容量规划还要测目标环境下的并发、最长输入、预热和连续更新峰值。
