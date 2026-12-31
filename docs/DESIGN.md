# IntentKit 架构设计

一次识别固定一个命名空间快照。Engine 负责调度，宿主负责存储会话、业务权限、执行和幂等。核心只依赖 Python 标准库。

## 请求如何流转

1. 入口解析命名空间，固定请求使用的快照，校验输入与状态。
2. 上下文处理器先判断是否在补槽、消歧或确认。新请求进入[识别流程](PIPELINE.md)。
3. 本地规则和主后端各自产生参数证据，随后共用继承、相对值解析和约束校验。模型抽取的片段须能在输入中核对。
4. 策略生成动作，最终授权检查可以降级。同步和异步入口共享收尾逻辑，检查重放、签发状态并记录日志。
5. 宿主按顶层动作分流。多意图交接不会直接执行子项。

## 模块职责

| 模块 | 职责 | 主要依赖 |
|---|---|---|
| `models.py` | 契约：`IntentSpec`/`SlotSpec`/`RecognitionRequest`/`RecognitionResult`/`Candidate`/`SubIntentResult`/`Action`，及 metadata 键常量 | 无 |
| `taxonomy.py` | 意图定义加载、校验和导入导出 | models、patterns、normalize |
| `engine.py` | 编排六步级联管线、输入守卫、state 封印、异步超时降级、日志发射 | 上下文、识别器、注册表、决策和状态模块 |
| `context.py` | 处理确认、消歧、补槽、取消和话题切换 | models、policy、slots、grounding、result、normalize、taxonomy、recognizers.base |
| `result.py` | 构建识别结果、槽位记录及签名前的上下文，处理同意图继承 | models |
| `authority.py` | 限制候选执行权限，统一检查最终动作 | models、policy、result、slots、taxonomy |
| `snapshot.py` | 构建不可变的 `NamespaceSnapshot` | models、taxonomy、state |
| `_registry.py` | 管理单个命名空间的快照发布、热更新和回滚 | importer、models、snapshot、taxonomy、按需加载 tools.enrich |
| `state.py` | `SessionState` 结构/版本 + 信封（ns/schema_hash/exp/nonce）+ `StateCodec` HMAC 签名/验签 + `ReplayGuard` 协议，state 的唯一拥有者 | 无 |
| `slots.py` | 按参数契约提取、校验和补充默认值 | models、language、normalize、patterns |
| `grounding.py` | 解析模型返回的参数，核对原文证据 | models、normalize、slots |
| `patterns.py` | 检查正则表达式风险并缓存编译结果 | 无 |
| `normalize.py` | 槽位类型规范化/抽取（中文数字/金额/日期时间） | 无 |
| `policy.py` | 决策策略纯函数 + `needs_confirm()` 高风险规则唯一出处 | models、taxonomy（UNKNOWN） |
| `importer.py` | 工具清单→意图定义草稿（group/category 透传、schema 容错） | models、taxonomy |
| `feedback.py` | 日志回流契约：`log_sink`/`Outcome`/日志默认关闭，启用时默认脱敏 | models |
| `recognizers/base.py` | 后端协议：`Recognizer`/`AsyncRecognizer`/`FastPathRecognizer`/`Calibrator`、`StageResult`、候选归一化 | models、taxonomy |
| `recognizers/rule.py` | 示例、关键词和正则打分，否定检测和分级封顶 | base、patterns、language、models、taxonomy |
| `recognizers/llm.py` | 结构化输出、提示词隔离、分类 | base、slots、grounding、feedback、models、normalize、taxonomy |
| `recognizers/plugins/` | BM25、Embedding、SetFit、决策模型、融合和级联 | base、models、taxonomy |
| `tools/` | 离线工具：enrich / evaluate / calibration / feedback | 运行时契约 |
| `adapters/` | 可选适配：dispatch、langgraph、wsgi、mcp；不 import 目标框架 | 运行时契约 |
| `semantic.py` | 子意图片段核验和显式引用解析 | models、grounding、slots、result、policy |

## 变更边界

- 增加意图先修改意图库。场景专有的规则写在参数契约、示例和数据里。
- 增加后端实现 [Recognizer 或粗筛协议](API.md#5-插件-spi)，避免在 Engine 内按供应商分支。
- 修改多轮合并逻辑时，同时验证正常补槽、同意图改口、跨意图切换和确认后的防重放。
- 调整风险策略时同时检查策略和最终授权。候选排序不授予执行权限。

## 注册表与状态

每个命名空间独立保存当前快照和最多五个历史快照。热更新在写锁内构建新快照，成功后发布，已进入的请求继续使用原快照。回滚会分配新版本号。新增意图在校准放行前受直接执行限制。

发布与回滚先调用支持 `prepare(taxonomy)` 的插件。准备失败时保留原版本。普通读取仍可使用已建好的旧索引。首次启动保持按需加载，显式预热不增加版本号。

Embedding 在同一个识别器内按工具文本复用已归一化的向量。索引与目录对象关联，目录仍被当前快照、历史快照或在途请求引用时，向量可能继续占用内存。插件还会保留最近一次构建的索引。删除工具后，当前目录不再召回它，历史索引的内存不必立即释放。进程重启需要重新构建。详见[部署与内存](INTEGRATION.md#本地向量模型部署)。

快照记录整个目录的结构哈希，签发会话时只计算当前引用的工具契约。补槽、待确认、消歧选项和参数继承都参与检查。无关工具更新不打断当前会话，删除相关工具或改变其风险、参数约束会重置状态。有效期、签名与重放规则见[多轮会话](MULTI-TURN.md)。宿主接入见[接入指南](INTEGRATION.md)，变更验证见[验证方法](VALIDATION.md)。
