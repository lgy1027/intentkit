# Changelog

本项目遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 格式，
版本号遵循语义化版本。0.x 阶段 API 可能有破坏性变更，会在此标注。

## [0.3.0] - 2026-12-14

首个开源打包版本。

### 新增
- 日志回流闭环：`log_sink` 记录、outcome 回传、疑似错误筛选、标注合并、enrich 示例回灌。
- 八场景真实验证（328 个工具、2142 条单轮、320 条多轮剧本）与修复复测，见 `docs/VALIDATION-8-SCENARIOS.md`。
- 高风险意图默认一律 confirm；多轮改口继承、指代、取消优先。
- enrich 分级门禁（full / guarded / exact / off）；意图分组两级路由（prompt token -45%）。
- 打包：LICENSE、CI、双语 README、sdist/wheel 构建。

### 破坏性清理（无向后兼容）
新项目，不背兼容包袱，删除全部兼容层：
- 旧导入 shim 与顶层 deprecated 名（离线工具只在 `intentkit.tools`）；
- 兼容别名（`IntentEngine` / `IntentRegistry` 等）；
- state 扁平镜像与旧格式升级（`next_state` 唯一格式 `{"v": 1, "context": {...}}`）；
- `metadata["rule_fast_path"]` 迁移（只认显式字段）；
- `EngineConfig` 双通道（Engine 配置只有显式关键字参数一条通道）；
- taxonomy 旧形状（未知字段一律加载报错）；
- frozen 插件。

## [0.2.0] - 2026-12-13

### 新增
- 通用 Agent、垂域客服两个参照场景（与语音助手共三场景，同一核心只换配置）。
- 工具清单导入器（MCP `inputSchema` / OpenAI function 风格 → 意图定义草稿）。
- Platt 置信度校准 + ECE 报告。
- 槽位类型与规范化（中文数字/金额/日期时间 → 工具可直接用的值）。
- 异步 API `recognize_async`（超时降级、取消传播）。
- 多意图复合请求（拆分 + 队列）与残余扫描探针（无连接词复合句不静默丢请求）。
- 换工具自动 enrichment（LLM 生成示例/关键词 + 自检门禁）。
- 架构解耦重构：Engine 拆分、快通道/校准协议化、state 结构化、离线工具拆包。

### 安全
- 全面审计 18 项修复：state HMAC 签名、确认整句匹配、补槽回 policy、
  槽位劫持防护、规则否定检测、正则 ReDoS 防护、LLM 输出校验与槽位
  grounding、prompt 注入隔离等。

## [0.1.0] - 2026-12-13

### 新增
- 契约（话语 + 上下文状态 → 结构化决策）与意图定义格式。
- 规则快通道 + LLM 主后端、上下文层（补槽/取消/切换/确认）、决策策略。
- 语音助手参照场景与 JSONL 标注集评估闭环。
