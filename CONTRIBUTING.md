# 参与 IntentKit 开发

从[架构设计](docs/DESIGN.md)和[识别流程](docs/PIPELINE.md)了解模块边界。场景差异放在意图库、参数契约和测试数据里。核心运行时保持零第三方依赖，供应商调用由宿主回调或可选插件实现。

## 本地检查

在仓库根目录执行以下命令。

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
ruff check src tests examples/validation/probe_next_state.py
```

改动识别逻辑时补充回归测试，按[验证方法](docs/VALIDATION.md)运行快速和全量对照。报告意图、参数和动作差异，解释是否符合预期。只修改文档时可先运行 `python -m pytest tests/test_docs.py -q`。

## 维护文档

- 参数、默认值和返回值以 [API](docs/API.md) 为准。改动接口时更新对应用例和参数表。
- 多轮行为写入[会话指南](docs/MULTI-TURN.md)，模型与参数证据写入[识别流程](docs/PIPELINE.md)。其他页面用链接引用。
- 中英文首页的 Python 示例应能独立运行。示例只用合成数据，本地回调不访问外部服务。
- 旧方案和历史数据放入 [docs/archive](docs/archive/README.md)，注明适用范围。不要把历史指标当作当前验证结果。

## 提交检查

一个提交聚焦一个主题。核对 `git diff`、`git diff --cached` 和未跟踪文件。移动文档时提交新旧路径并修正引用。文档引用新脚本或测试时，确保文件已经随相关变更提交。

不要提交真实凭证、客户对话、生产日志、可重放会话状态、未授权数据、内部会议材料或本地模型缓存。安全问题按[安全策略](SECURITY.md)私下报告。
