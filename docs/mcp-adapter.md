# MCP stdio 接入

在宿主可以访问当前项目和意图库的环境运行。先安装项目并通过宿主的密钥管理功能给子进程注入 `INTENTKIT_STATE_SECRET`。未配置或使用已知占位值时，适配器默认拒绝启动。

```bash
python -m intentkit.adapters.mcp --taxonomy examples/general-agent/intents.json
```

## 客户端配置

下面的配置假设客户端会把密钥传给子进程。按实际安装位置替换可执行文件和意图库的绝对路径。使用不继承环境的客户端时，在其安全配置中显式映射变量，不要提交带密钥的配置。

```json
{
  "mcpServers": {
    "intentkit": {
      "command": "python",
      "args": ["-m", "intentkit.adapters.mcp", "--taxonomy", "/path/to/intents.json"]
    }
  }
}
```

默认只用规则。若同时提供 `INTENTKIT_LLM_BASE_URL` 和 `INTENTKIT_LLM_MODEL`，命令行入口会启用主后端，向基础 URL 追加 `/chat/completions`。可通过 `INTENTKIT_LLM_API_KEY` 提供 Bearer 凭证。调用外部模型前确认数据范围。

## 两个工具

- `list_intents` 返回意图定义，不传参数。
- `recognize` 要求 `text`，可选 `state` 和 `history`。按会话保存 `next_state` 并在下一轮原样传回，按[六种动作](INTEGRATION.md)处理结果。

适配器只返回识别结果，不执行工具。命令行不启用粗筛和多意图模式。自定义后端、粗筛或多意图交接需要在 Python 中装配 `Engine` 后传给 `MCPServer(engine)`。

单行请求默认最多 1,048,576 个字符，`--max-line-chars` 可调整上限。协议测试覆盖初始化、工具列表、调用和状态传递，具体客户端仍需联调。
