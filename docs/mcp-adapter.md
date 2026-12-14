# MCP 适配器:对接 Hermes / OpenClaw 等 MCP 客户端

软接入:把 intentkit 包成 stdio MCP server,宿主 Agent 在配置里注册后,
主模型可以调用 `recognize` / `list_intents` 两个工具。调不调用、听不听
结果仍由主模型决定——适合先验证意图层价值;要做硬路由(clarify 短路、
execute 限工具),走宿主的插件 hook,那是下一步。

## 启动命令

```bash
PYTHONPATH=/path/to/intentkit/src python3 -m intentkit.adapters.mcp \
    --taxonomy /path/to/intentkit/examples/general-agent/intents.json
```

默认只有规则后端(零成本、零依赖)。要加 LLM 主后端,给 server 进程设
三个环境变量,任意 OpenAI 兼容接口都行(DeepSeek / 通义 / 本地 vLLM):

```bash
INTENTKIT_LLM_BASE_URL=https://api.deepseek.com
INTENTKIT_LLM_MODEL=deepseek-flash
INTENTKIT_LLM_API_KEY=...        # 只进 server 进程环境,不经工具参数
```

## 客户端配置(通用形状)

Hermes、OpenClaw 等 MCP 客户端的配置字段名随版本变化,按你装的版本
文档对号入座;要填的内容就是这三样:command、args、env。

```json
{
  "mcpServers": {
    "intentkit": {
      "command": "python3",
      "args": ["-m", "intentkit.adapters.mcp",
               "--taxonomy", "/path/to/intentkit/examples/general-agent/intents.json"],
      "env": {
        "PYTHONPATH": "/path/to/intentkit/src",
        "INTENTKIT_LLM_BASE_URL": "https://api.deepseek.com",
        "INTENTKIT_LLM_MODEL": "deepseek-flash",
        "INTENTKIT_LLM_API_KEY": "..."
      }
    }
  }
}
```

## 工具契约

- `recognize {text, state?, history?}` → 识别结果 JSON:intent(null =
  unknown)、slots、confidence、action(execute / clarify / confirm /
  fallback / human)、clarify_question、next_state。
  调用方每轮把 `next_state` 按会话存下来,下一轮原样传回 `state`——
  框架无状态,多轮补槽("想听歌"→"晴天")靠这个。
- `list_intents {}` → 意图清单 JSON,给调用方建意图→工具映射表用。

**state 安全(生产必须)**:`state` 是宿主模型填的工具参数,属于不可信
输入。给 server 进程设环境变量 `INTENTKIT_STATE_SECRET=<随机长串>`,
`next_state` 会带 HMAC 签名,伪造/篡改的 state 会被整包丢弃,伪造的
`pending_confirm` 无法绕过确认直接执行高风险意图。

## 边界

- 工具执行、回复生成、多步规划都在宿主那边,框架只出决策;
- 换场景 = 换 `--taxonomy` 文件,不改代码;
- 还没在真实 Hermes / OpenClaw 上跑过:协议层(initialize / tools/list /
  tools/call / 多轮 state)有单元测试覆盖,宿主侧配置字段需按版本核对。
