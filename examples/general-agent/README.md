# 通用 Agent 参照场景

DESIGN-v1 §8 三个参照场景之一:开放式请求、unknown 占比高、意图≈工具,
验证工具导入器与兜底。

- `tools.json`:模拟外部工具注册表(源头在 Agent 侧),10 个工具,
  故意混用 MCP 风格(`inputSchema`)与 OpenAI function 风格;
- `generate_intents.py`:用导入器从工具清单生成意图定义草稿,再人工补
  示例/关键词/风险(发邮件、订机票标 high)/槽位提示,写出 `intents.json`;
  工具清单变更后重跑即可,人工补的部分按意图名保留;
- `dataset.jsonl`:102 条标注(中文),24 条 unknown(约 24%,明显高于
  语音场景的 11%,是开放请求形态),10 条带 state 的多轮样本;
- `run_eval.py`:规则后端评估,无外部模型依赖。

```bash
PYTHONPATH=src python3 examples/general-agent/generate_intents.py
PYTHONPATH=src python3 examples/general-agent/run_eval.py --errors
```

## 数字(2026-12-13,规则后端)

```
total=102 accuracy=0.941 slot_recall=0.955 (21/22) unknown=24/24
actions: clarify=54 execute=18 fallback=30
confusion: web_search -> unknown x2,其余 4 个意图各 x1
```

怎么读:

- **同源乐观**:标注集与意图定义同一作者,0.941 是回归基线,不是
  线上预期。6 条错误全是漏识别成 unknown,没有认错意图。
- **clarify 占一半(54/102)是这个场景的真实信号**:通用 Agent 的
  必填槽位多是自由文本(搜索词、代码需求、邮件正文),规则后端抽
  不出来,只能追问。LLM 主后端一次调用同时抽槽位,才是这个场景
  的默认形态;规则后端在这里只是地板。
- unknown 24/24:画图、讲笑话、订酒店、打车等工具清单外的请求
  全部正确走 fallback,没有硬套意图——这是开放场景最重要的性质。

## LLM 后端同集对比(2026-12-13,DeepSeek deepseek-flash)

`PYTHONPATH=src python3 examples/run_eval_llm.py`

| 后端 | accuracy | slot | unknown | execute/clarify/fallback | 延迟 p50 |
|---|---|---|---|---|---|
| 规则 | 0.941 | 0.955 | 24/24 | 18/54/30 | 0.03ms |
| 规则+LLM | 0.961 | 0.955 | 20/24 | 40/42/20 | 1319ms |

- LLM 把所有意图召回拉满(R 全 1.0),execute 从 18 升到 40;
  代价是 unknown 被误套:4 条越界请求被认成 web_search/create_reminder
  (如"明天天气怎么样""红烧肉怎么做")。unknown 边界要在描述/阈值/
  校准上收紧,这是下一步最值得修的。
- clarify 仍有 42:意图认对但必填槽位没抽全,策略只能追问。
- 102 条中 77 条调用了 LLM(其余规则/上下文直接定),prompt 共
  57,648 tokens(约 748/次,意图清单占大头),completion 9,808。

### unknown 误套修复后(2026-12-13 第二轮)

改动:LLM 系统提示词加 unknown 判定标准(明确要求执行动作才选意图,
知识问答/咨询/闲聊填 unknown);web_search、create_reminder 描述写清边界。

| | accuracy | unknown | execute/clarify/fallback |
|---|---|---|---|
| 修复前 | 0.961 | 20/24 | 40/42/20 |
| 修复后 | 0.971 | 24/24 | 37/38/27 |

误套清零、所有意图 precision=1.0;代价是变保守:3 条边界样本被判
unknown("查一下这个单词的词源""找一下这本书的作者"标的是 web_search,
"看看机票价格"标的是 book_flight)。这类样本本质是意图边界定义问题:
查词源到底算搜索还是问答,应由 taxonomy 定义决定,而不是模型猜。
