# 垂域参照场景(客服/订单)

DESIGN-v1 §8 三个参照场景之一:高风险意图要确认、兜底转人工,
验证风险策略与评估。

- `intents.json`:10 个意图(打招呼/查订单/查物流/退款/取消订单/
  改地址/开发票/投诉/转人工/商品咨询);退款、取消、改地址标 high;
- 策略配置:`DecisionPolicy(fallback_action=Action.HUMAN)`——
  unknown 或低置信度不走通用兜底,直接转人工;
- `dataset.jsonl`:100 条标注(中文),17 条 unknown,12 条带 state
  的多轮样本(含 pending_confirm 确认回复、补订单号、话题切换);
- `run_eval.py`:规则后端评估,无外部模型依赖。

```bash
PYTHONPATH=src python3 examples/vertical-service/run_eval.py --errors
```

## 数字(2026-12-13,规则后端)

```
total=100 accuracy=0.920 slot_recall=0.875 (14/16) unknown=17/17
action_accuracy=1.000 (7/7)
actions: clarify=29 confirm=2 execute=46 fallback=4 human=19
confusion: query_order -> unknown x3,query_logistics/cancel_order/
           change_address -> unknown 各 x1,
           complaint -> query_logistics x1,transfer_human -> greeting x1
```

怎么读:

- **同源乐观**:与另两个场景一样,标注与定义同一作者,数字是回归
  基线。垂域真实日志的说法更散、情绪化表达更多,线上会更低。
- human=19:17 条 unknown + 2 条漏识别全部转人工,没有一条被硬套
  意图自动执行——垂域宁可转人工,不能错执行。
- confirm 只出现 2 次:多数高风险样本命中精确示例/多关键词,置信度
  过了确认线直接 execute。真实场景里确认门槛要靠校准后的置信度定,
  当前阈值仍是占位值。
- 2 条真混淆值得看:`投诉配送员态度不好` 被物流关键词抢走
  (complaint 与 query_logistics 同分),`人工客服在吗` 被 greeting
  的示例子串抢走。相近意图的边界要靠描述和示例拉开,LLM 后端
  处理这类语义边界比关键词可靠。
- 本场景还暴露并修了两个上下文缺口:等结构化槽位(订单号)时
  说"转人工"切不过去、等可选槽位(发票抬头)时直接放弃。
  修复在 `context.py`,语音场景数字不受影响。
