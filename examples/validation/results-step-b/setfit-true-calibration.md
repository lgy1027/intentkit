# 真 SetFit 实测（计划第 1 步）

日期：2026-12-15。方法：对比学习微调 bge-small-zh-v1.5 编码器
（MultipleNegativesRanking 式 in-batch negatives，CLS pooling，
epochs=3，lr=1e-5，batch=32 对，温度 0.05）+ numpy 逻辑回归头。
每场景仅用 taxonomy 种子示例（385–429 条，约 10/意图），剔除与
标定行重叠的种子（防泄漏，与冻结头同口径）。n=2168，known=1884。
脚本：`examples/calibrate_setfit_true.py`，逐行
`setfit-true-rows.jsonl`，日志 `setfit-true.log`。

## 结果对比（同口径）

| 指标 | bge 余弦 | 冻结头 | 真 SetFit | Gemini 预期 |
|---|---|---|---|---|
| top1 | 0.766 | 0.844 | **0.855** | 0.90–0.93 |
| Top5 召回 | 0.972 | 0.985 | 0.982 | — |
| direct@精度≈0.95 | 29.9%@0.950 | 49.5%@0.957 | **53.5%@0.956**（≥0.25/margin0.05） | 65–75% |
| direct@精度≈0.96 | — | — | 52.4%@0.963（≥0.25/margin0.10） | — |
| 盲测 top1 | 0.661 | 0.644 | 0.644 | 0.80–0.85 |
| 单条延迟 | ~8.6ms | 6.8ms | torch P50 11.5ms；ONNX P50 4.1ms | 7–10ms |

分场景 top1：ecommerce 0.884、office 0.888、smart_home 0.868、
finance 0.890、assistant 0.857、medical 0.845、travel 0.852、
devops 0.804、gemini-park-blind 0.644。
注：unknown 行 direct 误放行在 ≥0.25 档为 20 条（冻结头同档需另查），
OOS 拒识仍需显式 unknown 类/双阈值，未在本轮解决。

## 结论

真 SetFit 只比冻结头小幅提升（top1 +1.1pt、direct +4pt），
远未达 Gemini 预期（0.90–0.93 / 65–75%），盲测零提升。
合成种子（约 10/意图）对比学习的信息量有限，编码器微调
没有变出新语义；预期过乐观。是否加 epoch/lr、扩合成样本
（20–30/意图）再测，属超参/数据问题，需与 Gemini 讨论后再定，
不在本轮刷分。

## 成本与内存（硬要求：运行内存小）

- 训练依赖：`.venv-setfit` 1.3GB（torch 2.15.0+cpu 194.8MB wheel
  + transformers/onnx 等），仅离线训练用，不进运行时。
- 训练峰值 RSS 1.46GB（9 场景同进程累计；单场景约 1.1GB），
  CPU 1.5 核限额下每场景 139–181s。
- 推理（生产形态）：导出 ONNX（91MB 权重，与 bge 同体积），
  onnxruntime 单进程峰值 RSS **117MB**，单条 P50 4.1ms。
  torch 推理 RSS 约 1.1GB，不建议运行时用 torch。
- 模型缓存 `models-hf/` 183MB（含 HF 权重 + ONNX 导出），
  不入库。
