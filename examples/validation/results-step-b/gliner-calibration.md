# GLiNER2.5-multi-Decide ONNX FP16 实测（pilot 判定不达标，未跑正式 400 条）

日期：2026-12-16（云端 VM，4 核 AMD EPYC，无 GPU）
模型：`models-hf/gliner2.5-multi-decide-onnx/onnx/model_fp16.onnx` + `.data`（532MB，gia-uh 转换版）
脚本：`examples/calibrate_gliner.py --pilot`（cap=24 字标签截断，fmt=1，threads=4）
Pilot 样本：48 条 known（8 场景 × 6，与正式 400 条抽样不重叠，seed 固定）

## Pilot 结果

| 指标 | Pilot 实测 | 验收线 | 判定 |
|---|---|---|---|
| top1 | 0.479 | —（参考） | 远低于 SetFit 0.855 / 冻结头 0.844 |
| top5 | 0.729 | — | — |
| direct@精度≥0.95（最优阈值扫描） | 14.6% @ 精度 1.000（t≥0.25, margin≥0，n=48 小样本） | ≥62% | ❌ |
| direct@≥0.5/margin≥0.05 | 8.3% @ 精度 1.000 | — | — |
| 盲测 top1 | pilot 不含盲测，未测 | ≥0.68 | 未测（见下） |
| 延迟 P50 / P95 / P99 | 6997.7ms / 7875.0ms / 8569.7ms | P50 ≤25ms | ❌ 约 280 倍超标 |
| RSS | 起始 38MB → 加载后 632MB → 峰值 772MB，增量约 734MB | 增量 ≤200MB | ❌ 约 3.7 倍超标 |
| 每查询批次 / 序列长 | 2.00 批，seq_len 均值 408 | — | 40 标签需分 2 批编码 |

## 为什么不跑正式 400 条

验收是合取条件（direct、盲测、延迟、内存须同时达标）。Pilot 已证明延迟与内存两项以数量级超标，且这两项是模型/运行时固有属性（287M FP16 权重常驻 + CPU 无 FP16 MatMul kernel，onnxruntime 全程报 "Could not find a CPU kernel" 警告，走慢速回退路径），正式 400 条（按 pilot 速率约 47 分钟）不可能改变这两项结论。盲测 top1 因此未测——即使测出达标也无法通过验收。

## 口径与 caveat

- 标签用工具中文描述头句截断 24 字（全描述约 7000 字/场景，超 512 token 编码上限）；截断可能损失判别信息，top1 0.479 是此适配口径下的数字，不等于模型在原生短标签任务上的能力。
- 40 个标签分 2 批编码、跨批合并 logits 再 softmax，跨批可比性是适配假设，未验证。
- 即使只做灰区 Top-5 消歧（标签数降到 5、序列变短），权重常驻内存约 630MB+ 仍远超 200MB 增量线；延迟预计仍在秒级（未实测此配置）。
- INT8 量化理论上可把权重压到约 1/2–1/4 并可能走上 CPU 快速 kernel，但那是另一轮工程（需自做量化转换+精度复测），不在本次实测范围；按当前 FP16 ONNX 形态判定淘汰。

## 结论

GLiNER2.5-multi-Decide（FP16 ONNX，CPU）不满足 intentkit 灰区消歧的验收线：direct 14.6%（线 62%）、P50 7.0s（线 25ms）、增量 RSS 约 734MB（线 200MB）。与 Li「运行内存要小」的硬要求直接冲突。灰区路线应回落到 SetFit 前置 + Jev/LLM 灰区消歧 + 真实日志回流；若仍想试本地决策模型，Julia-1（144M，choice 限 20，适合 Top-5 灰区）或 GLiNER INT8 量化是仅剩的候选，均需单独一轮验证。
