# 开源决策模型（Jev 对标）调研

日期：2026-12-15。基准：Jev top1 0.983 / direct 84.6%@0.997 / 647ms（外部 API）；
冻结 bge+逻辑回归头 0.844 / 49.5%@0.957 / 6.8ms。标定集每场景 39–43 个工具。

## 候选对比

| | Laya-multilingual | Julia-1 | GLiNER2.5-multi-Decide |
|---|---|---|---|
| 出品 | Convai Innovations | Supersonic Labs | Fastino |
| 底座 | mmBERT-base | mmBERT-small | mDeBERTa-v3-base |
| 参数 | 322M | 144.3M | 287M |
| 权重体积 | ~1.3GB FP32（808MB 下载口径见评测） | 550.5MiB FP32，仓库 612MB | FP32 ~1.15GB；社区 ONNX FP16 ~0.6GB |
| 中文 | 100+ 语言含中文；51 语言测试 45 可用；零样本弱，官方定位“微调底座非零样本引擎”，typed decisions 零样本近随机 | mmBERT 多语言含中文；无中文专项评测公开 | 多语言版，但自报 Fast Decisions 套件是英文，中文未评分 |
| 接口 | choice/score/noul；laya-serve 暴露 Jev 兼容 POST /v1/systemone，换 base URL 即可 | predict(state, questions) 同名接口；choice 限 2–20 选项 | classify_text 标签集打分；无 systemone 兼容层，需自写适配 |
| 选项上限 | 未见硬上限（上下文 1024 token 约束 criteria 总长） | **20**（我们 40 工具需分两批合并，概率不可直接比） | ONNX 导出 marker 数可变；512 token 上限，40 个中文描述可能超长需分批 |
| 部署 | pip install laya，需 PyTorch；CPU 延迟有 49s/条的差评与官方 193–464ms 并存 | 需 PyTorch/transformers；CPU 可跑 | **ONNX FP16 可用现有 onnxruntime，零新增重依赖** |
| 许可证 | Apache-2.0 | Apache-2.0 | Apache-2.0 |
| 维护 | 活跃（0.5 版、多模态引擎）但版本变动快、文档与实现有漂移 | 2026-09 发布，仓库 2026-11 更新，单 checkpoint | 活跃，社区 ONNX/CoreML 转换多，下载量大 |
| 自报成绩 | 微调 checkpoint typed 0.766；零样本 0.362 | typed decisions 73.15%（Jev 参考 72.70%），choice 71.33% | Fast Decisions exact-match 56.7%（英文） |

## 判断

- 三者零样本中文效果都无可信公开数字，Jev 的 0.983 是合成集同源上限口径，开源模型大概率落在 0.65–0.85，价值在本地/免费/可微调，不在开箱打 Jev。
- Laya 接口最对路（systemone 兼容、现有 DecisionModelRecognizer 直接换 base URL），但要装 PyTorch（~800MB+）且 CPU 延迟口径冲突。
- Julia 最小，但 20 选项上限与 40 工具场景冲突，分批合并概率失真，作灰区消歧（Top-5 内）反而合适。
- GLiNER ONNX 部署最轻（已有 onnxruntime），但接口要自写、512 token 与标签描述长度要实测。

## 实测计划（待下载批准）

首选 GLiNER2.5-multi-Decide ONNX FP16（gia-uh 转换版，~0.6GB）：
抽样标定集 400 条（8 场景各 40 + 盲测 64 + unknown），标签用工具中文描述，
分批策略与概率合并方式在报告中注明，输出 top1/direct 占比精度/延迟与 Jev、冻结头同表对比。
备选 Julia-1（612MB + torch）作灰区 Top-5 消歧实测。

下载体积：GLiNER ONNX ~0.6GB / Julia 0.61GB+torch / Laya ~0.8–1.3GB+torch。等批准后执行。
