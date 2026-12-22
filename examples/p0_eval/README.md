# P0 冻结评测集

264 条四类：单轮 68 / 槽位 66 / 多轮 54 / 闲聊 OOS 76（含 36 条近工具硬负例）。
异构表面（命令/疑问/口语/否定）+ 每 4 条业务用例一条确定性 ASR 扰动
（`perturb.py`：去标点/同音替换/填充/截断）。dev 30% / eval 70% 按 id 哈希
分层切分，**严禁用 eval 调参**；阈值类决策只看 dev。

- 数据集 sha256: `d317bcb9811d19e4a4bcb344e91efcd1b3de9fed3b8fe61b47ce23c59a784ded`
- 重建：`python3 build_dataset.py`（改模板即新版本，须重跑基线）
- 运行：`PYTHONPATH=src python3 run_eval.py --split eval --out results.json`
  （LLM 走 DeepSeek 连接器 helper，密钥不进仓库；16 工具，BM25 粗筛 +
  LLM 兜底，routing off 控制调用量）

口径：误执行 = execute 且意图错 / 本不该 execute / 期望槽位不符；
闲聊短路 = fallback 且该轮 0 次 LLM；补槽零 LLM = 多轮非首轮带期望
槽位且该轮 0 次 LLM。

吞答案（`fill_swallowed`，多轮非首轮期望槽位未填对）按主因拆两类，
轮次级互斥、合计等于总数：

- `clarify_answer_dropped`（P0 门控）：聚焦补槽吞答案——本轮给出的
  答案本身被丢弃/误绑，且失败的期望值未在前轮出现过。
- `first_turn_free_text_uninherited`（P1）：首轮自由文本继承缺口——
  失败的期望值首轮已说过但未抽取/未继承，后续轮无从落地；即使连带
  误绑本轮答案（如 multi-042 收件人未继承导致内容被绑到收件人），
  仍按主因归此类。

归属判定只看已存结果行（前轮期望槽位或期望值表面形出现在前轮
用户文本且不在本轮），离线重算，不改冻结数据集标签、不重跑 LLM；
表面形从未出现过的归一化值（如八→8 且前轮无标签）落入 P0 类。
当前结果：基线 `fill_swallowed=5`（clarify 0 / uninherited 5），
优化后 `=4`（clarify 0 / uninherited 4：multi-018 城市、multi-024
订单号、multi-031 提醒内容、multi-042 收件人），即剩余 4 条全为
P1 继承缺口，P0 聚焦补槽吞答案已归零。
