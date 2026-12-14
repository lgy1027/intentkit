# 多轮剧本失败归因（八场景，LLM 全量档）

基线：320 条多轮剧本，整段通过 153，失败 167。本文对 167 条逐条标注主根因（每条一个），数据来自 `examples/validation/*/results.json` 的 `dialogues_llm_full.failures` 逐轮明细，未复跑 LLM。

## 核心结论先行

1. **最大桶是 gold 口径问题，不是框架失败**：44/167（26%）是取消/拒绝轮 gold_intent 标原意图、pred=None+fallback 语义正确。扣除 gold 口径后，真实整段通过率是 (153+44)/320 = **61.6%**，不是 47.8%。
2. **多意图跨轮队列不是主要失败源**：compound_queue 桶 24/167（14%），真实失败中占 24/123（20%）。去掉队列相关失败，整段通过率 153→177/320（55.3%）；再扣 gold 口径为 221/320（69%）。队列有问题（见下），但砍掉队列解决不了多轮短板。
3. **真实失败 123 条中，状态机/框架逻辑 95 条（77%），模型能力 28 条（23%）**。Gemini 的判断成立：失败主要不在单句理解，在跨轮状态处理——但具体病灶是补槽抽取与 pending 状态吞句，不是队列本身。
4. **取消/确认拒绝机制本身基本没坏**：cancel_fail 真失效 6 条、confirm_reject_fail 1 条。cancel/confirm_reject 两类剧本表面通过率最低（7/40、11/40），几乎全是 gold 口径造成的假象。

## 分桶统计

| 根因桶 | 数量 | 占失败 | 性质 |
|---|---:|---:|---|
| gold_issue（gold 口径） | 44 | 26.3% | 口径 |
| slot_extract（槽位提取失败） | 37 | 22.2% | 多为状态机 |
| compound_queue（多意图队列） | 24 | 14.4% | 混合 |
| reference（指代消解） | 22 | 13.2% | 混合 |
| change_mind_pollution（改口污染） | 13 | 7.8% | 状态机 |
| other（action 映射/话题劫持等） | 11 | 6.6% | 状态机 |
| intent_misjudge（单句误判） | 8 | 4.8% | 混合 |
| cancel_fail（取消真失效） | 6 | 3.6% | 状态机 |
| confirm_reject_fail（拒绝真误判） | 1 | 0.6% | 状态机 |
| slot_format（槽位格式） | 1 | 0.6% | 状态机 |
| **合计** | **167** | 100% | |

按性质：状态机/框架 95（56.9%）、gold 口径 44（26.3%）、模型能力 28（16.8%）。

按剧本类型（通过/总数）：slot_fill 45/58、topic_switch 25/42、change_mind 23/42、reference 18/36、clarify_answer 17/30、confirm_reject 11/40、compound_queue 7/32、cancel 7/40。后两类低通过率的主因分别是队列推进与 gold 口径，机制本身并非全灭。

## 状态组合冲突占多少

把「pending 状态与另一机制交互」单独看（补槽×改口、补槽×话题切换、队列×确认、指代×确认词被吞等），约占真实失败的三分之一，典型形态：

- **pending 补槽吞整句**：待补槽状态把改口/新话题整句填进单个槽并执行旧意图（asst-20「放首周杰伦的歌」填入 from_city；office-19 话题切换整句填 keyword）。
- **取消捷径吞后半句**：「别重启了，先看日志」「不查了，取消订单」取消词触发 fallback，新意图一并丢失（dev-11/12、ecom-11、office-10/11）。
- **队列头被队尾污染**：低风险队头被高风险队尾连带门控成 confirm/clarify（asst-33、fin-31、med-33、office-36，共 4 条）。
- **确认词被 clarify 吞**：指代未绑定先 clarify，用户说「确认取消」被当槽值填入（med-30/31/32）。

## 各桶代表案例

### gold_issue（44）
- asst-14：「算了,不订了」pred=None/fallback，gold=book_flight/fallback。语义完全正确，仅 intent 标注口径。
- trav-09：改口后用户确认「订吧」，pred=execute，gold 仍标 confirm。
- fin-14：必填槽齐、medium 风险，pred=execute 符合策略，gold 标 clarify 与 schema 不一致。

### slot_extract（37）
- dev-07：「华东区 4c8g 一台」抽成 count=4、region=「华东区 c8g 一台」，混合槽抽不全。
- office-03/37：leave_type=年假在 slot_fill、clarify_answer、change_mind 三类剧本反复漏抽，枚举槽填槽逻辑系统性缺口。
- ecom-02：首轮 order_id 未保留，次轮地址被填入 order_id。
- 共性：失效点多在规则层/pending 填槽启发式，明示信息（department、to/subject、枚举值）没抽出，必填缺失时也没升级 LLM 补抽，直接 clarify。

### compound_queue（24）
- 漏拆（模型）：home-33「关电视关灯」只拆出关电视；dev-36/38、med-34、office-35 类似。
- 队列不推进（状态机）：home-31 拆对但次轮 fallback；ecom-34 确认后未推进到第二项；trav-36 确认后仍停在队头。
- 队头污染：见上 4 条。

### reference（22）
- 工具结果实体未入上下文：fin-28/29/30「这个金额/它」指向账单/积分结果，金额未进 state；ecom-30/31 需搜索/订单列表实体。
- 序数指代无列表状态：asst-32「第一个已经做完了」、office-32。
- 澄清短答未合并：home-36/38「客厅灯」「电视」未与上轮动作合并而 fallback。

### change_mind_pollution（13）
- home-08：待补 room 状态吞改口句，整句填入 room 执行旧意图。
- asst-13：改口后旧 end_at 残留、新时间抽错。
- office-13：「还是派给王五」被上轮 create_task 粘住，title 污染。

### cancel_fail / confirm_reject_fail（7）
- trav-18：待补槽吞「取消吧」，填入 pickup/dropoff 并 execute 旧意图——最危险的一条。
- ecom-28：「不换了」未被 confirm 状态拦截，被重路由 execute。
- med-16、office-17：confirm/clarify 状态下取消未触发打断。

### other（11）
- human action 映射缺失：med-21 急症、med-39/ecom-23 转人工意图正确但 action 给 confirm/execute 而非 human。
- 槽齐不推进：ecom-04、dev-39 必填齐备仍 clarify。

## 对「砍队列」建议的评估

数据不支持把队列当主因砍掉：队列桶 24 条里漏拆（模型）与不推进/污染（状态机）约各半，且 compound_queue 类剧本 32 条只过 7 条是设计上最难的一类。更划算的修复顺序：

1. **修 gold 口径**（取消/拒绝轮 intent 豁免或标 null）：零代码风险，整段通过率口径从 47.8% 修正到 61.6%。
2. **pending 填槽升级 LLM 补抽**：必填槽缺失且规则抽不出时走 LLM，治 slot_extract 最大真桶。
3. **pending 状态吞句防护**：补槽/取消捷径前先探新意图强信号（残余探针思路复用），治状态组合冲突。
4. **工具结果实体入 state**：宿主回填结果摘要，治 reference。
5. **队列队头独立门控**：低风险队头不被队尾高风险连带 confirm/clarify。

## 修复后复测（2026-12-14，Gemini 对齐四项）

四项修复：① gold 口径（取消/拒绝轮 gold_intent=None+fallback，
53 轮标注修正；另 trav-09 确认肯定轮 gold 改 execute）；
② Pending 四态裁决器（启发式填槽残余覆盖率 >60% + 短输入 +
无特征词才快通道，取消纯度检查，未过升级 LLM
FILL_OR_CORRECT/CANCEL/SWITCH_INTENT/CANCEL_AND_SWITCH，
origin_text 入 pending 供合并补抽）；③ 队列队头独立门控
（顶层只看 queue[0]，深度封顶 3，in_flight/remaining 暴露，
queue_done/queue_advance 推进信号）；④ 结果实体入 state
（context_entities 投影 type/value/display，recent_entities
定容 10 FIFO，喂指代消解）。

基线核对：用存储的旧预测对修正后 gold 重算，真实基线为
**194/320 = 60.6%**（归因估算 61.6%/197 段中 3 段另有失败轮，
以重算为准），旧口径 153/320。

复测（规则+LLM 全量档 routing=off，只跑多轮，573 次调用）：

| 场景 | 旧口径 | 修正基线 | 复测 |
|---|---:|---:|---:|
| ecommerce | 12 | 20 | 28 |
| office | 10 | 18 | 23 |
| smart_home | 20 | 20 | 21 |
| finance | 29 | 29 | 29 |
| assistant | 18 | 28 | 31 |
| medical | 18 | 23 | 24 |
| travel | 22 | 27 | 30（含 trav-09 gold 修正）|
| devops | 24 | 29 | 32 |
| **合计** | **153/320** | **194/320 (60.6%)** | **218/320 (68.1%)** |

轮通过率 546/674 = 81.0%（trav-09 修正后 547/674）；
漏确认 0。单轮规则层逐场景与存储基线一致（0.455–0.583，
合计 0.515），未劣化；单轮 LLM 档未重跑（控制调用量，
pending/队列改动不触及单轮分类路径）。

按 kind：slot_fill 50/58、cancel 32/40、confirm_reject 30/40、
topic_switch 30/42、change_mind 29/42（含 trav-09）、
clarify_answer 18/30、reference 17/36、compound_queue 12/32。

剩余 102 段失败分桶（首个失败轮）：
- 意图对、槽未齐降 clarify：63（execute→clarify 33 +
  confirm→clarify 30）——最大桶。含必填槽口径过严、枚举值
  语言不一致（leave_type annual/年假）、指代实体不在 state
  （宿主未投影结果时框架不编造）、复合句第二段槽缺失。
- 意图误判：约 25（近义混淆、reference 序数、compound 拆分）。
- 动作口径差：约 14（human vs execute/confirm、clarify vs
  fallback 等策略口径）。

下一步候选（待与 Gemini 复盘）：必填槽分级（可后补槽不阻塞
confirm）、枚举值双语归一、reference 实体由宿主投影的接入
规范、compound_queue 推进语覆盖。

## 第二轮收尾复测（2026-12-14，Gemini 复盘后）

四项：①枚举双语归一（importer 解析 schema 标签/描述配对 +
enrich 生成 `choice_aliases`，八场景缓存 taxonomy 以
`enrich_choice_aliases` 批量补齐 648 条别名/79 个枚举槽，
8 次调用；抽取/校验/grounding 先归一到 code，prompt 以
`annual(年假)` 对照呈现）；②Importer 必填槽分级
（`reason/remark/note` 类与带 `default` 字段导入为
`soft_required` 非阻塞，default 槽位补全时填入；八场景工具
无此类必填字段，soft 计数为 0——该项对本验证集无数字贡献，
是面向真实工具集的导入期防呆，confirm 门控未放宽）；
③reference 宿主投影诊断（见下）；④compound 跨子句共享实体
继承（同名 → 槽名族 date/start_date、city/to_city 唯一值 →
前段原话抽取，补齐后高风险仍 confirm）。

复测（规则+LLM 全量档 routing=off，只跑多轮，574 次调用）：
整段 **224/320 = 70.0%**（上一轮 218/320 = 68.1%），轮通过率
554/674 = 82.2%（81.2%），漏确认 0。按 kind：slot_fill 50/58、
cancel 33/40、confirm_reject 33/40、change_mind 30/42、
topic_switch 28/42、reference 18/36、clarify_answer 17/30、
compound_queue 15/32（12/32 → 15/32）。单轮规则层合计仍
0.515，未劣化。注：LLM 档逐轮有方差（office 单场景
23 → 28），+6 段含方差成分，不全是机制收益。

reference 投影诊断（36 条 reference 剧本、46 个指代轮）：
宿主不投影时必填槽填齐 18/46，模拟宿主以
`context_entities` 投影工具结果后 38/46，意图识别同为
41/46——指代短板主要是宿主投影缺失，不是框架机制；
投影后部分 gold clarify 轮合理变为 confirm/execute，
故不并入整段通过率口径。

## 宿主实体投影并入夹具后的新基线（2026-12-14）

reference 诊断结论落地为夹具：36 条 reference 剧本的指代轮
补上宿主投影 `context_entities`（工具结果行投影为
{type,value,display}，type 对齐下游槽名），9 条原 gold
clarify 轮因投影填齐必填槽改为 execute（devops 5 条、
trav-33/35）/ confirm（trav-31/34，高风险）。

复测（规则+LLM 全量档 routing=off，只跑多轮，584 次调用，
prompt 3.19M tokens）：

| 口径 | 整段 | 轮通过率 | reference | 漏确认 |
|---|---:|---:|---:|---:|
| 补投影前（第二轮收尾） | 224/320 = 70.0% | 554/674 = 82.2% | 18/36 | 0 |
| 补投影后（本轮新基线） | **232/320 = 72.5%** | 567/674 = 84.1% | 27/36 | 0 |

按场景：ecommerce 31、office 26、smart_home 21、finance 32、
assistant 33、medical 26、travel 30、devops 33（各 /40）。
按 kind：slot_fill 50/58、cancel 32/40、confirm_reject 33/40、
change_mind 30/42、topic_switch 29/42、reference 27/36、
clarify_answer 17/30、compound_queue 14/32。

注：+8 段含 LLM 逐轮方差成分（compound_queue 15→14、
topic_switch 28→29 等非 reference 类亦有波动），reference
18→27 是投影的机制收益主体。剩余 9 条 reference 失败多为
意图误判/槽继承未命中（ecom-30 第一款→fallback、trav-34/35
指代轮 fallback、office-30/31 意图串话），非投影缺失。
