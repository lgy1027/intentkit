> **历史快照** · 本文记录当时的设计或实验。当前用法见 [项目首页](../../README.md) 和 [API](../API.md)。

# 多轮剧本失败归因（八场景，LLM 全量档）

> 历史记录：多轮失败归因记录，为当时快照，不随版本更新；现状见 [PIPELINE.md](../PIPELINE.md) 与 [API.md](../API.md)。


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

## v0.4 剩余失败归因（2026-12-15 复核）

### 口径与可复现性说明

v0.4 公布基线为 **236/320 = 73.8%**（失败 84 段；轮通过率
571/674 = 84.7%；`clarify_answer` 17/30、`compound_queue`
18/32）。但仓库内各场景 `results.json` 仍是最初 153/320
那轮的逐条明细，后续复测只在文档/P95 报告保留聚合数字，
没有保存 v0.4 的逐段预测。因此无法从已有 results 精确还原
公布基线的 84 个失败 ID。

为逐条归因，本次按同一口径（八场景、规则+LLM 全量档
`routing=off`、deepseek-flash、temperature 0、宿主实体投影
夹具）只复跑多轮：**235/320 = 73.4%**，轮通过率
569/674 = 84.4%，506 次调用、0 错误；按 kind 为
slot_fill 50/58、cancel 32/40、confirm_reject 32/40、
change_mind 28/42、topic_switch 30/42、reference 29/36、
compound_queue 16/32、clarify_answer 18/30。与公布基线差
1 段，`clarify_answer` +1、`compound_queue` -2，属于已知的
LLM 逐轮方差。以下对本次 **85 段失败逐条标一个主根因**；
占比和预期收益可按 84 段基线近似缩放，但不应把 ID 清单
冒充公布基线的精确失败集。后续每次公布基线应同步落盘逐段
预测（intent/action/slots/missing/trace），否则归因不可复现。

### 主根因分桶

| 主根因桶 | 数量 | 占失败 | 性质 | 可修复性 / 预期收益 |
|---|---:|---:|---|---|
| 规则快通道绕过 LLM 后槽位漏抽/误判 | 15 | 17.6% | 框架机制 | 高。规则命中但必填槽缺失、或近义/反义 margin 小时升级 LLM 补抽/复核，预计 +8~11 段 |
| 槽位抽取/跨轮继承未命中 | 14 | 16.5% | 框架机制为主 | 高。recent_entities 与已填槽跨意图继承、缺槽 LLM 补抽，预计 +7~10 段 |
| Schema 必填过严 / ID 解析契约 | 13 | 15.3% | schema/gold/宿主契约 | 中。title/name 可替代 ID、room/scene 默认或 soft、quantity=all 等；修正口径预计 +5~8 段，但不全是框架真实收益 |
| 意图误判 | 11 | 12.9% | 模型能力 + 状态粘性 | 中。负向边界、改口/指代时降低旧意图粘性，预计 +3~5 段 |
| 模糊首轮 clarify 后答案未恢复 | 7 | 8.2% | 框架机制 + 模型 | 中高。保留候选 pending、短答合并重判，预计 +3~5 段 |
| 复合句已拆仍因候选 margin clarify | 6 | 7.1% | 框架策略 | 高。已确认拆分时队头不再做二选一 margin clarify，预计 +5~6 段 |
| 动作策略口径 | 6 | 7.1% | 框架策略 / gold | 高。human 映射、槽值合理性校验，预计 +3~4 段 |
| 复合拆分/队列推进 | 5 | 5.9% | 框架机制 + 模型 | 中。confirm+下一项同轮推进、依赖型第二段保留，预计 +3~4 段 |
| 取消/改口状态转移 | 4 | 4.7% | 框架机制 | 高。取消+新意图、拒绝确认词优先，预计 +3 段 |
| 补槽后低置信重复 clarify | 2 | 2.4% | 框架策略 | 高。填齐后置信重估/不继承首轮低分，预计 +2 段 |
| gold 动作口径 | 2 | 2.4% | gold | 低。模糊句给出具体意图+clarify 本身合理，改 gold 才涨 |
| **合计** | **85** | **100%** |  |  |

按性质粗分：框架机制/策略约 53 段（62%），schema/gold/宿主
契约约 15 段（18%），模型意图理解约 11 段（13%），其余为
动作口径混合。**宿主投影缺失在本轮不是主因**：reference
失败 7 段中，关键轮已有 `context_entities` 或前轮槽位可用，
问题是框架没有稳定继承/使用，或旧意图粘性压过新意图；
office 类以 title 指代 task/document/event 而 schema 只认
ID，属于宿主 ID 解析契约未定义，而非投影字段没传。

首个失败轮的形态也支持这个判断：85 段里 41 段是意图正确
但因缺槽降为 clarify（gold execute/confirm → pred clarify），
另有 8 段意图与槽都齐仍 clarify。也就是说，剩余短板首先
是“槽位对齐 + clarify 策略”，不是单句意图分类本身。

### 各桶证据与代表案例

- **规则快通道绕过 LLM（15）**：office-24、home-13/15/20/23、
  med-15/18/26、trav-13/18、dev-17/26/29、fin-17、home-21。
  典型是规则以 0.91~0.96 置信命中意图，却抽不出明示槽位
  （「取消明天心内科的挂号」缺 department、「叫车去机场，
  我在三里屯」pickup/dropoff 全空、「给妈妈打电话」缺
  contact），随后直接 clarify，不再让 LLM 补抽。home-21
  更危险：规则把「解锁大门」判成 lock_door 并 execute，
  unlock_door 候选 0.87 紧随其后。规则档的价值是降本，
  但“意图高分、槽位为空”不应视为可绕过主后端。
- **槽位抽取/继承（14）**：ecom-05 首轮 order_id 未保留；
  ecom-29 第三轮 order_id 丢失；fin-27 已投影 stock_name=茅台
  仍缺槽；home-06/30 room 未继承；trav-20/21 city 未从
  上海/成都上下文继承；med-23 medicines 未合并布洛芬+阿司匹林；
  trav-22 flight_no、trav-25 from/to_currency、asst-23 query、
  dev-07 instance_type、fin-08 term、office-09 recipient
  均为明示或上下文可得信息未落槽。
- **Schema 必填/ID 契约（13）**：office-06/07/10/11 只有
  title、没有 task/document/event ID，gold 却期望 confirm；
  home-08/17/32/33/35 未说 room 就期望 execute；
  asst-20 未说出发城市、fin-24「全部」未映射 quantity。
  这类要么 schema 应允许 title/name/默认上下文，要么宿主应
  提供解析结果；框架单独硬猜 ID 不安全。fin-33/35 相反：
  买基金缺 fund_name+amount、存定期缺 amount+term，
  gold 仍标 confirm/execute，框架 clarify 更合理，不应为
  涨分放宽高风险/必填门控。
- **意图误判（11）**：ecom-08 退款判取消订单，office-13/30/31
  旧意图粘性，home-07/27 调温仍判开空调，home-09 换歌判
  暂停，asst-13 改期仍新建日程，med-12 预约疫苗先判查预约，
  trav-34 已投影订单仍 fallback，ecom-37 查订单判 list_orders。
- **模糊 clarify 恢复（7）+ 重复 clarify（2）**：见下节。
- **复合 margin clarify（6）**：见下节。
- **动作策略（6）**：ecom-23/med-39 transfer_to_human 给
  execute、med-21 急症给 confirm 而非 human；ecom-07 把订单号
  数字抽成 rating=112233 后 execute，asst-08 把「一笔」的
  “一”抽成 amount=1 后 execute。槽值范围/来源校验能直接
  拦住后两类。fin-14 apply_loan 槽齐且 medium 风险，
  gold 标 clarify，属口径差。
- **状态转移（4）**：office-17「不用订了，改线上会了」被
  CANCEL_AND_SWITCH 成新建日程；asst-25「金额不对，先别付」
  被判 FILL_OR_CORRECT 继续 confirm；med-13「不改了」仍
  执行改期；dev-11「别重启了，先看它日志」只取消不切换。
- **gold 口径（2）**：home-40「放那个」判 play_music+clarify、
  asst-39「给张三发一下」判 send_message+clarify，gold 要求
  intent=None+clarify。产品语义上具体意图+追问并不差。

### clarify_answer 专项（公布 17/30；复核 18/30）

复核失败 12 段，主因不是“用户回答后槽抽不出”一类，而是
三段链路分别断裂：

1. **首轮太模糊，候选没有形成可恢复 pending（6）**：
   home-36「客厅灯」、home-38「电视」短答被判 unknown；
   med-38「我不舒服」、med-40「帮我看看这个药」首轮直接
   fallback 而非 clarify；trav-39「帮我订票」候选
   book_flight 0.42/book_train 0.36 后 fallback，次轮又被
   search_flights 抢走；trav-40「退一下订单」及「酒店订单
   H88210」两轮都 fallback。框架需要把低置信候选集作为
   clarify pending 保存，下一轮短答与候选合并重判，而不是
   只保存已确认的单一 pending intent。
2. **答案已填齐仍重复 clarify（2）**：home-37「空调，26度」
   槽齐但继承首轮 0.62 置信；dev-39 alert_id 已填仍以
   0.62 追问“你是想 acknowledge_alert 吗”。补槽完成应
   触发置信重估，至少不能原样继承模糊首轮的低分。
3. **口径/动作差（4）**：home-40、asst-39 是具体意图+
   clarify 与 gold None+clarify 之差；ecom-37 是
   query_order/list_orders 边界；med-39 是 human 映射。

因此 clarify_answer 的可修复空间主要在候选 pending 与
填齐后置信重估，预计可回收 5~7 段；只调 LLM prompt
解决不了短答无上下文的问题。

### compound_queue 专项（公布 18/32；复核 16/32）

复核失败 16 段，真正“队列推进坏掉”只有一部分：

1. **已拆分/意图明确，却被 margin 策略降为 clarify（6）**：
   ecom-36、office-33/35/36、dev-36 队头意图正确、槽齐，
   仍问“你是想 A 还是 B”；home-34 锁门/离家模式候选接近
   也先 clarify。复合句的第二意图不是歧义证据；一旦拆分
   成立，队头应按自身 action 执行/确认，不能再用候选
   margin 把整段卡住。这是 compound_queue 最便宜的收益。
2. **Schema 必填与 gold 期望冲突（5）**：home-32/33/35
   缺 room，fin-33/35 缺关键金额/标的。尤其 fin 两条不应
   放宽门控；home 三条则取决于产品是否允许默认房间。
3. **拆分/推进/依赖（5）**：fin-34「冻结卡查流水」漏拆且
   顺序反转；asst-36 两段都判 get_news；asst-35
   「确认下单，账也记上」只执行队头、未推进第二项；
   office-34 片段槽位在拆分后丢失；dev-38「部署等它跑完」
   是依赖等待，gold 期望 deploy_service+clarify，框架判
   view_ci_pipeline+execute。

结论：compound_queue 低分不等于队列状态机整体失效。
先修 margin 策略可望 +5~6 段；再修 confirm+下一项推进与
片段槽保留 +2~3 段。剩余主要是 schema/gold 与无连接词
复合句的模型拆分能力。

### 修复优先级与预期

按收益/风险排序（收益为整段数，彼此有少量重叠，不能简单
相加到上限）：

1. **复合已拆分时取消队头 margin clarify**：+5~6，低风险。
2. **规则命中但缺必填槽/反义近义时升级 LLM**：+8~11，
   代价是部分请求多一次调用；保留规则零槽高置信直达的
   边界需用单轮集回归。
3. **槽位继承池统一化**：recent_entities、已执行槽、pending
   槽跨意图按槽名/同义族继承，缺槽时 LLM 补抽：+7~10。
4. **clarify 候选 pending + 填齐置信重估**：+5~7。
5. **human 映射与槽值合理性校验**：+3~4，低风险。
6. **取消/拒绝/改口状态转移收紧**：+3。
7. **Schema/ID 契约与 gold 修正**：账面 +5~8，但应单独报告，
   不与框架机制收益混算；fin-33/35 这类 gold 不应改框架迁就。

只做 1~3，预计整段从约 236 提升到 **256~263/320
（80%~82%）**；再做 4~6，有望到 **264~275/320
（82.5%~86%）**。这些是基于本次 85 段失败的工程估算，
不是保证值；每项落地后都应复跑多轮并保存逐段预测，
同时回归单轮准确率、unknown 召回与高风险漏确认。

## v0.4.1 机制补丁验收（2026-12-15）

只做 Gemini 定稿四项（clarify 候选入 pending、复合 margin 豁免、
规则升级 LLM 通用门禁、槽位继承池统一），砍 human 映射与
取消改口收紧。逐段预测落盘
`examples/validation/results-v041/predictions.jsonl` + `summary.json`
（`examples/validation/run_acceptance.py`，routing=off，
deepseek-flash，temperature 0）。

多轮（320 段）多轮复跑（LLM 方差 ±3 段）：最佳 256/320
（80.0%，clarify_answer 24/30、compound_queue 20/32、漏确认 0、
0.763 调用/轮）；最新一轮 253/320（79.1%，clarify 23/30、
compound 21/32、漏确认 0、0.739 调用/轮）。基线 236/320、
约 0.75 调用/轮。验收线 256 处于方差带内，未稳定越过。

单轮（256 分层样本，`examples/benchmark_fc.py` ik_full/ik_routed）：
严格与任务准确率均 0.965（247/256），unknown 30/32，高风险
拦截 61/64，误执行 0。P95 全量 2.86~3.66s（线 3.2s，方差
跨线），两级 4.21~6.06s（线 5.0s，方差跨线）。调用/请求
全量 1.02（基线 0.93，+0.09）、两级 1.83（基线 1.73，+0.10），
超过 +0.05 预算——规则升级门禁的代价，多轮口径则持平
（0.739~0.763 vs 0.75）。

全量单元测试 401 过（含新增 `tests/test_v041_mechanisms.py` 14 项）。
合成数据边界不变；v0.4.1 未推送。
