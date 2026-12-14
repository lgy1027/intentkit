# 多意图复合请求：调研与设计

## 调研结论

主流做法分三类：

1. **多标签分类**（学术界主流，MixATIS / MixSNIPS 基准）：模型一次输出
   意图集合 + 槽位标注。评估用 intent exact-match accuracy（意图集合
   全对才算对）、逐意图 F1、slot F1、sentence-level overall accuracy
   （意图+槽位全对）。问题：槽位归属容易串（日期是天气的还是机票的）、
   需要训练数据、和现有单意图契约/策略（确认、补槽、风险分级）不兼容。
2. **组合标签**（Rasa 旧式 multi-intent）：把 `intent_a+intent_b` 当一个
   新标签训练。组合爆炸，且识别出两个标签不等于两个请求都被处理——
   后续动作怎么走还要另行定义。Dialogflow 本质单意图，复合请求靠
   follow-up / webhook 自己拆。
3. **拆分 + 逐个处理**（DialogUSR 等 utterance splitting 研究、TESS 的
   parse-then-orchestrate）：先把复合话语拆成子请求，每段走单意图
   识别，再按序编排执行。复用现有全部机制（槽位、确认、风险、多轮），
   每段可独立评估、独立失败。代价：拆分错误会传导，需要校验兜底。

选型：**路线 3 拆分 + 队列**。理由：intentkit 的价值在契约+策略+
评估闭环，不在分类器；多标签要换后端且丢掉确认/补槽语义。拆分路线
规则路径可独立运行（连接词 + 每段可识别校验），LLM 后端逐段识别
自然受益，不需要改后端协议。

评估口径借鉴 MixATIS 的 exact-match + 逐意图 P/R，再加本框架特有的
action 序列正确率与高风险漏确认数（安全指标，必须为零）。

## 设计（已与 Li 确认）

### 契约

- `result.intents`: `list[SubIntentResult]`，每项含唯一 `id`（幂等键）、
  原文片段 `text`、intent/confidence/action/slots/slots_raw/
  missing_slots/clarify_question、`depends_on`（前置子意图 id 或 None）、
  `pending_slots`（等依赖结果填充的槽位）。
- `result.intent` 是第一个子意图；单意图请求行为
  完全不变（intents 只有一个元素）。
- 顶层 `action` = 队列中第一个需要用户介入的子意图的 action
  （clarify/confirm/human），没有则 execute（任一可执行）或 fallback。
  调用方按 intents 顺序执行 execute 项，遇到 clarify/confirm 项停下
  问用户；fallback 项是明示的未办成项，不静默丢弃。
- `metadata["unfulfilled"]`: fallback 子意图 id 列表。

### 拆分

- 强连接词：顺便 / 另外 / 还有 / 然后 / 接着 / 同时 / ；/ ;
  ——允许其中一段识别失败（fallback 项明示），其余照常。
- 弱连接词：再 / 并且 / 逗号+动词短语 ——要求每段都识别出意图，
  否则回退单意图识别（拆错宁可不拆）。
- 每段校验：识别结果 intent 非空、action 非 fallback、置信度达
  clarify 线。段数上限 4。
- 防过度拆分：「查一下天气和新闻」——「和」不是连接词，不拆；
  单意图并列宾语不产生假请求。段内仍含连接词时递归拆分（上限内）。
- 条件依赖（「如果明天不下雨就订票」）不做：含如果/要是/假如时不拆分，
  按单意图处理（通常 fallback 或主意图），规划逻辑归 Agent。

### 顺序与依赖

- 按说话顺序排队列，顺序执行（可预测优先于并行）。
- 槽位依赖：子句含指代标记（那班/那个/它/最便宜的/刚才的/上面的等）
  且有缺失槽位时，`depends_on` 指向前一子意图，缺失槽位进
  `pending_slots`。框架只标记排队，不解析依赖：Agent 执行完前置项后
  可通过 `metadata={"queue_fill": {子意图id: {槽位: 值}}}` 注入，
  或让用户在追问时回答。

### 队列推进与部分失败

- 队列状态存 `next_state["queue"]`（剩余子意图 + 当前项的单意图
  流程状态 + 已完成 id），签名机制整体覆盖。
- clarify/confirm 项阻塞队列：追问只问当前项（带 display_name 上下文），
  用户回复后推进到下一项；后续项的确认在轮到它时才问。
- 中间 fallback 项跳过、继续后面的，结果中明示未办成。
- 整句取消（「算了」）= 取消整个队列；确认拒绝 = 只取消当前高风险项，
  其余照常；话题切换（明确新命令）= 放弃队列，metadata 明示 dropped。

### 高风险

- 每个高风险子意图单独确认，不打包；确认话术只提该项。
- 确认被拒只取消它自己。
- 评估单独统计高风险漏确认数，必须为零。

### 评估

复合样本单独标注（`dataset_multi.jsonl`，`intents` 列表含每项
intent/slots/action），指标：子意图召回率、精确率（多重集匹配）、
整句精确匹配（意图序列+槽位全对）、action 序列正确率、
高风险漏确认数。单意图数据集与数字不受影响。

## 残余扫描探针（无连接词复合句）

无连接词复合句（「查一下我的订单AB123456把这单退了」）不进拆分器：
规则快通道命中查订单后直接 execute，退款被静默丢弃，LLM 后端连
被调用的机会都没有。这违反「不静默丢请求」，故加残余扫描探针
（`Engine(residual_probe=True)` 默认开，单次可关）：

- **触发**：单意图命中将 execute，或歧义 clarify（歧义可能其实是
  两个请求，如「查一下上海天气播报新闻」）；缺必填自由文本槽的
  clarify 不触发（残余大概率是槽位值）。
- **信号**：扫描未被主意图匹配跨度/槽位覆盖的残余文本，找另一
  意图（或同意图第二次出现，如「打开空调把灯关掉」）的强信号——
  示例子串、动词关键词、intent pattern、把字句动词词干
  （「把这单退了」的「退」不在任何关键词/示例里，靠词干映射到
  退款/退货/退掉同首字的 apply_refund）。名词关键词（天气/新闻）
  只在残余段本身是请求句式时可用。
- **校验**：信号给出切分点，两段逐段识别（有 LLM 后端时逐段走
  后端）；两段都识别有效、信号侧意图与信号一致、两侧都读作请求
  才接受拆分。校验失败的强信号降级为明示队列项：高风险且槽齐
  走 confirm（「你是不是还想申请退款？确认要执行…」），否则
  clarify（「你是不是还想X？」），槽位可按名从主意图继承
  （这单 → order_id）。确认拒绝只取消该项。
- **防误拆**：并列宾语（天气和新闻）、否定（不要退款）、槽位值内
  关键词（播放退款的歌）、修饰语（退款的订单）、主谓宾语
  （看看退款政策）、叙述句（投诉配送员态度不好、退款还没到账，
  查一下订单）都不拆。弱拆分同样要求每段读作请求。
- **验收**（规则后端）：三场景复合集各 2 条无连接词漏检全部检出
  （5 条拆分成功，退款 1 条降级 confirm）；子意图召回
  0.962 → 1.000，精确率 1.000，整句精确 0.923 → 1.000，
  action 序列语音/通用 → 1.000、垂域 0.885 → 0.962（余 1 条为
  gold fallback 与垂域 human 策略的口径差），高风险漏确认 0；单意图 accuracy/unknown
  不变（0.952/14、0.941/24、0.920/17），326 条单意图样本误拆 0；
  p50 延迟 0.068ms → 0.073–0.075ms（探针为规则扫描，命中才逐段
  识别）。反例集在 tests/test_residual_probe.py。

## 边界

- 不做条件依赖、不做依赖解析、不做并行执行编排、不做回滚/幂等
  执行（只给 id）；这些归 Agent 规划层。
- LLM 一次返回多意图的增强未做：逐段识别已覆盖。残余探针只在
  execute/歧义 clarify 时触发；主意图 clarify 缺槽、confirm 或
  fallback 时的无连接词第二请求仍可能漏检——此时用户已被追问，
  不是静默执行，属已知边界。词干信号要求唯一映射，多意图共享
  同一动词首字时不靠词干猜。

## 队头独立门控（2026-12-14，Gemini 对齐）

- 顶层 `intent/action/slots/missing_slots/clarify_question` 只看
  `queue[0]`：队头可 execute 时，即使队尾待 confirm/clarify，
  顶层也是 execute，队尾的确认/追问只挂在它自己的子意图上，
  不再污染队头（旧行为顶层取第一个阻塞项的 action）。
- 子意图带 `status`：`pending` / `in_flight`（已交付 execute、
  未收到完成信号）/ `completed` / `fallback`（明示未履行）。
- 队列深度封顶 3：超出项降级为明示 `fallback` 子意图并记
  `metadata["queue_overflow"]`，永不静默丢弃。
- `next_state["queue"]` 暴露 `remaining`（待处理长度）、
  `in_flight`（id 列表）、`depth`；`metadata` 同步
  `queue_remaining/queue_in_flight/queue_completed/unfulfilled`。
- 推进信号：宿主执行完后以空文本 + `metadata={"queue_done":
  [sub_id...]}` 或 `{"queue_advance": true}` 回报完成；用户说
  「看完了/接下来/继续」等推进语时，in_flight 项记 completed
  并推进到下一项。
