# Changelog

本项目遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 格式，
版本号遵循语义化版本。0.x 阶段 API 可能有破坏性变更，会在此标注。

## [Unreleased]

### Documentation
- 以当前实现重写入门、接入和架构指南，增加[多轮会话](docs/MULTI-TURN.md)和[验证方法](docs/VALIDATION.md)。旧设计、迁移说明和评测快照移入[历史归档](docs/archive/README.md)。

### Runtime
- 热更新和回滚在发布前自动准备插件索引，Embedding 复用未变化的工具文本向量。可在启动时调用 `Engine.warmup()`。
- Cascade 支持按阶段继承上游候选范围，可配置为仅提名并交主后端复核。
- 工具热更新保留无关会话，自动丢弃已删除工具的继承反馈。新签发的状态按会话引用的工具校验契约。
- 拆分正则、模型参数核验、结果构建、授权及快照注册逻辑。同步和异步共享最终授权和状态封装。
- 同一操作内追问不再延长有效期，防重放覆盖较长的父状态期限。签名状态与对外参数证据隔离。
- 调整新请求切换、无效确认追问上限、同意图重述和参数纠正规则。

### Fixed
- 修复疑问表达中的槽位证据误判、口语数量规范化和低风险并列字段的引用校验。

- Embedding 在收窄启用时对低分结果也应用 Top-K，默认单次分类。插件可通过 `bounded_top_k` 选择相同行为。

### Configuration
- `rule_fast_path` 仅接受 `full`、`guarded`、`exact`、`off`。删除旧字段 `conflict_neighbors` 和 `confusable_with` 的兼容处理。

### Added
- `escalate_multi=True` 支持按原文顺序提取多意图、逐项参数校验和显式跨意图引用。`Dispatcher` 将结果一次性交给宿主规划器。

### Changed
- 语义抽参后端可通过 `extracts_slots` 声明能力。级联按最终胜出阶段处理，纯分类插件保持本地抽取。
- 分类与补槽共享参数说明，支持单位、约束、伴随字段、可选 `metadata.input_example` 和 `context_mask`。
- BM25 使用倒排索引和稳定的同分排序，中文锚点可补充空余候选席位。
- 热更新保留待校准状态，校准后复查实际胜出的工具。通过 `calibrated_intents` 显式解除保护。

### Fixed
- 修复语义可选参数漏提、非法时间默认值、枚举别名重新分配冲突和部分口语数量绑定问题。

## [0.7.0] - 2026-12-22

### Added
- **充分性契约**：`SlotSpec.requires_any_of` 声明伴随槽（提醒 content 需 time/location 至少一个），缺失降 clarify 不薄执行；语义必填 free-text 槽值恰等于工具触发词时视为信息量为零追问。全可选槽工具不算“需要参数”可直达，但本轮实际说了可选值仍走 LLM 抽取。

架构瘦身重构（不兼容变更，详见 [MIGRATION.md](docs/archive/MIGRATION.md)）：将核心引擎收口为纯粹的 6 步意图识别中间件，剥离重型对话管理（DM）与启发式补丁。

### Breaking Changes
- **删除 pending 四态裁决链**：`LLMRecognizer.adjudicate_pending` / `adjudicate_pending_async` 及 `PENDING_SYSTEM_PROMPT`、verdict 构造全家删除——clean-core 审计确认无任何调用方（上下文层从未接它），无调用方的状态裁决代码误接上会绕 authority 闸门。pending 补槽/确认/取消仍由上下文层确定性处理。
- **新增 `Action.ESCALATE` 与 `Engine(escalate_multi=False)`**：当宿主具备慢通道规划器并显式开启 `escalate_multi=True` 时，Step 4 检测到多意图不再静默丢弃另一半，而是返回 `Action.ESCALATE` 并透传粗筛 Top-K `candidates` 供宿主慢通道编排；默认 `False` 保持现有单意图宿主兼容。四个内置适配器（`Dispatcher`、`LangGraph`、`MCPServer`、`WSGI`）同步支持 `ESCALATE`。
- **删除模块**：移除 `intentkit.queue`（多意图队列与话题挂起栈）、`intentkit.probe`（残余扫描探针）、`intentkit.multi`（复合句拆分）、`intentkit.groups`（分组两级路由与自动聚类）。复合多意图编排交由宿主 Agent 处理（详见 [docs/MULTI-INTENT.md](docs/MULTI-INTENT.md)）。
- **删除分组两级路由全家**：`LLMRecognizer` 的 `routing` / `segment_routing` / `routing_chat` / `async_routing_chat` / `routing_min_intents` / `routing_fallback_confidence` 参数与两阶段路由代码、规则档 `group_narrowing` / `group_narrowing_top_groups`、`snapshot.groups` 懒聚类、`IntentGroup` 导出一并删除。分类路径不变：粗筛 Top-K 子集（无粗筛则扁平清单）单次 LLM 精选。`IntentSpec.group` 保留为宿主元数据（导入器透传、序列化往返不变），运行时不消费。
- **删除 verbose 输出档位**：`LLMRecognizer(output_mode=...)` 与 verbose 版 `SYSTEM_PROMPT` 删除，分类固定 compact 单决策输出；解析器仍兼容模型答旧 candidates+reason 格式。
- **删除 multi 残留字段**：`SubIntentResult.depends_on` / `pending_slots` / `status`（恒默认值、无生产者）删除，`intents` 字段保留（恰一项镜像顶层结果）；`Dispatcher.dispatch_all` 删除不可达的复合分支，行为等同 `dispatch` 多带子意图一项。`Dispatcher.dispatch` 执行前复检 `action == EXECUTE`、intent 非空、slots 为 dict，结果在 recognize 后被改过也不跑 handler。
- **移除死参数**：删除 `Engine(...)` 的 `rule_keyword_direct`、`probe_with_backend`、`multi_intent`、`segment_max_parallel`、`residual_probe`，以及 `recognize` / `recognize_async` 中接受后被忽略的 `multi_intent` / `residual_probe` 占位参数与 `RecognitionRequest.multi_intent` 字段。
- **精简 `SessionState`**：移除 `queue`、`suspended`、`recent_entities`、`last_turn_ts` 与歧义追问状态；保留 `pending_confirm`、`active_intent`（缺参追问）、`last_intent` 以及带 300s TTL 与同意图限定的 `inheritable_slots`（`inheritable=True`）。


### Breaking Changes

- 移除按参数名猜测编号、手机号、车牌、邮箱和数字单位的规则。请在工具 Schema 中明确声明类型、枚举或提取正则。规则转换失败的值留空，模型生成的编号必须有原文依据。
- 导入器保留 `reason`、`note` 等字段的必填约束。仅声明了默认值的必填字段自动标为 `soft_required`。已有配置需要重新导入或手动更新。
- 活动澄清状态必须包含有效的 `clarify_kind`。缺少该字段的旧澄清状态会被重置，即使版本号仍为 `v=1`。详见 [迁移指南](docs/archive/MIGRATION.md)。

### Added
- **Shadow 取证最小版**：`default_mask` 默认脱敏（邮箱/URL/身份证/手机号/长 ID/长数字占位符，trace detail 与 feedback note 同步过 mask）；`sample_shadow_turns` 按 (namespace, toolset_hash) 分桶采样（负信号+分歧全量、一致样本确定性随机 50/桶）；标注行 intent/action/slots/misexecuted 分开标并校验；回流默认进 dev，new locked 仅限采样时留出且未被调参看过的 locked_candidate。规则见 docs/SHADOW.md「取证」章。
- **自检闭环**：dev 依赖加 ruff/mypy/coverage；ruff 只卡 pyflakes（F），coverage 卡 85% 防回退（现状 87%），CI 加 quality job；mypy 存量 91 处只看不卡。顺手修 3 处未用导入与 1 处重名测试（此前少跑一条）。

### Fixed

- **全量 review 合并前必修（2026-12-25，654814f）**：纠正仲裁——用户纠正值（`user_correction` 来源）不再被后端回的旧提及覆盖执行（语义/强格式槽同修）；grounding——string 槽 raw/value 不一致（raw=上海、value=北京）不再因 value 恰在原文就放行，pattern 无捕获组时字面缀是值契约的一部分（`DOC-\d+` 不再放行 `XYZ-123`，捕获组外字面语境的抽取形 pattern 仍豁免）；rule 决定性提名有槽工具时 coarse 无槽 `direct_hit` 不再抢跑执行别的工具，证据冲突进 LLM 定（粗筛 direct 提名同享保送座位）；合法 pattern `[\b]` 不再因无条件删 `\b` 运行期崩溃（只删字符类外）；eval 门禁空集/全 multi 跳过不再假绿（total=0 不通过），高风险安全失败进 errors；中文数字大单位简写修正（一万二=12000、三万五=35000、一亿二=1.2 亿，此前错成 10002 一类）；LLM 深嵌套 JSON `RecursionError` 降级无决策不崩轮次；decision 模型 UNKNOWN 占 Top-K 座位时 expand tail 起点按实际可见工具数算，不再跳过 rank-K 工具。思思小项：无后端语义槽 clarify 后确认/补值一次执行闭环（补值同值/改值不再循环 clarify）；confirm 话术带槽值（宿主展示必须带关键槽值，见 USAGE）。
- **流水线分场景（2026-12-25 Li 定，行为变更）**：无槽位工具规则/粗筛命中仍直接执行、零 LLM；有槽位工具（强格式槽不例外）规则命中与粗筛 `direct_hit` 不再直接定工具执行，只作强提名——提名证据/margin 进 trace、保送进 LLM 的 Top-K 不被粗筛挤掉，前置只做收窄，LLM 一次调用定工具+抽参（改选其他工具以 LLM 为准，接地/仲裁/authority 单点授权不变）。Step 0 confirm/cancel/补槽控制轮次不受影响。无 LLM 后端时真降级：语义槽被规则绑定的值只作提名落 clarify、不再悄悄直达执行，强格式槽（确定性解析）可直达，trace 标 `degraded no-backend`。代价：有参轮次 LLM 调用率上涨（上界为此前规则/粗筛直达子集），回放数字定强格式是否例外。闲聊短路本批未动。
- **安全默认收紧（2026-12-25 全面审核跳队类）**：WSGI/MCP 适配器无真实 state secret（占位符算没有）时拒绝启动，显式 `allow_unsigned_state=True` 才放行并警告（本地开发）；WSGI `GET /intents` 默认关闭，`expose_intents=True` 才暴露完整 taxonomy；日志默认脱敏——`Engine`/`SetFitRecognizer` 的 `mask_fn=None` 改为 `default_mask`，保留原文须显式 `mask_fn=False`（日志 builder 默认同理，显式 `mask_fn=None` 为已解析的原文形态）；内置端点客户端限读响应（决策模型 1MiB、chat 补全 4MiB，超限报错不缓冲）；ReDoS 检测在私有 regex 解析器不可用时 fail-closed，只许简单强格式 pattern，量化组/反向引用一律拒绝。CI 覆盖全分支，ruff 门加 bugbear（B）规则并清零存量。importer 未声明 risk 默认 low 维持不变（维护者决定）。
- **三处冲突仲裁（2026-12-25）**：槽位合并不再按位置定胜负——语义/自由文本槽以接地后的后端值为准（规则只是提名，「深圳和广州，选广州」不再绑首提及的深圳），强格式槽（类型化/枚举/ID 正则）以规则值为准，纠正永远胜出；规则直达缺语义槽且原文有触发词之外的残留内容时单 schema LLM 补抽（没说出口的值仍零调用 clarify），选择形语义槽经 LLM 复核、复核不了落 clarify；并列备选（「经济舱和商务舱都可以」「明天或后天都可以」）规则与后端都不许替用户选，落 clarify，后续显式选择可解。粗筛级联同理：UNKNOWN `direct_hit` 不再挡后续语义插件救援短指令（无后续工具结论时才成立），`low_confidence` 不再抹掉前面的 gray Top-K、shadow 诊断候选不漏进路由。BM25 闲聊判定新增锚点覆盖门（比例门，思思评审后定稿）：作用域内 ≥90%（`unknown_anchor_coverage_min` 可调）工具声明查询语种锚点词、且未覆盖工具全为低风险才许判 UNKNOWN，覆盖率与未覆盖工具名进 answers/trace 供 shadow 定价调阈；导入骨架（只有 description）大面积未覆盖时零重叠降级交 LLM。槽位仲裁依据改为 schema 契约：`SlotSpec.extraction_kind`（`semantic`/`strong`）宿主或 importer 声明（importer 按类型/枚举/pattern 形状声明，`x-extraction-kind` 可覆盖），未声明才按 pattern 形状推断且 trace 记 `declared:`/`inferred:` 依据。
- **统一否定/纠正语义层（72f724a 审核高 H1–H4，思思确认）**：否定辖域抽成 `language.negation_scopes_mention` 全槽位类型共用——并列否定「不要明天和后天/不要3个人和5个人/不要查AB123456和CD654321/不要去北京和上海」不再只修 enum、其余类型绑被否定值执行，重申（不要X要Y/不是X是Y）放行，被否定的重申/替换标记（不要换成商务舱/不是要再加两个人）不算重申；纠正 X改成Y 只在 Y 紧随标记且同分句时绑 Y，跨分句改别的槽位（订票明天出发，改成商务舱，后天回程）不再劫持 date/order_id，同分句但 Y 不紧随的不确定绑定丢槽 clarify，被否定标记（不要改成5个人，还是3个人）不触发；相对量查否定（不是/不要再加两个人不再 +2 执行）、多 delta 求净值（再加两个人减一个人 = +1）、纠正 supersede 旧 delta；显式总计 kind=total 校验——须 unit/标签锚定（「一共五百元」不再绑人数 500）、否定总计忽略、取最后一个未被纠正的总计（不是一共五个人是一共三个人 → 3；一共五个人改成三个人 → 3），source 记 `kind: "total"`。
- **中低第一梯队（全面审核中项，思思确认）**：`DecisionModelRecognizer` 默认不再把 dialogue state（含槽位明文与 `_sig` 签名）发给外部 client，新增 `include_state=False` 显式开启（开启时签名仍剥离，history 深拷贝防 client mutate 污染）；`CascadeRecognizer` 阶段间 session 隔离——每阶段拿请求深拷贝（mutate 不污染下一阶段/调用方），槽位归作出候选结论的阶段所有、后阶段取代时整组替换（stage1 在 alpha 下抽的 `amount=999` 不再喂给 stage2 的 beta），`answers` 漏斗指引仍合并；`Action.ESCALATE` 候选字段白名单——只含 restrict/`allowed_intents` 内、非 veto、已知工具的 `nominate_only` 提名且不带未接地槽位（扩容后 restrict=tail 时粗筛原候选不再泄漏），`Dispatcher` 对 escalate 拒绝执行 intent handler、规划器/fallback 收到白名单副本（intent/slots 清空、metadata 只留 `escalate_reason`）；MCP/WSGI 深嵌套 JSON 限深度 64（线缆预扫描 + 已解析结构迭代检查，超限 -32600/400 不崩适配器，`RecursionError` 兜底）。
- **shadow/DoS 组（全面审核高 12–17，思思顺序 5→1→6→2→3→4）**：async 终端同步段（fast terminal/pre-backend/LLM gate/finalize，含 calibrator 与 `fill_slots` 插件代码）全部 offload 到有界池受同一 deadline 约束，超时结果作废永不 EXECUTE（backend 超时降级 rule/coarse 候选 capped clarify、确定性降级段 0.1s 有界 grace，出口复检 deadline）；`merge_into_dataset` provenance 改白名单 fail-closed——带 `_shadow`/`_feedback` 的行只有 `needs_review` 已翻 false 且 `split` 缺省/`dev` 才进 dev，locked 变体拼写（locked-candidate/shadow_only/未标注）一律 skipped，`enrich_candidates` 同口径；`state_ttl_seconds=None` 时 replay guard 消费记录永不过期（此前 300s 后 fork 可二次执行），TTL 参数非法值（0/负/NaN/inf）构造期报错，自定义 guard 抛错降级 blocked；脱敏补数值槽（int 手机号过 mask、短数量保持数值）、`session_id` 设 mask 时只落稳定哈希、`error` 过 mask、点分卡号；ReDoS 拒分组重复（`(a*)×8`/`(a+)(a+)` 解包查相邻与 ≥3 重叠 repeat，`\d+\s*\d+` 合法形保留）+ pattern 长度上限 1000；SetFit WordPiece 单词上限 100 字符（超长 [UNK]，BERT 标准）+ encode 文本截断 4096，8000 字符长 token 由 ~57s 降至毫秒级。
- **reload 数据正确性组（全面审核高 9/10/11，思思顺序 3→1→2）**：`sync_tools` 原子刷新 `risk`——工具升 `high` 后不再按旧 `low` 直接 execute，声明优先、未声明取 `sync_tools(..., risk=...)` 默认值（默认 `"high"` 先 confirm，无害工具集显式传 `risk="low"`），等级变化记 warning，工具清单非法整单不改；enrich 缓存指纹绑快照、随 `rollback` 一并回滚（此前 rollback 后再 reload 新版 0 次调用、旧版 examples 静默配新版描述），无 chat 的未 enrich reload 不写指纹毒化缓存，taxonomy/feedback reload 使旧指纹失效，artifact 恢复分级等级/boundary 描述/槽位 pattern；增量 enrich 改在全量合并 taxonomy 上查碰撞与门禁、只 enrich 未缓存意图，新工具 example 与已缓存工具 exact 撞例（「查订单」）不再双意图同 exact 1.0 通过。代价：未声明 risk 的工具同步后默认多一轮 confirm，命中/槽位不降。
- **补槽 fail-open 组（全面审核高 4/5/6，思思顺序 3→1→2）**：长脏回复（「我想去深圳玩」）backend 空回/失败/无后端一律 clarify，不再整句绑槽执行；同句修正 X改成Y 绑 Y（typed/pattern/number 此前 first-wins 绑旧值执行），账本 source 记 `user_correction`；free_text 聚焦补槽改白名单直绑——只有纯值形状（ASCII 短语/无句子功能字的名词短语/就选显式选择）零调用直绑，标记表外脏回复（回深圳/深圳了/深圳哈/换一首夜曲）与长句一律走接地 LLM fill 或 clarify，不扩填充标记表；裸语气词（啊/哦/那个）不再绑槽，「酒吧」不再误剥成「酒」。
- **守卫绕过组（全面审核高 1/2/3/7/8，思思确认）**：插件只拿到候选/StageResult 的不可变副本，calibrator/fast_path `accepts` 原地 mutate 不能把 veto 洗成 direct（快照比对、veto 复检）；enum/bool grounding raw 快捷路径查否定辖域（「不要经济舱」raw 不接地、并列否定「不要经济舱和商务舱」两值都拒、纠正重申放行，bool raw「需要」在「不需要」里是 False 证据）；相对量 fixed-tool 路径 fill 后复检（无基线 delta 不再被 fill 绑回绝对值执行），显式总数「一共五个人」赢 delta 算术，负 resolved 丢弃 clarify；enrich 控制词归一化匹配（好的吧/确认吧/行吧/可以的 等后缀形一律过滤，dropped 记归一化 trace）；keyword 去重计数（重复/嵌套 keyword 只算一处证据、空 keyword 不命中，嵌套词不再冒充 multi 直达）。
- **voice 填充词补槽（思思定 B 为主 A 封闭类）**：聚焦补槽 free_text 短回复带开放类填充残留（去深圳/嗯就晴天/客厅的/嗯从天津走）不再整句绑定脏值直达执行——改走 LLM fill，只绑原文子串接地的值，抽不出/未接地/LLM 失败一律 clarify 不绑脏值；干净短回复仍直绑零调用；封闭类语气词（嗯/啊/哦/呃/那个）确定性剥离，无 LLM 后端时降级绑剥离后回复；槽位账本 evidence 存原始回复、value 存归一化值。voice dev 误执行 9/223→1/223（剩可选槽口径例），槽位 148→156/184。
- **残余四项（思思确认）**：`enrich_candidates` 查 `_shadow`/`_feedback` provenance，无条件拒绝 locked_candidate / locked / new_locked 与未标完 shadow 行回灌 taxonomy 示例（此前 merge 侧守、enrich 侧漏，locked 行可污染教材），不变量测试锁定；MCP stdio 单行上限默认 1Mi 字符可配置（`serve_stdio(max_line_chars=...)` / `--max-line-chars`），超限不解析不截断、回 -32600 后继续下一行，防单行内存 DoS；async 同步段改有界线程池（`Engine(async_max_workers=8)`，namespace 共享，同步 `chat_fn` 同池）+ 协作式取消（`cancel_requested()`）+ 超时结果过期作废 + 排队任务跳过，Python 线程不强杀、迟到结果永不执行。

- **整体审视 P1（第三批）**：相对量排除比较语境（至少/最多/最少/至多/以上/以下不再当 delta，超大 delta 拒绝）；grounding 补严（string/typed 否定提及不接地、单字切片不接地、typed raw 不可解析不再信 backend value、pattern 遍历全部匹配位置跳过否定首匹配）；插件边界统一 `validate_stage_result`（fast/coarse/main/cascade/context 同一道门：junk/异常 fail-closed 不崩整轮、构造后 mutate 的 NaN 候选被重构丢弃、候选 cap `Engine(max_stage_candidates=16)` 防粗筛撑爆漏斗、expand tail 同 cap）；async `timeout` 改每轮总预算 deadline（context/fast/coarse 同步段进线程池受同一 deadline 约束，超时降级不执行，语义变更见 INTEGRATION §2.1）；适配器修复（MCP 畸形消息 -32600/丢弃不杀 stdio loop、内部错误 -32603 不泄异常文本；WSGI body 上限 1MiB/负 length 400、metadata 只放行 `session_id`；LangGraph router 只有 execute 进工具节点，fallback/human/缺失 action fail-closed）；shadow 脱敏补漏（点分手机号、www URL、座机、长度上限 8192 + 有界量化防二次复杂度），merge 拦 locked 行回流。
- **整体审视 P0 性能（第二批）**：rule 冷索引关键词 df 计算 Aho-Corasick 化（500 工具冷首请求约 1.25s→24ms，本机合成集），定义不变、等价性测试覆盖重叠词/空模式/超长文本/随机对照；BM25/embedding/SetFit 指纹缓存——taxonomy 未变（weakref 身份 + version_counter + 名称/版本 + spec 身份 + tokenizer 版本/插件参数）时不再每请求重拼重哈希全部工具文本，内容指纹在重建时仍覆盖工具文本，`touch()`/register/remove 失效。结果逐条不变。
- **整体审视 P0 堵洞（第一批）**：ReDoS 检测补交替重叠/嵌套量词形状；calibrator 输出同集校验 + authority 单调过滤（不能换意图/升权/删候选提拔）；clarify→execute 消费 lineage（低风险分叉不双执行，legacy 无 lineage 状态按内容派生单次消费），lineage/attempts 仅同 spec 继承；`allowed_intents` 传字符串直接拒绝不再拆字符集；state 嵌套全量类型校验，`exp=NaN/inf` 视为畸形过期、负 attempts 拒绝；rule/LLM 缓存键改内容指纹消灭 `id()` 复用串话；enrich 过滤纯控制词 examples/keywords/别名与指令形 boundary；prompt 意图名/槽位名/choice/known_slots 全清洗，裸围栏段剥离。
- **三边界（思思复检）**：clarify 状态带 `lineage_id`，`confirm_id` 由 lineage 确定性派生，clarify 分叉副本无法铸造不同 confirm id 双执行（同一 lineage 至多一个 active confirm，单次消费）；`pending_confirm` 期间用户修正不再被忽略——抽到的槽位修正采纳进账本、撤销当前确认并重新确认（缺槽转 clarify），意图修正回路由，解析不了显式重问，plain denial 仍走拒绝；calibrator 插件输出边界校验有限数值分数，非数值/NaN/inf/异常一律作废该输出、authority 封顶 `nominate_only` 并记 trace，不崩 engine、不直判。
- **6 高危堵死 + 单一最终授权点**：所有路径（context/规则/粗筛/LLM/补槽/消歧）封存前过同一授权校验，authority 单调不增——非 `direct` 的 EXECUTE 一律降级（veto→fallback、needs_review→confirm、nominate→clarify），无效分数/缺必填/无接地 enum·bool 同样 fail-closed。消歧选项携带每选项 authority，veto 不进选项、needs_review 选中仍须确认；粗筛 `direct_hit` 只属于插件实际 top，被 `allowed_intents` 排除时次选降级后端评审、不继承直判；`pending_confirm` 带稳定 `confirm_id` 单次消费（重问/状态分叉只执行一次，覆盖所有风险）；插件 NaN/inf/越界分数丢弃不钳制（decision/embedding/候选归一化/`three_state`）；用户纠正赢旧值（否定提及不绑槽、「不是明天是后天」取后值、多轮补槽纠正替换冻结值、接地后端值覆盖规则旧值）；enum/bool 槽位必须有原文极性/表面形接地，幻觉值不再满足必填；rule boost 有界（LLM 候选池 ≤16，与 taxonomy 规模无关）。
- **cascade 三态透传**：`CascadeRecognizer` 此前重建结果时丢弃 `decision`/`answers`/`slots_raw`/`multi`，引擎拿不到 restrict/direct/短路信号、退化为全量送 LLM；现逐阶段透传，`direct_hit` 立即停、`gray_zone`/`low_confidence` 继续下一阶段并透传最终结论。
- **大 taxonomy 构建**：分组聚类已随两级路由删除，Engine 构建不再做任何聚类（此前 500 工具构建约 30s 的 O(n²) 凝聚成本随之消失）。
- **authority 控制面 + 状态骨架（3+1）**：候选带 `authority`/`authority_reason`，policy 只封顶（只有 `direct` 可执行，显式 `nominate_only`/`needs_review`/`veto` 永不升级，后端失败只降权）；高风险确认弱应答（「嗯」）重问不执行；相对量按槽位账本 `slot_ledger` 的 base/delta/resolved 解析、无基线 clarify；`pending_confirm` 绝对过期、重问不顺延，`origin_text` 只写一次；`schema_hash` 覆盖 tool/pattern/default/枚举别名。
- **闲聊拒识门锚点守卫**：BM25 词面零重叠不再直接判 UNKNOWN 短路——查询含宿主声明锚点字（display_name/keywords/枚举别名）时降级 low_confidence 交 LLM，实体不在示例里的短指令不再被当闲聊误杀；纯闲聊短路保留。

- **执行权限模型收口（六条 P0）**：确认回复先扫否定词（「确定不要/确认错了/是的不要」不再误判 confirm 执行）；后端失败/空候选回退权限上限 clarify，失败只降权；`none_of_above` 扩容改读插件契约 `answers["expand"].tail` 并套 `min_score` 门（此前读不存在的 `expand_candidates`，内置插件下扩容实际失效）；`restrict_to` 子集 finalize 硬过滤；导入工具未声明 `risk` 时默认 `low`，可用 `import_tools(..., risk="medium"|"high")` 改整套默认值，工具自身声明的 `risk` 优先；粗筛 `direct_hit` 信任插件三态判定，只过缺槽/高危确认门，不再被不可比的 policy 分数线拦截。

- 首轮数量需有参数标签、带单位的显式正则等归属依据，避免将人数填入时长。支持定向追问和明确指定的可选参数补全。
- 多轮补槽复用单工具提取，一次回复可补多个字段。短而明确的自由文本回答跳过模型。模型返回空或报错时，简单回答可回填，复合回复不会直接整句写入。
- 消歧和意图核实分开处理。修正防重放后的子意图、候选范围过滤、`dispatch_all()` 升级分发和同步异步异常降级。

### Added

- **taxonomy 导出瘦身**：`to_dict`/`save_json`/`intentkit import` 只写非默认字段（空 examples/keywords/patterns、默认 `risk="low"`/`rule_fast_path="exact"`/槽位 `type="string"` 等一律省略，数值 0 保留）；生成账本不进文件——`imported_from_tool`（与 `tool` 重复）、`enrich_self_check`（移入 enrich/import 报告）、`enrich_boundary`（边界句已在 description）不再写入 metadata，导出时亦过滤。metadata 只留 `import_warnings`/`enriched_by` 与宿主自由扩展。
- **enrich 覆盖与提示词可替换**：keywords 生成改覆盖优先（口语动词变体为主、至少一半须是 examples 原样子串，默认每意图 8 个），生成后从 examples 贪心挖掘口语子串补齐未覆盖说法（支持度 ≥2、跨意图串扰守卫、实体碎片不挖，报告明示）；旧示例素材 play_music 自检 0.20→0.70、control_light 0.50→0.90。生成 system prompt 可整段替换：`enrich_taxonomy(..., system_prompt=...)`（async/`sync_tools` 同名透传，空提示词报错），`intentkit import --enrich --prompt-file <文件>` 与 enrich CLI `--prompt-file`；默认仍用内置 `SYSTEM_PROMPT`，替换须保留输出 JSON 约定。
- **`intentkit import` CLI**：工具描述 JSON（裸数组 / `{"tools": [...]}` / 单个工具对象，MCP 与 OpenAI function 形状自动识别可混排）直接导出 taxonomy JSON，不带 `-o` 打 stdout；`--risk low|medium|high` 给未声明 `risk` 的工具设默认值（默认 `low`，工具自身声明优先）；`--enrich` 连 keywords/examples 草稿一起生成（LLM 走 `INTENTKIT_LLM_*`，未设报错不写文件），schema 修复警告随报告打印。退出码 0 成功 / 1 enrich 门禁未过已写文件 / 2 用法与导入错误。
- **闲聊短路**：粗筛返回 `UNKNOWN + DIRECT_HIT` 时引擎直接 `fallback` 跳过 Step 4 分类 LLM；活跃确认/澄清上下文、规则候选、数字证据存在时无条件跳过短路。工具数 < `retrieval_min_tools` 时漏斗仍跳过，但轻量打分照跑、只做闲聊门控。BM25 零词面重叠默认返回该信号（`unknown_direct_max_score=None` 可关）。
- **Schema 同类型冲突守卫**：同一字面 span 被两槽争抢、后端同 raw 分配两槽时整组丢弃不盲绑；数字绑定证据改由 Schema 声明的 `SlotSpec.unit`（导入器读 `unit`/`x-unit`）提供，框架删除内置量词表与口语去噪词表（`clean_query` 只做空白/标点归一）。
- **成本可观测**：`result.metadata["llm_calls"]` 与日志结构化字段；shadow report 新增 `llm_calls_per_turn` 与分步命中 `source_mix`。包带 `py.typed`；`examples/chat_fn_reference.py` 给 OpenAI 兼容同步/异步参考实现。

### Preserved
- **6 步级联识别与安全门**：`Step 0` 上下文短路（确认/追问/取消/规则逃生口）→ `Step 1` 规则快速通道 → `Step 2` 可插拔粗排（含规则关键词保送）→ `Step 3` 定工具抽参与 `fill_slots` → `Step 4` LLM 兜底（含 `restrict_to` 子集引导与 `none_of_above` 尾部分桶扩展）→ `Step 5` 高危确认门（拦裸「好」字）、HMAC 签名、`ReplayGuard` 防重放、日志回流与离线工具链。

## [0.6.6] - 2026-12-21

真实集成第二轮（语音助手 60 条对照）得出的三个通用机制，
不带业务词，换场景同样成立：

- **LLM compact 输出档位**：`LLMRecognizer(output_mode=...)`
  新增，默认 `"compact"`——分类只要求模型输出单决策
  `{"intent","confidence","slots"}`，不再生成
  candidates+reason 长文（输出 token 是灰区延迟大头，
  prompt 裁剪红利此前被输出吃掉）。`"verbose"` 保留旧
  格式供调试/评估。`StageResult` 契约不变，compact 候选
  evidence 为空；`unknown`/`none_of_above` 语义与灰区
  扩容逻辑不变；compact 模式下模型答 verbose 格式仍可解析。
  **行为变化**：默认输出格式改变，依赖 reason 文本的宿主
  需显式 `output_mode="verbose"`；且 compact 单候选下
  `policy.is_ambiguous` 恒为 `False`，LLM 路径不再触发
  margin 模糊澄清（verbose 保留）。
- **跨轮槽位继承**：`SlotSpec(inheritable=True)` 声明可
  继承槽位（topic/city/category 类查询维度；金额/数量/
  目标 id 不要开）。上一轮同意图已执行、本轮未重述该槽
  时，引擎在缺槽判定前从结构化快照
  （`last_intent`/`last_slots`）补齐，可选槽同样覆盖；
  本轮新值优先，跨意图不继承，`slot_sources` 标
  `inherited`。taxonomy 序列化往返同步，默认值不入 JSON。
  快照带 `last_turn_ts`（epoch 秒），超过 300 秒不继承
  （无时间戳的旧 state 视为不过期）；cancel 后快照清空。
- **纯否定防穿透守卫**：「不用调音量啦，现在的声音听着
  刚刚好」这类纯否定命令不再穿透到同名词兄弟意图
  （查设备状态）执行，落 unknown/fallback；带替代指令
  （「不用调音量，帮我查天气」）正常识别。判定在
  `language.pure_negation_span`，trace 记 `negation_guard`。
- **漏斗补强（准确率契约）**：粗筛 `top_k` 默认 5→8
  （BM25/Embedding/Decision/SetFit），索引吃厚定义
  （description+全部 examples/keywords）；`rule_fast_path`
  默认切 `"exact"`——仅整句完全匹配直达，关键词/子串/
  pattern 命中只保送进 LLM Top-K 池（额外槽位上限 2，
  trace 标 `boosted_by=rule`，LLM 可否决），`guarded`
  永不直达，`full` 需宿主显式配置恢复多关键词直达
  （单关键词仍只保送），`off` 关闭规则意图匹配保留
  控制面；`none_of_above` 扩容取下一批
  Rank K+1–2K，永不回退全量。
- **粗筛规模开关默认值 11 → 8**：`retrieval_min_tools`
  默认改为 8，作用域工具数 <8 时跳过粗筛、LLM 直接看
  全集，≥8 启用粗筛 Top-K。仍可自定义。

- **冲突边界建议（极简）**：`tools.suggest_conflict_boundaries`
  只对 lint 冲突对（描述相似+正则交叉）调 chat 生成边界建议
  文本并返回，**不写 taxonomy**，人工审后自行写入描述；
  lint 冲突报告带一行静态建议。enrich 主流程 boundary
  维持纯文本子句（`【边界】与X的区别:...`），lint 相似度
  剥离边界段防循环报警。
- **compact 欠定约束（中性）**：默认优先选最匹配意图
  （口语/ASR 线索可还原必须选）；缺关键目标且无上下文时
  输出 `unknown` 或低置信（<0.70），不硬选。无 clarify
  专用出口/裸动词守卫，既有 pending_clarify 澄清状态机不变。
- **intentkit eval 验收跑批器**：taxonomy+blind_eval.jsonl
  跑真实 Engine，只报意图准确率、误执行（高风险误执行=0、
  总误执行率≤2% 门禁，均可配上限）与 Pool Recall@K；
  `--export-failures` 导出 recognition JSONL 供 trace
  viewer。退出码 0/1/2。槽位/动作指标仍在 `evaluate()`。
- **temperature 口径**：`chat_fn` 签名不带采样参数，
  宿主包装层必须锁 `temperature=0`（或接近 0），
  否则分类方差直接变识别方差；文档已注明。
- **验证口径披露**：本版机制在自造盲测集上验证
  （生成与识别同模型，绝对准确率可能高估；温度
  未锁时复测有方差）。语义粗筛（bge Top-8）漏斗
  在 blind_v2 与纯 LLM 全量基线持平（94.5%），
  BM25 词面粗筛对无词面重叠的隐式口语有物理召回
  上限，仅作零依赖兜底，口语/语音生产部署请接
  语义粗筛。真实流量验证待集成方第三轮对照。
- **瘦身说明**：兄弟连坐召回经消融判定砍除（池召回开/关
  相同），`IntentSpec.confusable_with` /
  `taxonomy.conflict_neighbors` /
  `tools.freeze_conflict_neighbors` 一并删除；旧 taxonomy
  JSON 含这些字段仍可加载（忽略，不再写出）。

## [0.6.5] - 2026-12-21

- **report_outcome 防静默丢反馈**：新生成的 `turn_id` 带
  `turn_` 前缀；把 `result.turn_id` 误传到第一个位置参数
  （log_id 槽位）时发 `UserWarning` 并自动改记到 `turn_id`
  字段，不再返回 True 却 join 不上。旧式
  `report_outcome(log_id, outcome)` 合法调用不受影响；
  `log_id` 明确降为 legacy 兼容键，文档统一只教
  `report_outcome(outcome, turn_id=result.turn_id)`。
- 新增 `examples/cascade_shadow_demo.py` 端到端组合示例
  （外部 chat_fn/embed_fn、BM25 粗筛、日志回流、explain、
  CascadeRecognizer，零密钥可跑）。
- 文档口径收口：FEATURES 更新至 0.6.4，examples/basic.py
  改为六步级联表述（LLM 只兜底），README 补中文规则适用
  范围声明，PyPI 相对链接改绝对链接。

## [0.6.4] - 2026-12-18

结构性修复（Gemini 评审定稿）：只修结构与安全洞，数字阈值
（粗筛/提权 margin/长度闸门）一个未动，等 shadow 真实日志校准。

- **确认门堵洞**：高风险待确认读原始回复——疑问形
  （「确认下单吗？」/确认吗/可以吗）与裸单字「好」不再判确认，
  改为复述追问并保留 pending；明确词（确认/是的/好的确认等）
  照常执行。低风险确认行为不变。
- **单关键词不越执行线**：规则单关键词分硬封顶 0.74（执行线
  0.75 之下、clarify 线 0.45 之上），只推入灰区/clarify，
  绝不直达执行；`accepts()` 结构拒绝单关键词与 guarded 证据
  （guarded 上限 0.89 永不放行是刻意设计：分级材料必须经
  主后端复核）。内部探针/切换/拆分改读证据种类判强信号，
  不再靠分数代理。**行为变化**：纯规则模式下单关键词命令
  （如「查订单 A123」）先 clarify、肯定后执行；复合段同理。
- **业务动词表删除**：pending 态新命令识别改走 taxonomy 探针
  （其他意图的 keyword/example 原文命中即信号，表外领域
  同样成立）；框架只留 15 个领域无关控制面逃生词，
  `Engine(escape_phrases=...)` 可注入覆盖。
- **否定词表单一真源**：`intentkit/language.py` 统一语义否定/
  控制中止/伪否定定义，rule 与 multi 两路引用同一函数
  （修复 multi 副本缺「取消」的漂移）；流程中止词（算了）
  不再否定其后新命令。降噪 `clean_query` 只喂匹配，
  控制面判定一律吃原始文本（契约写明并有测试）。
- **提示词先验删除**：LLM 系统提示删业务域判定先验
  （冻结优先/查询优先等），unknown 改中性表述；新增
  `LLMRecognizer(prompt_policy_hints=...)` 宿主注入优先级约定，
  默认空。
- **shadow 观察字段**：`recognition` / `router_decision` 日志加
  `raw_len` / `denoised_changed` / `rule_hit_kind`
  （none/exact/multi_kw/single_kw）/ `gates_fired`（内部启发式
  触发标签）；LLM 判 unknown 时 router 记录保留粗筛 top1 分数。
  `intentkit report` 聚合这些字段（raw_len 分位数、计数），
  旧日志缺字段不崩、不参与门槛判定。`gates_fired` 标签补齐：
  `single_kw_capped`、逃生三层
  （`pending_escape_probe` + `escape_keyword` /
  `escape_lead_in` / `escape_taxonomy_probe`，替代旧
  `verb_escape`）。边界核对（Gemini 评审）：否定确认
  （不要确认/别执行/不确认）不执行、纯「算了/不办了」
  正常清 pending（补漏词表）、填槽文本带其他意图单个
  关键词不误逃生（结构化提取成功优先、单关键词本身
  不能切走）；cancel+新命令残余子句不再被整句取消吞掉。

## [0.6.3] - 2026-12-18

可观测性增强（Gemini 评审定稿）：只做离线体检，不新增
MetricsSink 抽象、不接 OpenTelemetry。

- **shadow 体检报告** `summarize_shadow_logs` + CLI
  `intentkit report`：回流 JSONL → 六个数（direct 精度/一致率、
  三态占比、OOS 误直达率、扩容率、延迟 P50/P95、插件降级率）
  + 对照 SHADOW.md 门槛的三态判定（PASS / FAIL /
  INSUFFICIENT_DATA，样本不足不给 PASS）；toolset_hash 分桶、
  分歧样本导出 JSONL 进 trace 查看器复核、流式聚合容忍脏行。
- **日志字段补齐**（report 前置项）：router 记录加
  `raw_decision`（shadow 下 `decision` 恒 low_confidence，
  原始三态此前未落盘）与 `top1_risk`（决策时冻结，工具集
  改 risk 后旧日志口径不漂移）；`recognition` 与
  `router_decision` 加每轮关联 `turn_id` 精确 join（feedback
  已有 log_id）；recognition 加结构化 `expanded` 标记。
  旧格式日志缺字段时 report 标数据不足，不模糊关联、
  不解析 trace 字符串猜。
- **`result.turn_id` 暴露**：宿主存下后可跨轮次
  `report_outcome(turn_id=...)` 回报 feedback，离线精确 join。
- **`AsyncJsonlLogSink` 轮转与丢弃可见**：`max_bytes` 轮转
  （默认 32 MiB、留 5 份），队列溢出/写盘失败计入
  `dropped_count` 并打 warning，不再静默吞。

## [0.6.2] - 2026-12-18

降接入门槛（Gemini 评审定稿）：链路不再加层，只做离线体检与
排查工具；阈值三档预设明确不做（分数不可比、阈值归插件）。

- **`result.explain()`**：四行纯文本排查摘要（决策/候选 margin/
  trace 路径/分流原因），只格式化已有字段，零新采集。
- **离线 lint** `lint_taxonomy` + CLI `intentkit lint`：描述相似
  （词法 TF-IDF 默认阈值 0.60，传 `embed_fn` 走语义 0.85，
  边界段不计入）、缺描述/缺示例、规则正则交叉实测。
  8 场景 328 工具实测约 0.07s、2 条警告（均为真邻居对）；
  GitHub MCP 公开工具清单（46 工具）抽查相似警告 2/4 为真邻居。
- **链路追踪查看器** `tools/trace_viewer.html`：零依赖单文件，
  拖入/粘贴回流 JSONL 本地渲染（recognition / router_decision /
  feedback 混排）；左列表搜索/状态过滤/耗时排序/分页 100，
  右详情决策摘要、六步瀑布、候选排名与阈值分差、
  `none_of_above` 扩容对比、`slot_overwritten` 高亮、Raw JSON
  折叠复制。不进默认包依赖（仅随 sdist 分发）。
- **文档修正**：README.en.md、docs/FEATURES.md 的 SetFit 安装
  命令改为带 `@ git+https://github.com/lgy1027/intentkit.git`
  的写法，避免误装 PyPI 上他人的同名包。
- 验收：494 测试全过。

## [0.6.1] - 2026-12-16

P1 最小补强（Gemini 定稿）：只补一项半，防臃肿。

- **Top-K `none_of_above` 扩容出口**：Step 4 窄子集 LLM 可明确
  回答「都不匹配」；Rank 6 原始分达插件自有阈值才增量扩容
  一次（只传 Rank 6–10），二次仍 none 落 unknown/clarify，
  总排名 ≤5 不扩；trace 记 `expanded`/`expand_skip_reason`。
  粗筛插件契约新增扩容尾巴（embedding/BM25/SetFit/决策模型）。
- **同类实体纠正**：补槽/待确认中裸类型实体单槽原子覆盖
  （类型强锁定 + 无强动作信号 + 无缺失同类槽），待确认覆盖
  后重新 confirm；多同类无标记 clarify 不覆盖。trace 记
  `slot_overwritten`。
- **队列依赖执行明确不做**：只输出有序子意图 +
  `depends_on`/`pending_slots` 标记，DAG 调度/结果映射/事务
  归 Agent 规划层（文档边界注明）。
- 验收：新增 13 条单测，482 测试全过。详见
  `docs/PIPELINE.md` P1 节。

## [0.6.0] - 2026-12-16

SetFit 前置路由落地（计划第 1–4 步）：真 SetFit 实测
top1 0.855 / direct 53.5%@精度 0.956，GLiNER 灰区实测淘汰，
组合锁定 SetFit 前置 + 灰区 Jev/LLM + 真实日志回流。

- **SetFit Step 2 插件 + 产物包**：
  ONNX 编码器（`intentkit[setfit]` extra，懒加载）+ 纯 Python
  WordPiece + 逻辑回归头；manifest 含 toolset_hash/版本/阈值，
  hash 漂移禁 direct 降 gray，模型损坏降 gray；
  router_mode off/shadow/active 三档回滚（默认 shadow）。
- **日志回流钩子**：`router_decision` JSONL +
  `AsyncJsonlLogSink` 非阻塞有界队列。
- 验收：增量 RSS 121MB、P50 11.6ms、四场景全过、469 测试；
  详见 `docs/PIPELINE.md` Step 4。GLiNER 灰区实测淘汰
  （P50 7.0s / RSS ~734MB）。

## [0.5.0] - 2026-12-15

六步流水线定型（Step A/B/C）+ P0 补强：LLM 只兜底，
前置逐级缩小工具范围。

- **流水线**：0 会话短路+作用域裁剪 → 1 精确规则 →
  2 粗筛 Top-K 可插拔（embedding/BM25/决策模型/BERT 同接口，
  三态结论归插件、阈值自带，引擎只许单向降级）→
  3 定工具后分层抽参（规则 → 可选 NER → 单 schema LLM）→
  4 LLM 只看 Top-K 兜底 → 5 状态机执行门。工具 ≤10 跳过
  粗筛。详见 `docs/PIPELINE.md`。
- **热更新版本 pin**：state 信封新增 `snapshot_id`；pending/
  队列工具被删/改名安全取消+clarify，不映射近似工具；
  过期 pin 查引用后重建；新增未标定工具默认不 direct。
- **参数来源+硬校验**：`slot_sources`（source+raw_span）
  随结果与 pending state，confirm 带 `confirm_display`；
  LLM 补抽硬校验不合格丢弃转 clarify；schema default
  需 `allow_default` 才算已填（导入器自动 opt-in）。
- **轻量手段**：clarify 单缺槽直通填槽（规则命中+硬校验，
  标记词回退）；embedding 前口语去噪。

验收（合成集，bge + deepseek-flash，`results-p0/` 逐段落盘）：
多轮 247/320、零 LLM 61.6%、漏确认 0；盲测 17/20、误执行 0；
单轮 strict 0.9648、误执行 0；453 测试全过。

## [0.4.1] - 2026-12-15

机制补丁（与 Gemini 定稿，只做四项）：

- **clarify 候选入 pending**：state 新增有界 `clarify_candidates`
  （上限 5，随信封 TTL/`schema_hash`/HMAC 保护）；短答先按
  `allowed_intents` 过滤候选再解析（槽位命中 / 合并重探）；
  显式回答填齐后按确认+槽齐重估置信，不沿用首轮低分。
  模糊/低置信首轮以 intent=None clarify 并保留候选集。
- **复合 margin 豁免**：队头 Top-2 竞争者已在 `queue[1:]` 时
  不再 margin clarify；队外第三方仍 clarify，绝对置信与高风险
  confirm 不动。
- **规则升级 LLM 通用门禁**（无反义词硬编码）：缺必填槽且有
  未消费文本时窄候选集轻量补抽；高风险/构建期高混淆对的模糊
  规则命中（非精确模板）不直出；无必填/抽齐低风险保持 0 调用。
- **槽位继承池统一有界版**：读取顺序 本轮抽取 > pending 已填 >
  复合共享 > `recent_entities`，仅同活跃意图/同轮复合队列，
  话题切换隔离（显式恢复 suspended 除外）。

验收（合成集，deepseek-flash）：多轮最佳 256/320（80.0%），
最新 253/320，漏确认 0；单轮严格/任务 0.965，误执行 0；
P95 与调用增幅见 `docs/archive/MULTI-TURN-ATTRIBUTION.md` v0.4.1 节。

## [0.4.0] - 2026-12-14

### 新增
- **原子热更新**：单 namespace 注册表改为不可变
  `NamespaceSnapshot`（注册表 / 编译规则 / 分组索引 / enrich
  产物 / `schema_hash` / `registry_version`）。`engine.reload()`
  旁路构建校验后指针替换，`recognize` 入口取一次引用无锁读，
  在飞请求不撕裂；`registry_version` 每次安装递增、与
  `schema_hash` 解耦（追加示例不重置 pending，契约变更
  `schema_drift` 平滑重置）；enrich 增量复用缓存键
  `hash(tool_raw_schema + enrich_prompt_version)`，门禁不过
  中止且旧快照继续服务；保留最近 5 快照，`engine.rollback()`
  O(1) 切回（版本号单调递增不复用）；per-namespace 写锁防
  并发 reload/rollback；合并顺序固定为基础 Schema →
  复用 enrich → 叠加回灌示例。结果 `metadata` 带
  `namespace` / `registry_version`。
- Namespace 隔离：`register_tools` / `load_namespace` /
  `list_namespaces` / `drop_namespace`，`recognize` /
  `recognize_async` / `report_outcome` 统一 `namespace` 可选参
  （不传落 `"default"`，旧 API 零破坏）。Engine 级共享 recognizer、
  ReplayGuard 与 HMAC 密钥（可按 namespace 覆盖）；注册表、
  schema_hash、Enrich 产物、分组索引、日志标签按 namespace 硬隔离；
  跨 namespace state 严格拒绝，未注册抛 `NamespaceNotFoundError`。
- `allowed_intents` 白名单、枚举双语归一、必填槽导入期分级、
  Pending 四态裁决器、结果实体投影入 state、复合句共享实体
  继承（见 `docs/FEATURES.md`）。
- State 信封：`next_state` 带 `ns` / `schema_hash` / `exp` /
  `nonce`，校验顺序 HMAC → namespace → 过期 → schema 漂移 →
  高风险确认 nonce 一次性消费（ReplayGuard）。
- 公平基准（Strong Native FC 对比）与 P95 优化后复跑写入
  README（全量档 P95 2.88s、两级路由 P95 3.97s；多轮整段
  236/320 = 73.8%），详见 `docs/archive/BENCHMARK-FC.md`、
  `docs/archive/P95-DIAGNOSIS.md`、`docs/archive/MULTI-TURN-ATTRIBUTION.md`。

### 迁移说明（0.3.0 → 0.4.0）
- **State 信封**：`next_state` 仍是唯一 v1 形状并新增信封键
  （`ns` / `schema_hash` / `exp` / `nonce`，签名时另带 `_sig`），
  调用方继续当不透明值存取即可；旧版签发的无信封 state 可被
  接受（无 `ns`/`exp`/`schema_hash` 时跳过对应检查），但跨
  namespace 混用、过期、契约漂移的 state 会被整包丢弃并在
  `metadata` 标 `state_rejected_reason` / `state_reset_reason`。
  state 出服务端仍必须设 `state_secret`。具体升级路径:
  v0.3 无信封 state 在未设密钥、或 v0.3 已用同一密钥签名时
  平滑接受并续用;v0.4 新启用密钥时,旧的未签名 state 会被
  明确拒绝(`metadata.state_rejected_reason="signature_invalid"`)
  并重置为空会话,不抛异常——用户最多重说一轮。扁平旧格式/
  畸形 state(未知版本、context 字段类型错误等)一律整包丢弃
  重置,同样不抛异常。
- **Namespace 默认兼容**：不传 `namespace` 的旧调用落
  `"default"`（已注册时）或 Engine 自身空间，行为不变；
  `register_tools` 重注册同一 namespace 现在是热更新（保留
  快照历史与 enrich 缓存，可 rollback），不再重建 Engine。
- **ReplayGuard 多副本注入**：默认 `InMemoryReplayGuard` 是
  进程内 LRU，多进程/多副本部署必须注入共享存储实现
  （如 Redis `SET NX` + 过期）：
  `Engine(..., replay_guard=MyRedisGuard())`，接口只需
  `consume(nonce, ttl) -> bool`；传 `replay_guard=None` 只剩
  TTL 防护，捕获的确认 state 在过期前可重放，不推荐生产使用。
- **密钥与防重放默认值收紧**:空/空白 `state_secret` 直接抛
  `ValueError`(不再静默等于没签名),占位符密钥
  (`secret`/`changeme` 等)强警告;wsgi/mcp 适配器拿不到
  密钥时发 `UserWarning`。默认 `InMemoryReplayGuard` 是
  进程内实现,多副本部署必须注入共享存储(见 README 醒目
  提示与上一条)。
- **顶层 API 收紧**:`intentkit.__all__` 不再暴露内部类/常量
  (`NamespaceSnapshot`、`SessionState`、`schema_hash`、
  `resolve_groups`、`enrich_cache_key`、`ENRICH_PROMPT_VERSION`、
  多数 `META_*`、`RULE_FAST_PATH_LEVELS`);需要时从子模块
  导入(`intentkit.state` / `intentkit.groups` /
  `intentkit.snapshot` / `intentkit.models`)。
- **PyPI 包名**:`intentkit` 与 `intentkit-py` 在 PyPI 均已被
  他人占用,本项目未发布到 PyPI;安装走 GitHub/源码,文档已
  修正,核查记录见 `docs/archive/PACKAGE-NAME.md`。
- **Taxonomy 变更走 reload**：`engine.taxonomy` 是冻结快照，
  原地改 taxonomy 对象（追加 examples、改 slots）不再自动
  生效；改完调用 `engine.reload(taxonomy=...)`，日志回灌示例
  用 `engine.reload(feedback_examples={...})` 原子追加。

## [0.3.0] - 2026-12-14

首个开源打包版本。

### 新增
- 日志回流闭环：`log_sink` 记录、outcome 回传、疑似错误筛选、标注合并、enrich 示例回灌。
- 八场景真实验证（328 个工具、2142 条单轮、320 条多轮剧本）与修复复测，见 `docs/archive/VALIDATION-8-SCENARIOS.md`。
- 高风险意图默认一律 confirm；多轮改口继承、指代、取消优先。
- enrich 分级门禁（full / guarded / exact / off）；意图分组两级路由（prompt token -45%）。
- 打包：LICENSE、CI、双语 README、sdist/wheel 构建。

### 破坏性清理（无向后兼容）
新项目，不背兼容包袱，删除全部兼容层：
- 旧导入 shim 与顶层 deprecated 名（离线工具只在 `intentkit.tools`）；
- 兼容别名（`IntentEngine` / `IntentRegistry` 等）；
- state 扁平镜像与旧格式升级（`next_state` 唯一格式 `{"v": 1, "context": {...}}`）；
- `metadata["rule_fast_path"]` 迁移（只认显式字段）；
- `EngineConfig` 双通道（Engine 配置只有显式关键字参数一条通道）；
- taxonomy 旧形状（未知字段一律加载报错）；
- frozen 插件。

## [0.2.0] - 2026-12-13

### 新增
- 通用 Agent、垂域客服两个参照场景（与语音助手共三场景，同一核心只换配置）。
- 工具清单导入器（MCP `inputSchema` / OpenAI function 风格 → 意图定义草稿）。
- Platt 置信度校准 + ECE 报告。
- 槽位类型与规范化（中文数字/金额/日期时间 → 工具可直接用的值）。
- 异步 API `recognize_async`（超时降级、取消传播）。
- 多意图复合请求（拆分 + 队列）与残余扫描探针（无连接词复合句不静默丢请求）。
- 换工具自动 enrichment（LLM 生成示例/关键词 + 自检门禁）。
- 架构解耦重构：Engine 拆分、快通道/校准协议化、state 结构化、离线工具拆包。

### 安全
- 全面审计 18 项修复：state HMAC 签名、确认整句匹配、补槽回 policy、
  槽位劫持防护、规则否定检测、正则 ReDoS 防护、LLM 输出校验与槽位
  grounding、prompt 注入隔离等。

## [0.1.0] - 2026-12-13

### 新增
- 契约（话语 + 上下文状态 → 结构化决策）与意图定义格式。
- 规则快通道 + LLM 主后端、上下文层（补槽/取消/切换/确认）、决策策略。
- 语音助手参照场景与 JSONL 标注集评估闭环。
