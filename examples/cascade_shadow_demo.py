"""intentkit 端到端组合示例：一个能直接跑的完整接入骨架。

覆盖：外部 chat_fn / embed_fn、前置粗筛（BM25）、日志开启与
report_outcome 回传、result.explain()、CascadeRecognizer 多档串联。

跑法（任选其一）：
    pip install pyintentkit && python3 examples/cascade_shadow_demo.py
    PYTHONPATH=src python3 examples/cascade_shadow_demo.py

默认用假的 chat_fn / embed_fn，零密钥、零网络就能跑通全流程；
设了 DEEPSEEK_API_KEY 就自动切到真实 DeepSeek 调用（函数体就是
要抄走的那份，换供应商只换 URL / model / 密钥）。
日志写到同目录 logs.jsonl（文件和目录都不用预先创建，追加模式）。
"""
import json
import os
import urllib.request
from pathlib import Path

from intentkit import (
    AsyncJsonlLogSink,
    Engine,
    IntentSpec,
    LLMRecognizer,
    Outcome,
    RuleRecognizer,
    SlotSpec,
    Taxonomy,
)
from intentkit.recognizers.plugins import (
    BM25Recognizer,
    CascadeRecognizer,
    EmbeddingRecognizer,
    Stage,
)

# ---------------------------------------------------------------- taxonomy
taxonomy = Taxonomy(
    name="demo",
    intents=[
        IntentSpec(
            name="apply_refund",
            display_name="申请退款",
            description="申请退款、退货、取消订单并退款",
            examples=["我要退款", "这个能退吗", "刚买的东西不想要了"],
            keywords=["退款", "退货"],
            risk="high",
            slots=[SlotSpec(name="order_id", display_name="订单号",
                            required=True, pattern=r"([A-Z]{2}\d{4,})")],
        ),
        IntentSpec(
            name="query_order",
            display_name="查询订单",
            description="查询订单状态、物流进度、到货时间",
            examples=["我的订单到哪了", "查一下物流"],
            keywords=["订单", "物流", "快递"],
            slots=[SlotSpec(name="order_id", display_name="订单号",
                            required=True, pattern=r"([A-Z]{2}\d{4,})")],
        ),
        IntentSpec(
            name="play_music",
            display_name="播放音乐",
            description="播放歌曲、听歌",
            examples=["我想听歌", "放一首歌"],
            keywords=["听歌", "播放"],
            slots=[SlotSpec(name="song", display_name="歌名", required=True)],
        ),
    ],
)

# ------------------------------------------------------- 外部函数 1：chat_fn
# 契约：(system_prompt, user_prompt) -> str，返回模型输出的 JSON 文本。
# 框架不绑 SDK、不重试、不管密钥；函数抛错这一轮降级 fallback，不崩。
def deepseek_chat_fn(system_prompt: str, user_prompt: str) -> str:
    req = urllib.request.Request(
        "https://api.deepseek.com/chat/completions",
        data=json.dumps({
            "model": "deepseek-chat",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0,  # 识别要确定性
        }).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ['DEEPSEEK_API_KEY']}",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.load(resp)
    return data["choices"][0]["message"]["content"]


def fake_chat_fn(system_prompt: str, user_prompt: str) -> str:
    """无密钥时的替身：按关键词回一个合法 JSON，只为跑通流程。"""
    text = user_prompt.rsplit("用户输入:", 1)[-1]
    if "退" in text or "不想要" in text:
        intent, conf = "apply_refund", 0.9
    elif "包裹" in text or "到哪" in text:
        intent, conf = "query_order", 0.88
    else:
        intent, conf = "unknown", 0.9
    return json.dumps(
        {"candidates": [{"intent": intent, "confidence": conf, "reason": "demo"}],
         "slots": {}},
        ensure_ascii=False,
    )


chat_fn = deepseek_chat_fn if os.environ.get("DEEPSEEK_API_KEY") else fake_chat_fn

# ------------------------------------------------------ 外部函数 2：embed_fn
# 契约：list[str] -> list[list[float]]，批量进、批量出、顺序对应。
# 真实接入把函数体换成向量服务的 HTTP 调用或本地 model.encode(...)。
_CONCEPTS = [["退款", "退货", "不想要"], ["订单", "物流", "快递", "包裹"],
             ["听歌", "歌曲", "播放"]]

def toy_embed_fn(texts: list[str]) -> list[list[float]]:
    """玩具向量：每个概念一维，命中记 1。只为零依赖演示契约。"""
    return [[1.0 if any(w in t for w in group) else 0.0 for group in _CONCEPTS]
            for t in texts]

# ------------------------------------------- 默认形态：粗筛 + LLM 兜底 + 日志
# 引擎本身已是串联：会话短路 -> 精确规则 -> 粗筛 Top-K -> 槽位 -> LLM
# 只看灰区 -> 确认门。coarse_retriever 传 BM25（零依赖、永不直达）；
# 有向量服务换 EmbeddingRecognizer(embed_fn)，有标注数据换 SetFit。
log_path = Path(__file__).with_name("logs.jsonl")
sink = AsyncJsonlLogSink(str(log_path))  # 文件/目录不存在自动创建，追加写
engine = Engine(
    taxonomy,
    recognizer=LLMRecognizer(chat_fn),
    coarse_retriever=BM25Recognizer(),
    log_sink=sink,  # 不传就是关日志、零开销
)

result = engine.recognize("我要退款，订单AB123456")
print("默认引擎:", result.intent, result.action.value,
      f"conf={result.confidence:.2f}", "slots=", result.slots)
print(result.explain())

# 执行完回传结果，日志闭环才完整。注意参数顺序：outcome 在前，
# turn_id 用关键字传——写成 report_outcome(result.turn_id, Outcome.X)
# 会把 turn_id 当成 log_id，feedback 和原轮次关联不上。
ok = engine.report_outcome(Outcome.EXECUTED, turn_id=result.turn_id)
print("report_outcome 已记录:", ok)
sink.close()  # 进程退出前排空异步队列

# ------------------------------------- 可选形态：CascadeRecognizer 多档串联
# 只有评估数据证明单后端不够时才上；各档分数不可比，过关线逐档标定。
cascade_engine = Engine(
    taxonomy,
    recognizer=CascadeRecognizer([
        Stage(RuleRecognizer(), accept_confidence=0.80, accept_margin=0.10),
        Stage(EmbeddingRecognizer(toy_embed_fn),
              accept_confidence=0.85, accept_margin=0.10),
        Stage(LLMRecognizer(chat_fn), accept_confidence=0.0),  # 最后一档兜底
    ]),
)
for text in ["查一下订单AB123456", "刚买的东西不想要了，能退吗"]:
    r = cascade_engine.recognize(text)
    print("串联引擎:", text, "->", r.intent, r.action.value,
          f"conf={r.confidence:.2f}", "via", r.source)

print("日志文件:", log_path)
