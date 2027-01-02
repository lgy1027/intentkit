"""Run: PYTHONPATH=src python3 examples/basic.py

Six-step cascade demo: deterministic front layers settle most
requests, the LLM recognizer here is only the grey-zone fallback.
It is a fake callable; swap in any real chat model with the
signature (system_prompt, user_prompt) -> str (JSON). The framework
never imports a provider SDK.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intentkit import Engine, LLMRecognizer, Taxonomy
from intentkit.tools import evaluate
from intentkit.adapters import Dispatcher  # optional adapter, not core

taxonomy = Taxonomy.load(Path(__file__).with_name("intents.json"))


def fake_llm(system: str, user: str) -> str:
    assert "<<<USER_INPUT>>>" in user, "prompt marker changed; update fake_llm"
    text = user.split("<<<USER_INPUT>>>")[-1].split("<<<END_USER_INPUT>>>")[0]
    if "包裹" in text or "订单" in text:
        return json.dumps({
            "candidates": [{"intent": "order_status", "confidence": 0.88,
                            "reason": "询问包裹位置"}],
            "slots": {},
        }, ensure_ascii=False)
    return json.dumps({
        "candidates": [{"intent": "unknown", "confidence": 0.9, "reason": "无关"}],
        "slots": {},
    }, ensure_ascii=False)


engine = Engine(taxonomy, recognizer=LLMRecognizer(fake_llm))

for text in [
    "帮我查一下订单 A123 到哪了",   # rule fast path + slot -> execute
    "我要退款",                     # high risk + missing order_id -> clarify
    "我的包裹什么时候到",           # rule unsure -> LLM fallback
    "今天天气怎么样",               # unknown -> fallback
]:
    r = engine.recognize(text)
    print(text, "->", r.intent, r.action.value,
          f"conf={r.confidence:.2f}", "slots=", r.slots,
          "missing=", r.missing_slots, "via", r.source)

# Multi-turn: user is mid-booking, "明天吧" fills the date slot
r = engine.recognize(
    "明天吧",
    state={"v": 1, "context": {"clarify_kind": "slot_fill", "active_intent": "book_flight", "awaiting_slot": "date", "slots": {"city": "北京"}}},
)
print("明天吧 ->", r.intent, r.action.value, r.slots, "via", r.source)

# Multi-turn free-text slot: "我想听歌" -> clarify -> "晴天" is the song.
# The caller just persists result.next_state and passes it back.
r1 = engine.recognize("我想听歌")
print("我想听歌 ->", r1.intent, r1.action.value, "问:", r1.clarify_question)
r2 = engine.recognize("晴天", state=r1.next_state)
print("晴天 ->", r2.intent, r2.action.value, r2.slots, "via", r2.source)
# ...but a clear new command breaks out instead of becoming a song name
r3 = engine.recognize("算了，我要退款", state=r1.next_state)
print("算了，我要退款 ->", r3.intent, r3.action.value, r3.metadata)

# Intent -> handler mapping lives outside the framework (tool boundary)
dispatcher = Dispatcher(
    handlers={
        "order_status": lambda r, ctx: f"[订单Agent] 查询 {r.slots['order_id']}",
    },
    clarify=lambda r, ctx: f"[追问] {r.clarify_question}",
    fallback=lambda r, ctx: "[兜底Agent] 通用回答",
)
print(dispatcher.dispatch(engine.recognize("查订单 A123")))

# Offline evaluation on labeled data
report = evaluate(engine, [
    {"text": "查一下订单 A123", "intent": "order_status"},
    {"text": "我要退款，订单 B456", "intent": "refund"},
    {"text": "你好", "intent": "smalltalk"},
    {"text": "讲个笑话", "intent": None},
])
print(report.summary())
