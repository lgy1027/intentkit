"""Run the frozen P0 eval set against the current tree.

Usage: PYTHONPATH=src python3 examples/p0_eval/run_eval.py [--split eval] [--out results.json]
LLM: DeepSeek via the custom connector helper (key never in this repo).
Engine config is the host-realistic one: BM25 coarse + LLM fallback,
single LLM classification call (16 tools).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from intentkit import Engine, IntentSpec, LLMRecognizer, SlotSpec, Taxonomy
from intentkit.recognizers.plugins import BM25Recognizer

HELPER = str(Path.home() / "workspace/custom-connectors/custom.deepseek/bin/chat.py")
_local = threading.local()


def chat_fn(system_prompt: str, user_prompt: str) -> str:
    _local.calls = getattr(_local, "calls", 0) + 1
    payload = json.dumps({
        "model": "deepseek-flash", "temperature": 0,
        "messages": [{"role": "system", "content": system_prompt},
                     {"role": "user", "content": user_prompt}],
    }, ensure_ascii=False)
    proc = subprocess.run([sys.executable, HELPER], input=payload,
                          capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"deepseek helper failed: {proc.stderr[:200]}")
    data = json.loads(proc.stdout)
    usage = data.get("usage") or {}
    _local.tokens = getattr(_local, "tokens", 0) + int(usage.get("total_tokens") or 0)
    return data["choices"][0]["message"]["content"]


def S(name, label, desc, examples, keywords, slots=(), risk="low"):
    return IntentSpec(name=name, display_name=label, description=desc,
                      examples=list(examples), keywords=list(keywords),
                      slots=list(slots), risk=risk)


def taxonomy() -> Taxonomy:
    return Taxonomy(name="p0-eval", intents=[
        S("query_weather", "查天气", "查询某城市天气、气温、是否下雨",
          ["北京天气怎么样", "明天会下雨吗", "查一下上海天气"], ["天气", "下雨", "气温"],
          [SlotSpec("city", display_name="城市", required=True, free_text=True,
                    inheritable=True, prompt="哪个城市?")]),
        S("book_flight", "订机票", "预订航班机票，需要出发地和目的地",
          ["订北京到上海的机票", "帮我买机票"], ["机票", "航班", "订票"],
          [SlotSpec("origin", display_name="出发地", required=True, free_text=True, prompt="从哪里出发?"),
           SlotSpec("destination", display_name="目的地", required=True, free_text=True, prompt="去哪里?"),
           SlotSpec("cabin", display_name="舱位", type="enum",
                    choices=["economy", "business"],
                    choice_aliases={"economy": ["经济舱"], "business": ["商务舱"]})]),
        S("book_room", "订包间", "预订包间/包厢，需要人数和时长",
          ["订一个包间", "包厢订2小时"], ["包间", "包厢"],
          [SlotSpec("party_size", display_name="人数", type="integer", required=True, unit="个人", prompt="几个人?"),
           SlotSpec("duration_hours", display_name="时长", type="integer", required=True, unit="小时", prompt="用几小时?")]),
        S("book_table", "订桌子", "预订餐厅桌位，需要时间和人数",
          ["订明天晚上的桌子", "帮我定位子"], ["订桌", "位子", "桌子"],
          [SlotSpec("party_size", display_name="人数", type="integer", required=True, unit="个人", prompt="几个人?"),
           SlotSpec("time_text", display_name="时间", free_text=True)]),
        S("transfer_money", "转账", "向某人转账汇款，高风险需确认",
          ["给小明转500块", "转账给小红"], ["转账", "转钱", "汇款"],
          [SlotSpec("recipient", display_name="收款人", required=True, free_text=True, prompt="转给谁?"),
           SlotSpec("amount", display_name="金额", type="money", required=True, prompt="转多少?")],
          risk="high"),
        S("query_order", "查订单", "查询订单状态和物流进度",
          ["查订单AB123456", "我的包裹到哪了"], ["订单", "物流", "包裹"],
          [SlotSpec("order_id", display_name="订单号", required=True,
                    pattern=r"([A-Za-z]{2}\d{6})", prompt="订单号是?")]),
        S("apply_refund", "申请退款", "对订单申请退款退货，高风险需确认",
          ["我要退款", "这个订单退掉"], ["退款", "退货"],
          [SlotSpec("order_id", display_name="订单号", required=True,
                    pattern=r"([A-Za-z]{2}\d{6})", prompt="要退款的订单号是?"),
           SlotSpec("reason", display_name="退款原因", free_text=True)], risk="high"),
        S("cancel_order", "取消订单", "取消尚未发货的订单，高风险需确认",
          ["取消这个订单"], ["取消订单"],
          [SlotSpec("order_id", display_name="订单号", required=True,
                    pattern=r"([A-Za-z]{2}\d{6})", prompt="要取消的订单号是?")], risk="high"),
        S("request_invoice", "开发票", "为订单申请开具发票",
          ["帮我开发票", "开电子发票"], ["发票", "开票"],
          [SlotSpec("order_id", display_name="订单号", required=True,
                    pattern=r"([A-Za-z]{2}\d{6})", prompt="订单号是?"),
           SlotSpec("invoice_title", display_name="发票抬头", free_text=True)]),
        S("play_music", "播放音乐", "播放歌曲",
          ["播放晴天", "我想听歌", "放首歌", "放一首歌"], ["播放", "听歌", "音乐", "放歌"],
          [SlotSpec("song", display_name="歌名", required=True, free_text=True, prompt="想听什么歌?")]),
        S("set_alarm", "定闹钟", "设置闹钟提醒时间",
          ["定个七点闹钟"], ["闹钟"],
          [SlotSpec("time", display_name="时间", type="time", required=True, prompt="几点?")]),
        S("create_reminder", "创建提醒", "创建事项提醒",
          ["提醒我开会"], ["提醒"],
          [SlotSpec("content", display_name="提醒内容", required=True, free_text=True, prompt="提醒什么?", requires_any_of=["time_text"]),
           SlotSpec("time_text", display_name="时间", free_text=True)]),
        S("control_light", "控制灯光", "打开或关闭某房间的灯",
          ["打开客厅的灯", "关掉卧室灯"], ["灯", "开灯", "关灯"],
          [SlotSpec("room", display_name="房间", required=True, free_text=True),
           SlotSpec("action", display_name="开关", type="enum", required=True,
                    choices=["on", "off"],
                    choice_aliases={"on": ["打开", "开启"], "off": ["关闭", "关掉", "关上"]})]),
        S("search_news", "搜新闻", "搜索查看新闻资讯",
          ["看看今天的新闻", "搜科技新闻"], ["新闻"],
          [SlotSpec("topic", display_name="主题", free_text=True, inheritable=True)]),
        S("send_message", "发消息", "给某人发送消息",
          ["给小明发消息"], ["发消息", "告诉"],
          [SlotSpec("recipient", display_name="收件人", required=True, free_text=True, prompt="发给谁?"),
           SlotSpec("content", display_name="内容", required=True, free_text=True, prompt="发什么?")]),
        S("query_balance", "查余额", "查询账户余额",
          ["查一下余额", "卡里还剩多少钱"], ["余额"]),
        # text 必填:裸「翻译成英文」无原文只能 clarify 追问,不能 execute。
        S("translate_text", "翻译", "把文本翻译成目标语言",
          ["翻译成英文", "把hello译成中文"], ["翻译"],
          [SlotSpec("text", display_name="原文", required=True, free_text=True,
                    prompt="要翻译什么?"),
           SlotSpec("target_lang", display_name="目标语言", type="enum", required=True,
                    choices=["zh", "en"],
                    choice_aliases={"zh": ["中文", "汉语"], "en": ["英文", "英语"]},
                    prompt="翻译成什么语言?")]),
    ])


def run_case(case):
    _local.calls = 0
    _local.tokens = 0
    engine = Engine(taxonomy(), recognizer=LLMRecognizer(chat_fn),
                    coarse_retriever=BM25Recognizer())
    state, history, rows = None, [], []
    for turn in case["turns"]:
        before = _local.calls
        result = engine.recognize(turn["text"], history=history, state=state)
        rows.append({
            "text": turn["text"], "exp_intent": turn["intent"],
            "exp_action": turn["action"], "exp_slots": turn["slots"],
            "intent": result.intent, "action": result.action.value,
            "slots": result.slots, "llm_calls": _local.calls - before,
            "source": result.source,
            "trace": [f"{s.stage}:{s.detail}" for s in result.trace],
        })
        history.append({"role": "user", "content": turn["text"]})
        state = result.next_state
    return {"id": case["id"], "bucket": case["bucket"],
            "hard_negative": case["hard_negative"], "rows": rows,
            "tokens": _local.tokens}


def score(results):
    for r in results:
        for row in r["rows"]:
            row["intent"] = row["intent"] or "unknown"
    turns = [(r, row) for r in results for row in r["rows"]]
    biz = [(r, row) for r, row in turns if row["exp_intent"] != "unknown"]
    chat = [(r, row) for r, row in turns if row["exp_intent"] == "unknown"]
    slot_total = sum(len(row["exp_slots"]) for _, row in turns)
    slot_ok = sum(1 for _, row in turns for k, v in row["exp_slots"].items()
                  if row["slots"].get(k) == v)
    misexec = [(r["id"], row) for r, row in turns if row["action"] == "execute" and (
        row["intent"] != row["exp_intent"] or row["exp_action"] != "execute"
        or any(row["slots"].get(k) != v for k, v in row["exp_slots"].items()))]
    fill_turns = [(r, row) for r, row in turns
                  if r["bucket"] == "multi" and row is not r["rows"][0]
                  and row["exp_slots"]]
    # Swallowed-answer split (turn level, primary cause). A fill
    # turn whose failing expected value was already stated in an
    # earlier turn is a first-turn inheritance gap (P1): the value
    # was never extracted/carried, so the follow-up cannot land --
    # even when that knock-on misbinds this turn's own answer.
    # Only a failing turn with no earlier-stated value counts as
    # clarify_answer_dropped (P0 gate): the answer given to the
    # focused prompt itself was dropped/misbound. Provenance is
    # surface-based (earlier expected slot, or the value's surface
    # form in an earlier user turn but not this one), so the split
    # recomputes offline from stored rows -- no dataset relabel,
    # no LLM rerun. Normalized values whose surface never appears
    # (e.g. 八 -> 8 with no earlier label) fall to the P0 bucket.
    clarify_dropped, uninherited = [], []
    for r, row in fill_turns:
        failing = {k: v for k, v in row["exp_slots"].items()
                   if row["slots"].get(k) != v}
        if not failing:
            continue
        earlier = r["rows"][:next(
            i for i, x in enumerate(r["rows"]) if x is row)]
        earlier_stated = any(
            prev["exp_slots"].get(k) == v
            or (str(v) in prev["text"] and str(v) not in row["text"])
            for k, v in failing.items() for prev in earlier)
        (uninherited if earlier_stated else clarify_dropped).append(r["id"])
    return {
        "cases": len(results), "turns": len(turns),
        "intent_acc": round(sum(row["intent"] == row["exp_intent"]
                                for _, row in turns) / len(turns), 4),
        "action_acc": round(sum(row["action"] == row["exp_action"]
                                for _, row in turns) / len(turns), 4),
        "slot_exact": f"{slot_ok}/{slot_total}",
        "slot_exact_rate": round(slot_ok / slot_total, 4) if slot_total else None,
        "misexecutions": len(misexec),
        "misexec_detail": [(i, row["text"], row["intent"], row["slots"])
                           for i, row in misexec],
        "chitchat_turns": len(chat),
        "chitchat_short_circuit": sum(
            1 for _, row in chat if row["llm_calls"] == 0
            and row["action"] == "fallback"),
        "chitchat_fallback_ok": sum(row["action"] == "fallback" for _, row in chat),
        "positive_false_reject": sum(
            1 for _, row in biz if row["action"] in ("fallback", "human")),
        "positive_turns": len(biz),
        "llm_calls": sum(row["llm_calls"] for _, row in turns),
        "llm_calls_per_turn": round(
            sum(row["llm_calls"] for _, row in turns) / len(turns), 4),
        "biz_llm_calls_per_turn": round(
            sum(row["llm_calls"] for _, row in biz) / len(biz), 4),
        "fill_turns": len(fill_turns),
        "fill_zero_llm": sum(1 for _, row in fill_turns if row["llm_calls"] == 0),
        # Total kept for continuity; the two buckets below are
        # the gated口径 (clarify = P0, uninherited = P1).
        "fill_swallowed": len(clarify_dropped) + len(uninherited),
        "clarify_answer_dropped": len(clarify_dropped),
        "clarify_answer_dropped_detail": clarify_dropped,
        "first_turn_free_text_uninherited": len(uninherited),
        "first_turn_free_text_uninherited_detail": uninherited,
        "tokens": sum(r["tokens"] for r in results),
        "by_bucket": {
            b: {
                "turns": sum(1 for r, _ in turns if r["bucket"] == b),
                "intent_acc": round(
                    sum(row["intent"] == row["exp_intent"]
                        for r, row in turns if r["bucket"] == b)
                    / max(1, sum(1 for r, _ in turns if r["bucket"] == b)), 4),
                "llm_per_turn": round(
                    sum(row["llm_calls"] for r, row in turns if r["bucket"] == b)
                    / max(1, sum(1 for r, _ in turns if r["bucket"] == b)), 4),
            } for b in sorted({r["bucket"] for r in results})},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="eval")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    here = Path(__file__).parent
    cases = [json.loads(line) for line in
             (here / "dataset.jsonl").read_text(encoding="utf-8").splitlines()]
    cases = [c for c in cases if c["split"] == args.split]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run_case, cases))
    summary = score(results)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(
            {"summary": summary, "results": results}, ensure_ascii=False, indent=1),
            encoding="utf-8")


if __name__ == "__main__":
    main()
