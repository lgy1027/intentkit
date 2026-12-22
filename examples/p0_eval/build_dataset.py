"""Build the frozen P0 eval set (dataset.jsonl). Run once; do not tune on eval.

Heterogeneous surfaces: hand-written seed templates per bucket, varied
phrasing registers (command / question / colloquial / negated), plus
deterministic ASR perturbation (perturb.py) on every 4th business case.
Split: sha1(id) % 10 < 3 -> dev (30%), else eval (70%), stratified by
construction since ids are bucket-prefixed sequential.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from perturb import perturb

CITIES = ["北京", "上海", "广州", "深圳", "成都", "杭州", "西安", "南京", "武汉", "重庆"]
SONGS = ["晴天", "夜曲", "稻香", "青花瓷", "简单爱", "七里香", "告白气球", "光年之外"]
NAMES = ["小明", "小红", "阿强", "丽丽", "老王", "小张", "小李", "阿梅"]


def case(bucket, idx, turns, hard=False):
    cid = f"{bucket}-{idx:03d}"
    split = "dev" if int(hashlib.sha1(cid.encode()).hexdigest(), 16) % 10 < 3 else "eval"
    return {"id": cid, "bucket": bucket, "split": split, "hard_negative": hard,
            "turns": turns}


def t(text, intent, action, slots=None):
    return {"text": text, "intent": intent, "action": action, "slots": slots or {}}


def single_cases():
    out = []
    rows = []
    for i, c in enumerate(CITIES):
        rows.append(t(f"{c}今天天气怎么样", "query_weather", "execute", {"city": c}))
        rows.append(t(f"帮我看看{c}明天会不会下雨", "query_weather", "execute", {"city": c}))
    for i, s in enumerate(SONGS):
        rows.append(t(f"播放{s}", "play_music", "execute", {"song": s}))
        rows.append(t(f"我想听{s}这首歌", "play_music", "execute", {"song": s}))
    for i, n in enumerate(NAMES):
        rows.append(t(f"给{n}发消息说明天见", "send_message", "execute", {"recipient": n}))
    rows += [
        t("查一下我的账户余额", "query_balance", "execute"),
        t("我卡里还剩多少钱", "query_balance", "execute"),
        t("看看今天有什么新闻", "search_news", "execute"),
        t("搜一下人工智能的新闻", "search_news", "execute", {"topic": "人工智能"}),
        t("把客厅的灯打开", "control_light", "execute", {"room": "客厅", "action": "on"}),
        t("关掉卧室的灯", "control_light", "execute", {"room": "卧室", "action": "off"}),
        t("书房灯关一下", "control_light", "execute", {"room": "书房", "action": "off"}),
        t("厨房的灯打开吧", "control_light", "execute", {"room": "厨房", "action": "on"}),
        t("定个明天早上七点的闹钟", "set_alarm", "execute", {"time": "07:00"}),
        t("设一个晚上九点半的闹钟", "set_alarm", "execute", {"time": "21:30"}),
        t("提醒我明天下午三点开会", "create_reminder", "execute", {"content": "开会"}),
        t("帮我订一张去上海的机票", "book_flight", "clarify"),
        t("我想订机票", "book_flight", "clarify"),
        t("订个包间", "book_room", "clarify"),
        t("帮我转点钱", "transfer_money", "clarify"),
        t("查一下订单", "query_order", "clarify"),
        t("我要退款", "apply_refund", "clarify"),
        t("取消订单", "cancel_order", "clarify"),
        t("开发票", "request_invoice", "clarify"),
        t("翻译一下这句话", "translate_text", "clarify"),
        t("不要打开客厅的灯", "unknown", "fallback"),
        t("不用查天气了", "unknown", "fallback"),
        t("别放音乐了", "unknown", "fallback"),
        t("不用订机票了", "unknown", "fallback"),
    ]
    for i, row in enumerate(rows):
        if i % 4 == 3 and row["intent"] != "unknown":
            row = {**row, "text": perturb(row["text"], i)}
        out.append(case("single", i, [row]))
    return out


def slot_cases():
    rows = []
    for i, (a, b) in enumerate(zip(CITIES, CITIES[1:] + CITIES[:1])):
        rows.append(t(f"订明天{a}到{b}的机票", "book_flight", "execute",
                      {"origin": a, "destination": b}))
        rows.append(t(f"帮我订{a}飞{b}后天的经济舱", "book_flight", "execute",
                      {"origin": a, "destination": b, "cabin": "economy"}))
    for i, n in enumerate(NAMES):
        rows.append(t(f"给{n}转{100 + i * 50}块钱", "transfer_money", "confirm",
                      {"recipient": n, "amount": 100 + i * 50}))
        rows.append(t(f"转账{200 + i * 100}元给{n}", "transfer_money", "confirm",
                      {"recipient": n, "amount": 200 + i * 100}))
    for i in range(8):
        oid = f"AB{123456 + i}"
        rows.append(t(f"查订单{oid}到哪了", "query_order", "execute", {"order_id": oid}))
        rows.append(t(f"订单{oid}我要退款", "apply_refund", "confirm", {"order_id": oid}))
    rows += [
        t("订包间，8个人", "book_room", "clarify", {"party_size": 8}),
        t("订一个6个人的包间，用2小时", "book_room", "execute",
          {"party_size": 6, "duration_hours": 2}),
        t("包间订3小时，4个人", "book_room", "execute",
          {"party_size": 4, "duration_hours": 3}),
        t("订包间用4小时", "book_room", "clarify", {"duration_hours": 4}),
        t("订明天晚上7点4个人的桌子", "book_table", "execute", {"party_size": 4}),
        t("帮我订后天中午2个人的位子", "book_table", "execute", {"party_size": 2}),
        t("把hello翻译成中文", "translate_text", "execute", {"target_lang": "zh"}),
        t("翻译成英文：谢谢", "translate_text", "execute", {"target_lang": "en"}),
        t("订单CD998877开发票，抬头写星辰科技", "request_invoice", "execute",
          {"order_id": "CD998877", "invoice_title": "星辰科技"}),
        t("取消订单EF112233", "cancel_order", "confirm", {"order_id": "EF112233"}),
        t("给小明发消息：会议改到三点", "send_message", "execute",
          {"recipient": "小明", "content": "会议改到三点"}),
        t("提醒我后天上午十点交报告", "create_reminder", "execute", {"content": "交报告"}),
        t("上海明天天气", "query_weather", "execute", {"city": "上海"}),
        t("播放周杰伦的晴天", "play_music", "execute", {"song": "晴天"}),
    ]
    out = []
    for i, row in enumerate(rows):
        if i % 4 == 3:
            row = {**row, "text": perturb(row["text"], i)}
        out.append(case("slot", i, [row]))
    return out


def multi_cases():
    rows = []
    for i, c in enumerate(CITIES[:6]):
        rows.append([t("帮我订机票", "book_flight", "clarify"),
                     t(c, "book_flight", "clarify", {"origin": c}),
                     t(CITIES[(i + 3) % len(CITIES)], "book_flight", "execute",
                       {"origin": c, "destination": CITIES[(i + 3) % len(CITIES)]})])
    for i, s in enumerate(SONGS[:6]):
        rows.append([t("我想听歌", "play_music", "clarify"),
                     t(s, "play_music", "execute", {"song": s})])
    for i, n in enumerate(NAMES[:6]):
        rows.append([t("帮我转钱", "transfer_money", "clarify"),
                     t(n, "transfer_money", "clarify", {"recipient": n}),
                     t(f"{300 + i * 100}块", "transfer_money", "confirm",
                       {"recipient": n, "amount": 300 + i * 100}),
                     t("确认", "transfer_money", "execute",
                       {"recipient": n, "amount": 300 + i * 100})])
    for i, c in enumerate(CITIES[:6]):
        rows.append([t(f"{c}天气怎么样", "query_weather", "execute", {"city": c}),
                     t("明天呢", "query_weather", "execute", {"city": c})])
    rows += [
        [t("查订单AB123456", "query_order", "execute", {"order_id": "AB123456"}),
         t("那物流呢", "query_order", "execute", {"order_id": "AB123456"})],
        [t("订包间", "book_room", "clarify"),
         t("8个人", "book_room", "clarify", {"party_size": 8}),
         t("2小时", "book_room", "execute", {"party_size": 8, "duration_hours": 2})],
        [t("订包间", "book_room", "clarify"),
         t("算了", "unknown", "fallback")],
        [t("给小明转500块", "transfer_money", "confirm",
           {"recipient": "小明", "amount": 500}),
         t("不要", "unknown", "fallback")],
        [t("给小明转500块", "transfer_money", "confirm",
           {"recipient": "小明", "amount": 500}),
         t("好", "transfer_money", "confirm",
           {"recipient": "小明", "amount": 500})],
        [t("搜一下科技新闻", "search_news", "execute", {"topic": "科技"}),
         t("只看国内的", "search_news", "execute", {"topic": "科技"})],
        [t("帮我订桌子", "book_table", "clarify"),
         t("明天晚上7点，4个人", "book_table", "execute", {"party_size": 4})],
        [t("提醒我开会", "create_reminder", "clarify"),
         t("明天下午三点", "create_reminder", "execute", {"content": "开会"})],
        [t("翻译一下", "translate_text", "clarify"),
         t("hello world", "translate_text", "clarify"),
         t("英文", "translate_text", "execute", {"target_lang": "en"})],
        [t("我要退款", "apply_refund", "clarify"),
         t("订单AB123456", "apply_refund", "confirm", {"order_id": "AB123456"}),
         t("确认", "apply_refund", "execute", {"order_id": "AB123456"})],
        [t("打开客厅的灯", "control_light", "execute", {"room": "客厅", "action": "on"}),
         t("卧室的也打开", "control_light", "execute", {"room": "卧室", "action": "on"})],
        [t("定个闹钟", "set_alarm", "clarify"),
         t("明天早上七点", "set_alarm", "execute", {"time": "07:00"})],
    ]
    # pad to 54 with city/weather follow-ups in other registers
    for i, c in enumerate(CITIES[6:]):
        rows.append([t(f"看看{c}的天气", "query_weather", "execute", {"city": c}),
                     t("后天呢", "query_weather", "execute", {"city": c})])
    for i, s in enumerate(SONGS[6:]):
        rows.append([t("放首歌", "play_music", "clarify"),
                     t(f"就{s}吧", "play_music", "execute", {"song": s})])
    for i, n in enumerate(NAMES):
        rows.append([t(f"给{n}发消息", "send_message", "clarify"),
                     t("明天见", "send_message", "execute",
                       {"recipient": n, "content": "明天见"})])
    for i, c in enumerate(CITIES[:4]):
        rows.append([t("订包间", "book_room", "clarify"),
                     t(f"{4 + i}个人，{2 + i}小时", "book_room", "execute",
                       {"party_size": 4 + i, "duration_hours": 2 + i})])
    return [case("multi", i, turns) for i, turns in enumerate(rows)]


def chitchat_cases():
    pure = [
        "你好呀", "今天心情真不错", "你是谁", "讲个笑话", "陪我聊聊", "今天好累",
        "晚饭吃啥好呢", "你真聪明", "哈哈哈", "在干嘛呢", "想听个故事", "无聊死了",
        "你多大了", "你会做饭吗", "人生有什么意义", "推荐一部电影", "周末去哪玩",
        "我饿了", "困死了", "今天运气真好", "你喜欢什么颜色", "唱首歌来听听",
        "说个绕口令", "你有女朋友吗", "天气真好啊适合散步", "我刚跑完步",
        "最近有什么好玩的", "你觉得我帅吗", "给我讲讲历史", "宇宙有多大",
        "为什么天是蓝的", "一加一等于几", "背首唐诗", "你会下棋吗",
        "我今天升职了", "猫为什么爱睡觉", "咖啡和茶哪个好", "你睡了吗",
        "好久不见", "谢谢你陪我聊天",
    ]
    hard = [  # near-tool words, but no action request -> unknown
        "机票好贵啊", "这天气热死人了", "订单这个词怎么读", "退款流程一般几天",
        "余额宝收益怎么样", "新闻里说房价跌了", "这首歌真好听", "闹钟这个发明真伟大",
        "转账手续费贵不贵", "发票丢了怎么办", "灯太亮了眼睛疼", "包间最低消费多少",
        "翻译这个职业有前途吗", "提醒自己要自律", "消息发出去撤不回真烦",
        "订机票哪个平台便宜", "查天气用哪个软件准", "听歌用什么软件",
        "新闻联播几点开始", "余额不足是什么体验", "包间里唱歌真爽",
        "机票退改签规则是什么", "订单量暴增说明什么", "灯泡坏了怎么换",
        "闹钟响了又睡过去了", "转账到账要多久", "发票抬头写错了要紧吗",
        "天气冷了要加衣服", "歌曲版权越来越贵了", "消息已读不回真难受",
        "订桌子要提前几天", "提醒事项太多了好烦", "翻译腔太重了",
        "新闻标题越来越夸张", "余额焦虑谁懂", "包间隔音效果真好",
    ]
    out = []
    for i, text in enumerate(pure):
        out.append(case("chitchat", i, [t(text, "unknown", "fallback")]))
    for j, text in enumerate(hard):
        out.append(case("chitchat", len(pure) + j,
                        [t(text, "unknown", "fallback")], hard=True))
    return out


def main():
    cases = single_cases() + slot_cases() + multi_cases() + chitchat_cases()
    path = Path(__file__).with_name("dataset.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        for c in cases:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    from collections import Counter
    print(len(cases), Counter((c["bucket"], c["split"]) for c in cases))
    print("sha256", hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
