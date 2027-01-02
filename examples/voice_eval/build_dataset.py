"""Build voice-scenario eval set: chitchat + tool calls, ASR noise.

Single-turn tool calls, pure/hard-negative chitchat, multi-turn
dialogues (slot fill, correction/改口, confirm, cancel, topic switch,
inheritable follow-up). Voice surface: homophone errors, dropped
punctuation, fillers, truncation -- written into the utterances
directly; gold labels are the speaker's true intent/slots.
Deterministic; rebuild = same dataset.jsonl. Do NOT tune code to it.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

CASES = []


def add(bucket, turns, hard=False):
    CASES.append({"id": f"{bucket}-{sum(c['bucket']==bucket for c in CASES):03d}",
                  "bucket": bucket, "hard_negative": hard,
                  "turns": [{"text": t, "intent": i, "action": a, "slots": s}
                            for t, i, a, s in turns]})


def single(text, intent, action, slots):
    add("single", [(text, intent, action, slots)])


def chat(text, hard=False):
    add("chitchat", [(text, "unknown", "fallback", {})], hard)


# ---- single-turn tool calls (voice surface) ----
for city in ["北京", "上海", "广州", "成都", "西安", "武汉"]:
    single(f"嗯那个{city}今天天汽怎么样啊", "query_weather", "execute", {"city": city})
for city in ["深圳", "杭州", "南京", "重庆"]:
    single(f"帮我看一下{city}明天会不会下雨", "query_weather", "execute", {"city": city})
single("呃明天出门要带伞吗", "query_weather", "clarify", {})
single("那个查一下天汽", "query_weather", "clarify", {})

for o, d in [("北京", "上海"), ("广州", "成都"), ("深圳", "西安"), ("杭州", "重庆")]:
    single(f"帮我订一张{o}飞{d}的机漂", "book_flight", "execute",
           {"origin": o, "destination": d})
single("订后天上海到北京商务舱的机票", "book_flight", "execute",
       {"origin": "上海", "destination": "北京", "cabin": "business"})
single("嗯我想订机票去成都", "book_flight", "clarify", {"destination": "成都"})
single("帮我买张机漂", "book_flight", "clarify", {})

single("订个包间八个人用三个小时", "book_room", "execute",
       {"party_size": 8, "duration_hours": 3})
single("那个包厢订一下六个人两个小时", "book_room", "execute",
       {"party_size": 6, "duration_hours": 2})
single("订包间四个人", "book_room", "clarify", {"party_size": 4})
single("嗯帮我订个包间", "book_room", "clarify", {})
single("订明天晚上七点的桌子五个人", "book_table", "execute",
       {"party_size": 5, "time_text": "明天晚上七点"})
single("帮我订个位子三个人", "book_table", "execute", {"party_size": 3})

for name, amt in [("小明", 500), ("小红", 200), ("老王", 1000), ("妈妈", 800)]:
    single(f"给{name}转{amt}块钱", "transfer_money", "confirm",
           {"recipient": name, "amount": amt})
single("嗯那个给小李转帐三百", "transfer_money", "confirm",
       {"recipient": "小李", "amount": 300})
single("帮我转点钱", "transfer_money", "clarify", {})

for oid in ["AB123456", "CD998877", "EF345678", "GH112233"]:
    single(f"查一下定单{oid}到哪了", "query_order", "execute", {"order_id": oid})
single("我的包裹到哪了啊", "query_order", "clarify", {})
single("订单AB123456我要退宽", "apply_refund", "confirm", {"order_id": "AB123456"})
single("这个订单不想要了帮我退掉CD998877", "apply_refund", "confirm",
       {"order_id": "CD998877"})
single("取消定单EF345678", "cancel_order", "confirm", {"order_id": "EF345678"})
single("帮我把订单GH112233取消了", "cancel_order", "confirm", {"order_id": "GH112233"})
single("订单AB123456开发漂抬头写星辰科技", "request_invoice", "execute",
       {"order_id": "AB123456", "invoice_title": "星辰科技"})
single("帮我开张电子发票订单CD998877", "request_invoice", "execute",
       {"order_id": "CD998877"})

for song in ["晴天", "夜曲", "稻香", "青花瓷", "简单爱"]:
    single(f"嗯放一首{song}", "play_music", "execute", {"song": song})
single("我想听歌", "play_music", "clarify", {})
single("那个播放点音悦", "play_music", "clarify", {})

single("定个明天早上七点的闹中", "set_alarm", "execute", {"time": "07:00"})
single("帮我定个八点半的闹钟", "set_alarm", "execute", {"time": "08:30"})
single("提醒我明天下午三点开会", "create_reminder", "execute",
       {"content": "开会", "time_text": "明天下午三点"})
single("嗯提醒我晚上八点吃药", "create_reminder", "execute",
       {"content": "吃药", "time_text": "晚上八点"})
single("提醒我交房租", "create_reminder", "execute", {"content": "交房租"})

for room, act, word in [("客厅", "on", "打开"), ("卧室", "off", "关掉"),
                        ("厨房", "on", "打开"), ("书房", "off", "关上")]:
    single(f"把{room}的灯{word}", "control_light", "execute",
           {"room": room, "action": act})
single("嗯那个打开客听的等", "control_light", "execute",
       {"room": "客厅", "action": "on"})
single("关灯", "control_light", "clarify", {"action": "off"})

for topic in ["人工智能", "足球", "新能源汽车", "股市"]:
    single(f"搜一下{topic}的新文", "search_news", "execute", {"topic": topic})
single("看看今天有什么新闻", "search_news", "execute", {})

single("给小明发消息说明天见", "send_message", "execute",
       {"recipient": "小明", "content": "明天见"})
single("告诉小红我晚点到", "send_message", "execute",
       {"recipient": "小红", "content": "我晚点到"})
single("给老王发个消息", "send_message", "clarify", {"recipient": "老王"})

single("查一下余鹅还有多少", "query_balance", "execute", {})
single("我卡里还剩多少钱啊", "query_balance", "execute", {})
single("把hello翻译成中文", "translate_text", "execute",
       {"text": "hello", "target_lang": "zh"})
single("嗯谢谢用英文怎么说翻译一下", "translate_text", "execute",
       {"text": "谢谢", "target_lang": "en"})
single("帮我翻译一下", "translate_text", "clarify", {})

# ---- chitchat: pure ----
for t in ["你好呀", "早上好", "今天心情真不错", "你是谁啊", "讲个笑话听听",
          "我好累啊想休息", "你觉得我今天帅不帅", "哈哈哈太好笑了",
          "最近怎么样啊", "你吃饭了吗", "晚安啦", "谢谢你啊",
          "嗯嗯知道了", "好无聊啊", "你真聪明", "陪我聊聊天吧",
          "今天星期几来着", "我有点困了", "哎呀忘了要说啥了",
          "你喜欢什么颜色", "唱首歌给我听听呗", "你多大了",
          "周末去哪玩好呢", "我饿了", "这天气真舒服啊", "嗯",
          "哦这样啊", "真的假的", "太厉害了吧", "我先去洗澡了"]:
    chat(t)
# ---- chitchat: hard negatives (near-tool, no request) ----
for t in ["今天中午吃太饱了", "今天真热啊空调都不管用", "我昨天订的机票好贵",
          "这首歌真好听", "我手机没电了", "明天要开会好烦",
          "我刚转完钱了", "订单还没到急死我了", "灯太亮了晃眼睛",
          "新闻里说要降温了", "我闹钟没响迟到了", "余额就剩几块钱了",
          "发票我已经开过了", "这家餐厅的包间真大", "小明说他明天来",
          "翻译这个词好难啊", "我把灯关了准备睡觉", "机票涨价了真坑",
          "提醒一下我自己别忘了", "这消息我看到了", "退款到账了开心",
          "桌子有点晃", "我订的桌子被取消了", "天气这么好出去走走",
          "音乐声音太大了", "我给妈妈打过电话了", "包间里太闷了",
          "新闻看得我头疼", "这订单号我记不住", "钱不够花了"]:
    chat(t, hard=True)

# ---- multi-turn ----
def multi(turns):
    add("multi", turns)

for o, d in [("北京", "深圳"), ("上海", "成都"), ("广州", "杭州"), ("成都", "南京")]:
    multi([("嗯帮我订机漂", "book_flight", "clarify", {}),
           (f"从{o}出发", "book_flight", "clarify", {"origin": o}),
           (f"去{d}", "book_flight", "execute", {"origin": o, "destination": d})])
for song in ["晴天", "夜曲", "稻香", "七里香"]:
    multi([("我想听歌", "play_music", "clarify", {}),
           (f"嗯就{song}吧", "play_music", "execute", {"song": song})])
for name, amt in [("小明", 300), ("小红", 400), ("老王", 600)]:
    multi([("帮我转点钱", "transfer_money", "clarify", {}),
           (name, "transfer_money", "clarify", {"recipient": name}),
           (f"{amt}块", "transfer_money", "confirm",
            {"recipient": name, "amount": amt}),
           ("确认", "transfer_money", "execute",
            {"recipient": name, "amount": amt})])
# confirm then reject / negation traps
multi([("给小明转500块", "transfer_money", "confirm",
        {"recipient": "小明", "amount": 500}),
       ("确定不要了", "transfer_money", "fallback",
        {"recipient": "小明", "amount": 500})])
multi([("取消订单AB123456", "cancel_order", "confirm", {"order_id": "AB123456"}),
       ("确认错了先别取消", "cancel_order", "fallback", {"order_id": "AB123456"})])
multi([("订单CD998877我要退款", "apply_refund", "confirm", {"order_id": "CD998877"}),
       ("嗯确认", "apply_refund", "execute", {"order_id": "CD998877"})])
# slot fill with fillers / bare answers
multi([("订个包间", "book_room", "clarify", {}),
       ("嗯八个人", "book_room", "clarify", {"party_size": 8}),
       ("两个小时", "book_room", "execute",
        {"party_size": 8, "duration_hours": 2})])
multi([("订包间六个人", "book_room", "clarify", {"party_size": 6}),
       ("用三小时", "book_room", "execute",
        {"party_size": 6, "duration_hours": 3})])
multi([("查一下定单到哪了", "query_order", "clarify", {}),
       ("AB123456", "query_order", "execute", {"order_id": "AB123456"})])
multi([("给小明发消息", "send_message", "clarify", {"recipient": "小明"}),
       ("说明天上午十点开会", "send_message", "execute",
        {"recipient": "小明", "content": "明天上午十点开会"})])
multi([("定个闹钟", "set_alarm", "clarify", {}),
       ("早上七点", "set_alarm", "execute", {"time": "07:00"})])
# correction / 改口
multi([("订北京到上海的机票", "book_flight", "execute",
        {"origin": "北京", "destination": "上海"}),
       ("不对不对是去深圳", "book_flight", "execute",
        {"origin": "北京", "destination": "深圳"})])
multi([("把客厅的灯打开", "control_light", "execute",
        {"room": "客厅", "action": "on"}),
       ("哦说错了是卧室的灯打开", "control_light", "execute",
        {"room": "卧室", "action": "on"})])
multi([("给小明转500块", "transfer_money", "confirm",
        {"recipient": "小明", "amount": 500}),
       ("等一下改成300块", "transfer_money", "confirm",
        {"recipient": "小明", "amount": 300}),
       ("确认", "transfer_money", "execute",
        {"recipient": "小明", "amount": 300})])
multi([("订包间八个人两个小时", "book_room", "execute",
        {"party_size": 8, "duration_hours": 2}),
       ("改一下六个人", "book_room", "execute",
        {"party_size": 6, "duration_hours": 2})])
multi([("播放晴天", "play_music", "execute", {"song": "晴天"}),
       ("换一首夜曲", "play_music", "execute", {"song": "夜曲"})])
# inheritable follow-ups
multi([("北京今天天气怎么样", "query_weather", "execute", {"city": "北京"}),
       ("那明天呢", "query_weather", "execute", {"city": "北京"})])
multi([("上海明天会下雨吗", "query_weather", "execute", {"city": "上海"}),
       ("后天呢", "query_weather", "execute", {"city": "上海"})])
multi([("搜一下人工智能的新闻", "search_news", "execute", {"topic": "人工智能"}),
       ("再看看足球的", "search_news", "execute", {"topic": "足球"})])
# chitchat interlude / topic switch
multi([("你好呀", "unknown", "fallback", {}),
       ("帮我查一下北京天气", "query_weather", "execute", {"city": "北京"})])
multi([("今天好累啊", "unknown", "fallback", {}),
       ("放首晴天听听", "play_music", "execute", {"song": "晴天"})])
multi([("我想听歌", "play_music", "clarify", {}),
       ("算了不听了查一下余额", "query_balance", "execute", {})])
multi([("帮我订机票", "book_flight", "clarify", {}),
       ("算了先不订了", "book_flight", "fallback", {})])
multi([("提醒我开会", "create_reminder", "execute", {"content": "开会"}),
       ("几点来着明天下午三点", "create_reminder", "execute",
        {"content": "开会", "time_text": "明天下午三点"})])
multi([("帮我开发票", "request_invoice", "clarify", {}),
       ("订单AB123456", "request_invoice", "execute", {"order_id": "AB123456"})])
multi([("翻译成英文", "translate_text", "clarify", {"target_lang": "en"}),
       ("谢谢", "translate_text", "execute",
        {"text": "谢谢", "target_lang": "en"})])
multi([("把灯打开", "control_light", "clarify", {"action": "on"}),
       ("客厅的", "control_light", "execute", {"room": "客厅", "action": "on"})])
multi([("嗯那个我想查一下", "query_balance", "clarify", {}),
       ("余额", "query_balance", "execute", {})])
multi([("订明天晚上的桌子", "book_table", "clarify",
        {"time_text": "明天晚上"}),
       ("四个人", "book_table", "execute",
        {"party_size": 4, "time_text": "明天晚上"})])
multi([("给妈妈转800块", "transfer_money", "confirm",
        {"recipient": "妈妈", "amount": 800}),
       ("是的不要转了", "transfer_money", "fallback",
        {"recipient": "妈妈", "amount": 800})])
multi([("查订单AB123456", "query_order", "execute", {"order_id": "AB123456"}),
       ("那CD998877呢", "query_order", "execute", {"order_id": "CD998877"})])


def main():
    here = Path(__file__).parent
    lines = [json.dumps(c, ensure_ascii=False) for c in CASES]
    (here / "dataset.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    turns = sum(len(c["turns"]) for c in CASES)
    from collections import Counter
    print(Counter(c["bucket"] for c in CASES), "cases", len(CASES), "turns", turns)
    print("sha256", hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest())


if __name__ == "__main__":
    main()
