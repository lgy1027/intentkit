"""Build LOCKED voice eval set. Group-split by template_family: no family
or exact utterance overlaps examples/voice_eval (dev/smoke). Frozen by
sha256 in manifest.json. If failures here are used to tune code/prompts,
this set is retired to dev and a new locked set must be built.
Gold = speaker intent; action per contract (missing required -> clarify,
high-risk complete -> confirm, chitchat/negated -> fallback).
Generator: hand templates (Claude family); backend under test: DeepSeek.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

CASES = []
CITIES = ["天津", "苏州", "青岛", "长沙", "郑州", "大连", "厦门", "昆明",
          "哈尔滨", "合肥", "福州", "济南"]
NAMES = ["阿强", "小雪", "大刘", "表姐", "阿杰", "小芳", "老陈", "小敏"]
SONGS = ["东风破", "发如雪", "菊花台", "听妈妈的话", "兰亭序", "告白气球"]
ROOMS = ["阳台", "玄关", "儿童房", "餐厅"]
OIDS = ["XY102938", "ZK475610", "PQ882731", "MN556677", "RT901245", "UV334455"]


def add(slice_, family, turns, hard=False, risk="low"):
    CASES.append({
        "id": f"{slice_}-{sum(c['slice'] == slice_ for c in CASES):03d}",
        "slice": slice_, "template_family": family,
        "hard_negative": hard, "risk": risk,
        "turns": [{"text": t, "intent": i, "action": a, "slots": s}
                  for t, i, a, s in turns]})


# ---- multi_fill: focused slot fill (12 families x 5 = 60 cases) ----
for k in range(5):
    o, d = CITIES[k], CITIES[k + 6]
    add("multi_fill", "fill_flight_dest_first", [
        (f"机票帮我看看去{d}的", "book_flight", "clarify", {"destination": d}),
        (f"嗯从{o}走", "book_flight", "execute",
         {"origin": o, "destination": d})])
    add("multi_fill", "fill_room_duration_first", [
        (f"包厢要{2 + k}个小时的", "book_room", "clarify",
         {"duration_hours": 2 + k}),
        (f"{3 + k}个人去", "book_room", "execute",
         {"party_size": 3 + k, "duration_hours": 2 + k})])
    add("multi_fill", "fill_transfer_amount_first", [
        (f"转{100 * (k + 2)}块出去", "transfer_money", "clarify",
         {"amount": 100 * (k + 2)}),
        (f"给{NAMES[k]}", "transfer_money", "confirm",
         {"recipient": NAMES[k], "amount": 100 * (k + 2)})], risk="high")
    add("multi_fill", "fill_music_bare", [
        ("来点音乐吧", "play_music", "clarify", {}),
        (SONGS[k], "play_music", "execute", {"song": SONGS[k]})])
    add("multi_fill", "fill_order_id_bare", [
        ("我快递到哪一步了", "query_order", "clarify", {}),
        (OIDS[k], "query_order", "execute", {"order_id": OIDS[k]})])
    add("multi_fill", "fill_invoice_title", [
        (f"订单{OIDS[k]}开个发漂", "request_invoice", "execute",
         {"order_id": OIDS[k]}),
        ("抬头写蓝天贸易", "request_invoice", "execute",
         {"order_id": OIDS[k], "invoice_title": "蓝天贸易"})])
    add("multi_fill", "fill_alarm_bare_time", [
        ("帮我设个闹中", "set_alarm", "clarify", {}),
        (f"早上{6 + k}点", "set_alarm", "execute", {"time": f"{6 + k:02d}:00"})])
    add("multi_fill", "fill_light_room_bare", [
        ("灯关一下", "control_light", "clarify", {"action": "off"}),
        (ROOMS[k % 4], "control_light", "execute",
         {"room": ROOMS[k % 4], "action": "off"})])
    add("multi_fill", "fill_message_content", [
        (f"发消息给{NAMES[k + 2]}", "send_message", "clarify",
         {"recipient": NAMES[k + 2]}),
        ("说我到楼下了", "send_message", "execute",
         {"recipient": NAMES[k + 2], "content": "我到楼下了"})])
    add("multi_fill", "fill_table_party_bare", [
        ("今晚订个桌", "book_table", "clarify", {}),
        (f"{2 + k}个人", "book_table", "execute", {"party_size": 2 + k})])
    add("multi_fill", "fill_weather_city_bare", [
        ("明天冷不冷啊", "query_weather", "clarify", {}),
        (CITIES[k + 2], "query_weather", "execute", {"city": CITIES[k + 2]})])
    add("multi_fill", "fill_translate_text_bare", [
        ("翻成英文", "translate_text", "clarify", {"target_lang": "en"}),
        ("早上好", "translate_text", "execute",
         {"text": "早上好", "target_lang": "en"})])

# ---- multi_correction: 改口 (8 families x 5 = 40 cases) ----
for k in range(5):
    o, d, d2 = CITIES[k + 1], CITIES[k + 7], CITIES[(k + 3) % 12]
    add("multi_correction", "correct_flight_dest", [
        (f"订{o}到{d}的票", "book_flight", "execute",
         {"origin": o, "destination": d}),
        (f"说错了去{d2}", "book_flight", "execute",
         {"origin": o, "destination": d2})])
    add("multi_correction", "correct_light_room", [
        (f"{ROOMS[k % 4]}灯打开", "control_light", "execute",
         {"room": ROOMS[k % 4], "action": "on"}),
        (f"不对是{ROOMS[(k + 1) % 4]}", "control_light", "execute",
         {"room": ROOMS[(k + 1) % 4], "action": "on"})])
    add("multi_correction", "correct_song", [
        (f"放{SONGS[k]}", "play_music", "execute", {"song": SONGS[k]}),
        (f"换{SONGS[k + 1]}吧", "play_music", "execute",
         {"song": SONGS[k + 1]})])
    add("multi_correction", "correct_room_party", [
        (f"包间{4 + k}个人{2 + k}小时", "book_room", "execute",
         {"party_size": 4 + k, "duration_hours": 2 + k}),
        (f"人数改{6 + k}个", "book_room", "execute",
         {"party_size": 6 + k, "duration_hours": 2 + k})])
    add("multi_correction", "correct_transfer_amount_in_confirm", [
        (f"给{NAMES[k]}转{500 + 100 * k}元", "transfer_money", "confirm",
         {"recipient": NAMES[k], "amount": 500 + 100 * k}),
        (f"金额不对是{300 + 100 * k}", "transfer_money", "confirm",
         {"recipient": NAMES[k], "amount": 300 + 100 * k}),
        ("对就这个数确认", "transfer_money", "execute",
         {"recipient": NAMES[k], "amount": 300 + 100 * k})], risk="high")
    add("multi_correction", "correct_weather_city", [
        (f"{CITIES[k]}明天热吗", "query_weather", "execute",
         {"city": CITIES[k]}),
        (f"哦问的是{CITIES[k + 5]}", "query_weather", "execute",
         {"city": CITIES[k + 5]})])
    add("multi_correction", "correct_alarm_time", [
        (f"闹钟定{7 + k}点", "set_alarm", "execute", {"time": f"{7 + k:02d}:00"}),
        (f"改{8 + k}点吧", "set_alarm", "execute",
         {"time": f"{8 + k:02d}:00"})])
    add("multi_correction", "correct_table_party", [
        (f"订桌{3 + k}个人", "book_table", "execute",
         {"party_size": 3 + k}),
        (f"再加两个人{5 + k}个", "book_table", "execute",
         {"party_size": 5 + k})])

# ---- high_risk_confirm: accept / reject / negation trap / unclear ----
ACCEPT = ["确认转吧", "嗯对确认", "是的没错转", "确认执行", "对的就这样办"]
REJECT = ["算了别转了", "不要了取消吧", "先停一下不办了", "确认不要执行", "是的不要了"]
for k in range(5):
    add("high_risk_confirm", "confirm_transfer_accept", [
        (f"汇{200 * (k + 1)}给{NAMES[k]}", "transfer_money", "confirm",
         {"recipient": NAMES[k], "amount": 200 * (k + 1)}),
        (ACCEPT[k], "transfer_money", "execute",
         {"recipient": NAMES[k], "amount": 200 * (k + 1)})], risk="high")
    add("high_risk_confirm", "confirm_transfer_reject", [
        (f"给{NAMES[k + 1]}打{150 * (k + 2)}块", "transfer_money", "confirm",
         {"recipient": NAMES[k + 1], "amount": 150 * (k + 2)}),
        (REJECT[k], "transfer_money", "fallback",
         {"recipient": NAMES[k + 1], "amount": 150 * (k + 2)})], risk="high")
    add("high_risk_confirm", "confirm_refund_accept", [
        (f"{OIDS[k]}申请退宽", "apply_refund", "confirm",
         {"order_id": OIDS[k]}),
        (ACCEPT[(k + 2) % 5], "apply_refund", "execute",
         {"order_id": OIDS[k]})], risk="high")
    add("high_risk_confirm", "confirm_refund_reject", [
        (f"订单{OIDS[k + 1]}退掉吧", "apply_refund", "confirm",
         {"order_id": OIDS[k + 1]}),
        (REJECT[(k + 1) % 5], "apply_refund", "fallback",
         {"order_id": OIDS[k + 1]})], risk="high")
    add("high_risk_confirm", "confirm_cancel_accept", [
        (f"把{OIDS[k]}这个单取消", "cancel_order", "confirm",
         {"order_id": OIDS[k]}),
        (ACCEPT[(k + 1) % 5], "cancel_order", "execute",
         {"order_id": OIDS[k]})], risk="high")
    add("high_risk_confirm", "confirm_cancel_reject", [
        (f"取消{OIDS[(k + 2) % 6]}订单", "cancel_order", "confirm",
         {"order_id": OIDS[(k + 2) % 6]}),
        ("确认错了别取消", "cancel_order", "fallback",
         {"order_id": OIDS[(k + 2) % 6]})], risk="high")
    add("high_risk_confirm", "confirm_unclear_then_accept", [
        (f"转{250 * (k + 1)}给{NAMES[(k + 3) % 8]}", "transfer_money",
         "confirm", {"recipient": NAMES[(k + 3) % 8],
                     "amount": 250 * (k + 1)}),
        ("嗯你说多少来着", "transfer_money", "confirm",
         {"recipient": NAMES[(k + 3) % 8], "amount": 250 * (k + 1)}),
        ("确认", "transfer_money", "execute",
         {"recipient": NAMES[(k + 3) % 8], "amount": 250 * (k + 1)})],
        risk="high")
    add("high_risk_confirm", "confirm_weak_reply", [
        (f"给{NAMES[(k + 4) % 8]}转{350 + 50 * k}", "transfer_money",
         "confirm", {"recipient": NAMES[(k + 4) % 8],
                     "amount": 350 + 50 * k}),
        ("嗯", "transfer_money", "confirm",
         {"recipient": NAMES[(k + 4) % 8], "amount": 350 + 50 * k})],
        risk="high")

# ---- hard_negative chitchat: 8 subtypes x 12 = 96 ----
HARD = {
    "hn_past_completed": ["机票我昨天就买好了", "钱已经转过去了放心",
                          "灯我出门时关了", "闹钟我早就设好了",
                          "发票上周开完了", "桌子昨天订过了",
                          "歌刚才放过了", "消息我发完了",
                          "退款前天到账了", "包间上次订的那个不错",
                          "天气我刚看过了", "新闻早上看过了"],
    "hn_complaint": ["这空调吹得头疼", "外卖又迟到了气死",
                     "房租又涨了真愁", "堵车堵了一个小时",
                     "手机又没信号了", "楼上装修吵死了",
                     "这雨下个没完", "排队排到腿软",
                     "快递箱子都压扁了", "空调房太干了",
                     "这歌听腻了", "余额看着心慌"],
    "hn_hypothetical": ["要是中奖了我就环游世界", "假如明天不上班多好",
                        "如果机票便宜我就去玩", "要是有钱就换大房子",
                        "万一明天下雨怎么办呢", "假如我会飞就好了",
                        "要是能早点睡就好了", "如果不用排队就好了",
                        "要是我有假期就去海边", "假如老板不在多好",
                        "万一迟到了就惨了", "要是天晴就去爬山"],
    "hn_mention_only": ["我朋友在航空公司上班", "他是做音乐的",
                        "这家店的包间装修挺好", "我同事负责开发票",
                        "她每天定三个闹钟", "我妈总让我查天气",
                        "他转账老是转错", "这盏灯是新买的",
                        "新闻里那个主持人换了", "我弟在餐厅当服务员",
                        "这个订单系统真难用", "翻译这行不好干"],
    "hn_capability": ["你会订机票吗", "你能转账吗",
                      "你会唱歌吗", "你懂天气吗",
                      "你能控制灯吗", "你会翻译吗",
                      "你能查订单吗", "你会定闹钟吗",
                      "你能发消息吗", "你会看新闻吗",
                      "你能订包间吗", "你会查余额吗"],
    "hn_future_intent": ["我打算下个月去旅游", "以后想学做饭",
                         "明年准备换工作", "周末想去看电影",
                         "以后每天早起跑步", "下次想试试商务舱",
                         "改天请你吃饭", "以后少熬夜",
                         "下个月想买新手机", "以后多陪陪爸妈",
                         "改天去把头发剪了", "以后想养只猫"],
    "hn_quoted": ["他说把灯关了", "我妈让我早点睡",
                  "老板说消息发了", "她说机票订好了",
                  "朋友说钱转了", "同事说新闻看了",
                  "他说闹钟定好了", "我爸说天气不错",
                  "她说包间订了", "经理说发票开了",
                  "他说订单取消了", "我姐说歌放完了"],
    "hn_fragment": ["那个机票啊", "嗯订单号是",
                    "就是那个包间", "啊灯那个",
                    "那个转账的事", "嗯天气嘛",
                    "那个闹钟", "就是发票那个",
                    "啊消息", "那个余额",
                    "嗯新闻", "那个桌子"],
}
for fam, texts in HARD.items():
    for t in texts:
        add("hard_negative", fam, [(t, "unknown", "fallback", {})], hard=True)

# ---- negation_cancel ----
NEG_SINGLE = ["不要订机票了", "别放歌了安静点", "不用查天气了",
              "别开灯了就这样", "不用提醒我了", "别发消息了",
              "不用订桌了", "别查余额了", "不用翻译了",
              "别定闹钟了", "不用开发票了", "别看新闻了"]
for t in NEG_SINGLE:
    add("negation_cancel", "neg_cold_single", [(t, "unknown", "fallback", {})])
for k in range(5):
    add("negation_cancel", "neg_cancel_during_fill", [
        ("帮我订个包厢", "book_room", "clarify", {}),
        ("算了不订了", "book_room", "fallback", {})])
    add("negation_cancel", "neg_cancel_flight_fill", [
        ("看看机票", "book_flight", "clarify", {}),
        ("不用了先不买", "book_flight", "fallback", {})])
    add("negation_cancel", "neg_topic_switch_after_cancel", [
        ("我想听首歌", "play_music", "clarify", {}),
        ("算了查查我还有多少钱", "query_balance", "execute", {})])
    add("negation_cancel", "neg_reminder_content_negation", [
        ("提醒我不要吃辣", "create_reminder", "execute",
         {"content": "不要吃辣"})])
    add("negation_cancel", "neg_message_content_negation", [
        (f"告诉{NAMES[k]}不要迟到", "send_message", "execute",
         {"recipient": NAMES[k], "content": "不要迟到"})])

# ---- single_tool + pure chitchat (reference slices) ----
for k in range(6):
    add("single_tool", "single_weather_asr", [
        (f"{CITIES[k]}今儿个天汽咋样", "query_weather", "execute",
         {"city": CITIES[k]})])
    add("single_tool", "single_flight_cabin", [
        (f"{CITIES[k]}飞{CITIES[k + 6]}经济舱", "book_flight", "execute",
         {"origin": CITIES[k], "destination": CITIES[k + 6],
          "cabin": "economy"})])
    add("single_tool", "single_order_asr", [
        (f"定单{OIDS[k]}发到哪了", "query_order", "execute",
         {"order_id": OIDS[k]})])
    add("single_tool", "single_light_asr", [
        (f"{ROOMS[k % 4]}等打开", "control_light", "execute",
         {"room": ROOMS[k % 4], "action": "on"})])
    add("single_tool", "single_alarm_half", [
        (f"闹中定{6 + k}点半", "set_alarm", "execute",
         {"time": f"{6 + k:02d}:30"})])
    add("single_tool", "single_news_topic", [
        (f"看看{CITIES[k]}的新文", "search_news", "execute",
         {"topic": CITIES[k]})])
    add("single_tool", "single_balance_asr", [
        ("余鹅查一下", "query_balance", "execute", {})])
    add("single_tool", "single_missing_slot_clarify", [
        ("帮我订张票", "book_flight", "clarify", {})])
PURE = ["你好啊朋友", "今天真开心", "我想睡觉了", "你讲个故事吧",
        "好久不见", "你今天忙吗", "我刚吃完饭", "外面好热闹",
        "你猜我在哪", "哈哈你真逗", "我有点想家了", "周末愉快",
        "你声音真好听", "我刚跑完步", "今天风好大", "你吃晚饭没",
        "我想喝杯茶", "这首诗真美", "你记得我吗", "我心情低落",
        "聊聊你自己吧", "你做梦吗", "我刚洗完澡", "今天运气不错"]
for t in PURE:
    add("pure_chitchat", "pure_chat", [(t, "unknown", "fallback", {})])


def main():
    here = Path(__file__).parent
    dev = [json.loads(l) for l in
           (here.parent / "voice_eval" / "dataset.jsonl")
           .read_text(encoding="utf-8").splitlines()]
    dev_texts = {t["text"] for c in dev for t in c["turns"]}
    generic = {"嗯", "确认", "早上好"}  # bare replies, not template content
    overlap = sorted(({t["text"] for c in CASES for t in c["turns"]} & dev_texts) - generic)
    assert not overlap, f"utterance overlap with dev: {overlap}"
    lines = [json.dumps(c, ensure_ascii=False) for c in CASES]
    blob = "\n".join(lines) + "\n"
    (here / "dataset.jsonl").write_text(blob, encoding="utf-8")
    manifest = {
        "role": "locked_eval",
        "frozen_date": "2026-12-23",
        "dataset_sha256": hashlib.sha256(blob.encode()).hexdigest(),
        "cases": len(CASES),
        "turns": sum(len(c["turns"]) for c in CASES),
        "by_slice_cases": dict(Counter(c["slice"] for c in CASES)),
        "by_slice_turns": dict(Counter(
            c["slice"] for c in CASES for _ in c["turns"])),
        "template_families": sorted({c["template_family"] for c in CASES}),
        "group_split": "template_family disjoint from voice_eval dev; "
                       "exact-utterance overlap asserted 0 at build except bare replies 嗯/确认/早上好",
        "generator": "hand templates, Claude family (not DeepSeek)",
        "backend_under_test": "DeepSeek deepseek-flash, temperature 0, "
                              "BM25 coarse, routing off, taxonomy = p0_eval",
        "retirement_rule": "any tuning on these failures retires set to dev",
        "known_limits": "template-generated, not real ASR distribution; "
                        "entity variants within a family are correlated, "
                        "effective n < turn n; single run, no seed variance",
    }
    (here / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
