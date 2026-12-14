"""Generate intents.json from tools.json via the importer + hand enrichment.

This is the DESIGN-v1 §6 workflow: the tool registry is the source of
truth (outside the framework); the importer produces the taxonomy draft;
a human then adds examples / keywords / risk / slot prompts -- the parts
a tool schema cannot know. Re-run after tools.json changes; enrichment
below is keyed by intent name so it survives regeneration.

Run: PYTHONPATH=src python3 examples/general-agent/generate_intents.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from intentkit import import_tools

HERE = Path(__file__).parent

# Hand enrichment: what the tool schema does not carry.
ENRICHMENT = {
    "web_search": {
        "description": "用户明确要求联网搜索或查询最新公开信息时使用;一般知识问答、做法咨询、天气股票等直接提问不属于搜索意图,不含读取本地文件",
        "examples": ["帮我搜一下最新的 AI 新闻", "查一下量子计算的进展", "网上找找这个词的意思"],
        "keywords": ["搜一下", "搜索", "查一下", "网上找"],
    },
    "read_file": {
        "examples": ["读一下这个文件", "打开 report.md 看看", "把那个文档内容给我"],
        "keywords": ["读一下", "打开文件", "文件内容"],
        "slots": {"path": {"pattern": r"([\w./-]+\.(?:md|txt|py|json|csv|pdf|docx?))",
                           "prompt": "要读哪个文件?"}},
    },
    "write_code": {
        "examples": ["帮我写个爬虫脚本", "这段代码有 bug 帮我改改", "写一个排序函数"],
        "keywords": ["写个", "写代码", "脚本", "改 bug", "函数"],
        "risk": "medium",
        "slots": {"task": {"prompt": "想写什么代码?"}},
    },
    "book_flight": {
        "examples": ["订一张去北京的机票", "帮我买机票", "查一下飞上海的航班并订票"],
        "keywords": ["机票", "订票", "航班"],
        "risk": "high",
        "slots": {
            "from_city": {"prompt": "从哪个城市出发?"},
            "to_city": {"prompt": "飞到哪个城市?"},
            "date": {"type": "date",
                     "pattern": r"(\d{4}-\d{2}-\d{2}|明天|后天|下周[一二三四五六日天])",
                     "prompt": "哪天出发?"},
        },
    },
    "send_email": {
        "examples": ["发封邮件给张三", "给老板发个邮件汇报进度", "把报告用邮件发出去"],
        "keywords": ["发邮件", "发封邮件", "邮件发"],
        "risk": "high",
        "slots": {
            "to": {"pattern": r"([\w.+-]+@[\w-]+\.[\w.]+)", "prompt": "收件人邮箱是?"},
            "subject": {"prompt": "邮件主题是?"},
            "body": {"prompt": "邮件正文写什么?"},
        },
    },
    "check_calendar": {
        "examples": ["我明天有什么安排", "查一下日历", "这周还有什么会议"],
        "keywords": ["日历", "日程", "有什么安排", "会议安排"],
        "slots": {"date": {"type": "date"}},
    },
    "translate_text": {
        "examples": ["把这句话翻译成英文", "这段话用日语怎么说", "翻译一下这篇文章"],
        "keywords": ["翻译", "译成", "怎么说"],
        "slots": {"target_language": {"type": "enum", "choices": ["英文", "英语", "日语", "法语", "德语", "韩语", "中文"],
                                      "prompt": "翻译成哪种语言?"}},
    },
    "summarize_text": {
        "examples": ["总结一下这篇文章", "帮我概括这份报告的要点", "这篇太长了，给我摘要"],
        "keywords": ["总结", "概括", "摘要", "要点"],
        "slots": {"text": {"prompt": "要总结哪段文本?"}},
    },
    "create_reminder": {
        "description": "创建定时提醒事项(到时间提醒用户做某事);设闹钟不属于提醒",
        "examples": ["提醒我下午三点开会", "设个提醒明天交报告", "到点叫我一下"],
        "keywords": ["提醒我", "设个提醒", "到点叫"],
        "slots": {"time": {"type": "datetime",
                           "pattern": r"((?:明天|后天|今晚)?(?:早上|上午|下午|晚上)?\s*\d{1,2}[:点](?:\d{1,2}分?|半)?|明天|后天)",
                           "prompt": "什么时候提醒?"}},
    },
    "analyze_data": {
        "examples": ["分析一下这份销售数据", "这个表格里哪个月销量最高", "帮我看看这份 CSV"],
        "keywords": ["分析数据", "销售数据", "表格里", "数据分析"],
        "slots": {"file_path": {"pattern": r"([\w./-]+\.(?:csv|xlsx?|json))",
                                "prompt": "要分析哪个数据文件?"}},
    },
}


# Natural clarify order per intent (schema property order is not reliable).
SLOT_ORDER = {
    "web_search": ["query", "max_results"],
    "write_code": ["task", "language"],
    "book_flight": ["from_city", "to_city", "date", "passengers"],
    "send_email": ["to", "subject", "body"],
    "translate_text": ["text", "target_language"],
    "create_reminder": ["title", "time"],
    "analyze_data": ["file_path", "question"],
}


def main() -> None:
    tools = json.loads((HERE / "tools.json").read_text(encoding="utf-8"))
    taxonomy = import_tools(tools, name="general-agent", version="1")
    for spec in taxonomy.all():
        extra = ENRICHMENT.get(spec.name, {})
        if "description" in extra:
            spec.description = extra["description"]
        spec.examples = extra.get("examples", [])
        spec.keywords = extra.get("keywords", [])
        if "risk" in extra:
            spec.risk = extra["risk"]
        for slot in spec.slots:
            tweak = (extra.get("slots") or {}).get(slot.name) or {}
            for key, value in tweak.items():
                setattr(slot, key, value)
        order = SLOT_ORDER.get(spec.name)
        if order:
            spec.slots.sort(key=lambda s: order.index(s.name) if s.name in order else 99)
    taxonomy.save_json(HERE / "intents.json")
    print(f"wrote {HERE / 'intents.json'}: {len(taxonomy)} intents")
    warnings = taxonomy.validate()
    if warnings:
        print("warnings:", *warnings, sep="\n  ")


if __name__ == "__main__":
    main()
