"""Offline BM25 retrieval smoke test. Run with PYTHONPATH=src.

Synthetic catalogs measure retrieval only, not end-to-end task success.
Include label corruption, competing actions and MCP-style ASCII names.
"""

from statistics import median
from time import perf_counter

from intentkit import IntentSpec, Taxonomy
from intentkit.models import RecognitionRequest
from intentkit.recognizers.plugins import BM25Recognizer


# Label, user paraphrase, degraded transcription
TASKS = [
    ("会议预约", "会议室给我预约下", "会意预定"),
    ("会议取消", "取消周五的会议", "会意取消"),
    ("订单查询", "查一下订单", "定单查询"),
    ("订单退货", "上次订单能退货吗", "定单退货"),
    ("灯光调节", "客厅灯光调暗点", "灯广调节"),
    ("列车查询", "帮我查询列车", "列车查寻"),
    ("文件移动", "把文件移动到归档", "文见移动"),
    ("文件下载", "下载一下文件", "文见下载"),
    ("日程新增", "新增一条日程", "日成新增"),
    ("日程查询", "查询我的日程", "日程查寻"),
]
DOMAINS = "上海 南京 成都 北京 青岛 天津 重庆 深圳 广州 大连 长沙 兰州 合肥 福州 苏州 杭州 武汉 太原 西安 昆明 济南 郑州 南宁 长春 宁波 银川 西宁 贵阳 乌鲁木齐 哈尔滨 洛阳 珠海 厦门 泉州 徐州 南昌 无锡 佛山 常州 桂林 扬州 东莞 惠州 温州 嘉兴 沈阳 石家庄 海口 拉萨 呼和浩特".split()


def catalog(size):
    specs, probes = [], []
    for i in range(size):
        domain = DOMAINS[i // len(TASKS)]
        label, spoken, noisy = TASKS[i % len(TASKS)]
        name = f"branch_{i // len(TASKS)}_task_{i % len(TASKS)}"
        specs.append(
            IntentSpec(
                name=name,
                display_name=domain + label,
                description=f"{domain}分部的{label}服务",
                keywords=[label],
                examples=["帮我办理" + label],
            )
        )
        probes.append((name, [f"{domain}那边，{q}" for q in (spoken, noisy)]))
    return Taxonomy(specs), probes


def benchmark(size, recognizer):
    tax, probes = catalog(size)
    hits = [0, 0]
    latencies = []
    widths = []
    start = perf_counter()
    recognizer.recognize(RecognitionRequest(probes[0][1][0]), tax)
    cold_ms = (perf_counter() - start) * 1000
    for name, texts in probes:
        for index, text in enumerate(texts):
            request = RecognitionRequest(text)
            start = perf_counter()
            stage = recognizer.recognize(request, tax)
            latencies.append((perf_counter() - start) * 1000)
            names = [c.intent for c in stage.candidates]
            hits[index] += name in names
            widths.append(len(names))
    return dict(
        tools=size,
        turns=len(latencies),
        recall_spoken=hits[0] / size,
        recall_noisy=hits[1] / size,
        avg_candidates=round(sum(widths) / len(widths), 2),
        cold_ms=round(cold_ms, 3),
        median_ms=round(median(latencies), 3),
        p95_ms=round(sorted(latencies)[int(0.95 * len(latencies))], 3),
    )


if __name__ == "__main__":
    for size in (10, 50, 100, 500):
        print(benchmark(size, BM25Recognizer(top_k=8)))
