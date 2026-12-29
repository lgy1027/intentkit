"""Typed slot normalization + extraction (slot typing, 2026-12-13).

A slot may declare ``type`` (string default / number / integer / money /
date / time / datetime / enum / boolean). Only typed slots are
normalized; untyped slots keep their raw string value byte-for-byte, so
existing taxonomies and gold datasets are unaffected.

Normalized forms (JSON-friendly scalars, ready for tool parameters):

    number    int when integral else float      "三百" -> 300, "3.5万" -> 35000
    integer   int                               "两个人" -> 2 (extraction)
    money     int/float, currency stripped      "三百块" -> 300, "¥1,200" -> 1200
    date      "YYYY-MM-DD"                      "明天" -> tomorrow's date
    time      "HH:MM" (24h)                     "下午三点" -> "15:00"
    datetime  "YYYY-MM-DDTHH:MM"; date-only input stays "YYYY-MM-DD"
              (granularity is preserved, never invented), time-only
              input is anchored to the reference date.
    boolean   True / False
    enum      the choice string itself (membership enforced elsewhere)
    string    unchanged

Relative dates/times need a reference instant: callers pass ``now``
(a datetime); Engine(now_fn=...) injects it, evaluation can pin it.
Normalization failure keeps the original value -- a slot the user
clearly supplied must not vanish because the parser is limited; the
engine records the failure in the trace.

Extraction (rule layer): a typed slot without a hand-written pattern
gets a type extractor that finds the value in the utterance. Patterns
still win when present; if a pattern hit fails to normalize, the type
extractor is tried as a fallback.
"""
from __future__ import annotations

import re
from datetime import date, datetime, time, timedelta
from typing import Any, Optional

SLOT_TYPES = (
    "string", "number", "integer", "money",
    "date", "time", "datetime", "enum", "boolean",
)

# ---------------------------------------------------------------- numbers
_CN_DIGITS = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}
_CN_BIG = {"万": 10_000, "亿": 100_000_000}
_CN_NUM_CHARS = "".join(_CN_DIGITS) + "".join(_CN_UNITS) + "".join(_CN_BIG) + "点"


def parse_chinese_number(text: str) -> Optional[float]:
    """Parse a Chinese numeral: 三百 / 一千二 / 二十 / 十五 / 三点五 /
    一万二千 / 3.5万 (mixed). Returns None when not a clean numeral."""
    s = text.strip().replace(",", "").replace("，", "")
    if not s:
        return None
    # Standalone spoken quantities, never digits inside a larger numeral.
    if s in ("俩", "仨"):
        return 2.0 if s == "俩" else 3.0
    # Mixed Arabic mantissa with a Chinese big unit: 3.5万 / 12亿
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([万亿])", s)
    if m:
        return float(m.group(1)) * _CN_BIG[m.group(2)]
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return float(s)
    # Decimal part after 点: 三点五 / 十二点五
    int_part, dot, frac_part = s.partition("点")
    if dot:
        whole = parse_chinese_number(int_part) if int_part else 0.0
        if whole is None or not frac_part:
            return None
        digits = []
        for ch in frac_part:
            if ch in _CN_DIGITS:
                digits.append(str(_CN_DIGITS[ch]))
            elif ch.isdigit():
                digits.append(ch)
            else:
                return None
        return whole + float("0." + "".join(digits))
    # Integer with units: sectioned by 万/亿, within a section 十百千.
    total = 0.0
    section = 0.0
    pending: Optional[float] = None  # digit awaiting a unit
    last_unit = 1
    seen_any = False
    for ch in s:
        if ch in _CN_DIGITS:
            if pending == 0:
                # 一百零二: the digit after 零 is the ones place (or
                # tens if a unit follows: 一千零二十).
                pending = _CN_DIGITS[ch]
                last_unit = 1
                seen_any = True
                continue
            if pending is not None:
                # 一千二: trailing digit after a unit means that unit/10
                # (一千二 = 1200, 一百二 = 120). A bare digit sequence
                # like 二三 is not a numeral we accept... except after
                # 零 (一百零二 handled by pending==0 below).
                if last_unit >= 100:
                    # After a big unit the shorthand digit belongs
                    # to the total's next place, not the new
                    # section: 一万二千 handled by units below,
                    # 一万二三 is not a clean numeral either way.
                    if last_unit >= 10_000:
                        total += pending * (last_unit // 10)
                    else:
                        section += pending * (last_unit // 10)
                    pending = _CN_DIGITS[ch]
                    last_unit = last_unit // 10
                    seen_any = True
                    continue
                return None
            pending = _CN_DIGITS[ch]
            seen_any = True
        elif ch in _CN_UNITS:
            unit = _CN_UNITS[ch]
            if pending is None:
                if ch != "十":
                    return None  # 百/千 need a leading digit; 十五 is fine
                pending = 1
            section += pending * unit
            pending = None
            last_unit = unit
            seen_any = True
        elif ch in _CN_BIG:
            section += pending or 0
            if section == 0:
                return None
            total += section * _CN_BIG[ch]
            section = 0.0
            pending = None
            # Shorthand after a big unit: 一万二 = 12000, 三万五 =
            # 35000, 一亿二 = 120000000 -- a trailing digit is the
            # next place down (big/10), exactly like 一千二 = 1200.
            # Recording the big unit as last_unit lets the trailing
            # -digit logic below apply that rule instead of adding
            # the digit as ones （一万二 -> 10002 was an amount
            # misbind).
            last_unit = _CN_BIG[ch]
            seen_any = True
        elif ch.isdigit():
            # Arabic digit inside a Chinese numeral: only as a plain
            # trailing value is too ambiguous; reject.
            return None
        else:
            return None
    if not seen_any:
        return None
    if pending is not None:
        # Trailing digit: after 千/百 it is shorthand (一千二), after
        # 十 or alone it is the ones place (二十三 / 三).
        if last_unit >= 10_000 and total > 0:
            total += pending * (last_unit // 10)
        elif last_unit >= 100 and section > 0:
            section += pending * (last_unit // 10)
        else:
            section += pending
    return total + section


def _as_number(value: float) -> int | float:
    return int(value) if float(value).is_integer() else float(value)


NUMBER_TOKEN = re.compile(
    r"-?\d[\d,]*(?:\.\d+)?[万亿]?"
    r"|[俩仨]|-?[" + _CN_NUM_CHARS + r"]+"
)
_MONEY_MARKERS = re.compile(r"[¥￥$]|人民币|元|块钱|块")
_MEASURE_SUFFIX = re.compile(r"(个人|个|人|条|张|份|次|件|台|本)$")


def _parse_number_value(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return None
    s = value.strip().replace(",", "").replace("，", "")
    s = _MONEY_MARKERS.sub("", s).strip()
    if s.startswith("+"):
        s = s[1:]
    negative = s.startswith("-") or s.startswith("负")
    if negative:
        s = s[1:].strip()
    parsed = parse_chinese_number(s)
    if parsed is None:
        # "两个人" / "5条": a trailing measure word is not part of
        # the value.
        stripped = _MEASURE_SUFFIX.sub("", s)
        if stripped != s:
            parsed = parse_chinese_number(stripped)
    if parsed is None:
        return None
    return -parsed if negative else parsed


# ------------------------------------------------------------------- dates
_WEEKDAYS = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}
_RELATIVE_DAYS = {
    "大前天": -3, "前天": -2, "昨天": -1, "昨日": -1,
    "今天": 0, "今日": 0, "今晚": 0, "今早": 0,
    "明天": 1, "明日": 1, "明早": 1, "明晚": 1,
    "后天": 2, "大后天": 3,
}

_DATE_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})"), "ymd"),
    (re.compile(r"(\d{4})年(\d{1,2})月(\d{1,2})[日号]"), "ymd"),
    (re.compile(r"(大前天|前天|昨天|昨日|今天|今日|今晚|今早|明天|明日|明早|明晚|大后天|后天)"), "relative"),
    (re.compile(r"(下下周|下周|下星期|本周|这周|本星期|这星期|周|星期)([一二三四五六日天])"), "weekday"),
    (re.compile(r"(下下个月|下个月|下月|本月|这个月|这月)(\d{1,2})[日号]"), "month_day"),
    (re.compile(r"(?<!\d)(\d{1,2})月(\d{1,2})[日号]"), "md"),
]


def _resolve_date_match(kind: str, m: re.Match, today: date) -> Optional[date]:
    try:
        if kind == "ymd":
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if kind == "relative":
            return today + timedelta(days=_RELATIVE_DAYS[m.group(1)])
        if kind == "weekday":
            prefix, wd = m.group(1), _WEEKDAYS[m.group(2)]
            monday = today - timedelta(days=today.weekday())
            if prefix in ("下周", "下星期"):
                return monday + timedelta(days=7 + wd)
            if prefix == "下下周":
                return monday + timedelta(days=14 + wd)
            if prefix in ("本周", "这周", "本星期", "这星期"):
                return monday + timedelta(days=wd)
            # Bare 周五: the upcoming one, today counts.
            delta = (wd - today.weekday()) % 7
            return today + timedelta(days=delta)
        if kind == "month_day":
            prefix, day = m.group(1), int(m.group(2))
            offset = {"下下个月": 2, "下个月": 1, "下月": 1}.get(prefix, 0)
            month = today.month + offset
            year = today.year + (month - 1) // 12
            month = (month - 1) % 12 + 1
            return date(year, month, day)
        if kind == "md":
            return date(today.year, int(m.group(1)), int(m.group(2)))
    except ValueError:
        return None
    return None


def find_date(text: str, today: date) -> Optional[tuple[date, tuple[int, int], str]]:
    """Earliest date expression in text -> (date, span, raw)."""
    best: Optional[tuple[date, tuple[int, int], str]] = None
    for pattern, kind in _DATE_PATTERNS:
        m = pattern.search(text)
        if not m:
            continue
        resolved = _resolve_date_match(kind, m, today)
        if resolved is None:
            continue
        if best is None or m.start() < best[1][0]:
            best = (resolved, m.span(), m.group(0))
    return best


# ------------------------------------------------------------------- times
_PERIODS = ("凌晨", "早上", "上午", "中午", "下午", "傍晚", "晚上", "夜里", "今晚", "明早", "明晚")
_TIME_RE = re.compile(
    r"(凌晨|早上|上午|中午|下午|傍晚|晚上|夜里|今晚|明早|明晚)?\s*"
    r"(\d{1,2}|[零一二两三四五六七八九十]{1,3})\s*(?:点|时|:|：)\s*"
    r"(\d{1,2}|[零一二三四五六七八九十]{1,3})?\s*(分|半|刻)?"
)
# A bare "3点" is a time; a bare "3:" without minutes is not matched
# above unless minutes follow (the 分/半/刻 or minute group decides).
def _hour_value(token: str) -> Optional[int]:
    if token.isdigit():
        return int(token)
    parsed = parse_chinese_number(token)
    return int(parsed) if parsed is not None and float(parsed).is_integer() else None


def find_time(text: str) -> Optional[tuple[time, tuple[int, int], str]]:
    for m in _TIME_RE.finditer(text):
        period, hour_token, minute_token, suffix = m.groups()
        raw = m.group(0)
        # Guard against non-times: "3点" needs 点/时 (in regex) -- but
        # "3:5" style or a number followed by 点 as punctuation with a
        # huge hour is rejected by the range check below.
        hour = _hour_value(hour_token)
        if hour is None or hour > 24:
            continue
        if ":" in raw or "：" in raw:
            if minute_token is None:
                continue  # "15:" is not a time
        minute = 0
        if suffix == "半":
            minute = 30
        elif suffix == "刻":
            minute = 15
        elif minute_token is not None:
            parsed_min = _hour_value(minute_token)
            if parsed_min is None or parsed_min > 59:
                continue
            minute = parsed_min
        if period in ("下午", "傍晚", "晚上", "夜里", "今晚", "明晚"):
            if hour < 12:
                hour += 12
            elif hour == 24:
                hour = 0
        elif period == "中午":
            if hour < 11:
                hour += 12
        elif period in ("凌晨", "早上", "上午", "明早"):
            if hour == 12:
                hour = 0
        if hour == 24:
            hour = 0
            if minute:
                continue
        if hour > 23:
            continue
        return time(hour, minute), m.span(), raw.strip()
    return None


# ----------------------------------------------------------------- boolean
_TRUE_WORDS = {"true", "yes", "是", "对", "好", "需要", "要", "可以", "同意", "嗯"}
_FALSE_WORDS = {"false", "no", "否", "不", "不对", "不需要", "不要", "不可以", "不同意"}


def _parse_boolean(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        s = value.strip().lower().strip("。！!？? ")
        if s in _TRUE_WORDS:
            return True
        if s in _FALSE_WORDS:
            return False
    return None


# -------------------------------------------------------------- public API
def normalize_value(
    slot_type: Optional[str], value: Any, now: Optional[datetime] = None
) -> tuple[Any, bool]:
    """Normalize one slot value. Returns (value, ok); on failure the
    original value comes back with ok=False (never dropped)."""
    if not slot_type or slot_type in ("string", "enum"):
        return value, True
    now = now or datetime.now()
    if slot_type in ("number", "money"):
        parsed = _parse_number_value(value)
        return (_as_number(parsed), True) if parsed is not None else (value, False)
    if slot_type == "integer":
        parsed = _parse_number_value(value)
        if parsed is not None and float(parsed).is_integer():
            return int(parsed), True
        return value, False
    if slot_type == "boolean":
        parsed_bool = _parse_boolean(value)
        return (parsed_bool, True) if parsed_bool is not None else (value, False)
    if isinstance(value, str):
        text = value.strip()
        if slot_type == "date":
            found = find_date(text, now.date())
            # The whole value must BE the date expression (modulo
            # surrounding filler is the extractor's job, not this).
            if found and found[2] == text:
                return found[0].isoformat(), True
            return value, False
        if slot_type == "time":
            found_t = find_time(text)
            if found_t and found_t[2] == text:
                return found_t[0].strftime("%H:%M"), True
            return value, False
        if slot_type == "datetime":
            return _normalize_datetime(text, now)
    return value, False


def _normalize_datetime(text: str, now: datetime) -> tuple[Any, bool]:
    # Already-normalized forms pass through (idempotent: state slots
    # round-trip through normalization again).
    m = re.fullmatch(r"(\d{4}-\d{2}-\d{2})T(\d{2}):(\d{2})", text)
    if m:
        try:
            date.fromisoformat(m.group(1))
            time(int(m.group(2)), int(m.group(3)))
            return text, True
        except ValueError:
            return text, False
    found_date = find_date(text, now.date())
    found_time = find_time(text)
    if found_date and found_time:
        # Both parts must account for the whole value (order-free,
        # small filler like 的/在 allowed between them).
        covered = sorted([found_date[1], found_time[1]])
        residual = text[: covered[0][0]] + text[covered[0][1]: covered[1][0]] \
            + text[covered[1][1]:]
        if residual.strip(" 的在，。"):
            return text, False
        return (
            f"{found_date[0].isoformat()}T{found_time[0].strftime('%H:%M')}",
            True,
        )
    if found_date and found_date[2] == text:
        return found_date[0].isoformat(), True  # date-only granularity
    if found_time and found_time[2] == text:
        # Time-only anchors to the reference date; 明早/明晚 shift a day,
        # 今晚 stays today. The raw keeps the original wording.
        day = now.date()
        if text.startswith(("明早", "明晚", "明天")):
            day += timedelta(days=1)
        return f"{day.isoformat()}T{found_time[0].strftime('%H:%M')}", True
    return text, False


def extract_typed(
    slot_type: str, text: str, now: Optional[datetime] = None
) -> Optional[tuple[Any, str, tuple[int, int]]]:
    """Find a typed value inside an utterance.
    Returns (normalized_value, raw_fragment, span) or None."""
    now = now or datetime.now()
    if slot_type == "date":
        found = find_date(text, now.date())
        if found:
            return found[0].isoformat(), found[2], found[1]
        return None
    if slot_type == "time":
        found_t = find_time(text)
        if found_t:
            return found_t[0].strftime("%H:%M"), found_t[2], found_t[1]
        return None
    if slot_type == "datetime":
        found_date = find_date(text, now.date())
        found_time = find_time(text)
        if found_date and found_time:
            start = min(found_date[1][0], found_time[1][0])
            end = max(found_date[1][1], found_time[1][1])
            return (
                f"{found_date[0].isoformat()}T{found_time[0].strftime('%H:%M')}",
                text[start:end],
                (start, end),
            )
        if found_time:
            value, ok = _normalize_datetime(found_time[2], now)
            if ok:
                return value, found_time[2], found_time[1]
        if found_date:
            return found_date[0].isoformat(), found_date[2], found_date[1]
        return None
    if slot_type in ("number", "integer", "money"):
        return _extract_number(slot_type, text, now)
    if slot_type == "boolean":
        # Whole-reply only: a 是/不 buried in a sentence is not a value.
        parsed = _parse_boolean(text)
        if parsed is not None:
            return parsed, text.strip(), (0, len(text))
        return None
    return None


def _extract_number(
    slot_type: str, text: str, now: Optional[datetime] = None
) -> Optional[tuple[Any, str, tuple[int, int]]]:
    # Numbers inside a date/time expression are not quantities:
    # 下周五 is not 5 passengers, 2026-12-20 is not 2026 of anything.
    busy_spans: list[tuple[int, int]] = []
    found_date = find_date(text, (now or datetime.now()).date())
    if found_date:
        busy_spans.append(found_date[1])
    found_time = find_time(text)
    if found_time:
        busy_spans.append(found_time[1])

    candidates: list[tuple[int, int, str, float]] = []
    for m in NUMBER_TOKEN.finditer(text):
        raw = m.group(0)
        if any(m.start() < end and start < m.end()
               for start, end in busy_spans):
            continue
        if re.fullmatch(r"(?:19|20)\d{2}", raw):
            continue  # year-shaped
        if m.start() > 0 and text[m.start() - 1] in "周第":
            continue  # weekday / ordinal digit
        # Skip bare Chinese digits that are really pronouns/quantifier
        # fragments unless a unit/measure follows: 一下/一起/一般...
        if re.fullmatch(r"[一二两]", raw):
            following = text[m.end(): m.end() + 1]
            if following in ("下", "起", "般", "样", "直", "定", "共", "边"):
                continue
        parsed = _parse_number_value(raw)
        if parsed is None:
            continue
        if slot_type == "integer" and not float(parsed).is_integer():
            continue
        candidates.append((m.start(), m.end(), raw, parsed))
    if not candidates:
        return None
    if slot_type in ("number", "money"):
        # A number that is part of a product/index name is not an
        # amount: 沪深300基金买5000 -- 300 belongs to the fund name,
        # 5000 is the amount. Drop name-embedded candidates when a
        # cleaner one exists.
        clean = [
            c for c in candidates
            if text[c[1]:c[1] + 2] not in ("基金", "指数", "股票", "债券")
        ]
        if clean:
            candidates = clean
        # Prefer a candidate with a currency marker adjacent, then
        # one right after a money verb （买5000 / 转3000 / 还8000);
        # else the first number (the slot being money is itself the
        # signal).
        for start, end, _raw, parsed in candidates:
            around = text[max(0, start - 2): end + 2]
            if _MONEY_MARKERS.search(around):
                return _as_number(parsed), text[start:end], (start, end)
        for start, end, raw, parsed in candidates:
            # Verb-adjacent only for amount-shaped raws: 存一年's 一
            # is a duration, not an amount, despite following 存.
            if start > 0 and text[start - 1] in "买转还交付存取借贷充" \
                    and (any(ch.isdigit() for ch in raw)
                         or any(u in raw for u in "万亿千百")):
                return _as_number(parsed), text[start:end], (start, end)
    start, end, raw, parsed = candidates[0]
    value: Any = int(parsed) if slot_type == "integer" else _as_number(parsed)
    return value, raw, (start, end)
