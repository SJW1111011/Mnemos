"""Parse Chinese time hints in user messages into (start, end) datetime windows.

Examples handled:
    "刚才说的"      → (now - 10min, now)
    "今天聊的"      → (today 00:00, today 23:59)
    "昨天"          → previous calendar day
    "前天"          → 2 days ago
    "上周"          → previous ISO week
    "本周" / "这周"  → current ISO week
    "上个月"        → previous calendar month
    "3天前"         → that specific day
    "2小时前"       → +/- 1h window around that timestamp
    "去年"          → previous calendar year

If no Chinese hint is recognised, falls back to `dateparser` with `languages=['zh']`.
Returns None when no time information can be extracted.
"""
from __future__ import annotations

import re
from calendar import monthrange
from datetime import date, datetime, time, timedelta, timezone
from typing import Optional


def _day_window(d: date) -> tuple[datetime, datetime]:
    start = datetime.combine(d, time.min, tzinfo=timezone.utc)
    end = datetime.combine(d, time.max, tzinfo=timezone.utc)
    return start, end


def _iso_week_window(reference: date, week_offset: int) -> tuple[datetime, datetime]:
    monday = reference - timedelta(days=reference.weekday())
    monday += timedelta(weeks=week_offset)
    sunday = monday + timedelta(days=6)
    return (datetime.combine(monday, time.min, tzinfo=timezone.utc),
            datetime.combine(sunday, time.max, tzinfo=timezone.utc))


def _month_window(year: int, month: int) -> tuple[datetime, datetime]:
    _, last_day = monthrange(year, month)
    start = datetime(year, month, 1, tzinfo=timezone.utc)
    end = datetime(year, month, last_day, 23, 59, 59, tzinfo=timezone.utc)
    return start, end


def parse_time_hint(
    text: str, now: Optional[datetime] = None
) -> Optional[tuple[datetime, datetime]]:
    if now is None:
        now = datetime.now(timezone.utc)
    today = now.date()

    # Patterns ordered most-specific first
    if re.search(r"刚才|刚刚", text):
        return now - timedelta(minutes=10), now

    if re.search(r"今天|今日", text):
        return _day_window(today)

    if re.search(r"昨天|昨日", text):
        return _day_window(today - timedelta(days=1))

    if re.search(r"前天", text):
        return _day_window(today - timedelta(days=2))

    if re.search(r"大前天", text):
        return _day_window(today - timedelta(days=3))

    if re.search(r"上(个)?周|上礼拜|上星期", text):
        return _iso_week_window(today, week_offset=-1)

    if re.search(r"本周|这周|这个?礼拜|这个?星期", text):
        return _iso_week_window(today, week_offset=0)

    if re.search(r"上(个)?月", text):
        y, m = today.year, today.month - 1
        if m == 0:
            y, m = y - 1, 12
        return _month_window(y, m)

    if re.search(r"本月|这个月", text):
        return _month_window(today.year, today.month)

    if re.search(r"去年", text):
        start = datetime(today.year - 1, 1, 1, tzinfo=timezone.utc)
        end = datetime(today.year - 1, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
        return start, end

    if re.search(r"今年", text):
        start = datetime(today.year, 1, 1, tzinfo=timezone.utc)
        end = datetime(today.year, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
        return start, end

    # "N 天前" → that day's window
    m = re.search(r"(\d+)\s*天前", text)
    if m:
        n = int(m.group(1))
        return _day_window(today - timedelta(days=n))

    # "N 小时前" → +/- 1h around that timestamp
    m = re.search(r"(\d+)\s*小时前", text)
    if m:
        h = int(m.group(1))
        center = now - timedelta(hours=h)
        return center - timedelta(hours=1), center + timedelta(hours=1)

    # "N 分钟前" → +/- 5min
    m = re.search(r"(\d+)\s*分(钟)?前", text)
    if m:
        mins = int(m.group(1))
        center = now - timedelta(minutes=mins)
        return center - timedelta(minutes=5), center + timedelta(minutes=5)

    # "N 周前"
    m = re.search(r"(\d+)\s*(周|个礼拜|个星期)前", text)
    if m:
        weeks = int(m.group(1))
        return _iso_week_window(today, week_offset=-weeks)

    # Fallback to dateparser (slow path, only on unrecognized input)
    try:
        import dateparser
        parsed = dateparser.parse(text, languages=["zh"])
        if parsed:
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            # Give a +/- 12h window
            return parsed - timedelta(hours=12), parsed + timedelta(hours=12)
    except ImportError:
        pass

    return None
