"""Tests for src/memory/time_parser.py."""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.memory.time_parser import parse_time_hint


# Tuesday 2026-05-19 12:00 UTC (weekday()=1)
NOW = datetime(2026, 5, 19, 12, 0, 0, tzinfo=timezone.utc)


def parse(text: str):
    return parse_time_hint(text, now=NOW)


def test_just_now():
    s, e = parse("刚才说什么")
    assert e == NOW
    assert (e - s) == timedelta(minutes=10)


def test_today():
    s, e = parse("今天我们聊了什么")
    assert s.date() == NOW.date()
    assert e.date() == NOW.date()
    assert s.hour == 0
    assert e.hour == 23


def test_yesterday():
    s, e = parse("昨天的事情")
    expected = NOW.date() - timedelta(days=1)
    assert s.date() == expected
    assert e.date() == expected


def test_day_before_yesterday():
    s, e = parse("前天")
    expected = NOW.date() - timedelta(days=2)
    assert s.date() == expected


def test_last_week():
    s, e = parse("上周")
    # NOW is Tuesday (weekday=1) — last week Monday = NOW - 7 - 1 days = NOW - 8 days
    expected_monday = (NOW - timedelta(days=8)).date()
    expected_sunday = expected_monday + timedelta(days=6)
    assert s.date() == expected_monday
    assert e.date() == expected_sunday


def test_this_week():
    s, e = parse("这周")
    # This week Monday = NOW - 1 day (Tuesday minus 1)
    expected_monday = (NOW - timedelta(days=1)).date()
    assert s.date() == expected_monday


def test_last_month():
    s, e = parse("上个月")
    assert s.month == 4
    assert s.year == 2026
    assert e.month == 4
    assert e.day == 30


def test_this_month():
    s, e = parse("这个月")
    assert s.month == 5
    assert e.month == 5


def test_last_year():
    s, e = parse("去年")
    assert s.year == 2025
    assert s.month == 1
    assert e.year == 2025
    assert e.month == 12


def test_n_days_ago():
    s, e = parse("3天前")
    expected = NOW.date() - timedelta(days=3)
    assert s.date() == expected


def test_n_hours_ago():
    s, e = parse("2小时前")
    assert s < e
    # Window is ±1h around (now - 2h)
    center = NOW - timedelta(hours=2)
    assert s == center - timedelta(hours=1)
    assert e == center + timedelta(hours=1)


def test_n_minutes_ago():
    s, e = parse("30分钟前")
    center = NOW - timedelta(minutes=30)
    assert s == center - timedelta(minutes=5)
    assert e == center + timedelta(minutes=5)


def test_unparseable_returns_none():
    assert parse("Python 中的 GIL 是什么?") is None
    assert parse("hello world") is None


def test_n_weeks_ago():
    s, e = parse("2周前")
    # 2 weeks ago: monday = today - 1 day - 14 days = today - 15 days
    expected_monday = (NOW - timedelta(days=1 + 14)).date()
    assert s.date() == expected_monday
