"""Tests for src/memory/catalog.py."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.memory.catalog import (
    format_catalog_number,
    parse_catalog_number,
    is_valid_catalog_number,
    find_catalog_numbers,
    normalize_category,
)


def test_format():
    assert format_catalog_number("TECH", 1) == "B-TECH-0001"
    assert format_catalog_number("life", 23) == "B-LIFE-0023"
    assert format_catalog_number("USER", 9999) == "B-USER-9999"


def test_parse():
    assert parse_catalog_number("B-TECH-0001") == ("TECH", 1)
    assert parse_catalog_number("B-LIFE-0023") == ("LIFE", 23)
    assert parse_catalog_number("B-USER-12345") == ("USER", 12345)


def test_parse_invalid():
    assert parse_catalog_number("not a catalog") is None
    assert parse_catalog_number("B-tech-0001") is None  # lowercase category fails
    assert parse_catalog_number("B-TECH-1") is None     # < 4 digits fails


def test_is_valid():
    assert is_valid_catalog_number("B-TECH-0001")
    assert not is_valid_catalog_number("B-TECH-1")
    assert not is_valid_catalog_number("foo")


def test_find_in_text():
    text = "根据 B-TECH-0012 和 B-USER-0003,我们可以..."
    found = find_catalog_numbers(text)
    assert found == ["B-TECH-0012", "B-USER-0003"]


def test_find_no_match():
    assert find_catalog_numbers("没有编号的句子") == []


def test_normalize_category_known():
    assert normalize_category("TECH") == "TECH"
    assert normalize_category("tech") == "TECH"
    assert normalize_category("LIFE") == "LIFE"


def test_normalize_category_prefix_match():
    assert normalize_category("Technology") == "TECH"
    assert normalize_category("WORKshop") == "WORK"


def test_normalize_category_fallback():
    assert normalize_category("Random") == "MISC"
    assert normalize_category("Unknown") == "MISC"
