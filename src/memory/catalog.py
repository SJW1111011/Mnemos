"""Catalog number utilities — pure functions for parsing / formatting / validating.

Allocation logic that needs DB state lives in src/storage/db.py::_allocate_catalog_number.
"""
from __future__ import annotations

import re


DEFAULT_CATEGORIES: tuple[str, ...] = ("TECH", "LIFE", "USER", "WORK", "MISC")

CATALOG_REGEX = re.compile(r"\bB-([A-Z]+)-(\d{4,})\b")


def format_catalog_number(category: str, n: int) -> str:
    return f"B-{category.upper()}-{n:04d}"


def parse_catalog_number(s: str) -> tuple[str, int] | None:
    m = CATALOG_REGEX.fullmatch(s.strip())
    if not m:
        return None
    return m.group(1), int(m.group(2))


def is_valid_catalog_number(s: str) -> bool:
    return parse_catalog_number(s) is not None


def find_catalog_numbers(text: str) -> list[str]:
    """Find all catalog numbers mentioned in a piece of text (e.g. user message)."""
    return [m.group(0) for m in CATALOG_REGEX.finditer(text)]


def normalize_category(c: str, allowed: tuple[str, ...] = DEFAULT_CATEGORIES) -> str:
    """Coerce a freeform category to one of the allowed set. Fallback: MISC."""
    c_up = c.upper().strip()
    if c_up in allowed:
        return c_up
    # Fuzzy: if the LLM returned something like "Technology", map to TECH if a
    # known category is a prefix of the input.
    for cat in allowed:
        if c_up.startswith(cat):
            return cat
    return "MISC"
