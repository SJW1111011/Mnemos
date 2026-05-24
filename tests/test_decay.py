"""Tests for src/memory/decay.py."""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.memory.decay import (
    compute_weight,
    combined_rank,
    HALF_LIFE_NORMAL_DAYS,
    HALF_LIFE_IMPORTANT_DAYS,
    IMPORTANCE_FLOOR,
)


NOW = datetime(2026, 5, 19, 12, 0, 0, tzinfo=timezone.utc)


def w(age_days: float, **kwargs) -> float:
    defaults = dict(
        created_at=NOW - timedelta(days=age_days),
        last_accessed=None,
        importance_score=0.0,
        is_important=False,
        access_count=0,
        now=NOW,
    )
    defaults.update(kwargs)
    return compute_weight(**defaults)


def test_weight_decreases_with_age():
    assert w(0) > w(10) > w(60) > w(365)


def test_important_decays_slower_than_normal():
    age = 60.0
    w_normal = w(age, is_important=False, importance_score=0.85)
    w_important = w(age, is_important=True, importance_score=0.85)
    assert w_important > w_normal


def test_important_floor_enforced():
    # Very old, important → still >= floor
    weight = w(10_000, is_important=True, importance_score=0.85)
    assert weight >= IMPORTANCE_FLOOR


def test_recency_boost_helps_old_memories():
    age = 60.0
    without_access = w(age, last_accessed=None, importance_score=0.5)
    with_recent_access = w(
        age,
        last_accessed=NOW - timedelta(days=1),
        importance_score=0.5,
    )
    assert with_recent_access > without_access


def test_access_count_boost_caps():
    base = w(10, access_count=0, importance_score=0.5)
    small = w(10, access_count=2, importance_score=0.5)
    huge = w(10, access_count=10_000, importance_score=0.5)
    assert small > base
    # huge - base must be at most ACCESS_BOOST_CAP * importance_scaling
    # (the scaling is (0.5 + 0.5*0.5) = 0.75)
    assert (huge - base) <= 0.30 * 0.75 + 1e-6


def test_weight_bounded_0_1():
    high = w(0, importance_score=1.0, is_important=True, access_count=100)
    assert 0.0 <= high <= 1.0
    low = w(10_000, importance_score=0.0, is_important=False, access_count=0)
    assert 0.0 <= low <= 1.0


def test_half_life_property():
    """At exactly one half-life and importance=1, weight should be ~0.5."""
    weight = w(HALF_LIFE_NORMAL_DAYS, importance_score=1.0)
    # base = 0.5; boost = 0; scale = 1.0 → 0.5
    assert abs(weight - 0.5) < 1e-9


def test_combined_rank():
    assert combined_rank(1.0, 1.0, mix=0.5) == 1.0
    assert combined_rank(0.0, 0.0, mix=0.5) == 0.0
    assert combined_rank(1.0, 0.0, mix=1.0) == 1.0  # all weight
    assert combined_rank(1.0, 0.0, mix=0.0) == 0.0  # all similarity
    assert combined_rank(0.6, 0.4, mix=0.5) == pytest.approx(0.5)


def test_zero_importance_halves_weight():
    fresh_no_importance = w(0, importance_score=0.0)
    fresh_full_importance = w(0, importance_score=1.0)
    # importance=0 → scaling 0.5; importance=1 → scaling 1.0
    assert fresh_full_importance == pytest.approx(2 * fresh_no_importance, rel=1e-3)
