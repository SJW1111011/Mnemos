"""Tests for memory archive mechanism (Phase 2.8)."""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.storage.db import Database


@pytest.fixture
def db(tmp_path: Path) -> Database:
    return Database(tmp_path / "test_archive.db")


def test_new_memory_not_archived_by_default(db: Database):
    mid = db.insert_memory(
        role="user", content="test", turn_id="t1", session_id="s1"
    )
    m = db.get_memory(mid)
    assert m.is_archived is False
    assert m.archived_at is None


def test_archive_and_unarchive(db: Database):
    mid = db.insert_memory(
        role="user", content="test", turn_id="t1", session_id="s1"
    )
    db.archive_memory(mid)
    m = db.get_memory(mid)
    assert m.is_archived is True
    assert m.archived_at is not None

    db.unarchive_memory(mid)
    m = db.get_memory(mid)
    assert m.is_archived is False
    assert m.archived_at is None


def test_count_memories_excludes_archived(db: Database):
    mid1 = db.insert_memory(role="user", content="active", turn_id="t1", session_id="s1")
    mid2 = db.insert_memory(role="user", content="archived", turn_id="t2", session_id="s1")

    total, important = db.count_memories()
    assert total == 2

    db.archive_memory(mid2)
    total_after, _ = db.count_memories()
    assert total_after == 1

    archived_count = db.count_archived_memories()
    assert archived_count == 1


def test_get_recent_memories_excludes_archived(db: Database):
    mid1 = db.insert_memory(role="user", content="active", turn_id="t1", session_id="s1")
    mid2 = db.insert_memory(role="user", content="archived", turn_id="t2", session_id="s1")

    db.archive_memory(mid2)
    recent = db.get_recent_memories("s1", n_turns=10)
    ids = {m.id for m in recent}
    assert mid1 in ids
    assert mid2 not in ids


def test_get_memories_in_range_excludes_archived(db: Database):
    mid1 = db.insert_memory(role="user", content="active", turn_id="t1", session_id="s1")
    mid2 = db.insert_memory(role="user", content="archived", turn_id="t2", session_id="s1")
    db.archive_memory(mid2)

    results = db.get_memories_in_range(
        "2020-01-01T00:00:00+00:00", "2099-01-01T00:00:00+00:00"
    )
    ids = {m.id for m in results}
    assert mid1 in ids
    assert mid2 not in ids

    # With include_archived=True, both should appear
    results_incl = db.get_memories_in_range(
        "2020-01-01T00:00:00+00:00",
        "2099-01-01T00:00:00+00:00",
        include_archived=True,
    )
    ids_incl = {m.id for m in results_incl}
    assert mid1 in ids_incl
    assert mid2 in ids_incl


def test_get_important_memories_excludes_archived(db: Database):
    mid1 = db.insert_memory(
        role="user", content="active important", turn_id="t1", session_id="s1",
        is_important=True
    )
    mid2 = db.insert_memory(
        role="user", content="archived important", turn_id="t2", session_id="s1",
        is_important=True
    )
    db.archive_memory(mid2)

    important = db.get_important_memories()
    ids = {m.id for m in important}
    assert mid1 in ids
    assert mid2 not in ids


def test_get_archived_memories_lists_only_archived(db: Database):
    mid1 = db.insert_memory(role="user", content="m1", turn_id="t1", session_id="s1")
    mid2 = db.insert_memory(role="user", content="m2", turn_id="t2", session_id="s1")
    mid3 = db.insert_memory(role="user", content="m3", turn_id="t3", session_id="s1")

    db.archive_memory(mid1)
    db.archive_memory(mid3)

    archived = db.get_archived_memories()
    ids = {m.id for m in archived}
    assert ids == {mid1, mid3}


def test_archive_candidates_filters_recent(db: Database):
    """Recent (< 90 days) memories should not be candidates."""
    db.insert_memory(role="user", content="recent", turn_id="t1", session_id="s1")
    candidates = db.get_archive_candidates(
        weight_threshold=0.05, min_age_days=90
    )
    assert len(candidates) == 0


def test_archive_candidates_protects_important(db: Database):
    """Important memories should never be candidates by default."""
    mid = db.insert_memory(
        role="user", content="important old", turn_id="t1", session_id="s1",
        is_important=True
    )
    # Force created_at way in the past
    old_time = (datetime.now(timezone.utc) - timedelta(days=365)).isoformat(
        timespec="seconds"
    )
    db.conn.execute(
        "UPDATE memories SET created_at = ? WHERE id = ?", (old_time, mid)
    )

    candidates = db.get_archive_candidates(
        weight_threshold=0.05, min_age_days=90, protect_important=True
    )
    assert mid not in [c.id for c in candidates]

    # Without protection, it should be a candidate
    candidates_no_protect = db.get_archive_candidates(
        weight_threshold=1.0, min_age_days=90, protect_important=False
    )
    assert mid in [c.id for c in candidates_no_protect]


def test_archive_candidates_finds_old_low_weight(db: Database):
    """Old + low-importance memories should be candidates."""
    mid = db.insert_memory(
        role="user", content="old chitchat", turn_id="t1", session_id="s1",
        is_important=False, importance_score=0.0
    )
    # Force old created_at
    old_time = (datetime.now(timezone.utc) - timedelta(days=180)).isoformat(
        timespec="seconds"
    )
    db.conn.execute(
        "UPDATE memories SET created_at = ? WHERE id = ?", (old_time, mid)
    )

    candidates = db.get_archive_candidates(
        weight_threshold=0.1, min_age_days=90
    )
    assert mid in [c.id for c in candidates]


def test_archive_candidates_skips_already_archived(db: Database):
    """Already-archived memories shouldn't appear as candidates."""
    mid = db.insert_memory(
        role="user", content="old", turn_id="t1", session_id="s1",
        is_important=False
    )
    old_time = (datetime.now(timezone.utc) - timedelta(days=365)).isoformat(
        timespec="seconds"
    )
    db.conn.execute(
        "UPDATE memories SET created_at = ? WHERE id = ?", (old_time, mid)
    )
    db.archive_memory(mid)

    candidates = db.get_archive_candidates(
        weight_threshold=0.5, min_age_days=90
    )
    assert mid not in [c.id for c in candidates]
