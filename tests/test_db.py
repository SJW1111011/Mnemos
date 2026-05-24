"""Tests for src/storage/db.py — schema, CRUD, catalog allocation."""
from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

# Make sure project root is on sys.path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.storage.db import Database, utc_now_iso


@pytest.fixture
def db(tmp_path: Path) -> Database:
    return Database(tmp_path / "test.db")


def test_schema_applies_cleanly(db: Database):
    tables = [r["name"] for r in db.conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()]
    for t in ["books", "memories", "catalog_counters", "settings"]:
        assert t in tables


def test_insert_and_get_memory(db: Database):
    mid = db.insert_memory(
        role="user", content="你好", turn_id="t1", session_id="s1",
        importance_score=0.3, is_important=False,
    )
    m = db.get_memory(mid)
    assert m is not None
    assert m.role == "user"
    assert m.content == "你好"
    assert m.is_important is False
    assert m.importance_score == 0.3


def test_mark_memory_important(db: Database):
    mid = db.insert_memory(
        role="user", content="重要内容", turn_id="t1", session_id="s1",
        importance_score=0.2,
    )
    db.mark_memory_important(mid, score=0.85)
    m = db.get_memory(mid)
    assert m.is_important is True
    assert m.importance_score == 0.85


def test_touch_memory_access_increments(db: Database):
    mid = db.insert_memory(
        role="user", content="x", turn_id="t1", session_id="s1",
    )
    db.touch_memory_access(mid)
    db.touch_memory_access(mid)
    m = db.get_memory(mid)
    assert m.access_count == 2
    assert m.last_accessed is not None


def test_forget_turn_deletes_both_rows(db: Database):
    db.insert_memory(role="user", content="q", turn_id="t1", session_id="s1")
    db.insert_memory(role="assistant", content="a", turn_id="t1", session_id="s1")
    db.insert_memory(role="user", content="other", turn_id="t2", session_id="s1")
    deleted = db.forget_turn("t1")
    assert len(deleted) == 2
    total, _ = db.count_memories()
    assert total == 1


def test_catalog_monotonic_per_category(db: Database):
    _, c1 = db.insert_book(category="TECH", title="A", content="aaa", summary=None)
    _, c2 = db.insert_book(category="TECH", title="B", content="bbb", summary=None)
    _, c3 = db.insert_book(category="LIFE", title="C", content="ccc", summary=None)
    _, c4 = db.insert_book(category="TECH", title="D", content="ddd", summary=None)
    assert c1 == "B-TECH-0001"
    assert c2 == "B-TECH-0002"
    assert c3 == "B-LIFE-0001"
    assert c4 == "B-TECH-0003"


def test_get_book_by_catalog(db: Database):
    _, cat = db.insert_book(category="USER", title="小明", content="个人资料", summary="简介")
    b = db.get_book_by_catalog(cat)
    assert b is not None
    assert b.title == "小明"
    assert b.summary == "简介"


def test_list_books_filter_by_category(db: Database):
    db.insert_book(category="TECH", title="T1", content="x", summary=None)
    db.insert_book(category="LIFE", title="L1", content="y", summary=None)
    db.insert_book(category="TECH", title="T2", content="z", summary=None)
    tech = db.list_books(category="TECH")
    life = db.list_books(category="LIFE")
    assert len(tech) == 2
    assert len(life) == 1
    assert {b.title for b in tech} == {"T1", "T2"}


def test_get_recent_memories(db: Database):
    for i in range(5):
        db.insert_memory(role="user", content=f"q{i}", turn_id=f"t{i}", session_id="s1")
        db.insert_memory(role="assistant", content=f"a{i}", turn_id=f"t{i}", session_id="s1")
    recent = db.get_recent_memories("s1", n_turns=2)
    # 2 turns = 4 rows
    assert len(recent) == 4
    assert recent[-1].content == "a4"
    assert recent[0].content == "q3"


def test_settings_kv(db: Database):
    db.set_setting("foo", "bar")
    assert db.get_setting("foo") == "bar"
    db.set_setting("foo", "baz")
    assert db.get_setting("foo") == "baz"
    assert db.get_setting("missing") is None


def test_count_books_by_category(db: Database):
    db.insert_book(category="TECH", title="t1", content="x", summary=None)
    db.insert_book(category="TECH", title="t2", content="x", summary=None)
    db.insert_book(category="LIFE", title="l1", content="x", summary=None)
    counts = db.count_books_by_category()
    assert counts == {"TECH": 2, "LIFE": 1}
