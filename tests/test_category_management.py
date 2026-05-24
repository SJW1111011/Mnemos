"""Tests for dynamic category management."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.storage.db import Database


@pytest.fixture
def db(tmp_path: Path) -> Database:
    return Database(tmp_path / "test_categories.db")


def test_get_categories_initializes_defaults(db: Database):
    """Should initialize with default categories."""
    categories = db.get_categories()
    assert "TECH" in categories
    assert "LIFE" in categories
    assert "USER" in categories
    assert "WORK" in categories
    assert "MISC" in categories
    assert len(categories) == 5


def test_get_categories_is_persistent(db: Database):
    """Second call should return same categories without re-initializing."""
    cats1 = db.get_categories()
    cats2 = db.get_categories()
    assert cats1 == cats2


def test_add_category(db: Database):
    """Should add new category."""
    assert db.add_category("FINANCE") is True
    categories = db.get_categories()
    assert "FINANCE" in categories
    assert len(categories) == 6


def test_add_duplicate_category_returns_false(db: Database):
    """Should not add duplicate."""
    db.add_category("FINANCE")
    assert db.add_category("FINANCE") is False
    assert db.add_category("finance") is False  # case insensitive
    categories = db.get_categories()
    assert categories.count("FINANCE") == 1


def test_add_category_normalizes_case(db: Database):
    """Category names should be normalized to uppercase."""
    db.add_category("finance")
    categories = db.get_categories()
    assert "FINANCE" in categories
    assert "finance" not in categories


def test_propose_category(db: Database):
    """Should propose new category."""
    db.propose_category("HEALTH", "用户讨论健康话题")
    pending = db.get_pending_categories()
    assert "HEALTH" in pending
    assert pending["HEALTH"]["reason"] == "用户讨论健康话题"
    assert "proposed_at" in pending["HEALTH"]


def test_propose_existing_category_noop(db: Database):
    """Should not propose category that's already approved."""
    db.propose_category("TECH", "已存在的类别")
    pending = db.get_pending_categories()
    assert "TECH" not in pending


def test_propose_duplicate_pending_noop(db: Database):
    """Should not duplicate pending proposals."""
    db.propose_category("HEALTH", "第一次提议")
    db.propose_category("HEALTH", "第二次提议")
    pending = db.get_pending_categories()
    assert len(pending) == 1
    assert pending["HEALTH"]["reason"] == "第一次提议"  # Keep first


def test_approve_category(db: Database):
    """Should approve pending category."""
    db.propose_category("HEALTH", "用户讨论健康")
    assert db.approve_category("HEALTH") is True

    # Should be in approved list
    categories = db.get_categories()
    assert "HEALTH" in categories

    # Should be removed from pending
    pending = db.get_pending_categories()
    assert "HEALTH" not in pending


def test_approve_nonexistent_category_returns_false(db: Database):
    """Should return False when approving non-existent pending."""
    assert db.approve_category("UNKNOWN") is False


def test_approved_category_can_be_used_for_books(db: Database):
    """After approving category, should be able to create books with it."""
    db.add_category("FINANCE")

    # Insert book with new category
    book_id, catalog = db.insert_book(
        category="FINANCE",
        title="投资入门",
        content="基金投资基础知识",
        summary="投资基础",
    )

    assert catalog.startswith("B-FINANCE-")

    # Should be retrievable
    book = db.get_book_by_catalog(catalog)
    assert book is not None
    assert book.category == "FINANCE"
