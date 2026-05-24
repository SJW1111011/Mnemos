"""Tests for UI handler functions (no Gradio launch needed)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Reuse stubs from existing smoke test
from tests.test_pipeline_smoke import (
    StubLLM,
    StubEmbedder,
    StubVectorStore,
    StubConfig,
    make_pipeline,
)
from src.agents.base import AgentServices
from src.storage.db import Database
from src.ui.chat_handler import ChatHandler
from src.ui.sidebar import (
    format_categories_markdown,
    get_book_content,
    get_books_dataframe,
    get_categories_info,
    get_stats_markdown,
    recall_memories,
)


@pytest.fixture
def services(tmp_path):
    cfg = StubConfig(tmp_path)
    db = Database(cfg.sqlite_path)
    vs = StubVectorStore()
    emb = StubEmbedder()
    return AgentServices(db=db, vector_store=vs, embedder=emb, config=cfg)


# ============ Sidebar tests ============


def test_stats_markdown_empty(services):
    md = get_stats_markdown(services)
    assert "回忆总数" in md
    assert "`0`" in md  # No memories yet
    assert "TECH" in md  # Default categories listed
    assert services.config.main_model in md


def test_stats_markdown_with_data(services):
    services.db.insert_memory(role="user", content="hi", turn_id="t1", session_id="s1")
    services.db.insert_book(category="TECH", title="x", content="y", summary=None)
    md = get_stats_markdown(services)
    assert "`1`" in md  # 1 memory and 1 book


def test_books_dataframe_empty(services):
    rows = get_books_dataframe(services)
    assert rows == []


def test_books_dataframe_with_data(services):
    services.db.insert_book(category="TECH", title="Python", content="content", summary=None)
    services.db.insert_book(category="USER", title="小明", content="info", summary=None)
    rows = get_books_dataframe(services)
    assert len(rows) == 2
    # Should be sorted by catalog_number
    titles = {r[2] for r in rows}
    assert titles == {"Python", "小明"}


def test_get_book_content_empty_query(services):
    md = get_book_content(services, "")
    assert "请输入" in md


def test_get_book_content_missing(services):
    md = get_book_content(services, "B-TECH-9999")
    assert "未找到" in md


def test_get_book_content_found(services):
    _, catalog = services.db.insert_book(
        category="TECH", title="测试书", content="测试内容", summary="摘要"
    )
    md = get_book_content(services, catalog)
    assert "测试书" in md
    assert "测试内容" in md
    assert "摘要" in md
    assert catalog in md


def test_get_book_content_case_insensitive(services):
    _, catalog = services.db.insert_book(
        category="TECH", title="Test", content="x", summary=None
    )
    md = get_book_content(services, catalog.lower())
    assert "Test" in md


def test_get_book_content_touches_access(services):
    _, catalog = services.db.insert_book(
        category="TECH", title="Test", content="x", summary=None
    )
    initial = services.db.get_book_by_catalog(catalog)
    assert initial.access_count == 0
    get_book_content(services, catalog)
    after = services.db.get_book_by_catalog(catalog)
    assert after.access_count == 1


def test_get_categories_info(services):
    current, pending = get_categories_info(services)
    cats = [c for c, _ in current]
    assert "TECH" in cats
    assert "USER" in cats
    assert pending == []


def test_categories_info_includes_pending(services):
    services.db.propose_category("FINANCE", "测试理由")
    current, pending = get_categories_info(services)
    assert ("FINANCE", "测试理由") in pending


def test_format_categories_markdown(services):
    services.db.insert_book(category="TECH", title="x", content="y", summary=None)
    services.db.propose_category("FINANCE", "用户讨论理财")
    md = format_categories_markdown(services)
    assert "当前类别" in md
    assert "TECH" in md
    assert "(1 本)" in md
    assert "待批准类别" in md
    assert "FINANCE" in md
    assert "用户讨论理财" in md


def test_recall_memories_empty_query(services):
    md = recall_memories(services, "")
    assert "请输入" in md


# ============ ChatHandler tests ============


def test_chat_handler_slash_command(services):
    pipeline = make_pipeline(
        services,
        main_reply="hi",
        score_json='{"importance_score": 0.5, "is_important": false, "reason": ""}',
        book_json='{"should_create": false}',
    )
    handler = ChatHandler(services, pipeline)

    history = []
    results = list(handler.chat("/stats", history))
    # Slash command yields once
    assert len(results) == 1
    new_history, cleared = results[0]
    assert cleared == ""
    assert len(new_history) == 2  # user + assistant
    assert new_history[0]["role"] == "user"
    assert new_history[0]["content"] == "/stats"
    assert new_history[1]["role"] == "assistant"
    assert "统计" in new_history[1]["content"] or "回忆" in new_history[1]["content"]


def test_chat_handler_empty_message(services):
    pipeline = make_pipeline(
        services,
        main_reply="hi",
        score_json='{"importance_score": 0.5, "is_important": false, "reason": ""}',
        book_json='{"should_create": false}',
    )
    handler = ChatHandler(services, pipeline)

    results = list(handler.chat("   ", []))
    assert len(results) == 1
    new_history, cleared = results[0]
    assert new_history == []  # Empty input → no change


def test_chat_handler_normal_message(services):
    pipeline = make_pipeline(
        services,
        main_reply="你好，AWen！",
        score_json='{"importance_score": 0.75, "is_important": true, "reason": "用户自我介绍"}',
        book_json='{"should_create": false}',
    )
    handler = ChatHandler(services, pipeline)

    # Collect all stream chunks
    final_history = None
    chunk_count = 0
    for new_history, cleared in handler.chat("你好我是AWen", []):
        final_history = new_history
        chunk_count += 1
        assert cleared == ""

    assert chunk_count >= 1
    assert len(final_history) == 2
    assert final_history[0]["role"] == "user"
    assert final_history[0]["content"] == "你好我是AWen"
    assert final_history[1]["role"] == "assistant"
    # Stub StubLLM streams char-by-char so final content matches reply
    assert "AWen" in final_history[1]["content"]


def test_chat_handler_poll_status_empty(services):
    pipeline = make_pipeline(
        services,
        main_reply="hi",
        score_json='{"importance_score": 0.5, "is_important": false, "reason": ""}',
        book_json='{"should_create": false}',
    )
    handler = ChatHandler(services, pipeline)
    # No background tasks → empty status
    assert handler.poll_status() == ""


def test_chat_handler_poll_status_after_chat(services):
    pipeline = make_pipeline(
        services,
        main_reply="hi",
        score_json='{"importance_score": 0.85, "is_important": true, "reason": "重要消息"}',
        book_json='{"should_create": true, "category": "USER", "title": "用户", "content": "AWen info", "summary": null, "is_new_category": false}',
    )
    handler = ChatHandler(services, pipeline)

    # Run a chat to trigger post-process
    list(handler.chat("你好我是AWen", []))

    # Wait for background to complete
    handler.bg_processor.wait_all(timeout=5.0)

    status = handler.poll_status()
    # Should mention important or book creation
    assert "重要" in status or "新书籍" in status
