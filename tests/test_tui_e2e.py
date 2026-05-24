"""End-to-end test for TUI: full conversation flow with background processing."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

pytest.importorskip("textual")

from src.ui.app import MemoryTUI
from tests.test_pipeline_smoke import (
    StubConfig,
    StubEmbedder,
    StubVectorStore,
    make_pipeline,
)
from src.agents.base import AgentServices
from src.storage.db import Database


@pytest.fixture
def e2e_app(tmp_path):
    """Build TUI with stub LLM that creates important memory + book."""
    cfg = StubConfig(tmp_path)
    db = Database(cfg.sqlite_path)
    vs = StubVectorStore()
    emb = StubEmbedder()
    services = AgentServices(db=db, vector_store=vs, embedder=emb, config=cfg)

    # Configure stub to mark as important + create a book
    pipeline = make_pipeline(
        services,
        main_reply="你好 AWen！很高兴认识你。",
        score_json='{"importance_score": 0.85, "is_important": true, "reason": "用户自我介绍"}',
        book_json='{"should_create": true, "category": "USER", "title": "用户信息", "content": "AWen，Python 开发者", "summary": "用户基本信息", "is_new_category": false}',
    )

    app = MemoryTUI(services, pipeline)
    yield app
    try:
        db.close()
    except Exception:
        pass


@pytest.mark.asyncio
async def test_full_conversation_flow_with_background_processing(e2e_app):
    """Complete flow: user input → streaming reply → background post-process → sidebar refresh.

    This test verifies:
    1. User message submitted via Input widget
    2. ChatHandler.chat() yields streaming history
    3. ChatWidget displays both user and assistant messages
    4. Background processor runs post_process()
    5. Database contains the new memory + book
    6. Sidebar shows updated stats
    """
    from textual.widgets import Input
    from src.ui.chat_widget import ChatWidget
    from src.ui.sidebar_widget import SidebarWidget

    async with e2e_app.run_test() as pilot:
        # Step 1: Submit user message
        input_widget = e2e_app.query_one(Input)
        input_widget.value = "你好，我是 AWen"
        await pilot.press("enter")

        # Step 2: Wait for worker thread to complete
        await e2e_app.workers.wait_for_complete()
        await pilot.pause(0.5)

        # Step 3: Verify chat history
        assert len(e2e_app.chat_history) == 2
        assert e2e_app.chat_history[0]["role"] == "user"
        assert e2e_app.chat_history[0]["content"] == "你好，我是 AWen"
        assert e2e_app.chat_history[1]["role"] == "assistant"
        assert "AWen" in e2e_app.chat_history[1]["content"]

        # Step 4: Wait for background post-processing
        # BackgroundProcessor runs in a daemon thread; give it time to complete
        e2e_app.handler.bg_processor.wait_all(timeout=3.0)
        await pilot.pause(0.5)

        # Step 5: Verify database state
        db = e2e_app.services.db

        # Should have 2 memories (user + assistant)
        total_count, important_count = db.count_memories()
        assert total_count >= 2
        assert important_count >= 1

        # Should have created a book
        all_books = db.list_books(limit=100)
        assert len(all_books) >= 1
        book = all_books[0]
        assert book.category == "USER"
        assert "AWen" in book.content or "AWen" in book.title

        # Step 6: Verify sidebar reflects new data
        # Trigger a manual refresh to ensure UI is up-to-date
        await pilot.press("f2")
        await pilot.pause(0.3)

        # Sidebar should show non-zero counts
        # (We can't easily assert on rendered text in RichLog/Static,
        #  but we verified DB state above, which sidebar reads from)


@pytest.mark.asyncio
async def test_slash_command_does_not_trigger_background(e2e_app):
    """Slash commands should bypass pipeline and not trigger post-processing."""
    from textual.widgets import Input

    async with e2e_app.run_test() as pilot:
        input_widget = e2e_app.query_one(Input)
        input_widget.value = "/stats"
        await pilot.press("enter")

        await e2e_app.workers.wait_for_complete()
        await pilot.pause(0.3)

        # Chat history should contain the slash response
        assert len(e2e_app.chat_history) == 2
        assert e2e_app.chat_history[0]["content"] == "/stats"
        reply = e2e_app.chat_history[1]["content"]
        assert "统计" in reply or "回忆" in reply

        # No new memories should be created (slash commands don't go through pipeline)
        db = e2e_app.services.db
        total_count, _ = db.count_memories()
        # Should be 0 (slash commands don't create memories)
        assert total_count == 0


@pytest.mark.asyncio
async def test_multiple_turns_accumulate_history(e2e_app):
    """Multiple conversation turns should accumulate in chat_history."""
    from textual.widgets import Input

    async with e2e_app.run_test() as pilot:
        input_widget = e2e_app.query_one(Input)

        # Turn 1
        input_widget.value = "第一条消息"
        await pilot.press("enter")
        await e2e_app.workers.wait_for_complete()
        await pilot.pause(0.3)

        assert len(e2e_app.chat_history) == 2

        # Turn 2
        input_widget.value = "第二条消息"
        await pilot.press("enter")
        await e2e_app.workers.wait_for_complete()
        await pilot.pause(0.3)

        assert len(e2e_app.chat_history) == 4
        assert e2e_app.chat_history[2]["content"] == "第二条消息"


@pytest.mark.asyncio
async def test_ctrl_l_clears_history_but_not_database(e2e_app):
    """Ctrl+L should clear UI history but not delete database records."""
    from textual.widgets import Input

    async with e2e_app.run_test() as pilot:
        # Create a conversation turn
        input_widget = e2e_app.query_one(Input)
        input_widget.value = "测试消息"
        await pilot.press("enter")
        await e2e_app.workers.wait_for_complete()
        e2e_app.handler.bg_processor.wait_all(timeout=2.0)
        await pilot.pause(0.3)

        # Verify DB has records
        db = e2e_app.services.db
        count_before, _ = db.count_memories()
        assert count_before >= 2

        # Clear chat
        await pilot.press("ctrl+l")
        await pilot.pause(0.2)

        # UI history cleared
        assert e2e_app.chat_history == []

        # DB unchanged
        count_after, _ = db.count_memories()
        assert count_after == count_before
