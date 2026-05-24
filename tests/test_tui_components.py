"""Smoke tests for Textual TUI."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Skip all if textual unavailable
pytest.importorskip("textual")

from src.ui.app import MemoryTUI

# Reuse stubs from existing pipeline smoke test
from tests.test_pipeline_smoke import (
    StubConfig,
    StubEmbedder,
    StubVectorStore,
    make_pipeline,
)
from src.agents.base import AgentServices
from src.storage.db import Database


@pytest.fixture
def stub_app(tmp_path):
    """Build a MemoryTUI with stub LLM + stub vector store."""
    cfg = StubConfig(tmp_path)
    db = Database(cfg.sqlite_path)
    vs = StubVectorStore()
    emb = StubEmbedder()
    services = AgentServices(db=db, vector_store=vs, embedder=emb, config=cfg)
    pipeline = make_pipeline(
        services,
        main_reply="hi 你好",
        score_json='{"importance_score": 0.3, "is_important": false, "reason": ""}',
        book_json='{"should_create": false}',
    )
    app = MemoryTUI(services, pipeline)
    yield app
    try:
        db.close()
    except Exception:
        pass


@pytest.mark.asyncio
async def test_tui_compose_has_all_widgets(stub_app):
    """TUI mounts cleanly with all main widgets."""
    from src.ui.chat_widget import ChatWidget
    from src.ui.sidebar_widget import SidebarWidget
    from textual.widgets import Input, Header, Footer

    async with stub_app.run_test():
        assert stub_app.query_one(ChatWidget) is not None
        assert stub_app.query_one(SidebarWidget) is not None
        assert stub_app.query_one(Input) is not None
        assert stub_app.query_one(Header) is not None
        assert stub_app.query_one(Footer) is not None


@pytest.mark.asyncio
async def test_tui_help_action_appends_history(stub_app):
    """F1 key triggers help action and appends to chat history."""
    async with stub_app.run_test() as pilot:
        await pilot.press("f1")
        await pilot.pause()
        assert len(stub_app.chat_history) >= 1
        last = stub_app.chat_history[-1]
        assert "/important" in last.get("content", "")
        assert "/help" in last.get("content", "")


@pytest.mark.asyncio
async def test_tui_clear_chat_action(stub_app):
    """Ctrl+L clears chat history."""
    async with stub_app.run_test() as pilot:
        # Seed history
        stub_app.chat_history = [
            {"role": "user", "content": "test"},
            {"role": "assistant", "content": "reply"},
        ]
        await pilot.press("ctrl+l")
        await pilot.pause()
        assert stub_app.chat_history == []


@pytest.mark.asyncio
async def test_tui_slash_command_via_input(stub_app):
    """Submitting /stats via the input should produce a response in chat."""
    from src.ui.chat_widget import ChatWidget
    from textual.widgets import Input

    async with stub_app.run_test() as pilot:
        input_widget = stub_app.query_one(Input)
        input_widget.value = "/stats"
        await pilot.press("enter")
        # Wait for the worker thread to finish
        await stub_app.workers.wait_for_complete()
        await pilot.pause()
        # Chat history should contain the slash command response
        assert len(stub_app.chat_history) == 2
        assert stub_app.chat_history[0]["role"] == "user"
        assert stub_app.chat_history[0]["content"] == "/stats"
        reply = stub_app.chat_history[1]["content"]
        assert "统计" in reply or "回忆" in reply


@pytest.mark.asyncio
async def test_tui_normal_message_streams(stub_app):
    """Normal message goes through the pipeline and yields streaming history."""
    from textual.widgets import Input

    async with stub_app.run_test() as pilot:
        input_widget = stub_app.query_one(Input)
        input_widget.value = "你好"
        await pilot.press("enter")
        await stub_app.workers.wait_for_complete()
        await pilot.pause()
        # 2 messages in history (user + assistant)
        assert len(stub_app.chat_history) == 2
        assert stub_app.chat_history[0]["content"] == "你好"
        assert "你好" in stub_app.chat_history[1]["content"]


@pytest.mark.asyncio
async def test_tui_refresh_sidebar_action(stub_app):
    """F2 triggers sidebar refresh without crashing."""
    async with stub_app.run_test() as pilot:
        await pilot.press("f2")
        await pilot.pause()
        # If we got here without exception, refresh worked
