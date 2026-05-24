"""Textual TUI app for the AI Memory System."""
from __future__ import annotations

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.widgets import Footer, Header, Input
from textual.worker import Worker, WorkerState

from src.agents.base import AgentServices
from src.ui.chat_handler import ChatHandler
from src.ui.chat_widget import ChatWidget
from src.ui.sidebar_widget import SidebarWidget


class MemoryTUI(App):
    """Main TUI application — opencode-style two-pane terminal interface."""

    CSS = """
    Screen {
        layout: vertical;
    }

    #main-area {
        height: 1fr;
    }

    ChatWidget {
        width: 2fr;
        border: solid $accent;
        padding: 0 1;
    }

    SidebarWidget {
        width: 1fr;
        border: solid $primary;
        padding: 0 1;
    }

    Input {
        dock: bottom;
        height: 3;
        border: tall $accent;
    }
    """

    BINDINGS = [
        Binding("ctrl+c", "quit", "退出", priority=True),
        Binding("ctrl+q", "quit", "退出", show=False),
        Binding("ctrl+l", "clear_chat", "清屏"),
        Binding("ctrl+i", "mark_important", "标重要"),
        Binding("ctrl+f", "forget_last", "删除上回合"),
        Binding("f1", "help", "帮助"),
        Binding("f2", "refresh_sidebar", "刷新"),
    ]

    def __init__(self, services: AgentServices, pipeline):
        super().__init__()
        self.services = services
        self.pipeline = pipeline
        self.handler = ChatHandler(services, pipeline)
        self.chat_history: list[dict] = []

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal(id="main-area"):
            yield ChatWidget(id="chat")
            yield SidebarWidget(self.services, id="sidebar")
        yield Input(placeholder="输入消息或 / 命令 (Enter 发送)...", id="input")
        yield Footer()

    def on_mount(self) -> None:
        self.title = f"🧠 AI 记忆系统 · {self.services.config.session_id}"
        self.sub_title = (
            f"{self.services.config.main_provider}/"
            f"{self.services.config.main_model}"
        )
        # Focus the input
        self.query_one("#input", Input).focus()
        # Poll background tasks every 1.5s
        self.set_interval(1.5, self._poll_status)

    # ============ Input handling ============

    def on_input_submitted(self, event: Input.Submitted) -> None:
        message = event.value.strip()
        if not message:
            return
        event.input.value = ""
        # Disable input while processing to avoid concurrent submissions
        event.input.disabled = True
        self._run_chat_turn(message)

    def _run_chat_turn(self, message: str) -> None:
        """Spawn a worker thread to drive ChatHandler.chat (a generator)."""

        def _worker() -> str:
            chat_widget = self.query_one(ChatWidget)
            for history, _ in self.handler.chat(message, self.chat_history):
                self.chat_history = history
                # Thread-safe UI update
                self.call_from_thread(chat_widget.set_history, list(history))
            return "done"

        self.run_worker(_worker, thread=True, exclusive=True, group="chat")

    def on_worker_state_changed(self, event: Worker.StateChanged) -> None:
        if event.worker.group == "chat" and event.state in (
            WorkerState.SUCCESS,
            WorkerState.ERROR,
        ):
            # Re-enable input
            input_widget = self.query_one("#input", Input)
            input_widget.disabled = False
            input_widget.focus()
            # Refresh sidebar in case data changed
            try:
                self.query_one(SidebarWidget).refresh_all()
            except Exception:
                pass

    # ============ Background polling ============

    def _poll_status(self) -> None:
        msg = self.handler.poll_status()
        if msg:
            try:
                chat_widget = self.query_one(ChatWidget)
                chat_widget.append_status(msg)
                self.query_one(SidebarWidget).refresh_all()
            except Exception:
                pass

    # ============ Actions (key bindings) ============

    def action_clear_chat(self) -> None:
        self.chat_history = []
        try:
            self.query_one(ChatWidget).clear()
        except Exception:
            pass

    def action_mark_important(self) -> None:
        from src.cli.commands import cmd_important
        msg = cmd_important("", self.handler.cmd_ctx)
        try:
            self.query_one(ChatWidget).append_status(msg)
            self.query_one(SidebarWidget).refresh_all()
        except Exception:
            pass

    def action_forget_last(self) -> None:
        from src.cli.commands import cmd_forget
        msg = cmd_forget("last", self.handler.cmd_ctx)
        try:
            self.query_one(ChatWidget).append_status(msg)
            self.query_one(SidebarWidget).refresh_all()
        except Exception:
            pass

    def action_refresh_sidebar(self) -> None:
        try:
            self.query_one(SidebarWidget).refresh_all()
        except Exception:
            pass

    def action_help(self) -> None:
        from src.cli.commands import cmd_help
        msg = cmd_help("", self.handler.cmd_ctx)
        try:
            chat_widget = self.query_one(ChatWidget)
            # Show as an "info" message
            self.chat_history.append({"role": "system", "content": msg})
            chat_widget.set_history(self.chat_history)
        except Exception:
            pass


def run_tui() -> None:
    """Build services + pipeline and run the TUI."""
    from config import CONFIG
    from src.orchestration.pipeline import build_pipeline
    from src.storage.db import Database
    from src.storage.embeddings import Embedder
    from src.storage.vector_store import VectorStore

    db = Database(CONFIG.sqlite_path)
    vs = VectorStore(CONFIG.chroma_dir)
    embedder = Embedder(CONFIG.embedding_model)
    services = AgentServices(db=db, vector_store=vs, embedder=embedder, config=CONFIG)
    pipeline = build_pipeline(services)

    app = MemoryTUI(services, pipeline)
    try:
        app.run()
    finally:
        try:
            app.handler.shutdown()
        except Exception:
            pass
        try:
            db.close()
        except Exception:
            pass
