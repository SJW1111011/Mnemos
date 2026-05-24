"""Chat display widget — renders user/assistant messages with rich formatting."""
from __future__ import annotations

from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text
from textual.widgets import RichLog


class ChatWidget(RichLog):
    """Streamable chat log. Re-renders the last message during streaming."""

    DEFAULT_CSS = """
    ChatWidget {
        background: $surface;
    }
    """

    def __init__(self, **kwargs):
        super().__init__(
            highlight=True,
            markup=True,
            wrap=True,
            auto_scroll=True,
            **kwargs,
        )
        self.border_title = "对话"
        # Track lengths of *fully rendered* messages so we don't repaint everything every chunk.
        # During streaming, the last message of `history` keeps growing; we redraw only it.
        self._rendered_count = 0
        self._history_cache: list[dict] = []

    def set_history(self, history: list[dict]) -> None:
        """Update displayed history. Optimized for streaming.

        - If new message added: render the new ones.
        - If last message grew: clear & re-render all (only practical option for RichLog).
        """
        # If a brand new message was appended, render only the new ones.
        if len(history) > self._rendered_count:
            new_msgs = history[self._rendered_count:]
            for msg in new_msgs:
                self._render_message(msg)
            self._rendered_count = len(history)
            self._history_cache = list(history)
            return

        # Same length but content changed (streaming) — full repaint
        if (
            len(history) == self._rendered_count
            and history
            and history != self._history_cache
        ):
            super().clear()
            self._rendered_count = 0
            for msg in history:
                self._render_message(msg)
            self._rendered_count = len(history)
            self._history_cache = list(history)

    def _render_message(self, msg: dict) -> None:
        role = msg.get("role", "")
        content = str(msg.get("content", ""))
        if role == "user":
            self.write(
                Panel(Markdown(content) if content else Text(""),
                      title="[bold cyan]你[/]",
                      border_style="cyan")
            )
        elif role == "assistant":
            body = Markdown(content) if content else Text("...", style="dim italic")
            self.write(
                Panel(body, title="[bold green]助手[/]", border_style="green")
            )
        else:
            self.write(Text(content, style="dim"))

    def append_status(self, msg: str) -> None:
        """Append a system/status line below latest message."""
        if msg:
            self.write(Text(f"  ▸ {msg}", style="yellow"))

    def clear(self) -> None:  # type: ignore[override]
        super().clear()
        self._rendered_count = 0
        self._history_cache = []
