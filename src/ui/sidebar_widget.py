"""Sidebar widget with tabs: stats / books / categories."""
from __future__ import annotations

from rich.markdown import Markdown
from rich.table import Table
from textual.containers import Vertical
from textual.widgets import Static, TabbedContent, TabPane

from src.ui.sidebar import (
    format_categories_markdown,
    get_books_dataframe,
    get_stats_markdown,
)


class SidebarWidget(Vertical):
    """Sidebar showing stats, books, and categories tabs."""

    def __init__(self, services, **kwargs):
        super().__init__(**kwargs)
        self.services = services
        self.border_title = "侧边栏"

    def compose(self):
        with TabbedContent(initial="stats-tab"):
            with TabPane("📊 统计", id="stats-tab"):
                yield Static(id="stats-content")
            with TabPane("📚 书籍", id="books-tab"):
                yield Static(id="books-content")
            with TabPane("📂 类别", id="cats-tab"):
                yield Static(id="cats-content")

    def on_mount(self) -> None:
        self.refresh_all()

    def refresh_all(self) -> None:
        """Reload all sidebar tabs from current DB state."""
        try:
            self.query_one("#stats-content", Static).update(
                Markdown(get_stats_markdown(self.services))
            )
        except Exception:
            pass

        # Books rendered as a Rich Table
        try:
            books = get_books_dataframe(self.services)
            if books:
                tbl = Table(show_header=True, header_style="bold cyan", expand=True)
                tbl.add_column("编号", style="cyan", no_wrap=True)
                tbl.add_column("类别", style="yellow")
                tbl.add_column("标题")
                tbl.add_column("时间", style="dim")
                for row in books[:30]:
                    tbl.add_row(*[str(c) for c in row])
                self.query_one("#books-content", Static).update(tbl)
            else:
                self.query_one("#books-content", Static).update(
                    Markdown("_暂无书籍_")
                )
        except Exception:
            pass

        try:
            self.query_one("#cats-content", Static).update(
                Markdown(format_categories_markdown(self.services))
            )
        except Exception:
            pass
