"""Chat handler for Gradio UI — wraps Pipeline with streaming + slash commands."""
from __future__ import annotations

from typing import Iterator

from src.agents.base import AgentServices
from src.cli.commands import CommandContext, dispatch
from src.orchestration.background import BackgroundProcessor


class ChatHandler:
    """Stateful chat handler. One instance per app session."""

    def __init__(self, services: AgentServices, pipeline):
        self.services = services
        self.pipeline = pipeline
        self.bg_processor = BackgroundProcessor()
        self.cmd_ctx = CommandContext(services=services, pipeline=pipeline)

    def chat(self, message: str, history: list) -> Iterator[tuple[list, str]]:
        """Generator yielding (updated_history, cleared_textbox) for streaming."""
        if not message or not message.strip():
            yield history, ""
            return

        # Slash command — bypass pipeline
        if message.startswith("/"):
            output = dispatch(message, self.cmd_ctx)
            new_history = history + [
                {"role": "user", "content": message},
                {"role": "assistant", "content": f"```\n{output or '未知命令'}\n```"},
            ]
            yield new_history, ""
            return

        # Normal chat turn
        new_history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": ""},
        ]

        try:
            result = self.pipeline.run_turn(message)
            full_reply = ""
            for chunk in result["reply_stream"]:
                full_reply += chunk
                new_history[-1]["content"] = full_reply
                yield new_history, ""

            # Submit post-process to background (non-blocking)
            self.bg_processor.submit(
                self.pipeline.post_process, message, full_reply
            )
        except Exception as e:
            import traceback
            traceback.print_exc()
            new_history[-1]["content"] = f"⚠️ **错误**: `{e}`"
            yield new_history, ""

    def poll_status(self) -> str:
        """Poll background processor for completed post-process results.

        Returns markdown summary of what was saved (importance, book, etc.)
        """
        results = self.bg_processor.poll_results()
        if not results:
            return ""

        messages = []
        for status, result in results:
            if status == "success" and isinstance(result, dict):
                bits = []
                imp = result.get("importance", {})
                if imp.get("is_important"):
                    bits.append(
                        f"⭐ 标为重要 (score={imp['importance_score']:.2f})"
                    )
                book = result.get("book", {})
                if book.get("should_create") and book.get("catalog_number"):
                    bits.append(
                        f"📚 新书籍 `{book['catalog_number']}`: {book.get('title', '')}"
                    )
                if book.get("proposed_category"):
                    bits.append(
                        f"💡 建议新类别 `{book['proposed_category']}`: "
                        f"{book.get('category_reason', '')}"
                    )
                if bits:
                    messages.append(" · ".join(bits))
            elif status == "error":
                messages.append(f"⚠️ 后台错误: `{result}`")

        return "\n\n".join(messages) if messages else ""

    def shutdown(self):
        """Graceful shutdown — wait for pending background tasks."""
        self.bg_processor.wait_all(timeout=10.0)
