"""MainAgent — generates the final user-facing reply using retrieved context."""
from __future__ import annotations

import json
from typing import Iterator

from src.agents.base import BaseAgent
from src.llm.base import Message


SYSTEM_PROMPT = """你是一个拥有持久记忆的助手。你会收到三种上下文:
1. 「相关书籍」 — 编号化的知识条目(从你的"图书馆"中检索)
2. 「相关回忆」 — 过去对话中的片段(按时间或语义检索)
3. 「最近对话历史」 — 当前会话最近几轮的对话

行为准则:
- 优先使用上述上下文回答问题。引用书籍时请使用其编号,如"根据 B-TECH-0001..."
- 若上下文与问题无关,忽略它们,正常回答即可
- 遇到不确定的事实,如实说明,不要编造
- 保持自然、友好的对话语气
- 不要在回复中暴露内部检索机制(如不要说"我检索到...")
- 回答要简洁,只在用户明确需要详细解释时才长篇大论

可���工具:
- 如果你需要查阅某本书的详细内容,可以使用 get_book 工具按编号查询
"""


class MainAgent(BaseAgent):
    name = "MainAgent"
    MAX_TOOL_ROUNDS = 3  # 最多 3 轮工具调用

    def system_prompt(self) -> str:
        return SYSTEM_PROMPT

    def run(self, payload: dict) -> dict:
        """向后兼容，不带工具调用"""
        return self._run_internal(payload, use_tools=False)

    def run_with_tools(self, payload: dict) -> dict:
        """新方法，启用工具调用"""
        return self._run_internal(payload, use_tools=True)

    def _run_internal(self, payload: dict, use_tools: bool) -> dict:
        user_message = payload["user_message"]
        books = payload.get("books", [])
        memories = payload.get("memories", [])
        recent_history = payload.get("recent_history", [])

        context_text = self._format_context(books, memories)

        messages = [Message(role="system", content=self.system_prompt())]

        # Replay recent dialog history so model has continuity
        for m in recent_history:
            if m.role in ("user", "assistant"):
                messages.append(Message(role=m.role, content=m.content))

        if context_text:
            messages.append(Message(
                role="system",
                content=f"[本轮检索到的相关上下文]\n{context_text}",
            ))

        messages.append(Message(role="user", content=user_message))

        tools = self._get_tools() if use_tools else None
        total_usage = {"input_tokens": 0, "output_tokens": 0}

        for round_num in range(self.MAX_TOOL_ROUNDS):
            resp = self.llm.complete(messages, temperature=0.7, max_tokens=2000, tools=tools)

            # Accumulate usage
            for k in ("input_tokens", "output_tokens"):
                total_usage[k] += resp.usage.get(k, 0)

            if not resp.tool_calls:
                # Direct reply, done
                return {"reply": resp.text.strip(), "usage": total_usage}

            # Append assistant message with tool calls
            messages.append(Message(
                role="assistant",
                content=resp.text or "",
                tool_calls=resp.tool_calls
            ))

            # Execute tools and append results
            for tc in resp.tool_calls:
                result = self._execute_tool(tc.name, tc.arguments)
                messages.append(Message(
                    role="tool",
                    content=json.dumps(result, ensure_ascii=False),
                    tool_call_id=tc.id
                ))

        # Max rounds exceeded
        return {
            "reply": "抱歉，我在处理你的请求时遇到了一些问题，请稍后再试。",
            "usage": total_usage
        }

    def run_with_tools_streaming(self, payload: dict) -> Iterator[str]:
        """启用工具调用 + 流式回复。

        工具调用轮次阻塞，最后一轮流式输出。
        Yields text chunks.
        """
        user_message = payload["user_message"]
        books = payload.get("books", [])
        memories = payload.get("memories", [])
        recent_history = payload.get("recent_history", [])

        context_text = self._format_context(books, memories)

        messages = [Message(role="system", content=self.system_prompt())]

        for m in recent_history:
            if m.role in ("user", "assistant"):
                messages.append(Message(role=m.role, content=m.content))

        if context_text:
            messages.append(Message(
                role="system",
                content=f"[本轮检索到的相关上下文]\n{context_text}",
            ))

        messages.append(Message(role="user", content=user_message))

        tools = self._get_tools()

        # 前 N-1 轮：阻塞式检查工具调用
        for round_num in range(self.MAX_TOOL_ROUNDS - 1):
            resp = self.llm.complete(messages, temperature=0.7, max_tokens=2000, tools=tools)

            if not resp.tool_calls:
                # 没有工具调用，流式返回
                yield from self.llm.complete_stream(messages, temperature=0.7, max_tokens=2000)
                return

            # 执行工具
            messages.append(Message(
                role="assistant",
                content=resp.text or "",
                tool_calls=resp.tool_calls
            ))

            for tc in resp.tool_calls:
                result = self._execute_tool(tc.name, tc.arguments)
                messages.append(Message(
                    role="tool",
                    content=json.dumps(result, ensure_ascii=False),
                    tool_call_id=tc.id
                ))

        # 最后一轮：流式输出（不再检查工具）
        yield from self.llm.complete_stream(messages, temperature=0.7, max_tokens=2000)

    def _get_tools(self) -> list[dict]:
        """Define available tools for the agent."""
        return [{
            "type": "function",
            "function": {
                "name": "get_book",
                "description": "根据书籍编号查询图书馆中的书籍全文。仅当你需要查阅某本书的详细内容时调用。编号格式如 B-TECH-0001。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "catalog_number": {
                            "type": "string",
                            "description": "书籍编号，格式如 B-TECH-0001"
                        }
                    },
                    "required": ["catalog_number"]
                }
            }
        }]

    def _execute_tool(self, name: str, args: dict) -> dict:
        """Execute a tool call and return the result."""
        if name == "get_book":
            catalog = args.get("catalog_number")
            if not catalog:
                return {"error": "缺少 catalog_number 参数"}

            book = self.db.get_book_by_catalog(catalog)
            if not book:
                return {"error": f"未找到编号为 {catalog} 的书籍"}

            # Update access stats
            self.db.touch_book_access(book.id)

            return {
                "catalog_number": book.catalog_number,
                "title": book.title,
                "category": book.category,
                "summary": book.summary or "",
                "content": book.content,
            }

        return {"error": f"未知工具: {name}"}

    @staticmethod
    def _format_context(books: list[dict], memories: list[dict]) -> str:
        sections = []
        if books:
            lines = ["## 相关书籍"]
            for b in books:
                lines.append(
                    f"- [{b['catalog_number']}] **{b['title']}** "
                    f"({b['category']})\n  摘要: {b['summary']}\n  正文:\n  {b['content'][:1000]}"
                )
            sections.append("\n".join(lines))
        if memories:
            lines = ["## 相关回忆"]
            for m in memories:
                tag = "[重要]" if m["is_important"] else "[一般]"
                lines.append(
                    f"- {tag} ({m['created_at']}) {m['role']}: {m['content']}"
                )
            sections.append("\n".join(lines))
        return "\n\n".join(sections)
