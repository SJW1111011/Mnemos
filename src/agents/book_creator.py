"""BookCreator — extracts reusable knowledge from a conversation turn into a 'book'."""
from __future__ import annotations

from src.agents.base import BaseAgent
from src.llm.base import Message


SYSTEM_PROMPT_TEMPLATE = """你是知识提取员。仅当对话产生了"可长期复用"的内容时才提取为一本"书"。

已知类别: {categories}

如果内容不适合现有类别，可以提议新类别（如 FINANCE、HEALTH、HOBBY 等）。
新类别名称应该：
- 全大写英文
- 简短（1-2 个单词）
- 语义明确

不要提取: 闲聊、问候、临时讨论、纯情绪表达、与具体内容无关的对话。

仅输出 JSON,不要解释:
{{
  "should_create": true|false,
  "category": "已知类别或新类别名称",
  "is_new_category": true|false,
  "category_reason": "为什么需要新类别（仅当 is_new_category=true）",
  "title": "简短标题(不超过30字)",
  "content": "完整内容(markdown格式,可以包括要点列表)",
  "summary": "1-2句话摘要,用于检索"
}}

若 should_create=false,其他字段填 null 即可。
若有多个值得提取的知识点,合并为一条最有代表性的。
"""


class BookCreator(BaseAgent):
    name = "BookCreator"

    def system_prompt(self) -> str:
        categories_str = " / ".join(self.cfg.categories)
        return SYSTEM_PROMPT_TEMPLATE.format(categories=categories_str)

    def run(self, payload: dict) -> dict:
        user_turn = payload["user_turn"]
        assistant_turn = payload["assistant_turn"]
        recent_context = payload.get("recent_context", "")

        user_content_parts = []
        if recent_context:
            user_content_parts.append(f"[最近对话摘要]\n{recent_context}\n")
        user_content_parts.append(f"[本轮对话]\n用户: {user_turn}\n助手: {assistant_turn}")
        user_content = "\n".join(user_content_parts)

        messages = [
            Message(role="system", content=self.system_prompt()),
            Message(role="user", content=user_content),
        ]
        resp = self.llm.complete(
            messages, temperature=0.3, max_tokens=1500, json_mode=True
        )
        data = resp.as_json_or_none()
        if not isinstance(data, dict) or not data.get("should_create"):
            return {"should_create": False}

        category = str(data.get("category", "MISC")).upper().strip()
        is_new = data.get("is_new_category", False)

        # Handle new category proposal
        if is_new and category not in self.cfg.categories:
            reason = str(data.get("category_reason", "")).strip()
            self.db.propose_category(category, reason)
            # Fallback to MISC for now
            result_category = "MISC"

            title = str(data.get("title") or "").strip()
            content = str(data.get("content") or "").strip()
            summary = str(data.get("summary") or "").strip() or None

            if not title or not content:
                return {"should_create": False}

            return {
                "should_create": True,
                "category": result_category,
                "title": title[:200],
                "content": content,
                "summary": summary,
                "proposed_category": category,
                "category_reason": reason,
            }

        # Normalize to known category
        if category not in self.cfg.categories:
            category = "MISC"

        title = str(data.get("title") or "").strip()
        content = str(data.get("content") or "").strip()
        summary = str(data.get("summary") or "").strip() or None

        if not title or not content:
            return {"should_create": False}

        return {
            "should_create": True,
            "category": category,
            "title": title[:200],
            "content": content,
            "summary": summary,
        }
