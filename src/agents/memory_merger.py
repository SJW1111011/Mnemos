"""MemoryMerger — merges related memories into a consolidated book."""
from __future__ import annotations

from src.agents.base import BaseAgent
from src.llm.base import Message
from src.memory.catalog import normalize_category


SYSTEM_PROMPT = """你是记忆整合员。你的任务是将多条相关的回忆整合成一本结构化的"书"。

输入：一组相关的对话回忆
输出：JSON 格式的书籍草稿

评估标准：
1. 回忆数量 >= 3 条
2. 回忆之间有明确的主题关联
3. 包含可长期复用的知识或信息

如果值得合并，提取：
- 共同主题和核心概念
- 关键信息点（去重、整合）
- 时间线或逻辑结构
- 用户的观点、偏好、决策

类别选择：
- 技术讨论 → TECH
- 工作项目 → WORK
- 个人信息 → USER
- 生活话题 → LIFE
- 其他 → MISC

输出 JSON：
{
  "should_merge": true|false,
  "reason": "为什么值得/不值得合并",
  "category": "TECH|WORK|USER|LIFE|MISC",
  "title": "简短标题",
  "content": "整合后的完整内容（markdown格式）",
  "summary": "1-2句话摘要"
}
"""


class MemoryMerger(BaseAgent):
    name = "MemoryMerger"

    def system_prompt(self) -> str:
        return SYSTEM_PROMPT

    def run(self, payload: dict) -> dict:
        query = payload["query"]
        time_range = payload.get("time_range")

        # 1. Retrieve related memories
        memories = self._retrieve_memories(query, time_range, k=20)

        if len(memories) < 3:
            return {
                "should_merge": False,
                "reason": f"相关回忆太少（{len(memories)} 条），不值得合并"
            }

        # 2. LLM judgment + book generation
        memories_text = self._format_memories(memories)

        messages = [
            Message(role="system", content=self.system_prompt()),
            Message(role="user", content=f"[查询主题]\n{query}\n\n[相关回忆]\n{memories_text}")
        ]

        resp = self.llm.complete(messages, temperature=0.3, max_tokens=2000, json_mode=True)
        data = resp.as_json_or_none()

        if not isinstance(data, dict) or not data.get("should_merge"):
            return {
                "should_merge": False,
                "reason": data.get("reason", "LLM 判断不值得合并") if data else "解析失败"
            }

        # 3. Extract book info
        category = normalize_category(
            str(data.get("category", "MISC")), allowed=self.cfg.categories
        )
        title = str(data.get("title") or "").strip()
        content = str(data.get("content") or "").strip()
        summary = str(data.get("summary") or "").strip() or None

        if not title or not content:
            return {"should_merge": False, "reason": "生成的书籍内容不完整"}

        # 4. Collect source turn_ids
        source_turn_ids = list(set(m["turn_id"] for m in memories))

        return {
            "should_merge": True,
            "category": category,
            "title": title,
            "content": content,
            "summary": summary,
            "source_turn_ids": source_turn_ids,
            "source_memory_count": len(memories),
            "reason": data.get("reason", ""),
        }

    def _retrieve_memories(self, query: str, time_range, k: int) -> list[dict]:
        """Retrieve related memories via semantic search."""
        try:
            qvec = self.embedder.embed(query)
        except Exception:
            return []

        # Build time filter if provided
        where_filter = None
        if time_range:
            start_iso, end_iso = time_range
            where_filter = {
                "$and": [
                    {"created_at": {"$gte": start_iso}},
                    {"created_at": {"$lte": end_iso}}
                ]
            }

        results = self.vector_store.search_memories(
            query_embedding=qvec,
            k=k,
            where=where_filter
        )

        # Get full memory objects
        memory_ids = [r["id"] for r in results]
        memories = self.db.get_memories_by_ids(memory_ids)

        # Convert to dict with similarity
        result = []
        sim_map = {r["id"]: r["distance"] for r in results}
        for m in memories:
            result.append({
                "id": m.id,
                "role": m.role,
                "content": m.content,
                "turn_id": m.turn_id,
                "created_at": m.created_at.isoformat(),
                "is_important": m.is_important,
                "similarity": 1.0 - sim_map.get(m.id, 0.5),
            })

        return result

    def _format_memories(self, memories: list[dict]) -> str:
        """Format memories as text for LLM."""
        lines = []
        for i, m in enumerate(memories, 1):
            tag = "[重要]" if m["is_important"] else "[一般]"
            lines.append(
                f"{i}. {tag} ({m['created_at'][:10]}) {m['role']}: {m['content']}"
            )
        return "\n".join(lines)
