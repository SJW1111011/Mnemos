"""ImportanceScorer — judges how memorable a just-completed exchange is."""
from __future__ import annotations

from src.agents.base import BaseAgent
from src.llm.base import Message


SYSTEM_PROMPT = """你是一个对话重要性评估员。给定刚刚发生的一轮对话(用户消息 + 助手回复),
请基于以下维度打分:

评分维度(综合给出 0.0-1.0 分):
- 个人事实/身份信息(如姓名、职业、家庭、所在地): 高分(0.7-0.9)
- 情感强烈(喜怒哀乐、共鸣、重要时刻、表达谢意/不满): 中-高分(0.6-0.85)
- 决策与承诺(做出选择、定下计划、约定): 中-高分(0.6-0.85)
- 学到新东西(新概念、新方法、新见解): 中等(0.5-0.75)
- 工作/项目相关的实质讨论: 中等(0.4-0.7)
- 闲聊、问候、表情、无信息密度: 低分(0.0-0.2)

仅输出 JSON,不要任何解释:
{"importance_score": 0.0-1.0, "is_important": true/false, "reason": "简短理由"}

is_important 应当 = (importance_score >= 0.7)。"""


class ImportanceScorer(BaseAgent):
    name = "ImportanceScorer"

    def system_prompt(self) -> str:
        return SYSTEM_PROMPT

    def run(self, payload: dict) -> dict:
        user_turn = payload["user_turn"]
        assistant_turn = payload["assistant_turn"]
        threshold = self.cfg.importance_threshold

        user_content = f"用户: {user_turn}\n助手: {assistant_turn}"
        messages = [
            Message(role="system", content=self.system_prompt()),
            Message(role="user", content=user_content),
        ]
        resp = self.llm.complete(
            messages, temperature=0.2, max_tokens=200, json_mode=True
        )
        data = resp.as_json_or_none()
        if not isinstance(data, dict):
            return {"importance_score": 0.0, "is_important": False, "reason": "parse_failed"}

        score = float(data.get("importance_score", 0.0))
        score = max(0.0, min(1.0, score))
        is_important = bool(data.get("is_important", score >= threshold))
        # Enforce consistency: if score crosses threshold, force is_important
        is_important = is_important or (score >= threshold)
        return {
            "importance_score": score,
            "is_important": is_important,
            "reason": str(data.get("reason", "")),
        }
