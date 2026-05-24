"""LLM provider abstraction. All agents talk to LLMClient, never to provider SDKs directly."""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterator


@dataclass
class ToolCall:
    """Represents a tool call from the LLM."""
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Message:
    role: str  # 'system' | 'user' | 'assistant' | 'tool'
    content: str
    tool_calls: list[ToolCall] | None = None  # for assistant messages
    tool_call_id: str | None = None  # for tool messages


@dataclass
class LLMResponse:
    text: str
    raw: dict[str, Any] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)
    tool_calls: list[ToolCall] | None = None

    def as_json(self) -> Any:
        """Attempt to parse the response text as JSON. Raises on failure."""
        return json.loads(self.text)

    def as_json_or_none(self) -> Any:
        """Best-effort JSON parse; return None on failure."""
        try:
            return json.loads(self.text)
        except (json.JSONDecodeError, ValueError):
            return None


class LLMClient(ABC):
    model: str

    @abstractmethod
    def complete(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        json_mode: bool = False,
        tools: list[dict] | None = None,
    ) -> LLMResponse: ...

    @abstractmethod
    def complete_stream(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        """Stream completion tokens. Yields text chunks.

        Note: Streaming does not support tools or json_mode.
        """
        ...
