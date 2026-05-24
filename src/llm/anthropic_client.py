"""Anthropic (Claude) client."""
from __future__ import annotations

from typing import Iterator

from src.llm.base import LLMClient, LLMResponse, Message


class AnthropicClient(LLMClient):
    def __init__(self, model: str, api_key: str):
        import anthropic

        self.model = model
        self._client = anthropic.Anthropic(api_key=api_key)

    def complete(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        json_mode: bool = False,
        tools: list[dict] | None = None,
    ) -> LLMResponse:
        # Anthropic splits system message from the messages list
        system_parts = [m.content for m in messages if m.role == "system"]
        user_assistant = [
            {"role": m.role, "content": m.content}
            for m in messages
            if m.role in ("user", "assistant")
        ]

        # JSON-mode emulation: append an instruction to the system prompt
        system_text = "\n\n".join(system_parts) if system_parts else None
        if json_mode:
            json_instr = "你必须只输出严格的 JSON 对象,不要包含任何解释、Markdown 围栏或多余文本。"
            system_text = (system_text + "\n\n" + json_instr) if system_text else json_instr

        kwargs = {
            "model": self.model,
            "messages": user_assistant,
            "temperature": temperature,
            "max_tokens": max_tokens or 4096,
        }
        if system_text:
            kwargs["system"] = system_text

        resp = self._client.messages.create(**kwargs)
        text = "".join(block.text for block in resp.content if hasattr(block, "text"))
        usage = {
            "input_tokens": resp.usage.input_tokens,
            "output_tokens": resp.usage.output_tokens,
            "total_tokens": resp.usage.input_tokens + resp.usage.output_tokens,
        }
        return LLMResponse(text=text, raw=resp.model_dump(), usage=usage)

    def complete_stream(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        """Streaming not yet implemented for Anthropic — falls back to non-streaming."""
        resp = self.complete(messages, temperature=temperature, max_tokens=max_tokens)
        yield resp.text
