"""BaseAgent + AgentServices (DI bundle)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.llm.base import LLMClient


@dataclass
class AgentServices:
    """Bundle of shared services injected into every agent."""
    db: Any              # src.storage.db.Database
    vector_store: Any    # src.storage.vector_store.VectorStore
    embedder: Any        # src.storage.embeddings.Embedder
    config: Any          # config.Config


class BaseAgent:
    name: str = "BaseAgent"

    def __init__(self, llm: LLMClient, services: AgentServices):
        self.llm = llm
        self.services = services

    @property
    def db(self):
        return self.services.db

    @property
    def vector_store(self):
        return self.services.vector_store

    @property
    def embedder(self):
        return self.services.embedder

    @property
    def cfg(self):
        return self.services.config

    def system_prompt(self) -> str:
        raise NotImplementedError

    def run(self, payload: dict) -> dict:
        raise NotImplementedError
