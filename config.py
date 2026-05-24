"""Centralized configuration loaded from environment / .env file."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Config:
    main_provider: str
    main_model: str
    aux_provider: str
    aux_model: str

    deepseek_api_key: str | None
    openai_api_key: str | None
    anthropic_api_key: str | None

    sqlite_path: Path
    chroma_dir: Path

    embedding_model: str
    session_id: str

    top_k_memories: int = 8
    top_k_books: int = 3
    recent_history_turns: int = 6
    importance_threshold: float = 0.7
    weight_similarity_mix: float = 0.5

    categories: tuple[str, ...] = ("TECH", "LIFE", "USER", "WORK", "MISC")

    def api_key_for(self, provider: str) -> str | None:
        return {
            "deepseek": self.deepseek_api_key,
            "openai": self.openai_api_key,
            "anthropic": self.anthropic_api_key,
        }.get(provider.lower())


def _path_env(name: str, default: str) -> Path:
    raw = os.getenv(name, default)
    p = Path(raw)
    if not p.is_absolute():
        p = BASE_DIR / p
    return p


def load_config() -> Config:
    config = Config(
        main_provider=os.getenv("MAIN_PROVIDER", "deepseek").lower(),
        main_model=os.getenv("MAIN_MODEL", "deepseek-v4-pro"),
        aux_provider=os.getenv("AUX_PROVIDER", "deepseek").lower(),
        aux_model=os.getenv("AUX_MODEL", "deepseek-v4-flash"),
        deepseek_api_key=os.getenv("DEEPSEEK_API_KEY") or None,
        openai_api_key=os.getenv("OPENAI_API_KEY") or None,
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY") or None,
        sqlite_path=_path_env("SQLITE_PATH", "./data/memory.db"),
        chroma_dir=_path_env("CHROMA_DIR", "./data/chroma"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2"),
        session_id=os.getenv("SESSION_ID", "default"),
    )

    # Load categories from database if it exists
    if config.sqlite_path.exists():
        from src.storage.db import Database
        db = Database(config.sqlite_path)
        try:
            categories = tuple(db.get_categories())
            object.__setattr__(config, "categories", categories)
        finally:
            db.close()

    return config


CONFIG = load_config()
