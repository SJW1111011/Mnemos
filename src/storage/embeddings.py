"""Lazy-loaded local sentence-transformers embedder."""
from __future__ import annotations

import threading
from typing import Iterable


class Embedder:
    """Wraps a sentence-transformers model. Model is loaded on first use."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _ensure_loaded(self):
        if self._model is None:
            with self._lock:
                # Double-check after acquiring lock
                if self._model is None:
                    from sentence_transformers import SentenceTransformer
                    self._model = SentenceTransformer(self.model_name)

    def embed(self, text: str) -> list[float]:
        self._ensure_loaded()
        vec = self._model.encode(text, normalize_embeddings=True, show_progress_bar=False)
        return vec.tolist()

    def embed_batch(self, texts: Iterable[str]) -> list[list[float]]:
        texts = list(texts)
        if not texts:
            return []
        self._ensure_loaded()
        vecs = self._model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False, batch_size=32
        )
        return [v.tolist() for v in vecs]

    @property
    def dim(self) -> int:
        self._ensure_loaded()
        return self._model.get_sentence_embedding_dimension()
