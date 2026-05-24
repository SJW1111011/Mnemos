"""Chroma vector store wrapping two collections: books and memories."""
from __future__ import annotations

from pathlib import Path
from typing import Any


BOOKS_COLLECTION = "books_collection"
MEMORIES_COLLECTION = "memories_collection"
ARCHIVED_MEMORIES_COLLECTION = "archived_memories_collection"


class VectorStore:
    def __init__(self, persist_dir: Path):
        import chromadb
        from chromadb.config import Settings

        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        # We supply precomputed embeddings, so embedding_function=None
        self.books = self.client.get_or_create_collection(
            BOOKS_COLLECTION, embedding_function=None
        )
        self.memories = self.client.get_or_create_collection(
            MEMORIES_COLLECTION, embedding_function=None
        )
        self.archived_memories = self.client.get_or_create_collection(
            ARCHIVED_MEMORIES_COLLECTION, embedding_function=None
        )

    # ------------------------- books -------------------------

    def add_book(
        self,
        *,
        book_id: int,
        embedding: list[float],
        text: str,
        metadata: dict[str, Any],
    ) -> None:
        self.books.upsert(
            ids=[str(book_id)],
            embeddings=[embedding],
            documents=[text],
            metadatas=[self._sanitize_metadata(metadata)],
        )

    def search_books(
        self,
        query_embedding: list[float],
        k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[dict]:
        result = self.books.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=where,
        )
        return self._unpack_query(result)

    def delete_book(self, book_id: int) -> None:
        self.books.delete(ids=[str(book_id)])

    # ------------------------- memories -------------------------

    def add_memory(
        self,
        *,
        memory_id: int,
        embedding: list[float],
        text: str,
        metadata: dict[str, Any],
    ) -> None:
        self.memories.upsert(
            ids=[str(memory_id)],
            embeddings=[embedding],
            documents=[text],
            metadatas=[self._sanitize_metadata(metadata)],
        )

    def update_memory_metadata(self, memory_id: int, metadata: dict[str, Any]) -> None:
        try:
            self.memories.update(
                ids=[str(memory_id)], metadatas=[self._sanitize_metadata(metadata)]
            )
        except Exception:
            pass

    def search_memories(
        self,
        query_embedding: list[float],
        k: int = 8,
        where: dict[str, Any] | None = None,
    ) -> list[dict]:
        result = self.memories.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=where,
        )
        return self._unpack_query(result)

    def delete_memory(self, memory_id: int) -> None:
        self.memories.delete(ids=[str(memory_id)])

    def delete_memories(self, memory_ids: list[int]) -> None:
        if memory_ids:
            self.memories.delete(ids=[str(i) for i in memory_ids])

    # ------------------------- archive --------------------------

    def archive_memory(self, memory_id: int) -> None:
        """Move a memory from active to archived collection."""
        result = self.memories.get(
            ids=[str(memory_id)],
            include=["embeddings", "documents", "metadatas"],
        )
        if not result["ids"]:
            return
        self.archived_memories.upsert(
            ids=result["ids"],
            embeddings=result["embeddings"],
            documents=result["documents"],
            metadatas=result["metadatas"],
        )
        self.memories.delete(ids=[str(memory_id)])

    def unarchive_memory(self, memory_id: int) -> None:
        """Move a memory from archived back to active collection."""
        result = self.archived_memories.get(
            ids=[str(memory_id)],
            include=["embeddings", "documents", "metadatas"],
        )
        if not result["ids"]:
            return
        self.memories.upsert(
            ids=result["ids"],
            embeddings=result["embeddings"],
            documents=result["documents"],
            metadatas=result["metadatas"],
        )
        self.archived_memories.delete(ids=[str(memory_id)])

    def search_archived_memories(
        self,
        query_embedding: list[float],
        k: int = 8,
        where: dict[str, Any] | None = None,
    ) -> list[dict]:
        result = self.archived_memories.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=where,
        )
        return self._unpack_query(result)

    # ------------------------- helpers -------------------------

    @staticmethod
    def _sanitize_metadata(md: dict[str, Any]) -> dict[str, Any]:
        # Chroma metadata must be str/int/float/bool. Drop None and coerce.
        out = {}
        for k, v in md.items():
            if v is None:
                continue
            if isinstance(v, (str, int, float, bool)):
                out[k] = v
            else:
                out[k] = str(v)
        return out

    @staticmethod
    def _unpack_query(result: dict) -> list[dict]:
        """Flatten Chroma's per-query nesting into a list of result dicts."""
        ids = result.get("ids", [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]
        out = []
        for i, _id in enumerate(ids):
            out.append({
                "id": _id,
                "document": docs[i] if i < len(docs) else None,
                "metadata": metas[i] if i < len(metas) else {},
                "distance": dists[i] if i < len(dists) else None,
                "similarity": 1.0 - (dists[i] if i < len(dists) else 1.0),
            })
        return out
