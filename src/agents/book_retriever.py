"""BookRetriever — finds books relevant to the user's message."""
from __future__ import annotations

from src.agents.base import BaseAgent
from src.memory.catalog import find_catalog_numbers


SIMILARITY_THRESHOLD = 0.35  # below this, treat as irrelevant


class BookRetriever(BaseAgent):
    name = "BookRetriever"

    def system_prompt(self) -> str:
        return ""

    def run(self, payload: dict) -> dict:
        user_message = payload["user_message"]
        k = self.cfg.top_k_books

        # 1) Catalog regex hit → fetch by number directly
        catalogs = find_catalog_numbers(user_message)
        if catalogs:
            books = []
            for cn in catalogs:
                b = self.db.get_book_by_catalog(cn)
                if b:
                    books.append(self._book_to_dict(b, similarity=1.0))
            if books:
                return {"books": books, "strategy": "catalog"}

        # 2) Semantic search
        try:
            qvec = self.embedder.embed(user_message)
        except Exception:
            return {"books": [], "strategy": "none"}

        results = self.vector_store.search_books(qvec, k=k * 2)
        books = []
        seen_ids = set()
        for r in results:
            if r["similarity"] < SIMILARITY_THRESHOLD:
                continue
            try:
                bid = int(r["id"])
            except (TypeError, ValueError):
                continue
            if bid in seen_ids:
                continue
            seen_ids.add(bid)
            b = self.db.get_books_by_ids([bid])
            if b:
                books.append(self._book_to_dict(b[0], similarity=r["similarity"]))
            if len(books) >= k:
                break

        return {
            "books": books,
            "strategy": "semantic" if books else "none",
        }

    @staticmethod
    def _book_to_dict(book, similarity: float = 0.0) -> dict:
        return {
            "id": book.id,
            "catalog_number": book.catalog_number,
            "category": book.category,
            "title": book.title,
            "summary": book.summary or book.content[:200],
            "content": book.content,
            "similarity": similarity,
        }
