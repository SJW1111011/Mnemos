"""End-to-end smoke test using stub LLMs and stub embedder.

Verifies the full pipeline: retrieval → reply → post-processing
(memory save, importance scoring, book creation).
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.base import AgentServices
from src.agents.book_creator import BookCreator
from src.agents.book_retriever import BookRetriever
from src.agents.importance_scorer import ImportanceScorer
from src.agents.main_agent import MainAgent
from src.agents.memory_retriever import MemoryRetriever
from src.llm.base import LLMClient, LLMResponse, Message
from src.orchestration.pipeline import Pipeline
from src.storage.db import Database


class StubLLM(LLMClient):
    """Returns a canned response. If response is callable, invokes it with messages."""

    def __init__(self, response):
        self.model = "stub"
        self.response = response
        self.calls = []

    def complete(self, messages, *, temperature=0.7, max_tokens=None, json_mode=False, tools=None):
        self.calls.append(messages)
        text = self.response(messages) if callable(self.response) else self.response
        return LLMResponse(text=text, raw={}, usage={"input_tokens": 0, "output_tokens": 0})

    def complete_stream(self, messages, *, temperature=0.7, max_tokens=None):
        """Stub streaming: yield the full response as one chunk."""
        text = self.response(messages) if callable(self.response) else self.response
        yield text


class StubEmbedder:
    """Deterministic fake embedder — hashes text into a fixed-dim float vector."""
    DIM = 16

    def embed(self, text: str) -> list[float]:
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return [int(h[i:i+2], 16) / 255.0 - 0.5 for i in range(0, self.DIM * 2, 2)]

    def embed_batch(self, texts):
        return [self.embed(t) for t in texts]

    @property
    def dim(self):
        return self.DIM


def _cosine(a, b):
    import math
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class StubVectorStore:
    """In-memory dict-based vector store. Avoids chromadb dependency in tests."""

    def __init__(self):
        self.books: dict[int, dict] = {}
        self.memories: dict[int, dict] = {}

    def add_book(self, *, book_id, embedding, text, metadata):
        self.books[book_id] = {"embedding": embedding, "text": text,
                               "metadata": dict(metadata)}

    def add_memory(self, *, memory_id, embedding, text, metadata):
        self.memories[memory_id] = {"embedding": embedding, "text": text,
                                    "metadata": dict(metadata)}

    def update_memory_metadata(self, memory_id, metadata):
        if memory_id in self.memories:
            self.memories[memory_id]["metadata"].update(metadata)

    def search_books(self, query_embedding, k=5, where=None):
        scored = [
            {
                "id": str(bid),
                "document": data["text"],
                "metadata": data["metadata"],
                "similarity": _cosine(query_embedding, data["embedding"]),
                "distance": 1 - _cosine(query_embedding, data["embedding"]),
            }
            for bid, data in self.books.items()
        ]
        scored.sort(key=lambda r: r["similarity"], reverse=True)
        return scored[:k]

    def search_memories(self, query_embedding, k=8, where=None):
        scored = [
            {
                "id": str(mid),
                "document": data["text"],
                "metadata": data["metadata"],
                "similarity": _cosine(query_embedding, data["embedding"]),
                "distance": 1 - _cosine(query_embedding, data["embedding"]),
            }
            for mid, data in self.memories.items()
        ]
        scored.sort(key=lambda r: r["similarity"], reverse=True)
        return scored[:k]

    def delete_memory(self, memory_id):
        self.memories.pop(memory_id, None)

    def delete_memories(self, ids):
        for i in ids:
            self.memories.pop(i, None)

    def delete_book(self, book_id):
        self.books.pop(book_id, None)


class StubConfig:
    def __init__(self, tmp_path: Path):
        self.main_provider = "stub"
        self.main_model = "stub"
        self.aux_provider = "stub"
        self.aux_model = "stub"
        self.session_id = "test-session"
        self.sqlite_path = tmp_path / "smoke.db"
        self.chroma_dir = tmp_path / "chroma"
        self.embedding_model = "stub"
        self.top_k_memories = 8
        self.top_k_books = 3
        self.recent_history_turns = 6
        self.importance_threshold = 0.7
        self.weight_similarity_mix = 0.5
        self.categories = ("TECH", "LIFE", "USER", "WORK", "MISC")


@pytest.fixture
def services(tmp_path):
    cfg = StubConfig(tmp_path)
    db = Database(cfg.sqlite_path)
    vs = StubVectorStore()
    emb = StubEmbedder()
    return AgentServices(db=db, vector_store=vs, embedder=emb, config=cfg)


def make_pipeline(services, *, main_reply: str, score_json: str, book_json: str):
    main_stub = StubLLM(main_reply)
    score_stub = StubLLM(score_json)
    book_stub = StubLLM(book_json)
    retr_stub = StubLLM("")  # retrievers are deterministic, LLM not used
    return Pipeline(
        services=services,
        main_agent=MainAgent(main_stub, services),
        book_retriever=BookRetriever(retr_stub, services),
        memory_retriever=MemoryRetriever(retr_stub, services),
        importance_scorer=ImportanceScorer(score_stub, services),
        book_creator=BookCreator(book_stub, services),
    )


def test_full_turn_writes_memories_and_creates_book(services):
    pipeline = make_pipeline(
        services,
        main_reply="你好,小明! 很高兴认识你。",
        score_json='{"importance_score": 0.85, "is_important": true, "reason": "用户告知姓名和职业,值得长期记忆"}',
        book_json=(
            '{"should_create": true, "category": "USER", '
            '"title": "用户信息:小明", '
            '"content": "小明是 Python 开发工程师。", '
            '"summary": "用户姓名小明,职业 Python 开发"}'
        ),
    )

    result = pipeline.run_turn("你好,我叫小明,我是 Python 开发工程师。")
    reply = "".join(result["reply_stream"])
    assert "小明" in reply

    post = pipeline.post_process(
        "你好,我叫小明,我是 Python 开发工程师。",
        reply,
    )

    # 2 memory rows
    total, important = services.db.count_memories()
    assert total == 2
    assert important == 2

    # Importance saved
    assert post["importance"]["is_important"] is True
    assert post["importance"]["importance_score"] == pytest.approx(0.85)

    # Book created with valid catalog
    assert post["book"]["should_create"] is True
    assert post["book"]["catalog_number"].startswith("B-USER-")

    # Book retrievable from DB
    book = services.db.get_book_by_catalog(post["book"]["catalog_number"])
    assert book is not None
    assert book.title == "用户信息:小明"


def test_chitchat_does_not_create_book(services):
    pipeline = make_pipeline(
        services,
        main_reply="你好呀。",
        score_json='{"importance_score": 0.1, "is_important": false, "reason": "纯问候"}',
        book_json='{"should_create": false}',
    )

    result = pipeline.run_turn("嗨")
    reply = "".join(result["reply_stream"])
    post = pipeline.post_process("嗨", reply)

    total, important = services.db.count_memories()
    assert total == 2
    assert important == 0
    assert post["importance"]["is_important"] is False
    assert post["book"]["should_create"] is False


def test_memory_retrieval_finds_prior_turn_via_time(services):
    pipeline = make_pipeline(
        services,
        main_reply="是的,你说过你叫小明。",
        score_json='{"importance_score": 0.5, "is_important": false, "reason": "回顾"}',
        book_json='{"should_create": false}',
    )

    # First turn — make sure data is present
    pipeline.post_process(
        "我叫小明,Python 工程师。",
        "你好小明,很高兴认识!",
    )

    # Second turn — query uses "刚才" to trigger time-window retrieval
    result = pipeline.run_turn("我刚才说我叫什么?")

    # MemoryRetriever should have returned at least 1 prior memory
    retrieved = result["retrieved_memories"]["memories"]
    assert len(retrieved) > 0
    # Time filter should be applied because of "刚才"
    assert result["retrieved_memories"]["time_filter_applied"] is True


def test_book_retriever_catalog_regex_path(services):
    # Insert a book directly
    bid, cn = services.db.insert_book(
        category="TECH", title="GIL 原理",
        content="Python GIL 是全局解释器锁...", summary="Python GIL 概念",
    )
    # Embed and add to vector store (so even semantic path would work)
    emb = services.embedder.embed("Python GIL 概念")
    services.vector_store.add_book(
        book_id=bid, embedding=emb, text="Python GIL 概念",
        metadata={"catalog_number": cn, "category": "TECH"},
    )

    pipeline = make_pipeline(
        services,
        main_reply="根据你提到的书...",
        score_json='{"importance_score": 0.0, "is_important": false, "reason": ""}',
        book_json='{"should_create": false}',
    )

    # Reference the book by catalog number
    result = pipeline.run_turn(f"请讲讲 {cn} 里的内容")
    books = result["retrieved_books"]["books"]
    assert len(books) == 1
    assert books[0]["catalog_number"] == cn
    assert result["retrieved_books"]["strategy"] == "catalog"


def test_importance_threshold_consistency(services):
    """A score above threshold but is_important=false from LLM should still be coerced to true."""
    pipeline = make_pipeline(
        services,
        main_reply="收到。",
        score_json='{"importance_score": 0.8, "is_important": false, "reason": "..."}',
        book_json='{"should_create": false}',
    )
    result = pipeline.run_turn("我下个月要结婚了!")

    # Collect streaming reply
    reply = "".join(result["reply_stream"])

    post = pipeline.post_process("我下个月要结婚了!", reply)
    # 0.8 >= 0.7 threshold → must coerce is_important=True
    assert post["importance"]["is_important"] is True
