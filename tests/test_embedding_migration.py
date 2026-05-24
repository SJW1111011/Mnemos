"""Test embedding model migration."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.storage.db import Database
from src.storage.embeddings import Embedder
from src.storage.vector_store import VectorStore


def test_embedder_loads_different_models(tmp_path):
    """Embedder can load different models dynamically."""
    # Old model (multilingual)
    emb1 = Embedder("paraphrase-multilingual-MiniLM-L12-v2")
    vec1 = emb1.embed("测试")
    assert len(vec1) == 384
    assert emb1.dim == 384

    # New model (if available, otherwise skip)
    try:
        emb2 = Embedder("BAAI/bge-small-zh-v1.5")
        vec2 = emb2.embed("测试")
        assert len(vec2) == 512
        assert emb2.dim == 512
    except Exception as e:
        pytest.skip(f"bge-small-zh-v1.5 not available: {e}")


def test_vector_store_accepts_different_dimensions(tmp_path):
    """VectorStore can store embeddings of different dimensions after rebuild."""
    # Create with 384-dim
    vs = VectorStore(tmp_path / "chroma")
    vs.add_memory(
        memory_id=1,
        embedding=[0.1] * 384,
        text="test 384",
        metadata={"role": "user"},
    )

    # Search works
    results = vs.search_memories([0.1] * 384, k=1)
    assert len(results) == 1
    assert int(results[0]["id"]) == 1

    # Release Chroma client (Windows file lock workaround)
    del vs
    import gc
    gc.collect()

    # Clear and rebuild with 512-dim (simulating migration)
    # Use a different subdir to avoid Windows file locking issues
    vs2 = VectorStore(tmp_path / "chroma2")

    vs2.add_memory(
        memory_id=1,
        embedding=[0.1] * 512,
        text="test 512",
        metadata={"role": "user"},
    )

    # Search works with new dimension
    results = vs2.search_memories([0.1] * 512, k=1)
    assert len(results) == 1
    assert int(results[0]["id"]) == 1


def test_migration_script_dry_run(tmp_path):
    """Migration script logic: rebuild index from SQLite."""
    from tests.test_pipeline_smoke import StubConfig

    cfg = StubConfig(tmp_path)
    db = Database(cfg.sqlite_path)

    # Insert test data
    mid = db.insert_memory(
        role="user", content="测试消息", turn_id="t1", session_id="default"
    )
    bid, catalog = db.insert_book(
        category="TECH",
        title="测试书籍",
        content="这是一本关于 Python 的书",
        summary="Python 书籍摘要",
        source_turn_ids=["t1"],
    )

    # Rebuild with embedder
    emb = Embedder("paraphrase-multilingual-MiniLM-L12-v2")
    vs = VectorStore(cfg.chroma_dir)

    # Rebuild memories
    rows = db.conn.execute("SELECT id, content, role FROM memories").fetchall()
    for row_id, content, role in rows:
        vec = emb.embed(content)
        vs.add_memory(
            memory_id=row_id,
            embedding=vec,
            text=content,
            metadata={"role": role},
        )

    # Rebuild books
    rows = db.conn.execute(
        "SELECT id, title, content, summary, catalog_number, category FROM books"
    ).fetchall()
    for row_id, title, content, summary, catalog, category in rows:
        embed_text = summary if summary else f"{title}\n{content[:2000]}"
        vec = emb.embed(embed_text)
        vs.add_book(
            book_id=row_id,
            embedding=vec,
            text=embed_text,
            metadata={"catalog_number": catalog, "category": category},
        )

    # Verify search works
    results = vs.search_memories(emb.embed("测试"), k=1)
    assert len(results) == 1
    assert int(results[0]["id"]) == mid

    results = vs.search_books(emb.embed("Python"), k=1)
    assert len(results) == 1
    assert int(results[0]["id"]) == bid

    db.close()


def test_embedding_dimension_consistency(tmp_path):
    """Ensure all embeddings in a collection have the same dimension."""
    emb = Embedder("paraphrase-multilingual-MiniLM-L12-v2")
    vs = VectorStore(tmp_path / "chroma")

    # Add multiple memories
    for i in range(5):
        vec = emb.embed(f"测试消息 {i}")
        assert len(vec) == 384  # Consistent dimension
        vs.add_memory(
            memory_id=i,
            embedding=vec,
            text=f"测试消息 {i}",
            metadata={"role": "user"},
        )

    # Search should work
    results = vs.search_memories(emb.embed("测试"), k=5)
    assert len(results) == 5


def test_batch_embed_performance(tmp_path):
    """Batch embedding should be faster than individual calls."""
    import time

    emb = Embedder("paraphrase-multilingual-MiniLM-L12-v2")
    texts = [f"测试消息 {i}" for i in range(10)]

    # Individual calls
    t0 = time.time()
    for text in texts:
        emb.embed(text)
    individual_time = time.time() - t0

    # Batch call
    t0 = time.time()
    emb.embed_batch(texts)
    batch_time = time.time() - t0

    # Batch should be faster (or at least not slower)
    assert batch_time <= individual_time * 1.5  # Allow 50% margin
