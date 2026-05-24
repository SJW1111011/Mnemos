"""Migrate to a new embedding model by rebuilding Chroma index from SQLite.

Usage:
    python scripts/migrate_embeddings.py

This script:
1. Confirms with user before proceeding
2. Deletes old Chroma data (data/chroma/)
3. Rebuilds index from SQLite using the new embedding model in .env
4. Preserves all SQLite data (source of truth)
"""
import sys
import io
from pathlib import Path

# Ensure UTF-8 output on Windows
if sys.platform == "win32":
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import CONFIG
from src.storage.db import Database
from src.storage.embeddings import Embedder
from src.storage.vector_store import VectorStore


def main():
    print("=" * 60)
    print("  Embedding 模型迁移工具")
    print("=" * 60)
    print()
    print(f"当前配置:")
    print(f"  Embedding 模型: {CONFIG.embedding_model}")
    print(f"  SQLite 路径:    {CONFIG.sqlite_path}")
    print(f"  Chroma 目录:    {CONFIG.chroma_dir}")
    print()

    # Confirm
    print("⚠️  此操作将:")
    print("  1. 删除旧的 Chroma 向量索引")
    print("  2. 使用新模型重建索引（从 SQLite 读取数据）")
    print("  3. SQLite 数据不受影响（source of truth）")
    print()
    resp = input("确认继续？(yes/no): ").strip().lower()
    if resp != "yes":
        print("已取消。")
        return

    print()
    print("开始迁移...")
    print()

    # Delete old Chroma data
    import shutil
    if CONFIG.chroma_dir.exists():
        shutil.rmtree(CONFIG.chroma_dir)
        print(f"✓ 已删除旧索引: {CONFIG.chroma_dir}")
    else:
        print(f"  (Chroma 目录不存在，跳过删除)")

    # Initialize new components
    db = Database(CONFIG.sqlite_path)
    vs = VectorStore(CONFIG.chroma_dir)
    emb = Embedder(CONFIG.embedding_model)

    print(f"✓ 新模型加载完成")
    print(f"  模型: {CONFIG.embedding_model}")
    print(f"  维度: {emb.dim}")
    print()

    # Rebuild memories
    print("重建 memories 索引...")
    conn = db.conn
    rows = conn.execute(
        "SELECT id, content, role, is_important, created_at FROM memories"
    ).fetchall()
    print(f"  找到 {len(rows)} 条回忆")

    if rows:
        for i, row in enumerate(rows):
            mid, content, role, is_important, created_at = row
            vec = emb.embed(content)
            vs.add_memory(
                memory_id=mid,
                embedding=vec,
                text=content,
                metadata={
                    "role": role,
                    "is_important": bool(is_important),
                    "created_at": created_at,
                },
            )
            if (i + 1) % 10 == 0 or (i + 1) == len(rows):
                print(f"  进度: {i+1}/{len(rows)}")

        print(f"✓ 完成 {len(rows)} 条回忆")
    else:
        print(f"  (无回忆数据)")

    print()

    # Rebuild books
    print("重建 books 索引...")
    rows = conn.execute(
        "SELECT id, catalog_number, category, title, content, summary, created_at "
        "FROM books"
    ).fetchall()
    print(f"  找到 {len(rows)} 本书")

    if rows:
        for i, row in enumerate(rows):
            bid, catalog, category, title, content, summary, created_at = row
            # Embed summary if available, else title + content preview
            embed_text = summary if summary else f"{title}\n{content[:2000]}"
            vec = emb.embed(embed_text)
            vs.add_book(
                book_id=bid,
                embedding=vec,
                text=embed_text,
                metadata={
                    "catalog_number": catalog,
                    "category": category,
                    "created_at": created_at,
                },
            )
            if (i + 1) % 5 == 0 or (i + 1) == len(rows):
                print(f"  进度: {i+1}/{len(rows)}")

        print(f"✓ 完成 {len(rows)} 本书")
    else:
        print(f"  (无书籍数据)")

    db.close()

    print()
    print("=" * 60)
    print("✅ 迁移完成！")
    print("=" * 60)
    print(f"新模型: {CONFIG.embedding_model} ({emb.dim} 维)")
    print()
    print("现在可以启动 CLI/TUI 验证:")
    print("  python main.py")
    print("  python tui.py")


if __name__ == "__main__":
    main()
