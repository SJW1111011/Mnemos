"""Add is_archived + archived_at columns to memories table.

Idempotent: safe to run multiple times.

Run this BEFORE starting CLI/TUI on existing databases. Otherwise the
schema bootstrap will fail trying to create idx_memories_archived on
a column that doesn't exist yet.

Usage:
    python scripts/migrate_archive_schema.py
"""
import io
import os
import sqlite3
import sys
from pathlib import Path

# UTF-8 output on Windows
if sys.platform == "win32":
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parents[1]


def _resolve_db_path() -> Path:
    """Read SQLITE_PATH from .env without going through config.py.

    config.py would trigger Database(), which fails on the old schema.
    """
    # Load .env manually
    env_path = ROOT / ".env"
    db_path_str = "./data/memory.db"  # default
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            if k.strip() == "SQLITE_PATH":
                db_path_str = v.strip()
                break
    p = Path(db_path_str)
    if not p.is_absolute():
        p = ROOT / p
    return p


def main():
    print("=" * 60)
    print("  Schema 迁移：添加归档字段（Phase 2.8）")
    print("=" * 60)

    db_path = _resolve_db_path()
    if not db_path.exists():
        print(f"⚠️  数据库不存在：{db_path}")
        print("   首次启动 CLI/TUI 时会自动创建（已包含归档字段）")
        return

    print(f"数据库路径: {db_path}")
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    # Check existing columns
    cols = [row[1] for row in cur.execute("PRAGMA table_info(memories)").fetchall()]

    changes = 0
    if "is_archived" not in cols:
        cur.execute(
            "ALTER TABLE memories ADD COLUMN is_archived INTEGER NOT NULL DEFAULT 0"
        )
        print("✓ 已添加列: is_archived")
        changes += 1
    else:
        print("  is_archived 列已存在")

    if "archived_at" not in cols:
        cur.execute("ALTER TABLE memories ADD COLUMN archived_at TEXT")
        print("✓ 已添加列: archived_at")
        changes += 1
    else:
        print("  archived_at 列已存在")

    # Check index
    indices = [row[0] for row in cur.execute(
        "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='memories'"
    ).fetchall()]
    if "idx_memories_archived" not in indices:
        cur.execute("CREATE INDEX idx_memories_archived ON memories(is_archived)")
        print("✓ 已添加索引: idx_memories_archived")
        changes += 1
    else:
        print("  idx_memories_archived 索引已存在")

    conn.commit()
    conn.close()

    print()
    if changes == 0:
        print("✓ Schema 已是最新（无需迁移）")
    else:
        print(f"✅ 迁移完成，应用了 {changes} 处变更")
    print()
    print("现在可以使用归档功能:")
    print("  /archive --dry-run    预览候选")
    print("  /archive              执行归档")
    print("  /archived             查看归档区")
    print("  /unarchive <id>       恢复归档")


if __name__ == "__main__":
    main()
