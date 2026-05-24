"""SQLite persistence layer for books, memories, catalog counters."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


SCHEMA_FILE = Path(__file__).parent / "schema.sql"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    return datetime.fromisoformat(ts)


@dataclass
class Memory:
    id: int
    role: str
    content: str
    turn_id: str
    session_id: str
    is_important: bool
    importance_score: float
    created_at: datetime
    last_accessed: datetime | None
    access_count: int
    is_archived: bool = False
    archived_at: datetime | None = None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "Memory":
        # Backward-compat: pre-Phase-2.8 rows may not have these columns
        keys = row.keys() if hasattr(row, "keys") else []
        return cls(
            id=row["id"],
            role=row["role"],
            content=row["content"],
            turn_id=row["turn_id"],
            session_id=row["session_id"],
            is_important=bool(row["is_important"]),
            importance_score=row["importance_score"],
            created_at=parse_iso(row["created_at"]),
            last_accessed=parse_iso(row["last_accessed"]),
            access_count=row["access_count"],
            is_archived=bool(row["is_archived"]) if "is_archived" in keys else False,
            archived_at=parse_iso(row["archived_at"]) if "archived_at" in keys else None,
        )


@dataclass
class Book:
    id: int
    catalog_number: str
    category: str
    title: str
    content: str
    summary: str | None
    source_turn_ids: list[str]
    created_at: datetime
    updated_at: datetime
    access_count: int
    last_accessed: datetime | None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "Book":
        return cls(
            id=row["id"],
            catalog_number=row["catalog_number"],
            category=row["category"],
            title=row["title"],
            content=row["content"],
            summary=row["summary"],
            source_turn_ids=json.loads(row["source_turn_ids"]) if row["source_turn_ids"] else [],
            created_at=parse_iso(row["created_at"]),
            updated_at=parse_iso(row["updated_at"]),
            access_count=row["access_count"],
            last_accessed=parse_iso(row["last_accessed"]),
        )


class Database:
    """Thin SQLite wrapper. Single connection per process (CLI is single-threaded)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")
        self._init_schema()

    def _init_schema(self) -> None:
        schema_sql = SCHEMA_FILE.read_text(encoding="utf-8")
        self.conn.executescript(schema_sql)

    def close(self) -> None:
        self.conn.close()

    # ------------------------------ memories ------------------------------

    def insert_memory(
        self,
        *,
        role: str,
        content: str,
        turn_id: str,
        session_id: str,
        importance_score: float = 0.0,
        is_important: bool = False,
        created_at: str | None = None,
    ) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO memories (role, content, turn_id, session_id,
                                  is_important, importance_score, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (role, content, turn_id, session_id,
             1 if is_important else 0, importance_score, created_at or utc_now_iso()),
        )
        return cur.lastrowid

    def get_memory(self, memory_id: int) -> Memory | None:
        row = self.conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return Memory.from_row(row) if row else None

    def get_memories_by_ids(self, ids: Iterable[int]) -> list[Memory]:
        ids = list(ids)
        if not ids:
            return []
        placeholders = ",".join("?" * len(ids))
        rows = self.conn.execute(
            f"SELECT * FROM memories WHERE id IN ({placeholders})", ids
        ).fetchall()
        return [Memory.from_row(r) for r in rows]

    def get_memories_in_range(
        self, start_iso: str, end_iso: str, important_only: bool = False, limit: int = 100,
        include_archived: bool = False
    ) -> list[Memory]:
        archived_clause = "" if include_archived else "AND is_archived = 0"
        sql = """
            SELECT * FROM memories
            WHERE created_at BETWEEN ? AND ?
            {imp}
            {arch}
            ORDER BY created_at DESC
            LIMIT ?
        """.format(
            imp="AND is_important = 1" if important_only else "",
            arch=archived_clause,
        )
        rows = self.conn.execute(sql, (start_iso, end_iso, limit)).fetchall()
        return [Memory.from_row(r) for r in rows]

    def get_recent_memories(self, session_id: str, n_turns: int) -> list[Memory]:
        """Get last N turns (2N rows: user+assistant) for context. Excludes archived."""
        rows = self.conn.execute(
            """
            SELECT * FROM memories
            WHERE session_id = ? AND is_archived = 0
            ORDER BY id DESC
            LIMIT ?
            """,
            (session_id, n_turns * 2),
        ).fetchall()
        return list(reversed([Memory.from_row(r) for r in rows]))

    def get_important_memories(self, limit: int = 100, include_archived: bool = False) -> list[Memory]:
        archived_clause = "" if include_archived else "AND is_archived = 0"
        sql = f"SELECT * FROM memories WHERE is_important = 1 {archived_clause} ORDER BY created_at DESC LIMIT ?"
        rows = self.conn.execute(sql, (limit,)).fetchall()
        return [Memory.from_row(r) for r in rows]

    def mark_memory_important(self, memory_id: int, score: float = 0.85) -> None:
        self.conn.execute(
            "UPDATE memories SET is_important = 1, importance_score = MAX(importance_score, ?) WHERE id = ?",
            (score, memory_id),
        )

    def update_memory_score(self, memory_id: int, score: float, is_important: bool) -> None:
        self.conn.execute(
            "UPDATE memories SET importance_score = ?, is_important = ? WHERE id = ?",
            (score, 1 if is_important else 0, memory_id),
        )

    def touch_memory_access(self, memory_id: int) -> None:
        self.conn.execute(
            "UPDATE memories SET access_count = access_count + 1, last_accessed = ? WHERE id = ?",
            (utc_now_iso(), memory_id),
        )

    def forget_memory(self, memory_id: int) -> int:
        cur = self.conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        return cur.rowcount

    def forget_turn(self, turn_id: str) -> list[int]:
        rows = self.conn.execute(
            "SELECT id FROM memories WHERE turn_id = ?", (turn_id,)
        ).fetchall()
        ids = [r["id"] for r in rows]
        if ids:
            placeholders = ",".join("?" * len(ids))
            self.conn.execute(f"DELETE FROM memories WHERE id IN ({placeholders})", ids)
        return ids

    def get_last_turn_id(self, session_id: str) -> str | None:
        row = self.conn.execute(
            "SELECT turn_id FROM memories WHERE session_id = ? ORDER BY id DESC LIMIT 1",
            (session_id,),
        ).fetchone()
        return row["turn_id"] if row else None

    def count_memories(self) -> tuple[int, int]:
        """Count active (non-archived) memories: (total, important)."""
        total = self.conn.execute(
            "SELECT COUNT(*) AS c FROM memories WHERE is_archived = 0"
        ).fetchone()["c"]
        important = self.conn.execute(
            "SELECT COUNT(*) AS c FROM memories WHERE is_important = 1 AND is_archived = 0"
        ).fetchone()["c"]
        return total, important

    def count_archived_memories(self) -> int:
        """Count archived memories."""
        return self.conn.execute(
            "SELECT COUNT(*) AS c FROM memories WHERE is_archived = 1"
        ).fetchone()["c"]

    # ------------------------------ archive ------------------------------

    def archive_memory(self, memory_id: int) -> None:
        """Mark a memory as archived (excludes from default queries)."""
        self.conn.execute(
            "UPDATE memories SET is_archived = 1, archived_at = ? WHERE id = ?",
            (utc_now_iso(), memory_id),
        )

    def unarchive_memory(self, memory_id: int) -> None:
        """Restore an archived memory back to active pool."""
        self.conn.execute(
            "UPDATE memories SET is_archived = 0, archived_at = NULL WHERE id = ?",
            (memory_id,),
        )

    def get_archived_memories(self, limit: int = 100) -> list[Memory]:
        """List archived memories, most recently archived first."""
        rows = self.conn.execute(
            "SELECT * FROM memories WHERE is_archived = 1 "
            "ORDER BY archived_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [Memory.from_row(r) for r in rows]

    def get_archive_candidates(
        self,
        weight_threshold: float,
        min_age_days: float,
        protect_important: bool = True,
        now: datetime | None = None,
    ) -> list[Memory]:
        """Return memories meeting archive criteria (low weight + old enough).

        Filtering happens in Python (not SQL) since weight is computed dynamically.
        """
        from src.memory.decay import compute_weight

        if now is None:
            now = datetime.now(timezone.utc)

        rows = self.conn.execute(
            "SELECT * FROM memories WHERE is_archived = 0"
        ).fetchall()

        candidates = []
        for r in rows:
            m = Memory.from_row(r)
            if protect_important and m.is_important:
                continue
            weight = compute_weight(
                created_at=m.created_at,
                last_accessed=m.last_accessed,
                importance_score=m.importance_score,
                is_important=m.is_important,
                access_count=m.access_count,
                now=now,
            )
            if weight >= weight_threshold:
                continue
            age_ref = m.last_accessed or m.created_at
            age_days = (now - age_ref).total_seconds() / 86400.0
            if age_days < min_age_days:
                continue
            candidates.append(m)
        return candidates

    # ------------------------------ books ------------------------------

    def insert_book(
        self,
        *,
        category: str,
        title: str,
        content: str,
        summary: str | None,
        source_turn_ids: list[str] | None = None,
    ) -> tuple[int, str]:
        """Allocate catalog number and insert. Returns (id, catalog_number)."""
        now = utc_now_iso()
        catalog_number = self._allocate_catalog_number(category)
        cur = self.conn.execute(
            """
            INSERT INTO books (catalog_number, category, title, content, summary,
                               source_turn_ids, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (catalog_number, category, title, content, summary,
             json.dumps(source_turn_ids or []), now, now),
        )
        return cur.lastrowid, catalog_number

    def _allocate_catalog_number(self, category: str) -> str:
        category = category.upper()
        # Atomic insert-or-bump
        self.conn.execute(
            "INSERT INTO catalog_counters (category, next_n) VALUES (?, 1) "
            "ON CONFLICT(category) DO NOTHING",
            (category,),
        )
        row = self.conn.execute(
            "SELECT next_n FROM catalog_counters WHERE category = ?", (category,)
        ).fetchone()
        n = row["next_n"]
        self.conn.execute(
            "UPDATE catalog_counters SET next_n = next_n + 1 WHERE category = ?",
            (category,),
        )
        return f"B-{category}-{n:04d}"

    def get_book_by_catalog(self, catalog_number: str) -> Book | None:
        row = self.conn.execute(
            "SELECT * FROM books WHERE catalog_number = ?", (catalog_number,)
        ).fetchone()
        return Book.from_row(row) if row else None

    def get_books_by_ids(self, ids: Iterable[int]) -> list[Book]:
        ids = list(ids)
        if not ids:
            return []
        placeholders = ",".join("?" * len(ids))
        rows = self.conn.execute(
            f"SELECT * FROM books WHERE id IN ({placeholders})", ids
        ).fetchall()
        return [Book.from_row(r) for r in rows]

    def list_books(self, category: str | None = None, limit: int = 200) -> list[Book]:
        if category:
            rows = self.conn.execute(
                "SELECT * FROM books WHERE category = ? ORDER BY catalog_number LIMIT ?",
                (category.upper(), limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM books ORDER BY catalog_number LIMIT ?", (limit,)
            ).fetchall()
        return [Book.from_row(r) for r in rows]

    def touch_book_access(self, book_id: int) -> None:
        self.conn.execute(
            "UPDATE books SET access_count = access_count + 1, last_accessed = ? WHERE id = ?",
            (utc_now_iso(), book_id),
        )

    def delete_book(self, book_id: int) -> int:
        cur = self.conn.execute("DELETE FROM books WHERE id = ?", (book_id,))
        return cur.rowcount

    def count_books_by_category(self) -> dict[str, int]:
        rows = self.conn.execute(
            "SELECT category, COUNT(*) AS c FROM books GROUP BY category"
        ).fetchall()
        return {r["category"]: r["c"] for r in rows}

    # ------------------------------ settings ------------------------------

    def get_setting(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def set_setting(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    def db_size_bytes(self) -> int:
        try:
            return self.path.stat().st_size
        except FileNotFoundError:
            return 0

    # ----------------------- category management -----------------------

    def get_categories(self) -> list[str]:
        """Get all approved categories."""
        row = self.conn.execute(
            "SELECT value FROM settings WHERE key = 'categories'"
        ).fetchone()

        if not row:
            # Initialize with defaults
            default = ["TECH", "LIFE", "USER", "WORK", "MISC"]
            self.conn.execute(
                "INSERT INTO settings (key, value) VALUES ('categories', ?)",
                (json.dumps(default),)
            )
            self.conn.commit()
            return default

        return json.loads(row[0])

    def add_category(self, name: str) -> bool:
        """Add a new category. Returns False if already exists."""
        categories = self.get_categories()
        name = name.upper().strip()

        if name in categories:
            return False

        categories.append(name)
        self.conn.execute(
            "UPDATE settings SET value = ? WHERE key = 'categories'",
            (json.dumps(categories),)
        )
        self.conn.commit()

        # Initialize counter for new category
        self.conn.execute(
            "INSERT OR IGNORE INTO catalog_counters (category, next_n) VALUES (?, 1)",
            (name,)
        )
        self.conn.commit()

        return True

    def get_pending_categories(self) -> dict[str, dict]:
        """Get pending category proposals."""
        row = self.conn.execute(
            "SELECT value FROM settings WHERE key = 'pending_categories'"
        ).fetchone()

        if not row:
            return {}

        return json.loads(row[0])

    def propose_category(self, name: str, reason: str) -> None:
        """Propose a new category for user approval."""
        pending = self.get_pending_categories()
        name = name.upper().strip()

        if name in self.get_categories():
            return  # Already approved

        if name in pending:
            return  # Already proposed

        pending[name] = {
            "proposed_at": utc_now_iso(),
            "reason": reason
        }

        self.conn.execute(
            "INSERT OR REPLACE INTO settings (key, value) VALUES ('pending_categories', ?)",
            (json.dumps(pending),)
        )
        self.conn.commit()

    def approve_category(self, name: str) -> bool:
        """Approve a pending category."""
        pending = self.get_pending_categories()
        name = name.upper().strip()

        if name not in pending:
            return False

        # Add to approved categories
        self.add_category(name)

        # Remove from pending
        del pending[name]
        self.conn.execute(
            "UPDATE settings SET value = ? WHERE key = 'pending_categories'",
            (json.dumps(pending),)
        )
        self.conn.commit()
        return True
