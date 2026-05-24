CREATE TABLE IF NOT EXISTS books (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    catalog_number  TEXT    NOT NULL UNIQUE,
    category        TEXT    NOT NULL,
    title           TEXT    NOT NULL,
    content         TEXT    NOT NULL,
    summary         TEXT,
    source_turn_ids TEXT,
    created_at      TEXT    NOT NULL,
    updated_at      TEXT    NOT NULL,
    access_count    INTEGER NOT NULL DEFAULT 0,
    last_accessed   TEXT
);
CREATE INDEX IF NOT EXISTS idx_books_category ON books(category);
CREATE INDEX IF NOT EXISTS idx_books_catalog  ON books(catalog_number);

CREATE TABLE IF NOT EXISTS memories (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    role             TEXT    NOT NULL,
    content          TEXT    NOT NULL,
    turn_id          TEXT    NOT NULL,
    session_id       TEXT    NOT NULL,
    is_important     INTEGER NOT NULL DEFAULT 0,
    importance_score REAL    NOT NULL DEFAULT 0.0,
    created_at       TEXT    NOT NULL,
    last_accessed    TEXT,
    access_count     INTEGER NOT NULL DEFAULT 0,
    is_archived      INTEGER NOT NULL DEFAULT 0,
    archived_at      TEXT
);
CREATE INDEX IF NOT EXISTS idx_memories_turn      ON memories(turn_id);
CREATE INDEX IF NOT EXISTS idx_memories_session   ON memories(session_id);
CREATE INDEX IF NOT EXISTS idx_memories_important ON memories(is_important);
CREATE INDEX IF NOT EXISTS idx_memories_created   ON memories(created_at);
CREATE INDEX IF NOT EXISTS idx_memories_archived  ON memories(is_archived);

CREATE TABLE IF NOT EXISTS catalog_counters (
    category TEXT PRIMARY KEY,
    next_n   INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
