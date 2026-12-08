"""SQLite database initialization and connection management."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from config import DB_PATH

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id TEXT NOT NULL UNIQUE,
    file_name TEXT NOT NULL,
    file_type TEXT NOT NULL CHECK (file_type IN ('audio', 'video', 'audiovideo')),
    file_size_bytes INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    timestamp_utc TEXT NOT NULL,
    models_used TEXT NOT NULL,
    result_category TEXT NOT NULL,
    summary TEXT NOT NULL,
    result_payload_json TEXT NOT NULL,
    retained_media_path TEXT
);

CREATE INDEX IF NOT EXISTS idx_analyses_timestamp ON analyses(timestamp_utc DESC);
CREATE INDEX IF NOT EXISTS idx_analyses_type ON analyses(file_type);
CREATE INDEX IF NOT EXISTS idx_analyses_result ON analyses(result_category);
"""


def init_db(db_path: Path | str = DB_PATH) -> Path:
    """Create the SQLite database file and schema if they do not exist."""
    resolved = Path(db_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(resolved)) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    return resolved


@contextmanager
def get_connection(db_path: Path | str = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Provide a transactional SQLite connection with row dictionary access."""
    resolved = init_db(db_path)
    conn = sqlite3.connect(str(resolved))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
