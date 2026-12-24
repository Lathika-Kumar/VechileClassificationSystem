"""Database schema, constraints, indexes, and dual SQLite / PostgreSQL support."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS predictions (
    id TEXT PRIMARY KEY,
    original_filename TEXT NOT NULL,
    original_image_ref TEXT NOT NULL,
    gradcam_heatmap_ref TEXT,
    gradcam_overlay_ref TEXT,
    predicted_class TEXT NOT NULL CHECK (
        predicted_class IN ('ambulance', 'bike', 'bus', 'car', 'truck')
    ),
    confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    confidence_level TEXT NOT NULL CHECK (
        confidence_level IN ('high', 'medium', 'low')
    ),
    confidence_status TEXT NOT NULL,
    top_predictions_json TEXT NOT NULL,
    processing_time_ms REAL NOT NULL CHECK (processing_time_ms >= 0.0),
    model_architecture TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_predictions_created_at
    ON predictions (created_at DESC);

CREATE INDEX IF NOT EXISTS idx_predictions_predicted_class
    ON predictions (predicted_class);

CREATE INDEX IF NOT EXISTS idx_predictions_model_arch
    ON predictions (model_architecture);

CREATE INDEX IF NOT EXISTS idx_predictions_confidence_level
    ON predictions (confidence_level);
"""


def is_postgres_target(db_target: Path | str) -> bool:
    """Return True if db_target is a PostgreSQL connection URL."""
    return isinstance(db_target, str) and db_target.startswith(
        ("postgres://", "postgresql://")
    )


def normalize_postgres_url(url: str) -> str:
    """Normalize postgres:// scheme to postgresql:// for psycopg."""
    if url.startswith("postgres://"):
        return "postgresql://" + url[len("postgres://") :]
    return url


class _ConnectionAdapter:
    """Adapts '?' placeholders to '%s' when executing against PostgreSQL."""

    def __init__(self, conn: Any, is_pg: bool) -> None:
        self._conn = conn
        self._is_pg = is_pg

    def execute(self, sql: str, params: tuple | list = ()) -> Any:
        if self._is_pg:
            adapted_sql = sql.replace("?", "%s")
            return self._conn.execute(adapted_sql, params)
        return self._conn.execute(sql, params)

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()


def _connect_postgres(url: str) -> Any:
    import psycopg
    from psycopg.rows import dict_row

    return psycopg.connect(normalize_postgres_url(url), row_factory=dict_row)


def init_db(db_target: Path | str) -> None:
    """Create the predictions table and indexes in SQLite or PostgreSQL."""
    if is_postgres_target(db_target):
        conn = _connect_postgres(str(db_target))
        try:
            for stmt in (s.strip() for s in SCHEMA_SQL.split(";") if s.strip()):
                conn.execute(stmt)
            conn.commit()
        finally:
            conn.close()
        return

    path = Path(db_target)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()


@contextmanager
def get_connection(db_target: Path | str) -> Iterator[_ConnectionAdapter]:
    """Yield a unified SQLite or PostgreSQL connection with automatic commit/rollback."""
    if is_postgres_target(db_target):
        conn = _connect_postgres(str(db_target))
        adapter = _ConnectionAdapter(conn, is_pg=True)
        try:
            yield adapter
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        return

    conn = sqlite3.connect(Path(db_target))
    conn.row_factory = sqlite3.Row
    adapter = _ConnectionAdapter(conn, is_pg=False)
    try:
        yield adapter
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
