"""SQLite database schema, constraints, indexes, and connection management."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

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


def init_db(db_path: Path | str) -> None:
    """Create the SQLite database file, predictions table, and indexes if missing."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()


@contextmanager
def get_connection(db_path: Path | str) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with Row factory and automatic close."""
    conn = sqlite3.connect(Path(db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
