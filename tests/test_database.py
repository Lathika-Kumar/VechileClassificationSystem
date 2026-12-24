"""Tests for SQLite database initialization, constraints, and persistence."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from app import create_app
from database import init_db
from database.models import (
    _ConnectionAdapter,
    is_postgres_target,
    normalize_postgres_url,
)
from services import query_predictions, save_prediction


def test_database_initializes_table_and_indexes(tmp_path: Path):
    db_path = tmp_path / "init_test.db"
    init_db(db_path)
    assert db_path.is_file()

    with sqlite3.connect(db_path) as conn:
        indexes = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='predictions'"
            ).fetchall()
        }
    conn.close()

    assert {
        "idx_predictions_created_at",
        "idx_predictions_predicted_class",
        "idx_predictions_model_arch",
        "idx_predictions_confidence_level",
    }.issubset(indexes)


def test_database_rejects_invalid_class_constraint(tmp_path: Path):
    db_path = tmp_path / "constraint.db"
    init_db(db_path)
    with pytest.raises(sqlite3.IntegrityError):
        save_prediction(
            db_path=db_path,
            prediction_id="bad_cls",
            original_filename="x.png",
            original_image_ref="images/gradcam/x.png",
            predicted_class="airplane",
            confidence=0.9,
            confidence_level="high",
            confidence_status="High",
            top_predictions=[],
            processing_time_ms=10.0,
            model_architecture="resnet18",
        )


def test_database_persists_across_app_restart(isolated_env, synthetic_png: Path):
    app1 = create_app(isolated_env)
    with open(synthetic_png, "rb") as f:
        resp = app1.test_client().post(
            "/classify",
            data={"file": (f, "restart_test.png")},
            content_type="multipart/form-data",
        )
    assert resp.status_code == 200

    app2 = create_app(isolated_env)
    res = query_predictions(isolated_env.DATABASE_PATH)
    assert res.total == 1
    assert res.items[0]["original_filename"] == "restart_test.png"
    assert app2.test_client().get("/history").status_code == 200


def test_postgres_url_detection_and_sql_placeholder_adapter():
    assert is_postgres_target("postgres://user:pw@host/db") is True
    assert is_postgres_target("postgresql://user:pw@host/db") is True
    assert is_postgres_target(Path("instance/predictions.db")) is False
    assert (
        normalize_postgres_url("postgres://user:pw@host/db")
        == "postgresql://user:pw@host/db"
    )

    recorded = []

    class DummyConn:
        def execute(self, sql, params):
            recorded.append((sql, params))
            return None

    adapter = _ConnectionAdapter(DummyConn(), is_pg=True)
    adapter.execute("SELECT * FROM predictions WHERE id = ?", ("abc",))
    assert recorded[0][0] == "SELECT * FROM predictions WHERE id = %s"
    assert recorded[0][1] == ("abc",)
