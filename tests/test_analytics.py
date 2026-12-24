"""Tests for dashboard SQLite statistics and Phase 3 model analytics."""

from __future__ import annotations

from pathlib import Path

from config import Config
from services import get_dashboard_stats, get_model_analytics, save_prediction


def test_dashboard_stats_empty_and_populated(app, isolated_env):
    db = isolated_env.DATABASE_PATH
    empty_stats = get_dashboard_stats(db)
    assert empty_stats["total_predictions"] == 0
    assert empty_stats["most_frequent_class"] is None

    save_prediction(
        db, "d1", "a.png", "images/gradcam/a.png",
        "bus", 0.9, "high", "High", [], 20.0, "resnet18"
    )
    save_prediction(
        db, "d2", "b.png", "images/gradcam/b.png",
        "bus", 0.7, "medium", "Medium", [], 30.0, "efficientnet_b0"
    )
    stats = get_dashboard_stats(db)
    assert stats["total_predictions"] == 2
    assert stats["class_counts"]["bus"] == 2
    assert stats["most_frequent_class"] == "bus"
    assert stats["avg_confidence_percent"] == 80.0
    assert stats["avg_processing_time_ms"] == 25.0


def test_model_analytics_reads_real_artifacts_and_preserves_na(client):
    analytics = get_model_analytics(Config.ARTIFACTS_DIR)
    assert analytics["available"] is True
    for b in analytics["baseline_models"]:
        assert b["best_val_acc"] is None
        assert b["best_val_acc_display"] == "N/A"

    resp = client.get("/analytics")
    assert resp.status_code == 200
    assert b"N/A" in resp.data


def test_artifact_serving_rejects_non_png_and_traversal(client):
    assert client.get("/artifacts/confusion_matrix_efficientnet_b0.png").status_code == 200
    assert client.get("/artifacts/eval_efficientnet_b0.json").status_code == 404
    assert client.get("/artifacts/../config.py").status_code == 404
    assert client.get("/artifacts/..%2Fvehicle_classifier.pth").status_code == 404


def test_missing_artifacts_directory_returns_unavailable(tmp_path: Path):
    res = get_model_analytics(tmp_path / "does_not_exist")
    assert res["available"] is False
