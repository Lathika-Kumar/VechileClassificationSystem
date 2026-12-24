"""Tests for prediction history search, filtering, pagination, CSV export, and deletion."""

from __future__ import annotations

from pathlib import Path

from services import (
    delete_prediction,
    export_predictions_csv,
    get_prediction_by_id,
    query_predictions,
    save_prediction,
)


def _seed_predictions(db_path: Path, count: int = 12) -> None:
    for i in range(1, count + 1):
        save_prediction(
            db_path=db_path,
            prediction_id=f"id_{i:02d}",
            original_filename=f"sample_{i:02d}.png",
            original_image_ref=f"images/gradcam/id_{i:02d}_original.png",
            predicted_class="car" if i % 2 == 0 else "truck",
            confidence=0.91 if i % 3 == 0 else 0.58,
            confidence_level="high" if i % 3 == 0 else "low",
            confidence_status="High" if i % 3 == 0 else "Low",
            top_predictions=[{"class": "car", "confidence": 0.91, "percent": 91.0}],
            processing_time_ms=35.0,
            model_architecture="efficientnet_b0" if i % 2 == 0 else "resnet18",
            created_at=f"2026-12-{10 + i:02d}T10:00:00Z",
        )


def test_search_filters_sorting_and_pagination(app, isolated_env):
    db = isolated_env.DATABASE_PATH
    _seed_predictions(db, 12)

    assert query_predictions(db, search="sample_04").total == 1
    assert query_predictions(db, vehicle_class="truck").total == 6
    assert query_predictions(db, architecture="efficientnet_b0").total == 6
    assert all(
        item["confidence_level"] == "high"
        for item in query_predictions(db, confidence_level="high").items
    )

    date_filtered = query_predictions(
        db, date_from="2026-12-13", date_to="2026-12-16", sort="oldest"
    )
    assert date_filtered.total == 4
    assert date_filtered.items[0]["id"] == "id_03"

    p1 = query_predictions(db, page=1, per_page=5)
    p3 = query_predictions(db, page=3, per_page=5)
    assert p1.total == 12 and p1.total_pages == 3 and len(p1.items) == 5
    assert len(p3.items) == 2


def test_csv_export_excludes_server_filesystem_paths(app, isolated_env):
    db = isolated_env.DATABASE_PATH
    _seed_predictions(db, 3)

    csv_text = export_predictions_csv(db, vehicle_class="car")
    assert "sample_02.png" in csv_text
    assert str(isolated_env.BASE_DIR) not in csv_text
    assert "D:\\" not in csv_text


def test_delete_removes_only_intended_record_and_managed_assets(app, isolated_env):
    db = isolated_env.DATABASE_PATH
    static_root = isolated_env.GRADCAM_DIR.parent.parent
    isolated_env.GRADCAM_DIR.mkdir(parents=True, exist_ok=True)

    img1 = isolated_env.GRADCAM_DIR / "keep_original.png"
    img2 = isolated_env.GRADCAM_DIR / "del_original.png"
    img1.write_bytes(b"1")
    img2.write_bytes(b"2")

    save_prediction(
        db, "keep_id", "keep.png", "images/gradcam/keep_original.png",
        "car", 0.9, "high", "High", [], 10.0, "resnet18"
    )
    save_prediction(
        db, "del_id", "del.png", "images/gradcam/del_original.png",
        "bus", 0.9, "high", "High", [], 10.0, "resnet18"
    )

    assert delete_prediction(db, "del_id", static_root) is True
    assert not img2.exists()
    assert img1.exists()
    assert get_prediction_by_id(db, "del_id") is None
    assert get_prediction_by_id(db, "keep_id") is not None
