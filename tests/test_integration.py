"""End-to-end integration tests for Classification, History, Dashboard, and Analytics workflows."""

from __future__ import annotations

import re
from pathlib import Path

from services import query_predictions


def test_workflow_1_classification_and_gradcam(client, sample_image_path, isolated_env):
    with open(sample_image_path, "rb") as f:
        resp = client.post(
            "/classify",
            data={"file": (f, "workflow_amb.png")},
            content_type="multipart/form-data",
        )
    assert resp.status_code == 200
    html = resp.data.decode("utf-8")
    assert "Classification Result" in html
    assert "Top-3 Class Probabilities" in html
    assert "Grad-CAM Visual Explanation" in html

    m = re.search(r"/static/images/gradcam/[a-zA-Z0-9_]+_overlay\.png", html)
    assert m is not None
    assert query_predictions(isolated_env.DATABASE_PATH).total == 1


def test_workflow_2_history_search_filter_detail_csv_delete(client, synthetic_png: Path, isolated_env):
    with open(synthetic_png, "rb") as f:
        assert client.post(
            "/classify",
            data={"file": (f, "hist_flow.png")},
            content_type="multipart/form-data",
        ).status_code == 200

    rec = query_predictions(isolated_env.DATABASE_PATH).items[0]
    pred_id = rec["id"]

    assert client.get(f"/history?search=hist_flow&vehicle_class={rec['predicted_class']}").status_code == 200
    detail_resp = client.get(f"/history/{pred_id}")
    assert detail_resp.status_code == 200
    assert b"hist_flow.png" in detail_resp.data

    csv_resp = client.get("/history/export")
    assert csv_resp.status_code == 200
    assert b"hist_flow.png" in csv_resp.data

    del_resp = client.post(f"/history/{pred_id}/delete", follow_redirects=True)
    assert del_resp.status_code == 200
    assert query_predictions(isolated_env.DATABASE_PATH).total == 0


def test_workflow_3_dashboard_reflects_sqlite_records(client, sample_image_path):
    assert b"No Predictions Recorded Yet" in client.get("/dashboard").data

    with open(sample_image_path, "rb") as f:
        client.post(
            "/classify",
            data={"file": (f, "dash_vehicle.png")},
            content_type="multipart/form-data",
        )

    dash_html = client.get("/dashboard").data.decode("utf-8")
    assert "dash_vehicle.png" in dash_html
    assert "Vehicle Category Distribution" in dash_html


def test_workflow_4_analytics_displays_phase3_artifacts(client):
    resp = client.get("/analytics")
    assert resp.status_code == 200
    html = resp.data.decode("utf-8")
    assert "efficientnet_b0" in html
    assert "resnet18" in html
    assert "baseline_resnet18" in html
    assert "Per-Class Performance" in html
