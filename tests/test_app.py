"""Tests for Flask application initialization, routing, and graceful degradation."""

from __future__ import annotations

from pathlib import Path

from app import create_app
from config import Config


def test_app_initializes_and_all_pages_return_200(client):
    for route in ("/dashboard", "/classify", "/history", "/analytics", "/about"):
        resp = client.get(route)
        assert resp.status_code == 200, f"{route} returned {resp.status_code}"


def test_root_redirects_to_dashboard(client):
    resp = client.get("/", follow_redirects=False)
    assert resp.status_code == 302
    assert "/dashboard" in resp.headers["Location"]


def test_health_endpoint_reports_model_status(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["status"] == "ok"
    assert payload["model_loaded"] is True
    assert payload["architecture"] == "resnet18"
    assert payload["classes"] == list(Config.EXPECTED_CLASSES)


def test_invalid_route_returns_404(client):
    resp = client.get("/nonexistent-page-xyz")
    assert resp.status_code == 404


def test_missing_optional_artifacts_handled_gracefully(tmp_path: Path):
    class NoArtifactsConfig(Config):
        TESTING = True
        DATABASE_PATH = tmp_path / "db.sqlite3"
        UPLOAD_FOLDER = tmp_path / "uploads"
        GRADCAM_DIR = tmp_path / "static" / "images" / "gradcam"
        ARTIFACTS_DIR = tmp_path / "missing_artifacts"

    app_no_art = create_app(NoArtifactsConfig)
    resp = app_no_art.test_client().get("/analytics")
    assert resp.status_code == 200
    assert b"Evaluation Artifacts Unavailable" in resp.data
