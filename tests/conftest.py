"""Shared pytest fixtures using isolated temporary directories and SQLite databases."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from app import create_app
from config import Config
from models import load_model


@pytest.fixture()
def isolated_env(tmp_path: Path):
    """Provide an isolated Config subclass pointing to temp DB, uploads, and gradcam dirs."""
    db_path = tmp_path / "instance" / "test_predictions.db"
    upload_dir = tmp_path / "uploads"
    gradcam_dir = tmp_path / "static" / "images" / "gradcam"

    class TestConfig(Config):
        TESTING = True
        DATABASE_PATH = db_path
        UPLOAD_FOLDER = upload_dir
        GRADCAM_DIR = gradcam_dir
        MAX_CONTENT_LENGTH = 2 * 1024 * 1024  # 2 MB for upload limit tests

    return TestConfig


@pytest.fixture()
def app(isolated_env):
    """Create a Flask application instance with isolated storage."""
    return create_app(isolated_env)


@pytest.fixture()
def client(app):
    """Return a Flask test client."""
    return app.test_client()


@pytest.fixture(scope="session")
def sample_image_path() -> Path:
    """Return a real vehicle test image from dataset/test without modifying it."""
    test_dir = Config.DATASET_DIR / "test" / "ambulance"
    return next(p for p in sorted(test_dir.iterdir()) if p.is_file())


@pytest.fixture()
def synthetic_png(tmp_path: Path) -> Path:
    """Create a small valid RGB PNG image in tmp_path."""
    img_path = tmp_path / "synthetic_vehicle.png"
    Image.new("RGB", (120, 90), color=(40, 120, 200)).save(img_path, format="PNG")
    return img_path


@pytest.fixture(scope="session")
def loaded_baseline_model():
    """Load the original vehicle_classifier.pth once for session-level unit tests."""
    return load_model(
        Config.MODEL_PATH,
        expected_classes=Config.EXPECTED_CLASSES,
    )
