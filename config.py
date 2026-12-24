"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
import secrets
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_path(value: str | None, default: Path) -> Path:
    if not value:
        return default
    p = Path(value)
    return p if p.is_absolute() else BASE_DIR / p


class Config:
    """Base application configuration."""

    BASE_DIR: Path = BASE_DIR
    SECRET_KEY: str = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
    SECRET_KEY_FROM_ENV: bool = bool(os.environ.get("SECRET_KEY"))

    FLASK_ENV: str = os.environ.get("FLASK_ENV", "production")
    DEBUG: bool = _parse_bool(os.environ.get("FLASK_DEBUG"), default=False)
    PORT: int = int(os.environ.get("PORT") or os.environ.get("FLASK_PORT", "5000"))
    HOST: str = os.environ.get(
        "FLASK_HOST", "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1"
    )

    # Model & Dataset paths
    _DEFAULT_MODEL: Path = (
        BASE_DIR / "vehicle_classifier.pth"
        if (BASE_DIR / "vehicle_classifier.pth").exists()
        else BASE_DIR / "artifacts" / "checkpoints" / "efficientnet_b0_best.pth"
    )
    MODEL_PATH: Path = _resolve_path(
        os.environ.get("MODEL_PATH"), _DEFAULT_MODEL
    )
    DATASET_DIR: Path = _resolve_path(
        os.environ.get("DATASET_DIR"), BASE_DIR / "dataset"
    )
    UPLOAD_FOLDER: Path = _resolve_path(
        os.environ.get("UPLOAD_FOLDER"), BASE_DIR / "uploads"
    )
    GRADCAM_DIR: Path = _resolve_path(
        os.environ.get("GRADCAM_DIR"),
        BASE_DIR / "static" / "images" / "gradcam",
    )
    DATABASE_URL: str | None = os.environ.get("DATABASE_URL") or None
    DATABASE_PATH: Path = _resolve_path(
        os.environ.get("DATABASE_PATH"),
        BASE_DIR / "instance" / "predictions.db",
    )
    ARTIFACTS_DIR: Path = _resolve_path(
        os.environ.get("ARTIFACTS_DIR"),
        BASE_DIR / "artifacts",
    )
    LOG_LEVEL: str = os.environ.get("LOG_LEVEL", "INFO").upper()

    # Upload security & validation
    MAX_CONTENT_LENGTH: int = int(
        os.environ.get("MAX_UPLOAD_MB", "10")
    ) * 1024 * 1024
    ALLOWED_EXTENSIONS: frozenset[str] = frozenset({"jpg", "jpeg", "png"})

    # Classification & uncertainty thresholds
    EXPECTED_CLASSES: tuple[str, ...] = (
        "ambulance",
        "bike",
        "bus",
        "car",
        "truck",
    )
    HIGH_CONFIDENCE_THRESHOLD: float = float(
        os.environ.get("HIGH_CONFIDENCE_THRESHOLD", "0.85")
    )
    MEDIUM_CONFIDENCE_THRESHOLD: float = float(
        os.environ.get("MEDIUM_CONFIDENCE_THRESHOLD", "0.65")
    )
