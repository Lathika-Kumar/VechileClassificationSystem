"""Orchestrates upload validation, model inference, Grad-CAM, and SQLite persistence."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from models import (
    GradCAMError,
    LoadedModel,
    VehicleClassifier,
    generate_gradcam,
)
from models.classifier import PredictionResult
from services.history_service import save_prediction

logger = logging.getLogger(__name__)


class UploadValidationError(ValueError):
    """Raised when an uploaded file fails extension or image integrity checks."""


@dataclass(frozen=True)
class PipelineResult:
    """Complete output of a validated prediction + Grad-CAM + DB persistence run."""

    prediction_id: str
    uploaded_filename: str
    prediction: PredictionResult
    original_ref: str
    heatmap_ref: str | None
    overlay_ref: str | None
    gradcam_layer: str | None
    gradcam_error: str | None


def is_allowed_filename(filename: str, allowed_extensions: frozenset[str]) -> bool:
    """Return True if filename has an allowed image extension."""
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in allowed_extensions


def validate_image_file(file_path: Path) -> None:
    """Verify via Pillow that the file is a genuine, non-corrupted image."""
    try:
        with Image.open(file_path) as img:
            img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise UploadValidationError(f"Uploaded file is not a valid image: {exc}") from exc


def run_prediction_pipeline(
    file: FileStorage,
    classifier: VehicleClassifier,
    loaded_model: LoadedModel,
    upload_dir: Path,
    gradcam_dir: Path,
    db_path: Path,
    allowed_extensions: frozenset[str],
) -> PipelineResult:
    """Validate an uploaded image, classify it, generate Grad-CAM, and persist to SQLite."""
    if not file or not file.filename:
        raise UploadValidationError("No file selected.")

    safe_name = secure_filename(file.filename)
    if not safe_name or not is_allowed_filename(safe_name, allowed_extensions):
        raise UploadValidationError(
            "Unsupported file type. Please upload a JPG, JPEG, or PNG image."
        )

    unique_id = uuid.uuid4().hex
    upload_dir.mkdir(parents=True, exist_ok=True)
    gradcam_dir.mkdir(parents=True, exist_ok=True)
    temp_path = upload_dir / f"{unique_id}_{safe_name}"

    try:
        file.save(temp_path)
        validate_image_file(temp_path)

        result = classifier.predict(temp_path)

        original_ref: str
        heatmap_ref: str | None = None
        overlay_ref: str | None = None
        gradcam_layer: str | None = None
        gradcam_error: str | None = None

        try:
            cam_res = generate_gradcam(
                loaded_model=loaded_model,
                image_path=temp_path,
                output_dir=gradcam_dir,
                file_prefix=unique_id,
                target_class_idx=result.predicted_index,
            )
            gradcam_layer = cam_res.target_layer_name
            original_ref = f"images/gradcam/{cam_res.original_filename}"
            heatmap_ref = f"images/gradcam/{cam_res.heatmap_filename}"
            overlay_ref = f"images/gradcam/{cam_res.overlay_filename}"
        except GradCAMError as cam_exc:
            logger.warning("Grad-CAM skipped: %s", cam_exc)
            gradcam_error = str(cam_exc)
            fallback_orig = f"{unique_id}_original.png"
            with Image.open(temp_path) as img:
                img.convert("RGB").save(gradcam_dir / fallback_orig)
            original_ref = f"images/gradcam/{fallback_orig}"

        save_prediction(
            db_path=db_path,
            prediction_id=unique_id,
            original_filename=safe_name,
            original_image_ref=original_ref,
            gradcam_heatmap_ref=heatmap_ref,
            gradcam_overlay_ref=overlay_ref,
            predicted_class=result.predicted_class,
            confidence=result.confidence,
            confidence_level=result.confidence_level,
            confidence_status=result.status,
            top_predictions=result.top_predictions,
            processing_time_ms=result.processing_time_ms,
            model_architecture=loaded_model.architecture,
        )

        return PipelineResult(
            prediction_id=unique_id,
            uploaded_filename=safe_name,
            prediction=result,
            original_ref=original_ref,
            heatmap_ref=heatmap_ref,
            overlay_ref=overlay_ref,
            gradcam_layer=gradcam_layer,
            gradcam_error=gradcam_error,
        )
    finally:
        temp_path.unlink(missing_ok=True)
