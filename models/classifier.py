"""Vehicle image preprocessing and deterministic inference."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torchvision.transforms as transforms
from PIL import Image, UnidentifiedImageError

from models.model_loader import LoadedModel

logger = logging.getLogger(__name__)


class ModelUnavailableError(RuntimeError):
    """Raised when inference is requested without a loaded model."""


class InferenceError(RuntimeError):
    """Raised when image preprocessing or model forward pass fails."""


@dataclass(frozen=True)
class PredictionResult:
    """Structured inference output."""

    predicted_class: str
    predicted_index: int
    confidence: float
    confidence_percent: float
    confidence_level: str
    is_uncertain: bool
    status: str
    top_predictions: list[dict[str, float | str]]
    all_probabilities: dict[str, float]
    processing_time_ms: float


def build_transform(
    image_size: int = 224,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> transforms.Compose:
    """Build deterministic preprocessing transform from checkpoint configuration."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def classify_confidence(
    confidence: float,
    high_threshold: float = 0.85,
    medium_threshold: float = 0.65,
) -> tuple[str, str, bool]:
    """Map softmax confidence to (status_message, confidence_level, is_uncertain).

    Thresholds:
    - >= high_threshold (default 0.85): High confidence; still an AI estimate, not a guarantee.
    - >= medium_threshold (default 0.65): Moderate confidence; recommend human review.
    - < medium_threshold: Low confidence; marked uncertain with an explicit warning.
    """
    if confidence >= high_threshold:
        return "High Confidence Prediction ✅", "high", False
    if confidence >= medium_threshold:
        return "Moderate Confidence — Needs Review ❓", "medium", True
    return "Low Confidence — Uncertain Prediction ⚠️", "low", True


class VehicleClassifier:
    """Runs validated image classification without random fallbacks."""

    def __init__(
        self,
        loaded_model: LoadedModel | None,
        high_threshold: float = 0.85,
        medium_threshold: float = 0.65,
        transform: transforms.Compose | None = None,
    ) -> None:
        self.loaded_model = loaded_model
        self.high_threshold = high_threshold
        self.medium_threshold = medium_threshold
        if transform is not None:
            self.transform = transform
        elif loaded_model is not None:
            self.transform = build_transform(
                image_size=loaded_model.image_size,
                mean=loaded_model.mean,
                std=loaded_model.std,
            )
        else:
            self.transform = build_transform()

    @property
    def is_ready(self) -> bool:
        return self.loaded_model is not None

    def preprocess_image(self, image_path: Path | str) -> torch.Tensor:
        """Load an image as RGB and apply the checkpoint's preprocessing transform."""
        path = Path(image_path)
        try:
            with Image.open(path) as img:
                rgb_image = img.convert("RGB")
                return self.transform(rgb_image).unsqueeze(0)
        except (UnidentifiedImageError, OSError) as exc:
            raise InferenceError(f"Invalid or unreadable image file: {exc}") from exc

    def predict(self, image_path: Path | str) -> PredictionResult:
        """Classify a vehicle image and return calibrated probabilities and timing."""
        if self.loaded_model is None:
            raise ModelUnavailableError(
                "Classification model is not loaded. Cannot perform prediction."
            )

        path = Path(image_path)
        start_time = time.perf_counter()
        tensor = self.preprocess_image(path)

        try:
            tensor = tensor.to(self.loaded_model.device)
            with torch.no_grad():
                logits = self.loaded_model.model(tensor)
                probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()
        except Exception as exc:
            logger.exception("Model inference failed for %s", path)
            raise InferenceError(f"Model inference failed: {exc}") from exc

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        classes = self.loaded_model.classes
        all_probs = {
            cls_name: float(prob) for cls_name, prob in zip(classes, probs)
        }
        sorted_items = sorted(
            enumerate(probs), key=lambda item: item[1], reverse=True
        )
        predicted_index, confidence = sorted_items[0]
        predicted_class = classes[predicted_index]

        top_predictions = [
            {
                "class": classes[idx],
                "confidence": float(prob),
                "percent": round(float(prob) * 100.0, 2),
            }
            for idx, prob in sorted_items[:3]
        ]
        status, confidence_level, is_uncertain = classify_confidence(
            float(confidence),
            high_threshold=self.high_threshold,
            medium_threshold=self.medium_threshold,
        )

        return PredictionResult(
            predicted_class=predicted_class,
            predicted_index=int(predicted_index),
            confidence=float(confidence),
            confidence_percent=round(float(confidence) * 100.0, 2),
            confidence_level=confidence_level,
            is_uncertain=is_uncertain,
            status=status,
            top_predictions=top_predictions,
            all_probabilities=all_probs,
            processing_time_ms=round(elapsed_ms, 2),
        )
