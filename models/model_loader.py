"""Safe PyTorch model loading with architecture and class mapping verification."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
from torchvision.models import (
    efficientnet_b0,
    mobilenet_v3_large,
    mobilenet_v3_small,
    resnet18,
)

logger = logging.getLogger(__name__)


class ModelLoadError(RuntimeError):
    """Raised when a model checkpoint cannot be loaded or fails validation."""


@dataclass(frozen=True)
class LoadedModel:
    """Container for a validated PyTorch model and its metadata."""

    model: nn.Module
    classes: tuple[str, ...]
    device: torch.device
    architecture: str
    model_path: Path
    image_size: int = 224
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)


def get_device() -> torch.device:
    """Select CUDA automatically when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_backbone(architecture: str, num_classes: int) -> nn.Module:
    """Instantiate a supported classification architecture with weights=None."""
    arch = architecture.lower().strip()
    if arch == "resnet18":
        net = resnet18(weights=None)
        net.fc = nn.Linear(net.fc.in_features, num_classes)
        return net
    if arch == "mobilenet_v3_small":
        net = mobilenet_v3_small(weights=None)
        in_features = net.classifier[-1].in_features
        net.classifier[-1] = nn.Linear(in_features, num_classes)
        return net
    if arch == "mobilenet_v3_large":
        net = mobilenet_v3_large(weights=None)
        in_features = net.classifier[-1].in_features
        net.classifier[-1] = nn.Linear(in_features, num_classes)
        return net
    if arch == "efficientnet_b0":
        net = efficientnet_b0(weights=None)
        in_features = net.classifier[-1].in_features
        net.classifier[-1] = nn.Linear(in_features, num_classes)
        return net
    raise ModelLoadError(f"Unsupported model architecture: '{architecture}'")


def load_model(
    model_path: Path,
    expected_classes: Sequence[str] | None = None,
    device: torch.device | None = None,
) -> LoadedModel:
    """Load and validate a PyTorch vehicle classification checkpoint."""
    resolved_path = Path(model_path)
    if not resolved_path.exists():
        raise ModelLoadError(f"Model checkpoint not found at {resolved_path}")

    target_device = device or get_device()

    try:
        checkpoint = torch.load(
            resolved_path, map_location=target_device, weights_only=False
        )
    except Exception as exc:
        raise ModelLoadError(
            f"Failed to deserialize checkpoint {resolved_path}: {exc}"
        ) from exc

    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ModelLoadError(
            "Invalid checkpoint format: expected a dictionary with a 'model' key."
        )

    raw_classes = checkpoint.get("classes")
    if not raw_classes or not isinstance(raw_classes, (list, tuple)):
        raise ModelLoadError(
            "Invalid checkpoint format: missing or invalid 'classes' list."
        )

    classes = tuple(str(c) for c in raw_classes)
    if expected_classes is not None and tuple(expected_classes) != classes:
        raise ModelLoadError(
            f"Checkpoint class mapping {classes} does not match expected {tuple(expected_classes)}."
        )

    architecture = str(checkpoint.get("architecture", "resnet18"))
    state_dict = checkpoint["model"]

    net = build_backbone(architecture=architecture, num_classes=len(classes))

    try:
        net.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        raise ModelLoadError(
            f"State dict mismatch for architecture '{architecture}' with {len(classes)} classes: {exc}"
        ) from exc

    net.to(target_device)
    net.eval()

    image_size = int(checkpoint.get("image_size", 224))
    norm = checkpoint.get("normalization") or {}
    mean = tuple(float(x) for x in norm.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(float(x) for x in norm.get("std", (0.229, 0.224, 0.225)))

    logger.info(
        "Loaded %s checkpoint from %s on %s with classes=%s, image_size=%d",
        architecture,
        resolved_path,
        target_device,
        classes,
        image_size,
    )

    return LoadedModel(
        model=net,
        classes=classes,
        device=target_device,
        architecture=architecture,
        model_path=resolved_path,
        image_size=image_size,
        mean=mean,
        std=std,
    )
