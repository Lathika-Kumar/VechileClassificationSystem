"""Tests for architecture-aware checkpoint loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from config import Config
from models.model_loader import ModelLoadError, load_model


def test_valid_checkpoint_loads_successfully():
    loaded = load_model(
        Config.MODEL_PATH,
        expected_classes=Config.EXPECTED_CLASSES,
    )
    assert loaded.architecture == "resnet18"
    assert loaded.classes == Config.EXPECTED_CLASSES
    assert loaded.image_size == 224


def test_missing_checkpoint_raises_model_load_error(tmp_path: Path):
    with pytest.raises(ModelLoadError, match="not found"):
        load_model(tmp_path / "missing.pth")


def test_incorrect_architecture_in_checkpoint_is_rejected(tmp_path: Path):
    bad_ckpt = tmp_path / "bad_arch.pth"
    torch.save(
        {
            "architecture": "unknown_net_99",
            "model": {},
            "classes": list(Config.EXPECTED_CLASSES),
        },
        bad_ckpt,
    )
    with pytest.raises(ModelLoadError, match="Unsupported model architecture"):
        load_model(bad_ckpt, expected_classes=Config.EXPECTED_CLASSES)


def test_class_mapping_mismatch_is_rejected(tmp_path: Path):
    bad_classes_ckpt = tmp_path / "bad_classes.pth"
    torch.save(
        {
            "architecture": "resnet18",
            "model": {},
            "classes": ["car", "truck", "bike", "bus", "ambulance"],
        },
        bad_classes_ckpt,
    )
    with pytest.raises(ModelLoadError, match="does not match expected"):
        load_model(bad_classes_ckpt, expected_classes=Config.EXPECTED_CLASSES)
