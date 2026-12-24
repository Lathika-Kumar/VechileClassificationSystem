"""Tests for VehicleClassifier inference, probabilities, and error handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from config import Config
from models.classifier import (
    InferenceError,
    ModelUnavailableError,
    VehicleClassifier,
)


def test_prediction_probabilities_and_top3_sorting(loaded_baseline_model, sample_image_path):
    clf = VehicleClassifier(loaded_baseline_model)
    result = clf.predict(sample_image_path)

    assert len(result.all_probabilities) == 5
    assert set(result.all_probabilities.keys()) == set(Config.EXPECTED_CLASSES)
    assert abs(sum(result.all_probabilities.values()) - 1.0) < 1e-4

    assert len(result.top_predictions) == 3
    confs = [item["confidence"] for item in result.top_predictions]
    assert confs == sorted(confs, reverse=True)
    assert result.processing_time_ms > 0
    assert result.predicted_class == result.top_predictions[0]["class"]


def test_invalid_image_input_rejected(loaded_baseline_model, tmp_path: Path):
    bad_file = tmp_path / "not_an_image.jpg"
    bad_file.write_bytes(b"corrupted bytes")
    clf = VehicleClassifier(loaded_baseline_model)

    with pytest.raises(InferenceError, match="Invalid or unreadable image"):
        clf.predict(bad_file)


def test_unavailable_model_never_returns_random_prediction(sample_image_path):
    clf = VehicleClassifier(loaded_model=None)
    assert clf.is_ready is False
    with pytest.raises(ModelUnavailableError):
        clf.predict(sample_image_path)
