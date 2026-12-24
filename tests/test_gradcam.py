"""Tests for Grad-CAM generation across supported architectures and error handling."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from config import Config
from models import LoadedModel, load_model
from models.gradcam import GradCAMError, generate_gradcam


@pytest.mark.parametrize(
    "ckpt_rel,expected_layer",
    [
        ("vehicle_classifier.pth", "layer4[-1]"),
        ("artifacts/checkpoints/resnet18_best.pth", "layer4[-1]"),
        ("artifacts/checkpoints/mobilenet_v3_small_best.pth", "features[-1]"),
        ("artifacts/checkpoints/mobilenet_v3_large_best.pth", "features[-1]"),
        ("artifacts/checkpoints/efficientnet_b0_best.pth", "features[-1]"),
    ],
)
def test_gradcam_supported_architectures_and_dimensions(
    ckpt_rel: str,
    expected_layer: str,
    synthetic_png: Path,
    tmp_path: Path,
):
    ckpt_path = Config.BASE_DIR / ckpt_rel
    if not ckpt_path.exists():
        pytest.skip(f"Checkpoint not present: {ckpt_path}")

    loaded = load_model(ckpt_path, expected_classes=Config.EXPECTED_CLASSES)
    out_dir = tmp_path / "gradcam_out"
    res = generate_gradcam(
        loaded_model=loaded,
        image_path=synthetic_png,
        output_dir=out_dir,
        file_prefix="cam_test",
    )

    assert res.target_layer_name == expected_layer
    assert (res.width, res.height) == (120, 90)
    for fname in (res.original_filename, res.heatmap_filename, res.overlay_filename):
        img_file = out_dir / fname
        assert img_file.is_file()
        with Image.open(img_file) as im:
            assert im.size == (120, 90)


def test_gradcam_unsupported_architecture_raises_gradcam_error(
    loaded_baseline_model, synthetic_png: Path, tmp_path: Path
):
    unsupported = LoadedModel(
        model=loaded_baseline_model.model,
        classes=loaded_baseline_model.classes,
        device=loaded_baseline_model.device,
        architecture="unsupported_cnn",
        model_path=loaded_baseline_model.model_path,
    )
    with pytest.raises(GradCAMError, match="not supported"):
        generate_gradcam(unsupported, synthetic_png, tmp_path, "bad")


def test_missing_gradcam_does_not_break_classification(
    client, synthetic_png: Path, monkeypatch
):
    def broken_gradcam(*_args, **_kwargs):
        raise GradCAMError("Simulated Grad-CAM failure")

    monkeypatch.setattr("services.prediction_service.generate_gradcam", broken_gradcam)
    with open(synthetic_png, "rb") as f:
        resp = client.post(
            "/classify",
            data={"file": (f, "synthetic.png")},
            content_type="multipart/form-data",
        )
    assert resp.status_code == 200
    assert b"Classification Result" in resp.data
    assert b"Simulated Grad-CAM failure" in resp.data
