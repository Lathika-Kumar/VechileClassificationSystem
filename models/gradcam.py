"""Grad-CAM visual explainability for all supported CNN architectures."""

from __future__ import annotations

import gc
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from models.classifier import build_transform
from models.model_loader import LoadedModel

logger = logging.getLogger(__name__)


class GradCAMError(RuntimeError):
    """Raised when Grad-CAM target layer resolution or heatmap generation fails."""


@dataclass(frozen=True)
class GradCAMResult:
    """Paths and metadata for generated Grad-CAM visualizations."""

    original_filename: str
    heatmap_filename: str
    overlay_filename: str
    target_class: str
    target_index: int
    target_layer_name: str
    width: int
    height: int


def _apply_jet_colormap(gray_uint8: np.ndarray) -> np.ndarray:
    """Map a 2D uint8 array (0..255) to an RGB JET heatmap using pure NumPy."""
    x = gray_uint8.astype(np.float32) / 255.0
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return np.uint8(np.stack([r, g, b], axis=-1) * 255.0)


def get_target_layer(loaded_model: LoadedModel) -> tuple[nn.Module, str]:
    """Automatically identify the final convolutional block for Grad-CAM."""
    arch = loaded_model.architecture.lower().strip()
    net = loaded_model.model

    if arch == "resnet18":
        if hasattr(net, "layer4") and len(net.layer4) > 0:
            return net.layer4[-1], "layer4[-1]"
        raise GradCAMError("ResNet18 model is missing 'layer4'.")

    if arch in {"mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0"}:
        if hasattr(net, "features") and len(net.features) > 0:
            return net.features[-1], "features[-1]"
        raise GradCAMError(f"{arch} model is missing 'features'.")

    raise GradCAMError(f"Grad-CAM is not supported for architecture '{arch}'.")


def generate_gradcam(
    loaded_model: LoadedModel,
    image_path: Path | str,
    output_dir: Path | str,
    file_prefix: str,
    target_class_idx: int | None = None,
    alpha: float = 0.45,
) -> GradCAMResult:
    """Compute Grad-CAM heatmap and save original, heatmap, and overlay PNGs."""
    src_path = Path(image_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    target_layer, layer_name = get_target_layer(loaded_model)

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def forward_hook(_module, _inputs, output):
        activations.append(output.detach())

    def backward_hook(_module, _grad_input, grad_output):
        if grad_output and grad_output[0] is not None:
            gradients.append(grad_output[0].detach())

    fwd_handle = target_layer.register_forward_hook(forward_hook)
    bwd_handle = target_layer.register_full_backward_hook(backward_hook)

    try:
        with Image.open(src_path) as img:
            rgb_image = img.convert("RGB")
            max_vis_dim = 640
            if max(rgb_image.size) > max_vis_dim:
                rgb_image.thumbnail((max_vis_dim, max_vis_dim), Image.Resampling.LANCZOS)
            orig_w, orig_h = rgb_image.size
            orig_pil = rgb_image.copy()

        transform = build_transform(
            image_size=loaded_model.image_size,
            mean=loaded_model.mean,
            std=loaded_model.std,
        )
        input_tensor = transform(orig_pil).unsqueeze(0).to(loaded_model.device)

        # Only target_layer and downstream head need gradients for Grad-CAM,
        # avoiding retaining activations for all earlier backbone blocks.
        prev_grad_flags = {
            name: param.requires_grad
            for name, param in loaded_model.model.named_parameters()
        }
        target_param_ids = {id(p) for p in target_layer.parameters()}
        head_modules = [
            getattr(loaded_model.model, attr, None)
            for attr in ("fc", "classifier")
        ]
        for head in head_modules:
            if head is not None:
                target_param_ids.update(id(p) for p in head.parameters())

        for param in loaded_model.model.parameters():
            param.requires_grad_(id(param) in target_param_ids)

        loaded_model.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = loaded_model.model(input_tensor)
            if target_class_idx is None:
                class_idx = int(logits.argmax(dim=1).item())
            else:
                class_idx = int(target_class_idx)
            if class_idx < 0 or class_idx >= len(loaded_model.classes):
                raise GradCAMError(f"Invalid target class index: {class_idx}")

            score = logits[0, class_idx]
            score.backward()

        if not activations or not gradients:
            raise GradCAMError("Grad-CAM hooks failed to capture activations or gradients.")

        act = activations[0]
        grad = gradients[0]
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))
        cam_np = cam.squeeze(0).squeeze(0).cpu().numpy()

        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_norm = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_norm = np.zeros_like(cam_np, dtype=np.float32)

        cam_uint8 = np.uint8(np.clip(cam_norm, 0.0, 1.0) * 255.0)
        cam_resized = np.array(
            Image.fromarray(cam_uint8).resize(
                (orig_w, orig_h), Image.Resampling.BICUBIC
            ),
            dtype=np.uint8,
        )
        heatmap_rgb = _apply_jet_colormap(cam_resized)
        heatmap_pil = Image.fromarray(heatmap_rgb)
        overlay_pil = Image.blend(orig_pil, heatmap_pil, alpha=alpha)

        orig_name = f"{file_prefix}_original.png"
        heat_name = f"{file_prefix}_heatmap.png"
        over_name = f"{file_prefix}_overlay.png"

        orig_pil.save(out_dir / orig_name)
        heatmap_pil.save(out_dir / heat_name)
        overlay_pil.save(out_dir / over_name)

        return GradCAMResult(
            original_filename=orig_name,
            heatmap_filename=heat_name,
            overlay_filename=over_name,
            target_class=loaded_model.classes[class_idx],
            target_index=class_idx,
            target_layer_name=layer_name,
            width=orig_w,
            height=orig_h,
        )
    except GradCAMError:
        raise
    except Exception as exc:
        logger.exception("Grad-CAM generation failed for %s", src_path)
        raise GradCAMError(f"Failed to generate Grad-CAM visualization: {exc}") from exc
    finally:
        fwd_handle.remove()
        bwd_handle.remove()
        for name, param in loaded_model.model.named_parameters():
            if "prev_grad_flags" in locals() and name in prev_grad_flags:
                param.requires_grad_(prev_grad_flags[name])
        loaded_model.model.zero_grad(set_to_none=True)
        gc.collect()
