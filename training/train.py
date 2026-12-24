"""Transfer learning and fine-tuning pipeline for vehicle classification."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torchvision.models import (
    EfficientNet_B0_Weights,
    MobileNet_V3_Large_Weights,
    MobileNet_V3_Small_Weights,
    ResNet18_Weights,
    efficientnet_b0,
    mobilenet_v3_large,
    mobilenet_v3_small,
    resnet18,
)

from config import Config
from models.model_loader import get_device
from training.dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    create_dataloaders,
    set_seed,
)

logger = logging.getLogger(__name__)

SUPPORTED_ARCHITECTURES = (
    "resnet18",
    "mobilenet_v3_small",
    "mobilenet_v3_large",
    "efficientnet_b0",
)


def create_training_model(
    architecture: str,
    num_classes: int,
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> nn.Module:
    """Build a classification model with optional ImageNet transfer learning."""
    arch = architecture.lower().strip()
    if arch == "resnet18":
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        net = resnet18(weights=weights)
        if freeze_backbone:
            for param in net.parameters():
                param.requires_grad = False
        net.fc = nn.Linear(net.fc.in_features, num_classes)
        return net

    if arch == "mobilenet_v3_small":
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        net = mobilenet_v3_small(weights=weights)
        if freeze_backbone:
            for param in net.features.parameters():
                param.requires_grad = False
        in_features = net.classifier[-1].in_features
        net.classifier[-1] = nn.Linear(in_features, num_classes)
        return net

    if arch == "mobilenet_v3_large":
        weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        net = mobilenet_v3_large(weights=weights)
        if freeze_backbone:
            for param in net.features.parameters():
                param.requires_grad = False
        in_features = net.classifier[-1].in_features
        net.classifier[-1] = nn.Linear(in_features, num_classes)
        return net

    if arch == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        net = efficientnet_b0(weights=weights)
        if freeze_backbone:
            for param in net.features.parameters():
                param.requires_grad = False
        in_features = net.classifier[-1].in_features
        net.classifier[-1] = nn.Linear(in_features, num_classes)
        return net

    raise ValueError(f"Unsupported architecture: {architecture}")


def backup_checkpoint(checkpoint_path: Path, backup_dir: Path) -> Path | None:
    """Create a timestamped backup of an existing checkpoint before any replacement."""
    if not checkpoint_path.exists():
        return None
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    dest = backup_dir / f"{checkpoint_path.stem}_{stamp}{checkpoint_path.suffix}.bak"
    shutil.copy2(checkpoint_path, dest)
    logger.info("Backed up checkpoint %s -> %s", checkpoint_path, dest)
    return dest


def _run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(is_train):
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            if is_train:
                optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = correct / max(total, 1)
    return epoch_loss, epoch_acc


def save_training_curves(history: dict, output_path: Path, title: str) -> None:
    """Plot training and validation loss & accuracy curves to a PNG file."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    ax1.plot(epochs, history["val_loss"], marker="s", label="Val Loss")
    ax1.set_title(f"{title} - Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["train_acc"], marker="o", label="Train Accuracy")
    ax2.plot(epochs, history["val_acc"], marker="s", label="Val Accuracy")
    ax2.set_title(f"{title} - Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0.0, 1.05)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train_model(
    architecture: str,
    dataset_dir: Path = Config.DATASET_DIR,
    artifacts_dir: Path | None = None,
    epochs: int = 8,
    batch_size: int = 32,
    lr: float = 3e-4,
    val_split: float = 0.2,
    patience: int = 3,
    seed: int = 42,
    image_size: int = 224,
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> dict:
    """Train a model architecture, track metrics, and save the best validation checkpoint."""
    set_seed(seed)
    device = get_device()
    artifacts = artifacts_dir or (Config.BASE_DIR / "artifacts")
    checkpoints_dir = artifacts / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    data = create_dataloaders(
        dataset_dir=dataset_dir,
        val_split=val_split,
        batch_size=batch_size,
        seed=seed,
        image_size=image_size,
    )

    model = create_training_model(
        architecture=architecture,
        num_classes=len(data.classes),
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    best_checkpoint_path = checkpoints_dir / f"{architecture}_best.pth"

    start_time = time.perf_counter()
    logger.info(
        "Starting training for %s on %s (train=%d, val=%d, test=%d, epochs=%d)",
        architecture,
        device,
        data.train_size,
        data.val_size,
        data.test_size,
        epochs,
    )

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = _run_epoch(
            model, data.train_loader, criterion, device, optimizer=optimizer
        )
        val_loss, val_acc = _run_epoch(
            model, data.val_loader, criterion, device, optimizer=None
        )
        scheduler.step(val_loss)

        history["train_loss"].append(round(train_loss, 6))
        history["train_acc"].append(round(train_acc, 6))
        history["val_loss"].append(round(val_loss, 6))
        history["val_acc"].append(round(val_acc, 6))

        logger.info(
            "[%s] Epoch %d/%d | train_loss=%.4f train_acc=%.4f | val_loss=%.4f val_acc=%.4f",
            architecture,
            epoch,
            epochs,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
        )

        improved = (val_acc > best_val_acc) or (
            val_acc == best_val_acc and val_loss < best_val_loss
        )
        if improved:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0

            checkpoint_payload = {
                "architecture": architecture,
                "model": model.state_dict(),
                "classes": list(data.classes),
                "image_size": image_size,
                "normalization": {
                    "mean": list(IMAGENET_MEAN),
                    "std": list(IMAGENET_STD),
                },
                "metadata": {
                    "seed": seed,
                    "epochs_run": epoch,
                    "best_epoch": best_epoch,
                    "best_val_acc": round(best_val_acc, 6),
                    "best_val_loss": round(best_val_loss, 6),
                    "batch_size": batch_size,
                    "lr": lr,
                    "val_split": val_split,
                    "pretrained": pretrained,
                    "freeze_backbone": freeze_backbone,
                    "train_size": data.train_size,
                    "val_size": data.val_size,
                    "trained_at": datetime.now(timezone.utc).isoformat(),
                },
            }
            torch.save(checkpoint_payload, best_checkpoint_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                logger.info(
                    "[%s] Early stopping triggered at epoch %d (patience=%d).",
                    architecture,
                    epoch,
                    patience,
                )
                break

    elapsed_sec = round(time.perf_counter() - start_time, 2)

    history_payload = {
        "architecture": architecture,
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val_acc, 6),
        "best_val_loss": round(best_val_loss, 6),
        "epochs_completed": len(history["train_loss"]),
        "training_time_sec": elapsed_sec,
        "checkpoint_path": str(best_checkpoint_path),
        "history": history,
    }

    history_json_path = artifacts / f"history_{architecture}.json"
    history_json_path.write_text(json.dumps(history_payload, indent=2), encoding="utf-8")

    curve_path = artifacts / f"history_{architecture}.png"
    save_training_curves(history, curve_path, title=architecture)

    return history_payload


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Train vehicle classification models.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["resnet18"],
        choices=list(SUPPORTED_ARCHITECTURES),
        help="Model architectures to train.",
    )
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    for arch in args.models:
        result = train_model(
            architecture=arch,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            val_split=args.val_split,
            patience=args.patience,
            seed=args.seed,
            pretrained=not args.no_pretrained,
            freeze_backbone=args.freeze_backbone,
        )
        print(
            f"Finished {arch}: best_val_acc={result['best_val_acc']:.4f}, "
            f"best_epoch={result['best_epoch']}, checkpoint={result['checkpoint_path']}"
        )


if __name__ == "__main__":
    main()
