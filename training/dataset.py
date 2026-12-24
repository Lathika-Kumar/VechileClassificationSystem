"""Stratified dataset splitting, augmentation, and leakage-free DataLoader creation."""

from __future__ import annotations

import hashlib
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

logger = logging.getLogger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
EXPECTED_CLASSES = ("ambulance", "bike", "bus", "car", "truck")


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except (UnidentifiedImageError, OSError, SyntaxError):
        return False


class VerifiedImageFolder(Dataset):
    """Loads all PIL-verified images per class folder regardless of filename extension."""

    def __init__(
        self,
        root: Path,
        transform: Callable | None = None,
        exclude_hashes: set[str] | None = None,
    ) -> None:
        self.root = Path(root)
        self.transform = transform
        self.classes = tuple(
            sorted(p.name for p in self.root.iterdir() if p.is_dir())
        )
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        self.samples: list[tuple[Path, int]] = []
        self.targets: list[int] = []
        self.hashes: list[str] = []
        self.excluded_invalid: list[Path] = []
        self.excluded_duplicates: list[Path] = []

        for cls_name in self.classes:
            cls_dir = self.root / cls_name
            label = self.class_to_idx[cls_name]
            for file_path in sorted(p for p in cls_dir.iterdir() if p.is_file()):
                if not _is_valid_image(file_path):
                    self.excluded_invalid.append(file_path)
                    logger.warning("Skipping invalid image file: %s", file_path)
                    continue
                digest = _sha256_file(file_path)
                if exclude_hashes and digest in exclude_hashes:
                    self.excluded_duplicates.append(file_path)
                    continue
                self.samples.append((file_path, label))
                self.targets.append(label)
                self.hashes.append(digest)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
        if self.transform is not None:
            rgb = self.transform(rgb)
        return rgb, label


class TransformSubset(Dataset):
    """Applies a specific transform to an index-based Subset without mutating the base dataset."""

    def __init__(self, subset: Subset, transform: Callable | None = None) -> None:
        self.subset = subset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, index: int):
        image, label = self.subset[index]
        if self.transform is not None:
            image = self.transform(image)
        return image, label


@dataclass(frozen=True)
class DataBundle:
    """Container for train/val/test DataLoaders and split metadata."""

    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    classes: tuple[str, ...]
    train_size: int
    val_size: int
    test_size: int
    deduplicated_from_train: int
    invalid_files_skipped: int
    class_distribution: dict[str, dict[str, int]]


def get_transforms(
    image_size: int = 224,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> tuple[transforms.Compose, transforms.Compose]:
    """Return (train_transform, eval_transform) with augmentation only on training."""
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return train_transform, eval_transform


def _count_by_class(targets: list[int], classes: tuple[str, ...]) -> dict[str, int]:
    counts = {cls_name: 0 for cls_name in classes}
    for t in targets:
        counts[classes[t]] += 1
    return counts


def create_dataloaders(
    dataset_dir: Path | str,
    val_split: float = 0.2,
    batch_size: int = 32,
    seed: int = 42,
    image_size: int = 224,
    num_workers: int = 0,
) -> DataBundle:
    """Create leakage-free stratified train/val splits from dataset/train and separate dataset/test."""
    root = Path(dataset_dir)
    train_dir = root / "train"
    test_dir = root / "test"

    if not train_dir.exists() or not test_dir.exists():
        raise FileNotFoundError(
            f"Expected 'train' and 'test' directories under {root}"
        )

    train_transform, eval_transform = get_transforms(image_size=image_size)

    test_ds = VerifiedImageFolder(test_dir, transform=eval_transform)
    test_hashes = set(test_ds.hashes)

    base_train_ds = VerifiedImageFolder(
        train_dir, transform=None, exclude_hashes=test_hashes
    )

    if base_train_ds.excluded_duplicates:
        logger.info(
            "Excluded %d train images whose SHA-256 matched dataset/test to prevent data leakage.",
            len(base_train_ds.excluded_duplicates),
        )

    train_classes = base_train_ds.classes
    test_classes = test_ds.classes
    if train_classes != test_classes:
        raise ValueError(
            f"Class mismatch between train {train_classes} and test {test_classes}"
        )
    if train_classes != EXPECTED_CLASSES:
        raise ValueError(
            f"Dataset classes {train_classes} do not match expected {EXPECTED_CLASSES}"
        )

    targets = base_train_ds.targets
    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=val_split, random_state=seed
    )
    train_idx, val_idx = next(splitter.split(np.zeros(len(targets)), targets))

    assert set(train_idx).isdisjoint(set(val_idx)), "Train/val index leakage detected!"
    train_val_hashes = {base_train_ds.hashes[i] for i in train_idx} | {
        base_train_ds.hashes[i] for i in val_idx
    }
    assert train_val_hashes.isdisjoint(test_hashes), "Train/val and test hash overlap detected!"

    train_subset = TransformSubset(
        Subset(base_train_ds, train_idx.tolist()), transform=train_transform
    )
    val_subset = TransformSubset(
        Subset(base_train_ds, val_idx.tolist()), transform=eval_transform
    )

    generator = torch.Generator().manual_seed(seed)
    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    distribution = {
        "train": _count_by_class([targets[i] for i in train_idx], train_classes),
        "validation": _count_by_class([targets[i] for i in val_idx], train_classes),
        "test": _count_by_class(test_ds.targets, test_classes),
    }

    return DataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        classes=train_classes,
        train_size=len(train_idx),
        val_size=len(val_idx),
        test_size=len(test_ds),
        deduplicated_from_train=len(base_train_ds.excluded_duplicates),
        invalid_files_skipped=len(base_train_ds.excluded_invalid)
        + len(test_ds.excluded_invalid),
        class_distribution=distribution,
    )
