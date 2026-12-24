"""Model evaluation on the untouched test set and cross-model comparison."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from config import Config
from models.model_loader import load_model
from training.dataset import create_dataloaders

logger = logging.getLogger(__name__)


def _plot_confusion_matrix(
    cm: np.ndarray, classes: tuple[str, ...], output_path: Path, title: str
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        title=title,
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_checkpoint(
    checkpoint_path: Path,
    name: str | None = None,
    dataset_dir: Path = Config.DATASET_DIR,
    artifacts_dir: Path | None = None,
    batch_size: int = 32,
) -> dict:
    """Evaluate a saved checkpoint on dataset/test and write JSON + PNG artifacts."""
    artifacts = artifacts_dir or (Config.BASE_DIR / "artifacts")
    artifacts.mkdir(parents=True, exist_ok=True)

    loaded = load_model(
        model_path=checkpoint_path,
        expected_classes=Config.EXPECTED_CLASSES,
    )
    data = create_dataloaders(
        dataset_dir=dataset_dir,
        batch_size=batch_size,
    )

    y_true: list[int] = []
    y_pred: list[int] = []

    total_inference_sec = 0.0
    with torch.no_grad():
        for inputs, labels in data.test_loader:
            inputs = inputs.to(loaded.device)
            t0 = time.perf_counter()
            outputs = loaded.model(inputs)
            total_inference_sec += time.perf_counter() - t0
            preds = outputs.argmax(dim=1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(labels.tolist())

    accuracy = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=list(loaded.classes),
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred)

    total_params = sum(p.numel() for p in loaded.model.parameters())
    trainable_params = sum(
        p.numel() for p in loaded.model.parameters() if p.requires_grad
    )
    model_size_mb = round(Path(checkpoint_path).stat().st_size / (1024 * 1024), 2)
    avg_inference_ms = round((total_inference_sec / max(len(y_true), 1)) * 1000.0, 3)

    eval_name = name or loaded.architecture
    history_file = artifacts / f"history_{eval_name}.json"
    best_val_acc = None
    best_val_loss = None
    if history_file.exists():
        hist = json.loads(history_file.read_text(encoding="utf-8"))
        best_val_acc = hist.get("best_val_acc")
        best_val_loss = hist.get("best_val_loss")

    cm_path = artifacts / f"confusion_matrix_{eval_name}.png"
    _plot_confusion_matrix(
        cm,
        loaded.classes,
        cm_path,
        title=f"Confusion Matrix - {eval_name}",
    )

    result = {
        "name": eval_name,
        "architecture": loaded.architecture,
        "checkpoint_path": str(checkpoint_path),
        "classes": list(loaded.classes),
        "test_samples": len(y_true),
        "best_val_acc": best_val_acc,
        "best_val_loss": best_val_loss,
        "accuracy": round(accuracy, 6),
        "precision_macro": round(float(p_macro), 6),
        "recall_macro": round(float(r_macro), 6),
        "f1_macro": round(float(f1_macro), 6),
        "precision_weighted": round(float(p_weighted), 6),
        "recall_weighted": round(float(r_weighted), 6),
        "f1_weighted": round(float(f1_weighted), 6),
        "per_class_report": {
            cls_name: {
                "precision": round(float(report_dict[cls_name]["precision"]), 6),
                "recall": round(float(report_dict[cls_name]["recall"]), 6),
                "f1_score": round(float(report_dict[cls_name]["f1-score"]), 6),
                "support": int(report_dict[cls_name]["support"]),
            }
            for cls_name in loaded.classes
        },
        "confusion_matrix": cm.tolist(),
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "model_size_mb": model_size_mb,
        "avg_inference_ms": avg_inference_ms,
        "confusion_matrix_image": str(cm_path),
    }

    eval_json_path = artifacts / f"eval_{eval_name}.json"
    eval_json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    logger.info(
        "Evaluated %s: test_acc=%.4f, f1_macro=%.4f, avg_inf=%.3fms/img",
        eval_name,
        accuracy,
        f1_macro,
        avg_inference_ms,
    )
    return result


def compare_models(artifacts_dir: Path | None = None) -> dict:
    """Compare evaluated models without mixing baseline (no val metrics) and trained models."""
    artifacts = artifacts_dir or (Config.BASE_DIR / "artifacts")
    eval_files = sorted(artifacts.glob("eval_*.json"))
    if not eval_files:
        raise FileNotFoundError(f"No evaluation JSON files found in {artifacts}")

    entries = [json.loads(p.read_text(encoding="utf-8")) for p in eval_files]

    trained_models = [
        e for e in entries if e.get("best_val_acc") is not None
    ]
    baseline_models = [
        e for e in entries if e.get("best_val_acc") is None
    ]

    for b in baseline_models:
        b["best_val_acc_display"] = "N/A"
        b["best_val_loss_display"] = "N/A"
        b["model_group"] = "baseline"

    for t in trained_models:
        t["best_val_acc_display"] = f"{t['best_val_acc']:.4f}"
        t["best_val_loss_display"] = (
            f"{t['best_val_loss']:.4f}" if t.get("best_val_loss") is not None else "N/A"
        )
        t["model_group"] = "trained"

    ranked_trained = sorted(
        trained_models,
        key=lambda e: (e["best_val_acc"], e["f1_macro"], e["accuracy"]),
        reverse=True,
    )
    ranked_baseline = sorted(
        baseline_models,
        key=lambda e: (e["f1_macro"], e["accuracy"]),
        reverse=True,
    )

    expected_archs = {"resnet18", "mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0"}
    trained_archs = {m["architecture"] for m in ranked_trained}
    comparison_complete = expected_archs.issubset(trained_archs)

    best_trained = ranked_trained[0] if ranked_trained else None
    best_model_summary = (
        {
            "name": best_trained["name"],
            "architecture": best_trained["architecture"],
            "checkpoint_path": best_trained["checkpoint_path"],
            "best_val_acc": best_trained["best_val_acc"],
            "test_accuracy": best_trained["accuracy"],
            "test_f1_macro": best_trained["f1_macro"],
            "avg_inference_ms": best_trained["avg_inference_ms"],
            "model_size_mb": best_trained["model_size_mb"],
            "comparison_complete": comparison_complete,
        }
        if (best_trained and comparison_complete)
        else None
    )

    comparison = {
        "selection_criterion": "Ranked within trained models by best_val_acc (primary), f1_macro & test_accuracy (tie-breaker). Baseline models without validation metrics are reported separately.",
        "comparison_complete": comparison_complete,
        "missing_architectures": sorted(expected_archs - trained_archs),
        "best_model": best_model_summary,
        "trained_models": ranked_trained,
        "baseline_models": ranked_baseline,
        "models": ranked_trained + ranked_baseline,
    }

    comp_json = artifacts / "model_comparison.json"
    comp_json.write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    all_for_plot = ranked_trained + ranked_baseline
    names = [
        f"{m['name']}\n(baseline)" if m["model_group"] == "baseline" else m["name"]
        for m in all_for_plot
    ]
    accs = [m["accuracy"] * 100 for m in all_for_plot]
    f1s = [m["f1_macro"] * 100 for m in all_for_plot]

    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x - width / 2, accs, width, label="Test Accuracy (%)")
    ax.bar(x + width / 2, f1s, width, label="Macro F1 (%)")
    ax.set_ylabel("Score (%)")
    ax.set_title("Model Comparison on Leakage-Free Test Set")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(artifacts / "model_comparison.png", dpi=150)
    plt.close(fig)

    return comparison


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Evaluate and compare vehicle models.")
    parser.add_argument("--checkpoint", type=Path, help="Path to a specific .pth checkpoint.")
    parser.add_argument("--name", type=str, help="Name tag for evaluation artifacts.")
    parser.add_argument(
        "--models",
        nargs="+",
        help="Evaluate saved checkpoints in artifacts/checkpoints/<arch>_best.pth.",
    )
    parser.add_argument("--compare", action="store_true", help="Generate comparison report.")
    args = parser.parse_args()

    artifacts = Config.BASE_DIR / "artifacts"

    if args.checkpoint:
        res = evaluate_checkpoint(args.checkpoint, name=args.name)
        print(
            f"Evaluated {res['name']}: acc={res['accuracy']:.4f}, "
            f"f1_macro={res['f1_macro']:.4f}, size={res['model_size_mb']}MB"
        )

    if args.models:
        for arch in args.models:
            ckpt = artifacts / "checkpoints" / f"{arch}_best.pth"
            res = evaluate_checkpoint(ckpt, name=arch)
            print(
                f"Evaluated {res['name']}: acc={res['accuracy']:.4f}, "
                f"f1_macro={res['f1_macro']:.4f}, size={res['model_size_mb']}MB"
            )

    if args.compare:
        comp = compare_models(artifacts)
        best = comp["best_model"]
        if best:
            print(
                f"Best trained model: {best['name']} (val_acc={best['best_val_acc']}, "
                f"test_acc={best['test_accuracy']:.4f}, f1_macro={best['test_f1_macro']:.4f})"
            )
        else:
            print(
                f"Comparison incomplete; missing architectures: {comp['missing_architectures']}"
            )


if __name__ == "__main__":
    main()
