"""Dashboard database analytics and Phase 3 evaluation artifact loader."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from database.models import get_connection

logger = logging.getLogger(__name__)

VEHICLE_CLASSES = ("ambulance", "bike", "bus", "car", "truck")


def get_dashboard_stats(db_path: Path | str) -> dict:
    """Compute live dashboard metrics and chart series from SQLite."""
    with get_connection(db_path) as conn:
        agg = conn.execute(
            """
            SELECT
                COUNT(*) AS total_predictions,
                AVG(confidence) AS avg_confidence,
                AVG(processing_time_ms) AS avg_processing_time_ms
            FROM predictions
            """
        ).fetchone()

        total = int(agg["total_predictions"] or 0)
        avg_conf_pct = (
            round(float(agg["avg_confidence"]) * 100.0, 2)
            if agg["avg_confidence"] is not None
            else 0.0
        )
        avg_time_ms = (
            round(float(agg["avg_processing_time_ms"]), 2)
            if agg["avg_processing_time_ms"] is not None
            else 0.0
        )

        class_rows = conn.execute(
            """
            SELECT predicted_class, COUNT(*) AS cnt
            FROM predictions
            GROUP BY predicted_class
            """
        ).fetchall()
        class_counts = {cls_name: 0 for cls_name in VEHICLE_CLASSES}
        for r in class_rows:
            if r["predicted_class"] in class_counts:
                class_counts[r["predicted_class"]] = int(r["cnt"])

        most_frequent = None
        if total > 0:
            most_frequent = max(
                class_counts.items(), key=lambda item: item[1]
            )[0]

        conf_rows = conn.execute(
            """
            SELECT confidence_level, COUNT(*) AS cnt
            FROM predictions
            GROUP BY confidence_level
            """
        ).fetchall()
        confidence_dist = {"high": 0, "medium": 0, "low": 0}
        for r in conf_rows:
            if r["confidence_level"] in confidence_dist:
                confidence_dist[r["confidence_level"]] = int(r["cnt"])

        model_rows = conn.execute(
            """
            SELECT model_architecture, COUNT(*) AS cnt
            FROM predictions
            GROUP BY model_architecture
            ORDER BY cnt DESC
            """
        ).fetchall()
        model_usage = {
            r["model_architecture"]: int(r["cnt"]) for r in model_rows
        }

        daily_rows = conn.execute(
            """
            SELECT substr(created_at, 1, 10) AS day, COUNT(*) AS cnt
            FROM predictions
            GROUP BY day
            ORDER BY day ASC
            """
        ).fetchall()
        predictions_over_time = [
            {"date": r["day"], "count": int(r["cnt"])} for r in daily_rows
        ]

        recent_rows = conn.execute(
            """
            SELECT id, original_filename, original_image_ref, predicted_class,
                   confidence, confidence_level, model_architecture,
                   processing_time_ms, created_at
            FROM predictions
            ORDER BY created_at DESC
            LIMIT 5
            """
        ).fetchall()
        recent_predictions = []
        for r in recent_rows:
            d = dict(r)
            d["confidence_percent"] = round(float(d["confidence"]) * 100.0, 2)
            recent_predictions.append(d)

    return {
        "total_predictions": total,
        "class_counts": class_counts,
        "avg_confidence_percent": avg_conf_pct,
        "avg_processing_time_ms": avg_time_ms,
        "most_frequent_class": most_frequent,
        "confidence_distribution": confidence_dist,
        "model_usage": model_usage,
        "predictions_over_time": predictions_over_time,
        "recent_predictions": recent_predictions,
    }


def get_model_analytics(artifacts_dir: Path | str) -> dict:
    """Load genuine Phase 3 evaluation and training artifacts without fabricating metrics."""
    artifacts = Path(artifacts_dir)
    if not artifacts.exists():
        return {
            "available": False,
            "reason": "Artifacts directory does not exist.",
            "trained_models": [],
            "baseline_models": [],
            "best_model": None,
            "histories": {},
            "comparison_chart": None,
        }

    comp_path = artifacts / "model_comparison.json"
    trained_models: list[dict] = []
    baseline_models: list[dict] = []
    best_model = None
    comparison_complete = False

    if comp_path.exists():
        try:
            comp = json.loads(comp_path.read_text(encoding="utf-8"))
            trained_models = comp.get("trained_models", [])
            baseline_models = comp.get("baseline_models", [])
            best_model = comp.get("best_model")
            comparison_complete = bool(comp.get("comparison_complete", False))
        except Exception as exc:
            logger.warning("Failed to parse %s: %s", comp_path, exc)
    else:
        for eval_file in sorted(artifacts.glob("eval_*.json")):
            try:
                entry = json.loads(eval_file.read_text(encoding="utf-8"))
                if entry.get("best_val_acc") is None:
                    entry["best_val_acc_display"] = "N/A"
                    entry["model_group"] = "baseline"
                    baseline_models.append(entry)
                else:
                    entry["best_val_acc_display"] = f"{entry['best_val_acc']:.4f}"
                    entry["model_group"] = "trained"
                    trained_models.append(entry)
            except Exception as exc:
                logger.warning("Failed to parse %s: %s", eval_file, exc)

    for entry in trained_models + baseline_models:
        cm_img = entry.get("confusion_matrix_image")
        if cm_img:
            cm_name = Path(cm_img).name
            entry["confusion_matrix_filename"] = (
                cm_name if (artifacts / cm_name).exists() else None
            )
        else:
            entry["confusion_matrix_filename"] = None

    histories: dict[str, dict] = {}
    for hist_file in sorted(artifacts.glob("history_*.json")):
        try:
            hist = json.loads(hist_file.read_text(encoding="utf-8"))
            arch = hist.get("architecture") or hist_file.stem.replace("history_", "")
            curve_png = f"history_{arch}.png"
            hist["curve_filename"] = (
                curve_png if (artifacts / curve_png).exists() else None
            )
            histories[arch] = hist
        except Exception as exc:
            logger.warning("Failed to parse %s: %s", hist_file, exc)

    comparison_chart = (
        "model_comparison.png"
        if (artifacts / "model_comparison.png").exists()
        else None
    )

    available = bool(trained_models or baseline_models)
    return {
        "available": available,
        "comparison_complete": comparison_complete,
        "best_model": best_model,
        "trained_models": trained_models,
        "baseline_models": baseline_models,
        "histories": histories,
        "comparison_chart": comparison_chart,
    }
