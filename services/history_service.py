"""SQLite prediction history persistence, filtering, CSV export, and safe deletion."""

from __future__ import annotations

import csv
import io
import json
import logging
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from database.models import get_connection

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PaginatedPredictions:
    """Paginated query result with available filter options."""

    items: list[dict]
    total: int
    page: int
    per_page: int
    total_pages: int
    architectures: list[str]


def _row_to_dict(row) -> dict:
    item = dict(row)
    item["confidence_percent"] = round(float(item["confidence"]) * 100.0, 2)
    try:
        item["top_predictions"] = json.loads(item["top_predictions_json"])
    except (TypeError, ValueError):
        item["top_predictions"] = []
    return item


def save_prediction(
    db_path: Path | str,
    prediction_id: str,
    original_filename: str,
    original_image_ref: str,
    predicted_class: str,
    confidence: float,
    confidence_level: str,
    confidence_status: str,
    top_predictions: list[dict],
    processing_time_ms: float,
    model_architecture: str,
    gradcam_heatmap_ref: str | None = None,
    gradcam_overlay_ref: str | None = None,
    created_at: str | None = None,
) -> dict:
    """Persist a successful prediction record to SQLite."""
    timestamp = created_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    top_json = json.dumps(top_predictions)

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO predictions (
                id, original_filename, original_image_ref,
                gradcam_heatmap_ref, gradcam_overlay_ref,
                predicted_class, confidence, confidence_level,
                confidence_status, top_predictions_json,
                processing_time_ms, model_architecture, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                prediction_id,
                original_filename,
                original_image_ref,
                gradcam_heatmap_ref,
                gradcam_overlay_ref,
                predicted_class,
                float(confidence),
                confidence_level,
                confidence_status,
                top_json,
                float(processing_time_ms),
                model_architecture,
                timestamp,
            ),
        )

    return {
        "id": prediction_id,
        "original_filename": original_filename,
        "original_image_ref": original_image_ref,
        "gradcam_heatmap_ref": gradcam_heatmap_ref,
        "gradcam_overlay_ref": gradcam_overlay_ref,
        "predicted_class": predicted_class,
        "confidence": float(confidence),
        "confidence_percent": round(float(confidence) * 100.0, 2),
        "confidence_level": confidence_level,
        "confidence_status": confidence_status,
        "top_predictions": top_predictions,
        "processing_time_ms": float(processing_time_ms),
        "model_architecture": model_architecture,
        "created_at": timestamp,
    }


def _build_where_clause(
    search: str | None = None,
    vehicle_class: str | None = None,
    architecture: str | None = None,
    confidence_level: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> tuple[str, list]:
    clauses: list[str] = []
    params: list = []

    if search and search.strip():
        like = f"%{search.strip()}%"
        clauses.append("(original_filename LIKE ? OR id LIKE ?)")
        params.extend([like, like])

    if vehicle_class and vehicle_class.strip():
        clauses.append("predicted_class = ?")
        params.append(vehicle_class.strip().lower())

    if architecture and architecture.strip():
        clauses.append("model_architecture = ?")
        params.append(architecture.strip().lower())

    if confidence_level and confidence_level.strip():
        clauses.append("confidence_level = ?")
        params.append(confidence_level.strip().lower())

    if date_from and date_from.strip():
        clauses.append("created_at >= ?")
        params.append(f"{date_from.strip()}T00:00:00Z")

    if date_to and date_to.strip():
        clauses.append("created_at <= ?")
        params.append(f"{date_to.strip()}T23:59:59Z")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return where_sql, params


def query_predictions(
    db_path: Path | str,
    search: str | None = None,
    vehicle_class: str | None = None,
    architecture: str | None = None,
    confidence_level: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    sort: str = "newest",
    page: int = 1,
    per_page: int = 10,
) -> PaginatedPredictions:
    """Query prediction history using parameterized SQL with filtering and pagination."""
    where_sql, params = _build_where_clause(
        search=search,
        vehicle_class=vehicle_class,
        architecture=architecture,
        confidence_level=confidence_level,
        date_from=date_from,
        date_to=date_to,
    )
    order_dir = "ASC" if sort == "oldest" else "DESC"
    safe_page = max(1, int(page))
    safe_per_page = max(1, min(100, int(per_page)))
    offset = (safe_page - 1) * safe_per_page

    with get_connection(db_path) as conn:
        total = int(
            conn.execute(
                f"SELECT COUNT(*) AS cnt FROM predictions {where_sql}",
                params,
            ).fetchone()["cnt"]
        )

        rows = conn.execute(
            f"""
            SELECT * FROM predictions
            {where_sql}
            ORDER BY created_at {order_dir}
            LIMIT ? OFFSET ?
            """,
            [*params, safe_per_page, offset],
        ).fetchall()

        arch_rows = conn.execute(
            "SELECT DISTINCT model_architecture FROM predictions ORDER BY model_architecture ASC"
        ).fetchall()

    total_pages = max(1, math.ceil(total / safe_per_page))
    return PaginatedPredictions(
        items=[_row_to_dict(r) for r in rows],
        total=total,
        page=min(safe_page, total_pages),
        per_page=safe_per_page,
        total_pages=total_pages,
        architectures=[r["model_architecture"] for r in arch_rows],
    )


def get_prediction_by_id(db_path: Path | str, prediction_id: str) -> dict | None:
    """Fetch a single prediction record by ID."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM predictions WHERE id = ?",
            (prediction_id,),
        ).fetchone()
    return _row_to_dict(row) if row is not None else None


def _safe_remove_asset(static_root: Path, relative_ref: str | None) -> bool:
    """Delete a managed static asset only if it resolves strictly inside static_root."""
    if not relative_ref:
        return False
    try:
        base_resolved = static_root.resolve()
        target_resolved = (base_resolved / relative_ref).resolve()
        if not target_resolved.is_relative_to(base_resolved):
            logger.warning(
                "Blocked deletion outside managed directory: %s", target_resolved
            )
            return False
        if target_resolved.is_file():
            target_resolved.unlink(missing_ok=True)
            return True
    except Exception as exc:
        logger.warning("Failed to remove asset %s: %s", relative_ref, exc)
    return False


def delete_prediction(
    db_path: Path | str,
    prediction_id: str,
    managed_static_dir: Path | str,
) -> bool:
    """Delete a prediction record and safely clean up its managed image assets."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT original_image_ref, gradcam_heatmap_ref, gradcam_overlay_ref
            FROM predictions WHERE id = ?
            """,
            (prediction_id,),
        ).fetchone()
        if row is None:
            return False

        conn.execute("DELETE FROM predictions WHERE id = ?", (prediction_id,))

    static_root = Path(managed_static_dir)
    for ref in (
        row["original_image_ref"],
        row["gradcam_heatmap_ref"],
        row["gradcam_overlay_ref"],
    ):
        _safe_remove_asset(static_root, ref)

    return True


def export_predictions_csv(
    db_path: Path | str,
    search: str | None = None,
    vehicle_class: str | None = None,
    architecture: str | None = None,
    confidence_level: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    sort: str = "newest",
) -> str:
    """Export filtered prediction history as CSV without exposing server filesystem paths."""
    where_sql, params = _build_where_clause(
        search=search,
        vehicle_class=vehicle_class,
        architecture=architecture,
        confidence_level=confidence_level,
        date_from=date_from,
        date_to=date_to,
    )
    order_dir = "ASC" if sort == "oldest" else "DESC"

    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT * FROM predictions
            {where_sql}
            ORDER BY created_at {order_dir}
            """,
            params,
        ).fetchall()

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "prediction_id",
            "original_filename",
            "predicted_class",
            "confidence_percent",
            "confidence_level",
            "confidence_status",
            "model_architecture",
            "processing_time_ms",
            "top_3_predictions",
            "created_at",
        ]
    )

    for row in rows:
        item = _row_to_dict(row)
        top3_str = "; ".join(
            f"{t['class']}:{t['percent']}%" for t in item["top_predictions"]
        )
        writer.writerow(
            [
                item["id"],
                item["original_filename"],
                item["predicted_class"],
                item["confidence_percent"],
                item["confidence_level"],
                item["confidence_status"],
                item["model_architecture"],
                item["processing_time_ms"],
                top3_str,
                item["created_at"],
            ]
        )

    return buffer.getvalue()
