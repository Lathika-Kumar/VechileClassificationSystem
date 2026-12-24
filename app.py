"""Flask application entry point for the Vehicle Type Classification System."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import torch

from flask import (
    Flask,
    Response,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from werkzeug.exceptions import RequestEntityTooLarge

from config import Config
from database import init_db
from models import ModelLoadError, VehicleClassifier, load_model
from models.classifier import InferenceError, ModelUnavailableError
from services import (
    UploadValidationError,
    delete_prediction,
    export_predictions_csv,
    get_dashboard_stats,
    get_model_analytics,
    get_prediction_by_id,
    query_predictions,
    run_prediction_pipeline,
)


def configure_logging(level_name: str) -> None:
    """Configure structured application logging."""
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def create_app(config_class: type[Config] = Config) -> Flask:
    """Create and configure the Flask application."""
    configure_logging(config_class.LOG_LEVEL)
    logger = logging.getLogger(__name__)

    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )
    app.config.from_object(config_class)

    if os.environ.get("TORCH_NUM_THREADS"):
        try:
            torch.set_num_threads(int(os.environ["TORCH_NUM_THREADS"]))
        except (ValueError, RuntimeError):
            pass

    if not config_class.SECRET_KEY_FROM_ENV:
        logger.warning(
            "SECRET_KEY is not set in environment; using an ephemeral generated key."
        )

    upload_dir = Path(app.config["UPLOAD_FOLDER"])
    upload_dir.mkdir(parents=True, exist_ok=True)
    gradcam_dir = Path(app.config["GRADCAM_DIR"])
    gradcam_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = Path(app.config["ARTIFACTS_DIR"])
    db_target: Path | str = (
        app.config["DATABASE_URL"]
        if app.config.get("DATABASE_URL")
        else Path(app.config["DATABASE_PATH"])
    )
    init_db(db_target)

    loaded_model = None
    model_load_error: str | None = None
    try:
        loaded_model = load_model(
            model_path=Path(app.config["MODEL_PATH"]),
            expected_classes=app.config["EXPECTED_CLASSES"],
        )
    except ModelLoadError as exc:
        model_load_error = str(exc)
        logger.error("Model failed to load: %s", model_load_error)

    classifier = VehicleClassifier(
        loaded_model=loaded_model,
        high_threshold=app.config["HIGH_CONFIDENCE_THRESHOLD"],
        medium_threshold=app.config["MEDIUM_CONFIDENCE_THRESHOLD"],
    )

    app.extensions["classifier"] = classifier
    app.extensions["loaded_model"] = loaded_model
    app.extensions["model_load_error"] = model_load_error

    @app.context_processor
    def inject_globals():
        return {
            "active_architecture": loaded_model.architecture if loaded_model else None,
            "model_loaded": classifier.is_ready,
        }

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_err: RequestEntityTooLarge):
        max_mb = app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)
        message = f"File exceeds the maximum allowed size of {max_mb} MB."
        if request.path.startswith("/api/"):
            return jsonify({"error": message}), 413
        flash(message, "danger")
        return redirect(url_for("classify"))

    @app.route("/favicon.ico")
    def favicon():
        return ("", 204)

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify(
            {
                "status": "ok" if classifier.is_ready else "degraded",
                "model_loaded": classifier.is_ready,
                "architecture": loaded_model.architecture if loaded_model else None,
                "device": str(loaded_model.device) if loaded_model else None,
                "classes": list(loaded_model.classes) if loaded_model else [],
                "image_size": loaded_model.image_size if loaded_model else None,
                "database": "postgresql" if isinstance(db_target, str) else db_target.name,
                "error": model_load_error,
            }
        ), (200 if classifier.is_ready else 503)

    @app.route("/artifacts/<path:filename>", methods=["GET"])
    def serve_artifact(filename: str):
        if not filename.lower().endswith(".png"):
            abort(404)
        base_resolved = artifacts_dir.resolve()
        target_resolved = (base_resolved / filename).resolve()
        if not target_resolved.is_relative_to(base_resolved) or not target_resolved.is_file():
            abort(404)
        return send_from_directory(base_resolved, filename)

    def _process_classification_request():
        context = {
            "active_page": "classify",
            "prediction": None,
            "prediction_id": None,
            "confidence": None,
            "confidence_percent": None,
            "confidence_level": None,
            "is_uncertain": False,
            "decision": None,
            "uploaded_filename": None,
            "top_predictions": None,
            "processing_time_ms": None,
            "gradcam_urls": None,
            "gradcam_layer": None,
            "gradcam_error": None,
            "high_threshold": int(app.config["HIGH_CONFIDENCE_THRESHOLD"] * 100),
            "medium_threshold": int(app.config["MEDIUM_CONFIDENCE_THRESHOLD"] * 100),
            "max_upload_bytes": int(app.config["MAX_CONTENT_LENGTH"]),
            "max_upload_mb": int(app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)),
        }

        if request.method == "POST":
            if not classifier.is_ready or loaded_model is None:
                flash(
                    f"Model unavailable: {model_load_error or 'Not loaded.'}",
                    "danger",
                )
                return redirect(url_for("classify"))

            if "file" not in request.files:
                flash("No file part in the request.", "warning")
                return redirect(url_for("classify"))

            try:
                pipeline_res = run_prediction_pipeline(
                    file=request.files["file"],
                    classifier=classifier,
                    loaded_model=loaded_model,
                    upload_dir=upload_dir,
                    gradcam_dir=gradcam_dir,
                    db_path=db_target,
                    allowed_extensions=app.config["ALLOWED_EXTENSIONS"],
                )
                pred = pipeline_res.prediction
                gradcam_urls = None
                if pipeline_res.heatmap_ref and pipeline_res.overlay_ref:
                    gradcam_urls = {
                        "original": url_for("static", filename=pipeline_res.original_ref),
                        "heatmap": url_for("static", filename=pipeline_res.heatmap_ref),
                        "overlay": url_for("static", filename=pipeline_res.overlay_ref),
                    }

                context.update(
                    {
                        "prediction_id": pipeline_res.prediction_id,
                        "prediction": pred.predicted_class,
                        "confidence": pred.confidence,
                        "confidence_percent": pred.confidence_percent,
                        "confidence_level": pred.confidence_level,
                        "is_uncertain": pred.is_uncertain,
                        "decision": pred.status,
                        "top_predictions": pred.top_predictions,
                        "processing_time_ms": pred.processing_time_ms,
                        "uploaded_filename": pipeline_res.uploaded_filename,
                        "gradcam_urls": gradcam_urls,
                        "gradcam_layer": pipeline_res.gradcam_layer,
                        "gradcam_error": pipeline_res.gradcam_error,
                    }
                )
            except (UploadValidationError, ModelUnavailableError, InferenceError) as exc:
                logger.warning("Upload/prediction rejected: %s", exc)
                flash(str(exc), "danger")
                return redirect(url_for("classify"))
            except Exception as exc:
                logger.exception("Unexpected error processing upload")
                flash(f"Unexpected error processing file: {exc}", "danger")
                return redirect(url_for("classify"))

        return render_template("classify.html", **context)

    @app.route("/", methods=["GET", "POST"])
    def index():
        if request.method == "POST":
            return _process_classification_request()
        return redirect(url_for("dashboard"))

    @app.route("/dashboard", methods=["GET"])
    def dashboard():
        stats = get_dashboard_stats(db_target)
        return render_template(
            "dashboard.html",
            active_page="dashboard",
            stats=stats,
        )

    @app.route("/classify", methods=["GET", "POST"])
    def classify():
        return _process_classification_request()

    @app.route("/analytics", methods=["GET"])
    def analytics():
        analytics_data = get_model_analytics(artifacts_dir)
        return render_template(
            "analytics.html",
            active_page="analytics",
            analytics=analytics_data,
        )

    @app.route("/about", methods=["GET"])
    def about():
        return render_template("about.html", active_page="about")

    @app.route("/history", methods=["GET"])
    def history():
        search = request.args.get("search", "").strip()
        vehicle_class = request.args.get("vehicle_class", "").strip()
        architecture = request.args.get("architecture", "").strip()
        confidence_level = request.args.get("confidence_level", "").strip()
        date_from = request.args.get("date_from", "").strip()
        date_to = request.args.get("date_to", "").strip()
        sort = request.args.get("sort", "newest").strip()
        page = request.args.get("page", 1, type=int)

        paginated = query_predictions(
            db_path=db_target,
            search=search,
            vehicle_class=vehicle_class,
            architecture=architecture,
            confidence_level=confidence_level,
            date_from=date_from,
            date_to=date_to,
            sort=sort,
            page=page,
            per_page=10,
        )

        return render_template(
            "history.html",
            active_page="history",
            paginated=paginated,
            classes=app.config["EXPECTED_CLASSES"],
            filters={
                "search": search,
                "vehicle_class": vehicle_class,
                "architecture": architecture,
                "confidence_level": confidence_level,
                "date_from": date_from,
                "date_to": date_to,
                "sort": sort,
            },
        )

    @app.route("/history/<prediction_id>", methods=["GET"])
    def prediction_detail(prediction_id: str):
        record = get_prediction_by_id(db_target, prediction_id)
        if record is None:
            flash("Prediction record not found.", "warning")
            return redirect(url_for("history"))
        return render_template(
            "prediction_detail.html",
            active_page="history",
            record=record,
        )

    @app.route("/history/<prediction_id>/delete", methods=["POST"])
    def delete_history_record(prediction_id: str):
        managed_static_root = gradcam_dir.parent.parent
        deleted = delete_prediction(
            db_path=db_target,
            prediction_id=prediction_id,
            managed_static_dir=managed_static_root,
        )
        if deleted:
            flash("Prediction record and associated assets deleted.", "success")
        else:
            flash("Prediction record not found.", "warning")
        return redirect(url_for("history"))

    @app.route("/history/export", methods=["GET"])
    def export_history():
        csv_data = export_predictions_csv(
            db_path=db_target,
            search=request.args.get("search", "").strip(),
            vehicle_class=request.args.get("vehicle_class", "").strip(),
            architecture=request.args.get("architecture", "").strip(),
            confidence_level=request.args.get("confidence_level", "").strip(),
            date_from=request.args.get("date_from", "").strip(),
            date_to=request.args.get("date_to", "").strip(),
            sort=request.args.get("sort", "newest").strip(),
        )
        return Response(
            csv_data,
            mimetype="text/csv",
            headers={
                "Content-Disposition": "attachment; filename=prediction_history.csv"
            },
        )

    return app


app = create_app()

if __name__ == "__main__":
    app.run(
        host=Config.HOST,
        port=Config.PORT,
        debug=Config.DEBUG,
    )
