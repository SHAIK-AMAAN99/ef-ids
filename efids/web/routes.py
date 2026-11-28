"""Local analyst dashboard routes backed by frozen artifacts."""

from flask import Blueprint, current_app, jsonify, render_template, request
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from efids.data.preprocess import _sha256
from efids.evaluation_manifest import check_hash, read_json
from efids.inference import InvalidFeatures, predict_and_explain
from efids.plots import check_report


dashboard = Blueprint("dashboard", __name__)


@dashboard.after_request
def prevent_prediction_caching(response):
    if request.endpoint == "dashboard.predict":
        response.cache_control.no_store = True
    return response


def saved_metrics(runs_dir, manifest_path):
    frozen = read_json(manifest_path)
    digest = _sha256(manifest_path)
    evaluation = runs_dir / (frozen["experiment"] + "_step7_evaluation")
    cohorts = {"validation": {}, "full_test": {}, "filtered_test": {}}
    checkpoints = {}
    for role, run in frozen["runs"].items():
        directory = evaluation / role
        attempt = read_json(directory / "attempt.json")
        if (attempt["status"] != "complete" or attempt["role"] != role or attempt["run"] != run["directory"]
                or attempt["manifest_sha256"] != digest):
            raise ValueError("Expected a completed evaluation for the frozen run")
        check_hash(directory / "metrics.json", attempt["metrics_sha256"])
        report = read_json(directory / "metrics.json")
        if report["role"] != role:
            raise ValueError("Saved evaluation role differs")
        check_report(report, frozen, digest)
        unit, model = ("epoch", "centralized") if role == "centralized" else ("round", "federated_global")
        selected = run["selection"][unit]
        path = runs_dir / run["directory"] / "history.json"
        check_hash(path, run["history_sha256"])
        rows = [row["validation"] for row in read_json(path) if row[unit] == selected]
        if (len(rows) != 1 or rows[0]["split"] != "validation"
                or rows[0]["macro_f1"] != run["selection"]["validation_macro_f1"]
                or rows[0]["class_labels"] != frozen["class_labels"]):
            raise ValueError("Selected validation result differs from the frozen checkpoint")
        cohorts["validation"][model] = rows[0]
        for name, result in report["models"].items():
            checkpoints[name] = {"unit": unit, "selected": selected, "run": run["directory"]}
            for cohort, scores in result["cohorts"].items():
                cohorts[cohort][name] = scores
    return {"experiment": frozen["experiment"], "class_labels": frozen["class_labels"],
            "checkpoints": checkpoints, "cohorts": cohorts}


@dashboard.get("/")
def index():
    return render_template("index.html")


@dashboard.get("/api/health")
def health():
    if current_app.extensions["inference_bundle"] is None:
        return jsonify(status="unavailable", error="The inference bundle is unavailable."), 503
    return jsonify(status="ready", model=current_app.config["MODEL_INFO"])


@dashboard.get("/api/metrics")
def metrics():
    try:
        result = saved_metrics(current_app.config["RUNS_DIR"], current_app.config["FROZEN_MANIFEST"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        current_app.logger.warning("Saved results unavailable: %s", exc)
        return jsonify(error="The saved experiment results are unavailable."), 503
    return jsonify(result)


@dashboard.post("/api/predict")
def predict():
    bundle = current_app.extensions["inference_bundle"]
    if bundle is None:
        return jsonify(error="The inference bundle is unavailable."), 503
    if not request.is_json:
        return jsonify(error="Send the record as application/json."), 400
    try:
        body = request.get_json()
    except RequestEntityTooLarge:
        return jsonify(error="Send one record smaller than 128 KiB."), 400
    except (BadRequest, RecursionError):
        return jsonify(error="The request body must be valid JSON."), 400
    if not isinstance(body, dict) or set(body) != {"features"}:
        return jsonify(error="Send an object with a single 'features' array or named feature object."), 400
    try:
        return jsonify(predict_and_explain(body["features"], bundle))
    except InvalidFeatures as exc:
        return jsonify(error=str(exc)), 400


@dashboard.app_errorhandler(500)
def internal_error(_error):
    # Flask logs the original exception and traceback before invoking this handler.
    return jsonify(error="An unexpected server error occurred."), 500
