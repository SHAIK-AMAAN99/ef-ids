"""Exercise the Flask interface with a checksummed toy bundle and saved scores."""

import logging

import numpy as np
import pytest
import yaml

from efids.data.preprocess import _sha256, _write_json
from efids.evaluation_manifest import read_json
from efids.metrics import classification_report
from efids.web import create_app
from test_explanation import built, source  # Reuse the saved two-logit model and its fitted scaler.


@pytest.fixture
def app(source, built):
    config, _, _, frozen = source
    return create_app(config.source_path, frozen, built / "manifest.sha256")


def test_dashboard_assets_health_and_loopback(app, built):
    client = app.test_client()
    html = client.get("/").get_data(as_text=True)
    assert "Performance overview" in html and "Record analysis" in html
    for url in ("/static/console.css", "/static/console.js"):
        assert url in html and client.get(url).status_code == 200
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json["status"] == "ready"
    assert health.json["model"]["checkpoint_sha256"] == _sha256(built / "best_model.pt")
    assert health.json["model"]["feature_columns"] == list(app.extensions["inference_bundle"].features)
    assert client.get("/api/health", environ_overrides={"REMOTE_ADDR": "192.0.2.1"}).status_code == 403
    assert client.get("/api/health", base_url="http://other.invalid").status_code == 400


@pytest.mark.parametrize("named, label, status", [(False, "Benign", "NORMAL"), (True, "Gafgyt: Combo", "ATTACK")])
def test_valid_prediction_and_signed_ranking(app, named, label, status):
    bundle = app.extensions["inference_bundle"]
    scaled = np.zeros((1, 115), dtype=np.float32)
    scaled[0, :2] = (1, 3) if named else (3, 1)
    raw = bundle.scaler.inverse_transform(scaled)[0].tolist()
    features = dict(reversed(list(zip(bundle.features, raw)))) if named else raw
    response = app.test_client().post("/api/predict", json={"features": features})
    assert response.status_code == 200 and response.cache_control.no_store
    data = response.json
    assert (data["predicted_class"], data["status"]) == (label, status)
    assert data["confidence"] == pytest.approx(np.exp(2) / (np.exp(2) + np.exp(-2)))
    values = [item["contribution"] for item in data["contributions"]]
    assert len(values) == 115 and min(values) < 0 < max(values)
    assert list(map(abs, values)) == sorted(map(abs, values), reverse=True)
    assert data["top_features"] == data["contributions"][:bundle.settings.top_k]
    assert sum(values) + data["base_value"] == pytest.approx(data["logit"], abs=1e-5)


@pytest.mark.parametrize("body, content_type, detail", [
    ("{}", "text/plain", "application/json"), ("{", "application/json", "valid JSON"),
    ("[]", "application/json", "single 'features'"), ('{"features":[1,2]}', "application/json", "115"),
    ('{"features":{"wrong":1}}', "application/json", "Missing 115"),
    ('{"features":[' + "0," * 114 + "true]}", "application/json", "real numbers"),
    ('{"features":[' + "0," * 114 + "1e999]}", "application/json", "finite"),
    (" " * (128 * 1024 + 1), "application/json", "128 KiB"),
], ids=["content-type", "malformed", "envelope", "length", "names", "boolean", "infinite", "size-limit"])
def test_invalid_record_has_details_and_is_not_retained(app, body, content_type, detail, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = app.test_client()
    response = client.post("/api/predict", data=body, content_type=content_type)
    assert response.status_code == 400 and detail in response.json["error"]
    assert response.cache_control.no_store and "Set-Cookie" not in response.headers
    assert not list(tmp_path.iterdir()) and "predictions" not in app.extensions


@pytest.mark.parametrize("fault", ["missing_bundle", "unapproved_digest", "different_frozen_run"])
def test_unavailable_bundle_returns_503(source, built, tmp_path, fault):
    config, _, _, frozen = source
    settings = config.to_dict()
    digest = built / "manifest.sha256"
    if fault == "missing_bundle":
        settings["web"]["bundle_dir"] = str(tmp_path / "absent")
    elif fault == "unapproved_digest":
        digest = tmp_path / "pin"
        digest.write_text("0" * 64)
    else:
        definition = read_json(frozen)
        definition["runs"]["federated"]["directory"] = "different"
        frozen = tmp_path / "other.json"
        _write_json(frozen, definition)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    client = create_app(path, frozen, digest).test_client()
    assert client.get("/").status_code == 200
    assert client.get("/api/health").status_code == 503
    response = client.post("/api/predict", json={"features": [0] * 115})
    assert response.status_code == 503 and response.cache_control.no_store


def test_internal_value_error_is_logged_and_generic(app, monkeypatch, caplog, tmp_path):
    monkeypatch.chdir(tmp_path)
    def fail(*args):
        raise ValueError("private reconstruction failure")
    monkeypatch.setattr("efids.web.routes.predict_and_explain", fail)
    with caplog.at_level(logging.ERROR):
        response = app.test_client().post("/api/predict", json={"features": [0] * 115})
    assert response.status_code == 500 and response.json == {"error": "An unexpected server error occurred."}
    assert any(row.exc_info and "private reconstruction failure" in str(row.exc_info[1]) for row in caplog.records)
    assert response.cache_control.no_store and not list(tmp_path.iterdir())


def test_metrics_serve_only_verified_saved_cohorts(app, tmp_path):
    labels = ["Benign", "Attack"]
    full = classification_report([[3, 1], [0, 3]], labels)
    filtered = classification_report([[2, 1], [0, 2]], labels)
    validation = {**classification_report([[2, 2], [1, 3]], labels), "split": "validation", "class_labels": labels}
    root = tmp_path / "toy_step7_evaluation"
    path = tmp_path / "frozen.json"
    frozen = {"experiment": "toy", "class_labels": labels, "runs": {},
              "cohorts": {"full_test": {"support": [4, 3]}, "filtered_test": {"support": [3, 2]}}}
    for role, unit, names in (("centralized", "epoch", ["centralized"]),
                              ("federated", "round", ["federated_global", *(f"client_{i}" for i in range(5))])):
        directory = tmp_path / role
        directory.mkdir()
        history = directory / "history.json"
        _write_json(history, [{unit: 1, "validation": validation}])
        frozen["runs"][role] = {"directory": role, "history_sha256": _sha256(history),
                                "selection": {unit: 1, "validation_macro_f1": validation["macro_f1"]},
                                "models": {key: {"sha256": key} for key in names}}
    _write_json(path, frozen)
    digest = _sha256(path)
    for role, run in frozen["runs"].items():
        directory = root / role
        directory.mkdir(parents=True)
        _write_json(directory / "metrics.json", {"role": role, "format_version": 1, "manifest_sha256": digest,
                    "class_labels": labels, "selection": run["selection"], "cohorts": frozen["cohorts"],
                    "models": {key: {"checkpoint_sha256": key, "cohorts": {"full_test": full, "filtered_test": filtered}}
                               for key in run["models"]}})
        _write_json(directory / "attempt.json", {"role": role, "run": role, "manifest_sha256": digest,
                    "status": "complete", "metrics_sha256": _sha256(directory / "metrics.json")})
    app.config.update(RUNS_DIR=tmp_path, FROZEN_MANIFEST=path)
    client = app.test_client()
    response = client.get("/api/metrics")
    assert response.status_code == 200
    cohorts = response.json["cohorts"]
    assert cohorts["validation"] == {"centralized": validation, "federated_global": validation}
    assert len(cohorts["full_test"]) == len(cohorts["filtered_test"]) == 7
    assert all(row == full for row in cohorts["full_test"].values())
    assert all(row == filtered for row in cohorts["filtered_test"].values())
    (root / "centralized" / "metrics.json").write_text("{}")
    assert client.get("/api/metrics").status_code == 503
    assert client.get("/api/health").status_code == 200
