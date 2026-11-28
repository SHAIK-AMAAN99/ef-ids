"""Analyst dashboard and Flask API package."""

from pathlib import Path

from flask import Flask, abort, request

from efids.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config
from efids.data.preprocess import _sha256
from efids.evaluation_manifest import DEFAULT_MANIFEST, check_hash, read_json
from efids.inference import load_bundle
from efids.web.routes import dashboard


BUNDLE_DIGEST = PROJECT_ROOT / "configs" / "inference_bundle.sha256"


def create_app(config_path=DEFAULT_CONFIG_PATH, manifest_path=DEFAULT_MANIFEST, bundle_digest_path=BUNDLE_DIGEST):
    config = load_config(config_path)
    if config.web.host != "127.0.0.1":
        raise ValueError("The analyst dashboard requires web.host 127.0.0.1")
    app = Flask(__name__)
    app.config.update(TRUSTED_HOSTS=["127.0.0.1", "localhost"], MAX_CONTENT_LENGTH=128 * 1024,
                      RUNS_DIR=config.experiment.runs_dir, FROZEN_MANIFEST=Path(manifest_path))
    app.json.sort_keys = False
    directory = config.web.bundle_dir
    app.extensions["inference_bundle"] = None
    try:
        check_hash(directory / "manifest.json", Path(bundle_digest_path).read_text(encoding="ascii").strip())
        meta = read_json(directory / "manifest.json")
        frozen = read_json(Path(manifest_path))["runs"]["federated"]
        checkpoint = frozen["models"]["federated_global"]["sha256"]
        if (meta["evaluation_manifest_sha256"] != _sha256(Path(manifest_path))
                or meta["run"] != frozen["directory"] or meta["selection"] != frozen["selection"]
                or meta["files"]["best_model.pt"] != checkpoint):
            raise ValueError("Bundle identity differs from the frozen federated checkpoint")
        bundle = load_bundle(directory)
        app.extensions["inference_bundle"] = bundle
        app.config["MODEL_INFO"] = {"run": meta["run"], "round": meta["selection"]["round"],
                                    "checkpoint_sha256": checkpoint, "bundle_dir": str(directory),
                                    "feature_columns": list(bundle.features), "explainer": meta["explainer"]}
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        app.logger.warning("Inference bundle unavailable at %s: %s", directory, exc)

    @app.before_request
    def local_requests_only():
        if request.remote_addr != "127.0.0.1":
            abort(403)

    app.register_blueprint(dashboard)
    return app
