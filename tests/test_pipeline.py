"""Exercise the stage boundaries on temporary synthetic CSVs."""

import numpy as np
import torch
import yaml

from efids.build_bundle import build_bundle
from efids.config import load_config
from efids.data.partition import run_partition
from efids.data.preprocess import _sha256, _write_json, preprocess
from efids.evaluate import evaluate
from efids.evaluation_manifest import freeze, read_json
from efids.plots import render
from efids.run_federated import run_federated
from efids.train_centralized import run_centralized
from efids.web import create_app
from test_preprocessing import dataset


def test_synthetic_csvs_to_two_rounds_reports_bundle_and_dashboard(tmp_path, dataset):
    raw, _, _ = dataset
    settings = load_config().to_dict()
    settings["experiment"].update(name="integration", runs_dir=str(tmp_path / "runs"))
    settings["data"].update(raw_dir=str(raw), processed_dir=str(tmp_path / "prepared"))
    settings["web"]["bundle_dir"] = str(tmp_path / "bundle")
    settings["partition"].update(num_clients=2, min_classes=2, min_records=10)
    settings["centralized"]["epochs"] = 2
    settings["federated"].update(rounds=2, local_epochs=1)
    settings["explanation"].update(background_size=8, importance_sample_size=3)
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    config = load_config(path)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        data = preprocess(config).processed_dir
        run_partition(config)
        central = run_centralized(config)
        federated = run_federated(config)
        manifest = tmp_path / "frozen.json"
        _write_json(manifest, freeze(central, federated))
        history = read_json(federated / "history.json")
        assert [(row["round"], len(row["clients"])) for row in history] == [(1, 2), (2, 2)]
        for folder in (central, federated):
            assert read_json(folder / "summary.json")["test_evaluated"] is False
            assert (folder / "final_model.pt").is_file()
        reports = [evaluate(folder, manifest, path) for folder in (central, federated)]
        comparison = tmp_path / "comparison"
        render(reports, comparison, manifest)
        assert (comparison / "comparison.csv").is_file()
        assert len(list(comparison.glob("confusion_*.png"))) == 4
        bundle = build_bundle(federated, config, frozen_path=manifest)
        assert (bundle / "shap_importance.png").is_file()
        pin = tmp_path / "pin.sha256"
        pin.write_text(_sha256(bundle / "manifest.json"), encoding="ascii")
        dashboard = create_app(path, manifest, pin).test_client()
        assert dashboard.get("/api/health").get_json()["status"] == "ready"
        cohorts = dashboard.get("/api/metrics").get_json()["cohorts"]
        assert set(cohorts["full_test"]) == set(cohorts["filtered_test"]) == {
            "centralized", "federated_global", "client_0", "client_1"}
        row = np.load(data / "X_raw.npy")[0].tolist()
        response = dashboard.post("/api/predict", json={"features": row})
        assert response.status_code == 200
        assert len(response.get_json()["contributions"]) == config.model.input_dim
    finally:
        torch.set_num_threads(previous_threads)
