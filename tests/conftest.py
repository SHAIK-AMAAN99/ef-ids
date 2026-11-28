"""A small, verified on-disk partition shared by both trainer test suites."""

import hashlib
import json

import joblib
import numpy as np
import pytest
import yaml
from sklearn.preprocessing import StandardScaler

from efids.config import load_config
from efids.data.partition import run_partition
from efids.data.preprocess import CLASS_LABELS, _processing_config, fixed_label_encoder


@pytest.fixture
def prepared(tmp_path):
    settings = load_config().to_dict()
    settings["experiment"].update(name="s", runs_dir=str(tmp_path / "r"))
    settings["data"].update(processed_dir=str(tmp_path / "p"))
    settings["partition"].update(min_records=2, min_classes=2)
    settings["centralized"]["epochs"] = 2
    settings["training"]["batch_size"] = 17
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    config = load_config(path)
    folder = config.data.processed_dir / config.experiment.name
    folder.mkdir(parents=True)
    labels = np.tile(np.arange(11, dtype=np.uint8), 20)
    raw = np.random.default_rng(5).normal(size=(len(labels), 115)).astype(np.float32)
    use = np.repeat(np.arange(3, dtype=np.uint8), [176, 22, 22])
    scaler = StandardScaler().fit(raw[use == 0])
    np.save(folder / "X_scaled.npy", scaler.transform(raw))
    np.save(folder / "y.npy", labels)
    np.save(folder / "split_membership.npy", use)
    for code, name in enumerate(("train", "validation", "test")):
        np.save(folder / f"{name}_indices.npy", np.flatnonzero(use == code)[::-1])
    joblib.dump(scaler, folder / "scaler.pkl")
    joblib.dump(fixed_label_encoder(), folder / "label_encoder.pkl")
    (folder / "label_map.json").write_text(json.dumps({"classes": [{"id": i, "label": name}
                                                                   for i, name in enumerate(CLASS_LABELS)]}))
    manifest = {"status": "complete", "accepted_rows": len(labels), "class_labels": list(CLASS_LABELS),
                "processing_config": _processing_config(config), "split_overlap": {"raw": {"disjoint": True}},
                "scaler_fit": {"split": "train", "rows": 176},
                "artifacts": {p.name: {"size_bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                              for p in folder.iterdir()}}
    (folder / "dataset_manifest.json").write_text(json.dumps(manifest))
    run_partition(config)
    return config, folder
