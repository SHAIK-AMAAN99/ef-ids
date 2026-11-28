"""Synthetic SHAP and bundle tests using saved weights and known class logits."""

import shutil
from dataclasses import replace

import joblib
import numpy as np
import pytest
import torch
import yaml
from sklearn.preprocessing import StandardScaler

from efids.build_bundle import build_bundle, training_samples
from efids.config import load_config
from efids.data.preprocess import CLASS_LABELS, _sha256, _write_json, fixed_label_encoder
from efids.evaluation_manifest import read_json
from efids.explain import explain_prediction
from efids.inference import BUNDLE_FILES, load_bundle, predict_and_explain
from efids.models import build_model


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    root = tmp_path_factory.mktemp("s8")
    settings = load_config().to_dict()
    settings["experiment"].update(name="toy", runs_dir=str(root / "r"))
    settings["data"]["processed_dir"] = str(root / "p")
    settings["web"]["bundle_dir"] = str(root / "b")
    settings["explanation"].update(background_size=5, importance_sample_size=4, top_k=1)
    path = root / "cfg.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    cfg = load_config(path)
    data = cfg.data.processed_dir / "toy"
    run = cfg.experiment.runs_dir / "fed"
    data.mkdir(parents=True)
    run.mkdir(parents=True)
    raw = np.random.default_rng(3).normal(4, 2, size=(22, 115)).astype(np.float32)
    tags = np.tile(np.array([0, 2, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.uint8), 2)
    train = np.flatnonzero(tags == 0)[::-1]
    scaler = StandardScaler().fit(raw[train])
    for name, array in (("X_raw", raw), ("X_scaled", scaler.transform(raw)),
                        ("train_indices", train), ("split_membership", tags)):
        np.save(data / name, array)
    joblib.dump(scaler, run / "scaler.pkl")
    joblib.dump(fixed_label_encoder(), run / "label_encoder.pkl")
    labels = list(CLASS_LABELS)
    _write_json(run / "label_map.json", {"classes": [{"id": i, "label": label} for i, label in enumerate(labels)]})
    dataset = {"accepted_rows": len(tags), "class_labels": labels, "scaler_fit": {"split": "train", "rows": len(train)},
               "feature_columns": [f"f{i}" for i in range(115)],
               "artifacts": {p.name: {"sha256": _sha256(p)} for d in (data, run) for p in d.iterdir()}}
    _write_json(data / "dataset_manifest.json", dataset)
    shutil.copyfile(data / "dataset_manifest.json", run / "dataset_manifest.json")
    shutil.copyfile(path, run / "resolved_config.yaml")
    _write_json(run / "partition_manifest.json", {"synthetic": True})
    selection = {"round": 18, "validation_macro_f1": 0.75}
    model = build_model(cfg.model).eval()
    with torch.no_grad():
        # On these inputs the first two ReLUs stay active. Class 0 = x0 - x1,
        # class 1 = x1 - x0. Other class logits stay below both.
        for param in model.parameters():
            param.zero_()
        model[0].weight[:2, :2] = torch.eye(2)
        model[0].bias[:2] = 10
        model[3].weight[:2, :2] = torch.eye(2)
        model[-1].bias[2:] = -100
        model[-1].weight[:2, :2] = torch.tensor([[1, -1], [-1, 1]])
    torch.save({**selection, "model_config": settings["model"], "state_dict": model.state_dict()}, run / "best_model.pt")
    frozen = root / "frozen.json"
    _write_json(frozen, {"experiment": "toy", "class_labels": labels,
                         "dataset_manifest_sha256": _sha256(run / "dataset_manifest.json"),
                         "partition_manifest_sha256": _sha256(run / "partition_manifest.json"),
                         "runs": {"federated": {"directory": "fed", "selection": selection,
                                  "config_sha256": _sha256(path), "models": {"federated_global": {
                                      "file": "best_model.pt", "sha256": _sha256(run / "best_model.pt")}}}}})
    return cfg, data, run, frozen


@pytest.fixture(scope="module")
def built(source):
    cfg, _, run, frozen = source
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield build_bundle(run, cfg, frozen_path=frozen)
    finally:
        torch.set_num_threads(threads)


def test_training_only_provenance_and_importance(source, built):
    cfg, data, run, _ = source
    meta = read_json(built / "manifest.json")
    assert meta["files"] == {name: _sha256(built / name) for name in BUNDLE_FILES}
    assert meta["files"]["best_model.pt"] == _sha256(run / "best_model.pt")
    assert (built / "manifest.sha256").read_text().strip() == _sha256(built / "manifest.json")
    report = read_json(built / "verification.json")
    indices = report["background_indices"] + [r["row_index"] for r in report["importance_predictions"]]
    train = np.load(data / "train_indices.npy")
    expected = train[np.random.default_rng(cfg.experiment.seed).choice(len(train), 9, replace=False)]
    np.testing.assert_array_equal(indices, expected)
    assert len(set(indices)) == 9 and np.all(np.load(data / "split_membership.npy")[indices] == 0)
    scaled = np.load(data / "X_scaled.npy")
    background = scaled[indices[:5]]
    np.testing.assert_array_equal(np.load(built / "background_scaled.npy"), background)
    assert report["trial_indices"] == indices[5:8]
    assert set(report["trials"]) == {"DeepExplainer", "GradientExplainer", "KernelExplainer"}
    assert all(row["passed"] for row in report["trials"]["DeepExplainer"]["rows"])
    assert report["max_absolute_error"] <= cfg.explanation.reconstruction_atol
    # The two possible class weight vectors have identical magnitudes.
    expected_means = np.abs(scaled[indices[5:], :2] - background[:, :2].mean(0)).mean(0)
    ranked = read_json(built / "shap_importance.json")["features"]
    means = {row["feature"]: row["mean_abs_shap"] for row in ranked}
    np.testing.assert_allclose([means["f0"], means["f1"]], expected_means, atol=1e-6)
    assert len(ranked) == 115 and all(row["mean_abs_shap"] == 0 for row in ranked[2:])
    assert (built / "shap_importance.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize("first, second, class_id, status", [(3, 1, 0, "NORMAL"), (1, 3, 1, "ATTACK")])
def test_portable_raw_prediction_and_signed_shap(built, tmp_path, first, second, class_id, status):
    portable = tmp_path / "portable"
    shutil.copytree(built, portable)
    bundle = load_bundle(portable)
    scaled = np.zeros((1, 115), dtype=np.float32)
    scaled[0, :2] = first, second
    raw = bundle.scaler.inverse_transform(scaled)[0]
    # Reversing insertion order still uses the frozen schema.
    mapping = dict(reversed(list(zip(bundle.features, raw))))
    with torch.inference_mode():
        result = predict_and_explain(mapping, bundle)
    assert result == predict_and_explain(raw.tolist(), bundle)
    assert (result["class_id"], result["predicted_class"], result["status"]) == (class_id, CLASS_LABELS[class_id], status)
    assert result["logit"] == pytest.approx(abs(first - second), abs=1e-6)
    prob = np.exp(2) / (np.exp(2) + np.exp(-2) + 9 * np.exp(-100))
    assert result["confidence"] == pytest.approx(prob)
    items = result["contributions"]
    assert len(items) == 115 and {item["feature"] for item in items} == set(bundle.features)
    magnitudes = [abs(item["contribution"]) for item in items]
    assert magnitudes == sorted(magnitudes, reverse=True) and result["top_features"] == items[:1]
    weight = np.array([1, -1]) if class_id == 0 else np.array([-1, 1])
    reference = bundle.background[:, :2].mean(0)
    signed = {item["feature"]: item["contribution"] for item in items}
    np.testing.assert_allclose([signed["f0"], signed["f1"]], (scaled[0, :2] - reference) * weight, atol=1e-6)
    assert min(signed.values()) < 0 < max(signed.values())
    assert result["base_value"] == pytest.approx(reference @ weight, abs=1e-6)
    assert result["base_value"] + sum(signed.values()) == pytest.approx(result["logit"], abs=1e-6)


@pytest.mark.parametrize("bad", [[0] * 114, [[0] * 115], {"unknown": 0},
                                 [0] * 114 + [True], [0] * 114 + ["1"], [0] * 114 + [np.nan],
                                 [0] * 114 + [np.inf], [0] * 114 + [1e100]])
def test_bad_raw_features_rejected(built, bad):
    with pytest.raises(ValueError):
        predict_and_explain(bad, load_bundle(built))


def test_reconstruction_failure_is_not_hidden(built, monkeypatch):
    bundle = load_bundle(built)
    monkeypatch.setattr("shap.DeepExplainer.shap_values", lambda *a, **kw: np.full((1, 115, 1), 100.))
    with pytest.raises(ValueError, match="SHAP reconstruction failed"):
        explain_prediction(bundle.model, bundle.background, bundle.background[0], bundle.settings)


@pytest.mark.parametrize("name", ["manifest.json", "best_model.pt", "scaler.pkl", "background_scaled.npy", "shap_importance.png"])
def test_corrupt_bundle_rejected_before_loading(built, tmp_path, monkeypatch, name):
    directory = tmp_path / "b"
    shutil.copytree(built, directory)
    with (directory / name).open("ab") as stream:
        stream.write(b"changed")
    monkeypatch.setattr(joblib, "load", lambda *args: pytest.fail("Deserialized before integrity verification"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_bundle(directory)


def test_sampling_rejects_nontraining_and_excess_rows(source, tmp_path):
    cfg, data, _, _ = source
    copy = tmp_path / "data"
    shutil.copytree(data, copy)
    dataset = read_json(copy / "dataset_manifest.json")
    tags = copy / "split_membership.npy"
    np.save(tags, np.ones(dataset["accepted_rows"], dtype=np.uint8))
    dataset["artifacts"][tags.name]["sha256"] = _sha256(tags)
    with pytest.raises(ValueError, match="non-training sample"):
        training_samples(copy, dataset, cfg)
    cfg = replace(cfg, explanation=replace(cfg.explanation, background_size=99))
    with pytest.raises(ValueError, match="disjoint samples"):
        training_samples(copy, dataset, cfg)


def test_wrong_source_and_existing_output_rejected(source, built, tmp_path):
    cfg, _, run, frozen = source
    with pytest.raises(FileExistsError):
        build_bundle(run, cfg, built, frozen)
    copy = tmp_path / run.name
    shutil.copytree(run, copy)
    (copy / "best_model.pt").write_bytes(b"wrong checkpoint")
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        build_bundle(copy, cfg, output, frozen)
    assert not output.exists()
