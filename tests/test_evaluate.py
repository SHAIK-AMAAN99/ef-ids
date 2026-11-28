"""Synthetic saved runs with known predictions. No optimizer or real dataset is used."""

import csv
import shutil

import joblib
import numpy as np
import pytest
import torch
import yaml
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler

from efids import evaluate, plots
from efids.config import load_config
from efids.data.preprocess import CLASS_LABELS, _sha256, _write_json, fixed_label_encoder
from efids.evaluation_manifest import INDEX_FILES, freeze, read_json
from efids.metrics import classification_report
from efids.models import build_model


def toy_runs(root):
    settings = load_config().to_dict()
    settings["experiment"].update(name="synthetic_step7", runs_dir=str(root / "runs"))
    settings["data"]["processed_dir"] = str(root / "prepared")
    settings["training"]["batch_size"] = 5
    settings["centralized"]["epochs"] = settings["federated"]["rounds"] = 3
    config_path = root / "config.yaml"
    config_path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    cfg = load_config(config_path)
    folder = cfg.data.processed_dir / cfg.experiment.name
    folder.mkdir(parents=True)
    n = len(CLASS_LABELS)
    labels = np.tile(np.arange(n, dtype=np.uint8), 5)
    features = np.zeros((len(labels), cfg.model.input_dim), dtype=np.float32)
    features[np.arange(len(labels)), labels] = 1
    tags = np.repeat([0, 1, 2], [n, n, n*3]).astype(np.uint8)
    full = np.random.default_rng(17).permutation(np.flatnonzero(tags == 2))
    filtered = full[(labels[full] != n - 1) & (full % 4 != 0)]
    for name, array in (("X_scaled.npy", features), ("y.npy", labels), ("split_membership.npy", tags),
                        (INDEX_FILES["full_test"], full), (INDEX_FILES["filtered_test"], filtered)):
        np.save(folder / name, array)
    joblib.dump(StandardScaler(with_mean=False, with_std=False).fit(features[tags == 0]), folder / "scaler.pkl")
    joblib.dump(fixed_label_encoder(), folder / "label_encoder.pkl")
    _write_json(folder / "label_map.json", {"classes": [{"id": i, "label": label} for i, label in enumerate(CLASS_LABELS)]})
    def supports(rows):
        return dict(zip(CLASS_LABELS, np.bincount(labels[rows], minlength=n).tolist()))
    metadata = {"accepted_rows": len(labels), "class_labels": list(CLASS_LABELS), "scaler_fit": {"split": "train"},
                "split": {"counts": {"test": len(full)}, "per_class_counts": {"test": supports(full)}},
                "test_input_overlap": {"counts": {"excluding_training_or_validation": len(filtered)},
                                       "per_class_counts": {"excluding_training_or_validation": supports(filtered)}},
                "artifacts": {p.name: {"sha256": _sha256(p)} for p in folder.iterdir()}}
    _write_json(folder / "dataset_manifest.json", metadata)
    predictions = {}
    for role, unit, mode in (("centralized", "epoch", "baseline"), ("federated", "round", "training")):
        run = cfg.experiment.runs_dir / role
        run.mkdir(parents=True)
        shutil.copyfile(config_path, run / "resolved_config.yaml")
        shutil.copyfile(folder / "dataset_manifest.json", run / "dataset_manifest.json")
        _write_json(run / "partition_manifest.json", {"fixture": True, "clients": 5})
        history = [{unit: i, "validation": {"split": "validation", "accuracy": a, "macro_f1": a, "loss": 1-a}}
                   for i, a in enumerate((.3, .7, .7), 1)]
        _write_json(run / "history.json", history)
        metrics = {unit: 2, **history[1]["validation"]}
        names = {"centralized": 0} if role == "centralized" else {"federated_global": 2, **{f"client_{i}": i+1 for i in range(5)}}
        for name, errors in names.items():
            model = build_model(cfg.model)
            mapping = np.arange(n)
            mapping[:errors] += 1
            with torch.no_grad():
                for tensor in model.parameters():
                    tensor.zero_()
                model[0].weight[:n, :n] = torch.eye(n)
                model[3].weight[:n, :n] = torch.eye(n)
                model[-1].weight[mapping, np.arange(n)] = 1
            ck = {unit: 2, "model_config": settings["model"], "state_dict": model.state_dict()}
            filename = "best_model.pt"
            if name.startswith("client_"):
                cid = int(name.split("_")[1])
                ck["client_id"] = cid
                filename = f"best_round_client_{cid}.pt"
                metrics.setdefault("client_checkpoints", {})[str(cid)] = filename
            else:
                ck["validation_macro_f1"] = metrics["macro_f1"]
            torch.save(ck, run / filename)
            predictions[name] = mapping[labels]
        _write_json(run / "metrics.json", metrics)
        _write_json(run / "summary.json", {"status": "complete", "mode": mode, "test_evaluated": False,
                    f"{unit}s_completed": 3, f"best_{unit}": 2, "dataset_manifest_sha256": _sha256(run / "dataset_manifest.json"),
                    "partition_manifest_sha256": _sha256(run / "partition_manifest.json")})
    return cfg, folder, predictions


@pytest.fixture
def frozen(tmp_path_factory):
    # Windows sandbox temp roots are already long. Leave room for the generated plot filenames.
    tmp_path = tmp_path_factory.mktemp("s7")
    cfg, folder, predictions = toy_runs(tmp_path)
    root = cfg.experiment.runs_dir
    manifest = tmp_path / "frozen.json"
    _write_json(manifest, freeze(root / "centralized", root / "federated"))
    return cfg, folder, manifest, predictions


def test_perfect_permuted_and_missing_predictions():
    matrix = np.diag(np.arange(1, 12))
    perfect = classification_report(matrix, CLASS_LABELS)
    for key in plots.SCORES:
        assert perfect[key] == 1.0
        assert classification_report(np.roll(matrix, 1, axis=1), CLASS_LABELS)[key] == 0.0
    sparse = np.zeros((11, 11), dtype=int)
    sparse[0, 0], sparse[1, 0] = 3, 1
    r = classification_report(sparse, CLASS_LABELS)
    assert r["per_class"][CLASS_LABELS[1]] == {"precision": 0., "recall": 0., "f1": 0., "support": 1}
    assert r["per_class"][CLASS_LABELS[2]]["support"] == 0
    assert r["macro_f1"] == pytest.approx((6/7)/11)


def test_freeze_uses_only_saved_run_outputs(tmp_path, monkeypatch):
    cfg, folder, _ = toy_runs(tmp_path)
    root = cfg.experiment.runs_dir
    # No prepared inputs exist at their configured location while freezing.
    folder.rename(tmp_path / "offline_inputs")
    monkeypatch.setattr(np, "load", lambda *a, **kw: pytest.fail("Opened NumPy data during freeze"))
    manifest = freeze(root / "centralized", root / "federated")
    assert len(manifest["runs"]["federated"]["models"]) == 6
    assert manifest["runs"]["centralized"]["selection"]["epoch"] == 2
    for cohort, name in INDEX_FILES.items():
        assert manifest["cohorts"][cohort]["sha256"] == _sha256(tmp_path / "offline_inputs" / name)


@pytest.mark.parametrize("field,value", [("round", 3), ("client_id", 0)])
def test_freezer_rejects_another_round_or_client(frozen, field, value):
    cfg, _, _, _ = frozen
    parent = cfg.experiment.runs_dir
    path = parent / "federated" / "best_round_client_3.pt"
    state = torch.load(path, weights_only=True)
    state[field] = value
    torch.save(state, path)
    with pytest.raises(ValueError, match="selection|identity"):
        freeze(parent / "centralized", parent / "federated")


@pytest.mark.parametrize("full,filtered", [
    ([5, 4, 3, 2], [3, 4]), ([5, 4, 3, 2], [3, 3]), ([5, 4, 3, 2], [1]),
    ([5, 4, 3, 1], [3]), ([5, 4, 3], [3]), ([5, 4, 3, 3], [4]), ([5, 4, 2, -1], [4])])
def test_invalid_cohort_is_rejected(full, filtered):
    with pytest.raises(ValueError):
        evaluate.cohort_mask(np.array(full), np.array(filtered), np.array([0, 1, 2, 2, 2, 2]))


@pytest.mark.parametrize("changed", ["best_model.pt", "test_indices.npy", "test_excluding_training_or_validation_indices.npy",
                                     "X_scaled.npy", "history.json", "partition_manifest.json"])
def test_hash_mismatch_stops_before_scoring(frozen, monkeypatch, changed):
    cfg, folder, manifest, _ = frozen
    run = cfg.experiment.runs_dir / "centralized"
    path = (folder if changed.endswith(".npy") else run) / changed
    with path.open("ab") as stream:
        stream.write(b"!")
    monkeypatch.setattr(evaluate, "score", lambda *a: pytest.fail("Scored altered inputs"))
    with pytest.raises(ValueError, match="SHA-256"):
        evaluate.evaluate(run, manifest, cfg.source_path)


def test_single_run_commands_and_combined_saved_report(frozen, monkeypatch):
    cfg, folder, manifest, expected = frozen
    parent = cfg.experiment.runs_dir / f"{cfg.experiment.name}_step7_evaluation"
    truth = np.load(folder / "y.npy")
    full = np.load(folder / INDEX_FILES["full_test"])
    indices = {key: np.load(folder / filename) for key, filename in INDEX_FILES.items()}
    seen = []
    forward = torch.nn.Sequential.forward
    def observe(model, batch):
        assert not model.training and not torch.is_grad_enabled()
        assert len(batch) <= cfg.training.batch_size
        seen.extend(batch[:, :11].argmax(1).tolist())
        return forward(model, batch)
    monkeypatch.setattr(torch.nn.Sequential, "forward", observe)
    monkeypatch.setattr(evaluate, "DEFAULT_MANIFEST", manifest)
    for role, total in (("centralized", 1), ("federated", 6)):
        args = ["--run-dir", str(cfg.experiment.runs_dir / role)]
        assert evaluate.main(args) == 0
        assert seen == truth[full].tolist() * total
        seen.clear()
        report = read_json(parent / role / "metrics.json")
        for name, model in report["models"].items():
            for cohort, rows in indices.items():
                scores = model["cohorts"][cohort]
                y, pred = truth[rows], expected[name][rows]
                p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(11), zero_division=0)
                assert scores["confusion_matrix"] == confusion_matrix(y, pred, labels=range(11)).tolist()
                assert scores["accuracy"] == pytest.approx(np.mean(y == pred))
                assert [scores[k] for k in plots.SCORES[1:]] == pytest.approx([p.mean(), r.mean(), f.mean()])
                for i, label in enumerate(CLASS_LABELS):
                    actual = scores["per_class"][label]
                    assert [actual[k] for k in ("precision", "recall", "f1", "support")] == pytest.approx([p[i], r[i], f[i], s[i]])
        assert evaluate.main(args) == 1  # A repeated command preserves the original attempt.
    monkeypatch.setattr(torch.nn.Sequential, "forward", lambda *a: pytest.fail("Plotting invoked inference"))
    out = parent / "comparison"
    assert plots.main(["--manifest", str(manifest), "--reports", str(parent/"federated"), str(parent/"centralized"),
                       "--output-dir", str(out)]) == 0
    with (out / "comparison.csv").open(newline="") as stream:
        table = list(csv.DictReader(stream))
    assert [row["model"] for row in table] == [name for name in expected for _ in INDEX_FILES]
    assert len(table) == 14 and len((out / "per_class.csv").read_text().splitlines()) == 155
    assert len(list(out.glob("confusion_*.png"))) == 7
    for name in ("comparison.png", "per_class_f1.png", "validation_convergence.png"):
        assert (out/name).read_bytes().startswith(b"\x89PNG")
    bad = read_json(parent/"federated"/"metrics.json")
    bad["manifest_sha256"] = "0"*64
    _write_json(parent/"federated"/"metrics.json", bad)
    with pytest.raises(ValueError, match="SHA-256"):
        plots.render([parent/"centralized", parent/"federated"], parent/"invalid", manifest)
    assert not (parent/"invalid").exists()


def test_bug_rerun_preserves_original_and_records_reason(frozen, monkeypatch):
    cfg, _, manifest, _ = frozen
    run = cfg.experiment.runs_dir / "centralized"
    monkeypatch.setattr(plots, "render", lambda *args: None)
    original = evaluate.evaluate(run, manifest, cfg.source_path)
    old_result = (original/"metrics.json").read_bytes()
    with pytest.raises(ValueError, match="nonempty"):
        evaluate.evaluate(run, manifest, cfg.source_path, rerun_of=original, reason=" ")
    new = evaluate.evaluate(run, manifest, cfg.source_path, rerun_of=original, reason="Synthetic regression check")
    audit = read_json(new / "attempt.json")
    assert new != original and audit["rerun_of"] == str(original) and audit["reason"] == "Synthetic regression check"
    assert audit["status"] == "complete" and (original/"metrics.json").read_bytes() == old_result
