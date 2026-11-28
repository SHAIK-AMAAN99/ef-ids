"""Model, train/validation isolation, measured benchmark and checkpoint contracts."""

import hashlib
import json

import numpy as np
import pytest
import torch
import yaml
from sklearn.preprocessing import StandardScaler
from torch import nn

from efids import train_centralized as central
from efids.config import load_config
from efids.data.errors import ArtifactError
from efids.data.preprocess import CLASS_LABELS
from efids.models import build_model


def test_factory_uses_configured_layers_and_logits():
    config = load_config()
    model = build_model(config.model)
    assert [type(m) for m in model] == [nn.Linear, nn.ReLU, nn.Dropout, nn.Linear, nn.ReLU, nn.Dropout, nn.Linear]
    assert [(m.in_features, m.out_features) for m in model if isinstance(m, nn.Linear)] == [(115, 128), (128, 64), (64, 11)]
    assert [m.p for m in model if isinstance(m, nn.Dropout)] == [config.model.dropout] * 2
    model.eval()
    assert model(torch.zeros(3, 115)).shape == (3, 11)


def test_shuffle_visits_each_row_once_and_preserves_single_short_batch():
    rows = np.arange(40003) * 2
    def groups(seed):
        return list(central.row_groups(rows, 256, np.random.default_rng(seed)))
    pools = groups(42)
    order = np.concatenate(pools)
    np.testing.assert_array_equal(np.sort(order), rows)
    np.testing.assert_array_equal(order, np.concatenate(groups(42)))
    assert not np.array_equal(order, np.concatenate(groups(43)))
    assert all(len(p) <= 16384 for p in pools)
    assert all(len(p) % 256 == 0 for p in pools[:-1])


def test_metrics_use_all_classes_and_zero_for_undefined_precision():
    perfect = np.diag(np.arange(1, 12))
    scores = central.classification_metrics(perfect)
    assert scores["accuracy"] == scores["macro_f1"] == 1
    assert all(m["precision"] == m["recall"] == m["f1"] == 1 for m in scores["per_class"].values())
    assert central.classification_metrics(np.roll(perfect, 1, axis=1))["macro_f1"] == 0
    counts = np.zeros((11, 11), dtype=int)
    counts[0, 0], counts[1, 0] = 3, 1
    scores = central.classification_metrics(counts)
    assert scores["per_class"][CLASS_LABELS[1]] == {"precision": 0, "recall": 0, "f1": 0, "support": 1}
    assert scores["accuracy"] == 0.75 and scores["macro_f1"] == pytest.approx((6 / 7) / 11)


def test_benchmark_visits_only_train_then_validation_and_preserves_artifacts(prepared, monkeypatch):
    config, folder = prepared
    partition_dir = config.experiment.runs_dir / "s_partition"
    def hashes():
        return {p: hashlib.sha256(p.read_bytes()).digest() for d in (folder, partition_dir) for p in d.iterdir()}
    before = hashes()
    visited = []
    gather = central.ScaledRows.__getitem__
    def observe(self, rows):
        visited.extend(rows.tolist())
        return gather(self, rows)
    monkeypatch.setattr(central.ScaledRows, "__getitem__", observe)
    monkeypatch.setattr(StandardScaler, "partial_fit", lambda *a, **k: pytest.fail("Refitted saved scaler"))
    assert central.main(["--config", str(config.source_path), "--benchmark"]) == 0
    output, = config.experiment.runs_dir.glob("s_centralized_benchmark_*")
    assert sorted(visited[:176]) == list(range(176))
    assert visited[176:] == list(range(176, 198))
    assert before == hashes()
    summary = json.loads((output / "summary.json").read_text())
    scores = json.loads((output / "metrics.json").read_text())
    history = json.loads((output / "history.json").read_text())
    assert len(history) == summary["epochs_completed"] == summary["best_epoch"] == 1
    assert history[0]["train"]["rows"] == 176 and history[0]["train"]["batches"] == 11
    assert scores["split"] == "validation" and scores["rows"] == 22 and not summary["test_evaluated"]
    assert all(m["support"] == 2 for m in scores["per_class"].values())
    assert summary["peak_process_bytes"] > 0 and summary["epoch_seconds"] > 0
    assert summary["runtime_estimates"]["centralized_seconds"] == pytest.approx(2 * summary["epoch_seconds"])
    assert yaml.safe_load((output / "resolved_config.yaml").read_text()) == config.to_dict()
    for name in ("scaler.pkl", "label_map.json", "label_encoder.pkl", "dataset_manifest.json"):
        assert (output / name).read_bytes() == (folder / name).read_bytes()
    assert (output / "partition_manifest.json").read_bytes() == (partition_dir / "partition_manifest.json").read_bytes()
    checkpoint = torch.load(output / "best_model.pt", weights_only=True)
    assert checkpoint["epoch"] == 1 and checkpoint["validation_macro_f1"] == scores["macro_f1"]
    model = build_model(config.model)
    torch.manual_seed(config.experiment.seed)
    initial = build_model(config.model)
    model.load_state_dict(checkpoint["state_dict"])
    assert not torch.equal(initial[0].weight, model[0].weight)
    x = torch.from_numpy(np.load(folder / "X_scaled.npy")[176:198])
    y = torch.from_numpy(np.load(folder / "y.npy")[176:198].astype(np.int64))
    replay = central.validate_epoch(model, nn.CrossEntropyLoss(), [(x, y)])
    assert replay["per_class"] == scores["per_class"]


def test_baseline_selects_validation_checkpoint_and_keeps_last_epoch(prepared, monkeypatch):
    config, _ = prepared
    validate = central.validate_epoch
    f1 = iter([0.8, 0.2])
    def validation_scores(*args):
        return {**validate(*args), "macro_f1": next(f1)}
    monkeypatch.setattr(central, "validate_epoch", validation_scores)
    output = central.run_centralized(config)
    assert torch.load(output / "best_model.pt", weights_only=True)["epoch"] == 1
    assert torch.load(output / "final_model.pt", weights_only=True)["epoch"] == 2
    assert json.loads((output / "metrics.json").read_text())["macro_f1"] == 0.8


@pytest.mark.parametrize("problem", ["missing", "client_hash", "dataset_hash"])
def test_trainer_rejects_missing_or_mismatched_partition(prepared, problem):
    config, _ = prepared
    partition = config.experiment.runs_dir / "s_partition"
    path = partition / "partition_manifest.json"
    if problem == "missing":
        path.unlink()
    elif problem == "client_hash":
        with (partition / "client_0_indices.npy").open("ab") as stream:
            stream.write(b"x")
    else:
        report = json.loads(path.read_text())
        report["prepared_manifest_sha256"] = "0" * 64
        path.write_text(json.dumps(report))
    with pytest.raises(ArtifactError):
        central.run_centralized(config, benchmark=True)
    assert not list(config.experiment.runs_dir.glob("*centralized*"))
