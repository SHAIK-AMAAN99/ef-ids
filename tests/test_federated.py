"""Exercise the Flower boundary, weighted aggregation and validation-only checkpoints."""

import json
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server import SimpleClientManager
from flwr.server.strategy import FedAvg
from sklearn.preprocessing import StandardScaler

from efids import run_federated as federated
from efids.config import load_config
from efids.federated.inprocess import InProcessProxy
from efids.federated.server import VerifiedFedAvg
from efids.models import build_model
from efids.train_centralized import ScaledRows, validate_epoch


@pytest.fixture
def fit_round():
    initial = [np.zeros((2, 3), dtype=np.float32), np.zeros(2, dtype=np.float32)]
    sizes = [2, 7]
    strategy = VerifiedFedAvg(load_config(), initial, sizes, 10, None)
    manager = SimpleClientManager()
    results = []
    for i, n in enumerate(sizes):
        proxy = InProcessProxy(i, None)
        manager.register(proxy)
        weights = [array + i * 3 + 1 for array in initial]
        metrics = {"client_id": i, "model_version": 0, "train_loss": 0.5}
        results.append((proxy, FitRes(Status(Code.OK, ""), ndarrays_to_parameters(weights), n, metrics)))
    strategy.configure_fit(1, ndarrays_to_parameters(initial), manager)
    return strategy, results


@pytest.mark.parametrize("problem,pattern", [
    ("missing_tensor", "tensor count"), ("extra_tensor", "tensor count"), ("shape", "shape"),
    ("nan", "non-finite"), ("inf", "non-finite"), ("-inf", "non-finite"), ("dtype", "dtype"),
    ("stale", "version"), ("future", "version"), ("no_version", "version"),
    ("weight", "example count"), ("missing_client", "fit response"), ("duplicate", "partition"),
])
def test_rejects_bad_update_before_flower_aggregation(fit_round, monkeypatch, problem, pattern):
    strategy, results = fit_round
    result = results[-1][1]
    weights = parameters_to_ndarrays(result.parameters)
    if problem == "missing_tensor":
        weights.pop()
    elif problem == "extra_tensor":
        weights.append(weights[0])
    elif problem == "shape":
        weights[0] = weights[0].T
    elif problem in ("nan", "inf", "-inf"):
        weights[0][0, 0] = float(problem)
    elif problem == "dtype":
        weights[0] = weights[0].astype(np.float64)
    elif problem == "no_version":
        del result.metrics["model_version"]
    elif problem in ("stale", "future"):
        result.metrics["model_version"] = -1 if problem == "stale" else 1
    elif problem == "weight":
        result.num_examples *= 3
    elif problem == "duplicate":
        result.metrics["client_id"] = 0
    else:
        results.pop()
    result.parameters = ndarrays_to_parameters(weights)
    monkeypatch.setattr(FedAvg, "aggregate_fit", lambda *args: pytest.fail("Invalid update reached FedAvg"))
    with pytest.raises(ValueError, match=pattern):
        strategy.aggregate_fit(1, results, [])
    assert strategy.version == 0


def test_flower_aggregation_weights_by_examples_and_rejects_replay(fit_round):
    strategy, results = fit_round
    aggregate, _ = strategy.aggregate_fit(1, list(reversed(results)), [])
    expected = (2 * 1.0 + 7 * 4.0) / 9
    for layer in parameters_to_ndarrays(aggregate):
        np.testing.assert_allclose(layer, expected, rtol=1e-6)
    with pytest.raises(ValueError, match="Stale"):
        strategy.aggregate_fit(1, results, [])
    with pytest.raises(ValueError, match="version"):
        strategy.aggregate_fit(2, results, [])
    assert strategy.version == 1


def test_real_server_benchmark_and_validation_replay(prepared, monkeypatch):
    config, folder = prepared
    partition = config.experiment.runs_dir / "s_partition"
    client_rows = [np.load(partition / f"client_{i}_indices.npy") for i in range(5)]
    visited = []
    gather = ScaledRows.__getitem__

    def observe(dataset, rows):
        visited.extend(rows.tolist())
        return gather(dataset, rows)

    monkeypatch.setattr(ScaledRows, "__getitem__", observe)
    monkeypatch.setattr(StandardScaler, "partial_fit", lambda *a, **k: pytest.fail("Refitted saved scaler"))
    assert federated.main(["--config", str(config.source_path), "--benchmark"]) == 0
    output, = config.experiment.runs_dir.glob("s_federated_benchmark_*")
    summary = json.loads((output / "summary.json").read_text())
    scores = json.loads((output / "metrics.json").read_text())
    record, = json.loads((output / "history.json").read_text())
    assert summary["rounds_completed"] == summary["best_round"] == record["round"] == 1
    assert record["base_version"] == 0
    assert summary["client_rows"] == [len(rows) for rows in client_rows]
    assert summary["peak_process_tree_bytes"] > 0 and summary["observed_processes"] >= 1
    assert summary["estimated_configured_run_seconds"] == pytest.approx(
        summary["runtime_seconds"] + 19 * summary["flower_rounds_seconds"])
    assert not summary["test_evaluated"]
    assert sorted(visited[:528]) == sorted(list(range(176)) * 3)
    assert sorted(visited[528:]) == list(range(176, 198))
    assert scores["rows"] == 22
    assert [entry["client_id"] for entry in record["clients"]] == list(range(5))
    checkpoint = torch.load(output / "best_model.pt", weights_only=True)
    local_states = []
    for rows, entry in zip(client_rows, record["clients"], strict=True):
        assert entry["examples"] == len(rows) and entry["epochs"] == 3
        assert entry["batches"] == math.ceil(len(rows) / config.training.batch_size) * 3
        local = torch.load(output / scores["client_checkpoints"][str(entry["client_id"])], weights_only=True)
        local_states.append(local["state_dict"])
    for name, actual in checkpoint["state_dict"].items():
        expected = sum(state[name].double() * len(rows) for state, rows in zip(local_states, client_rows)) / 176
        torch.testing.assert_close(actual.double(), expected, atol=1e-7, rtol=1e-6)
    model = build_model(config.model)
    model.load_state_dict(checkpoint["state_dict"])
    val = ScaledRows(folder).batches(np.arange(176, 198), config)
    replay = validate_epoch(model, torch.nn.CrossEntropyLoss(), val)
    assert scores["per_class"] == replay["per_class"]
    assert scores["confusion_matrix"] == replay["confusion_matrix"]
    assert checkpoint["validation_macro_f1"] == scores["macro_f1"] == replay["macro_f1"]


def test_two_rounds_advance_versions_and_visit_validation_twice(prepared):
    config, _ = prepared
    config = replace(config, federated=replace(config.federated, rounds=2))
    output = federated.run_federated(config)
    history = json.loads((output / "history.json").read_text())
    assert [r["base_version"] for r in history] == [0, 1]
    for i, entry in enumerate(history):
        assert entry["validation"]["rows"] == 22
        assert [client["model_version"] for client in entry["clients"]] == [i] * 5
    best = max(history, key=lambda row: row["validation"]["macro_f1"])
    assert torch.load(output / "best_model.pt", weights_only=True)["round"] == best["round"]
    assert torch.load(output / "final_model.pt", weights_only=True)["round"] == 2


def test_selection_keeps_earliest_macro_f1_even_when_accuracy_improves(tmp_path):
    cfg = load_config()
    model = build_model(cfg.model)
    log = federated.RoundLog(tmp_path, cfg, model, identity={}, mode="training")
    params = ndarrays_to_parameters([t.numpy() for t in model.state_dict().values()])
    for number, score in enumerate((0.8, 0.8, 0.5), 1):
        update = SimpleNamespace(metrics={"client_id": 0}, parameters=params)
        log.record({"round": number, "validation": {"accuracy": number / 3, "macro_f1": score}}, params, [update])
    for filename in ("best_model.pt", "best_round_client_0.pt"):
        assert torch.load(tmp_path / filename, weights_only=True)["round"] == 1
    assert torch.load(tmp_path / "final_model.pt", weights_only=True)["round"] == 3
