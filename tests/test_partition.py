"""Frozen-training-only Dirichlet partition and retry contract."""

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from efids.config import PartitionConfig, load_config
from efids.data.errors import ArtifactError, PartitionError
from efids.data.partition import dirichlet_partition, run_partition, validate_client_partition
from efids.data.preprocess import CLASS_LABELS


@pytest.fixture
def inputs():
    labels = np.tile(np.arange(11, dtype=np.uint8), 100)
    indices = np.random.default_rng(19).permutation(len(labels))[:880].astype(np.int64)
    settings = PartitionConfig(num_clients=3, alpha=0.5, min_records=20, min_classes=2, max_retries=100)
    return indices, labels, settings


def test_clients_are_disjoint_cover_training_and_exclude_held_out_rows(inputs):
    train, labels, settings = inputs
    original = train.copy()
    result = dirichlet_partition(train, labels, settings, 42)
    combined = np.concatenate(result.client_indices)
    np.testing.assert_array_equal(np.sort(combined), np.sort(train))
    assert len(np.unique(combined)) == len(train)
    for i, client in enumerate(result.client_indices):
        assert len(client) >= settings.min_records
        assert len(np.unique(labels[client])) >= settings.min_classes
        for other in result.client_indices[i + 1:]:
            assert not np.intersect1d(client, other).size
        assert not client.flags.writeable
    np.testing.assert_array_equal(train, original)
    np.testing.assert_array_equal(result.class_counts.sum(axis=0), np.bincount(labels[train], minlength=11))


def test_same_seed_reproduces_every_client_index_and_retry(inputs):
    train, labels, settings = inputs
    first = dirichlet_partition(train, labels, settings, 42)
    second = dirichlet_partition(train, labels, settings, 42)
    assert first.retries == second.retries
    for left, right in zip(first.client_indices, second.client_indices):
        np.testing.assert_array_equal(left, right)


def test_impossible_minimum_size_has_clear_error(inputs):
    train, labels, settings = inputs
    settings = replace(settings, min_records=1000)
    with pytest.raises(PartitionError, match="Impossible configuration:.*training records"):
        dirichlet_partition(train, labels, settings, 42)


def test_impossible_label_variety_has_clear_error():
    labels = np.zeros(100, dtype=np.uint8)
    settings = PartitionConfig(2, 0.5, 10, 2, 5)
    with pytest.raises(PartitionError, match="Impossible configuration: only 1 training classes"):
        dirichlet_partition(np.arange(100), labels, settings, 42)


def test_rare_class_cannot_supply_every_client():
    labels = np.array([0] * 9 + [1], dtype=np.uint8)
    settings = PartitionConfig(2, 0.5, 2, 2, 5)
    with pytest.raises(PartitionError, match="rare-class record counts"):
        dirichlet_partition(np.arange(10), labels, settings, 42)


def test_retry_exhaustion_is_bounded_and_clear(inputs, monkeypatch):
    train, labels, settings = inputs
    settings = replace(settings, max_retries=3)
    monkeypatch.setattr("efids.data.partition._draw_proportions", lambda *args: np.array([1.0, 0.0, 0.0]))
    with pytest.raises(PartitionError, match=r"after 4 attempts \(3 retries\)"):
        dirichlet_partition(train, labels, settings, 42)


def test_whole_assignment_retries_then_succeeds(inputs, monkeypatch):
    train, labels, settings = inputs
    calls = 0
    def draw(*args):
        nonlocal calls
        calls += 1
        return np.array([1.0, 0.0, 0.0]) if calls <= 11 else np.full(3, 1 / 3)
    monkeypatch.setattr("efids.data.partition._draw_proportions", draw)
    result = dirichlet_partition(train, labels, settings, 42)
    assert result.retries == 1
    assert result.attempts == 2
    assert (result.class_counts.sum(axis=1) >= settings.min_records).all()


def test_duplicate_training_indices_are_rejected(inputs):
    train, labels, settings = inputs
    duplicate = train.copy()
    duplicate[0] = duplicate[1]
    with pytest.raises(PartitionError, match="contain duplicates"):
        dirichlet_partition(duplicate, labels, settings, 42)


def test_validation_detects_non_training_rows_and_overlap(inputs):
    train, labels, settings = inputs
    clients = list(dirichlet_partition(train, labels, settings, 42).client_indices)
    invalid = clients[0].copy()
    invalid[0] = np.setdiff1d(np.arange(len(labels)), train)[0]
    with pytest.raises(PartitionError, match="non-training indices"):
        validate_client_partition([invalid, *clients[1:]], train, labels)
    overlap = clients[1].copy()
    overlap[0] = clients[0][0]
    with pytest.raises(PartitionError, match="not disjoint"):
        validate_client_partition([clients[0], overlap, *clients[2:]], train, labels)


def test_invalid_alpha_is_rejected(inputs):
    train, labels, settings = inputs
    with pytest.raises(PartitionError, match="partition.alpha"):
        dirichlet_partition(train, labels, replace(settings, alpha=0), 42)


def test_command_artifacts_preserve_frozen_data_and_cache_is_verified(tmp_path, monkeypatch):
    config = load_config()
    config = replace(config,
                     experiment=replace(config.experiment, name="fixture", runs_dir=tmp_path / "runs"),
                     data=replace(config.data, processed_dir=tmp_path / "data"),
                     partition=replace(config.partition, num_clients=3, min_records=20))
    processed = config.data.processed_dir / config.experiment.name
    processed.mkdir(parents=True)
    labels = np.tile(np.arange(11, dtype=np.uint8), 100)
    train = np.arange(880, dtype=np.int64)
    tags = np.zeros(len(labels), dtype=np.uint8)
    tags[880:990] = 1
    tags[990:] = 2
    arrays = {"y.npy": labels, "train_indices.npy": train,
              "validation_indices.npy": np.arange(880, 990, dtype=np.int64),
              "test_indices.npy": np.arange(990, 1100, dtype=np.int64),
              "split_membership.npy": tags}
    for name, values in arrays.items():
        np.save(processed / name, values, allow_pickle=False)
    artifacts = {name: {"size_bytes": (processed / name).stat().st_size,
                        "sha256": hashlib.sha256((processed / name).read_bytes()).hexdigest()}
                 for name in arrays}
    manifest = {"status": "complete", "processing_config": {"seed": config.experiment.seed},
                "class_labels": list(CLASS_LABELS), "artifacts": artifacts}
    (processed / "dataset_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    before = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in processed.iterdir()}
    report = run_partition(config)
    output = config.experiment.runs_dir / "fixture_partition"
    assert report["training_records"] == len(train)
    assert sum(client["records"] for client in report["clients"]) == len(train)
    assert report["invariants"]["saved_data_unchanged"]
    assert report["resources"]["peak_memory_bytes"] > 0
    assert (output / "resolved_config.yaml").is_file()
    assert (output / "dataset_manifest.json").is_file()
    assert before == {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in processed.iterdir()}
    monkeypatch.setattr("efids.data.partition.dirichlet_partition", lambda *args: pytest.fail("Cached clients must not be resampled"))
    assert run_partition(config) == report
    first = output / report["clients"][0]["index_file"]
    with first.open("r+b") as stream:
        stream.seek(-1, 2)
        stream.write(b"x")
    with pytest.raises(ArtifactError, match="checksum mismatch"):
        run_partition(config)


@pytest.mark.parametrize("corrupt", [False, True])
def test_finalize_saved_diagnostic_clients_without_resampling(tmp_path, monkeypatch, corrupt):
    config = load_config()
    config = replace(config,
                     experiment=replace(config.experiment, name="fixture", runs_dir=tmp_path / "runs"),
                     data=replace(config.data, processed_dir=tmp_path / "data"),
                     partition=replace(config.partition, num_clients=3, min_records=20))
    processed = config.data.processed_dir / config.experiment.name
    processed.mkdir(parents=True)
    labels = np.tile(np.arange(11, dtype=np.uint8), 100)
    tags = np.zeros(len(labels), dtype=np.uint8)
    tags[880:990] = 1
    tags[990:] = 2
    train = np.arange(880, dtype=np.int64)
    arrays = {"y.npy": labels, "train_indices.npy": train, "validation_indices.npy": np.arange(880, 990),
              "test_indices.npy": np.arange(990, 1100), "split_membership.npy": tags}
    for name, values in arrays.items():
        np.save(processed / name, values)
    artifacts = {name: {"sha256": hashlib.sha256((processed / name).read_bytes()).hexdigest(),
                        "size_bytes": (processed / name).stat().st_size} for name in arrays}
    manifest = {"status": "complete", "processing_config": {"seed": config.experiment.seed},
                "class_labels": list(CLASS_LABELS), "artifacts": artifacts}
    (processed / "dataset_manifest.json").write_text(json.dumps(manifest))
    partition = dirichlet_partition(train, labels, config.partition, config.experiment.seed)
    diagnostic = tmp_path / "diagnostic"
    diagnostic.mkdir()
    clients = []
    for client_id, indices in enumerate(partition.client_indices):
        name = f"client_{client_id}_indices.npy"
        np.save(diagnostic / name, indices)
        clients.append({"client_id": client_id, "records": len(indices), "index_file": name,
                        "sha256": hashlib.sha256((diagnostic / name).read_bytes()).hexdigest(),
                        "per_class_counts": dict(zip(CLASS_LABELS, map(int, partition.class_counts[client_id])))})
    report = {"clients": clients, "settings": {**config.to_dict()["partition"], "seed": config.experiment.seed},
              "prepared_artifact_sha256": {name: value["sha256"] for name, value in artifacts.items()},
              "attempts": partition.attempts, "retries": partition.retries}
    (diagnostic / "partition_diagnostic.json").write_text(json.dumps(report))
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in processed.iterdir()}
    monkeypatch.setattr("efids.data.partition.dirichlet_partition", lambda *args: pytest.fail("Saved clients must not be resampled"))
    if corrupt:
        with (diagnostic / clients[0]["index_file"]).open("ab") as stream:
            stream.write(b"changed")
        with pytest.raises(ArtifactError, match="checksum mismatch"):
            run_partition(config, from_diagnostic=diagnostic)
    else:
        finalized = run_partition(config, from_diagnostic=diagnostic)
        assert finalized["finalized_from_diagnostic"]["client_indices_reused"]
        for client in finalized["clients"]:
            assert client["sha256"] == clients[client["client_id"]]["sha256"]
    assert before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in processed.iterdir()}
