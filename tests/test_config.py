"""Configuration contract and invalid-input tests; no dataset is read."""

import json
import re
from dataclasses import FrozenInstanceError, fields, is_dataclass
from pathlib import Path

import pytest
import yaml

from efids.config import Config, ConfigError, DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config


@pytest.fixture
def document():
    return yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))


def write_config(tmp_path, document):
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path


def test_valid_default_config():
    config = load_config()
    assert isinstance(config, Config)
    for field in fields(Config):
        if field.name not in {"source_path", "project_root"}:
            assert is_dataclass(getattr(config, field.name))
    assert config.source_path == DEFAULT_CONFIG_PATH
    assert config.experiment.seed == 42
    assert config.data.expected_features == 115
    assert config.data.raw_dir == Path(r"D:\nbaiot").resolve()
    assert config.data.subsample is None
    assert (config.split.train, config.split.validation, config.split.test) == (0.8, 0.1, 0.1)
    assert config.split.stratified is True
    assert config.partition.num_clients == 5
    assert config.partition.alpha == 0.5
    assert config.model.input_dim == 115
    assert config.model.hidden_dims == (128, 64)
    assert config.model.output_dim == 11
    assert config.model.activation == "relu"
    assert config.training.optimizer == "adam"
    assert config.training.loss == "cross_entropy"
    assert config.training.learning_rate == 0.001
    assert config.training.batch_size == 256
    assert config.centralized.epochs == 60
    assert config.federated.strategy == "fedavg"
    assert config.federated.rounds == 20
    assert config.federated.local_epochs == 3
    assert config.federated.fraction_fit == config.federated.fraction_evaluate == 1.0


def test_split_ratios_must_sum_to_one(tmp_path, document):
    document["split"]["train"] = 0.7
    with pytest.raises(ConfigError, match="split:.*sum to 1"):
        load_config(write_config(tmp_path, document))


@pytest.mark.parametrize(
    ("section", "key"),
    [
        ("partition", "alpha"),
        ("partition", "num_clients"),
        ("federated", "rounds"),
        ("federated", "local_epochs"),
        ("centralized", "epochs"),
        ("training", "batch_size"),
        ("training", "learning_rate"),
    ],
)
@pytest.mark.parametrize("value", [0, -1])
def test_required_positive_values(tmp_path, document, section, key, value):
    document[section][key] = value
    with pytest.raises(ConfigError, match=re.escape(f"{section}.{key}") + ":.*greater than 0"):
        load_config(write_config(tmp_path, document))


@pytest.mark.parametrize(
    "section",
    [None, "experiment", "data", "split", "partition", "model", "training",
     "centralized", "federated", "explanation", "web"],
)
def test_unknown_keys_are_rejected_at_every_level(tmp_path, document, section):
    target = document if section is None else document[section]
    target["misspelled_setting"] = 1
    context = "config" if section is None else section
    with pytest.raises(ConfigError, match=f"{context}: unknown keys: misspelled_setting"):
        load_config(write_config(tmp_path, document))


def test_missing_config_file(tmp_path):
    missing = tmp_path / "does_not_exist.yaml"
    with pytest.raises(ConfigError, match="Config file not found:") as error:
        load_config(missing)
    assert str(missing) in str(error.value)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("partition", "num_clients", True),
        ("partition", "num_clients", 2.5),
        ("federated", "rounds", "20"),
        ("training", "learning_rate", "0.001"),
        ("training", "learning_rate", True),
        ("split", "stratified", "true"),
        ("model", "hidden_dims", [128, "64"]),
        ("data", "raw_dir", None),
    ],
)
def test_wrong_types_are_not_silently_coerced(tmp_path, document, section, key, value):
    document[section][key] = value
    with pytest.raises(ConfigError, match=re.escape(f"{section}.{key}")):
        load_config(write_config(tmp_path, document))


@pytest.mark.parametrize(
    ("section", "key"),
    [("partition", "alpha"), ("training", "learning_rate"), ("split", "train")],
)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_numbers_are_rejected(tmp_path, document, section, key, value):
    document[section][key] = value
    with pytest.raises(ConfigError, match=re.escape(f"{section}.{key}") + ":.*finite number"):
        load_config(write_config(tmp_path, document))


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("split", "train", 0),
        ("split", "train", 1),
        ("model", "dropout", -0.1),
        ("model", "dropout", 1),
        ("model", "hidden_dims", []),
        ("model", "hidden_dims", [128, 0]),
        ("model", "input_dim", 114),
        ("model", "output_dim", 10),
        ("data", "expected_features", 114),
        ("partition", "min_classes", 12),
        ("partition", "min_records", 1),
        ("training", "num_workers", -1),
        ("training", "device", "invalid"),
        ("federated", "fraction_fit", 0),
        ("federated", "fraction_evaluate", 1.1),
        ("federated", "server_address", "localhost"),
        ("federated", "server_address", "localhost:70000"),
        ("federated", "server_address", "localhost:" + "9" * 5000),
        ("explanation", "top_k", 116),
        ("explanation", "reconstruction_atol", -0.001),
        ("web", "port", 0),
        ("experiment", "seed", -1),
        ("experiment", "name", "../escape"),
    ],
)
def test_ranges_and_cross_field_constraints(tmp_path, document, section, key, value):
    document[section][key] = value
    with pytest.raises(ConfigError, match=re.escape(f"{section}.{key}")):
        load_config(write_config(tmp_path, document))


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [("model", "activation", "sigmoid"), ("training", "optimizer", "sgd"),
     ("training", "loss", "mse"), ("federated", "strategy", "unknown")],
)
def test_unsupported_choices(tmp_path, document, section, key, value):
    document[section][key] = value
    with pytest.raises(ConfigError, match=re.escape(f"{section}.{key}") + ":.*one of"):
        load_config(write_config(tmp_path, document))


@pytest.mark.parametrize("remove_section", [True, False])
def test_missing_required_keys(tmp_path, document, remove_section):
    if remove_section:
        del document["training"]
        message = "config: missing keys: training"
    else:
        del document["training"]["learning_rate"]
        message = "training: missing keys: learning_rate"
    with pytest.raises(ConfigError, match=message):
        load_config(write_config(tmp_path, document))


@pytest.mark.parametrize("text", ["", "- not-a-mapping", "training: null", "[unclosed"])
def test_empty_or_malformed_yaml(tmp_path, text):
    path = tmp_path / "invalid.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


@pytest.mark.parametrize("text", ["training: {}\ntraining: {}\n", "training:\n  epochs: 1\n  epochs: 2\n"])
def test_duplicate_keys_are_rejected(tmp_path, text):
    path = tmp_path / "duplicate.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="duplicate key:"):
        load_config(path)


def test_relative_output_paths_are_rooted_in_repository(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config()
    assert config.experiment.runs_dir == PROJECT_ROOT / "runs"
    assert config.data.processed_dir == PROJECT_ROOT / "data" / "processed"
    assert config.web.bundle_dir == PROJECT_ROOT / "runs" / "nbaiot_dedup_raw32_federated" / "bundle"
    assert not (tmp_path / "runs").exists()
    assert not (tmp_path / "data").exists()


def test_config_file_location_does_not_change_relative_paths(tmp_path, document):
    config = load_config(write_config(tmp_path, document))
    assert config.experiment.runs_dir == PROJECT_ROOT / "runs"
    assert config.data.processed_dir == PROJECT_ROOT / "data" / "processed"


@pytest.mark.parametrize(
    ("section", "key"),
    [("experiment", "runs_dir"), ("data", "processed_dir"), ("web", "bundle_dir")],
)
def test_outputs_cannot_target_raw_dataset(tmp_path, document, section, key):
    document["data"]["raw_dir"] = str(tmp_path / "raw")
    document[section][key] = str(tmp_path / "raw" / "outputs")
    with pytest.raises(ConfigError, match=re.escape(f"{section}.{key}") + ":.*data.raw_dir"):
        load_config(write_config(tmp_path, document))
    assert not (tmp_path / "raw").exists()


def test_snapshot_is_serializable_and_reloadable(tmp_path):
    config = load_config()
    snapshot = config.to_dict()
    assert "source_path" not in snapshot
    assert "project_root" not in snapshot
    assert snapshot["model"]["hidden_dims"] == [128, 64]
    assert json.loads(json.dumps(snapshot)) == snapshot
    restored = load_config(write_config(tmp_path, snapshot))
    assert restored.to_dict() == snapshot


def test_loaded_config_is_immutable():
    config = load_config()
    with pytest.raises(FrozenInstanceError):
        config.training.batch_size = 1
    with pytest.raises(FrozenInstanceError):
        config.training = None
    assert isinstance(config.model.hidden_dims, tuple)
