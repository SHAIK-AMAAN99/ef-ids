"""Strict, typed configuration loading for EF-IDS experiments."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from types import UnionType
from typing import Any, Literal, TypeVar, get_args, get_origin, get_type_hints

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment.yaml"


class ConfigError(ValueError):
    """The configuration file is unavailable, malformed, or invalid."""


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    seed: int
    runs_dir: Path


@dataclass(frozen=True)
class DataConfig:
    raw_dir: Path
    processed_dir: Path
    expected_features: int
    chunk_size: int
    subsample: int | None


@dataclass(frozen=True)
class SplitConfig:
    train: float
    validation: float
    test: float
    stratified: bool


@dataclass(frozen=True)
class PartitionConfig:
    num_clients: int
    alpha: float
    min_records: int
    min_classes: int
    max_retries: int


@dataclass(frozen=True)
class ModelConfig:
    input_dim: int
    hidden_dims: tuple[int, ...]
    output_dim: int
    activation: Literal["relu"]
    dropout: float


@dataclass(frozen=True)
class TrainingConfig:
    optimizer: Literal["adam"]
    loss: Literal["cross_entropy"]
    learning_rate: float
    batch_size: int
    device: str
    num_workers: int


@dataclass(frozen=True)
class CentralizedConfig:
    epochs: int


@dataclass(frozen=True)
class FederatedConfig:
    strategy: Literal["fedavg"]
    rounds: int
    local_epochs: int
    fraction_fit: float
    fraction_evaluate: float
    server_address: str


@dataclass(frozen=True)
class ExplanationConfig:
    background_size: int
    importance_sample_size: int
    top_k: int
    reconstruction_atol: float
    reconstruction_rtol: float


@dataclass(frozen=True)
class WebConfig:
    bundle_dir: Path
    host: str
    port: int


@dataclass(frozen=True)
class Config:
    experiment: ExperimentConfig
    data: DataConfig
    split: SplitConfig
    partition: PartitionConfig
    model: ModelConfig
    training: TrainingConfig
    centralized: CentralizedConfig
    federated: FederatedConfig
    explanation: ExplanationConfig
    web: WebConfig
    source_path: Path
    project_root: Path

    def to_dict(self) -> dict[str, Any]:
        """Return a YAML/JSON-compatible snapshot with resolved absolute paths.

        Loader metadata is excluded so the snapshot can itself be loaded.
        This method does not write any files.
        """
        result = asdict(self)
        result.pop("source_path")
        result.pop("project_root")
        return _plain_values(result)


def saved_settings_match(saved: object, current: dict[str, Any]) -> bool:
    """Compare a saved snapshot or processing config using the current output locations."""
    if not isinstance(saved, dict):
        return False
    comparable = saved.copy()
    for section, key in (("data", "processed_dir"), ("experiment", "runs_dir"), ("web", "bundle_dir")):
        if section not in current:
            continue  # The processing config contains only the data section of these three.
        settings = saved.get(section)
        if not isinstance(settings, dict):
            return False
        old_path = settings.get(key)
        if not isinstance(old_path, str) or not old_path.strip():
            return False
        comparable[section] = {**settings, key: current[section][key]}
    return comparable == current


_SECTION_TYPES = {
    "experiment": ExperimentConfig,
    "data": DataConfig,
    "split": SplitConfig,
    "partition": PartitionConfig,
    "model": ModelConfig,
    "training": TrainingConfig,
    "centralized": CentralizedConfig,
    "federated": FederatedConfig,
    "explanation": ExplanationConfig,
    "web": WebConfig,
}
_Settings = TypeVar("_Settings")


class _StrictSafeLoader(yaml.SafeLoader):
    """Safe YAML loading that also rejects duplicate or non-string keys."""

    def construct_mapping(self, node, deep=False):
        self.flatten_mapping(node)
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise yaml.constructor.ConstructorError(
                    None, None, "configuration keys must be strings", key_node.start_mark
                )
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    None, None, f"duplicate key: {key}", key_node.start_mark
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def _plain_values(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _plain_values(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain_values(item) for item in value]
    return value


def _check_keys(value: Any, expected: set[str], context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{context}: expected a mapping")
    unknown = set(value) - expected
    if unknown:
        raise ConfigError(f"{context}: unknown keys: {', '.join(sorted(unknown))}")
    missing = expected - set(value)
    if missing:
        raise ConfigError(f"{context}: missing keys: {', '.join(sorted(missing))}")
    return value


def _typed_value(value: Any, expected: Any, context: str, root: Path) -> Any:
    """Decode only the field types used by our dataclasses, without coercing strings."""
    if expected is bool:
        if type(value) is not bool:
            raise ConfigError(f"{context}: expected a boolean")
        return value
    if expected is int:
        if type(value) is not int:
            raise ConfigError(f"{context}: expected an integer")
        return value
    if expected is float:
        if type(value) not in (int, float):
            raise ConfigError(f"{context}: expected a finite number")
        try:
            number = float(value)
        except OverflowError as exc:
            raise ConfigError(f"{context}: expected a finite number") from exc
        if not math.isfinite(number):
            raise ConfigError(f"{context}: expected a finite number")
        return number
    if expected in (str, Path):
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"{context}: expected a non-empty string")
        if expected is str:
            return value
        try:
            path = Path(value).expanduser()
            return (path if path.is_absolute() else root / path).resolve()
        except (OSError, ValueError) as exc:
            raise ConfigError(f"{context}: invalid path: {exc}") from exc
    origin = get_origin(expected)
    arguments = get_args(expected)
    if origin is Literal:
        if value not in arguments or type(value) is not type(arguments[0]):
            raise ConfigError(f"{context}: expected one of {arguments}")
        return value
    if origin is tuple:
        if not isinstance(value, list) or not value:
            raise ConfigError(f"{context}: expected a non-empty list")
        return tuple(
            _typed_value(item, arguments[0], f"{context}[{index}]", root)
            for index, item in enumerate(value)
        )
    if origin is UnionType and type(None) in arguments:
        if value is None:
            return None
        non_null_type = next(item for item in arguments if item is not type(None))
        return _typed_value(value, non_null_type, context, root)
    raise TypeError(f"Unsupported configuration field type: {expected}")


def _read_section(
    cls: type[_Settings], value: Any, context: str, root: Path
) -> _Settings:
    field_types = get_type_hints(cls)
    mapping = _check_keys(value, {item.name for item in fields(cls)}, context)
    return cls(
        **{
            name: _typed_value(mapping[name], annotation, f"{context}.{name}", root)
            for name, annotation in field_types.items()
        }
    )


def _validate(config: Config) -> None:
    positive_values = {
        "data.chunk_size": config.data.chunk_size,
        "partition.num_clients": config.partition.num_clients,
        "partition.alpha": config.partition.alpha,
        "partition.min_records": config.partition.min_records,
        "partition.min_classes": config.partition.min_classes,
        "partition.max_retries": config.partition.max_retries,
        "model.input_dim": config.model.input_dim,
        "model.output_dim": config.model.output_dim,
        "training.learning_rate": config.training.learning_rate,
        "training.batch_size": config.training.batch_size,
        "centralized.epochs": config.centralized.epochs,
        "federated.rounds": config.federated.rounds,
        "federated.local_epochs": config.federated.local_epochs,
        "explanation.background_size": config.explanation.background_size,
        "explanation.importance_sample_size": config.explanation.importance_sample_size,
        "explanation.top_k": config.explanation.top_k,
    }
    positive_values.update(
        {f"model.hidden_dims[{i}]": width for i, width in enumerate(config.model.hidden_dims)}
    )
    if config.data.subsample is not None:
        positive_values["data.subsample"] = config.data.subsample
    for name, value in positive_values.items():
        if value <= 0:
            raise ConfigError(f"{name}: must be greater than 0")

    ratios = (config.split.train, config.split.validation, config.split.test)
    for name, value in zip(("train", "validation", "test"), ratios):
        if not 0 < value < 1:
            raise ConfigError(f"split.{name}: must be greater than 0 and less than 1")
    if not math.isclose(math.fsum(ratios), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ConfigError("split: train, validation and test ratios must sum to 1")

    if not 0 <= config.experiment.seed < 2**32:
        raise ConfigError("experiment.seed: must be in [0, 2**32)")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", config.experiment.name):
        raise ConfigError("experiment.name: use letters, digits, underscores or hyphens")
    if config.data.expected_features != 115:
        raise ConfigError("data.expected_features: N-BaIoT requires 115 features")
    if config.model.input_dim != config.data.expected_features:
        raise ConfigError("model.input_dim: must equal data.expected_features")
    if config.model.output_dim != 11:
        raise ConfigError("model.output_dim: N-BaIoT requires 11 classes")
    if not 0 <= config.model.dropout < 1:
        raise ConfigError("model.dropout: must be in [0, 1)")
    if config.partition.min_classes > config.model.output_dim:
        raise ConfigError("partition.min_classes: cannot exceed model.output_dim")
    if config.partition.min_records < config.partition.min_classes:
        raise ConfigError("partition.min_records: must be at least partition.min_classes")
    if config.training.num_workers < 0:
        raise ConfigError("training.num_workers: must be non-negative")
    if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", config.training.device):
        raise ConfigError("training.device: expected cpu, cuda or cuda:<index>")

    for name in ("fraction_fit", "fraction_evaluate"):
        if not 0 < getattr(config.federated, name) <= 1:
            raise ConfigError(f"federated.{name}: must be in (0, 1]")
    if config.explanation.top_k > config.model.input_dim:
        raise ConfigError("explanation.top_k: cannot exceed model.input_dim")
    for name in ("reconstruction_atol", "reconstruction_rtol"):
        if getattr(config.explanation, name) < 0:
            raise ConfigError(f"explanation.{name}: must be non-negative")

    address = config.federated.server_address
    host, separator, port = address.rpartition(":")
    if not separator or not host or any(char.isspace() for char in host):
        raise ConfigError("federated.server_address: expected host:port")
    if not port.isascii() or not port.isdigit():
        raise ConfigError("federated.server_address: port must be in [1, 65535]")
    try:
        port_number = int(port)
    except ValueError as exc:
        raise ConfigError("federated.server_address: port must be in [1, 65535]") from exc
    if not 1 <= port_number <= 65535:
        raise ConfigError("federated.server_address: port must be in [1, 65535]")
    if not 1 <= config.web.port <= 65535:
        raise ConfigError("web.port: must be in [1, 65535]")
    if any(char.isspace() for char in config.web.host):
        raise ConfigError("web.host: must not contain whitespace")

    # These locations are writable in later steps; keep the raw dataset read only.
    output_paths = {
        "experiment.runs_dir": config.experiment.runs_dir,
        "data.processed_dir": config.data.processed_dir,
        "web.bundle_dir": config.web.bundle_dir,
    }
    for name, path in output_paths.items():
        if path.is_relative_to(config.data.raw_dir):
            raise ConfigError(f"{name}: must not be inside data.raw_dir")


def load_config(
    path: str | Path = DEFAULT_CONFIG_PATH,
    *,
    project_root: str | Path = PROJECT_ROOT,
) -> Config:
    """Load all required settings into frozen dataclasses and validate them.

    A relative config-file argument is relative to the current directory.
    Paths *inside* the YAML resolve against ``project_root``, which defaults
    to the repository root, regardless of the config file's location.
    This function does not inspect CSVs, create directories, or sample data.
    """
    try:
        source_path = Path(path).expanduser().resolve()
        root = Path(project_root).expanduser().resolve()
    except (OSError, TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid config file or project root path: {exc}") from exc
    try:
        text = source_path.read_text(encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise ConfigError(f"Config file not found: {source_path}") from exc
    except (OSError, UnicodeError) as exc:
        raise ConfigError(f"Cannot read config file {source_path}: {exc}") from exc
    try:
        document = yaml.load(text, Loader=_StrictSafeLoader)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in config file {source_path}: {exc}") from exc
    mapping = _check_keys(document, set(_SECTION_TYPES), "config")
    sections = {
        name: _read_section(cls, mapping[name], name, root)
        for name, cls in _SECTION_TYPES.items()
    }
    config = Config(**sections, source_path=source_path, project_root=root)
    _validate(config)
    return config
