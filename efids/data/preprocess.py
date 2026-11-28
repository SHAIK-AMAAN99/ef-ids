"""IM1: schema validation, chunked cleaning, frozen splits and train-only scaling."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import math
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
import yaml
from sklearn.preprocessing import LabelEncoder, StandardScaler

from efids.config import Config, saved_settings_match
from efids.data.deduplicate import (
    Float32Index, audit_split_overlap, audit_test_input_overlap, canonical_float32,
    deduplicate, save_test_input_matches, scaled_overlap_warnings,
)
from efids.data.errors import (
    ArtifactError, CSVReadError, DatasetLayoutError, GlobalSplitError,
    MissingSourceFileError, ResourceError, SchemaError, UnknownLabelError,
    PreprocessingError,
)


CLASS_LABELS = (
    "Benign", "Gafgyt: Combo", "Gafgyt: Junk", "Gafgyt: Scan", "Gafgyt: TCP",
    "Gafgyt: UDP", "Mirai: ACK", "Mirai: Scan", "Mirai: SYN", "Mirai: UDP",
    "Mirai: UDPplain",
)
DEVICES = (
    "Danmini_Doorbell", "Ecobee_Thermostat", "Ennio_Doorbell",
    "Philips_B120N10_Baby_Monitor", "Provision_PT_737E_Security_Camera",
    "Provision_PT_838_Security_Camera", "Samsung_SNH_1011_N_Webcam",
    "SimpleHome_XCS7_1002_WHT_Security_Camera", "SimpleHome_XCS7_1003_WHT_Security_Camera",
)
NO_MIRAI = {"Ennio_Doorbell", "Samsung_SNH_1011_N_Webcam"}
ATTACK_LABELS = {
    "gafgyt_attacks": {"combo": 1, "junk": 2, "scan": 3, "tcp": 4, "udp": 5},
    "mirai_attacks": {"ack": 6, "scan": 7, "syn": 8, "udp": 9, "udpplain": 10},
}
REJECTION_REASONS = ("non_numeric", "missing_value", "infinite_value", "float32_overflow")
SPLIT_NAMES = ("train", "validation", "test")
MAX_PARSE_ROWS = 8192
SPLIT_BUFFER_BYTES = 64 * 1024**2
ESTIMATED_PEAK_BYTES = 512 * 1024**2


@dataclass(frozen=True)
class SourceFile:
    path: Path
    relative_path: str
    label_id: int
    file_id: int
    size_bytes: int
    mtime_ns: int


@dataclass(frozen=True)
class PreprocessResult:
    processed_dir: Path
    run_dir: Path
    manifest: dict
    reused: bool = False


class PeakMemory:
    def __init__(self):
        self.process = psutil.Process()
        self.peak_bytes = 0
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def sample(self):
        info = self.process.memory_info()
        self.peak_bytes = max(self.peak_bytes, info.rss, getattr(info, "peak_wset", 0))

    def _sample(self):
        while not self.stop_event.wait(0.05):
            self.sample()

    def start(self):
        self.sample()
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join()
        self.sample()


class _HashingReader(io.RawIOBase):
    def __init__(self, path):
        super().__init__()
        self.stream = path.open("rb")
        self.hasher = hashlib.sha256()

    def readable(self):
        return True

    def readinto(self, buffer):
        count = self.stream.readinto(buffer)
        if count:
            self.hasher.update(memoryview(buffer)[:count])
        return count

    def close(self):
        self.stream.close()
        super().close()


def label_for_path(path: Path) -> int:
    if path.name == "benign_traffic.csv":
        return 0
    family = ATTACK_LABELS.get(path.parent.name)
    if family is None or path.suffix != ".csv" or path.stem not in family:
        raise UnknownLabelError(f"Unknown attack family or label: {path}")
    return family[path.stem]


def inspect_sources(raw_dir: Path, expected_features: int = 115):
    if not raw_dir.is_dir():
        raise DatasetLayoutError(f"Dataset folder is missing: {raw_dir}")
    actual_devices = {path.name for path in raw_dir.iterdir() if path.is_dir()}
    if actual_devices != set(DEVICES):
        raise DatasetLayoutError(f"Device folders differ: missing={sorted(set(DEVICES) - actual_devices)}, unexpected={sorted(actual_devices - set(DEVICES))}")
    extra_root_csvs = {path.name for path in raw_dir.glob("*.csv")} - {"demonstrate_structure.csv"}
    if extra_root_csvs:
        raise DatasetLayoutError(f"Unexpected root CSVs: {sorted(extra_root_csvs)}")
    paths = []
    for device in DEVICES:
        directory = raw_dir / device
        benign = directory / "benign_traffic.csv"
        if not benign.is_file():
            raise MissingSourceFileError(f"Missing source file: {benign}")
        expected_families = {"gafgyt_attacks"} | ({"mirai_attacks"} if device not in NO_MIRAI else set())
        actual_families = {path.name for path in directory.iterdir() if path.is_dir()}
        if actual_families != expected_families:
            raise DatasetLayoutError(f"Attack folders differ for {device}: expected={sorted(expected_families)}, actual={sorted(actual_families)}")
        extra_device_csvs = {path.name for path in directory.glob("*.csv")} - {"benign_traffic.csv"}
        if extra_device_csvs:
            raise UnknownLabelError(f"Unknown traffic files in {device}: {sorted(extra_device_csvs)}")
        paths.append(benign)
        for family in sorted(expected_families):
            folder = directory / family
            actual = {path.name for path in folder.glob("*.csv")}
            expected = {name + ".csv" for name in ATTACK_LABELS[family]}
            for name in sorted(actual - expected):
                label_for_path(folder / name)
            if expected - actual:
                raise MissingSourceFileError(f"Missing source files in {folder}: {sorted(expected - actual)}")
            paths.extend(folder / name for name in sorted(expected))
    sources, columns = [], None
    for file_id, path in enumerate(paths):
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                header = next(csv.reader(stream), None)
        except (OSError, UnicodeError, csv.Error) as exc:
            raise SchemaError(f"Cannot read CSV header in {path}: {exc}") from exc
        if header is None or len(header) != expected_features:
            raise SchemaError(f"{path}: expected {expected_features} features, got {0 if header is None else len(header)}")
        if len(set(header)) != len(header) or any(not name.strip() for name in header):
            raise SchemaError(f"{path}: duplicate or empty feature names")
        if columns is None:
            columns = header
        elif header != columns:
            mismatch = next(i for i, (a, b) in enumerate(zip(columns, header)) if a != b)
            raise SchemaError(f"{path}: column order differs at feature {mismatch}: expected {columns[mismatch]!r}, got {header[mismatch]!r}")
        stat = path.stat()
        sources.append(SourceFile(path, path.relative_to(raw_dir).as_posix(), label_for_path(path), file_id, stat.st_size, stat.st_mtime_ns))
    return sources, columns


def clean_chunk(frame: pd.DataFrame):
    """Reject incomplete records; reason counts are mutually exclusive.

    Numeric values are audited as float64 before being stored as float32.
    Infinity becomes missing and is rejected; no imputation uses held-out data.
    """
    missing_cells = frame.isna().to_numpy()
    missing = missing_cells.any(axis=1)
    converted = frame.apply(pd.to_numeric, errors="coerce")
    numeric = converted.to_numpy(dtype=np.float64)
    non_numeric = (np.isnan(numeric) & ~missing_cells).any(axis=1)
    for name in frame:
        if frame[name].dtype.kind == "b":
            non_numeric[:] = True
    infinite = np.isinf(numeric).any(axis=1)
    numeric[~np.isfinite(numeric)] = np.nan
    with np.errstate(over="ignore", invalid="ignore"):
        float32 = numeric.astype(np.float32)
    overflow = np.isinf(float32).any(axis=1)
    masks = (non_numeric, missing, infinite, overflow)
    rejected = np.zeros(len(frame), dtype=bool)
    reasons = {}
    for name, mask in zip(REJECTION_REASONS, masks):
        current = mask & ~rejected
        reasons[name] = int(current.sum())
        rejected |= mask
    keep = ~rejected
    values64 = np.ascontiguousarray(numeric[keep], dtype=np.float64)
    values32 = np.ascontiguousarray(float32[keep], dtype=np.float32)
    if not np.isfinite(values32).all():
        raise CSVReadError("Cleaning produced non-finite accepted features")
    return values64, values32, keep, reasons


def fixed_label_encoder() -> LabelEncoder:
    encoder = LabelEncoder()
    # LabelEncoder's object/string lookup supports an explicitly supplied order.
    encoder.classes_ = np.array(CLASS_LABELS, dtype=object)
    return encoder


def _allocate(counts: np.ndarray, total: int, rng) -> np.ndarray:
    expected = counts.astype(np.float64) * (total / int(counts.sum()))
    result = np.floor(expected).astype(np.int64)
    remainder = total - int(result.sum())
    tie_order = rng.permutation(len(counts))
    ranked = tie_order[np.argsort(-(expected - result)[tie_order], kind="stable")]
    result[ranked[:remainder]] += 1
    return result


def freeze_global_split(labels: np.ndarray, config: Config, directory: Path) -> dict:
    return freeze_grouped_split(labels, (), config, directory)


def freeze_grouped_split(labels, conflict_groups, config: Config, directory: Path) -> dict:
    """Exact stratified quotas with conflicting-label vectors kept atomic.

    Assign multi-label groups to quota capacities, then shuffle and fill each
    label's singleton rows. A constrained binary assignment preserves both
    exact quotas and group integrity; impossible groupings fail explicitly.
    """
    if not config.split.stratified:
        raise GlobalSplitError("The report requires split.stratified=true")
    counts = np.bincount(labels, minlength=len(CLASS_LABELS)).astype(np.int64)
    total = len(labels)
    if (counts < 3).any():
        raise GlobalSplitError(f"Every class needs records in all three splits; class counts={counts.tolist()}")
    n_train = math.floor(total * config.split.train)
    n_validation = math.floor(total * config.split.validation)
    rng = np.random.default_rng(config.experiment.seed)
    train_counts = _allocate(counts, n_train, rng)
    validation_counts = _allocate(counts - train_counts, n_validation, rng)
    test_counts = counts - train_counts - validation_counts
    quotas = np.stack([train_counts, validation_counts, test_counts], axis=1)
    if (quotas < 1).any():
        raise GlobalSplitError("Stratified split cannot place every class in train, validation and test; provide more records")
    if max(n_train, n_validation, total - n_train - n_validation, int(counts.max())) * 8 > SPLIT_BUFFER_BYTES:
        raise ResourceError("Global split index buffer exceeds its 64 MiB memory budget; no subsampling was performed")
    tags = np.full(total, 255, dtype=np.uint8)
    grouped = np.zeros(total, dtype=bool)
    remaining = quotas.copy()
    if len(conflict_groups):
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import lil_matrix

        n_groups = len(conflict_groups)
        if n_groups * 3 * 8 > SPLIT_BUFFER_BYTES:
            raise ResourceError("Conflicting-vector assignment exceeds the split memory budget")
        matrix = lil_matrix((n_groups + len(CLASS_LABELS) * 3, n_groups * 3), dtype=np.float64)
        lower = np.r_[np.ones(n_groups), np.zeros(len(CLASS_LABELS) * 3)]
        upper = np.r_[np.ones(n_groups), quotas.ravel()]
        costs = rng.random((n_groups, 3)) * 1e-4
        preferred = rng.choice(3, size=n_groups, p=[config.split.train, config.split.validation, config.split.test])
        costs += np.eye(3)[preferred] * -1
        for group_id, group in enumerate(conflict_groups):
            group = np.asarray(group, dtype=np.int64)
            if (not len(group) or group.min() < 0 or group.max() >= total
                    or len(np.unique(group)) != len(group) or grouped[group].any()):
                raise GlobalSplitError("Conflicting vector groups contain invalid or repeated row indices")
            grouped[group] = True
            group_counts = np.bincount(labels[group], minlength=len(CLASS_LABELS))
            for split_id in range(3):
                column = group_id * 3 + split_id
                matrix[group_id, column] = 1
                for label_id in np.flatnonzero(group_counts):
                    matrix[n_groups + label_id * 3 + split_id, column] = group_counts[label_id]
        assignment = milp(costs.ravel(), integrality=np.ones(n_groups * 3),
                          bounds=Bounds(0, 1), constraints=LinearConstraint(matrix.tocsc(), lower, upper),
                          options={"time_limit": 60})
        if not assignment.success:
            raise GlobalSplitError("Impossible grouped stratified split: atomic vectors cannot meet class quotas; " + assignment.message)
        selections = np.rint(assignment.x).astype(np.int64).reshape(-1, 3)
        if not (selections.sum(axis=1) == 1).all():
            raise GlobalSplitError("Grouped split solver returned a non-integral assignment")
        for group, choice in zip(conflict_groups, selections):
            split_id = int(np.argmax(choice))
            group = np.asarray(group, dtype=np.int64)
            tags[group] = split_id
            remaining[:, split_id] -= np.bincount(labels[group], minlength=len(CLASS_LABELS))
        if (remaining < 0).any():
            raise GlobalSplitError("Atomic groups exceed a stratified quota")
    for label_id, quota in enumerate(remaining):
        indices = np.flatnonzero((labels == label_id) & ~grouped)
        if int(quota.sum()) != len(indices):
            raise GlobalSplitError("Singleton counts differ from remaining stratified quotas")
        rng.shuffle(indices)
        start = 0
        for split_id, count in enumerate(quota):
            tags[indices[start:start + count]] = split_id
            start += count
    if (tags == 255).any():
        raise GlobalSplitError("Grouped split left rows unassigned")
    np.save(directory / "split_membership.npy", tags, allow_pickle=False)
    for split_id, name in enumerate(SPLIT_NAMES):
        indices = np.flatnonzero(tags == split_id)
        rng.shuffle(indices)
        np.save(directory / f"{name}_indices.npy", indices, allow_pickle=False)
    return {name: {label: int(quotas[i, split_id]) for i, label in enumerate(CLASS_LABELS)}
            for split_id, name in enumerate(SPLIT_NAMES)}


def _raw_chunks(path: Path, n_features: int, chunk_size: int):
    with path.open("rb") as stream:
        while True:
            values = np.fromfile(stream, dtype=np.float32, count=chunk_size * n_features)
            if not len(values):
                break
            if len(values) % n_features:
                raise ArtifactError(f"Incomplete float32 feature cache: {path}")
            yield values.reshape(-1, n_features)


def fit_training_scaler(raw_path: Path, tags: np.ndarray, n_features: int,
                        chunk_size: int) -> StandardScaler:
    scaler = StandardScaler()
    offset = 0
    for values in _raw_chunks(raw_path, n_features, chunk_size):
        train = values[tags[offset:offset + len(values)] == 0]
        if len(train):
            scaler.partial_fit(train)
        offset += len(values)
    if offset != len(tags):
        raise ArtifactError("Feature rows and split membership differ")
    if not hasattr(scaler, "mean_"):
        raise GlobalSplitError("No training records available for scaler fitting")
    return scaler


def _write_header(stream, dtype, shape):
    np.lib.format.write_array_header_2_0(stream, {
        "descr": np.dtype(dtype).str, "fortran_order": False, "shape": shape,
    })


def _wrap_npy(raw_path, destination, dtype, shape):
    with raw_path.open("rb") as source, destination.open("wb") as target:
        _write_header(target, dtype, shape)
        shutil.copyfileobj(source, target, length=8 * 1024**2)
    raw_path.unlink()


def _sha256(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _write_json(path, document):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _processing_config(config):
    snapshot = config.to_dict()
    return {"data": snapshot["data"], "split": snapshot["split"],
            "seed": config.experiment.seed, "class_labels": list(CLASS_LABELS),
            "deduplication": "raw_float32_vector_and_label_v1; atomic conflicting-label groups",
            "scaled_overlap_policy": "warning; preserve rows/splits; full and filtered test metrics"}


def _compact_caches(paths, keep, n_features, chunk_size):
    """Compact only this run's scratch caches, with bounded sequential reads."""
    specifications = {"features": (np.float32, n_features), "labels": (np.uint8, 1),
                      "source_files": (np.uint16, 1), "source_rows": (np.uint64, 1)}
    for name, (dtype, width) in specifications.items():
        path = paths[name]
        temporary = path.with_suffix(path.suffix + ".kept")
        offset = 0
        with path.open("rb") as source, temporary.open("wb") as target:
            while True:
                block = np.fromfile(source, dtype=dtype, count=chunk_size * width)
                if not len(block):
                    break
                block = block.reshape(-1, width)
                selection = keep[offset:offset + len(block)]
                block[selection].tofile(target)
                offset += len(block)
        if offset != len(keep):
            raise ArtifactError(f"Compaction row count mismatch: {path}")
        temporary.replace(path)


def verify_prepared(directory: Path) -> dict:
    try:
        manifest = json.loads((directory / "dataset_manifest.json").read_text(encoding="utf-8"))
        if manifest["status"] != "complete":
            raise ArtifactError("Prepared data is not complete")
        for name, expected in manifest["artifacts"].items():
            path = directory / name
            if path.stat().st_size != expected["size_bytes"] or _sha256(path) != expected["sha256"]:
                raise ArtifactError(f"Prepared artifact checksum mismatch: {path}")
        return manifest
    except (OSError, ValueError, KeyError) as exc:
        if isinstance(exc, ArtifactError):
            raise
        raise ArtifactError(f"Cannot verify prepared dataset at {directory}: {exc}") from exc


def preprocess(config: Config, logger: logging.Logger | None = None) -> PreprocessResult:
    started = time.perf_counter()
    logger = logger or logging.getLogger("efids.preprocess")
    if config.data.subsample is not None:
        raise ResourceError("Subsampling is disabled for IM1; obtain explicit approval before implementing or enabling it")
    sources, columns = inspect_sources(config.data.raw_dir, config.data.expected_features)
    processed = config.data.processed_dir / config.experiment.name
    run_dir = config.experiment.runs_dir / f"{config.experiment.name}_preprocess"
    if processed.exists() or run_dir.exists():
        manifest = verify_prepared(processed)
        if not saved_settings_match(manifest["processing_config"], _processing_config(config)):
            raise ArtifactError("Existing prepared data uses a different processing config; use a new experiment name")
        current = [(s.relative_path, s.size_bytes, s.mtime_ns) for s in sources]
        old = [(s["path"], s["size_bytes"], s["mtime_ns"]) for s in manifest["files"]]
        if current != old or not (run_dir / "dataset_manifest.json").is_file():
            raise ArtifactError("Source files or preprocessing run changed; use a new experiment name")
        logger.info("Reused verified prepared data; frozen split indices are unchanged")
        return PreprocessResult(processed, run_dir, manifest, True)

    memory = psutil.virtual_memory()
    chunk_size = min(config.data.chunk_size, MAX_PARSE_ROWS)
    logger.info("RAM total=%s available=%s bytes; estimated peak=%s bytes; effective chunk=%s", memory.total, memory.available, ESTIMATED_PEAK_BYTES, chunk_size)
    if memory.available < ESTIMATED_PEAK_BYTES + 64 * 1024**2:
        raise ResourceError("Available RAM is below the estimated preprocessing budget plus headroom; no subsampling was performed")
    processed.mkdir(parents=True)
    run_dir.mkdir(parents=True)
    handler = logging.FileHandler(run_dir / "preprocess.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    monitor = PeakMemory()
    monitor.start()
    scratch = run_dir / "_scratch"
    scratch.mkdir()
    auditor = Float32Index(scratch, len(columns))
    raw_paths = {"features": scratch / "features.f32", "labels": scratch / "labels.u8",
                 "source_files": scratch / "source_files.u16", "source_rows": scratch / "source_rows.u64"}
    handles = {name: path.open("wb") for name, path in raw_paths.items()}
    file_manifests = []
    accepted_total = 0
    class_counts = np.zeros(len(CLASS_LABELS), dtype=np.int64)
    labels = tags = None
    try:
        (run_dir / "resolved_config.yaml").write_text(yaml.safe_dump(config.to_dict(), sort_keys=False), encoding="utf-8")
        for source in sources:
            input_rows = 0
            accepted = 0
            rejected = dict.fromkeys(REJECTION_REASONS, 0)
            reader = _HashingReader(source.path)
            try:
                with io.BufferedReader(reader, buffer_size=1024**2) as stream:
                    with pd.read_csv(stream, chunksize=chunk_size, float_precision="round_trip",
                                     skip_blank_lines=False, encoding="utf-8-sig", low_memory=False) as chunks:
                        for frame in chunks:
                            if list(frame.columns) != columns or not isinstance(frame.index, pd.RangeIndex):
                                raise SchemaError(f"{source.path}: record width differs from the 115-feature header")
                            _, values32, keep, reasons = clean_chunk(frame)
                            values32 = canonical_float32(values32)
                            values32.tofile(handles["features"])
                            np.full(len(values32), source.label_id, dtype=np.uint8).tofile(handles["labels"])
                            np.full(len(values32), source.file_id, dtype=np.uint16).tofile(handles["source_files"])
                            (np.flatnonzero(keep).astype(np.uint64) + input_rows + 1).tofile(handles["source_rows"])
                            auditor.append(values32)
                            input_rows += len(frame)
                            accepted += len(values32)
                            for reason, count in reasons.items():
                                rejected[reason] += count
                            if shutil.disk_usage(processed).free < 512 * 1024**2:
                                raise ResourceError("Less than 512 MiB free disk space; preprocessing stopped without subsampling")
            except (pd.errors.ParserError, ValueError, UnicodeError, OSError) as exc:
                if isinstance(exc, PreprocessingError):
                    raise
                raise CSVReadError(f"Cannot parse {source.path}: {exc}") from exc
            stat = source.path.stat()
            if (stat.st_size, stat.st_mtime_ns) != (source.size_bytes, source.mtime_ns):
                raise CSVReadError(f"Source changed while reading: {source.path}")
            class_counts[source.label_id] += accepted
            accepted_total += accepted
            file_manifests.append({
                "file_id": source.file_id, "path": source.relative_path,
                "class_id": source.label_id, "class_label": CLASS_LABELS[source.label_id],
                "size_bytes": source.size_bytes, "mtime_ns": source.mtime_ns,
                "sha256": reader.hasher.hexdigest(), "input_rows": input_rows,
                "accepted_rows": accepted, "rejected_rows": sum(rejected.values()),
                "rejected_by_reason": rejected,
            })
            logger.info("File %s/%s %s: input=%s accepted=%s rejected=%s", source.file_id + 1, len(sources), source.relative_path, input_rows, accepted, sum(rejected.values()))
        for handle in handles.values():
            handle.close()
        cleaning_accepted_total = accepted_total
        labels = np.memmap(raw_paths["labels"], mode="r", dtype=np.uint8, shape=(accepted_total,))
        try:
            retained, conflicts, duplicates = deduplicate(auditor, raw_paths["features"], labels, len(CLASS_LABELS), logger)
        finally:
            labels._mmap.close()
        retained_indices = np.flatnonzero(retained)
        np.save(processed / "retained_source_indices.npy", retained_indices, allow_pickle=False)
        new_conflicts = [np.searchsorted(retained_indices, group).tolist() for group in conflicts]
        duplicates["conflict_groups"] = [{"row_indices": group} for group in new_conflicts]
        offset = 0
        for file in file_manifests:
            count = file["accepted_rows"]
            file["retained_rows"] = int(retained[offset:offset + count].sum())
            file["duplicate_rows_removed"] = count - file["retained_rows"]
            offset += count
        _compact_caches(raw_paths, retained, len(columns), chunk_size)
        accepted_total = len(retained_indices)
        del retained, retained_indices
        class_counts = np.array(duplicates["per_class_retained_rows"], dtype=np.int64)
        logger.info("Raw float32 deduplication: input=%s retained=%s removed=%s conflicting_vectors=%s", cleaning_accepted_total, accepted_total, duplicates["removed_rows"], len(new_conflicts))
        _wrap_npy(raw_paths["labels"], processed / "y.npy", np.uint8, (accepted_total,))
        labels = np.load(processed / "y.npy", mmap_mode="r", allow_pickle=False)
        split_counts = freeze_grouped_split(labels, new_conflicts, config, processed)
        logger.info("Frozen stratified global split saved: %s", {name: sum(counts.values()) for name, counts in split_counts.items()})
        tags = np.load(processed / "split_membership.npy", mmap_mode="r", allow_pickle=False)
        for group in duplicates["conflict_groups"]:
            group["labels"] = labels[group["row_indices"]].tolist()
            group["split"] = SPLIT_NAMES[int(tags[group["row_indices"][0]])]
        scaler = fit_training_scaler(raw_paths["features"], tags, len(columns), chunk_size)
        logger.info("StandardScaler.partial_fit completed on %s training records only", int(scaler.n_samples_seen_))
        required_space = accepted_total * len(columns) * 4 + 256 * 1024**2
        if shutil.disk_usage(processed).free < required_space:
            raise ResourceError("Insufficient disk space for final float32 arrays")
        with (processed / "X_scaled.npy").open("wb") as stream:
            _write_header(stream, np.float32, (accepted_total, len(columns)))
            for values in _raw_chunks(raw_paths["features"], len(columns), chunk_size):
                scaled = scaler.transform(values, copy=False)
                if scaled.dtype != np.float32 or not np.isfinite(scaled).all():
                    raise ArtifactError("Scaler produced non-finite or non-float32 features")
                scaled.tofile(stream)
        _wrap_npy(raw_paths["features"], processed / "X_raw.npy", np.float32, (accepted_total, len(columns)))
        _wrap_npy(raw_paths["source_files"], processed / "source_file_ids.npy", np.uint16, (accepted_total,))
        _wrap_npy(raw_paths["source_rows"], processed / "source_row_numbers.npy", np.uint64, (accepted_total,))
        # Save the fitted scaler even if the final equality check fails.
        joblib.dump(scaler, processed / "scaler.pkl")
        joblib.dump(fixed_label_encoder(), processed / "label_encoder.pkl")
        _write_json(processed / "label_map.json", {"classes": [{"id": i, "label": label} for i, label in enumerate(CLASS_LABELS)]})
        for name in ("scaler.pkl", "label_encoder.pkl", "label_map.json"):
            shutil.copyfile(processed / name, run_dir / name)
        logger.info("Checking exact raw float32 equality across all three splits")
        overlap = {"raw": audit_split_overlap(processed / "X_raw.npy", tags, scratch, chunk_size, logger)}
        logger.info("Checking scaled float32 equality and recording test matches")
        test_order = np.load(processed / "test_indices.npy", allow_pickle=False)
        overlap["scaled"], matches = audit_test_input_overlap(processed / "X_scaled.npy", tags, test_order, scratch, chunk_size, logger)
        test_input_overlap = save_test_input_matches(processed, matches, labels, CLASS_LABELS)
        _write_json(run_dir / "split_overlap.json", overlap)
        _write_json(run_dir / "test_input_overlap.json", test_input_overlap)
        logger.info("Cross-split float32 vectors: raw=%s scaled=%s", overlap["raw"]["cross_split_vectors"], overlap["scaled"]["cross_split_vectors"])
        raw_disjoint = overlap["raw"]["disjoint"]
        warnings = scaled_overlap_warnings(overlap["scaled"])
        for warning in warnings:
            logger.warning("%s: %s vectors / %s rows; frozen rows/splits retained", warning["code"], warning["cross_split_vectors"], warning["cross_split_rows"])
        labels._mmap.close()
        tags._mmap.close()
        scratch.rmdir()
        artifacts = {path.name: {"size_bytes": path.stat().st_size, "sha256": _sha256(path)}
                     for path in sorted(processed.iterdir()) if path.is_file()}
        monitor.stop()
        manifest = {
            "format_version": 3, "status": "complete" if raw_disjoint else "failed_raw_overlap", "raw_dir": str(config.data.raw_dir),
            "processed_dir": str(processed), "run_dir": str(run_dir),
            "processing_config": _processing_config(config), "source_file_count": len(sources),
            "feature_count": len(columns), "feature_columns": columns, "class_labels": list(CLASS_LABELS),
            "files": file_manifests, "input_rows": sum(file["input_rows"] for file in file_manifests),
            "accepted_rows": accepted_total, "cleaning_accepted_rows": cleaning_accepted_total,
            "duplicate_rows_removed": duplicates["removed_rows"], "rejected_rows": sum(file["rejected_rows"] for file in file_manifests),
            "rejected_by_reason": {reason: sum(file["rejected_by_reason"][reason] for file in file_manifests) for reason in REJECTION_REASONS},
            "per_class_counts": {label: int(class_counts[i]) for i, label in enumerate(CLASS_LABELS)},
            "split": {"seed": config.experiment.seed, "algorithm": "PCG64; largest-remainder stratified quotas; seeded constrained assignment of conflicting-vector groups; per-class singleton shuffle; train=floor(N*train), validation=floor(N*validation), test=remainder",
                      "frozen_before_scaler_fit": True, "counts": {name: sum(counts.values()) for name, counts in split_counts.items()}, "per_class_counts": split_counts},
            "cleaning": {"imputation": "none; incomplete records rejected", "reason_priority": list(REJECTION_REASONS), "duplicates_removed": True},
            "duplicates": duplicates,
            "split_overlap": overlap,
            "warnings": warnings, "test_input_overlap": test_input_overlap,
            "evaluation_protocol": test_input_overlap["evaluation_protocol"],
            "scaler_fit": {"method": "StandardScaler.partial_fit", "split": "train", "rows": int(scaler.n_samples_seen_), "input_dtype": "float32"},
            "resources": {"ram_total_bytes": memory.total, "ram_available_bytes_at_start": memory.available,
                          "estimated_peak_bytes": ESTIMATED_PEAK_BYTES, "effective_chunk_rows": chunk_size,
                          "peak_memory_bytes": monitor.peak_bytes, "peak_method": "max Windows peak working set and 50ms sampled RSS",
                          "runtime_seconds": time.perf_counter() - started},
            "artifacts": artifacts,
        }
        _write_json(processed / "dataset_manifest.json", manifest)
        _write_json(run_dir / "dataset_manifest.json", manifest)
        _write_json(run_dir / "preprocess_summary.json", {key: manifest[key] for key in ("accepted_rows", "rejected_rows", "split", "duplicates", "resources")})
        if not raw_disjoint:
            raise GlobalSplitError("Raw float32 inputs overlap across splits; see split_overlap.json. Frozen rows/splits were not changed")
        return PreprocessResult(processed, run_dir, manifest)
    except Exception as exc:
        if monitor.thread.is_alive():
            monitor.stop()
        _write_json(run_dir / "failure.json", {"status": "failed", "error_type": type(exc).__name__, "message": str(exc),
                    "runtime_seconds": time.perf_counter() - started, "peak_memory_bytes": monitor.peak_bytes})
        raise
    finally:
        for array in (labels, tags):
            if array is not None and not array._mmap.closed:
                array._mmap.close()
        for handle in handles.values():
            handle.close()
        auditor.close()
        if monitor.thread.is_alive():
            monitor.stop()
        logger.removeHandler(handler)
        handler.close()
