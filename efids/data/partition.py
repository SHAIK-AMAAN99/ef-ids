"""IM2 data side: Dirichlet clients over the existing frozen training indices."""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psutil
import yaml

from efids.config import Config, ConfigError, DEFAULT_CONFIG_PATH, PartitionConfig, load_config
from efids.data.errors import ArtifactError, PartitionError, PreprocessingError
from efids.data.preprocess import CLASS_LABELS, PeakMemory, _sha256, _write_json, verify_prepared


@dataclass(frozen=True)
class ClientPartition:
    client_indices: tuple[np.ndarray, ...]
    class_counts: np.ndarray
    retries: int

    @property
    def attempts(self):
        return self.retries + 1


def _draw_proportions(rng, alpha, num_clients):
    return rng.dirichlet(np.full(num_clients, alpha, dtype=np.float64))


def _training_membership(train_indices, labels):
    if train_indices.ndim != 1 or train_indices.dtype.kind not in "iu":
        raise PartitionError("Training indices must be a one-dimensional integer array")
    if labels.ndim != 1 or labels.dtype.kind not in "iu":
        raise PartitionError("Labels must be a one-dimensional integer array")
    if not len(train_indices):
        raise PartitionError("The frozen training index set is empty")
    if train_indices.min() < 0 or train_indices.max() >= len(labels):
        raise PartitionError("Training index is outside the label array")
    membership = np.zeros(len(labels), dtype=bool)
    membership[train_indices] = True
    if int(membership.sum()) != len(train_indices):
        raise PartitionError("Frozen training indices contain duplicates")
    return membership


def validate_client_partition(client_indices, train_indices, labels) -> np.ndarray:
    """Prove exact training coverage, disjointness and absence of held-out rows."""
    membership = _training_membership(train_indices, labels)
    visits = np.zeros(len(labels), dtype=np.uint32)
    counts = np.zeros((len(client_indices), len(CLASS_LABELS)), dtype=np.int64)
    for client_id, indices in enumerate(client_indices):
        if indices.ndim != 1 or indices.dtype.kind not in "iu":
            raise PartitionError(f"Client {client_id}: indices must be a one-dimensional integer array")
        if len(indices) and (indices.min() < 0 or indices.max() >= len(labels)):
            raise PartitionError(f"Client {client_id}: index outside the dataset")
        if not membership[indices].all():
            raise PartitionError(f"Client {client_id}: contains non-training indices")
        np.add.at(visits, indices, 1)
        selected_labels = labels[indices]
        if len(selected_labels) and (selected_labels.min() < 0 or selected_labels.max() >= len(CLASS_LABELS)):
            raise PartitionError(f"Client {client_id}: unknown class ID")
        counts[client_id] = np.bincount(selected_labels, minlength=len(CLASS_LABELS))
    if not np.array_equal(visits, membership):
        raise PartitionError("Client indices are not disjoint or their union differs from frozen training")
    return counts


def dirichlet_partition(train_indices: np.ndarray, labels: np.ndarray,
                        settings: PartitionConfig, seed: int) -> ClientPartition:
    """Sample each class's client proportions; retry the entire assignment.

    PCG64 is seeded once. Retries advance the same generator. Cumulative
    proportion cut points are floored, with all remaining records assigned to
    the final client. No balancing alters the sampled Dirichlet proportions.
    """
    for name in ("num_clients", "min_records", "min_classes", "max_retries"):
        value = getattr(settings, name)
        if type(value) is not int or value < 1:
            raise PartitionError(f"partition.{name}: must be a positive integer")
    if type(settings.alpha) not in (float, int) or not math.isfinite(settings.alpha) or settings.alpha <= 0:
        raise PartitionError("partition.alpha: must be finite and greater than zero")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise PartitionError("Partition seed must be an integer in [0, 2**32)")
    _training_membership(train_indices, labels)
    train_labels = labels[train_indices]
    if train_labels.min() < 0 or train_labels.max() >= len(CLASS_LABELS):
        raise PartitionError("Frozen training contains an unknown class ID")
    class_totals = np.bincount(train_labels, minlength=len(CLASS_LABELS))
    available_classes = np.flatnonzero(class_totals)
    if len(train_indices) < settings.num_clients * settings.min_records:
        raise PartitionError(f"Impossible configuration: {len(train_indices)} training records cannot provide {settings.min_records} records to each of {settings.num_clients} clients")
    if len(available_classes) < settings.min_classes:
        raise PartitionError(f"Impossible configuration: only {len(available_classes)} training classes, but each client requires {settings.min_classes}")
    if int(np.minimum(class_totals, settings.num_clients).sum()) < settings.num_clients * settings.min_classes:
        raise PartitionError("Impossible configuration: rare-class record counts cannot provide the required label variety to every client")
    if settings.min_records < settings.min_classes:
        raise PartitionError("partition.min_records must be at least partition.min_classes")
    rng = np.random.default_rng(seed)
    last_sizes = last_variety = None
    for attempt in range(settings.max_retries + 1):
        parts = [[] for _ in range(settings.num_clients)]
        counts = np.zeros((settings.num_clients, len(CLASS_LABELS)), dtype=np.int64)
        for label_id in available_classes:
            indices = np.array(train_indices[train_labels == label_id], dtype=np.int64, copy=True)
            rng.shuffle(indices)
            proportions = _draw_proportions(rng, settings.alpha, settings.num_clients)
            if (not np.isfinite(proportions).all() or (proportions < 0).any()
                    or not np.isclose(proportions.sum(), 1)):
                raise PartitionError("Dirichlet sampler produced invalid proportions")
            cut_points = np.floor(np.cumsum(proportions)[:-1] * len(indices)).astype(np.int64)
            for client_id, selection in enumerate(np.split(indices, cut_points)):
                parts[client_id].append(selection)
                counts[client_id, label_id] = len(selection)
        sizes = counts.sum(axis=1)
        variety = (counts > 0).sum(axis=1)
        last_sizes, last_variety = sizes.tolist(), variety.tolist()
        if (sizes >= settings.min_records).all() and (variety >= settings.min_classes).all():
            clients = tuple(np.concatenate(client_parts) for client_parts in parts)
            del parts, indices
            for indices in clients:
                rng.shuffle(indices)
                indices.setflags(write=False)
            checked_counts = validate_client_partition(clients, train_indices, labels)
            if not np.array_equal(checked_counts, counts):
                raise PartitionError("Client label counts differ from sampled assignment")
            counts.setflags(write=False)
            return ClientPartition(clients, counts, attempt)
    raise PartitionError(f"Unable to meet client minimums after {settings.max_retries + 1} attempts ({settings.max_retries} retries): min_records={settings.min_records}, min_classes={settings.min_classes}, last_sizes={last_sizes}, last_label_variety={last_variety}, alpha={settings.alpha}, seed={seed}")


def _verified_clients(directory, report, train, labels, settings):
    if len(report["clients"]) != settings["num_clients"]:
        raise ArtifactError("Saved client count differs")
    clients = []
    for client_id, client in enumerate(report["clients"]):
        name = f"client_{client_id}_indices.npy"
        if client["client_id"] != client_id or client["index_file"] != name:
            raise ArtifactError("Saved client identity or filename differs")
        index_path = directory / name
        if _sha256(index_path) != client["sha256"]:
            raise ArtifactError(f"Client index checksum mismatch: {index_path}")
        clients.append(np.load(index_path, allow_pickle=False))
    counts = validate_client_partition(clients, train, labels)
    for client_id, client in enumerate(report["clients"]):
        expected_counts = dict(zip(CLASS_LABELS, counts[client_id].tolist()))
        if len(clients[client_id]) != client["records"] or client["per_class_counts"] != expected_counts:
            raise ArtifactError("Saved client counts differ from indices")
    if (counts.sum(axis=1) < settings["min_records"]).any() or ((counts > 0).sum(axis=1) < settings["min_classes"]).any():
        raise ArtifactError("Saved clients fail configured minimums")
    return clients, counts


def _load_diagnostic_partition(directory, train, labels, settings, dependencies):
    path = Path(directory).resolve() / "partition_diagnostic.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["settings"] != settings:
        raise ArtifactError("Diagnostic client settings differ from configured partition")
    if any(report["prepared_artifact_sha256"].get(name) != digest for name, digest in dependencies.items()):
        raise ArtifactError("Diagnostic clients refer to different frozen arrays")
    clients, counts = _verified_clients(path.parent, report, train, labels, settings)
    retries = report["retries"]
    if type(retries) is not int or not 0 <= retries <= settings["max_retries"] or report["attempts"] != retries + 1:
        raise ArtifactError("Diagnostic retry accounting is invalid")
    for indices in clients:
        indices.setflags(write=False)
    counts.setflags(write=False)
    return ClientPartition(tuple(clients), counts, retries), {"path": str(path), "sha256": _sha256(path), "client_indices_reused": True}


def read_partition(directory, train, labels, settings, dependencies, manifest_hash):
    """Read existing client files and prove they cover exactly the frozen training set."""
    path = directory / "partition_manifest.json"
    if not path.is_file():
        raise ArtifactError(f"Missing saved partition manifest: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["settings"] != settings or report["frozen_input_sha256"] != dependencies:
        raise ArtifactError("Existing partition settings or frozen inputs differ")
    if (report["status"] != "complete" or report["prepared_manifest_sha256"] != manifest_hash
            or tuple(report["class_labels"]) != CLASS_LABELS or report["training_records"] != len(train)):
        raise ArtifactError("Saved partition does not match the complete prepared dataset")
    clients, _ = _verified_clients(directory, report, train, labels, settings)
    return {**report, "output_dir": str(directory)}, clients


FROZEN_PARTITION_INPUTS = ("y.npy", "train_indices.npy", "validation_indices.npy", "test_indices.npy", "split_membership.npy")


def run_partition(config: Config, logger=None, *, from_diagnostic=None) -> dict:
    started = time.perf_counter()
    logger = logger or logging.getLogger("efids.partition")
    processed = config.data.processed_dir / config.experiment.name
    output = config.experiment.runs_dir / f"{config.experiment.name}_partition"
    monitor = PeakMemory()
    monitor.start()
    try:
        dataset = verify_prepared(processed)
        dataset_manifest_hash = _sha256(processed / "dataset_manifest.json")
        dependencies = {name: dataset["artifacts"][name]["sha256"] for name in FROZEN_PARTITION_INPUTS}
        partition_settings = {**config.to_dict()["partition"], "seed": config.experiment.seed}
        if dataset["processing_config"]["seed"] != config.experiment.seed:
            raise ArtifactError("Config seed differs from the frozen split; no split is regenerated")
        if tuple(dataset["class_labels"]) != CLASS_LABELS:
            raise ArtifactError("Prepared label order differs from the fixed class order")
        labels = np.load(processed / "y.npy", mmap_mode="r", allow_pickle=False)
        train = np.load(processed / "train_indices.npy", mmap_mode="r", allow_pickle=False)
        tags = np.load(processed / "split_membership.npy", mmap_mode="r", allow_pickle=False)
        handler = None
        try:
            if not (tags[train] == 0).all() or int((tags == 0).sum()) != len(train):
                raise ArtifactError("Saved training indices differ from frozen membership")
            report_path = output / "partition_manifest.json"
            if output.exists():
                if not report_path.is_file():
                    raise ArtifactError(f"Incomplete partition exists: {output}")
                report, _ = read_partition(output, train, labels, partition_settings, dependencies, dataset_manifest_hash)
                logger.info("Reused verified client partition")
                return report
            output.mkdir(parents=True)
            handler = logging.FileHandler(output / "partition.log", encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            logger.addHandler(handler)
            (output / "resolved_config.yaml").write_text(yaml.safe_dump(config.to_dict(), sort_keys=False), encoding="utf-8")
            provenance = None
            if from_diagnostic is None:
                result = dirichlet_partition(train, labels, config.partition, config.experiment.seed)
            else:
                result, provenance = _load_diagnostic_partition(from_diagnostic, train, labels, partition_settings, dependencies)
            clients = []
            for client_id, indices in enumerate(result.client_indices):
                name = f"client_{client_id}_indices.npy"
                path = output / name
                np.save(path, indices, allow_pickle=False)
                clients.append({"client_id": client_id, "records": len(indices),
                                "label_variety": int((result.class_counts[client_id] > 0).sum()),
                                "per_class_counts": {label: int(result.class_counts[client_id, i]) for i, label in enumerate(CLASS_LABELS)},
                                "index_file": name, "sha256": _sha256(path)})
            # Recheck every existing prepared artifact, including the frozen split files.
            verify_prepared(processed)
            if _sha256(processed / "dataset_manifest.json") != dataset_manifest_hash:
                raise ArtifactError("Prepared manifest changed during partitioning")
            monitor.stop()
            report = {"format_version": 1, "status": "complete", "settings": partition_settings,
                      "algorithm": "PCG64; per-class Dirichlet draws; shuffled class indices; cumulative floor cuts; final remainder; whole-assignment retry",
                      "class_labels": list(CLASS_LABELS), "training_records": len(train),
                      "retries": result.retries, "attempts": result.attempts,
                      "clients": clients, "frozen_input_sha256": dependencies,
                      "prepared_manifest_sha256": dataset_manifest_hash,
                      "invariants": {"disjoint": True, "union_equals_frozen_training": True, "held_out_rows_assigned": False, "saved_data_unchanged": True},
                      "resources": {"runtime_seconds": time.perf_counter() - started, "peak_memory_bytes": monitor.peak_bytes,
                                    "ram_total_bytes": psutil.virtual_memory().total}, "output_dir": str(output)}
            if provenance is not None:
                report["finalized_from_diagnostic"] = provenance
            _write_json(report_path, report)
            _write_json(output / "dataset_manifest.json", dataset)
            logger.info("Partition completed: clients=%s records=%s retries=%s peak_memory=%s bytes", len(clients), len(train), result.retries, monitor.peak_bytes)
            return report
        except Exception as exc:
            if handler is not None:
                _write_json(output / "failure.json", {"error_type": type(exc).__name__, "message": str(exc)})
            raise
        finally:
            for array in (labels, train, tags):
                array._mmap.close()
            if handler is not None:
                logger.removeHandler(handler)
                handler.close()
    finally:
        if monitor.thread.is_alive():
            monitor.stop()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Partition only the frozen training indices into Dirichlet clients")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--from-diagnostic", help="Verify and reuse saved diagnostic client indices without resampling")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        report = run_partition(load_config(args.config), from_diagnostic=args.from_diagnostic)
    except (ConfigError, PreprocessingError, OSError, ValueError, KeyError):
        logging.exception("Client partitioning failed")
        return 1
    print(f"Clients={len(report['clients'])} training_records={report['training_records']} attempts={report['attempts']} retries={report['retries']}")
    print("Class | " + " | ".join(f"Client {client['client_id']}" for client in report["clients"]))
    for label in CLASS_LABELS:
        print(label + " | " + " | ".join(str(client["per_class_counts"][label]) for client in report["clients"]))
    print("Total | " + " | ".join(str(client["records"]) for client in report["clients"]))
    print(f"Runtime={report['resources']['runtime_seconds']:.3f}s peak_memory={report['resources']['peak_memory_bytes']} bytes")
    print(f"Artifacts: {report['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
