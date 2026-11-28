"""Train the centralized baseline on the verified union of the frozen clients."""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset

from efids.config import Config, DEFAULT_CONFIG_PATH, load_config, saved_settings_match
from efids.data.errors import ArtifactError
from efids.data.partition import FROZEN_PARTITION_INPUTS, read_partition
from efids.data.preprocess import CLASS_LABELS, PeakMemory, _processing_config, _sha256, _write_json, verify_prepared
from efids.models import build_model


class ScaledRows(Dataset):
    """Each request gathers one bounded group from the immutable .npy files."""

    def __init__(self, directory: Path):
        self.directory = directory

    def __getitem__(self, rows):
        features = np.load(self.directory / "X_scaled.npy", mmap_mode="r", allow_pickle=False)
        labels = np.load(self.directory / "y.npy", mmap_mode="r", allow_pickle=False)
        try:
            # Fancy indexing makes independent batch buffers; release mapped pages between groups.
            return torch.from_numpy(features[rows]), torch.from_numpy(labels[rows].astype(np.int64))
        finally:
            features._mmap.close()
            labels._mmap.close()

    def batches(self, rows, config, rng=None):
        size = config.training.batch_size
        loader = DataLoader(self, sampler=row_groups(rows, size, rng), batch_size=None,
                            num_workers=config.training.num_workers,
                            generator=torch.Generator().manual_seed(config.experiment.seed))
        for features, labels in loader:
            for x, y in zip(features.split(size), labels.split(size)):
                yield x.to(config.training.device), y.to(config.training.device)


@dataclass
class TrainingData:
    directory: Path
    partition_dir: Path
    train: np.ndarray
    validation: np.ndarray
    clients: list[np.ndarray]
    manifest_hash: str

    @property
    def client_sizes(self):
        return [len(rows) for rows in self.clients]


def load_training_data(config: Config) -> TrainingData:
    directory = config.data.processed_dir / config.experiment.name
    partition_dir = config.experiment.runs_dir / f"{config.experiment.name}_partition"
    manifest = verify_prepared(directory)
    if config.data.subsample is not None or not saved_settings_match(manifest["processing_config"], _processing_config(config)):
        raise ArtifactError("Expected the configured full, raw-float32 deduplicated experiment")
    if tuple(manifest["class_labels"]) != CLASS_LABELS or not manifest["split_overlap"]["raw"]["disjoint"]:
        raise ArtifactError("Prepared class order or raw split integrity differs")
    digests = manifest["artifacts"]
    required = {"X_scaled.npy", "scaler.pkl", "label_map.json", "label_encoder.pkl", *FROZEN_PARTITION_INPUTS}
    if not required.issubset(digests):
        raise ArtifactError("Prepared manifest lacks required training artifacts")
    features = np.load(directory / "X_scaled.npy", mmap_mode="r", allow_pickle=False)
    try:
        if features.dtype != np.float32 or features.shape != (manifest["accepted_rows"], config.model.input_dim):
            raise ArtifactError("Scaled feature shape or dtype differs from the configured model")
    finally:
        features._mmap.close()
    labels = np.load(directory / "y.npy", allow_pickle=False)
    tags = np.load(directory / "split_membership.npy", allow_pickle=False)
    train = np.load(directory / "train_indices.npy", allow_pickle=False)
    validation = np.sort(np.load(directory / "validation_indices.npy", allow_pickle=False))
    if tags.shape != (manifest["accepted_rows"],) or labels.shape != tags.shape:
        raise ArtifactError("Frozen row counts differ")
    for split_id, indices in enumerate((train, validation)):
        if (indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices)
                or indices.min() < 0 or indices.max() >= len(tags)
                or not (tags[indices] == split_id).all() or np.count_nonzero(tags == split_id) != len(indices)):
            raise ArtifactError("Frozen training or validation indices differ from membership")
    if np.any(validation[1:] == validation[:-1]):
        raise ArtifactError("Duplicate validation row index")
    if manifest["scaler_fit"]["split"] != "train" or manifest["scaler_fit"]["rows"] != len(train):
        raise ArtifactError("Scaler provenance differs from the frozen training split")
    manifest_hash = _sha256(directory / "dataset_manifest.json")
    settings = {**config.to_dict()["partition"], "seed": config.experiment.seed}
    dependencies = {name: digests[name]["sha256"] for name in FROZEN_PARTITION_INPUTS}
    _, clients = read_partition(partition_dir, train, labels, settings, dependencies, manifest_hash)
    # read_partition proved that train is exactly the disjoint union of clients.
    train.sort()
    return TrainingData(directory, partition_dir, train, validation, clients, manifest_hash)


def row_groups(rows, batch_size, rng=None):
    """Shuffle blocks and then rows within each bounded pool, without replacement."""
    starts = np.arange(0, len(rows), batch_size)
    if rng is not None:
        # Keep the single short block in the last pool.
        rng.shuffle(starts[:-1] if len(rows) % batch_size else starts)
    blocks_per_pool = max(1, 16384 // batch_size)
    for i in range(0, len(starts), blocks_per_pool):
        group = np.concatenate([rows[s:s + batch_size] for s in starts[i:i + blocks_per_pool]])
        if rng is not None:
            rng.shuffle(group)
        yield group


def batches(data, rows, config, rng=None):
    return ScaledRows(data.directory).batches(rows, config, rng)


def train_epoch(model, optimizer, criterion, batch_iter):
    model.train()
    loss_sum = 0.0
    seen = 0
    steps = 0
    for features, labels in batch_iter:
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(features), labels)
        value = loss.item()
        if not math.isfinite(value):
            raise ValueError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        loss_sum += value * len(labels)
        seen += len(labels)
        steps += 1
    return {"loss": loss_sum / seen, "rows": seen, "batches": steps}


def classification_metrics(confusion):
    """Rows are true labels and columns are predictions, in fixed class order."""
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    correct = confusion.diagonal()
    per_class = {}
    for i, label in enumerate(CLASS_LABELS):
        per_class[label] = {
            "precision": float(correct[i] / predicted[i]) if predicted[i] else 0.0,
            "recall": float(correct[i] / support[i]) if support[i] else 0.0,
            "f1": float(2 * correct[i] / (predicted[i] + support[i])) if predicted[i] + support[i] else 0.0,
            "support": int(support[i]),
        }
    return {"accuracy": float(correct.sum() / support.sum()), "rows": int(support.sum()),
            "macro_f1": sum(row["f1"] for row in per_class.values()) / len(CLASS_LABELS),
            "per_class": per_class, "confusion_matrix": confusion.tolist(), "class_labels": list(CLASS_LABELS)}


@torch.inference_mode()
def validate_epoch(model, criterion, batch_iter):
    model.eval()
    classes = len(CLASS_LABELS)
    confusion = np.zeros((classes, classes), dtype=np.int64)
    loss_sum = 0.0
    for features, labels in batch_iter:
        logits = model(features)
        loss_sum += criterion(logits, labels).item() * len(labels)
        codes = (labels * classes + logits.argmax(dim=1)).cpu().numpy()
        confusion += np.bincount(codes, minlength=classes ** 2).reshape(classes, classes)
    if not math.isfinite(loss_sum):
        raise ValueError("Non-finite validation loss")
    return {"split": "validation", "loss": float(loss_sum / confusion.sum()), **classification_metrics(confusion)}


def runtime_estimates(config, client_sizes, train_seconds, validation_seconds):
    batch_size = config.training.batch_size
    central_batches = math.ceil(sum(client_sizes) / batch_size)
    local_batches = sum(math.ceil(n / batch_size) for n in client_sizes)
    local_pass = train_seconds * local_batches / central_batches
    return {
        "centralized_seconds": config.centralized.epochs * (train_seconds + validation_seconds),
        "federated_serial_local_training_seconds": config.federated.rounds * config.federated.local_epochs * local_pass,
        "federated_serial_with_global_validation_seconds": config.federated.rounds * (
            config.federated.local_epochs * local_pass + validation_seconds),
        "central_batches_per_epoch": central_batches, "client_batches_per_all_client_pass": local_batches,
        "assumptions": "Same device and per-batch time, all clients sequential, one global validation per round. "
                       "Excludes setup, checkpoint I/O, Flower startup/communication, aggregation and client evaluation.",
    }


def save_checkpoint(path, model, config, epoch, score):
    temp = path.with_suffix(".tmp")
    torch.save({"epoch": epoch, "model_config": config.to_dict()["model"], "state_dict": model.state_dict(),
                "validation_macro_f1": score}, temp)
    temp.replace(path)


def run_centralized(config: Config, *, benchmark=False) -> Path:
    started = time.perf_counter()
    monitor = PeakMemory()
    monitor.start()
    output = None
    try:
        data = load_training_data(config)
        mode = "benchmark" if benchmark else "baseline"
        config.experiment.runs_dir.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix=f"{config.experiment.name}_centralized_{mode}_", dir=config.experiment.runs_dir))
        (output / "resolved_config.yaml").write_text(yaml.safe_dump(config.to_dict(), sort_keys=False), encoding="utf-8")
        for name in ("dataset_manifest.json", "scaler.pkl", "label_encoder.pkl", "label_map.json"):
            shutil.copyfile(data.directory / name, output / name)
        shutil.copyfile(data.partition_dir / "partition_manifest.json", output / "partition_manifest.json")
        torch.manual_seed(config.experiment.seed)
        rng = np.random.default_rng(config.experiment.seed)
        model = build_model(config.model).to(config.training.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=config.training.learning_rate)
        criterion = nn.CrossEntropyLoss()
        epochs = 1 if benchmark else config.centralized.epochs
        history = []
        best_f1 = -1.0
        logging.info("Starting %s: %s training rows, %s validation rows, %s epoch(s)", mode, len(data.train), len(data.validation), epochs)
        for epoch in range(1, epochs + 1):
            tick = time.perf_counter()
            train = train_epoch(model, optimizer, criterion, batches(data, data.train, config, rng))
            val_start = time.perf_counter()
            metrics = validate_epoch(model, criterion, batches(data, data.validation, config))
            end = time.perf_counter()
            if train["rows"] != len(data.train) or metrics["rows"] != len(data.validation):
                raise ArtifactError("Epoch did not cover the frozen training and validation rows")
            history.append({"epoch": epoch, "train": train, "validation": metrics,
                            "train_seconds": val_start - tick, "validation_seconds": end - val_start, "epoch_seconds": end - tick})
            _write_json(output / "history.json", history)
            if metrics["macro_f1"] > best_f1:
                best_epoch, best_f1 = epoch, metrics["macro_f1"]
                save_checkpoint(output / "best_model.pt", model, config, epoch, best_f1)
                _write_json(output / "metrics.json", {"epoch": epoch, **metrics})
            logging.info("Epoch %d/%d  train loss %.5f  validation accuracy %.5f  macro F1 %.5f  %.2fs",
                         epoch, epochs, train["loss"], metrics["accuracy"], metrics["macro_f1"], end - tick)
        save_checkpoint(output / "final_model.pt", model, config, epoch, metrics["macro_f1"])
        monitor.stop()
        summary = {"status": "complete", "mode": mode, "epochs_completed": epochs, "best_epoch": best_epoch,
                   "selection": "highest validation macro F1, earliest epoch on ties", "test_evaluated": False,
                   "training_rows": len(data.train), "validation_rows": len(data.validation), "client_rows": data.client_sizes,
                   "dataset_manifest_sha256": data.manifest_hash, "partition_manifest_sha256": _sha256(output / "partition_manifest.json"),
                   "device": config.training.device, "torch_threads": torch.get_num_threads(), "torch_version": str(torch.__version__),
                   "peak_process_bytes": monitor.peak_bytes, "runtime_seconds": time.perf_counter() - started}
        if benchmark:
            summary["train_seconds"] = history[0]["train_seconds"]
            summary["validation_seconds"] = history[0]["validation_seconds"]
            summary["epoch_seconds"] = history[0]["epoch_seconds"]
            summary["runtime_estimates"] = runtime_estimates(config, data.client_sizes, history[0]["train_seconds"], history[0]["validation_seconds"])
        _write_json(output / "summary.json", summary)
        return output
    except Exception as error:
        if output is not None:
            _write_json(output / "failure.json", {"status": "failed", "error": str(error), "type": type(error).__name__})
        raise
    finally:
        if monitor.thread.is_alive():
            monitor.stop()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--benchmark", action="store_true", help="Time one full training and validation epoch")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        output = run_centralized(load_config(args.config), benchmark=args.benchmark)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        logging.error("Centralized training failed: %s", error)
        return 1
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    print(f"Validation epoch {metrics['epoch']}: accuracy={metrics['accuracy']:.6f} macro_F1={metrics['macro_f1']:.6f}")
    print("Class | Precision | Recall | F1 | Support")
    for label, scores in metrics["per_class"].items():
        print(f"{label} | {scores['precision']:.6f} | {scores['recall']:.6f} | {scores['f1']:.6f} | {scores['support']}")
    print(f"Peak process working set: {summary['peak_process_bytes'] / 2**20:.1f} MiB")
    if args.benchmark:
        estimate = summary["runtime_estimates"]
        print(f"Epoch: {summary['train_seconds']:.2f}s training + {summary['validation_seconds']:.2f}s validation")
        print(f"Projected compute time: centralized {estimate['centralized_seconds'] / 60:.2f} min; "
              f"serial federated with global validation {estimate['federated_serial_with_global_validation_seconds'] / 60:.2f} min")
    print(f"Artifacts: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
