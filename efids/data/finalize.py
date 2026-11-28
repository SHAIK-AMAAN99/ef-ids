"""Verify and finalize an interrupted experiment without changing frozen arrays."""

from __future__ import annotations

import json
import logging
import math
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import psutil
import yaml
from sklearn.preprocessing import StandardScaler

from efids.config import Config, saved_settings_match
from efids.data.deduplicate import audit_split_overlap, audit_test_input_overlap, save_test_input_matches, scaled_overlap_warnings
from efids.data.errors import ArtifactError, GlobalSplitError, ResourceError
from efids.data.preprocess import (
    CLASS_LABELS, ESTIMATED_PEAK_BYTES, MAX_PARSE_ROWS, PeakMemory, PreprocessResult,
    REJECTION_REASONS, SPLIT_NAMES, _processing_config, _sha256, _write_json,
    fixed_label_encoder, inspect_sources, verify_prepared,
)


FROZEN_ARRAYS = (
    "X_raw.npy", "X_scaled.npy", "y.npy", "train_indices.npy", "validation_indices.npy",
    "test_indices.npy", "split_membership.npy", "source_file_ids.npy",
    "source_row_numbers.npy", "retained_source_indices.npy",
)


def saved_feature_chunks(path, chunk_size):
    header = np.load(path, mmap_mode="r", allow_pickle=False)
    shape, offset, dtype, c_order = header.shape, header.offset, header.dtype, header.flags.c_contiguous
    header._mmap.close()
    if len(shape) != 2 or dtype != np.float32 or not c_order:
        raise ArtifactError(f"Expected C-order float32 saved features: {path}")
    with path.open("rb") as stream:
        stream.seek(offset)
        for start in range(0, shape[0], chunk_size):
            rows = min(chunk_size, shape[0] - start)
            values = np.fromfile(stream, dtype=np.float32, count=rows * shape[1])
            if values.size != rows * shape[1]:
                raise ArtifactError(f"Incomplete saved features: {path}")
            yield start, values.reshape(rows, shape[1])


def _verify_frozen_splits(processed, labels, tags, config):
    if labels.ndim != 1 or labels.dtype != np.uint8 or not np.isin(labels, np.arange(len(CLASS_LABELS))).all():
        raise ArtifactError("Saved labels have an invalid shape, type or class")
    if tags.shape != labels.shape or tags.dtype != np.uint8 or not np.isin(tags, [0, 1, 2]).all():
        raise ArtifactError("Saved split membership is invalid")
    visits = np.zeros(len(labels), dtype=np.uint8)
    per_class, sizes = {}, {}
    test_order = None
    for split_id, name in enumerate(SPLIT_NAMES):
        indices = np.load(processed / f"{name}_indices.npy", allow_pickle=False)
        if (indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices)
                or indices.min() < 0 or indices.max() >= len(labels)):
            raise ArtifactError(f"Invalid frozen {name} indices")
        if len(np.unique(indices)) != len(indices) or not (tags[indices] == split_id).all():
            raise ArtifactError(f"Frozen {name} indices differ from split membership")
        visits[indices] += 1
        sizes[name] = len(indices)
        per_class[name] = {label: int(n) for label, n in zip(CLASS_LABELS, np.bincount(labels[indices], minlength=len(CLASS_LABELS)))}
        if not all(per_class[name].values()):
            raise GlobalSplitError(f"Frozen {name} lacks a class")
        if name == "test":
            test_order = indices
    expected = {"train": math.floor(len(labels) * config.split.train),
                "validation": math.floor(len(labels) * config.split.validation)}
    expected["test"] = len(labels) - sum(expected.values())
    if not (visits == 1).all() or sizes != expected:
        raise ArtifactError("Frozen split coverage or configured ratios differ")
    return sizes, per_class, test_order


def _verify_scaler(processed, tags, saved_scaler, chunk_size):
    fitted = StandardScaler()
    for start, values in saved_feature_chunks(processed / "X_raw.npy", chunk_size):
        selected = values[tags[start:start + len(values)] == 0]
        if len(selected):
            fitted.partial_fit(selected)
    saved = joblib.load(saved_scaler)
    if not isinstance(saved, StandardScaler):
        raise ArtifactError("Saved scaler is not StandardScaler")
    for attribute in ("mean_", "var_", "scale_", "n_samples_seen_", "n_features_in_", "with_mean", "with_std"):
        if not np.array_equal(getattr(saved, attribute, None), getattr(fitted, attribute, None)):
            raise ArtifactError(f"Saved scaler differs from training-only fit: {attribute}")
    scaled_header = np.load(processed / "X_scaled.npy", mmap_mode="r", allow_pickle=False)
    offset = scaled_header.offset
    shape = scaled_header.shape
    valid = scaled_header.dtype == np.float32 and scaled_header.flags.c_contiguous
    scaled_header._mmap.close()
    raw_header = np.load(processed / "X_raw.npy", mmap_mode="r", allow_pickle=False)
    raw_shape = raw_header.shape
    raw_header._mmap.close()
    if not valid or shape != raw_shape or shape != (len(tags), 115):
        raise ArtifactError("Saved feature shapes or types differ")
    with (processed / "X_scaled.npy").open("rb") as stream:
        stream.seek(offset)
        for _, values in saved_feature_chunks(processed / "X_raw.npy", chunk_size):
            actual = np.fromfile(stream, dtype=np.float32, count=values.size).reshape(values.shape)
            if not np.array_equal(saved.transform(values, copy=False), actual):
                raise ArtifactError("Saved scaler does not reproduce the frozen scaled inputs")
    return saved


def finalize_saved(config: Config, verification_report, saved_scaler, logger=None):
    """Refuse unverifiable caches; never fall back to parsing or resplitting."""
    started = time.perf_counter()
    logger = logger or logging.getLogger("efids.finalize")
    processed = config.data.processed_dir / config.experiment.name
    run = config.experiment.runs_dir / f"{config.experiment.name}_preprocess"
    proof_path, scaler_path = Path(verification_report).resolve(), Path(saved_scaler).resolve()
    if (processed / "dataset_manifest.json").exists():
        candidate = json.loads((processed / "dataset_manifest.json").read_text(encoding="utf-8"))
        if candidate.get("status") == "complete":
            verified = verify_prepared(processed)
            if not saved_settings_match(verified["processing_config"], _processing_config(config)):
                raise ArtifactError("Completed cache uses different processing settings")
            return PreprocessResult(processed, run, verified, True)
    proof = json.loads(proof_path.read_text(encoding="utf-8"))
    saved_config = yaml.safe_load((run / "resolved_config.yaml").read_text(encoding="utf-8"))
    if not saved_settings_match(saved_config, config.to_dict()):
        raise ArtifactError("Saved resolved config differs; no arrays or splits were regenerated")
    expected = proof.get("prepared_artifact_sha256", {})
    if set(expected) != set(FROZEN_ARRAYS):
        raise ArtifactError("Recovery report lacks the exact frozen-array checksum set")
    for name in FROZEN_ARRAYS:
        if _sha256(processed / name) != expected[name]:
            raise ArtifactError(f"Saved array checksum differs from recovery proof: {name}")
    memory = psutil.virtual_memory()
    if memory.available < ESTIMATED_PEAK_BYTES + 64 * 1024**2:
        raise ResourceError("Insufficient memory for bounded verification; no rerun or sampling performed")
    monitor = PeakMemory()
    monitor.start()
    handler = logging.FileHandler(run / "finalize.log", encoding="utf-8")
    logger.addHandler(handler)
    arrays = []
    scratch = run / "finalize_scratch"
    try:
        sources, columns = inspect_sources(config.data.raw_dir, config.data.expected_features)
        files = proof["files"]
        if len(files) != len(sources):
            raise ArtifactError("Source count differs from recovery proof")
        for source, record in zip(sources, files):
            if (source.file_id, source.relative_path, source.label_id, source.size_bytes, source.mtime_ns) != (record["file_id"], record["path"], record["class_id"], record["size_bytes"], record["mtime_ns"]):
                raise ArtifactError(f"Source metadata changed: {source.path}")
            if _sha256(source.path) != record["sha256"]:
                raise ArtifactError(f"Source hash changed: {source.path}")
        logger.info("Verified all %s source hashes and all frozen array hashes", len(sources))
        labels, tags, retained, file_ids, row_numbers = [np.load(processed / name, mmap_mode="r", allow_pickle=False) for name in
                ("y.npy", "split_membership.npy", "retained_source_indices.npy", "source_file_ids.npy", "source_row_numbers.npy")]
        arrays.extend((labels, tags, retained, file_ids, row_numbers))
        sizes, per_class, test_order = _verify_frozen_splits(processed, labels, tags, config)
        if per_class != proof["per_split_class_counts"] or len(labels) != proof["retained_rows"]:
            raise ArtifactError("Frozen class counts differ from recovery proof")
        accepted_counts = np.array([f["accepted_rows"] for f in files], dtype=np.int64)
        if (retained.shape != labels.shape or retained.dtype.kind not in "iu" or not len(retained)
                or retained.min() < 0 or retained.max() >= int(accepted_counts.sum()) or not (retained[1:] > retained[:-1]).all()):
            raise ArtifactError("Retained source indices are invalid")
        expected_files = np.searchsorted(np.cumsum(accepted_counts), retained, side="right")
        if file_ids.shape != labels.shape or file_ids.dtype.kind not in "iu" or not np.array_equal(file_ids, expected_files):
            raise ArtifactError("Source file IDs differ from retained source order")
        if not np.array_equal(labels, np.array([s.label_id for s in sources])[file_ids]):
            raise ArtifactError("Saved labels differ from source files")
        upper = np.array([f["input_rows"] for f in files], dtype=np.uint64)[file_ids]
        if (row_numbers.shape != labels.shape or row_numbers.dtype.kind not in "iu" or (row_numbers < 1).any() or (row_numbers > upper).any()
                or ((file_ids[1:] == file_ids[:-1]) & (row_numbers[1:] <= row_numbers[:-1])).any()):
            raise ArtifactError("Saved source record numbers are invalid")
        kept_counts = np.bincount(file_ids, minlength=len(files))
        if kept_counts.tolist() != [f["retained_rows"] for f in files]:
            raise ArtifactError("Per-file retained counts differ from recovery proof")
        chunk_size = min(config.data.chunk_size, MAX_PARSE_ROWS)
        scaler = _verify_scaler(processed, tags, scaler_path, chunk_size)
        logger.info("Verified scaler training-only fit and exact reproduction of every saved scaled input")
        scratch.mkdir()
        raw_overlap = audit_split_overlap(processed / "X_raw.npy", tags, scratch, chunk_size, logger)
        if not raw_overlap["disjoint"]:
            raise GlobalSplitError("Raw float32 inputs overlap across splits; frozen arrays were not changed")
        scaled_overlap, matches = audit_test_input_overlap(processed / "X_scaled.npy", tags, test_order, scratch, chunk_size, logger)
        overlap = {"raw": raw_overlap, "scaled": scaled_overlap}
        for kind in overlap:
            for field in ("audited_rows", "unique_vectors", "cross_split_vectors", "cross_split_rows", "pairs"):
                if overlap[kind][field] != proof["split_overlap"][kind][field]:
                    raise ArtifactError(f"{kind} equality audit differs from recovery proof: {field}")
        groups, assigned = [], set()
        raw = np.load(processed / "X_raw.npy", mmap_mode="r", allow_pickle=False)
        try:
            for item in proof["conflict_groups"]:
                indices = item.get("indices", item.get("row_indices"))
                if (not indices or len(set(indices)) != len(indices) or assigned.intersection(indices)
                        or min(indices) < 0 or max(indices) >= len(labels)
                        or len(set(labels[indices].tolist())) != len(indices)
                        or not (tags[indices] == tags[indices[0]]).all()
                        or not (raw[indices] == raw[indices[0]]).all()):
                    raise ArtifactError("Conflicting-label vector groups differ from frozen arrays")
                assigned.update(indices)
                groups.append({"row_indices": indices, "labels": labels[indices].tolist(), "split": SPLIT_NAMES[int(tags[indices[0]])]})
        finally:
            raw._mmap.close()
        if len(labels) - raw_overlap["unique_vectors"] != sum(len(g["row_indices"]) - 1 for g in groups):
            raise ArtifactError("Raw duplicate groups are not accounted for by conflicting labels")
        test_input_overlap = save_test_input_matches(processed, matches, labels, CLASS_LABELS)
        destination = processed / "scaler.pkl"
        if destination.exists() and _sha256(destination) != _sha256(scaler_path):
            raise ArtifactError("Existing scaler artifact differs from the verified saved scaler")
        if not destination.exists():
            shutil.copyfile(scaler_path, destination)
        encoder_path = processed / "label_encoder.pkl"
        if encoder_path.exists():
            if not np.array_equal(joblib.load(encoder_path).classes_, CLASS_LABELS):
                raise ArtifactError("Existing label encoder differs from fixed class order")
        else:
            joblib.dump(fixed_label_encoder(), encoder_path)
        label_map = {"classes": [{"id": i, "label": label} for i, label in enumerate(CLASS_LABELS)]}
        label_path = processed / "label_map.json"
        if label_path.exists() and json.loads(label_path.read_text()) != label_map:
            raise ArtifactError("Existing label map differs")
        if not label_path.exists():
            _write_json(label_path, label_map)
        for name in ("scaler.pkl", "label_encoder.pkl", "label_map.json"):
            if (run / name).exists():
                if _sha256(processed / name) != _sha256(run / name):
                    raise ArtifactError(f"Existing run artifact differs: {name}")
            else:
                shutil.copyfile(processed / name, run / name)
        for name in FROZEN_ARRAYS:
            if _sha256(processed / name) != expected[name]:
                raise ArtifactError(f"Frozen array changed during finalization: {name}")
        artifacts = {p.name: {"size_bytes": p.stat().st_size, "sha256": _sha256(p)} for p in processed.iterdir() if p.is_file() and p.name != "dataset_manifest.json"}
        warnings = scaled_overlap_warnings(scaled_overlap)
        for warning in warnings:
            logger.warning("%s: retained %s cross-split scaled vectors", warning["code"], warning["cross_split_vectors"])
        monitor.stop()
        class_counts = np.bincount(labels, minlength=len(CLASS_LABELS))
        original_counts = np.zeros(len(CLASS_LABELS), dtype=np.int64)
        for record in files:
            original_counts[record["class_id"]] += record["accepted_rows"]
        manifest = {
            "format_version": 3, "status": "complete", "raw_dir": str(config.data.raw_dir), "processed_dir": str(processed), "run_dir": str(run),
            "processing_config": _processing_config(config), "source_file_count": len(sources), "feature_count": len(columns), "feature_columns": columns,
            "class_labels": list(CLASS_LABELS), "files": files, "input_rows": sum(f["input_rows"] for f in files),
            "cleaning_accepted_rows": int(accepted_counts.sum()), "accepted_rows": len(labels),
            "duplicate_rows_removed": int(accepted_counts.sum()) - len(labels), "rejected_rows": sum(f["rejected_rows"] for f in files),
            "rejected_by_reason": {r: sum(f["rejected_by_reason"][r] for f in files) for r in REJECTION_REASONS},
            "per_class_counts": {label: int(n) for label, n in zip(CLASS_LABELS, class_counts)},
            "split": {"seed": config.experiment.seed, "algorithm": "existing seeded stratified split verified and preserved; no regeneration",
                      "frozen_before_scaler_fit": True, "counts": sizes, "per_class_counts": per_class},
            "cleaning": {"imputation": "none; incomplete records rejected", "reason_priority": list(REJECTION_REASONS), "duplicates_removed": True},
            "duplicates": {"comparison": "raw float32 before scaling; signed zeros equal; per (vector,label) across devices",
                           "input_rows": int(accepted_counts.sum()), "unique_feature_rows": raw_overlap["unique_vectors"], "unique_labeled_rows": len(labels),
                           "removed_rows": int(accepted_counts.sum()) - len(labels), "per_class_input_rows": original_counts.tolist(), "per_class_retained_rows": class_counts.tolist(),
                           "cross_label_feature_groups": len(groups), "cross_label_retained_rows": sum(len(g["row_indices"]) for g in groups), "conflict_groups": groups},
            "split_overlap": overlap, "warnings": warnings, "test_input_overlap": test_input_overlap,
            "evaluation_protocol": test_input_overlap["evaluation_protocol"],
            "scaler_fit": {"method": "StandardScaler.partial_fit", "split": "train", "rows": int(scaler.n_samples_seen_), "input_dtype": "float32", "verified_saved_outputs": True},
            "finalization": {"verification_report": str(proof_path), "verification_report_sha256": _sha256(proof_path),
                             "frozen_array_sha256": expected, "arrays_and_splits_unchanged": True,
                             "historical_failed_attempt": proof.get("failure"), "historical_observed_peak": proof.get("original_run_observed_peak")},
            "resources": {"stage": "saved-array finalization only", "ram_total_bytes": memory.total, "ram_available_bytes_at_start": memory.available,
                          "estimated_peak_bytes": ESTIMATED_PEAK_BYTES, "effective_chunk_rows": chunk_size, "peak_memory_bytes": monitor.peak_bytes,
                          "peak_method": "max Windows peak working set and 50ms sampled RSS", "runtime_seconds": time.perf_counter() - started},
            "artifacts": artifacts,
        }
        _write_json(processed / "dataset_manifest.json", manifest)
        _write_json(run / "dataset_manifest.json", manifest)
        _write_json(run / "finalized_split_overlap.json", overlap)
        _write_json(run / "test_input_overlap.json", test_input_overlap)
        _write_json(run / "finalize_summary.json", {k: manifest[k] for k in ("status", "accepted_rows", "split", "warnings", "test_input_overlap", "resources", "finalization")})
        return PreprocessResult(processed, run, manifest)
    except Exception as exc:
        if monitor.thread.is_alive():
            monitor.stop()
        _write_json(run / "finalize_failure.json", {"error_type": type(exc).__name__, "message": str(exc), "runtime_seconds": time.perf_counter() - started, "peak_memory_bytes": monitor.peak_bytes})
        raise
    finally:
        for array in arrays:
            array._mmap.close()
        if monitor.thread.is_alive():
            monitor.stop()
        if scratch.exists() and not any(scratch.iterdir()):
            scratch.rmdir()
        logger.removeHandler(handler)
        handler.close()
