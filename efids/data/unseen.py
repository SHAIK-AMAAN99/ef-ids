"""Derive test rows with no identical scaled float32 input in global training."""

from __future__ import annotations

import argparse
import heapq
import itertools
import json
import logging
import time
from pathlib import Path

import numpy as np
import psutil

from efids.config import Config, ConfigError, DEFAULT_CONFIG_PATH, load_config
from efids.data.errors import ArtifactError, PreprocessingError
from efids.data.preprocess import CLASS_LABELS, PeakMemory, _sha256, _write_json, verify_prepared


SORT_ROWS = 65_536
COMPARISON = "exact scaled float32 model-input equality; signed zeros equal; labels ignored"
README_START = "<!-- UNSEEN_COUNTS_START -->"
README_END = "<!-- UNSEEN_COUNTS_END -->"


def _records(path: Path, dtype):
    with path.open("rb") as stream:
        while True:
            block = np.fromfile(stream, dtype=dtype, count=128)
            if not len(block):
                return
            for record in block:
                yield record["features"].tobytes(), int(record["row_id"])


def _merge(paths, dtype):
    readers = [_records(path, dtype) for path in paths]
    merged = heapq.merge(*readers)
    try:
        yield from merged
    finally:
        merged.close()
        for reader in readers:
            reader.close()


def _reduce_runs(paths, dtype, directory, fan_in=128):
    """Bound file descriptors and buffers even for datasets larger than this one."""
    generation = 0
    while len(paths) > fan_in:
        reduced = []
        for start in range(0, len(paths), fan_in):
            group = paths[start:start + fan_in]
            target = directory / f"merge-{generation}-{start}.bin"
            buffer = np.empty(4096, dtype=dtype)
            used = 0
            records = _merge(group, dtype)
            try:
                with target.open("wb") as stream:
                    for key, row_id in records:
                        buffer[used] = (np.void(key), row_id)
                        used += 1
                        if used == len(buffer):
                            buffer.tofile(stream)
                            used = 0
                    buffer[:used].tofile(stream)
            finally:
                records.close()
            for path in group:
                path.unlink()
            reduced.append(target)
        paths = reduced
        generation += 1
    return paths


def find_unseen_test_indices(feature_path: Path, tags: np.ndarray,
                             test_indices: np.ndarray, scratch: Path,
                             *, sort_rows=SORT_ROWS, logger=None) -> np.ndarray:
    """Compare complete feature bytes on disk; preserve frozen test ordering.

    Inputs are read only. Only files newly created inside ``scratch`` are
    removed. Test duplicates without a training match remain separate rows.
    """
    if sort_rows < 1:
        raise ArtifactError("sort_rows must be positive")
    if tags.ndim != 1 or not np.isin(tags, [0, 1, 2]).all():
        raise ArtifactError("Invalid frozen split membership")
    if test_indices.ndim != 1 or test_indices.dtype.kind not in "iu":
        raise ArtifactError("Test indices must be a one-dimensional integer array")
    if len(test_indices) and (test_indices.min() < 0 or test_indices.max() >= len(tags)):
        raise ArtifactError("Test index is outside the dataset")
    selected = np.zeros(len(tags), dtype=bool)
    selected[test_indices] = True
    if int(selected.sum()) != len(test_indices) or not np.array_equal(selected, tags == 2):
        raise ArtifactError("Test indices must match the frozen test membership exactly")
    del selected
    runs = []
    with feature_path.open("rb") as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ArtifactError(f"Unsupported NumPy array version: {version}")
        if len(shape) != 2 or shape[0] != len(tags) or fortran or dtype != np.float32:
            raise ArtifactError("Unseen comparison requires a C-order float32 feature matrix")
        record_dtype = np.dtype([("features", f"V{shape[1] * 4}"), ("row_id", "<i8")])
        offset = 0
        while True:
            flat = np.fromfile(stream, dtype=dtype, count=sort_rows * shape[1])
            if not len(flat):
                break
            if len(flat) % shape[1]:
                raise ArtifactError("Incomplete feature matrix")
            values = flat.reshape(-1, shape[1])
            if not np.isfinite(values).all():
                raise ArtifactError("Model inputs contain NaN or infinite values")
            # Normalize only this in-memory copy, never the saved feature file.
            values[values == 0] = 0.0
            records = np.empty(len(values), dtype=record_dtype)
            records["features"] = values.view(f"V{shape[1] * 4}").reshape(-1)
            records["row_id"] = np.arange(offset, offset + len(values), dtype=np.int64)
            records.sort(order=["features", "row_id"])
            path = scratch / f"features-{len(runs):04d}.bin"
            records.tofile(path)
            runs.append(path)
            offset += len(values)
            if logger and len(runs) % 16 == 0:
                logger.info("Unseen comparison: sorted %s/%s model inputs", offset, len(tags))
        if offset != len(tags):
            raise ArtifactError("Feature matrix and frozen membership sizes differ")
    del records, values, flat
    runs = _reduce_runs(runs, record_dtype, scratch)
    temporary = scratch / "unseen.indices.tmp"
    merged = _merge(runs, record_dtype)
    processed = 0
    next_notice = 1_000_000
    try:
        with temporary.open("w+b") as output:
            for _, group in itertools.groupby(merged, key=lambda record: record[0]):
                group_start = output.tell()
                has_train = False
                buffer = []
                for _, row_id in group:
                    split = int(tags[row_id])
                    if split == 0 and not has_train:
                        has_train = True
                        buffer.clear()
                        output.seek(group_start)
                        output.truncate()
                    elif split == 2 and not has_train:
                        buffer.append(row_id)
                        if len(buffer) == 4096:
                            np.asarray(buffer, dtype=np.int64).tofile(output)
                            buffer.clear()
                    processed += 1
                if not has_train:
                    np.asarray(buffer, dtype=np.int64).tofile(output)
                if logger and processed >= next_notice:
                    logger.info("Unseen comparison: checked %s/%s model inputs", processed, len(tags))
                    next_notice = processed + 1_000_000
    finally:
        merged.close()
        for path in runs:
            path.unlink()
    if processed != len(tags):
        raise ArtifactError("Unseen comparison did not visit every input")
    unseen_ids = np.fromfile(temporary, dtype=np.int64)
    temporary.unlink()
    unseen_mask = np.zeros(len(tags), dtype=bool)
    unseen_mask[unseen_ids] = True
    return np.asarray(test_indices[unseen_mask[test_indices]], dtype=np.int64)


def update_readme_counts(path: Path, report: dict) -> None:
    text = path.read_text(encoding="utf-8")
    if README_START not in text or README_END not in text:
        raise ArtifactError("README unseen-count markers are missing")
    lines = [README_START,
             f"Measured full test rows: **{report['rows']['full_test']:,}**; unseen model-input rows: **{report['rows']['unseen']:,}**.",
             "", "| Class | Full test | Unseen test |", "|---|---:|---:|"]
    for label in CLASS_LABELS:
        lines.append(f"| {label} | {report['per_class_counts']['full_test'][label]:,} | {report['per_class_counts']['unseen'][label]:,} |")
    lines += ["", "Generated from `unseen_test_manifest.json`; comparison uses scaled float32 inputs.", README_END]
    before, remaining = text.split(README_START, 1)
    _, after = remaining.split(README_END, 1)
    path.write_text(before + "\n".join(lines) + after, encoding="utf-8")


def run_unseen_analysis(config: Config, logger=None) -> dict:
    started = time.perf_counter()
    logger = logger or logging.getLogger("efids.unseen")
    processed = config.data.processed_dir / config.experiment.name
    output = config.experiment.runs_dir / f"{config.experiment.name}_unseen_test"
    monitor = PeakMemory()
    monitor.start()
    try:
        manifest = verify_prepared(processed)
        original_manifest_hash = _sha256(processed / "dataset_manifest.json")
        dependencies = {name: manifest["artifacts"][name]["sha256"] for name in
                        ("X_scaled.npy", "y.npy", "split_membership.npy", "test_indices.npy", "train_indices.npy")}
        report_path = output / "unseen_test_manifest.json"
        if output.exists():
            if not report_path.is_file():
                raise ArtifactError(f"Incomplete unseen analysis exists: {output}")
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if report["comparison"] != COMPARISON or report["input_sha256"] != dependencies:
                raise ArtifactError("Existing unseen analysis uses different inputs")
            if _sha256(output / "unseen_test_indices.npy") != report["index_sha256"]:
                raise ArtifactError("Unseen subset index checksum mismatch")
            logger.info("Reused verified unseen test subset")
            return {**report, "output_dir": str(output)}
        output.mkdir(parents=True)
        scratch = output / "_scratch"
        scratch.mkdir()
        handler = logging.FileHandler(output / "unseen.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        labels = np.load(processed / "y.npy", mmap_mode="r", allow_pickle=False)
        tags = np.load(processed / "split_membership.npy", mmap_mode="r", allow_pickle=False)
        test = np.load(processed / "test_indices.npy", mmap_mode="r", allow_pickle=False)
        try:
            unseen = find_unseen_test_indices(processed / "X_scaled.npy", tags, test, scratch, logger=logger)
            full_counts = np.bincount(labels[test], minlength=len(CLASS_LABELS))
            unseen_counts = np.bincount(labels[unseen], minlength=len(CLASS_LABELS))
            np.save(output / "unseen_test_indices.npy", unseen, allow_pickle=False)
            scratch.rmdir()
            # Verify all old artifacts and the original manifest after the read-only analysis.
            verify_prepared(processed)
            if _sha256(processed / "dataset_manifest.json") != original_manifest_hash:
                raise ArtifactError("The prepared manifest changed during unseen analysis")
            monitor.stop()
            report = {"format_version": 1, "comparison": COMPARISON,
                      "training_scope": "union of the frozen global training indices; ignores validation matches",
                      "input_sha256": dependencies, "prepared_manifest_sha256": original_manifest_hash,
                      "saved_data_unchanged": True,
                      "rows": {"full_test": len(test), "unseen": len(unseen), "seen": len(test) - len(unseen)},
                      "per_class_counts": {
                          name: {label: int(values[i]) for i, label in enumerate(CLASS_LABELS)}
                          for name, values in (("full_test", full_counts), ("unseen", unseen_counts), ("seen", full_counts - unseen_counts))},
                      "index_sha256": _sha256(output / "unseen_test_indices.npy"),
                      "index_order": "original frozen test order", "output_dir": str(output),
                      "resources": {"runtime_seconds": time.perf_counter() - started, "peak_memory_bytes": monitor.peak_bytes,
                                    "ram_total_bytes": psutil.virtual_memory().total},
                      "evaluation_requirement": "Step 7: report all metrics on full test and this unseen subset; retain all training rows"}
            _write_json(report_path, report)
            return report
        except Exception as exc:
            _write_json(output / "failure.json", {"error_type": type(exc).__name__, "message": str(exc)})
            raise
        finally:
            for array in (labels, tags, test):
                array._mmap.close()
            logger.removeHandler(handler)
            handler.close()
    finally:
        if monitor.thread.is_alive():
            monitor.stop()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Count test inputs absent from frozen global training")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--update-readme", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        config = load_config(args.config)
        report = run_unseen_analysis(config)
        if args.update_readme:
            update_readme_counts(config.project_root / "README.md", report)
    except (ConfigError, PreprocessingError, OSError, ValueError, KeyError):
        logging.exception("Unseen subset analysis failed")
        return 1
    print(f"Full test={report['rows']['full_test']} unseen={report['rows']['unseen']} seen={report['rows']['seen']}")
    print("Class | Full test | Unseen test")
    for label in CLASS_LABELS:
        print(f"{label} | {report['per_class_counts']['full_test'][label]} | {report['per_class_counts']['unseen'][label]}")
    print(f"Runtime={report['resources']['runtime_seconds']:.3f}s peak_memory={report['resources']['peak_memory_bytes']} bytes")
    print(f"Report: {report['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
