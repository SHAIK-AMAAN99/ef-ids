"""Score one frozen training run on the two prepared global test cohorts."""

import argparse
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from efids.config import load_config, saved_settings_match
from efids.data.preprocess import CLASS_LABELS, _sha256, _write_json
from efids.evaluation_manifest import DEFAULT_MANIFEST, INDEX_FILES, check_hash, read_json
from efids.metrics import classification_report
from efids.models import build_model


def cohort_mask(full, filtered, membership):
    """Index arrays contain global row offsets. Preserve the original full-test order."""
    for indices in (full, filtered):
        if (indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices)
                or indices.max() >= len(membership) or indices.min() < 0
                or len(np.unique(indices)) != len(indices)):
            raise ValueError("Invalid or duplicate cohort row offset")
    if not (membership[full] == 2).all() or len(full) != np.count_nonzero(membership == 2):
        raise ValueError("Full test indices differ from frozen test membership")
    keep = np.isin(full, filtered)
    if not np.array_equal(full[keep], filtered):
        raise ValueError("Filtered cohort must be an ordered subset of full test")
    return keep


def load_inputs(directory, manifest, input_dim):
    check_hash(directory / "dataset_manifest.json", manifest["dataset_manifest_sha256"])
    data = read_json(directory / "dataset_manifest.json")
    for name in ("X_scaled.npy", "y.npy", "split_membership.npy", "scaler.pkl", "label_map.json", "label_encoder.pkl"):
        check_hash(directory / name, data["artifacts"][name]["sha256"])
    labels = np.load(directory / "y.npy", allow_pickle=False)
    membership = np.load(directory / "split_membership.npy", allow_pickle=False)
    features = directory / "X_scaled.npy"
    header = np.load(features, mmap_mode="r", allow_pickle=False)
    if (labels.shape != (data["accepted_rows"],) or labels.dtype.kind not in "iu" or membership.shape != labels.shape
            or header.shape != (len(labels), input_dim) or header.dtype != np.float32
            or data["class_labels"] != manifest["class_labels"] or data["scaler_fit"]["split"] != "train"):
        raise ValueError("Prepared feature, label or scaler metadata differs")
    del header
    indices = {}
    for cohort, name in INDEX_FILES.items():
        frozen = manifest["cohorts"][cohort]
        if frozen["file"] != name or frozen["sha256"] != data["artifacts"][name]["sha256"]:
            raise ValueError(f"Frozen cohort does not match the prepared manifest: {cohort}")
        path = directory / name
        check_hash(path, frozen["sha256"])
        indices[cohort] = np.load(path, allow_pickle=False)
    full = indices["full_test"]
    keep = cohort_mask(full, indices["filtered_test"], membership)
    for cohort, rows in indices.items():
        frozen = manifest["cohorts"][cohort]
        truth = labels[rows]
        if (truth.min() < 0 or truth.max() >= len(CLASS_LABELS) or len(rows) != frozen["rows"]
                or np.bincount(truth.astype(np.int64), minlength=len(CLASS_LABELS)).tolist() != frozen["support"]):
            raise ValueError(f"Label supports differ from the frozen cohort: {cohort}")
    return features, full, labels[full].astype(np.int64), keep


@torch.inference_mode()
def score(model, features, rows, truth, keep, batch_size):
    model.eval()
    n = len(CLASS_LABELS)
    matrices = {cohort: np.zeros((n, n), dtype=np.int64) for cohort in INDEX_FILES}
    # Close the mapping after each bounded gather so resident pages do not grow with the dataset.
    pool = batch_size * max(1, 8192 // batch_size)
    for start in range(0, len(rows), pool):
        mapping = np.load(features, mmap_mode="r", allow_pickle=False)
        values = torch.from_numpy(mapping[rows[start:start + pool]])
        del mapping
        for offset in range(0, len(values), batch_size):
            logits = model(values[offset:offset + batch_size])
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite checkpoint predictions")
            span = slice(start + offset, start + offset + len(logits))
            codes = truth[span] * n + logits.argmax(1).cpu().numpy()
            matrices["full_test"] += np.bincount(codes, minlength=n*n).reshape(n, n)
            matrices["filtered_test"] += np.bincount(codes[keep[span]], minlength=n*n).reshape(n, n)
    return {key: classification_report(matrix, CLASS_LABELS) for key, matrix in matrices.items()}


def load_models(directory, run, config):
    models = {}
    unit = "epoch" if "epoch" in run["selection"] else "round"
    for name, spec in run["models"].items():
        path = directory / spec["file"]
        check_hash(path, spec["sha256"])
        ck = torch.load(path, weights_only=True, map_location="cpu")
        if ck[unit] != run["selection"][unit] or ck["model_config"] != config.to_dict()["model"]:
            raise ValueError(f"Checkpoint metadata differs: {path}")
        if name.startswith("client_") and name != f"client_{ck['client_id']}":
            raise ValueError(f"Client ID differs: {path}")
        model = build_model(config.model)
        model.load_state_dict(ck["state_dict"], strict=True)
        models[name] = model
    return models


def attempt_directory(parent, role, rerun_of, reason, manifest_hash):
    if rerun_of is None:
        if reason is not None:
            raise ValueError("--reason requires --rerun-of")
        output = parent / role
        if output.exists():
            raise ValueError(f"Attempt already exists at {output}. For a rerun supply --rerun-of and --reason.")
        output.mkdir(parents=True, exist_ok=False)
        return output
    if not reason or not reason.strip():
        raise ValueError("A rerun requires a nonempty --reason")
    previous = read_json(rerun_of / "attempt.json")
    if previous["manifest_sha256"] != manifest_hash or previous["role"] != role:
        raise ValueError("Original attempt used a different manifest or run")
    return Path(tempfile.mkdtemp(prefix=f"{role}_rerun_", dir=parent))


def evaluate(run_dir, manifest_path=DEFAULT_MANIFEST, config_path=None, *, rerun_of=None, reason=None):
    run_dir = Path(run_dir).resolve()
    manifest = read_json(manifest_path)
    if manifest["format_version"] != 1 or manifest["class_labels"] != list(CLASS_LABELS):
        raise ValueError("Unsupported evaluation manifest or class order")
    matches = [role for role, run in manifest["runs"].items() if run["directory"] == run_dir.name]
    if len(matches) != 1:
        raise ValueError(f"Run is not in the frozen evaluation manifest: {run_dir}")
    role = matches[0]
    run = manifest["runs"][role]
    snapshot = run_dir / "resolved_config.yaml"
    check_hash(snapshot, run["config_sha256"])
    saved = load_config(snapshot)
    config = saved if config_path is None else load_config(config_path)
    if manifest["experiment"] != config.experiment.name or not saved_settings_match(saved.to_dict(), config.to_dict()):
        raise ValueError("Experiment settings differ from the training run")
    check_hash(run_dir / "dataset_manifest.json", manifest["dataset_manifest_sha256"])
    check_hash(run_dir / "partition_manifest.json", manifest["partition_manifest_sha256"])
    check_hash(run_dir / "history.json", run["history_sha256"])
    models = load_models(run_dir, run, config)
    unit = "epoch" if role == "centralized" else "round"
    history = [{unit: row[unit], **{key: row["validation"][key] for key in ("accuracy", "macro_f1", "loss")}}
               for row in read_json(run_dir / "history.json")]
    manifest_hash = _sha256(manifest_path)
    parent = config.experiment.runs_dir / f"{config.experiment.name}_step7_evaluation"
    output = attempt_directory(parent, role, rerun_of, reason, manifest_hash)
    package = Path(__file__).resolve().parent
    try:
        git_revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=package,
                                               stderr=subprocess.DEVNULL, text=True).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        git_revision = None
    attempt = {"role": role, "run": run_dir.name, "manifest_sha256": manifest_hash,
               "started_utc": datetime.now(timezone.utc).isoformat(), "git_revision": git_revision,
               "source_sha256": {name: _sha256(package / name) for name in
                                 ("evaluate.py", "metrics.py", "models.py", "evaluation_manifest.py", "plots.py")},
               "rerun_of": str(rerun_of.resolve()) if rerun_of is not None else None, "reason": reason}
    _write_json(output / "attempt.json", {**attempt, "status": "started"})
    try:
        prepared = config.data.processed_dir / config.experiment.name
        features, rows, truth, keep = load_inputs(prepared, manifest, config.model.input_dim)
        reports = {}
        for name, model in models.items():
            reports[name] = {"checkpoint_sha256": run["models"][name]["sha256"],
                             "cohorts": score(model, features, rows, truth, keep, config.training.batch_size)}
        report = {"format_version": 1, "role": role, "manifest_sha256": manifest_hash,
                  "selection": run["selection"], "class_labels": manifest["class_labels"],
                  "cohorts": manifest["cohorts"], "models": reports, "validation_history": history}
        _write_json(output / "metrics.json", report)
        attempt["metrics_sha256"] = _sha256(output / "metrics.json")
        _write_json(output / "attempt.json", {**attempt, "status": "scored"})
        from efids.plots import render
        render([output], output / "plots", manifest_path)
        _write_json(output / "attempt.json", {**attempt, "status": "complete"})
    except Exception as exc:
        _write_json(output / "attempt.json", {**attempt, "status": "failed", "error": str(exc)})
        raise
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--config", type=Path, help="Current artifact locations after a move. Defaults to the saved run config.")
    parser.add_argument("--rerun-of", type=Path)
    parser.add_argument("--reason")
    args = parser.parse_args(argv)
    try:
        output = evaluate(args.run_dir, args.manifest, args.config, rerun_of=args.rerun_of, reason=args.reason)
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1
    print(f"Full and filtered test results: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
