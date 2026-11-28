"""Build a portable inference bundle from the frozen federated global checkpoint."""

import argparse
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import shap
import torch

from efids.config import DEFAULT_CONFIG_PATH, load_config, saved_settings_match
from efids.data.preprocess import PeakMemory, _sha256, _write_json
from efids.evaluation_manifest import DEFAULT_MANIFEST, check_hash, read_json
from efids.explain import compare_explainers, explain_prediction
from efids.inference import (BUNDLE_FILES, PREPROCESSING_FILES, load_bundle, load_global_model,
                             predict_and_explain)
from efids.plots import shap_importance


def training_samples(directory, dataset, config):
    settings = config.explanation
    for name in ("train_indices.npy", "split_membership.npy", "X_scaled.npy", "X_raw.npy"):
        check_hash(directory / name, dataset["artifacts"][name]["sha256"])
    train = np.load(directory / "train_indices.npy", mmap_mode="r")
    tags = np.load(directory / "split_membership.npy", mmap_mode="r")
    count = settings.background_size + settings.importance_sample_size
    if (train.ndim != 1 or train.dtype.kind not in "iu" or tags.shape != (dataset["accepted_rows"],)
            or len(train) != dataset["scaler_fit"]["rows"] or count > len(train)):
        raise ValueError("Expected enough frozen training rows for two disjoint samples")
    positions = np.random.default_rng(config.experiment.seed).choice(len(train), count, replace=False)
    indices = train[positions]
    if (indices.min() < 0 or indices.max() >= len(tags) or len(np.unique(indices)) != count
            or not (tags[indices] == 0).all()):
        raise ValueError("Invalid, repeated or non-training sample index")
    arrays = []
    for name in ("X_raw.npy", "X_scaled.npy"):
        matrix = np.load(directory / name, mmap_mode="r")
        if matrix.shape != (len(tags), config.model.input_dim) or matrix.dtype != np.float32:
            raise ValueError(f"Unexpected shape or dtype: {name}")
        rows = matrix[indices]
        if not np.isfinite(rows).all():
            raise ValueError(f"Non-finite training features: {name}")
        arrays.append(rows)
    raw, scaled = arrays
    return indices, raw, scaled


def write_explanations(directory, model, columns, selection, settings, seed, indices, scaled):
    n = settings.background_size
    background, rows = scaled[:n], scaled[n:]
    np.save(directory / "background_scaled.npy", background, allow_pickle=False)
    probes = rows[:3]
    trials = compare_explainers(model, background, probes, settings, seed)
    if not all(row["passed"] for row in trials["DeepExplainer"]["rows"]):
        raise ValueError("DeepExplainer failed the training probe comparison")

    totals = np.zeros(len(columns), dtype=np.float64)
    checks = []
    for index, row in zip(indices[n:], rows):
        result = explain_prediction(model, background, row, settings)
        totals += np.abs(result.values)
        checks.append({"row_index": int(index), "class_id": result.class_id, "logit": result.logit,
                       "base": result.base, "reconstructed_logit": result.reconstructed,
                       "absolute_error": result.error})
    means = totals / len(rows)
    importance = {"rows": len(rows), "round": selection["round"],
                  "features": [{"feature": columns[i], "mean_abs_shap": float(means[i])}
                               for i in np.argsort(-means, kind="stable")]}
    _write_json(directory / "shap_importance.json", importance)
    shap_importance(importance, settings.top_k, directory / "shap_importance.png")
    _write_json(directory / "verification.json", {
        "seed": seed, "split": "train", "background_indices": indices[:n].tolist(),
        "trial_indices": indices[n:n + len(probes)].tolist(), "trials": trials,
        "gradient_samples": 200, "kernel_coalition_budget": 256, "kernel_l1_reg": 0,
        "raw_to_scaled_exact_match": True, "importance_predictions": checks,
        "max_absolute_error": max(row["absolute_error"] for row in checks),
    })
    return checks[0]


def build_bundle(run_dir, config, output=None, frozen_path=DEFAULT_MANIFEST):
    run_dir = Path(run_dir).resolve()
    output = Path(output or config.web.bundle_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Bundle destination already exists: {output}")
    if output.is_relative_to(config.data.raw_dir) or output.is_relative_to(config.data.processed_dir):
        raise ValueError("Bundle destination is inside a dataset directory")
    frozen = read_json(frozen_path)
    run = frozen["runs"]["federated"]
    if run_dir.name != run["directory"] or config.experiment.name != frozen["experiment"]:
        raise ValueError("Expected the frozen federated training run")
    snapshot = run_dir / "resolved_config.yaml"
    check_hash(snapshot, run["config_sha256"])
    if not saved_settings_match(load_config(snapshot).to_dict(), config.to_dict()):
        raise ValueError("Experiment settings differ from frozen training")
    data_dir = config.data.processed_dir / config.experiment.name
    check_hash(data_dir / "dataset_manifest.json", frozen["dataset_manifest_sha256"])
    check_hash(run_dir / "dataset_manifest.json", frozen["dataset_manifest_sha256"])
    check_hash(run_dir / "partition_manifest.json", frozen["partition_manifest_sha256"])
    dataset = read_json(data_dir / "dataset_manifest.json")
    columns = dataset["feature_columns"]
    if (len(columns) != config.model.input_dim or len(set(columns)) != len(columns)
            or dataset["class_labels"] != frozen["class_labels"] or dataset["scaler_fit"]["split"] != "train"):
        raise ValueError("Unexpected frozen feature order, class labels or scaler split")

    settings = config.to_dict()
    checkpoint = run["models"]["federated_global"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".efids-build-") as scratch:
        # Publish only after the copied artifacts, explanations and loader all pass.
        stage = Path(scratch) / "bundle"
        stage.mkdir()
        shutil.copyfile(run_dir / checkpoint["file"], stage / "best_model.pt")
        check_hash(stage / "best_model.pt", checkpoint["sha256"])
        model = load_global_model(stage / "best_model.pt", settings["model"], run["selection"])
        for name in PREPROCESSING_FILES:
            shutil.copyfile(run_dir / name, stage / name)
            check_hash(stage / name, dataset["artifacts"][name]["sha256"])
        indices, raw, scaled = training_samples(data_dir, dataset, config)
        scaler = joblib.load(stage / "scaler.pkl")
        if not np.array_equal(scaler.transform(raw), scaled):
            raise ValueError("Saved scaler does not reproduce the sampled prepared inputs")
        first = write_explanations(stage, model, columns, run["selection"], config.explanation,
                                   config.experiment.seed, indices, scaled)
        manifest = {
            "format_version": 1, "run": run_dir.name, "selection": run["selection"],
            "evaluation_manifest_sha256": _sha256(frozen_path), "config_sha256": run["config_sha256"],
            "dataset_manifest_sha256": frozen["dataset_manifest_sha256"],
            "partition_manifest_sha256": frozen["partition_manifest_sha256"],
            "train_indices_sha256": dataset["artifacts"]["train_indices.npy"]["sha256"],
            "model": settings["model"], "feature_columns": columns, "class_labels": frozen["class_labels"],
            "explainer": "DeepExplainer", "output": "predicted_class_logit", "shap_version": shap.__version__,
            "explanation": settings["explanation"], "files": {name: _sha256(stage / name) for name in BUNDLE_FILES},
        }
        _write_json(stage / "manifest.json", manifest)
        (stage / "manifest.sha256").write_text(_sha256(stage / "manifest.json") + "\n", encoding="ascii")
        loaded = load_bundle(stage)
        prediction = predict_and_explain(raw[config.explanation.background_size], loaded)
        if prediction["class_id"] != first["class_id"] or prediction["logit"] != first["logit"]:
            raise ValueError("Bundle reload differs from the frozen prediction")
        stage.rename(output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--output-dir", type=Path, help="Fresh destination (default: web.bundle_dir)")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    monitor = PeakMemory()
    monitor.start()
    try:
        output = build_bundle(args.run_dir, load_config(args.config), args.output_dir)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"Bundle build failed: {exc}", file=sys.stderr)
        return 1
    finally:
        monitor.stop()
    print(f"Bundle: {output}\nManifest SHA-256: {_sha256(output / 'manifest.json')}\n"
          f"Peak process working set: {monitor.peak_bytes / 2**20:.1f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
