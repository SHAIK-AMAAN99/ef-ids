"""Verify the frozen N-BaIoT experiment without training or running model inference."""

import argparse
import json
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from efids.config import load_config, saved_settings_match
from efids.data.finalize import _verify_frozen_splits, _verify_scaler
from efids.data.partition import FROZEN_PARTITION_INPUTS, read_partition
from efids.data.preprocess import MAX_PARSE_ROWS, _processing_config, _sha256, inspect_sources, verify_prepared
from efids.evaluate import cohort_mask
from efids.evaluation_manifest import DEFAULT_MANIFEST, check_hash, freeze, read_json
from efids.train_centralized import classification_metrics
from efids.web import BUNDLE_DIGEST, create_app
from efids.web.routes import saved_metrics


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(config, manifest, record):
    runs = config.experiment.runs_dir
    data = config.data.processed_dir / config.experiment.name
    check_hash(data / "dataset_manifest.json", manifest["dataset_manifest_sha256"])
    dataset = read_json(data / "dataset_manifest.json")
    require(saved_settings_match(dataset["processing_config"], _processing_config(config)),
            "Saved processing settings differ")
    sources, columns = inspect_sources(config.data.raw_dir, config.data.expected_features)
    require(columns == dataset["feature_columns"] and len(sources) == dataset["source_file_count"],
            "Source count or feature order differs")
    for source, entry in zip(sources, dataset["files"], strict=True):
        expected = (entry["file_id"], entry["path"], entry["class_id"], entry["size_bytes"])
        require((source.file_id, source.relative_path, source.label_id, source.size_bytes) == expected,
                f"Source identity differs: {source.path}")
        check_hash(source.path, entry["sha256"])
    record("Raw CSV layout, headers, sizes and SHA-256", {"sources": len(sources), "features": len(columns)})

    verify_prepared(data)
    proof = runs / (config.experiment.name + "_verification") / "diagnostic_report.json"
    check_hash(proof, dataset["finalization"]["verification_report_sha256"])
    record("Prepared file sizes and SHA-256", {"files": len(dataset["artifacts"]),
                                               "dataset_manifest_sha256": manifest["dataset_manifest_sha256"]})
    labels = np.load(data / "y.npy", mmap_mode="r")
    tags = np.load(data / "split_membership.npy", mmap_mode="r")
    sizes, counts, full = _verify_frozen_splits(data, labels, tags, config)
    require(sizes == dataset["split"]["counts"] and counts == dataset["split"]["per_class_counts"],
            "Frozen split counts or class supports differ")
    record("Frozen splits, class supports and exact coverage", sizes)
    scaler = _verify_scaler(data, tags, data / "scaler.pkl", min(config.data.chunk_size, MAX_PARSE_ROWS))
    require(dataset["scaler_fit"]["split"] == "train" and
            int(scaler.n_samples_seen_) == sizes["train"] == dataset["scaler_fit"]["rows"],
            "Training-only scaler count differs")
    record("Independent training-only scaler statistics and exact transform of all saved rows",
           {"training_rows": sizes["train"], "transformed_rows": len(labels)})

    directory = runs / (config.experiment.name + "_partition")
    check_hash(directory / "partition_manifest.json", manifest["partition_manifest_sha256"])
    train = np.load(data / "train_indices.npy", mmap_mode="r")
    dependencies = {name: dataset["artifacts"][name]["sha256"] for name in FROZEN_PARTITION_INPUTS}
    settings = {**config.to_dict()["partition"], "seed": config.experiment.seed}
    _, clients = read_partition(directory, train, labels, settings, dependencies, manifest["dataset_manifest_sha256"])
    client_sizes = list(map(len, clients))
    require(len(clients) == 5 and sum(client_sizes) == sizes["train"] == 1_822_542,
            "Expected five clients covering the approved training population")
    record("Client file hashes, disjointness and exact union of training indices", {"client_rows": client_sizes})

    filtered = np.load(data / manifest["cohorts"]["filtered_test"]["file"], mmap_mode="r")
    keep = cohort_mask(full, filtered, tags)
    excluded = np.load(data / "test_matches_training_or_validation_indices.npy", mmap_mode="r")
    require(np.array_equal(full[~keep], excluded), "Filtered exclusions differ from the saved overlap audit")
    for name, rows in (("full_test", full), ("filtered_test", filtered)):
        spec = manifest["cohorts"][name]
        check_hash(data / spec["file"], spec["sha256"])
        support = np.bincount(labels[rows], minlength=len(manifest["class_labels"])).tolist()
        require(len(rows) == spec["rows"] and support == spec["support"], f"Support differs: {name}")
    record("Both frozen test-index hashes, membership, order and supports",
           {k: v["rows"] for k, v in manifest["cohorts"].items()})

    dirs = {role: runs / spec["directory"] for role, spec in manifest["runs"].items()}
    require(freeze(dirs["centralized"], dirs["federated"]) == manifest,
            "Reconstructed freeze differs from the committed manifest")
    require(manifest["runs"]["centralized"]["selection"]["epoch"] == 48 and
            manifest["runs"]["federated"]["selection"]["round"] == 18, "Unexpected selected checkpoint")
    for role, folder in dirs.items():
        require(saved_settings_match(load_config(folder / "resolved_config.yaml").to_dict(), config.to_dict()),
                f"Configuration differs: {role}")
        for name in ("scaler.pkl", "label_map.json", "label_encoder.pkl"):
            check_hash(folder / name, dataset["artifacts"][name]["sha256"])
        history = read_json(folder / "history.json")
        for row in history:
            validation = row["validation"]
            scores = classification_metrics(np.array(validation["confusion_matrix"]))
            require(validation["split"] == "validation" and
                    all(validation[k] == v for k, v in scores.items()) and
                    {k: v["support"] for k, v in scores["per_class"].items()} == counts["validation"],
                    f"Validation scores or supports differ: {role}")
            if role == "centralized":
                require(row["train"]["rows"] == sizes["train"], "Centralized epoch coverage differs")
            else:
                local = sorted(row["clients"], key=lambda item: item["client_id"])
                require([c["client_id"] for c in local] == list(range(len(clients))) and
                        [c["examples"] for c in local] == client_sizes and row["base_version"] == row["round"] - 1 and
                        all(c["model_version"] == row["base_version"] and
                            c["epochs"] == config.federated.local_epochs for c in local),
                        "Federated round participation, version or epochs differ")
        record(f"{role.capitalize()} history and validation-only checkpoint selection",
               {"completed": len(history), **manifest["runs"][role]["selection"]})
    record("Seven validation-selected checkpoint identities and SHA-256",
           {k: v["sha256"] for run in manifest["runs"].values() for k, v in run["models"].items()})

    results = saved_metrics(runs, DEFAULT_MANIFEST)
    evaluation = runs / (config.experiment.name + "_step7_evaluation")
    sources = read_json(evaluation / "comparison" / "sources.json")
    require(sources["manifest_sha256"] == _sha256(DEFAULT_MANIFEST), "Comparison freeze differs")
    for role, folder in dirs.items():
        path = evaluation / role / "metrics.json"
        check_hash(path, sources["reports"][role]["sha256"])
        unit = "epoch" if role == "centralized" else "round"
        curve = [{unit: row[unit], **{k: row["validation"][k] for k in ("accuracy", "macro_f1", "loss")}}
                 for row in read_json(folder / "history.json")]
        require(curve == read_json(path)["validation_history"], f"Evaluation history differs: {role}")
    record("Step 7 attempts, metrics digests, class supports and metrics from confusion counts",
           {"models": len(results["checkpoints"]), "cohorts": len(manifest["cohorts"]),
            "metrics_sha256": {k: v["sha256"] for k, v in sources["reports"].items()}})

    app = create_app()
    bundle = app.extensions["inference_bundle"]
    require(bundle is not None, "Pinned inference bundle failed to load")
    directory = config.web.bundle_dir
    meta = read_json(directory / "manifest.json")
    for name in ("scaler.pkl", "label_encoder.pkl", "label_map.json"):
        check_hash(directory / name, dataset["artifacts"][name]["sha256"])
    audit = read_json(directory / "verification.json")
    bg = audit["background_indices"]
    probes = [p["row_index"] for p in audit["importance_predictions"]]
    rows = bg + probes
    require(audit["split"] == "train" and len(bg) == config.explanation.background_size and
            len(probes) == config.explanation.importance_sample_size and len(set(rows)) == len(rows) and
            min(rows) >= 0 and max(rows) < len(tags) and (tags[rows] == 0).all() and
            np.array_equal(bundle.background, np.load(data / "X_scaled.npy", mmap_mode="r")[bg]),
            "Bundle SHAP samples differ from training provenance")
    record("Pinned inference bundle, all member hashes, selected model and SHAP samples",
           {"bundle_manifest_sha256": BUNDLE_DIGEST.read_text().strip(), "run": meta["run"],
            "round": meta["selection"]["round"], "background": len(bg), "importance": len(probes)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    evidence = parser.parse_args().evidence_dir
    versions = {n: version(n) for n in ("flwr", "shap", "scikit-learn", "Flask", "numpy", "pytest",
                                          "Werkzeug", "scipy", "matplotlib", "pandas")}
    context = {"interpreter": sys.executable, "revision": subprocess.check_output(["git", "rev-parse", "HEAD"],
               text=True).strip(), "platform": platform.platform(),
               "versions": {"Python": platform.python_version(), "PyTorch": str(torch.__version__), **versions}}
    with (evidence / "environment.json").open("x", encoding="utf-8") as stream:
        json.dump(context, stream, indent=2)
    with (evidence / "pip-freeze.txt").open("xb") as stream:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=stream, check=True)
    with (evidence / "checks.jsonl").open("x", encoding="utf-8") as stream:
        def record(check, details):
            stream.write(json.dumps({"check": check, "details": details}) + "\n")
            stream.flush()
            print("PASS", check, flush=True)
        verify(load_config(), read_json(DEFAULT_MANIFEST), record)


if __name__ == "__main__":
    main()
