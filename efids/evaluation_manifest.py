"""Freeze validation-selected checkpoints and previously recorded cohort hashes."""

import argparse
import json
from pathlib import Path

from efids.config import PROJECT_ROOT, load_config
from efids.data.preprocess import CLASS_LABELS, _sha256


DEFAULT_MANIFEST = PROJECT_ROOT / "configs" / "evaluation_manifest.json"
INDEX_FILES = {"full_test": "test_indices.npy",
               "filtered_test": "test_excluding_training_or_validation_indices.npy"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_hash(path, expected):
    if _sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def freeze_run(directory, role):
    import torch

    config = load_config(directory / "resolved_config.yaml")
    summary = read_json(directory / "summary.json")
    metrics = read_json(directory / "metrics.json")
    history = read_json(directory / "history.json")
    central = role == "centralized"
    unit = "epoch" if central else "round"
    expected = config.centralized.epochs if central else config.federated.rounds
    if (summary["status"] != "complete" or summary["mode"] != ("baseline" if central else "training")
            or summary["test_evaluated"] is not False or summary[f"{unit}s_completed"] != expected
            or [row[unit] for row in history] != list(range(1, expected + 1))):
        raise ValueError(f"Expected a completed validation-only {role} training run")
    best = max(history, key=lambda row: row["validation"]["macro_f1"])
    selected = best[unit]
    if (selected != summary[f"best_{unit}"] or selected != metrics[unit] or metrics["split"] != "validation"
            or any(metrics[key] != value for key, value in best["validation"].items())):
        raise ValueError(f"Selected {unit} differs from validation history")
    filenames = {role if central else "federated_global": "best_model.pt"}
    if not central:
        clients = {str(i): f"best_round_client_{i}.pt" for i in range(config.partition.num_clients)}
        if metrics["client_checkpoints"] != clients:
            raise ValueError("Selected round lacks the expected client checkpoints")
        filenames.update({f"client_{i}": name for i, name in clients.items()})
    models = {}
    for model_id, filename in filenames.items():
        path = directory / filename
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck[unit] != selected or ck["model_config"] != config.to_dict()["model"]:
            raise ValueError(f"Checkpoint selection or model configuration differs: {path}")
        if model_id.startswith("client_"):
            if model_id != f"client_{ck['client_id']}":
                raise ValueError(f"Client identity differs: {path}")
        elif ck["validation_macro_f1"] != metrics["macro_f1"]:
            raise ValueError(f"Checkpoint validation score differs: {path}")
        models[model_id] = {"file": filename, "sha256": _sha256(path)}
    for artifact in ("dataset_manifest", "partition_manifest"):
        check_hash(directory / f"{artifact}.json", summary[f"{artifact}_sha256"])
    return {"directory": directory.name, "selection": {unit: selected, "validation_macro_f1": metrics["macro_f1"]},
            "config_sha256": _sha256(directory / "resolved_config.yaml"),
            "history_sha256": _sha256(directory / "history.json"), "models": models}


def freeze(centralized, federated):
    """Read training run outputs only. Index digests come from the preparation record."""
    runs = {role: freeze_run(directory, role) for role, directory in
            (("centralized", centralized), ("federated", federated))}
    if runs["centralized"]["config_sha256"] != runs["federated"]["config_sha256"]:
        raise ValueError("Resolved training configurations differ")
    dataset_hash = _sha256(centralized / "dataset_manifest.json")
    partition_hash = _sha256(centralized / "partition_manifest.json")
    check_hash(federated / "dataset_manifest.json", dataset_hash)
    check_hash(federated / "partition_manifest.json", partition_hash)
    dataset = read_json(centralized / "dataset_manifest.json")
    if tuple(dataset["class_labels"]) != CLASS_LABELS:
        raise ValueError("Prepared class order differs")
    overlap = dataset["test_input_overlap"]
    supports = {"full_test": dataset["split"]["per_class_counts"]["test"],
                "filtered_test": overlap["per_class_counts"]["excluding_training_or_validation"]}
    cohorts = {}
    for key, filename in INDEX_FILES.items():
        support = [supports[key][label] for label in CLASS_LABELS]
        cohorts[key] = {"file": filename, "sha256": dataset["artifacts"][filename]["sha256"],
                        "rows": sum(support), "support": support}
    if (cohorts["full_test"]["rows"] != dataset["split"]["counts"]["test"]
            or cohorts["filtered_test"]["rows"] != overlap["counts"]["excluding_training_or_validation"]):
        raise ValueError("Cohort sizes differ from saved supports")
    return {"format_version": 1, "experiment": load_config(centralized / "resolved_config.yaml").experiment.name,
            "class_labels": list(CLASS_LABELS), "dataset_manifest_sha256": dataset_hash,
            "partition_manifest_sha256": partition_hash, "cohorts": cohorts, "runs": runs}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--centralized", required=True, type=Path)
    parser.add_argument("--federated", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    manifest = freeze(args.centralized.resolve(), args.federated.resolve())
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Frozen manifest: {args.output.resolve()}")


if __name__ == "__main__":
    main()
