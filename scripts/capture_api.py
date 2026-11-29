"""Capture one preselected benign and one attack record over real loopback HTTP."""

import argparse
import json
import math
from datetime import datetime, timezone
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread

import numpy as np
from werkzeug.serving import make_server

from efids.config import load_config
from efids.evaluate import cohort_mask
from efids.evaluation_manifest import DEFAULT_MANIFEST, check_hash, read_json
from efids.web import create_app
from efids.web.routes import saved_metrics


def save(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def select_rows(directory, config, frozen):
    data = config.data.processed_dir / config.experiment.name
    check_hash(data / "dataset_manifest.json", frozen["dataset_manifest_sha256"])
    dataset = read_json(data / "dataset_manifest.json")
    for name in ("X_raw.npy", "y.npy", "split_membership.npy", "source_file_ids.npy", "source_row_numbers.npy"):
        check_hash(data / name, dataset["artifacts"][name]["sha256"])
    indices = {}
    for cohort, spec in frozen["cohorts"].items():
        check_hash(data / spec["file"], spec["sha256"])
        indices[cohort] = np.load(data / spec["file"], mmap_mode="r")
    filtered = indices["filtered_test"]
    membership = np.load(data / "split_membership.npy", mmap_mode="r")
    cohort_mask(indices["full_test"], filtered, membership)
    labels = np.load(data / "y.npy", mmap_mode="r")[filtered]
    benign = frozen["class_labels"].index("Benign")
    raw = np.load(data / "X_raw.npy", mmap_mode="r")
    files = np.load(data / "source_file_ids.npy", mmap_mode="r")
    numbers = np.load(data / "source_row_numbers.npy", mmap_mode="r")
    choices = []
    for name, mask in (("benign", labels == benign), ("attack", labels != benign)):
        position = int(np.flatnonzero(mask)[0])
        row = int(filtered[position])
        choices.append({"name": name, "filtered_position": position, "prepared_row": row,
                        "ground_truth": frozen["class_labels"][labels[position]], "split": "test",
                        "source_csv": dataset["files"][files[row]]["path"], "source_row": int(numbers[row])})
        save(directory / f"{name}.request.json", {"features": raw[row].tolist()})
    save(directory / "selection.json", {
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "reason": "Verify the live HTTP and SHAP path on exactly two held-out records. "
                  "Take the first ground-truth benign and first ground-truth attack in frozen filtered-test order, "
                  "before inference. No cohort metrics or replacement requests.",
        "index_sha256": frozen["cohorts"]["filtered_test"]["sha256"], "rows": choices})
    return choices


def request(directory, port, name, endpoint, payload=None):
    method = "GET" if payload is None else "POST"
    connection = HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        started = datetime.now(timezone.utc).isoformat()
        connection.request(method, endpoint, body=payload, headers={"Content-Type": "application/json"} if payload else {})
        reply = connection.getresponse()
        body = reply.read()
        with (directory / f"{name}.response.json").open("xb") as out:
            out.write(body)
        save(directory / f"{name}.http.json", {"started_utc": started, "method": method,
             "url": f"http://127.0.0.1:{port}{endpoint}", "status": reply.status, "headers": reply.getheaders()})
        if reply.status != 200:
            raise ValueError(f"{method} {endpoint} returned HTTP {reply.status}; response saved")
        print(f"{method} {endpoint} ({name}) HTTP {reply.status}", flush=True)
        return json.loads(body)
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    directory = parser.parse_args().evidence_dir / "http"
    directory.mkdir(exist_ok=False)
    config = load_config()
    frozen = read_json(DEFAULT_MANIFEST)
    app = create_app()
    server = make_server("127.0.0.1", 0, app)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_port
        health = request(directory, port, "health", "/api/health")
        if health["status"] != "ready" or health["model"] != app.config["MODEL_INFO"]:
            raise ValueError("Health response differs from the pinned model")
        metrics = request(directory, port, "metrics", "/api/metrics")
        if metrics != saved_metrics(config.experiment.runs_dir, DEFAULT_MANIFEST):
            raise ValueError("Live metrics differ from the saved results")
        choices = select_rows(directory, config, frozen)
        for row in choices:
            name = row["name"]
            result = request(directory, port, name, "/api/predict", (directory / f"{name}.request.json").read_bytes())
            contributions = result["contributions"]
            values = [item["contribution"] for item in contributions]
            target = result["logit"]
            tolerance = config.explanation.reconstruction_atol + config.explanation.reconstruction_rtol * abs(target)
            label = frozen["class_labels"][result["class_id"]]
            if (label != result["predicted_class"] or result["status"] != ("NORMAL" if label == "Benign" else "ATTACK")
                    or not 0 <= result["confidence"] <= 1 or len(values) != config.model.input_dim
                    or set(item["feature"] for item in contributions) != set(health["model"]["feature_columns"])
                    or not all(map(math.isfinite, [target, result["base_value"], *values]))
                    or list(map(abs, values)) != sorted(map(abs, values), reverse=True)
                    or result["top_features"] != contributions[:config.explanation.top_k]
                    or abs(result["base_value"] + math.fsum(values) - target) > tolerance):
                raise ValueError(f"Invalid prediction or SHAP response for {name}")
            print(f"Row {row['prepared_row']}: {row['ground_truth']} -> {label}", flush=True)
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


if __name__ == "__main__":
    main()
