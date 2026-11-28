"""Run Flower FedAvg on the verified clients with sequential in-process transport."""

import argparse
import json
import logging
import os
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path

import flwr
import psutil
import torch
import yaml
from flwr.common import ndarrays_to_parameters

from efids.config import DEFAULT_CONFIG_PATH, load_config
from efids.data.preprocess import PeakMemory, _sha256, _write_json
from efids.federated.checkpoint import RoundLog, exclusive_run, run_identity
from efids.federated.client import PartitionClient, model_arrays
from efids.federated.inprocess import run_server
from efids.federated.server import VerifiedFedAvg
from efids.models import build_model
from efids.train_centralized import load_training_data


class ProcessTreeMemory(PeakMemory):
    """Maximum simultaneous sum of resident bytes, including the Windows venv launcher."""

    def __init__(self):
        super().__init__()
        self.root = self.process
        if os.name == "nt":
            parent = self.process.parent()
            if parent and Path(parent.exe()).resolve() == Path(sys.executable).resolve():
                self.root = parent
        self.process_ids = set()
        self.peak_process_count = 0

    def sample(self):
        total = 0
        count = 0
        for process in [self.root, *self.root.children(recursive=True)]:
            try:
                total += process.memory_info().rss
            except psutil.NoSuchProcess:
                continue
            self.process_ids.add(process.pid)
            count += 1
        if total > self.peak_bytes:
            self.peak_bytes = total
            self.peak_process_count = count


def choose_output(config, mode, run_dir, resume):
    root = config.experiment.runs_dir.resolve()
    if resume is not None:
        output = Path(resume).resolve()
        if not (output / "resume.pt").is_file():
            raise ValueError(f"No round-boundary resume checkpoint in {output}")
        return output
    if run_dir is None:
        return Path(tempfile.mkdtemp(prefix=f"{config.experiment.name}_federated_{mode}_", dir=root))
    output = Path(run_dir).resolve()
    if output.parent != root:
        raise ValueError(f"Create the new run directly under {root}")
    output.mkdir(exist_ok=False)
    return output


def prepare_round_log(config, data, output, mode, resuming):
    identity = run_identity(config, data)
    random.seed(config.experiment.seed)
    torch.manual_seed(config.experiment.seed)
    model = build_model(config.model)
    log = RoundLog(output, config, model, identity, mode)
    if not resuming:
        (output / "resolved_config.yaml").write_text(yaml.safe_dump(config.to_dict(), sort_keys=False), encoding="utf-8")
        for name in ("dataset_manifest.json", "scaler.pkl", "label_encoder.pkl", "label_map.json"):
            shutil.copyfile(data.directory / name, output / name)
        shutil.copyfile(data.partition_dir / "partition_manifest.json", output / "partition_manifest.json")
        log.initialize(ndarrays_to_parameters(model_arrays(model)))
    else:
        log.restore()
        if (yaml.safe_load((output / "resolved_config.yaml").read_text(encoding="utf-8")) != identity["config"]
                or _sha256(output / "dataset_manifest.json") != identity["dataset"]
                or _sha256(output / "partition_manifest.json") != identity["partition"]):
            raise ValueError("Saved run config or manifest differs from checkpoint")
        for name in ("scaler.pkl", "label_encoder.pkl", "label_map.json"):
            if _sha256(output / name) != _sha256(data.directory / name):
                raise ValueError(f"Saved run artifact differs: {name}")
        model.load_state_dict(log.latest["state_dict"])
    return log, model


def complete_run(config, data, log, model, resuming, start, monitor):
    output = log.output
    rounds = 1 if log.mode == "benchmark" else config.federated.rounds
    completed = len(log.history)
    if completed > rounds:
        raise ValueError("Saved round exceeds configured run length")
    if resuming:
        if completed == rounds and (output / "summary.json").is_file():
            logging.info("All %d rounds already completed in %s", rounds, output)
            return output
        log.publish(best_changed=True)
    logging.info("Run directory %s. Completed %d of %d global rounds.", output, completed, rounds)
    round_seconds = 0.0
    if completed < rounds:
        strategy = VerifiedFedAvg(config, model_arrays(model), data.client_sizes, len(data.validation),
                                  log.record, version=completed)

        def make_client(client_id):
            return PartitionClient(config, client_id, data.directory, data.clients[client_id], data.validation)

        _, round_seconds = run_server(strategy, make_client, len(data.clients), rounds - completed,
                                      completed_rounds=completed)
    if len(log.history) != rounds:
        raise RuntimeError("Flower did not complete all requested validation rounds")
    elapsed = time.perf_counter() - start
    monitor.stop()
    summary = {"status": "complete", "mode": log.mode, "backend": "sequential_in_process",
               "flower_version": flwr.__version__, "torch_version": str(torch.__version__),
               "seed": config.experiment.seed, "device": config.training.device,
               "client_rows": data.client_sizes, "training_rows": len(data.train),
               "validation_rows": len(data.validation), "local_epochs": config.federated.local_epochs,
               "configured_rounds": config.federated.rounds, "rounds_completed": rounds,
               "best_round": log.best_round, "selection": "highest validation macro F1, earliest round on ties",
               "test_evaluated": False, "dataset_manifest_sha256": log.identity["dataset"],
               "partition_manifest_sha256": log.identity["partition"], "code_version": log.identity["code"],
               "resumed_after_round": completed if resuming else None,
               "timing_scope": "runtime, Flower timer and memory cover this invocation",
               "sum_logged_round_seconds": sum(row["round_seconds"] for row in log.history),
               "runtime_seconds": elapsed, "flower_rounds_seconds": round_seconds,
               "peak_process_tree_bytes": monitor.peak_bytes, "processes_at_peak": monitor.peak_process_count,
               "observed_processes": len(monitor.process_ids), "memory_sample_interval_seconds": 0.05}
    if log.mode == "benchmark" and round_seconds:
        summary["estimated_configured_run_seconds"] = elapsed + (config.federated.rounds - 1) * round_seconds
    _write_json(output / "summary.json", summary)
    return output


def run_federated(config, *, benchmark=False, run_dir=None, resume=None):
    resuming = resume is not None
    if resuming and (benchmark or run_dir is not None):
        raise ValueError("Use --resume by itself with the original config")
    start = time.perf_counter()
    monitor = ProcessTreeMemory()
    monitor.start()
    try:
        data = load_training_data(config)
        mode = "benchmark" if benchmark else "training"
        output = choose_output(config, mode, run_dir, resume)
        with exclusive_run(output):
            log, model = prepare_round_log(config, data, output, mode, resuming)
            try:
                return complete_run(config, data, log, model, resuming, start, monitor)
            except Exception as error:
                _write_json(output / "failure.json", {"status": "failed", "type": type(error).__name__, "error": str(error)})
                raise
    finally:
        if monitor.thread.is_alive():
            monitor.stop()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--benchmark", action="store_true", help="Run one round with all configured local epochs")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--run-dir", type=Path, help="New run directory directly under the configured runs directory")
    target.add_argument("--resume", type=Path, help="Continue the saved run after its last validated round")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        output = run_federated(load_config(args.config), benchmark=args.benchmark, run_dir=args.run_dir, resume=args.resume)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        logging.error("Federated run failed: %s", error)
        return 1
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    print(f"Selected round {metrics['round']}: validation accuracy {metrics['accuracy']:.6f}, macro F1 {metrics['macro_f1']:.6f}")
    print(f"Runtime {summary['runtime_seconds']:.2f}s, peak process tree {summary['peak_process_tree_bytes']/2**20:.1f} MiB")
    if args.benchmark:
        print(f"Estimated {summary['configured_rounds']}-round runtime: {summary['estimated_configured_run_seconds']/60:.2f} min")
    print(f"Artifacts: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
