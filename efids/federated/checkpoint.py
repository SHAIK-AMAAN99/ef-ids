"""Atomic round-boundary state for the sequential Flower trainer."""

import hashlib
import logging
import os
import platform
import random
import subprocess
from contextlib import contextmanager
from pathlib import Path

import flwr
import numpy as np
import torch
from flwr.common import parameters_to_ndarrays

from efids.data.preprocess import _sha256, _write_json


def code_version():
    package = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())
    try:
        revision = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=package.parent,
                                  capture_output=True, text=True, check=True).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        revision = None
    return {"git_commit": revision, "source_sha256": digest.hexdigest(),
            "python": platform.python_version(), "flower": flwr.__version__,
            "torch": str(torch.__version__), "numpy": np.__version__}


def run_identity(config, data):
    return {"config": config.to_dict(), "dataset": data.manifest_hash,
            "partition": _sha256(data.partition_dir / "partition_manifest.json"), "code": code_version()}


@contextmanager
def exclusive_run(output):
    # The OS releases this lock if Python exits, including a forced termination.
    with (output / ".training.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError(f"Run directory is in use: {output}") from error
        yield


def atomic_save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


class RoundLog:
    def __init__(self, output, config, model, identity, mode):
        self.output = output
        self.model_config = config.to_dict()["model"]
        self.tensor_names = list(model.state_dict())
        self.identity = identity
        self.mode = mode
        self.use_cuda = config.training.device.startswith("cuda")
        self.history = []
        self.latest = None
        self.best = None
        self.best_clients = {}

    @property
    def best_round(self):
        return self.best["round"] if self.best else 0

    def model_checkpoint(self, parameters, number, **metadata):
        arrays = parameters_to_ndarrays(parameters)
        tensors = {key: torch.from_numpy(value) for key, value in zip(self.tensor_names, arrays, strict=True)}
        return {"round": number, "model_config": self.model_config, "state_dict": tensors, **metadata}

    def save_boundary(self):
        state = {"format": 1, "identity": self.identity, "mode": self.mode, "round": len(self.history),
                 "latest": self.latest, "best": self.best, "best_clients": self.best_clients,
                 "history": self.history, "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state_all() if self.use_cuda else []}
        atomic_save(self.output / "resume.pt", state)

    def initialize(self, parameters):
        self.latest = self.model_checkpoint(parameters, 0)
        self.save_boundary()

    def restore(self):
        state = torch.load(self.output / "resume.pt", map_location="cpu", weights_only=True)
        if state.get("format") != 1:
            raise ValueError("Unsupported federated resume format")
        for field, expected in self.identity.items():
            if state["identity"].get(field) != expected:
                raise ValueError(f"Cannot resume: {field} differs from the saved run")
        self.mode = state["mode"]
        if self.mode not in ("benchmark", "training"):
            raise ValueError("Unknown federated run mode")
        self.latest, self.best, self.best_clients = state["latest"], state["best"], state["best_clients"]
        self.history = state["history"]
        number = state["round"]
        if (number != self.latest["round"] or number != len(self.history)
                or [r["round"] for r in self.history] != list(range(1, number + 1))):
            raise ValueError("Inconsistent round or history in resume checkpoint")
        if self.history:
            winner = max(self.history, key=lambda r: r["validation"]["macro_f1"])
            if (self.best_round != winner["round"] or self.best["validation_macro_f1"] != winner["validation"]["macro_f1"]
                    or any(client["round"] != self.best_round for client in self.best_clients.values())):
                raise ValueError("Inconsistent best checkpoint")
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if self.use_cuda:
            torch.cuda.set_rng_state_all(state["cuda_rng"])

    def publish(self, *, best_changed):
        # All public files can be reconstructed after a crash from the single authoritative resume.pt.
        if not self.history:
            return
        atomic_save(self.output / "final_model.pt", self.latest)
        if best_changed:
            atomic_save(self.output / "best_model.pt", self.best)
            names = {}
            for cid, model in self.best_clients.items():
                names[cid] = f"best_round_client_{cid}.pt"
                atomic_save(self.output / names[cid], model)
            scores = self.history[self.best_round - 1]["validation"]
            _write_json(self.output / "metrics.json", {"round": self.best_round, **scores, "client_checkpoints": names})
        _write_json(self.output / "history.json", self.history)

    def record(self, row, parameters, updates):
        number = row["round"]
        if number != len(self.history) + 1:
            raise ValueError("Round checkpoint is out of sequence")
        scores = row["validation"]
        score = scores["macro_f1"]
        self.latest = self.model_checkpoint(parameters, number, validation_macro_f1=score)
        best_changed = self.best is None or score > self.best["validation_macro_f1"]
        if best_changed:
            self.best = self.latest
            self.best_clients = {u.metrics["client_id"]: self.model_checkpoint(
                u.parameters, number, client_id=u.metrics["client_id"]) for u in updates}
        self.history.append(row)
        self.save_boundary()
        self.publish(best_changed=best_changed)
        logging.info("Round %d validation accuracy %.6f macro F1 %.6f", number, scores["accuracy"], score)
