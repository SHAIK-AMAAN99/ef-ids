"""Flower NumPyClient for one verified training partition."""

import logging
import time

import numpy as np
import torch
from flwr.client import NumPyClient
from torch import nn

from efids.models import build_model
from efids.train_centralized import ScaledRows, train_epoch, validate_epoch


def model_arrays(model):
    return [tensor.detach().cpu().numpy().copy() for tensor in model.state_dict().values()]


def check_arrays(arrays, reference):
    if len(arrays) != len(reference):
        raise ValueError(f"Wrong tensor count: expected {len(reference)}, got {len(arrays)}")
    for i, (array, expected) in enumerate(zip(arrays, reference)):
        if array.shape != expected.shape:
            raise ValueError(f"Wrong shape for tensor {i}: expected {expected.shape}, got {array.shape}")
        if array.dtype != expected.dtype or not np.isfinite(array).all():
            raise ValueError(f"Invalid dtype or non-finite value in tensor {i}")


def load_arrays(model, arrays):
    state = model.state_dict()
    check_arrays(arrays, [tensor.detach().cpu().numpy() for tensor in state.values()])
    model.load_state_dict({name: torch.from_numpy(array) for name, array in zip(state, arrays)})


class PartitionClient(NumPyClient):
    def __init__(self, config, client_id, directory, train_rows, validation_rows):
        self.settings = config
        self.client_id = client_id
        self.dataset = ScaledRows(directory)
        self.train_rows = train_rows
        self.validation_rows = validation_rows

    def fit(self, parameters, config):
        start = time.perf_counter()
        version = config["model_version"]
        cfg = self.settings
        # Independent reproducible streams for shuffling and dropout, even if dispatch order changes.
        shuffle_seed, dropout_seed = np.random.SeedSequence(
            [cfg.experiment.seed, version, self.client_id]
        ).spawn(2)
        rng = np.random.default_rng(shuffle_seed)
        model = build_model(cfg.model).to(cfg.training.device)
        load_arrays(model, parameters)
        torch.manual_seed(int(dropout_seed.generate_state(1, dtype=np.uint64)[0]))
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.learning_rate)
        criterion = nn.CrossEntropyLoss()
        rows = np.sort(self.train_rows)
        total_loss = 0.0
        steps = 0
        for _ in range(cfg.federated.local_epochs):
            epoch = train_epoch(model, optimizer, criterion, self.dataset.batches(rows, cfg, rng))
            if epoch["rows"] != len(rows):
                raise ValueError("Local epoch did not cover the assigned partition")
            total_loss += epoch["loss"]
            steps += epoch["batches"]
        metrics = {"client_id": self.client_id, "model_version": version,
                   "epochs": cfg.federated.local_epochs, "batches": steps,
                   "train_loss": total_loss / cfg.federated.local_epochs,
                   "seconds": time.perf_counter() - start}
        logging.info("Round %d client %d: %d rows x %d epochs, %.2fs", version + 1,
                     self.client_id, len(rows), cfg.federated.local_epochs, metrics["seconds"])
        return model_arrays(model), len(rows), metrics

    def evaluate(self, parameters, config):
        cfg = self.settings
        rows = self.validation_rows[config["validation_start"]:config["validation_stop"]]
        model = build_model(cfg.model).to(cfg.training.device)
        load_arrays(model, parameters)
        metrics = validate_epoch(model, nn.CrossEntropyLoss(), self.dataset.batches(rows, cfg))
        confusion = np.asarray(metrics["confusion_matrix"], dtype="<i8")
        return metrics["loss"], metrics["rows"], {"model_version": config["model_version"],
                                                 "confusion": confusion.tobytes()}
