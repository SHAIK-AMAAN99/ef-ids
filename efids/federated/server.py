"""Flower FedAvg with versioned, verified updates and pooled validation metrics."""

import math
import time

import numpy as np
from flwr.common import EvaluateIns, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.strategy import FedAvg

from efids.federated.client import check_arrays
from efids.train_centralized import classification_metrics


def weighted_train_loss(results):
    loss = sum(n * metrics["train_loss"] for n, metrics in results)
    return {"train_loss": loss / sum(n for n, _ in results)}


class VerifiedFedAvg(FedAvg):
    def __init__(self, config, initial_arrays, client_sizes, validation_size, record_round, *, version=0):
        n = len(client_sizes)
        super().__init__(
            fraction_fit=config.federated.fraction_fit, fraction_evaluate=config.federated.fraction_evaluate,
            min_fit_clients=1, min_evaluate_clients=1, min_available_clients=n, accept_failures=False,
            initial_parameters=ndarrays_to_parameters(initial_arrays),
            on_fit_config_fn=lambda server_round: {"model_version": server_round - 1},
            fit_metrics_aggregation_fn=weighted_train_loss,
        )
        self.reference = initial_arrays
        self.client_sizes = client_sizes
        self.validation_size = validation_size
        self.classes = config.model.output_dim
        self.record_round = record_round
        self.version = version
        self.validation_counts = {}
        self.fit_clients = set()
        self.updates = []

    def configure_fit(self, server_round, parameters, client_manager):
        if server_round != self.version + 1:
            raise ValueError("Round does not follow the current model version")
        self.round_start = time.perf_counter()
        instructions = super().configure_fit(server_round, parameters, client_manager)
        self.fit_clients = {proxy.cid for proxy, _ in instructions}
        return instructions

    def aggregate_fit(self, server_round, results, failures):
        if failures:
            raise ValueError(f"Round {server_round} has a failed fit: {failures[0]}")
        if (not results or {proxy.cid for proxy, _ in results} != self.fit_clients
                or len(results) != len(self.fit_clients)):
            raise ValueError("Missing or duplicate fit response")
        if server_round != self.version + 1:
            raise ValueError("Stale aggregation round")
        logical_ids = set()
        for _, result in results:
            version = result.metrics.get("model_version")
            if type(version) is not int or version != self.version:
                raise ValueError(f"Stale or invalid model version: expected {self.version}, got {version}")
            cid = result.metrics.get("client_id")
            if type(cid) is not int or not 0 <= cid < len(self.client_sizes) or cid in logical_ids:
                raise ValueError("Unknown or duplicate client partition")
            logical_ids.add(cid)
            if type(result.num_examples) is not int or result.num_examples != self.client_sizes[cid]:
                raise ValueError(f"Client {cid} example count differs from the verified partition")
            if not math.isfinite(result.metrics["train_loss"]):
                raise ValueError(f"Non-finite training loss from client {cid}")
            check_arrays(parameters_to_ndarrays(result.parameters), self.reference)
        # Flower collects completed futures in arbitrary order. Stabilize floating-point summation.
        ordered = sorted(results, key=lambda item: item[1].metrics["client_id"])
        parameters, metrics = super().aggregate_fit(server_round, ordered, [])
        check_arrays(parameters_to_ndarrays(parameters), self.reference)
        self.updates = [result for _, result in ordered]
        self.fit_metrics = metrics
        self.version = server_round
        return parameters, metrics

    def configure_evaluate(self, server_round, parameters, client_manager):
        # Every selected client scores the aggregate on a different slice of the same frozen validation set.
        selected = super().configure_evaluate(server_round, parameters, client_manager)
        selected.sort(key=lambda item: item[0].cid)
        count = min(len(selected), self.validation_size)
        self.validation_counts = {}
        instructions = []
        for i, (proxy, _) in enumerate(selected[:count]):
            start = i * self.validation_size // count
            stop = (i + 1) * self.validation_size // count
            self.validation_counts[proxy.cid] = stop - start
            instructions.append((proxy, EvaluateIns(parameters, {"model_version": server_round,
                                                                "validation_start": start, "validation_stop": stop})))
        self.global_parameters = parameters
        self.validation_start = time.perf_counter()
        return instructions

    def aggregate_evaluate(self, server_round, results, failures):
        if failures:
            raise ValueError(f"Round {server_round} has a failed validation: {failures[0]}")
        if (not results or len(results) != len(self.validation_counts)
                or {p.cid for p, _ in results} != self.validation_counts.keys()):
            raise ValueError("Missing or duplicate validation response")
        if server_round != self.version:
            raise ValueError("Stale validation round")
        confusion = np.zeros((self.classes, self.classes), dtype=np.int64)
        for proxy, res in results:
            if res.metrics.get("model_version") != self.version:
                raise ValueError("Stale validation model version")
            n = self.validation_counts[proxy.cid]
            matrix = np.frombuffer(res.metrics["confusion"], dtype="<i8").reshape(confusion.shape)
            if (res.num_examples != n or (matrix < 0).any() or (matrix > n).any()
                    or matrix.sum() != n or not math.isfinite(res.loss)):
                raise ValueError("Invalid validation response")
            confusion += matrix
        loss, _ = super().aggregate_evaluate(server_round, sorted(results, key=lambda item: item[0].cid), [])
        scores = {"split": "validation", "loss": loss, **classification_metrics(confusion)}
        now = time.perf_counter()
        record = {"round": server_round, "base_version": server_round - 1, **self.fit_metrics,
                  "clients": [{"examples": u.num_examples, **u.metrics} for u in self.updates],
                  "validation": scores, "validation_seconds": now - self.validation_start,
                  "round_seconds": now - self.round_start}
        self.record_round(record, self.global_parameters, self.updates)
        self.updates = []
        return loss, {"macro_f1": scores["macro_f1"], "accuracy": scores["accuracy"]}
