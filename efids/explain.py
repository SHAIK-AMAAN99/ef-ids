"""SHAP for the winning class of an evaluation-mode CPU classifier."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import shap
import torch
from torch import nn


class _ClassLogit(nn.Module):
    """Keep the class fixed even when a background or masked row predicts another."""

    def __init__(self, model, class_id):
        super().__init__()
        self.model = model
        self.class_id = class_id

    def forward(self, x):
        return self.model(x)[:, self.class_id:self.class_id + 1]


@dataclass
class Attribution:
    class_id: int
    confidence: float
    logit: float
    base: float
    values: np.ndarray

    @property
    def reconstructed(self):
        return float(self.base + self.values.sum(dtype=np.float64))

    @property
    def error(self):
        return abs(self.reconstructed - self.logit)

    def within_tolerance(self, settings):
        return bool(np.isclose(self.reconstructed, self.logit, atol=settings.reconstruction_atol,
                               rtol=settings.reconstruction_rtol))


def _attribute(model, background, row, method, seed=None):
    x = torch.from_numpy(row[None, :])
    with torch.no_grad():
        logits = model(x)[0]
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite model output")
        class_id = int(logits.argmax())
        logit = float(logits[class_id])
        confidence = float(logits.softmax(dim=0)[class_id])
    target = _ClassLogit(model, class_id).eval()
    references = torch.from_numpy(background)
    if method == "DeepExplainer":
        explainer = shap.DeepExplainer(target, references)
        # Enforce the configured absolute + relative tolerance ourselves.
        values = explainer.shap_values(x, check_additivity=False)[0, :, 0]
        base = float(explainer.expected_value[0])
    elif method == "GradientExplainer":
        explainer = shap.GradientExplainer(target, references)
        values = explainer.shap_values(x, nsamples=200, rseed=seed)[0, :, 0]
        with torch.no_grad():
            base = float(target(references).mean())
    elif method == "KernelExplainer":
        @torch.no_grad()
        def predict(batch):
            tensor = torch.as_tensor(batch, dtype=torch.float32)
            return torch.cat([target(block)[:, 0] for block in tensor.split(256)]).numpy()

        explainer = shap.KernelExplainer(predict, background)
        values = explainer.shap_values(row, nsamples=256, l1_reg=0, silent=True)
        base = float(explainer.expected_value)
    else:
        raise ValueError(f"Unknown SHAP method: {method}")

    if values.shape != row.shape or not np.isfinite(values).all() or not np.isfinite(base):
        raise ValueError("Expected one finite SHAP contribution per feature and a finite base")
    return Attribution(class_id, confidence, logit, base, values)


def explain_prediction(model, background, row, settings):
    result = _attribute(model, background, row, "DeepExplainer")
    if not result.within_tolerance(settings):
        raise ValueError(f"SHAP reconstruction failed for class {result.class_id}: "
                         f"logit={result.logit:g}, absolute error={result.error:g}")
    return result


def compare_explainers(model, background, probes, settings, seed):
    """Exercise each method on identical inputs. Only the build runs this trial."""
    report = {}
    # Gradient and Kernel use NumPy's legacy global RNG in SHAP 0.46.
    state = np.random.get_state()
    try:
        for method in ("DeepExplainer", "GradientExplainer", "KernelExplainer"):
            start = perf_counter()
            rows = []
            for i, row in enumerate(probes):
                trial_seed = (seed + i) % 2**32
                np.random.seed(trial_seed)
                result = _attribute(model, background, row, method, trial_seed)
                rows.append({"class_id": result.class_id, "logit": result.logit, "base": result.base,
                             "reconstructed_logit": result.reconstructed, "absolute_error": result.error,
                             "passed": result.within_tolerance(settings)})
            report[method] = {"seconds": perf_counter() - start, "rows": rows}
    finally:
        np.random.set_state(state)
    return report
