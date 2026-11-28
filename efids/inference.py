"""Load a checksummed EF-IDS bundle and explain one raw N-BaIoT record."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from threading import Lock

import joblib
import numpy as np
import torch

from efids.config import ExplanationConfig, ModelConfig
from efids.evaluation_manifest import check_hash, read_json
from efids.explain import explain_prediction
from efids.models import build_model


PREPROCESSING_FILES = ("scaler.pkl", "label_encoder.pkl", "label_map.json")
BUNDLE_FILES = (*PREPROCESSING_FILES, "best_model.pt", "background_scaled.npy",
                "verification.json", "shap_importance.json", "shap_importance.png")


class InvalidFeatures(ValueError):
    """The supplied raw record cannot be used as a model input."""


def load_global_model(path, model_config, selection):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    if ("client_id" in checkpoint or checkpoint["round"] != selection["round"]
            or checkpoint["validation_macro_f1"] != selection["validation_macro_f1"]
            or checkpoint["model_config"] != model_config):
        raise ValueError("Checkpoint differs from the selected global model")
    model = build_model(ModelConfig(**model_config))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval()


@dataclass
class InferenceBundle:
    model: torch.nn.Module
    scaler: object
    features: tuple[str, ...]
    labels: tuple[str, ...]
    background: np.ndarray
    settings: ExplanationConfig
    # SHAP attaches temporary PyTorch hooks to this particular model.
    lock: Lock = field(default_factory=Lock, repr=False)


def load_bundle(directory):
    """Verify the manifest and every payload before deserializing fitted objects."""
    directory = Path(directory)
    manifest = directory / "manifest.json"
    check_hash(manifest, (directory / "manifest.sha256").read_text(encoding="ascii").strip())
    meta = read_json(manifest)
    if (meta["format_version"] != 1 or set(meta["files"]) != set(BUNDLE_FILES)
            or meta["explainer"] != "DeepExplainer" or meta["output"] != "predicted_class_logit"):
        raise ValueError("Unsupported or incomplete inference bundle")
    for name in BUNDLE_FILES:
        check_hash(directory / name, meta["files"][name])

    features = tuple(meta["feature_columns"])
    labels = tuple(meta["class_labels"])
    expected_map = [{"id": i, "label": label} for i, label in enumerate(labels)]
    encoder = joblib.load(directory / "label_encoder.pkl")
    if (read_json(directory / "label_map.json")["classes"] != expected_map
            or encoder.classes_.tolist() != list(labels) or len(labels) != meta["model"]["output_dim"]
            or "Benign" not in labels or len(set(labels)) != len(labels)):
        raise ValueError("Bundle class order differs from the fitted label artifacts")
    settings = ExplanationConfig(**meta["explanation"])
    background = np.load(directory / "background_scaled.npy", allow_pickle=False)
    scaler = joblib.load(directory / "scaler.pkl")
    if (len(features) != meta["model"]["input_dim"] or len(set(features)) != len(features)
            or len(features) != scaler.n_features_in_ or background.dtype != np.float32
            or background.shape != (settings.background_size, len(features)) or not np.isfinite(background).all()):
        raise ValueError("Bundle feature schema, scaler or background differs")
    model = load_global_model(directory / "best_model.pt", meta["model"], meta["selection"])
    return InferenceBundle(model, scaler, features, labels, background, settings)


def _raw_row(features, names):
    if isinstance(features, Mapping):
        if set(features) != set(names):
            missing = [name for name in names if name not in features]
            extra = len(features) - (len(names) - len(missing))
            raise InvalidFeatures(f"Expected exactly the named bundle features. Missing {len(missing)} "
                                  f"({', '.join(missing[:3]) or 'none'}), unexpected {extra}.")
        features = [features[name] for name in names]
    values = np.asarray(features, dtype=object)
    if values.shape != (len(names),):
        raise InvalidFeatures(f"Expected one record with {len(names)} features")
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) for v in values):
        raise InvalidFeatures("Feature values must be real numbers")
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            raw = values.astype(np.float32)
    except OverflowError as exc:
        raise InvalidFeatures("Feature values must fit in float32") from exc
    if not np.isfinite(raw).all():
        raise InvalidFeatures("Feature values must be finite in float32")
    return raw


def predict_and_explain(features, bundle: InferenceBundle):
    """Accept ordered raw values or a mapping keyed by the bundle's feature names."""
    raw = _raw_row(features, bundle.features)
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = bundle.scaler.transform(raw[None, :])[0]
    if not np.isfinite(scaled).all():
        raise InvalidFeatures("Scaling produced non-finite features")
    with bundle.lock, torch.inference_mode(False), torch.enable_grad():
        result = explain_prediction(bundle.model, bundle.background, scaled, bundle.settings)
    label = bundle.labels[result.class_id]
    order = np.argsort(-np.abs(result.values), kind="stable")
    ranked = [{"feature": bundle.features[i], "contribution": float(result.values[i])} for i in order]
    return {"predicted_class": label, "class_id": result.class_id,
            "status": "NORMAL" if label == "Benign" else "ATTACK", "confidence": result.confidence,
            "logit": result.logit, "base_value": result.base, "reconstructed_logit": result.reconstructed,
            "absolute_error": result.error, "contributions": ranked, "top_features": ranked[:bundle.settings.top_k]}
