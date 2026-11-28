"""Shared PyTorch classifier for the 115-feature N-BaIoT records."""

from torch import nn

from efids.config import ModelConfig


def build_model(settings: ModelConfig) -> nn.Sequential:
    """Build an MLP returning one unnormalized logit per class."""
    layers = []
    width = settings.input_dim
    for hidden in settings.hidden_dims:
        layers.extend([nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(settings.dropout)])
        width = hidden
    layers.append(nn.Linear(width, settings.output_dim))
    return nn.Sequential(*layers)
