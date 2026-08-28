"""Activation lookup, vendored from rsl-rl-lib (rsl_rl/utils/utils.py).

The vendored networks (`adapter.py`, `world_model.py`) need exactly this one function
from rsl-rl; vendoring it keeps `simple` free of an rsl-rl dependency at deploy time.
"""

from __future__ import annotations

import torch


def resolve_nn_activation(act_name: str) -> torch.nn.Module:
    """Resolve an activation module from its rsl-rl name."""
    act_dict = {
        "elu": torch.nn.ELU(),
        "selu": torch.nn.SELU(),
        "relu": torch.nn.ReLU(),
        "crelu": torch.nn.CELU(),
        "lrelu": torch.nn.LeakyReLU(),
        "tanh": torch.nn.Tanh(),
        "sigmoid": torch.nn.Sigmoid(),
        "softplus": torch.nn.Softplus(),
        "gelu": torch.nn.GELU(),
        "swish": torch.nn.SiLU(),
        "mish": torch.nn.Mish(),
        "identity": torch.nn.Identity(),
    }
    if act_name not in act_dict:
        raise ValueError(f"Invalid activation function '{act_name}'. Valid: {sorted(act_dict)}")
    return act_dict[act_name]
