"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.
"""

from .mujoco import MujocoSimulator
try:
    from .isaacsim import IsaacSimSimulator
except ModuleNotFoundError as e:
    IsaacSimSimulator = None


def __getattr__(name):
    """Lazily expose the optional Genesis backend.

    ``genesis`` is an optional dependency (``sim_mode=mujoco_genesis`` only), and
    importing it spins up its runtime, so users of the ``mujoco`` / ``mujoco_isaac``
    modes must not pay for it just by importing ``simple.engines``.
    """
    if name == "GenesisSimulator":
        from .genesis import GenesisSimulator

        return GenesisSimulator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
