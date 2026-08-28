"""Vendored talos_walk inference stack for the H2 AnyAdapter walking policy.

Every module here is copied from the ``talos_walk`` training repository at commit
``f270b7e7c8ab644b13c6e63a9052f0f67e8ffa2d`` with ONLY these changes:

* imports rewritten package-relative (``talos.core.bezier`` -> ``.bezier`` etc.),
* ``rsl_rl`` imports replaced by the vendored ``nets_util.resolve_nn_activation``,
* ``adapter.AdapterActor`` (the rsl-rl training wrapper) dropped -- deploy builds
  ``AdapterNet`` directly from the checkpoint's ``actor_state_dict``.

Nothing else was edited; keep it that way so the files stay diffable against upstream.
The stack is torch + numpy + yaml only -- no Genesis, no rsl-rl, no pinocchio.

    bezier.py / mirror.py / gait.py   half-periodic HZD gait schema + YAML codec
    gait_library.py                   TorchGaitLibrary: velocity-blended gait reference
    kinematics.py                     batched FK over the exported MJCF tree (kintree.npz)
    canonical.py                      frame-canonicalized error helpers (fd_* used here)
    gt.py                             GtAssembler: dense reference target (FK of q_des)
    phi.py                            PhiWalk: the AMO lower-body residual MLP
    adapter.py                        ConvHistoryEncoder + AdapterNet (the actor trunk)
    world_model.py                    WorldModel: predicts the next proprioceptive state
    nets_util.py                      resolve_nn_activation (vendored from rsl-rl-lib)

Consumed by :mod:`simple.robots.policy.H2AnyAdapter_Policy`.
"""

from .adapter import AdapterNet, ConvHistoryEncoder
from .gait_library import TorchGaitLibrary
from .gt import GtAssembler
from .kinematics import RobotKinematics
from .phi import PhiWalk
from .world_model import WorldModel, world_dims

__all__ = [
    "AdapterNet",
    "ConvHistoryEncoder",
    "TorchGaitLibrary",
    "GtAssembler",
    "RobotKinematics",
    "PhiWalk",
    "WorldModel",
    "world_dims",
]
