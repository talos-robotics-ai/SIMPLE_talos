"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

Trajectory optimization for contact-constrained manipulation.

Separate from :mod:`simple.mp`, which wraps cuRobo for free-space motion planning: the
solvers here optimize a whole path against task constraints that cuRobo cannot express,
such as keeping a grasped tool frame on a prescribed Cartesian line.
"""

from .casadi_kinematics import OpeningKinematics, build_h2_opening_kinematics
from .h2_door_opening import OpeningPlan, plan_opening

__all__ = [
    "OpeningKinematics",
    "OpeningPlan",
    "build_h2_opening_kinematics",
    "plan_opening",
]
