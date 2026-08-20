"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

Differentiable collision-sphere constraints for CasADi opening plans.

The spheres are the same ones cuRobo plans against -- ``h2_spheres.yml``, vendored with
the robot -- so the optimizer and the free-space planner agree about the robot's shape.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from simple.planning.casadi_kinematics import OpeningKinematics
from simple.robots.h2_inspire import H2Inspire
from simple.utils import resolve_data_path

#: Link pairs constrained during the opening. Only the torso/shoulder pairs: the arm
#: sweeps across the torso as the waist yaws to follow the sliding door, and that is the
#: contact the optimizer has to plan around. Constraining every pair would make the
#: problem far larger for pairs the motion never brings close.
DEFAULT_SELF_COLLISION_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("torso_link", "right_shoulder_roll_link"),
    ("torso_link", "right_shoulder_yaw_link"),
)


@dataclass(frozen=True)
class CollisionSphere:
    center: np.ndarray
    radius: float


def default_sphere_config_path() -> str:
    """The vendored H2 collision spheres, resolved against SIMPLE's data directory."""
    return resolve_data_path("robots/h2_inspire/curobo/h2_spheres.yml")


#: Parsed sphere sets, keyed by file. Immutable input data, read once.
_SPHERE_CACHE: Dict[str, Dict[str, Tuple[CollisionSphere, ...]]] = {}


def load_collision_spheres(
    path: str | Path | None = None,
) -> Dict[str, Tuple[CollisionSphere, ...]]:
    """Load cuRobo-compatible collision spheres by link name."""
    import yaml

    path = Path(path or default_sphere_config_path()).expanduser().resolve()
    if str(path) in _SPHERE_CACHE:
        return _SPHERE_CACHE[str(path)]
    with path.open(encoding="utf-8") as stream:
        document = yaml.safe_load(stream)
    sphere_data = document.get("collision_spheres")
    if not isinstance(sphere_data, dict):
        raise ValueError(f"Missing collision_spheres mapping in {path}")

    spheres = {
        link_name: tuple(
            CollisionSphere(center=np.asarray(entry["center"], dtype=float),
                            radius=float(entry["radius"]))
            for entry in entries
        )
        for link_name, entries in sphere_data.items()
    }
    _SPHERE_CACHE[str(path)] = spheres
    return spheres


def add_self_collision_constraints(
    opti,
    joint_position,
    kinematics: OpeningKinematics,
    spheres_by_link: Dict[str, Tuple[CollisionSphere, ...]],
    *,
    margin: float,
    pairs: Tuple[Tuple[str, str], ...] = DEFAULT_SELF_COLLISION_PAIRS,
) -> int:
    """Add squared sphere-distance constraints for selected robot link pairs."""
    import casadi as ca

    if margin < 0.0:
        raise ValueError("Self-collision margin cannot be negative")

    transforms: Dict[str, object] = {}
    for link_name in {link for pair in pairs for link in pair}:
        if link_name not in kinematics.link_forward:
            raise ValueError(f"No symbolic transform for collision link: {link_name}")
        if link_name not in spheres_by_link:
            raise ValueError(f"No collision spheres for link: {link_name}")
        transforms[link_name] = kinematics.link_forward[link_name](q=joint_position)["transform"]

    constraint_count = 0
    for first_link, second_link in pairs:
        first_transform, second_transform = transforms[first_link], transforms[second_link]
        for first in spheres_by_link[first_link]:
            first_center = first_transform[:3, :3] @ ca.DM(first.center) + first_transform[:3, 3]
            for second in spheres_by_link[second_link]:
                second_center = (
                    second_transform[:3, :3] @ ca.DM(second.center) + second_transform[:3, 3]
                )
                minimum_distance = first.radius + second.radius + margin
                opti.subject_to(ca.sumsqr(first_center - second_center) >= minimum_distance**2)
                constraint_count += 1
    return constraint_count


#: Right-hand links whose contact with the handle is the intentional grasp. Mirrors
#: :attr:`H2Inspire.RIGHT_HAND_CONTACT_LINKS` minus the wrist, which is not a finger.
RIGHT_HAND_CONTACT_LINKS = H2Inspire.RIGHT_HAND_CONTACT_LINKS
