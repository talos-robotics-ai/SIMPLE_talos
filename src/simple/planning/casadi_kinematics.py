"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

CasADi forward kinematics for the H2 right upper-body chain.

Symbolic FK is built straight from the vendored cuRobo URDF rather than from a second
description, so the optimizer, cuRobo and MuJoCo all describe the same robot. The URDF is
the mimic-free variant, which is what makes a plain serial chain walk possible.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from simple.robots.h2_inspire import H2Inspire
from simple.utils import resolve_data_path

BASE_LINK = "pelvis"
TOOL_LINK = "right_palm_force_sensor"

#: The 10 DoF used to open the door: waist, right arm, right wrist.
#:
#: **The order is load-bearing.** It indexes the CasADi decision variable ``q`` and the
#: columns of every opening trajectory, so reordering it would silently change the
#: optimization problem. ``scripts/tests/test_h2_open_cnc_door.py`` pins it.
OPENING_CHAIN: Tuple[str, ...] = (
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

#: Wrist subset, which the task may rescale separately from the rest of the chain.
WRIST_JOINTS: Tuple[str, ...] = (
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

#: The opening chain without the wrist, in :data:`OPENING_CHAIN` order.
NON_WRIST_OPENING_JOINTS: Tuple[str, ...] = tuple(
    name for name in OPENING_CHAIN if name not in WRIST_JOINTS
)

ACTIVE_OPENING_JOINTS = OPENING_CHAIN
LOCKED_OPENING_JOINTS: Dict[str, float] = {}

#: The waist tilts are held near upright: the pelvis is fixed and there is no balance
#: controller, so leaning the torso is not something the plant can support.
WAIST_TILT_LIMIT = np.deg2rad(5.0)
OPENING_JOINT_LIMIT_OVERRIDES = {
    "waist_roll_joint": (-WAIST_TILT_LIMIT, WAIST_TILT_LIMIT),
    "waist_pitch_joint": (-WAIST_TILT_LIMIT, WAIST_TILT_LIMIT),
}


@dataclass(frozen=True)
class ChainJoint:
    name: str
    child_link: str
    joint_type: str
    xyz: np.ndarray
    rpy: np.ndarray
    axis: np.ndarray
    lower: float | None
    upper: float | None


@dataclass(frozen=True)
class OpeningKinematics:
    """Symbolic FK and joint bounds for the opening chain."""

    joint_names: Tuple[str, ...]
    lower: np.ndarray
    upper: np.ndarray
    forward: "object"  # ca.Function(q) -> position, rotation
    link_forward: Dict[str, "object"]  # link name -> ca.Function(q) -> transform


def default_urdf_path() -> str:
    """The vendored H2 cuRobo URDF, resolved against SIMPLE's data directory."""
    return resolve_data_path(H2Inspire.curobo_urdf_path)


def _vector(element: ET.Element | None, key: str, default: str) -> np.ndarray:
    value = default if element is None else element.get(key, default)
    return np.fromstring(value, sep=" ", dtype=float)


def _load_chain(urdf_path: Path) -> list[ChainJoint]:
    root = ET.parse(urdf_path).getroot()
    joints_by_child: Dict[str, ET.Element] = {}
    for joint in root.findall("joint"):
        child = joint.find("child")
        if child is not None:
            joints_by_child[child.get("link")] = joint

    elements: list[ET.Element] = []
    link = TOOL_LINK
    while link != BASE_LINK:
        if link not in joints_by_child:
            raise ValueError(f"No URDF chain from {BASE_LINK!r} to {TOOL_LINK!r}")
        joint = joints_by_child[link]
        elements.append(joint)
        link = joint.find("parent").get("link")
    elements.reverse()

    chain: list[ChainJoint] = []
    for joint in elements:
        origin = joint.find("origin")
        limit = joint.find("limit")
        chain.append(
            ChainJoint(
                name=joint.get("name"),
                child_link=joint.find("child").get("link"),
                joint_type=joint.get("type"),
                xyz=_vector(origin, "xyz", "0 0 0"),
                rpy=_vector(origin, "rpy", "0 0 0"),
                axis=_vector(joint.find("axis"), "xyz", "0 0 0"),
                lower=float(limit.get("lower")) if limit is not None else None,
                upper=float(limit.get("upper")) if limit is not None else None,
            )
        )
    return chain


def _rpy_rotation(rpy: np.ndarray):
    import casadi as ca

    roll, pitch, yaw = rpy
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return ca.DM(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _transform(rotation, translation: np.ndarray):
    import casadi as ca

    transform = ca.MX.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = ca.DM(translation)
    return transform


def _axis_angle(axis: np.ndarray, angle):
    import casadi as ca

    norm = float(np.linalg.norm(axis))
    if norm == 0.0:
        return ca.MX.eye(3)
    x, y, z = axis / norm
    skew = ca.DM([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    identity = ca.MX.eye(3)
    return identity + ca.sin(angle) * skew + (1.0 - ca.cos(angle)) * (skew @ skew)


#: Built symbolic chains, keyed by URDF path. The chain is a pure function of the URDF and
#: the joint list, and building it costs seconds, so it is shared across episodes. Nothing
#: about a solve is cached here -- only the symbolic model it is expressed in.
_KINEMATICS_CACHE: Dict[str, OpeningKinematics] = {}


def build_h2_opening_kinematics(
    urdf_path: str | Path | None = None, *, use_cache: bool = True
) -> OpeningKinematics:
    """Build symbolic FK and joint bounds for the 10-DoF opening chain.

    ``forward(q=...)`` returns the tool frame's ``position`` and ``rotation`` in the
    pelvis frame; ``link_forward[name](q=...)`` returns a full 4x4 for any link on the
    chain, which the self-collision constraints use.
    """
    import casadi as ca

    urdf_path = Path(urdf_path or default_urdf_path()).expanduser().resolve()
    if use_cache and str(urdf_path) in _KINEMATICS_CACHE:
        return _KINEMATICS_CACHE[str(urdf_path)]
    chain = _load_chain(urdf_path)
    joint_by_name = {joint.name: joint for joint in chain}
    missing = set(ACTIVE_OPENING_JOINTS) - joint_by_name.keys()
    if missing:
        raise ValueError(f"Opening joints missing from URDF chain: {sorted(missing)}")

    q = ca.MX.sym("q", len(ACTIVE_OPENING_JOINTS))
    q_by_name = dict(zip(ACTIVE_OPENING_JOINTS, ca.vertsplit(q)))
    transform = ca.MX.eye(4)
    link_transforms: Dict[str, "object"] = {BASE_LINK: transform}
    for joint in chain:
        transform = transform @ _transform(_rpy_rotation(joint.rpy), joint.xyz)
        if joint.joint_type in {"revolute", "continuous"}:
            if joint.name in q_by_name:
                angle = q_by_name[joint.name]
            elif joint.name in LOCKED_OPENING_JOINTS:
                angle = LOCKED_OPENING_JOINTS[joint.name]
            else:
                raise ValueError(f"Unlocked joint not configured for opening: {joint.name}")
            transform = transform @ _transform(_axis_angle(joint.axis, angle), np.zeros(3))
        elif joint.joint_type != "fixed":
            raise ValueError(f"Unsupported opening-chain joint type: {joint.joint_type}")
        link_transforms[joint.child_link] = transform

    forward = ca.Function(
        "h2_right_palm_fk",
        [q],
        [transform[:3, 3], transform[:3, :3]],
        ["q"],
        ["position", "rotation"],
    )
    link_forward = {
        link_name: ca.Function(f"h2_{link_name}_fk", [q], [link_transform], ["q"], ["transform"])
        for link_name, link_transform in link_transforms.items()
    }

    def _bound(name: str, index: int) -> float:
        return OPENING_JOINT_LIMIT_OVERRIDES.get(
            name, (joint_by_name[name].lower, joint_by_name[name].upper)
        )[index]

    lower = np.asarray([_bound(name, 0) for name in ACTIVE_OPENING_JOINTS], dtype=float)
    upper = np.asarray([_bound(name, 1) for name in ACTIVE_OPENING_JOINTS], dtype=float)
    kinematics = OpeningKinematics(ACTIVE_OPENING_JOINTS, lower, upper, forward, link_forward)
    if use_cache:
        _KINEMATICS_CACHE[str(urdf_path)] = kinematics
    return kinematics
