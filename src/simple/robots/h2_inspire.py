"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

Unitree H2 with Inspire Hands.

The model lives in ``data/robots/h2_inspire`` and is self-contained (see its
``SOURCE.md`` for provenance). Every structural fact declared here was read back from that
MJCF rather than assumed from the public H2 description, and
``scripts/tests/test_h2_inspire.py`` pins all of it.

Model facts that differ from the G1 embodiments already in SIMPLE:

* **Fixed base.** The URDF root ``pelvis`` carries no free joint, and the MJCF builder
  merged it into the world body, so the pelvis geometry sits on the world and the robot is
  welded to whatever frame SIMPLE attaches it to. ``nq == nv == njnt == 55``; there is no
  floating-base state to synchronize.
* **Two actuator families.** The twelve leg joints are torque (``<motor>``) actuators, the
  other 31 are position (``<position>``) actuators. Actuator names are *not* joint names:
  they are ``<joint>_motor`` / ``<joint>_position``.
* **qpos order != actuator order.** The hand qpos indices interleave actuated and
  mimic-driven joints, so the two orders must never be assumed equal; every mapping here is
  by name.
* **Mimic-driven finger joints.** Each hand exposes six actuated joints; the six distal
  joints follow through MJCF ``equality`` constraints and must never appear in an action
  vector.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from simple.core.asset import VisualOverride
from simple.core.robot import CameraMount, Robot
from simple.core.controller import ControllerCfg
from simple.robots.controllers.qpos import PDJointPosControllerCfg
from simple.robots.protocols import Controllable, DualArm
from simple.robots.registry import RobotRegistry
from simple.utils import resolve_data_path

# --- joint groups, in the model's own naming -------------------------------------------
LEFT_LEG_JOINTS = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_roll_joint", "left_ankle_pitch_joint",
)
RIGHT_LEG_JOINTS = (
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_roll_joint", "right_ankle_pitch_joint",
)
WAIST_JOINTS = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
HEAD_JOINTS = ("head_pitch_joint", "head_yaw_joint")
LEFT_ARM_JOINTS = (
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
)
RIGHT_ARM_JOINTS = (
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)

#: The six independently actuated Inspire joints per hand.
INSPIRE_ACTUATED_SUFFIXES = (
    "thumb_1_joint", "thumb_2_joint", "index_1_joint",
    "middle_1_joint", "ring_1_joint", "little_1_joint",
)
#: Distal joints driven by MJCF equality constraints -- never action dimensions.
INSPIRE_MIMIC_SUFFIXES = (
    "thumb_3_joint", "thumb_4_joint", "index_2_joint",
    "middle_2_joint", "ring_2_joint", "little_2_joint",
)
LEFT_HAND_JOINTS = tuple(f"left_{suffix}" for suffix in INSPIRE_ACTUATED_SUFFIXES)
RIGHT_HAND_JOINTS = tuple(f"right_{suffix}" for suffix in INSPIRE_ACTUATED_SUFFIXES)
LEFT_HAND_MIMIC_JOINTS = tuple(f"left_{suffix}" for suffix in INSPIRE_MIMIC_SUFFIXES)
RIGHT_HAND_MIMIC_JOINTS = tuple(f"right_{suffix}" for suffix in INSPIRE_MIMIC_SUFFIXES)

LEG_JOINTS = LEFT_LEG_JOINTS + RIGHT_LEG_JOINTS
UPPER_BODY_JOINTS = (
    WAIST_JOINTS + HEAD_JOINTS + LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS
    + LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS
)
ACTUATED_JOINTS = LEG_JOINTS + UPPER_BODY_JOINTS
MIMIC_JOINTS = LEFT_HAND_MIMIC_JOINTS + RIGHT_HAND_MIMIC_JOINTS

#: Runtime PBR visuals, exported from ``h2_assets/H2_inspire_pbr.blend`` by
#: ``tools/export_h2_inspire_pbr_glb.py``. One GLB per MuJoCo body, each expressed in that
#: body's own frame, so the runtime override is ``T_world_body @ identity``.
#:
#: The manifest is read rather than transcribed: 56 hand-written entries would be 56 chances
#: for the declaration to drift from what was actually exported.
PBR_VISUAL_MANIFEST = "robots/h2_inspire/visual_pbr/manifest.json"

#: MuJoCo merges a fixed-base robot's root into the world body when its MJCF is attached to
#: a frame, so the pelvis has no body of its own and ``world`` never moves. Its visual is
#: therefore anchored to the robot's *placement* instead, which only the caller knows --
#: hence the ``base_pose`` argument below. Everything else rides a real body.
PBR_ROOT_BODY = "world"

_PBR_CACHE: List[Dict[str, Any]] | None = None


def _pbr_manifest() -> List[Dict[str, Any]]:
    """The exported visual manifest, read once."""
    global _PBR_CACHE
    if _PBR_CACHE is None:
        import json

        with open(resolve_data_path(PBR_VISUAL_MANIFEST)) as handle:
            _PBR_CACHE = json.load(handle)["bodies"]
    return _PBR_CACHE


def pbr_visual_overrides(base_pose=None) -> Tuple[VisualOverride, ...]:
    """Render replacements for the H2 + Inspire visuals.

    Args:
        base_pose: ``(position, quaternion_wxyz)`` the robot is attached at. Supplying it
            adds the pelvis, which has no MuJoCo body of its own; omitting it returns only
            the overrides that ride a real body and are therefore correct at any placement.

    Every entry carries an identity offset: the GLBs are already body-local, so the runtime
    composes ``T_world_body @ identity``. Nothing here bakes a world pose into an asset.
    """
    overrides = []
    for entry in _pbr_manifest():
        if entry["mujoco_body"] == PBR_ROOT_BODY:
            if base_pose is None:
                continue
            position, quaternion = base_pose
            overrides.append(VisualOverride(
                body=PBR_ROOT_BODY, path=entry["glb"],
                pos=tuple(float(v) for v in position),
                quat=tuple(float(v) for v in quaternion)))
            continue
        overrides.append(VisualOverride(
            body=entry["mujoco_body"], path=entry["glb"],
            pos=tuple(entry["local_pos"]), quat=tuple(entry["local_quat_wxyz"])))
    return tuple(overrides)


#: Default upper-body pose; everything else rests at zero.
ARMS_DOWN: Dict[str, float] = {
    "left_shoulder_pitch_joint": 0.0,
    # Enough outward roll for the bent-elbow hand to clear the left hip under torso yaw.
    "left_shoulder_roll_joint": 0.25,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": 1.5707963267948966,
    "left_wrist_roll_joint": 0.0,
    "left_wrist_pitch_joint": 0.0,
    "left_wrist_yaw_joint": 0.0,
    "right_shoulder_pitch_joint": 0.0,
    "right_shoulder_roll_joint": -0.075,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": 1.5707963267948966,
    "right_wrist_roll_joint": 0.0,
    "right_wrist_pitch_joint": 0.0,
    "right_wrist_yaw_joint": 0.0,
}

#: Fully closed commands for the six actuated joints of one hand.
CLOSED_HAND: Dict[str, float] = {
    "thumb_1_joint": 1.1641,
    "thumb_2_joint": 0.5864,
    "index_1_joint": 1.4381,
    "middle_1_joint": 1.4381,
    "ring_1_joint": 1.4381,
    "little_1_joint": 1.4381,
}
OPEN_HAND: Dict[str, float] = {joint: 0.0 for joint in INSPIRE_ACTUATED_SUFFIXES}

#: Palm frame relative to its wrist link, composed from the two fixed URDF joints
#: ``*_base_joint`` and ``*_palm_force_sensor_joint`` (the MJCF merged both links away).
#: The right entry is exactly the MJCF site ``right_palm_site``; the left one has no site.
PALM_OFFSET_IN_WRIST = {
    "right": ((0.1611, 0.012296, 0.00036819), (0.499999, -0.500001, -0.500003, -0.499997)),
    "left": ((0.1611, 0.012296, -0.00036819), (0.5, 0.5, -0.5, 0.5)),
}


@RobotRegistry.register("h2_inspire")
class H2Inspire(Controllable, DualArm, Robot):
    """Unitree H2 with Inspire Hands, fixed base."""

    uid: str = "h2_inspire"
    label: str = "Unitree H2 + Inspire Hands"

    mjcf_path: str = "robots/h2_inspire/h2_inspire.xml"
    #: cuRobo configuration, committed in SIMPLE's own schema.
    robot_cfg: Any = "robots/h2_inspire/curobo/h2_curobo.yml"
    curobo_urdf_path: str = "robots/h2_inspire/h2_inspire_curobo.urdf"
    #: No Isaac Sim USD exists for this embodiment; mujoco / mujoco_genesis only.
    usd_path: str | None = None

    #: Kinematic root. Present in the URDF; merged into the MJCF world body, so the robot
    #: is fixed at the frame SIMPLE attaches it to and has no floating-base state.
    base_link: str = "pelvis"
    is_fixed_base: bool = True

    # joint groups
    left_leg_joints = LEFT_LEG_JOINTS
    right_leg_joints = RIGHT_LEG_JOINTS
    waist_joints = WAIST_JOINTS
    head_joints = HEAD_JOINTS
    left_arm_joints = LEFT_ARM_JOINTS
    right_arm_joints = RIGHT_ARM_JOINTS
    left_hand_joints = LEFT_HAND_JOINTS
    right_hand_joints = RIGHT_HAND_JOINTS
    left_hand_mimic_joints = LEFT_HAND_MIMIC_JOINTS
    right_hand_mimic_joints = RIGHT_HAND_MIMIC_JOINTS
    #: Torque-actuated; locomotion is out of scope, they are held by the scene instead.
    leg_joints = LEG_JOINTS
    #: Position-actuated joints: what a manipulation policy commands.
    position_controlled_joints = UPPER_BODY_JOINTS
    joints_names = list(ACTUATED_JOINTS)
    mimic_joints = MIMIC_JOINTS

    dof: int = len(ACTUATED_JOINTS)              # 43 actuators
    arm_dof: int = len(LEFT_ARM_JOINTS)          # 7 per arm
    hand_dof: int = len(LEFT_HAND_JOINTS)        # 6 actuated per hand

    # end effectors
    LEFT_ARM_EE_LINK: str = "left_wrist_yaw_link"
    RIGHT_ARM_EE_LINK: str = "right_wrist_yaw_link"
    left_palm_link: str = "left_wrist_yaw_link"
    right_palm_link: str = "right_wrist_yaw_link"
    #: cuRobo tool frame (a URDF link merged into the wrist in the MJCF).
    curobo_tool_frame: str = "right_palm_force_sensor"
    #: MuJoCo site coinciding with that tool frame.
    right_palm_site: str = "right_palm_site"
    palm_offset_in_wrist = PALM_OFFSET_IN_WRIST

    init_joint_states: Dict[str, float] = {
        **{joint: 0.0 for joint in ACTUATED_JOINTS},
        **ARMS_DOWN,
    }
    joint_limits: Dict[str, Tuple[float, float]] = {}

    #: Manipulation controller: the 31 position-actuated joints. The legs stay torque
    #: actuated and are not part of the action space (no locomotion controller yet).
    controller_cfg: ControllerCfg = PDJointPosControllerCfg(
        joint_names=list(UPPER_BODY_JOINTS),
        init_qpos=[
            {**{joint: 0.0 for joint in UPPER_BODY_JOINTS}, **ARMS_DOWN}[joint]
            for joint in UPPER_BODY_JOINTS
        ],
    )

    #: Head-camera mount point, exactly as the URDF states it: a fixed ``camera`` link on
    #: ``head_yaw_link`` at ``xyz="0.08667 0.03 0.0099" rpy="0 0 0"``. The MJCF merged that
    #: link away and defines no ``<camera>``.
    #:
    #: **The position is real; the calibration is not.** The URDF gives no optical-frame
    #: convention (its rpy is identity, so the mount inherits the link axes) and no
    #: intrinsics -- no resolution, no fx/fy/cx/cy, no distortion. The quaternion below is
    #: therefore the URDF's identity, not a verified camera orientation, and nothing has
    #: been invented to fill the gap. Validate against the real robot before using this for
    #: anything that depends on where the camera actually looks; a task can meanwhile use a
    #: world-mounted (``eye_on_base``) view, as ``scripts/h2_genesis_check.py`` does.
    camera_mounts: Dict[str, CameraMount] = {
        "eye_in_head": CameraMount("head_yaw_link", (0.08667, 0.03, 0.0099), (1.0, 0.0, 0.0, 0.0)),
    }
    #: Set once the head camera's optical frame and intrinsics are measured.
    head_camera_calibrated: bool = False

    visulize_spheres: bool = False

    def __init__(self) -> None:
        super().__init__(self.uid, self.dof)
        self.joint_names = list(ACTUATED_JOINTS)
        self.joints: Dict[str, Any] = {}
        self.actuators: Dict[str, Any] = {}
        self.command = None

    # -- naming ------------------------------------------------------------------------

    @classmethod
    def actuator_name(cls, joint_name: str) -> str:
        """MuJoCo actuator driving a joint. Legs are ``<motor>``, everything else position."""
        if joint_name in LEG_JOINTS:
            return f"{joint_name}_motor"
        if joint_name in UPPER_BODY_JOINTS:
            return f"{joint_name}_position"
        raise KeyError(f"[h2_inspire] '{joint_name}' is not an actuated joint")

    @classmethod
    def hand_joints(cls, side: str) -> Tuple[str, ...]:
        return LEFT_HAND_JOINTS if side == "left" else RIGHT_HAND_JOINTS

    @classmethod
    def hand_target(cls, side: str, closed: bool) -> Dict[str, float]:
        """Open/closed command for one hand, keyed by full joint name."""
        source = CLOSED_HAND if closed else OPEN_HAND
        return {f"{side}_{suffix}": value for suffix, value in source.items()}

    def mjcf(self) -> str:
        return resolve_data_path(self.mjcf_path)

    #: Links of the right hand that make contact when grasping. Not cuRobo kinematics --
    #: kept here so a grasp planner can name them without re-reading the model.
    RIGHT_HAND_CONTACT_LINKS: Tuple[str, ...] = (
        "right_base_link",
        "right_palm_force_sensor",
        "right_thumb_1", "right_thumb_2", "right_thumb_3", "right_thumb_4",
        "right_index_1", "right_index_2",
        "right_middle_1", "right_middle_2",
        "right_ring_1", "right_ring_2",
        "right_little_1", "right_little_2",
    )

    @classmethod
    def curobo_robot_cfg(cls) -> Dict[str, Any]:
        """The committed cuRobo configuration, with its asset paths made absolute.

        The file is already in the schema SIMPLE's cuRobo build reads, so nothing about it
        is rewritten here. Only ``external_asset_path`` / ``external_robot_configs_path``
        are resolved, which is how every SIMPLE robot points cuRobo at the data directory.
        """
        from simple.utils import load_yaml

        config = load_yaml(resolve_data_path(cls.robot_cfg))["robot_cfg"]
        kinematics = config["kinematics"]
        for key in ("external_asset_path", "external_robot_configs_path"):
            kinematics[key] = resolve_data_path(kinematics[key])
        return config

    # -- Controllable ------------------------------------------------------------------

    def setup_control(self, mjData, mjModel, **kwargs) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Bind joint and actuator handles by name (never by index)."""
        self.joints = {name: mjData.joint(name) for name in ACTUATED_JOINTS}
        self.actuators = {
            name: mjData.actuator(self.actuator_name(name)) for name in ACTUATED_JOINTS
        }
        self.mjmodel, self.mjdata = mjModel, mjData

        self.controller.set_initial_qpos(self.actuators, self.joints)

        if not self.joint_limits:
            for name, joint in self.joints.items():
                low, high = mjModel.jnt_range[joint.id]
                self.joint_limits[name] = (float(low), float(high))
        return self.joints, self.actuators

    def get_robot_qpos(self) -> Dict[str, float]:
        """Actuated joint positions. Mimic-driven finger joints are deliberately excluded."""
        return {name: float(joint.qpos[0]) for name, joint in self.joints.items()}

    def get_mimic_qpos(self) -> Dict[str, float]:
        """Constraint-driven finger joints, for diagnostics only."""
        return {name: float(self.mjdata.joint(name).qpos[0]) for name in MIMIC_JOINTS}

    def get_actuators_action(self) -> Dict[str, float]:
        return {name: float(actuator.ctrl[0]) for name, actuator in self.actuators.items()}

    def apply_action(self, action_cmd) -> Dict[str, float]:
        """Write position targets for the commanded joints.

        Accepts an :class:`~simple.core.action.ActionCmd` carrying ``target_qpos`` (a
        joint-name -> position mapping) and, optionally, ``eef_state`` with ``"open_eef"`` /
        ``"close_eef"`` per side. Only position-actuated joints can be commanded; asking for
        a leg or a mimic-driven joint raises instead of silently doing nothing.
        """
        targets: Dict[str, float] = dict(getattr(action_cmd, "parameters", None) and
                                         action_cmd["target_qpos"] or {})
        eef_state = action_cmd["eef_state"] if hasattr(action_cmd, "__getitem__") else None
        for key, state in (eef_state or {}).items():
            side = "left" if "left" in key else "right"
            targets.update(self.hand_target(side, closed=str(state).startswith("close")))

        unknown = set(targets) - set(self.position_controlled_joints)
        if unknown:
            raise KeyError(
                f"[h2_inspire] cannot command {sorted(unknown)}: only the position-actuated "
                "joints are controllable (legs are torque actuated, distal finger joints "
                "follow MJCF equality constraints)"
            )
        for name, value in targets.items():
            self.actuators[name].ctrl = value
        return targets

    def set_joint_torques(self, torques: Dict[str, float]) -> None:
        """Direct torque write for the leg motors (used to hold the base while testing)."""
        unknown = set(torques) - set(LEG_JOINTS)
        if unknown:
            raise KeyError(f"[h2_inspire] {sorted(unknown)} are not torque-actuated joints")
        for name, value in torques.items():
            self.actuators[name].ctrl = value

    def reset(self, **kwargs) -> None:
        self.command = None
