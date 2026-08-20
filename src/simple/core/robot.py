"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.
"""
from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .controller import Controller
    from simple.core.controller import ControllerCfg

from typing import Dict, List
from dataclasses import dataclass, field
# from simple.core.actor import Actor
import numpy as np
import transforms3d as t3d
# from simple.mp.curobo import CuRoboPlanner


@dataclass(frozen=True)
class CameraMount:
    """Where a camera rides on the embodiment, in the *physics model's* link naming.

    SIMPLE cameras are specified per task (resolution, intrinsics, offset), but *what they
    are bolted to* is a property of the robot, so it belongs here rather than in a task or
    in a renderer. Isaac Sim parents the camera prim to a link; MuJoCo needs the same
    information as a body-mounted ``<camera>``, and the Genesis backend then simply reads
    the resulting world transform out of MuJoCo.

    Note that the link names used by the Isaac USD and by the MuJoCo MJCF of the same robot
    generally differ (e.g. the Franka hand is ``fr3_hand`` in USD and ``hand`` in MJCF), so
    ``parent_link`` is the **MuJoCo body name**.

    The camera's own offset (``CameraEntity.pose``) is composed on top of the mount the way
    SIMPLE has always composed it: translations add in the parent-link frame and rotations
    multiply. Keeping that convention preserves the existing extrinsics, including the
    stereo baseline that ``Layout.add_camera`` bakes into the right eye's position.
    """

    parent_link: str
    position: tuple = (0.0, 0.0, 0.0)
    quaternion: tuple = (1.0, 0.0, 0.0, 0.0)  # wxyz, SIMPLE camera axes (+X forward, +Z up)


class Robot: #(Actor)
    uid: str
    label: str
    dof: int

    FRANKA_FINGER_LENGTH: float
    robot_cfg: dict | str

    curobo_usd: str
    mjcf_path: str
    usd_path: str

    robot_ns: str
    hand_prim_path: str

    eef_link_name: str
    eef_prim_path: str
    # eef_prim_path: str

    robot_eef_offset: float

    # TODO merge into single config
    # wrist_cam_link: str
    wrist_camera_orientation: List[float]

    joint_names: List[str]
    init_joint_states: dict[str, float]
    joint_limits: dict[str, tuple[float, float]] = {}
    # supported_controllers: dict[str, ControllerCfg]
    controller_cfg: ControllerCfg

    visulize_spheres : bool

    # pregrasp_distance: List[float] = [0.05, 0.08]

    def __init__(
        self,
        uid: str,
        dof: int,
    ) -> None:
        self.uid = uid
        self.dof = dof
        # self.kin_model = None # lazy init
        self.planner = None
        self.ik_solver = None

    #: Camera mounts of this embodiment, keyed by ``"<mount>"`` or ``"<mount>:<side>"``
    #: (e.g. ``"eye_in_hand:left"``). Robots that do not declare any fall back to the
    #: ``wrist_cam_link`` / ``head_cam_link`` names when those exist as MuJoCo bodies.
    camera_mounts: Dict[str, "CameraMount"] = {}

    def camera_mount(self, cam_name: str, mount: str) -> "CameraMount | None":
        """Resolve the mount for one layout camera.

        Looked up by camera name first (``"wrist_left"``), then by mount type and side
        (``"eye_in_hand:left"``), then by mount type alone. Side is taken from the camera
        name, matching the convention the Isaac backend already uses. ``None`` means the
        camera is not attached to the embodiment (e.g. ``eye_on_base`` world cameras).
        """
        mounts = self.camera_mounts
        if cam_name in mounts:
            return mounts[cam_name]
        side = "left" if "left" in cam_name else "right"
        return mounts.get(f"{mount}:{side}") or mounts.get(mount)

    def jname_mujoco_to_isaac(self, mujoco_joint_name) -> str:
        """Map mujoco joint name to robot joint name."""
        return mujoco_joint_name
    
    def fk(self, qpos):
        raise NotImplementedError("fk not implemented")

    def ik(self, p, q, current_joint = None):
        raise NotImplementedError("ik not implemented")
    
    def reset(self, **kwargs):
        """Reset the robot to initial state."""
        ...
