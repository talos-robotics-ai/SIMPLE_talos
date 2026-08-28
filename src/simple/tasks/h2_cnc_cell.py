"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

The H2 in the MC70 work cell, door already open.

    H2CNCCellTask            scene: H2Inspire + the whole cell, cameras, placement
        -> H2CNCCellController   holds the pose and keeps the door passive
        -> MuJoCo                the only physics authority

This is a **scene**, not a manipulation policy. It stands the cell up exactly as
``completeScene/scene_complete.blend`` describes it -- MC70 at ``MC70_frame``, the work
table and vise where the Blender scene jogged them, the Brembo at ``BRAKE_frame``, the
workbench and its pad -- and leaves the door open and free to move. What an agent then
does in that cell is a separate question; ``scripts/validate_h2_cnc_cell.py`` is what
checks the scene itself.

Where everything reuses :mod:`simple.tasks.h2_open_cnc_door`
------------------------------------------------------------

The task subclasses :class:`~simple.tasks.h2_open_cnc_door.H2OpenCNCDoorTask` and replaces
only :meth:`_build_layout`. Everything about the door comes along untouched: the action and
observation spaces, the ``door_slide``-in-state convention, the head camera and its gaze,
the robot's placement *relative to the machine*, and the actuator handling below. The
model behind it, ``data/assets/mc70_cell/mc70_cell.xml``, carries the vendored MC70's door
body, joint, actuator, collision geoms, handle site and contact exclusion verbatim.

Two things this scene does differently
--------------------------------------

**The door starts open.** ``door_slide`` is initialised to the full 0.8 m of its travel
through the asset's ``articulate_init_joint_qpos``, which the MuJoCo engine applies while
the scene is built. The joint itself is untouched, so the door is still the same
articulated prismatic slide it was -- it can be pushed, pulled or driven from where it
starts.

**The door is passive, so it stays open.** The MC70 ships a position actuator on
``door_slide`` with ``kp = 500``; left alone, its ``ctrl = 0`` default would drive the door
shut the moment the episode starts, which is the one thing this scene must not do. The
controller zeroes the actuator's gain and bias exactly the way
:class:`~simple.tasks.h2_open_cnc_door.H2DoorOpeningController` does -- the actuator is
still there for a caller that wants to command the door, it simply produces no force until
someone asks it to.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import transforms3d as t3d

from simple.assets.asset_manager import AssetManager
from simple.assets.mc70 import DOOR_ACTUATOR, DOOR_JOINT
from simple.assets.mc70_cell import (
    BRAKE_BODY, MC70CellAsset, cell_geometry, door_open_qpos,
)
from simple.core.actor import Light
from simple.core.layout import Layout
from simple.core.types import Pose
from simple.dr.manager import DRManager
from simple.sensors.config import CameraCfg
from simple.tasks.h2_open_cnc_door import (
    HEAD_CAMERA_FAR, HEAD_CAMERA_FOV, HEAD_CAMERA_NEAR, HEAD_CAMERA_PITCH, NOMINAL_LIGHTS,
    ROBOT_POSITION_IN_MACHINE, ROBOT_QUATERNION, STATE_JOINTS, H2OpenCNCDoorTask,
)
from simple.tasks.registry import TaskRegistry

#: How far open the door starts, as a fraction of ``door_slide``'s 0-0.8 m travel. Fully
#: open: the Blender scene draws the door shut, so "open" is this scene's own statement
#: rather than something measured off the .blend, and there is no reason to stop short.
DOOR_OPEN_FRACTION = 1.0

#: The cell is a fixed scene, so an episode is only as long as a caller needs to look at
#: it. Short next to the door-opening task's 2200, which is sized by the opening physics.
MIN_EPISODE_STEPS = 300

#: World-mounted overview, in world (= Blender) coordinates: back and above the operator
#: side, wide enough to hold the whole cell -- machine, open door, robot, workbench and pad
#: -- in one frame. Debugging and scene review only; the policy view is ``head``.
EXTERNAL_CAMERA_POSITION = (-0.6, -1.0, 3.6)
EXTERNAL_CAMERA_EULERS = (0.0, np.deg2rad(23.0), np.deg2rad(42.0))
EXTERNAL_CAMERA_FOV = np.deg2rad(65.0)


def _compose(position, quaternion, local_position, local_quaternion):
    """``T_world_parent @ T_parent_local`` for a position/quaternion pair."""
    rotation = t3d.quaternions.quat2mat(np.asarray(quaternion, dtype=float))
    world_position = np.asarray(position, dtype=float) + rotation @ np.asarray(
        local_position, dtype=float)
    world_quaternion = t3d.quaternions.qmult(np.asarray(quaternion, dtype=float),
                                             np.asarray(local_quaternion, dtype=float))
    return world_position, world_quaternion


class _CellScene:
    """The ground reference the engine reads ``scene.table`` off.

    The cell has no tabletop -- everything stands on the floor, and
    ``keep_ground_at_world_origin`` pins the ground plane at z = 0, which is exactly where
    the Blender scene puts it. This box only exists because the engine dereferences
    ``layout.scene.table`` unconditionally; it is parked well clear of the cell and flush
    with the ground, so it obstructs nothing and shows nothing.
    """

    def __init__(self) -> None:
        self.uid = "mc70_cell"
        from simple.assets.primitive import Box

        self.table = Box(size=[0.6, 0.6, 0.1], position=[-3.0, -3.0, -0.05],
                         quaternion=[1.0, 0.0, 0.0, 0.0])


class H2CNCCellController:
    """Holds the robot still and keeps the door where the scene put it.

    Deliberately minimal. The cell is a scene, so the only thing that *must* happen every
    episode is neutralising the door actuator -- see the module docstring. Everything else
    is left to whatever agent is driving.
    """

    def __init__(self, task: "H2CNCCellTask", model, data, *, verbose: bool = False) -> None:
        self.task = task
        self.model = model
        self.data = data
        self.verbose = verbose
        self._door_qpos_address = int(model.joint(DOOR_JOINT).qposadr[0])
        self._door_dof_address = int(model.joint(DOOR_JOINT).dofadr[0])
        self.make_door_passive()
        self.reopen_door()
        self.initial_door_position = self.door_position

    def make_door_passive(self) -> None:
        """Zero the door actuator's gain and bias so it produces no force.

        Same treatment :class:`~simple.tasks.h2_open_cnc_door.H2DoorOpeningController`
        gives it, and for the same reason: the actuator exists so the asset is usable on
        its own, but a scene that starts with the door open cannot have a position
        actuator holding ``ctrl = 0`` and dragging it shut.
        """
        actuator = int(self.model.actuator(DOOR_ACTUATOR).id)
        self.model.actuator_gainprm[actuator, :] = 0.0
        self.model.actuator_biasprm[actuator, :] = 0.0
        self.data.ctrl[actuator] = 0.0

    def reopen_door(self) -> None:
        """Put the door back exactly where the scene asked for it.

        The environment settles the freshly compiled model for one render step *before* it
        builds a controller, and until :meth:`make_door_passive` runs the position actuator
        is still live with ``ctrl = 0`` -- so the door creeps a few millimetres shut during
        that one step. Re-asserting the initial position here, once nothing can pull on it
        any more, is what makes "the door starts open" true at the first observation rather
        than nearly true.
        """
        import mujoco

        self.data.qpos[self._door_qpos_address] = float(self.task.door_initial_qpos)
        self.data.qvel[self._door_dof_address] = 0.0
        mujoco.mj_forward(self.model, self.data)

    @property
    def door_position(self) -> float:
        return float(self.data.qpos[self._door_qpos_address])

    #: The cell has no lifecycle to fail out of and nothing to wait for, so an episode is
    #: "complete" from the first step and only ever ends by running out of steps.
    done: bool = False
    episode_complete: bool = True

    def state(self) -> np.ndarray:
        """Proprioception, in the parent task's order: actuated joints, then the door."""
        return np.asarray(
            [float(self.data.joint(name).qpos[0]) for name in STATE_JOINTS],
            dtype=np.float32,
        )

    def info(self) -> Dict[str, Any]:
        return {"door_position": self.door_position,
                "door_initial_position": float(self.task.door_initial_qpos)}

    def substep(self) -> None:
        """Nothing to command: the scene holds itself."""

    def step(self, action=None) -> None:
        self.substep()


@TaskRegistry.register("h2_cnc_cell_mp")
class H2CNCCellTask(H2OpenCNCDoorTask):
    """H2 + the MC70 work cell, built from the Blender scene.

    Deterministic by construction: every pose comes from ``cell_geometry.json``, which was
    written out of the .blend, and the DR manager holds no randomizers.
    """

    uid: str = "h2_cnc_cell_mp"
    label: str = "H2 MC70 Work Cell"
    description: str = (
        "The MC70 with its door open, a Brembo caliper in the vise, and a workbench.")

    metadata: Dict[str, Any] = {
        "physics_dt": 0.002,
        "render_hz": 30,
        "dr_level": 0,
        "version": 1.0,
        "need_gravity": False,
        "max_episode_steps": MIN_EPISODE_STEPS,
        "success_criteria": 0.5,
    }

    #: The Blender scene stands everything on z = 0, which is where this puts the ground.
    keep_ground_at_world_origin = True

    #: This is a scene, not a demonstration source, so there is no motion-planning agent
    #: to name. Clearing the parent's pointer keeps the datagen CLI from loading the
    #: door-opening agent against a door that is already open.
    agent_cls: str | None = None

    def __init__(self, width: int = 640, height: int = 360, *,
                 dr: DRManager | None = None, split: str | None = None,
                 render_hz: int | None = None, dr_level: int | None = None,
                 physics_dt: float | None = None, max_episode_steps: int | None = None,
                 seed: int | None = None, enable_debug_camera: bool = True,
                 door_open_fraction: float = DOOR_OPEN_FRACTION, **kwargs: Any) -> None:
        self.door_open_fraction = float(door_open_fraction)
        super().__init__(width=width, height=height, dr=dr, split=split,
                         render_hz=render_hz, dr_level=dr_level, physics_dt=physics_dt,
                         max_episode_steps=max_episode_steps, seed=seed,
                         physical_probe=False,
                         enable_debug_camera=enable_debug_camera, **kwargs)

    # -- scene ---------------------------------------------------------------------------

    def _build_layout(self) -> None:
        """Stand the cell up. Nothing here is sampled; every number comes from the .blend."""
        width, height = self._width, self._height
        geometry = cell_geometry()
        self.cell_geometry = geometry
        self.frames = geometry["frames"]

        self.robot = self._make_robot()
        self.door_initial_qpos = door_open_qpos(self.door_open_fraction)
        self.mc70: MC70CellAsset = AssetManager.create(
            "mc70_cell:mc70_cell",
            articulate_init_joint_qpos={DOOR_JOINT: self.door_initial_qpos},
        )

        layout = Layout()
        layout.add_robot(self.robot)
        layout.add_articulated_object("articulated", self.mc70)

        # Where the machine has to stand for its CAD coordinates to land on the Blender
        # scene. Solved once when the asset was generated -- out of the model's own body
        # transform and the CAD origin -- rather than measured here.
        placement = geometry["mc70_placement"]
        self.machine_position = np.asarray(placement["position"], dtype=float)
        self.machine_quaternion = np.asarray(placement["quaternion"], dtype=float)
        layout.actors["articulated"].pose = Pose(
            position=self.machine_position.tolist(),
            quaternion=self.machine_quaternion.tolist(),
        )
        # Kept for the parent's ``state_dict``, which reports the machine's offset.
        self._machine_shift = -np.asarray(self.mc70.machine_offset, dtype=float)

        # The robot keeps the pose it has in the door-opening task -- the same stance in
        # front of the same door -- carried into cell coordinates through the machine
        # placement, so the relationship the door task validated is preserved exactly.
        self.robot_world_position, self.robot_world_quaternion = _compose(
            self.machine_position, self.machine_quaternion,
            ROBOT_POSITION_IN_MACHINE, ROBOT_QUATERNION,
        )
        layout.actors["robot"].pose = Pose(
            position=self.robot_world_position.tolist(),
            quaternion=list(self.robot_world_quaternion),
        )
        if self.pbr_robot_visuals:
            layout.actors["robot"].visual_overrides = self._robot_visual_overrides()

        self._add_brake(layout)

        scene = _CellScene()
        layout.add_primitive("table", scene.table)
        layout.scene = scene

        self._add_lights(layout)
        self._add_cameras(layout, width, height)
        self._layout = layout

    def _add_brake(self, layout: Layout) -> None:
        """The Brembo, at ``BRAKE_frame``: the one thing in the cell that can move.

        An ``ObjectActor``, so the engine builds it the way it builds every mesh object --
        convex pieces and a free joint. The workbench, its pad and the CNC's work table
        are *not* actors: they never move, so they are welded bodies of the cell model
        instead, which is also what gives them their own render meshes.
        """
        brake = AssetManager.create(f"cell_object:{BRAKE_BODY}")
        layout.add_object("brake", brake)
        self.brake_pose = self._frame_pose("BRAKE_frame")
        layout.actors["brake"].pose = self.brake_pose

    @property
    def pad_offset_in_bench(self) -> np.ndarray:
        """``PAD_frame`` relative to ``BANCOTOP_frame``. Both carry identity rotation.

        The .blend parents ``PAD_frame`` to ``BANCOTOP_frame``, so this offset is what the
        scene actually specifies about the pad; the model builds the pad body from it, and
        this is where the validation script checks it.
        """
        bench = np.asarray(self.frames["BANCOTOP_frame"]["position"], dtype=float)
        pad = np.asarray(self.frames["PAD_frame"]["position"], dtype=float)
        return pad - bench

    def _frame_pose(self, name: str) -> Pose:
        frame = self.frames[name]
        return Pose(position=list(frame["position"]), quaternion=list(frame["quaternion"]))

    def _add_lights(self, layout: Layout) -> None:
        """The door task's key/fill rig, unchanged: same scene, same lighting."""
        for spec in NOMINAL_LIGHTS:
            light = Light(uid=spec["uid"], type="directional")
            light.light_direction = tuple(float(v) for v in spec["direction"])
            light.light_intensity = float(spec["intensity"])
            light.light_color = (1.0, 1.0, 1.0)
            layout.add_light(light)

    def _add_cameras(self, layout: Layout, width: int, height: int) -> None:
        layout.add_camera(
            "head",
            CameraCfg(
                uid="h2_head", mount="eye_in_head", width=width, height=height,
                fov=HEAD_CAMERA_FOV, near=HEAD_CAMERA_NEAR, far=HEAD_CAMERA_FAR,
                focal_length=1.88,
                pose=dict(position=[0.0, 0.0, 0.0],
                          eulers=[0.0, HEAD_CAMERA_PITCH, 0.0]),
            ),
        )
        if self.enable_debug_camera:
            layout.add_camera(
                "external",
                CameraCfg(
                    uid="cell_external", mount="eye_on_base", width=width, height=height,
                    fov=EXTERNAL_CAMERA_FOV, near=0.1, far=40.0, focal_length=1.88,
                    pose=dict(position=list(EXTERNAL_CAMERA_POSITION),
                              eulers=list(EXTERNAL_CAMERA_EULERS)),
                ),
            )

    # -- task contract -------------------------------------------------------------------

    @property
    def instruction(self) -> str:
        return "pick the brake caliper out of the CNC and put it on the workbench pad"

    def preload_objects(self) -> List[Any]:
        return []

    def make_controller(self, model, data, *, verbose: bool = False):
        return H2CNCCellController(self, model, data, verbose=verbose)

    def check_success(self, info: Dict[str, Any] | None = None, **kwargs) -> bool:
        """No success criterion: this is a scene, and nothing in it has a goal yet."""
        return False

    def compute_reward(self, info: Dict[str, Any] | None = None, **kwargs) -> float:
        return 0.0

    def state_dict(self) -> Dict[str, Any]:
        return {
            "task": self.uid,
            "blender_source": self.cell_geometry.get("blender_file"),
            "door_joint": DOOR_JOINT,
            "door_initial_qpos": float(self.door_initial_qpos),
            "machine_position": self.machine_position.tolist(),
            "machine_quaternion": self.machine_quaternion.tolist(),
            "robot_position": np.asarray(self.robot_world_position).tolist(),
            "robot_quaternion": list(self.robot_world_quaternion),
            "brake_position": list(self.brake_pose.position),
            "brake_quaternion": list(self.brake_pose.quaternion),
            "pad_offset_in_bench": self.pad_offset_in_bench.tolist(),
        }


