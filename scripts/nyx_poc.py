"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

Nyx proof-of-concept for the ``mujoco_genesis`` backend (G1, one camera).

Renders the **MuJoCo-authoritative** G1 state through a Nyx ``FastPathTracer`` camera,
reusing the existing ``mujoco_genesis`` state bridge unchanged:

    MuJoCo physics -> GenesisSimulator.step(mujoco) -> Nyx sensor read()

Genesis physics is never advanced: ``Scene.step()`` is not called, ``scene.t`` and
``sim.cur_step_global`` stay at 0, and every entity pose comes from MuJoCo.

Nyx cache invalidation (with ``scene.t`` frozen, the sensor's time-based staleness check
never fires) is handled by the two refreshes documented in
``GenesisSimulator._render_nyx`` / ``_apply_camera_pose``.

Run with::

    MUJOCO_GL=egl .venv/bin/python scripts/nyx_poc.py --frames=21

Requires the optional ``gs-nyx`` / ``gs-nyx-plugin`` packages (present in the project
``.venv``); the raster ``mujoco_genesis`` path does not.
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import time
from typing import Any, Dict, List

import numpy as np
import typer
from typing_extensions import Annotated

from simple.assets import AssetManager
from simple.assets.primitive import Box
from simple.core.actor import ObjectActor
from simple.core.layout import Layout
from simple.core.robot import CameraMount, Robot
from simple.core.types import Pose
from simple.engines.genesis import GenesisSimulator
from simple.engines.mujoco import MujocoSimulator
from simple.robots.protocols import Controllable
from simple.sensors.config import CameraCfg
from simple.utils import resolve_data_path

ROBOT_MJCF = "robots/g1/g1_29dof_wholebody_dex3.xml"
TARGET_OBJECT_ID = "0"  # graspnet1b cracker box


class PocRobot(Controllable):
    """G1 stand-in exposing only what the two engines read (no curobo / AMO needed)."""

    uid = "g1_wholebody_nyx_poc"
    mjcf_path = ROBOT_MJCF
    visulize_spheres = False
    z_offset = 0.793
    camera_mounts = {"eye_in_hand:right": CameraMount("right_wrist_yaw_link")}

    def __init__(self) -> None:
        super().__init__()
        self.joints: Dict[str, Any] = {}
        self.actuators: Dict[str, Any] = {}

    def camera_mount(self, cam_name: str, mount: str):
        return Robot.camera_mount(self, cam_name, mount)

    def setup_control(self, mjData, mjModel, **kwargs):
        import mujoco

        self.joints = {}
        for joint_id in range(mjModel.njnt):
            name = mujoco.mj_id2name(mjModel, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
            if name and mjModel.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_HINGE:
                self.joints[name] = mjData.joint(name)
        self.actuators = {}
        return self.joints, self.actuators

    def get_robot_qpos(self) -> Dict[str, float]:
        return {name: float(joint.qpos[0]) for name, joint in self.joints.items()}


class PocScene:
    def __init__(self, table: Box) -> None:
        self.table = table
        self.uid = "nyx_poc:table"


class PocTask:
    """Minimal task container: a G1, a table, one object and exactly one camera."""

    metadata: Dict[str, Any] = {"physics_dt": 0.002, "render_hz": 30, "need_gravity": False}
    keep_ground_at_world_origin = False

    def __init__(self, width: int = 640, height: int = 360) -> None:
        self.robot = PocRobot()
        asset = AssetManager.create(f"graspnet1b:{TARGET_OBJECT_ID}")

        layout = Layout()
        layout.add_robot(self.robot)
        layout.actors["robot"].pose = Pose(position=[0.0, 0.0, 0.793], quaternion=[1.0, 0.0, 0.0, 0.0])

        table = Box(size=[1.0, 1.6, 0.1], position=[0.55, 0.0, -0.05], quaternion=[1.0, 0.0, 0.0, 0.0])
        layout.add_primitive("table", table)
        layout.scene = PocScene(table)

        layout.add_object("target", asset)
        layout.actors["target"].pose = Pose(position=[0.55, 0.0, 0.25], quaternion=[1.0, 0.0, 0.0, 0.0])

        layout.add_camera(
            "nyx",
            CameraCfg(
                uid="nyx_poc_camera",
                mount="eye_on_base",
                width=width,
                height=height,
                fov=np.deg2rad(60.0),
                near=0.1,
                far=20.0,
                focal_length=1.88,
                pose=dict(position=[2.4, -1.2, 1.4], eulers=[0.0, np.deg2rad(18.0), np.deg2rad(155.0)]),
            ),
        )
        self._layout = layout
        self._asset = asset

    @property
    def layout(self) -> Layout:
        return self._layout

    def preload_objects(self) -> List[ObjectActor]:
        return [ObjectActor(asset=self._asset)]


def main(
    frames: Annotated[int, typer.Option()] = 21,
    spp: Annotated[int, typer.Option()] = 16,
    width: Annotated[int, typer.Option()] = 640,
    height: Annotated[int, typer.Option()] = 360,
    save_dir: Annotated[str, typer.Option()] = "data/output/nyx_poc",
    save_every: Annotated[int, typer.Option()] = 10,
) -> None:
    from PIL import Image

    resolve_data_path(ROBOT_MJCF)  # fail early with a clear message if assets are missing
    os.makedirs(save_dir, exist_ok=True)

    task = PocTask(width=width, height=height)
    mujoco_sim = MujocoSimulator(task, headless=True)
    mujoco_sim.update_layout()
    mujoco_sim.step(render=False)

    t0 = time.time()
    genesis_sim = GenesisSimulator(task, headless=True, renderer="nyx", nyx_spp=spp)
    genesis_sim.update_layout()
    print(f"[nyx-poc] scene build: {time.time() - t0:.1f}s")

    scene = genesis_sim.scene
    print(f"[nyx-poc] renderer=nyx spp={spp} res=({width}, {height}) "
          f"cameras={list(genesis_sim.cameras)}")
    print(f"[nyx-poc] rigid_solver.is_active={scene.rigid_solver.is_active} "
          f"kinematic_solver.is_active={scene.kinematic_solver.is_active}")

    # Drive the arms so successive frames differ, purely through MuJoCo.
    swing = ["left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
             "left_elbow_joint", "right_elbow_joint"]
    base_qpos = np.array([0.0, 0.0, 0.793, 1.0, 0.0, 0.0, 0.0])
    timings: List[float] = []
    for frame in range(frames):
        phase = 1.2 * frame / max(frames - 1, 1)  # monotonic sweep, so every saved frame differs
        # This PoC has no controller and the task runs without gravity, so an unheld robot
        # would simply drift. The whole configuration is commanded instead: the base is
        # pinned, every joint is held at its target and only the arms swing. MuJoCo still
        # integrates each step and remains the only authority for what gets rendered.
        for name in task.robot.joints:
            target = (-phase if "shoulder" in name else abs(phase)) if name in swing else 0.0
            mujoco_sim.mjData.joint(name).qpos[0] = target
        mujoco_sim.mjData.joint("pelvis").qpos[:] = base_qpos
        mujoco_sim.mjData.qvel[:] = 0.0
        mujoco_sim.step(render=False)          # MuJoCo: the only physics authority
        genesis_sim.step(mujoco_sim)           # existing state bridge -> Genesis + Nyx pose

        start = time.perf_counter()
        rgb = genesis_sim.render()["nyx"]      # forced visual refresh + Nyx read()
        timings.append(time.perf_counter() - start)

        genesis_sim.assert_no_physics_advanced()
        if frame % save_every == 0:
            path = os.path.join(save_dir, f"frame_{frame:03d}.png")
            Image.fromarray(rgb).save(path)
            print(f"[nyx-poc] frame {frame:3d}  {timings[-1]*1e3:7.1f} ms  "
                  f"mean={rgb.mean():6.2f}  scene.t={scene.t}  -> {path}")

    # Geometric check against the physics authority.
    report = genesis_sim.compare_link_transforms(
        mujoco_sim, ["pelvis", "left_wrist_yaw_link", "right_wrist_yaw_link", "torso_link"]
    )
    worst_pos = max(entry["pos_error"] for entry in report)
    worst_rot = max(entry["rot_error_deg"] for entry in report)

    steady = np.array(timings[1:]) * 1e3 if len(timings) > 1 else np.array(timings) * 1e3
    print(f"[nyx-poc] render: first {timings[0]*1e3:.1f} ms | steady mean {steady.mean():.1f} ms "
          f"median {np.median(steady):.1f} ms min {steady.min():.1f} ms")
    print(f"[nyx-poc] worst link position error {worst_pos:.3e} m, rotation {worst_rot:.3e} deg")
    print(f"[nyx-poc] scene.t={scene.t} sim.cur_step_global={scene.sim.cur_step_global} "
          f"sim.cur_t={scene.sim.cur_t}")

    mujoco_sim.close()
    genesis_sim.close()


if __name__ == "__main__":
    typer.run(main)
