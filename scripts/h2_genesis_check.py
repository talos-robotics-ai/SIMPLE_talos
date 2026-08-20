"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

H2 + Inspire visual-twin validation: MuJoCo state -> Genesis (raster or Nyx).

Drives the H2 through a set of nontrivial poses with MuJoCo as the only physics authority,
synchronizes the Genesis twin through the existing state bridge and compares **every**
mapped link transform. With ``--renderer=nyx`` it also writes the reference images.

    MUJOCO_GL=egl .venv/bin/python scripts/h2_genesis_check.py --renderer=raster
    MUJOCO_GL=egl .venv/bin/python scripts/h2_genesis_check.py --renderer=nyx \
        --save-dir=data/output/h2_nyx
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import time
from typing import Any, Dict, List

import numpy as np
import typer
from typing_extensions import Annotated

from simple.core.layout import Layout
from simple.core.types import Pose
from simple.engines.genesis import GenesisSimulator
from simple.engines.mujoco import MujocoSimulator
from simple.robots.h2_inspire import ARMS_DOWN, CLOSED_HAND, H2Inspire, UPPER_BODY_JOINTS
from simple.sensors.config import CameraCfg
from simple.utils import resolve_data_path

#: Links reported individually (Phase 8 asks for torso, both palms and finger links).
REPORTED_LINKS = (
    "torso_link", "waist_yaw_link",
    "right_wrist_yaw_link", "left_wrist_yaw_link",
    "right_index_2", "right_thumb_4", "left_index_2",
)


class _H2Scene:
    def __init__(self) -> None:
        self.uid = "h2:none"
        from simple.assets.primitive import Box

        # SIMPLE's MuJoCo scene builder needs a table primitive; keep it flush with the
        # ground so it does not obstruct the robot in this validation scene.
        self.table = Box(size=[1.2, 1.2, 0.1], position=[1.2, 0.0, -0.05],
                         quaternion=[1.0, 0.0, 0.0, 0.0])


class H2ValidationTask:
    """Minimal task container: an H2, a floor-level table and one external camera."""

    metadata: Dict[str, Any] = {"physics_dt": 0.002, "render_hz": 30, "need_gravity": False}
    keep_ground_at_world_origin = True

    def __init__(self, width: int = 640, height: int = 360) -> None:
        self.robot = H2Inspire()
        layout = Layout()
        layout.add_robot(self.robot)
        # H2 is fixed-base: this pose is where MuJoCo welds the pelvis, and where the
        # Genesis twin places the entity.
        layout.actors["robot"].pose = Pose(position=[0.0, 0.0, 1.0], quaternion=[1.0, 0.0, 0.0, 0.0])

        scene = _H2Scene()
        layout.add_primitive("table", scene.table)
        layout.scene = scene

        layout.add_camera(
            "external",
            CameraCfg(
                uid="h2_external", mount="eye_on_base", width=width, height=height,
                fov=np.deg2rad(55.0), near=0.1, far=20.0, focal_length=1.88,
                pose=dict(position=[2.6, -1.6, 1.6], eulers=[0.0, np.deg2rad(12.0), np.deg2rad(148.0)]),
            ),
        )
        self._layout = layout

    @property
    def layout(self) -> Layout:
        return self._layout

    def preload_objects(self) -> List[Any]:
        return []


def _poses() -> Dict[str, Dict[str, float]]:
    """Nontrivial configurations exercising both arms and the Inspire hands."""
    neutral = {**{joint: 0.0 for joint in UPPER_BODY_JOINTS}, **ARMS_DOWN}
    open_hand = {f"right_{k}": 0.0 for k in CLOSED_HAND}
    # thumb_2 is left out of the closing command: it is blocked by a self-collision in the
    # imported model (see scripts/tests/test_h2_inspire.py).
    closed_hand = {f"right_{k}": v for k, v in CLOSED_HAND.items() if k != "thumb_2_joint"}
    reach_forward = {
        "right_shoulder_pitch_joint": -1.1, "right_shoulder_roll_joint": -0.25,
        "right_elbow_joint": 0.9, "right_wrist_pitch_joint": 0.2, "waist_yaw_joint": 0.15,
    }
    return {
        "standing": neutral,
        "reach": {**neutral, **reach_forward},
        "reach_side_down": {**neutral, "right_shoulder_pitch_joint": -0.4,
                            "right_shoulder_roll_joint": -1.0, "right_elbow_joint": 0.5},
        "left_arm": {**neutral, "left_shoulder_pitch_joint": -0.9,
                     "left_shoulder_roll_joint": 0.8, "left_elbow_joint": 1.2},
        "hand_open": {**neutral, **reach_forward, **open_hand},
        "hand_closed": {**neutral, **reach_forward, **closed_hand},
    }


def main(
    renderer: Annotated[str, typer.Option(help="raster or nyx")] = "raster",
    save_dir: Annotated[str, typer.Option()] = "data/output/h2_nyx",
    settle_steps: Annotated[int, typer.Option()] = 300,
    position_tol: Annotated[float, typer.Option()] = 1e-5,
    rotation_tol_deg: Annotated[float, typer.Option()] = 1e-3,
) -> None:
    from PIL import Image

    resolve_data_path(H2Inspire.mjcf_path)
    task = H2ValidationTask()

    mujoco_sim = MujocoSimulator(task, headless=True)
    mujoco_sim.update_layout()
    # gravity off: this scene has no locomotion controller, and the position gains would
    # otherwise droop; MuJoCo still integrates every step and stays the only authority.
    mujoco_sim.mjModel.opt.gravity[:] = 0.0
    mujoco_sim.step(render=False)

    build_start = time.time()
    genesis_sim = GenesisSimulator(task, headless=True, renderer=renderer)
    genesis_sim.update_layout()
    genesis_sim.step(mujoco_sim)
    print(f"[h2-genesis] renderer={renderer} scene build {time.time() - build_start:.1f}s")

    scene = genesis_sim.scene
    entity_type = type(genesis_sim.robot).__name__
    print(f"[h2-genesis] robot entity={entity_type} anchor={genesis_sim.robot_anchor_link} "
          f"(fixed base: placed from the layout)")
    print(f"[h2-genesis] rigid_solver.is_active={scene.rigid_solver.is_active} "
          f"kinematic_solver.is_active={scene.kinematic_solver.is_active}")

    shared_links = sorted(
        {link.name for link in genesis_sim.robot.links}
        & {mujoco_sim.mjModel.body(i).name for i in range(mujoco_sim.mjModel.nbody)}
        - {"world"}
    )
    print(f"[h2-genesis] comparing {len(shared_links)} shared links per pose")

    os.makedirs(save_dir, exist_ok=True)
    worst_overall = {"pos": 0.0, "rot": 0.0, "link": "", "pose": ""}
    render_times: List[float] = []
    failures: List[str] = []

    for name, targets in _poses().items():
        for joint, value in targets.items():
            mujoco_sim.mjData.actuator(H2Inspire.actuator_name(joint)).ctrl = value
        for _ in range(settle_steps):
            mujoco_sim.step(render=False)

        genesis_sim.step(mujoco_sim)
        genesis_sim.assert_no_physics_advanced()

        report = genesis_sim.compare_link_transforms(mujoco_sim, shared_links)
        worst = max(report, key=lambda entry: entry["pos_error"])
        worst_rot = max(report, key=lambda entry: entry["rot_error_deg"])
        if worst["pos_error"] > worst_overall["pos"]:
            worst_overall.update(pos=worst["pos_error"], link=worst["link"], pose=name)
        worst_overall["rot"] = max(worst_overall["rot"], worst_rot["rot_error_deg"])
        if worst["pos_error"] > position_tol or worst_rot["rot_error_deg"] > rotation_tol_deg:
            failures.append(f"{name}: {worst['link']} dp={worst['pos_error']:.3e} m, "
                            f"{worst_rot['link']} dR={worst_rot['rot_error_deg']:.3e} deg")

        by_link = {entry["link"]: entry for entry in report}
        detail = "  ".join(
            f"{link}={by_link[link]['pos_error']:.2e}" for link in REPORTED_LINKS if link in by_link
        )
        start = time.perf_counter()
        frames = genesis_sim.render()
        render_times.append(time.perf_counter() - start)

        print(f"[h2-genesis] {name:16s} worst dp={worst['pos_error']:.3e} m ({worst['link']}) "
              f"dR={worst_rot['rot_error_deg']:.3e} deg | {detail}")

        if name in ("standing", "reach", "hand_open", "hand_closed"):
            Image.fromarray(frames["external"]).save(os.path.join(save_dir, f"{name}.png"))

    steady = np.array(render_times[1:]) * 1e3 if len(render_times) > 1 else np.array(render_times) * 1e3
    print(f"[h2-genesis] render: first {render_times[0]*1e3:.1f} ms, steady median "
          f"{np.median(steady):.1f} ms")
    print(f"[h2-genesis] worst overall: {worst_overall['pos']:.3e} m "
          f"({worst_overall['link']} @ {worst_overall['pose']}), {worst_overall['rot']:.3e} deg")
    print(f"[h2-genesis] scene.t={scene.t} cur_step_global={scene.sim.cur_step_global} "
          f"cur_t={scene.sim.cur_t}")
    print(f"[h2-genesis] images -> {save_dir}")

    mujoco_sim.close()
    genesis_sim.close()

    if failures:
        print(f"[h2-genesis] FAILED ({len(failures)}):")
        for line in failures:
            print("   -", line)
        raise typer.Exit(code=1)
    print("[h2-genesis] OK")


if __name__ == "__main__":
    typer.run(main)
