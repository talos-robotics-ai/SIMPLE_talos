"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

MC70 visual-twin validation: MuJoCo state -> Genesis (raster or Nyx).

Drives the MC70's sliding door through its travel with MuJoCo as the only physics
authority, synchronizes the Genesis twin through the existing articulated-object state
bridge and compares every link of the machine, plus the handle frame carried through the
door link. With ``--renderer=nyx`` it also writes the reference images.

    MUJOCO_GL=egl .venv/bin/python scripts/mc70_genesis_check.py --renderer=raster
    MUJOCO_GL=egl .venv/bin/python scripts/mc70_genesis_check.py --renderer=nyx \
        --save-dir=data/output/mc70_nyx

The scene needs a robot because SIMPLE's MuJoCo scene builder requires one; a Franka is
parked well away from the machine and is never commanded. This milestone validates the
asset and the twin, not any interaction with it.
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import time
from typing import Any, Dict, List

import numpy as np
import typer
from typing_extensions import Annotated

from simple.assets.asset_manager import AssetManager
from simple.assets.mc70 import (
    BASE_BODY, DOOR_ACTUATOR, DOOR_BODY, DOOR_JOINT, HANDLE_SITE, MC70Asset, STATIC_BODY,
)
from simple.core.layout import Layout
from simple.core.types import Pose
from simple.engines.genesis import GenesisSimulator
from simple.engines.mujoco import MujocoSimulator
from simple.robots.franka_fr3 import FrankaResearch3
from simple.sensors.config import CameraCfg

#: Every body of the machine. The two static ones must not move, the door must.
MC70_LINKS = (BASE_BODY, STATIC_BODY, DOOR_BODY)


class _MC70Scene:
    def __init__(self) -> None:
        self.uid = "mc70:none"
        from simple.assets.primitive import Box

        # SIMPLE's MuJoCo scene builder needs a table primitive; keep it flush with the
        # ground and out of the machine's footprint.
        self.table = Box(size=[0.8, 0.8, 0.1], position=[3.0, 2.0, -0.05],
                         quaternion=[1.0, 0.0, 0.0, 0.0])


class MC70ValidationTask:
    """Minimal task container: the MC70, a parked robot and one external camera."""

    # need_gravity selects MuJoCo's stepping strategy, not whether gravity acts: with it
    # off the simulator advances a fixed number of physics steps per render step instead of
    # deferring to a robot controller. Gravity itself stays on, so the door is real physics.
    metadata: Dict[str, Any] = {"physics_dt": 0.002, "render_hz": 30, "need_gravity": False}
    keep_ground_at_world_origin = True

    def __init__(self, width: int = 640, height: int = 360) -> None:
        self.robot = FrankaResearch3()
        layout = Layout()
        layout.add_robot(self.robot)
        layout.actors["robot"].pose = Pose(position=[3.0, 2.0, 0.0], quaternion=[1.0, 0.0, 0.0, 0.0])

        self.mc70: MC70Asset = AssetManager.create("mc70:mc70")
        layout.add_articulated_object("articulated", self.mc70)
        # The meshes keep the CAD coordinate system, so the machine sits ~29 m from the
        # asset origin. Placing the actor at the negated offset lands the machine's
        # footprint centre on the world origin with its floor at z = 0.
        offset = np.asarray(self.mc70.machine_offset, dtype=float)
        layout.actors["articulated"].pose = Pose(
            position=(-offset).tolist(), quaternion=[1.0, 0.0, 0.0, 0.0]
        )

        scene = _MC70Scene()
        layout.add_primitive("table", scene.table)
        layout.scene = scene

        # Three-quarter view of the door from the machine's operating side (-Y) and from
        # +X, the side the opening is revealed on as the door retracts along -X.
        layout.add_camera(
            "external",
            CameraCfg(
                uid="mc70_external", mount="eye_on_base", width=width, height=height,
                fov=np.deg2rad(55.0), near=0.1, far=40.0, focal_length=1.88,
                pose=dict(position=[3.6, -4.0, 2.4],
                          eulers=[0.0, np.deg2rad(11.1), np.deg2rad(137.6)]),
            ),
        )
        self._layout = layout

    @property
    def layout(self) -> Layout:
        return self._layout

    def preload_objects(self) -> List[Any]:
        return []


def _configurations(asset: MC70Asset) -> Dict[str, float]:
    """Door positions to validate.

    The brief asks for two configurations with a displaced carriage. The MC70 model has no
    carriage: its only joint is the door (see scripts/tests/test_mc70.py). Those two slots
    are spent on further door positions instead.
    """
    return {
        "door_closed": asset.door_qpos(0.0),
        "door_quarter_open": asset.door_qpos(0.25),
        "door_half_open": asset.door_qpos(0.5),
        "door_near_max": asset.door_qpos(0.975),
        "door_open": asset.door_qpos(1.0),
    }


def _handle_from_door(mujoco_sim) -> np.ndarray:
    """T_door_handle: the handle frame in the door link's frame, from MuJoCo."""
    data = mujoco_sim.mjData
    door_R = np.asarray(data.body(DOOR_BODY).xmat, dtype=np.float64).reshape(3, 3)
    door_t = np.asarray(data.body(DOOR_BODY).xpos, dtype=np.float64)
    site_R = np.asarray(data.site(HANDLE_SITE).xmat, dtype=np.float64).reshape(3, 3)
    site_t = np.asarray(data.site(HANDLE_SITE).xpos, dtype=np.float64)
    transform = np.eye(4)
    transform[:3, :3] = door_R.T @ site_R
    transform[:3, 3] = door_R.T @ (site_t - door_t)
    return transform


def _genesis_handle_pose(genesis_sim, door_from_handle: np.ndarray) -> np.ndarray:
    """Where the Genesis twin puts the handle, by riding its door link."""
    from simple.engines.genesis import _as_numpy, _pose_to_matrix

    link = genesis_sim.articulated.get_link(DOOR_BODY)
    door = _pose_to_matrix(
        _as_numpy(link.get_pos(relative=False)), _as_numpy(link.get_quat(relative=False))
    )
    return door @ door_from_handle


def main(
    renderer: Annotated[str, typer.Option(help="raster or nyx")] = "raster",
    save_dir: Annotated[str, typer.Option()] = "data/output/mc70_nyx",
    settle_steps: Annotated[int, typer.Option()] = 120,
    position_tol: Annotated[float, typer.Option()] = 1e-5,
    rotation_tol_deg: Annotated[float, typer.Option()] = 1e-3,
) -> None:
    from PIL import Image

    task = MC70ValidationTask()

    mujoco_sim = MujocoSimulator(task, headless=True)
    mujoco_sim.update_layout()
    mujoco_sim.step(render=False)

    build_start = time.time()
    genesis_sim = GenesisSimulator(task, headless=True, renderer=renderer)
    genesis_sim.update_layout()
    genesis_sim.step(mujoco_sim)
    print(f"[mc70-genesis] renderer={renderer} scene build {time.time() - build_start:.1f}s")

    scene = genesis_sim.scene
    print(f"[mc70-genesis] mc70 entity={type(genesis_sim.articulated).__name__} "
          f"anchor={genesis_sim.articulated_anchor_link}")
    print(f"[mc70-genesis] rigid_solver.is_active={scene.rigid_solver.is_active} "
          f"kinematic_solver.is_active={scene.kinematic_solver.is_active}")
    print(f"[mc70-genesis] tracked joints={mujoco_sim.articulated_object_joints}")

    genesis_links = {link.name for link in genesis_sim.articulated.links}
    missing = [name for name in MC70_LINKS if name not in genesis_links]
    if missing:
        raise KeyError(f"[mc70-genesis] machine links absent from the Genesis twin: {missing}")
    print(f"[mc70-genesis] comparing {len(MC70_LINKS)} machine links + the handle frame")

    os.makedirs(save_dir, exist_ok=True)
    worst_overall = {"pos": 0.0, "rot": 0.0, "link": "", "config": ""}
    worst_handle = 0.0
    render_times: List[float] = []
    failures: List[str] = []
    door_travel: Dict[str, float] = {}
    handle_reference = None

    for name, door_target in _configurations(task.mc70).items():
        mujoco_sim.mjData.actuator(DOOR_ACTUATOR).ctrl = door_target
        for _ in range(settle_steps):
            mujoco_sim.step(render=False)
        reached = float(mujoco_sim.mjData.joint(DOOR_JOINT).qpos[0])
        door_travel[name] = reached

        genesis_sim.step(mujoco_sim)
        genesis_sim.assert_no_physics_advanced()

        report = genesis_sim.compare_link_transforms(mujoco_sim, MC70_LINKS, entity="articulated")
        worst = max(report, key=lambda entry: entry["pos_error"])
        worst_rot = max(report, key=lambda entry: entry["rot_error_deg"])
        if worst["pos_error"] > worst_overall["pos"]:
            worst_overall.update(pos=worst["pos_error"], link=worst["link"], config=name)
        worst_overall["rot"] = max(worst_overall["rot"], worst_rot["rot_error_deg"])

        # The handle has no Genesis counterpart (Genesis has no sites), so it is carried
        # through the door link: T_genesis_handle = T_genesis_door * T_door_handle.
        door_from_handle = _handle_from_door(mujoco_sim)
        if handle_reference is None:
            handle_reference = door_from_handle
        elif not np.allclose(door_from_handle, handle_reference, atol=1e-12):
            failures.append(f"{name}: T_door_handle drifted, the handle is not rigid")
        mj_handle = np.asarray(mujoco_sim.mjData.site(HANDLE_SITE).xpos, dtype=np.float64)
        gs_handle = _genesis_handle_pose(genesis_sim, door_from_handle)[:3, 3]
        handle_error = float(np.linalg.norm(mj_handle - gs_handle))
        worst_handle = max(worst_handle, handle_error)

        if (worst["pos_error"] > position_tol or worst_rot["rot_error_deg"] > rotation_tol_deg
                or handle_error > position_tol):
            failures.append(f"{name}: {worst['link']} dp={worst['pos_error']:.3e} m, "
                            f"{worst_rot['link']} dR={worst_rot['rot_error_deg']:.3e} deg, "
                            f"handle dp={handle_error:.3e} m")

        by_link = {entry["link"]: entry for entry in report}
        detail = "  ".join(f"{link}={by_link[link]['pos_error']:.2e}" for link in MC70_LINKS)
        start = time.perf_counter()
        frames = genesis_sim.render()
        render_times.append(time.perf_counter() - start)

        print(f"[mc70-genesis] {name:18s} door={reached:.4f} m  worst dp={worst['pos_error']:.3e} m "
              f"({worst['link']}) dR={worst_rot['rot_error_deg']:.3e} deg  "
              f"handle dp={handle_error:.3e} m | {detail}")

        Image.fromarray(frames["external"]).save(os.path.join(save_dir, f"{name}.png"))

    # the door really did travel, and the static structure really did not follow it
    span = max(door_travel.values()) - min(door_travel.values())
    print(f"[mc70-genesis] door travelled {span:.4f} m across the configurations")
    if span < 0.7:
        failures.append(f"the door barely moved across the sweep ({span:.4f} m)")

    steady = np.array(render_times[1:]) * 1e3 if len(render_times) > 1 else np.array(render_times) * 1e3
    print(f"[mc70-genesis] render: first {render_times[0]*1e3:.1f} ms, steady median "
          f"{np.median(steady):.1f} ms")
    print(f"[mc70-genesis] worst overall: {worst_overall['pos']:.3e} m "
          f"({worst_overall['link']} @ {worst_overall['config']}), {worst_overall['rot']:.3e} deg")
    print(f"[mc70-genesis] worst handle-frame error: {worst_handle:.3e} m")
    print(f"[mc70-genesis] scene.t={scene.t} cur_step_global={scene.sim.cur_step_global} "
          f"cur_t={scene.sim.cur_t}")
    print(f"[mc70-genesis] images -> {save_dir}")

    mujoco_sim.close()
    genesis_sim.close()

    if failures:
        print(f"[mc70-genesis] FAILED ({len(failures)}):")
        for line in failures:
            print("   -", line)
        raise typer.Exit(code=1)
    print("[mc70-genesis] OK")


if __name__ == "__main__":
    typer.run(main)
