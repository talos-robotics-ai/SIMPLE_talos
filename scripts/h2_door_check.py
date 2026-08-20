"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

Run the H2 + MC70 door-opening task end to end and validate the visual twin.

MuJoCo is the only physics authority. Genesis is synchronized from it every render step
and never stepped. With ``--renderer=nyx`` the frames come from the path tracer.

    MUJOCO_GL=egl .venv/bin/python scripts/h2_door_check.py --renderer=raster
    MUJOCO_GL=egl .venv/bin/python scripts/h2_door_check.py --renderer=nyx \
        --save-dir=data/output/h2_door_nyx
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import time
from typing import Dict, List

import numpy as np
import typer
from typing_extensions import Annotated

from simple.assets.mc70 import BASE_BODY, DOOR_BODY, STATIC_BODY
from simple.engines.genesis import GenesisSimulator
from simple.engines.mujoco import MujocoSimulator
from simple.tasks.h2_open_cnc_door import (
    DoorPhase, H2DoorOpeningController, H2OpenCNCDoorTask,
)

MC70_LINKS = (BASE_BODY, STATIC_BODY, DOOR_BODY)
#: H2 links reported individually in the sync table.
H2_LINKS = ("torso_link", "waist_yaw_link", "right_wrist_yaw_link", "right_thumb_4")


def main(
    renderer: Annotated[str, typer.Option(help="raster or nyx")] = "raster",
    save_dir: Annotated[str, typer.Option()] = "data/output/h2_door",
    genesis: Annotated[bool, typer.Option(help="build and validate the Genesis twin")] = True,
    max_sim_seconds: Annotated[float, typer.Option()] = 60.0,
    position_tol: Annotated[float, typer.Option()] = 1e-5,
    rotation_tol_deg: Annotated[float, typer.Option()] = 1e-3,
    save_every: Annotated[int, typer.Option(help="save a frame every N render steps")] = 20,
) -> None:
    from PIL import Image

    task = H2OpenCNCDoorTask()
    mujoco_sim = MujocoSimulator(task, headless=True)
    mujoco_sim.update_layout()

    controller = H2DoorOpeningController(task, mujoco_sim.mjModel, mujoco_sim.mjData)
    print(f"[h2-door] robot at {task.robot_world_position.round(4)}, "
          f"door closed at {controller._closed_door_position:.4f}")

    genesis_sim = None
    if genesis:
        build_start = time.time()
        genesis_sim = GenesisSimulator(task, headless=True, renderer=renderer)
        genesis_sim.update_layout()
        genesis_sim.step(mujoco_sim)
        scene = genesis_sim.scene
        print(f"[h2-door] renderer={renderer} scene build {time.time() - build_start:.1f}s")
        print(f"[h2-door] robot entity={type(genesis_sim.robot).__name__} "
              f"mc70 entity={type(genesis_sim.articulated).__name__} "
              f"anchor={genesis_sim.articulated_anchor_link}")
        print(f"[h2-door] rigid_solver.is_active={scene.rigid_solver.is_active} "
              f"kinematic_solver.is_active={scene.kinematic_solver.is_active}")

    os.makedirs(save_dir, exist_ok=True)
    worst = {"pos": 0.0, "rot": 0.0, "link": "", "phase": ""}
    tracking_peak = 0.0
    render_times: List[float] = []
    seen_phases: List[str] = []
    saved: Dict[str, str] = {}
    render_step = 0

    # One render step of MuJoCo is a batch of physics steps; the controller is evaluated
    # for every one of them, so what the robot receives never depends on the batch size.
    timestep = float(mujoco_sim.mjModel.opt.timestep)
    steps_per_render = max(1, int(round(1.0 / (task.metadata["render_hz"] * timestep))))
    import mujoco

    while float(mujoco_sim.mjData.time) < max_sim_seconds and not controller.done:
        for _ in range(steps_per_render):
            controller.step()
            mujoco.mj_step(mujoco_sim.mjModel, mujoco_sim.mjData)
            if controller.done:
                break
        mujoco_sim.render_step += 1
        render_step += 1

        if controller.phase.name not in seen_phases:
            seen_phases.append(controller.phase.name)
        tracking_peak = max(tracking_peak, controller.tracking_error())

        if genesis_sim is not None:
            genesis_sim.step(mujoco_sim)
            genesis_sim.assert_no_physics_advanced()

            for entity, links in (("robot", H2_LINKS), ("articulated", MC70_LINKS)):
                report = genesis_sim.compare_link_transforms(mujoco_sim, links, entity=entity)
                for record in report:
                    if record["pos_error"] > worst["pos"]:
                        worst.update(pos=record["pos_error"], link=record["link"],
                                     phase=controller.phase.name)
                    worst["rot"] = max(worst["rot"], record["rot_error_deg"])

            if render_step % save_every == 0 or controller.done:
                start = time.perf_counter()
                frames = genesis_sim.render()
                render_times.append(time.perf_counter() - start)
                name = f"{render_step:04d}_{controller.phase.name.lower()}"
                Image.fromarray(frames["external"]).save(os.path.join(save_dir, f"{name}.png"))
                saved[name] = f"door={controller.door_position:.4f}"

        if render_step % 30 == 0:
            print(f"[h2-door] t={float(mujoco_sim.mjData.time):6.2f}s {controller.phase.name:17s} "
                  f"door={controller.door_position:+.4f} m  contacts={controller.grasp_contact_count()}  "
                  f"track={controller.tracking_error():.4f} rad")

    info = controller.info()
    print()
    print(f"[h2-door] phases: {' -> '.join(seen_phases)}")
    print(f"[h2-door] solver_success={info['solver_success']}  {info['solver_message']}")
    print(f"[h2-door] door target {info['door_target']:.4f} m, achieved "
          f"{info['door_position']:.4f} m "
          f"({100.0 * info['door_position'] / info['door_target']:.1f}%)")
    print(f"[h2-door] peak chain tracking error {tracking_peak:.4f} rad")
    print(f"[h2-door] grasp contacts at end: {info['grasp_contacts']}")
    print(f"[h2-door] phase={info['phase']} success={info['success']} {info['failure_reason']}")

    if genesis_sim is not None:
        print(f"[h2-door] worst sync: {worst['pos']:.3e} m ({worst['link']} @ {worst['phase']}), "
              f"{worst['rot']:.3e} deg")
        if render_times:
            print(f"[h2-door] render: first {render_times[0]*1e3:.1f} ms, steady median "
                  f"{np.median(np.array(render_times[1:] or render_times)) * 1e3:.1f} ms")
        print(f"[h2-door] scene.t={genesis_sim.scene.t} "
              f"cur_step_global={genesis_sim.scene.sim.cur_step_global} "
              f"cur_t={genesis_sim.scene.sim.cur_t}")
        print(f"[h2-door] {len(saved)} frames -> {save_dir}")

    mujoco_sim.close()
    if genesis_sim is not None:
        genesis_sim.close()

    failed = []
    if controller.phase is not DoorPhase.COMPLETE:
        failed.append(f"task did not succeed: {info['phase']} {info['failure_reason']}")
    if genesis_sim is not None:
        if worst["pos"] > position_tol:
            failed.append(f"position sync {worst['pos']:.3e} m > {position_tol:.1e}")
        if worst["rot"] > rotation_tol_deg:
            failed.append(f"rotation sync {worst['rot']:.3e} deg > {rotation_tol_deg:.1e}")
    if failed:
        print(f"[h2-door] FAILED ({len(failed)}):")
        for line in failed:
            print("   -", line)
        raise typer.Exit(code=1)
    print("[h2-door] OK")


if __name__ == "__main__":
    typer.run(main)
