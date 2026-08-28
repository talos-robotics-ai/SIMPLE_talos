"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

Validate the MC70 work-cell scene against the Blender file it was built from.

    MUJOCO_GL=egl python scripts/validate_h2_cnc_cell.py
    MUJOCO_GL=egl python scripts/validate_h2_cnc_cell.py --sim-mode mujoco_genesis

Builds ``simple/H2CNCCellMP-v0``, resets it, and checks the three things the scene is
supposed to guarantee:

* every asset it declares loads -- the generated MJCF compiles, all six GLBs parse, all
  the Brembo's convex pieces are there;
* the CNC door **starts open**, and is still an articulated joint rather than a welded
  one -- the check pushes it and confirms it moves;
* the Brembo is **at BRAKE_frame**, and everything else stands on the Blender reference
  frame that names it.

Exits non-zero if any check fails, so it is usable as a gate. ``--sim-mode
mujoco_genesis`` additionally builds the Genesis visual twin, which is what actually
exercises the photorealistic GLB overrides; the default ``mujoco`` mode does not load
them and is much faster.
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

#: Where a body is allowed to sit relative to the Blender frame it is placed on. The
#: build scripts land every welded body inside 0.03 mm, so this is slack, not a fudge:
#: anything failing it is a placement bug, not accumulated float error.
PLACEMENT_TOLERANCE = 1e-4

#: The Brembo is *declared* exactly at BRAKE_frame, but the environment settles the model
#: for one render step during reset, and the caliper is authored ~1 mm into the vise's
#: support plate. It is allowed to settle out of that, and no further.
SETTLE_TOLERANCE = 5e-3

#: How far the door must move under a nudge to count as articulated rather than welded.
DOOR_TRAVEL_PROOF = 5e-3


class Checks:
    """Collects pass/fail results so every check runs before anything reports."""

    def __init__(self) -> None:
        self.results: list = []

    def record(self, name: str, ok: bool, detail: str) -> bool:
        self.results.append((bool(ok), name, detail))
        return bool(ok)

    def close(self, name: str, actual, expected, tolerance: float, unit: str = "m") -> bool:
        actual = np.asarray(actual, dtype=float)
        expected = np.asarray(expected, dtype=float)
        error = float(np.abs(actual - expected).max())
        return self.record(
            name, error <= tolerance,
            f"max error {error:.3e} {unit} (tolerance {tolerance:.1e}) "
            f"actual {np.round(actual, 6).tolist()}",
        )

    @property
    def failed(self) -> int:
        return sum(1 for ok, _, _ in self.results if not ok)

    def report(self) -> int:
        width = max(len(name) for _, name, _ in self.results)
        for ok, name, detail in self.results:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name:<{width}}  {detail}")
        print(f"\n{len(self.results) - self.failed}/{len(self.results)} checks passed")
        return 1 if self.failed else 0


def check_assets(checks: Checks) -> None:
    """Every file the cell declares exists, parses, and holds what it should."""
    import trimesh

    from simple.assets import mc70_cell as cell
    from simple.utils import resolve_data_path

    geometry = cell.cell_geometry()
    checks.record("cell_geometry.json", "frames" in geometry and "mc70_placement" in geometry,
                  f"{len(geometry['frames'])} frames, exported from Blender "
                  f"{geometry.get('blender_version')}")

    expected_meshes = {
        cell.MACHINE_VISUAL: geometry["mesh_counts"]["machine"],
        cell.DOOR_VISUAL: geometry["mesh_counts"]["door"],
        cell.TABLE_VISUAL: geometry["mesh_counts"]["table"],
        cell.BRAKE_VISUAL: geometry["mesh_counts"]["brake"],
        cell.BENCH_VISUAL: 1,
        cell.PAD_VISUAL: 1,
    }
    for path, count in expected_meshes.items():
        name = os.path.basename(path)
        try:
            scene = trimesh.load(resolve_data_path(path), process=False, force="scene")
            nodes = len(scene.graph.nodes_geometry)
        except Exception as error:  # noqa: BLE001 - the point is to report any failure
            checks.record(f"load {name}", False, f"{type(error).__name__}: {error}")
            continue
        # A GLB splits a multi-material mesh into one node per material, so the node count
        # is a lower bound on the Blender mesh count rather than equal to it.
        checks.record(f"load {name}", nodes >= count,
                      f"{nodes} nodes (>= {count} Blender meshes)")

    brake = cell.BremboBrakeAsset()
    pieces = brake.collision_meshes_mujoco
    ok = bool(pieces) and all(os.path.exists(piece) for piece in pieces)
    checks.record("brembo convex pieces", ok, f"{len(pieces)} pieces, all present")


def check_vendored_mc70_untouched(checks: Checks) -> None:
    """The generated model must not have changed the door, and must not have copied meshes."""
    import mujoco

    from simple.utils import resolve_data_path

    base = mujoco.MjModel.from_xml_path(resolve_data_path("assets/mc70/mc70.xml"))
    cell = mujoco.MjModel.from_xml_path(resolve_data_path("assets/mc70_cell/mc70_cell.xml"))

    def door_facts(model):
        joint = model.joint("door_slide")
        return (
            int(joint.type[0]), tuple(np.round(joint.range, 12)),
            tuple(np.round(joint.axis, 12)), float(joint.damping[0]),
            float(model.body("door").mass[0]),
            tuple(np.round(model.actuator("door_position").ctrlrange, 12)),
            tuple(np.round(model.actuator_gainprm[model.actuator("door_position").id], 12)),
        )

    checks.record("door joint, mass and actuator preserved",
                  door_facts(base) == door_facts(cell),
                  f"prismatic, range {door_facts(cell)[1]}, damping {door_facts(cell)[3]}, "
                  f"{door_facts(cell)[4]:.0f} kg leaf, kp {door_facts(cell)[6][0]:.0f}")

    # MuJoCo's XML writer emits ~6 significant figures, and the MC70's CAD origin puts the
    # handle ~29 m out, so the site cannot round-trip exactly. Measured rather than
    # asserted equal: the number is what says whether it matters, and 1e-4 m is already
    # 30x below the door task's own 3 mm grasp tolerance.
    checks.close("door handle site preserved", cell.site("door_handle_site").pos,
                 base.site("door_handle_site").pos, 1e-4)
    checks.close("door handle site orientation preserved",
                 cell.site("door_handle_site").quat,
                 base.site("door_handle_site").quat, 1e-9, unit="")

    door_geoms = [g for g in range(base.ngeom) if base.body(base.geom_bodyid[g]).name == "door"]
    cell_door_geoms = [g for g in range(cell.ngeom)
                       if cell.body(cell.geom_bodyid[g]).name == "door"]
    checks.record("door collision geoms preserved",
                  len(door_geoms) == len(cell_door_geoms),
                  f"{len(cell_door_geoms)} geoms on the door body, same as the vendored model")

    meshdir = os.path.join(resolve_data_path("assets/mc70_cell"), "mc70_static")
    checks.record("vendored meshes shared, not copied", not os.path.exists(meshdir),
                  "mc70_cell reaches data/assets/mc70 through meshdir")


def check_scene(checks: Checks, sim_mode: str) -> None:
    """Build the environment and check the scene it produces."""
    import gymnasium as gym
    import mujoco

    import simple.envs  # noqa: F401 - registers the environment ids
    from simple.assets.mc70 import DOOR_JOINT, DOOR_RANGE

    env = gym.make("simple/H2CNCCellMP-v0", sim_mode=sim_mode, headless=True, webrtc=False)
    try:
        observation, _ = env.reset(seed=0)
        inner = env.unwrapped
        task = inner.task
        model, data = inner.mujoco.mjModel, inner.mujoco.mjData
        frames = task.frames

        checks.record("environment builds", True,
                      f"sim_mode={sim_mode}, {model.nbody} bodies, {model.ngeom} geoms, "
                      f"{model.njnt} joints")
        checks.record("observation matches its space",
                      env.observation_space.contains(observation),
                      f"state {np.asarray(observation['state']).shape}, "
                      f"cameras {[k for k in observation if k != 'state']}")

        # -- the door starts open, and is still a joint ------------------------------------
        door = float(data.joint(DOOR_JOINT).qpos[0])
        checks.close("door starts open", [door], [task.door_initial_qpos], 1e-9)
        checks.record("door is open, not shut",
                      door > 0.5 * (DOOR_RANGE[0] + DOOR_RANGE[1]),
                      f"door_slide = {door:.4f} m of {DOOR_RANGE[1]:.2f} m travel")
        checks.record("door_slide is a prismatic joint",
                      int(model.joint(DOOR_JOINT).type[0]) == int(mujoco.mjtJoint.mjJNT_SLIDE),
                      f"range {tuple(np.round(model.joint(DOOR_JOINT).range, 3))}")

        # Still articulated: give it a shove and confirm the joint carries it. Restored
        # afterwards so the rest of the checks see the scene as reset left it.
        address = int(model.joint(DOOR_JOINT).qposadr[0])
        velocity = int(model.joint(DOOR_JOINT).dofadr[0])
        data.qvel[velocity] = -1.0
        for _ in range(50):
            mujoco.mj_step(model, data)
        travelled = door - float(data.qpos[address])
        checks.record("door still moves on its joint", travelled > DOOR_TRAVEL_PROOF,
                      f"a nudge moved it {travelled * 1e3:.1f} mm")
        data.qpos[address] = door
        data.qvel[velocity] = 0.0
        mujoco.mj_forward(model, data)

        # -- the Brembo is where the Blender scene put it ----------------------------------
        brake_frame = np.asarray(frames["BRAKE_frame"]["position"], dtype=float)
        checks.close("brake declared at BRAKE_frame", task.brake_pose.position,
                     brake_frame, 1e-9)
        checks.close("brake declared unrotated", task.brake_pose.quaternion,
                     frames["BRAKE_frame"]["quaternion"], 1e-9)
        simulated = np.asarray(data.body("brembo_brake").xpos, dtype=float)
        checks.close("brake settles at BRAKE_frame", simulated, brake_frame,
                     SETTLE_TOLERANCE)
        checks.record("brake is a free body",
                      model.body("brembo_brake").jntnum[0] == 1
                      and int(model.joint(int(model.body("brembo_brake").jntadr[0])).type[0])
                      == int(mujoco.mjtJoint.mjJNT_FREE),
                      "one free joint, so it can be picked up")

        # -- everything welded stands on its own Blender frame -----------------------------
        #
        # The MC70 is attached at its own model origin, ~29 m from the machine, so no body
        # in the model has the placement as its pose. What the placement has to be right
        # about is where the geometry ends up, so that is what gets checked: every work
        # table and vise collision box against the Blender part it was cut from. Simulation
        # world coordinates *are* Blender's here -- placing the machine is what makes
        # WORLD_frame the origin -- so the boxes compare directly, with no transform.
        geometry = task.cell_geometry
        worst, worst_part = 0.0, None
        for label, box in sorted(geometry["table_collision"].items()):
            index = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM,
                                          f"cnc_table_collision_{label}"))
            half = np.asarray(model.geom_size[index], dtype=float)
            corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1)
                                for sz in (-1, 1)]) * half
            world = corners @ np.asarray(data.geom_xmat[index]).reshape(3, 3).T \
                + np.asarray(data.geom_xpos[index])
            error = max(np.abs(world.min(0) - np.asarray(box["min"])).max(),
                        np.abs(world.max(0) - np.asarray(box["max"])).max())
            if error > worst:
                worst, worst_part = float(error), f"{label} ({box['part']})"
        checks.record("work table and vise at their Blender poses", worst <= 1e-3,
                      f"worst of {len(geometry['table_collision'])} parts: "
                      f"{worst * 1e3:.3f} mm on {worst_part}")
        checks.close("MC70 placed as generated", task.machine_position,
                     geometry["mc70_placement"]["position"], 1e-12)

        for body, frame in (("workbench", "BANCOTOP_frame"), ("workbench_pad", "PAD_frame")):
            checks.close(f"{body} at {frame}", data.body(body).xpos,
                         frames[frame]["position"], PLACEMENT_TOLERANCE)
        checks.close("pad offset from BANCOTOP_frame",
                     np.asarray(data.body("workbench_pad").xpos)
                     - np.asarray(data.body("workbench").xpos),
                     task.pad_offset_in_bench, PLACEMENT_TOLERANCE)
        checks.record("cnc_table is welded to the machine",
                      model.body("cnc_table").jntnum[0] == 0,
                      "no joint between the work table and the machine frame")

        # -- and the scene is stable ------------------------------------------------------
        before = np.asarray(data.body("brembo_brake").xpos, dtype=float).copy()
        for _ in range(30):
            env.step(None)
        after = np.asarray(data.body("brembo_brake").xpos, dtype=float)
        drift = float(np.abs(after - before).max())
        checks.record("scene is at rest", drift < 1e-3,
                      f"the brake drifted {drift * 1e3:.3f} mm over 30 steps")
        checks.close("door stays open", [float(data.joint(DOOR_JOINT).qpos[0])],
                     [task.door_initial_qpos], 1e-6)
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-mode", default="mujoco",
                        choices=("mujoco", "mujoco_genesis"),
                        help="mujoco_genesis also builds the visual twin, which is what "
                             "loads the photorealistic GLB overrides")
    args = parser.parse_args()

    checks = Checks()
    print("MC70 work cell -- validating against the Blender source\n")
    check_assets(checks)
    check_vendored_mc70_untouched(checks)
    check_scene(checks, args.sim_mode)
    return checks.report()


if __name__ == "__main__":
    sys.exit(main())
