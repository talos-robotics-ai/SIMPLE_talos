"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

Tests for the MC70 work cell built from ``completeScene/scene_complete.blend``.

These pin the *scene*: that the generated assets agree with the Blender file they came
from, that the vendored MC70 came through untouched, and that the door starts open and
stays articulated. ``scripts/validate_h2_cnc_cell.py`` runs the same checks against a live
environment and prints them; this is the pytest-shaped version for CI.

    MUJOCO_GL=egl pytest scripts/tests/test_h2_cnc_cell.py -v
"""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")

mujoco = pytest.importorskip("mujoco")
trimesh = pytest.importorskip("trimesh")

from simple.assets import mc70_cell as cell  # noqa: E402
from simple.assets.mc70 import DOOR_JOINT, DOOR_RANGE  # noqa: E402
from simple.utils import resolve_data_path  # noqa: E402

#: The build scripts land every welded body inside 0.05 mm of the Blender part it was cut
#: from. MuJoCo's XML writer emits ~6 significant figures and the MC70 sits ~29 m from its
#: CAD origin, which is where that residual comes from -- see the asset's SOURCE.md.
PLACEMENT_TOLERANCE = 1e-4


@pytest.fixture(scope="module")
def geometry():
    return cell.cell_geometry()


@pytest.fixture(scope="module")
def cell_model():
    model = mujoco.MjModel.from_xml_path(resolve_data_path("assets/mc70_cell/mc70_cell.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


@pytest.fixture(scope="module")
def vendored_model():
    return mujoco.MjModel.from_xml_path(resolve_data_path("assets/mc70/mc70.xml"))


# -- the vendored MC70 is not disturbed ---------------------------------------------------


def test_door_joint_and_actuator_are_the_vendored_ones(cell_model, vendored_model):
    """The whole point of reusing the MC70 is that its door physics comes through as-is."""
    model, _ = cell_model
    for source, generated in ((vendored_model.joint(DOOR_JOINT), model.joint(DOOR_JOINT)),):
        assert int(generated.type[0]) == int(source.type[0]) == int(mujoco.mjtJoint.mjJNT_SLIDE)
        assert np.array_equal(generated.range, source.range)
        assert np.array_equal(generated.axis, source.axis)
        assert np.array_equal(generated.damping, source.damping)

    assert model.body("door").mass[0] == vendored_model.body("door").mass[0] == 30.0

    actuator = model.actuator("door_position")
    assert np.array_equal(actuator.ctrlrange, vendored_model.actuator("door_position").ctrlrange)
    assert np.array_equal(model.actuator_gainprm[actuator.id],
                          vendored_model.actuator_gainprm[
                              vendored_model.actuator("door_position").id])


def test_door_collision_geometry_is_preserved(cell_model, vendored_model):
    model, _ = cell_model
    counts = []
    for candidate in (vendored_model, model):
        counts.append(sum(1 for g in range(candidate.ngeom)
                          if candidate.body(candidate.geom_bodyid[g]).name == "door"))
    assert counts[0] == counts[1] == 23


def test_handle_site_survives_the_xml_round_trip(cell_model, vendored_model):
    """Not bit-identical: MuJoCo's writer rounds, so the residual is what gets pinned."""
    model, _ = cell_model
    error = np.abs(np.asarray(model.site("door_handle_site").pos)
                   - np.asarray(vendored_model.site("door_handle_site").pos)).max()
    assert error < PLACEMENT_TOLERANCE
    assert np.allclose(model.site("door_handle_site").quat,
                       vendored_model.site("door_handle_site").quat, atol=1e-12)


def test_vendored_meshes_are_shared_not_copied():
    """``meshdir`` points back at data/assets/mc70; nothing is duplicated."""
    cell_dir = resolve_data_path("assets/mc70_cell")
    assert not os.path.exists(os.path.join(cell_dir, "mc70_static"))
    assert not os.path.exists(os.path.join(cell_dir, "mc70_door"))


def test_the_table_split_conserves_mass(cell_model, vendored_model):
    """Lifting the work table into its own body must move mass, not create or destroy it."""
    model, _ = cell_model
    before = vendored_model.body("mc70").mass[0]
    after = model.body("mc70").mass[0] + model.body("cnc_table").mass[0]
    assert abs(after - before) < 1e-6 * before


# -- the generated geometry matches the Blender scene -------------------------------------


def test_work_table_and_vise_land_on_their_blender_parts(cell_model, geometry):
    """Every collision box is checked against the Blender part it was cut from."""
    model, data = cell_model
    placement = geometry["mc70_placement"]
    import transforms3d as t3d

    rotation = t3d.quaternions.quat2mat(np.asarray(placement["quaternion"]))
    origin = np.asarray(placement["position"])

    assert geometry["table_collision"], "no table boxes were exported"
    for label, box in geometry["table_collision"].items():
        index = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM,
                                      f"cnc_table_collision_{label}"))
        assert index >= 0, f"missing collision box for {label}"
        half = np.asarray(model.geom_size[index])
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1)
                            for sz in (-1, 1)]) * half
        world = corners @ np.asarray(data.geom_xmat[index]).reshape(3, 3).T \
            + np.asarray(data.geom_xpos[index])
        blender = world @ rotation.T + origin
        assert np.allclose(blender.min(0), box["min"], atol=PLACEMENT_TOLERANCE), label
        assert np.allclose(blender.max(0), box["max"], atol=PLACEMENT_TOLERANCE), label


def test_the_coarse_stowed_table_hull_is_gone(cell_model, vendored_model):
    """``mc70_static_collision_125`` stood where the table used to be; it must not remain."""
    model, _ = cell_model
    dropped = mujoco.mj_name2id(vendored_model, mujoco.mjtObj.mjOBJ_MESH,
                                "mc70_static_collision_125")
    assert dropped >= 0, "the vendored model no longer has the hull this asset drops"
    still_used = [g for g in range(model.ngeom)
                  if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                  and model.mesh(int(model.geom_dataid[g])).name == "mc70_static_collision_125"]
    assert not still_used


def test_furniture_stands_on_its_blender_frame(cell_model, geometry):
    model, data = cell_model
    placement = geometry["mc70_placement"]
    import transforms3d as t3d

    rotation = t3d.quaternions.quat2mat(np.asarray(placement["quaternion"]))
    origin = np.asarray(placement["position"])
    for body, frame in ((cell.BENCH_BODY, "BANCOTOP_frame"), (cell.PAD_BODY, "PAD_frame")):
        blender = np.asarray(data.body(body).xpos) @ rotation.T + origin
        assert np.allclose(blender, geometry["frames"][frame]["position"],
                           atol=PLACEMENT_TOLERANCE), body


def test_pad_is_placed_relative_to_the_bench(geometry):
    """``PAD_frame`` is a child of ``BANCOTOP_frame``; that offset is what the scene says."""
    frames = geometry["frames"]
    assert frames["PAD_frame"]["parent"] == "BANCOTOP_frame"
    offset = (np.asarray(frames["PAD_frame"]["position"])
              - np.asarray(frames["BANCOTOP_frame"]["position"]))
    assert np.allclose(offset, [1.0, 0.204999924, 0.010008037], atol=1e-9)


def test_welded_parts_carry_no_joints(cell_model):
    """The table, bench and pad never move, so none of them may have a joint."""
    model, _ = cell_model
    for body in (cell.TABLE_BODY, cell.BENCH_BODY, cell.PAD_BODY):
        assert model.body(body).jntnum[0] == 0, body
    assert model.njnt == 1, "door_slide must be the model's only joint"


# -- the render assets ---------------------------------------------------------------------


def test_every_visual_override_resolves_and_loads():
    asset = cell.MC70CellAsset(uid="mc70_cell", mjcf_path="assets/mc70_cell/mc70_cell.xml")
    overrides = list(asset.visual_overrides) + list(cell.BremboBrakeAsset().visual_overrides)
    assert {override.body for override in overrides} == {
        "mc70", "door", cell.TABLE_BODY, cell.BENCH_BODY, cell.PAD_BODY, cell.BRAKE_BODY,
    }
    for override in overrides:
        scene = trimesh.load(resolve_data_path(override.path), process=False, force="scene")
        assert len(scene.graph.nodes_geometry) > 0, override.path


def test_machine_and_table_glbs_partition_the_blender_static_meshes(geometry):
    """Together they are the .blend's 756 static meshes exactly once each."""
    counts = geometry["mesh_counts"]
    assert counts["machine"] + counts["table"] == 756
    assert counts["door"] == 22
    assert counts["brake"] == 13


def test_machine_and_door_glbs_match_the_vendored_render_meshes():
    """The frame convention is only reusable if the geometry really is the same."""
    def nodes(path):
        scene = trimesh.load(resolve_data_path(path), process=False, force="scene")
        out = {}
        for node in scene.graph.nodes_geometry:
            transform, name = scene.graph[node]
            transform = np.asarray(transform)
            vertices = np.asarray(scene.geometry[name].vertices)
            out[node] = vertices @ transform[:3, :3].T + transform[:3, 3]
        return out

    for vendored, generated, minimum in (
        ("assets/mc70/visual/mc70_door.glb", cell.DOOR_VISUAL, 22),
        ("assets/mc70/visual/mc70_static.glb", cell.MACHINE_VISUAL, 700),
    ):
        old, new = nodes(vendored), nodes(generated)
        shared = [k for k in set(old) & set(new) if old[k].shape == new[k].shape]
        assert len(shared) >= minimum, f"{generated}: only {len(shared)} comparable nodes"
        error = max(float(np.abs(old[k] - new[k]).max()) for k in shared)
        # The float32 floor at this model's ~29 m from its origin is ~2e-6 m.
        assert error < 1e-5, f"{generated}: max |dv| = {error:.2e} m"


def test_brake_collision_is_in_the_brake_frame(geometry):
    """The convex pieces must sit about ``BRAKE_frame``, or the caliper lands wrong."""
    brake = cell.BremboBrakeAsset()
    assert len(brake.collision_meshes_mujoco) >= 8
    low = np.full(3, np.inf)
    high = np.full(3, -np.inf)
    for piece in brake.collision_meshes_mujoco:
        mesh = trimesh.load(piece, process=False, force="mesh")
        low = np.minimum(low, mesh.bounds[0])
        high = np.maximum(high, mesh.bounds[1])
    extent = (np.asarray(geometry["brake_extent"]["max"])
              - np.asarray(geometry["brake_extent"]["min"]))
    # What the pieces should cover, in the brake body frame: BRAKE_frame is the caliper's
    # bottom-face centre, so x and y are centred on it and z starts at it.
    expected_low = np.array([-0.5 * extent[0], -0.5 * extent[1], 0.0])
    expected_high = np.array([0.5 * extent[0], 0.5 * extent[1], extent[2]])
    # CoACD covers the mesh with hulls, which inflates every face by a small uniform
    # margin (~1.8 mm here). The pieces must therefore sit slightly outside the mesh on
    # every face and nowhere inside it -- an under-covering face would be a frame bug.
    assert np.all(low <= expected_low + 1e-4), f"pieces cut inside the mesh: {low}"
    assert np.all(high >= expected_high - 1e-4), f"pieces cut inside the mesh: {high}"
    margin = max(float(np.abs(low - expected_low).max()),
                 float(np.abs(high - expected_high).max()))
    assert margin < 3e-3, f"decomposition margin {margin * 1e3:.2f} mm is larger than expected"


# -- the scene the task builds --------------------------------------------------------------


@pytest.fixture(scope="module")
def task():
    from simple.tasks.h2_cnc_cell import H2CNCCellTask

    return H2CNCCellTask()


def test_door_starts_fully_open(task):
    assert task.door_initial_qpos == DOOR_RANGE[1] == 0.8
    assert task.mc70.articulate_init_joint_qpos == {DOOR_JOINT: 0.8}


def test_brake_is_declared_at_the_brake_frame(task, geometry):
    frame = geometry["frames"]["BRAKE_frame"]
    assert np.allclose(task.brake_pose.position, frame["position"], atol=0.0)
    assert np.allclose(task.brake_pose.quaternion, frame["quaternion"], atol=0.0)


def test_machine_is_placed_where_the_build_solved_it(task, geometry):
    assert np.allclose(task.machine_position, geometry["mc70_placement"]["position"], atol=0.0)
    assert np.allclose(task.machine_quaternion, geometry["mc70_placement"]["quaternion"],
                       atol=0.0)


def test_robot_keeps_its_pose_relative_to_the_machine(task):
    """Carried over from the door task, so the stance it validated is preserved."""
    from simple.tasks.h2_open_cnc_door import ROBOT_POSITION_IN_MACHINE

    import transforms3d as t3d

    rotation = t3d.quaternions.quat2mat(np.asarray(task.machine_quaternion))
    expected = np.asarray(task.machine_position) + rotation @ np.asarray(
        ROBOT_POSITION_IN_MACHINE)
    assert np.allclose(task.robot_world_position, expected, atol=1e-9)


def test_the_brake_is_the_only_layout_object(task):
    assert "brake" in task.layout.actors
    from simple.core.actor import ObjectActor

    objects = [name for name, actor in task.layout.actors.items()
               if isinstance(actor, ObjectActor)]
    assert objects == ["brake"]
