"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

MC70 CNC asset tests: MuJoCo model, articulated door, canonical handle frame.

The model is vendored in ``data/assets/mc70``; these tests pin the structural facts
``simple.assets.mc70`` declares, so a change to the asset fails here instead of silently
shifting a frame the future door-opening task depends on. Nothing outside SIMPLE is read.

    MUJOCO_GL=egl pytest scripts/tests/test_mc70.py -v
"""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")

mujoco = pytest.importorskip("mujoco")

from simple.assets.asset_manager import AssetManager  # noqa: E402
from simple.assets.mc70 import (  # noqa: E402
    BASE_BODY, DOOR_ACTUATOR, DOOR_BODY, DOOR_JOINT, DOOR_RANGE, HANDLE_COLLISION_MESHES,
    HANDLE_SITE, MC70Asset, STATIC_BODY,
)
from simple.utils import resolve_data_path  # noqa: E402


def _mjcf_path() -> str:
    """The MJCF is vendored in this repository, so a missing file is a real failure."""
    return resolve_data_path(AssetManager.create("mc70:mc70").mjcf_path)


@pytest.fixture(scope="module")
def model_data():
    model = mujoco.MjModel.from_xml_path(_mjcf_path())
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def _forward_at(model, data, door_qpos: float):
    mujoco.mj_resetData(model, data)
    data.joint(DOOR_JOINT).qpos[0] = door_qpos
    mujoco.mj_forward(model, data)


def _pose_of(data, body: str):
    return np.array(data.body(body).xpos, copy=True), np.array(data.body(body).xquat, copy=True)


def _mesh_vertices_world(model, data, mesh_name: str) -> np.ndarray:
    mesh_id = model.mesh(mesh_name).id
    start, count = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
    local = model.mesh_vert[start:start + count].reshape(-1, 3)
    geom_id = next(g for g in range(model.ngeom) if model.geom_dataid[g] == mesh_id)
    rotation = data.geom_xmat[geom_id].reshape(3, 3)
    return local @ rotation.T + data.geom_xpos[geom_id]


# ---------------------------------------------------------------------------------------
# Structure
# ---------------------------------------------------------------------------------------


def test_mjcf_is_strict_xml():
    """MuJoCo's parser is lenient; Genesis parses the same file with ElementTree."""
    import xml.etree.ElementTree as ElementTree

    ElementTree.parse(_mjcf_path())


def test_model_loads_with_the_declared_structure(model_data):
    model, _ = model_data
    assert (model.nq, model.nv, model.njnt) == (1, 1, 1)
    assert model.nbody == 4  # world + mc70_rotated + mc70 + door
    assert model.ngeom == 276
    assert model.nmesh == 276
    assert model.nu == 1
    assert model.nsite == 1
    assert model.neq == 0

    bodies = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(model.nbody)]
    assert bodies == ["world", BASE_BODY, STATIC_BODY, DOOR_BODY]
    # the machine hangs off the world with no free joint: a fixed-base scene asset
    assert model.body(BASE_BODY).jntnum == 0
    assert model.body(STATIC_BODY).jntnum == 0


def test_the_door_is_the_only_movable_part(model_data):
    """No carriage, table or spindle joint exists: the machine has exactly one DoF.

    The static body absorbs every other part of the machine. If a second movable part is
    ever added to the asset this test fails, which is the point: the simulators track the
    joints ``MC70Asset.movable_joints`` names, and that list would need extending too.
    """
    model, _ = model_data
    joints = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
    assert joints == [DOOR_JOINT]
    assert MC70Asset.movable_joints == (DOOR_JOINT,)


def test_door_joint_is_a_limited_prismatic_joint(model_data):
    model, _ = model_data
    joint = model.joint(DOOR_JOINT)
    assert model.jnt_type[joint.id] == mujoco.mjtJoint.mjJNT_SLIDE, "the door slides, not swings"
    assert np.allclose(model.jnt_axis[joint.id], [1.0, 0.0, 0.0])
    assert bool(model.jnt_limited[joint.id])
    assert np.allclose(model.jnt_range[joint.id], DOOR_RANGE)
    assert model.dof_damping[joint.id] == pytest.approx(0.1)
    assert model.dof_frictionloss[joint.id] == 0.0
    assert model.dof_armature[joint.id] == 0.0


def test_door_has_a_position_actuator_over_the_full_range(model_data):
    model, _ = model_data
    actuator = model.actuator(DOOR_ACTUATOR)
    assert model.actuator_trnid[actuator.id][0] == model.joint(DOOR_JOINT).id
    assert np.allclose(model.actuator_ctrlrange[actuator.id], DOOR_RANGE)


def test_asset_metadata_matches_the_model(model_data):
    """Everything MC70Asset declares must exist in the MJCF under that exact name."""
    model, _ = model_data
    asset = AssetManager.create("mc70:mc70")

    for joint in asset.movable_joints:
        assert model.joint(joint) is not None
    assert model.body(asset.base_body) is not None
    assert model.body(asset.door_body) is not None
    assert model.body(asset.static_body) is not None
    assert model.site(asset.handle_site) is not None
    for mesh in asset.handle_collision_meshes:
        assert model.mesh(mesh) is not None
    assert asset.usd_path is None  # no USD: mujoco / mujoco_genesis only
    assert asset.door_qpos(0.0) == DOOR_RANGE[0]
    assert asset.door_qpos(1.0) == DOOR_RANGE[1]


# ---------------------------------------------------------------------------------------
# Door kinematics
# ---------------------------------------------------------------------------------------


def test_door_translates_along_one_axis_and_never_rotates(model_data):
    model, data = model_data
    _forward_at(model, data, 0.0)
    closed_pos, closed_quat = _pose_of(data, DOOR_BODY)
    handle_closed = np.array(data.site(HANDLE_SITE).xpos, copy=True)

    for value in np.linspace(*DOOR_RANGE, 9):
        _forward_at(model, data, float(value))
        assert np.isfinite(data.qpos).all() and np.isfinite(data.xpos).all()

        pos, quat = _pose_of(data, DOOR_BODY)
        assert np.allclose(quat, closed_quat), "the door must not rotate: it is prismatic"
        # The body frame and everything riding it move by the same pure translation.
        for label, delta in (("door body", pos - closed_pos),
                             ("handle site", np.array(data.site(HANDLE_SITE).xpos) - handle_closed)):
            assert delta[0] == pytest.approx(-value, abs=1e-9), f"{label} must travel along -X"
            assert np.allclose(delta[1:], 0.0, atol=1e-9), f"{label} off-axis motion: {delta}"


def test_static_body_never_moves_with_the_door(model_data):
    model, data = model_data
    _forward_at(model, data, 0.0)
    base = _pose_of(data, BASE_BODY)
    static = _pose_of(data, STATIC_BODY)

    for value in np.linspace(*DOOR_RANGE, 5):
        _forward_at(model, data, float(value))
        assert np.allclose(_pose_of(data, BASE_BODY)[0], base[0])
        assert np.allclose(_pose_of(data, BASE_BODY)[1], base[1])
        assert np.allclose(_pose_of(data, STATIC_BODY)[0], static[0])
        assert np.allclose(_pose_of(data, STATIC_BODY)[1], static[1])


def test_door_travel_clears_a_real_opening(model_data):
    """Fully open must actually expose the machine: 0.8 m against a 0.88 m wide door."""
    model, data = model_data
    _forward_at(model, data, 0.0)
    door_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == model.body(DOOR_BODY).id]
    verts = np.vstack([
        _mesh_vertices_world(model, data, mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH,
                                                            model.geom_dataid[g]))
        for g in door_geoms
    ])
    width = verts[:, 0].max() - verts[:, 0].min()
    assert width == pytest.approx(0.878, abs=0.01)
    assert DOOR_RANGE[1] > 0.8 * width, "the door barely opens"


def test_door_stays_within_its_limits_when_driven_past_them(model_data):
    model, data = model_data
    for target, expected in ((2.0, DOOR_RANGE[1]), (-1.0, DOOR_RANGE[0])):
        mujoco.mj_resetData(model, data)
        data.actuator(DOOR_ACTUATOR).ctrl = target  # MuJoCo clamps to the ctrlrange
        for _ in range(2000):
            mujoco.mj_step(model, data)
        assert np.isfinite(data.qpos).all()
        assert data.joint(DOOR_JOINT).qpos[0] == pytest.approx(expected, abs=1e-3)
        assert DOOR_RANGE[0] - 1e-6 <= data.joint(DOOR_JOINT).qpos[0] <= DOOR_RANGE[1] + 1e-6


def test_door_actuator_drives_the_door_to_intermediate_targets(model_data):
    model, data = model_data
    for fraction in (0.25, 0.5, 0.75):
        mujoco.mj_resetData(model, data)
        target = MC70Asset.door_qpos(fraction)
        data.actuator(DOOR_ACTUATOR).ctrl = target
        for _ in range(2000):
            mujoco.mj_step(model, data)
        assert data.joint(DOOR_JOINT).qpos[0] == pytest.approx(target, abs=1e-3)


def test_no_contacts_anywhere_in_the_door_travel(model_data):
    """The door runs in its rails without touching anything MuJoCo has to resolve."""
    model, data = model_data
    for value in np.linspace(*DOOR_RANGE, 17):
        _forward_at(model, data, float(value))
        penetrating = [
            (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[c.geom1])),
             mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[c.geom2])),
             float(c.dist))
            for c in (data.contact[i] for i in range(data.ncon)) if c.dist < 0
        ]
        assert not penetrating, f"penetration at door={value:.3f}: {penetrating}"


def test_door_static_contact_exclusion_is_present(model_data):
    """One exclusion, door against the machine body: the rails would otherwise clash."""
    model, _ = model_data
    assert model.nexclude == 1
    signature = int(model.exclude_signature[0])
    pair = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, signature >> 16),
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, signature & 0xFFFF),
    }
    assert pair == {STATIC_BODY, DOOR_BODY}


# ---------------------------------------------------------------------------------------
# Canonical handle frame
# ---------------------------------------------------------------------------------------


def test_handle_site_is_on_the_door_subtree(model_data):
    model, _ = model_data
    site = model.site(HANDLE_SITE)
    assert mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.site_bodyid[site.id]) == DOOR_BODY


def test_handle_site_sits_on_the_handle_collision_geometry(model_data):
    """The frame must be anchored to collision geometry, not to a visual mesh."""
    model, data = model_data
    _forward_at(model, data, 0.0)
    bar = np.vstack([_mesh_vertices_world(model, data, mesh) for mesh in HANDLE_COLLISION_MESHES])
    site = np.array(data.site(HANDLE_SITE).xpos, copy=True)

    assert (bar.min(0) <= site).all() and (site <= bar.max(0)).all(), "site is off the bar"
    centre = (bar.min(0) + bar.max(0)) / 2
    assert np.linalg.norm(site - centre) < 1e-3, f"site is {site} not the bar centre {centre}"
    # every handle mesh is a collision geom (class="collision" -> group 3, contype 1)
    for mesh in HANDLE_COLLISION_MESHES:
        geom_id = next(g for g in range(model.ngeom) if model.geom_dataid[g] == model.mesh(mesh).id)
        assert model.geom_group[geom_id] == 3 and model.geom_contype[geom_id] == 1


def test_handle_site_axes_follow_the_handle_geometry(model_data):
    """+Z along the bar, +X out of the door's operating face."""
    model, data = model_data
    _forward_at(model, data, 0.0)
    bar = np.vstack([_mesh_vertices_world(model, data, mesh) for mesh in HANDLE_COLLISION_MESHES])
    axes = data.site(HANDLE_SITE).xmat.reshape(3, 3)

    # the bar's dominant principal axis is what +Z must align with
    _, _, principal = np.linalg.svd(bar - bar.mean(0), full_matrices=False)
    assert abs(float(np.dot(axes[:, 2], principal[0]))) > 0.999

    # +X points away from the door panel, i.e. out of the machine's operating side
    door_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == model.body(DOOR_BODY).id]
    panel = np.vstack([
        _mesh_vertices_world(model, data, mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH,
                                                            model.geom_dataid[g]))
        for g in door_geoms
    ])
    outward = bar.mean(0) - panel.mean(0)
    outward /= np.linalg.norm(outward)
    assert float(np.dot(axes[:, 0], outward)) > 0.5, "approach axis points into the door"

    # right-handed
    assert np.allclose(np.cross(axes[:, 0], axes[:, 1]), axes[:, 2], atol=1e-9)


def test_handle_site_moves_rigidly_with_the_door(model_data):
    model, data = model_data
    _forward_at(model, data, 0.0)
    closed = np.array(data.site(HANDLE_SITE).xpos, copy=True)
    closed_axes = data.site(HANDLE_SITE).xmat.reshape(3, 3).copy()

    for value in np.linspace(*DOOR_RANGE, 9):
        _forward_at(model, data, float(value))
        site = np.array(data.site(HANDLE_SITE).xpos, copy=True)
        assert np.isfinite(site).all()
        assert site - closed == pytest.approx([-value, 0.0, 0.0], abs=1e-9)
        assert np.allclose(data.site(HANDLE_SITE).xmat.reshape(3, 3), closed_axes, atol=1e-12)


def test_handle_pose_in_the_door_frame_never_changes(model_data):
    """T_door_handle is constant: the frame is rigidly attached, not re-derived per pose."""
    model, data = model_data
    reference = None
    for value in np.linspace(*DOOR_RANGE, 9):
        _forward_at(model, data, float(value))
        door_R = data.body(DOOR_BODY).xmat.reshape(3, 3)
        door_t = np.array(data.body(DOOR_BODY).xpos, copy=True)
        site_R = data.site(HANDLE_SITE).xmat.reshape(3, 3)
        site_t = np.array(data.site(HANDLE_SITE).xpos, copy=True)

        relative = np.eye(4)
        relative[:3, :3] = door_R.T @ site_R
        relative[:3, 3] = door_R.T @ (site_t - door_t)
        if reference is None:
            reference = relative
        else:
            assert np.allclose(relative, reference, atol=1e-12)
