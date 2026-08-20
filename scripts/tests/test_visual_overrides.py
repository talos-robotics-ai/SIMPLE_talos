"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

Tests for the generic per-body visual-override mechanism.

An asset declares ``visual_overrides`` to say "render this mesh for that MuJoCo body";
the Genesis backend then renders the override *instead of* the asset's own MJCF visuals
and drives it from the body pose MuJoCo reports. Nothing in the engine names an asset or
a body, so these tests exercise the mechanism generically and use the MC70 -- the only
asset that currently opts in -- as its first instance.

    MUJOCO_GL=egl pytest scripts/tests/test_visual_overrides.py -v
"""

from __future__ import annotations

import json
import os
import struct

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")

mujoco = pytest.importorskip("mujoco")

from simple.assets.asset_manager import AssetManager  # noqa: E402
from simple.assets.mc70 import (  # noqa: E402
    DOOR_ACTUATOR, DOOR_BODY, DOOR_JOINT, DOOR_RANGE, HANDLE_SITE, STATIC_BODY, VISUAL_QUAT,
)
from simple.core.asset import VisualOverride  # noqa: E402
from simple.utils import resolve_data_path  # noqa: E402

# -- minimal GLB reader ----------------------------------------------------------------
#
# Only what these tests need: node-hierarchy world transforms and POSITION accessors,
# returned Z-up. Deliberately not a general glTF loader -- the runtime never parses GLBs
# itself, Genesis does. This exists so the tests can check the shipped asset against the
# model the physics runs on without adding a dependency.
def _chunks(path: str):
    blob = open(path, "rb").read()
    json_len = struct.unpack("<I", blob[12:16])[0]
    gltf = json.loads(blob[20 : 20 + json_len])
    offset = 20 + json_len
    bin_len = struct.unpack("<I", blob[offset : offset + 4])[0]
    return gltf, blob[offset + 8 : offset + 8 + bin_len]


def _positions(gltf, binary, accessor_index):
    accessor = gltf["accessors"][accessor_index]
    view = gltf["bufferViews"][accessor["bufferView"]]
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    count = accessor["count"] * 3
    return np.frombuffer(binary, dtype=np.float32, count=count, offset=start).reshape(-1, 3).astype(
        np.float64
    )


def _node_matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    matrix = np.eye(4)
    if "scale" in node:
        matrix[:3, :3] = matrix[:3, :3] @ np.diag(node["scale"])
    if "rotation" in node:
        x, y, z, w = node["rotation"]
        matrix[:3, :3] = (
            np.array(
                [
                    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                ]
            )
            @ matrix[:3, :3]
        )
    if "translation" in node:
        matrix[:3, 3] = node["translation"]
    return matrix


def world_vertices(path: str, node: str | None = None) -> np.ndarray:
    """Vertices of ``path`` in its own world frame, Z-up.

    glTF stores Y-up, so the result is remapped ``(x, y, z) -> (x, -z, y)``, which is the
    convention Genesis loads GLBs into and the one the MJCF's meshes use.
    """
    gltf, binary = _chunks(path)
    out: list[np.ndarray] = []

    def walk(index, parent):
        entry = gltf["nodes"][index]
        matrix = parent @ _node_matrix(entry)
        if "mesh" in entry and (node is None or entry.get("name") == node):
            for primitive in gltf["meshes"][entry["mesh"]]["primitives"]:
                verts = _positions(gltf, binary, primitive["attributes"]["POSITION"])
                world = verts @ matrix[:3, :3].T + matrix[:3, 3]
                out.append(np.stack([world[:, 0], -world[:, 2], world[:, 1]], axis=1))
        for child in entry.get("children", []):
            walk(child, matrix)

    for root in gltf["scenes"][gltf.get("scene", 0)]["nodes"]:
        walk(root, np.eye(4))
    if not out:
        raise KeyError(f"no mesh node {node!r} in {path}")
    return np.vstack(out)


def node_names(path: str) -> list[str]:
    gltf, _ = _chunks(path)
    return [n.get("name", "") for n in gltf["nodes"]]


#: ``T_body_visual`` the MC70 declares, as a rotation matrix: 180 deg about Z.
RZ180 = np.diag([-1.0, -1.0, 1.0])

#: Door positions the body->visual offset must stay constant across, including both
#: end-stops of the MuJoCo joint range.
DOOR_POSITIONS = (0.0, 0.2, 0.4, 0.6, 0.7114, 0.78, 0.8)


# -- metadata: resolution, declaration, body names -------------------------------------


def test_override_metadata_resolves_paths():
    """Every declared override path exists on disk and is inside the asset tree."""
    asset = AssetManager.create("mc70:mc70")
    assert asset.visual_overrides, "the MC70 is expected to declare visual overrides"
    for override in asset.visual_overrides:
        resolved = resolve_data_path(override.path)
        assert os.path.isfile(resolved), f"{override.path} -> {resolved}"
        assert os.path.getsize(resolved) > 0
        # Runtime must not reach outside the vendored asset tree (no Blender sources).
        assert "assets/mc70/visual/" in override.path.replace(os.sep, "/")


def test_override_bodies_exist_in_mujoco():
    """Each override names a body the compiled MuJoCo model actually has."""
    asset = AssetManager.create("mc70:mc70")
    model = mujoco.MjModel.from_xml_path(resolve_data_path(asset.mjcf_path))
    bodies = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(model.nbody)
    }
    for override in asset.visual_overrides:
        assert override.body in bodies, f"'{override.body}' not in {sorted(b for b in bodies if b)}"
    assert {o.body for o in asset.visual_overrides} == {STATIC_BODY, DOOR_BODY}


def test_declared_transform_is_the_derived_one():
    """``T_body_visual`` is a pure 180 deg rotation about Z, with no translation."""
    import transforms3d as t3d

    asset = AssetManager.create("mc70:mc70")
    for override in asset.visual_overrides:
        assert override.quat == VISUAL_QUAT
        assert override.pos == (0.0, 0.0, 0.0)
        assert override.scale == 1.0
        np.testing.assert_allclose(t3d.quaternions.quat2mat(override.quat), RZ180, atol=1e-12)


def test_visual_override_defaults_are_identity():
    """An override that declares only a body and a path is a no-offset override."""
    override = VisualOverride(body="b", path="p")
    assert override.pos == (0.0, 0.0, 0.0)
    assert override.quat == (1.0, 0.0, 0.0, 0.0)
    assert override.scale == 1.0


def test_assets_without_overrides_declare_none():
    """The mechanism is opt-in: assets that do not declare it keep the MJCF visual path."""
    from simple.core.asset import ArticulatedAsset

    assert ArticulatedAsset.visual_overrides == ()
    plain = AssetManager.create("articulated:3")  # a generic articulated door
    assert getattr(plain, "visual_overrides", ()) == ()


# -- geometric agreement with the model the physics runs on ----------------------------


def _mj_visual_vertices(model, data, body_name):
    """World-frame vertices of one body's ``group=2`` (visual) mesh geoms."""
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    chunks = []
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] != body_id or model.geom_group[geom] != 2:
            continue
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        verts = model.mesh_vert[start : start + model.mesh_vertnum[mesh]].astype(np.float64)
        rot = np.asarray(data.geom_xmat[geom]).reshape(3, 3)
        chunks.append(verts @ rot.T + np.asarray(data.geom_xpos[geom]))
    return np.vstack(chunks)


def _body_matrix(data, name):
    matrix = np.eye(4)
    matrix[:3, :3] = np.asarray(data.body(name).xmat).reshape(3, 3)
    matrix[:3, 3] = np.asarray(data.body(name).xpos)
    return matrix


def test_override_geometry_matches_the_mjcf_visuals():
    """The overrides describe the same machine as the MJCF's own visual meshes.

    Union-vs-union, so the comparison is insensitive to which body a given part is
    attached to: the door GLB deliberately carries hardware the MJCF renders on the static
    body. Both directions are checked, so neither side may have geometry the other lacks.
    """
    pytest.importorskip("scipy")
    from scipy.spatial import cKDTree

    asset = AssetManager.create("mc70:mc70")
    model = mujoco.MjModel.from_xml_path(resolve_data_path(asset.mjcf_path))
    data = mujoco.MjData(model)
    data.qpos[:] = 0.0
    mujoco.mj_kinematics(model, data)

    mj = np.vstack(
        [_mj_visual_vertices(model, data, STATIC_BODY), _mj_visual_vertices(model, data, DOOR_BODY)]
    )
    glb = np.vstack(
        [
            (world_vertices(resolve_data_path(o.path)) @ RZ180.T) @ _body_matrix(data, o.body)[:3, :3].T
            + _body_matrix(data, o.body)[:3, 3]
            for o in asset.visual_overrides
        ]
    )
    forward = cKDTree(glb).query(mj)[0].max()
    backward = cKDTree(mj).query(glb)[0].max()
    # float32 vertex spacing at the machine's ~29 m from the asset origin is ~2e-6 m.
    assert forward < 1e-5, f"MuJoCo visual vertex {forward:.2e} m from the nearest GLB vertex"
    assert backward < 1e-5, f"GLB vertex {backward:.2e} m from the nearest MuJoCo visual vertex"


def test_visual_handle_matches_the_mjcf_visual_handle():
    """The GLB handle sits where the MJCF's visual handle always sat.

    ``door_handle_site`` is derived from the *collision* handle, which is 10.4 mm from the
    visual one; that offset predates this asset and is not what this test is about.
    """
    asset = AssetManager.create("mc70:mc70")
    model = mujoco.MjModel.from_xml_path(resolve_data_path(asset.mjcf_path))
    data = mujoco.MjData(model)
    data.qpos[:] = 0.0
    mujoco.mj_kinematics(model, data)

    chrome = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "FAMUP_CROMATO")
    door_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, DOOR_BODY)
    chunks = []
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] != door_id or model.geom_group[geom] != 2:
            continue
        if model.geom_matid[geom] != chrome:
            continue
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        verts = model.mesh_vert[start : start + model.mesh_vertnum[mesh]].astype(np.float64)
        rot = np.asarray(data.geom_xmat[geom]).reshape(3, 3)
        chunks.append(verts @ rot.T + np.asarray(data.geom_xpos[geom]))
    mj_handle = np.vstack(chunks)

    door_override = next(o for o in asset.visual_overrides if o.body == DOOR_BODY)
    verts = world_vertices(resolve_data_path(door_override.path), node="None.277")
    body = _body_matrix(data, DOOR_BODY)
    glb_handle = (verts @ RZ180.T) @ body[:3, :3].T + body[:3, 3]

    mj_centre = (mj_handle.min(0) + mj_handle.max(0)) / 2
    glb_centre = (glb_handle.min(0) + glb_handle.max(0)) / 2
    assert np.linalg.norm(mj_centre - glb_centre) < 1e-4

    # ... and the pre-existing visual-vs-collision handle offset is unchanged.
    site = np.asarray(data.site(HANDLE_SITE).xpos)
    assert 0.010 < float(np.linalg.norm(glb_centre - site)) < 0.011


# -- generic engine behaviour: errors, ownership, snapshot plumbing --------------------


class _StubSim:
    """Just enough of ``MujocoSimulator`` for :func:`snapshot_from_mujoco`."""

    def __init__(self, data):
        self.mjData = data
        self.render_step = 0
        self.articulated_object_joints = ()

    def get_robot_qpos(self):  # pragma: no cover - not reached in these tests
        return {}


def _mc70_model_data():
    asset = AssetManager.create("mc70:mc70")
    model = mujoco.MjModel.from_xml_path(resolve_data_path(asset.mjcf_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def test_unknown_override_body_raises_a_named_error():
    """A body that does not exist is reported by name, with the model's bodies listed."""
    from simple.engines.genesis import MujocoRenderState, snapshot_from_mujoco

    model, data = _mc70_model_data()
    with pytest.raises(KeyError) as excinfo:
        snapshot_from_mujoco(
            _StubSim(data),
            MujocoRenderState(model),
            robot_base_body=None,
            robot_joint_names=(DOOR_JOINT,),
            visual_override_bodies=("no_such_body",),
            ground_geom=None,
        )
    message = str(excinfo.value)
    assert "no_such_body" in message
    assert STATIC_BODY in message and DOOR_BODY in message


def test_snapshot_carries_override_body_poses():
    """The snapshot is what moves body poses across, so overrides must ride in it."""
    from simple.engines.genesis import MujocoRenderState, snapshot_from_mujoco

    model, data = _mc70_model_data()
    snapshot = snapshot_from_mujoco(
        _StubSim(data),
        MujocoRenderState(model),
        robot_base_body=None,
        robot_joint_names=(DOOR_JOINT,),
        visual_override_bodies=(STATIC_BODY, DOOR_BODY),
        ground_geom=None,
    )
    assert set(snapshot.visual_overrides) == {STATIC_BODY, DOOR_BODY}
    for body in (STATIC_BODY, DOOR_BODY):
        np.testing.assert_allclose(
            snapshot.visual_overrides[body].pos, data.body(body).xpos, atol=0
        )
    # A snapshot for an asset without overrides carries none, and nothing else changes.
    plain = snapshot_from_mujoco(
        _StubSim(data),
        MujocoRenderState(model),
        robot_base_body=None,
        robot_joint_names=(DOOR_JOINT,),
        ground_geom=None,
    )
    assert plain.visual_overrides == {}


def test_missing_override_file_names_the_body():
    """A path that does not resolve fails with the body that asked for it."""
    from simple.engines.genesis import GenesisSimulator

    spec = VisualOverride(body="door", path="assets/mc70/visual/does_not_exist.glb")
    with pytest.raises(FileNotFoundError) as excinfo:
        GenesisSimulator._resolve_visual_override_path("door", spec)
    message = str(excinfo.value)
    assert "door" in message and "does_not_exist.glb" in message


def test_two_assets_cannot_claim_the_same_body():
    """Overlapping overrides are a scene-authoring error, not silently resolved."""
    import types

    from simple.engines.genesis import GenesisSimulator

    class _Asset:
        visual_overrides = (VisualOverride(body="shared", path="p"),)

    layout = types.SimpleNamespace(
        actors={"a": types.SimpleNamespace(asset=_Asset()), "b": types.SimpleNamespace(asset=_Asset())}
    )
    stub = types.SimpleNamespace(task=types.SimpleNamespace(layout=layout))
    with pytest.raises(ValueError, match="shared"):
        GenesisSimulator._visual_override_specs(stub)


def test_specs_are_collected_from_any_asset_not_just_articulated():
    """The mechanism is asset-agnostic: a plain object actor opts in the same way."""
    import types

    from simple.engines.genesis import GenesisSimulator

    class _RigidAsset:
        visual_overrides = (VisualOverride(body="widget", path="p/widget.glb"),)

    layout = types.SimpleNamespace(
        actors={
            "plain": types.SimpleNamespace(asset=object()),          # no attribute at all
            "widget": types.SimpleNamespace(asset=_RigidAsset()),    # opts in
            "camera_like": types.SimpleNamespace(),                  # no asset at all
        }
    )
    stub = types.SimpleNamespace(task=types.SimpleNamespace(layout=layout))
    specs = GenesisSimulator._visual_override_specs(stub)
    assert set(specs) == {"widget"}
    assert specs["widget"].path == "p/widget.glb"


def test_body_to_visual_offset_is_constant_over_the_joint_range():
    """``T_body_visual`` must not depend on the joint value, at either end-stop.

    Pure kinematics: composing the declared offset with the body pose MuJoCo reports must
    reproduce a rigid transform that is the same at every door position, and the door
    visual must translate by exactly ``-door_slide`` relative to the static one.
    """
    model, data = _mc70_model_data()
    asset = AssetManager.create("mc70:mc70")
    offsets = {o.body: o for o in asset.visual_overrides}
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, DOOR_JOINT)
    address = model.jnt_qposadr[joint]

    expected = np.eye(4)
    expected[:3, :3] = RZ180
    reference = None
    for position in DOOR_POSITIONS:
        assert DOOR_RANGE[0] <= position <= DOOR_RANGE[1]
        data.qpos[address] = position
        mujoco.mj_kinematics(model, data)

        world = {}
        for body, override in offsets.items():
            body_matrix = _body_matrix(data, body)
            offset = np.eye(4)
            offset[:3, :3] = RZ180
            offset[:3, 3] = override.pos
            world[body] = body_matrix @ offset
            # the offset is exactly what was declared, at every position
            np.testing.assert_allclose(np.linalg.inv(body_matrix) @ world[body], expected, atol=1e-9)

        delta = world[DOOR_BODY][:3, 3] - world[STATIC_BODY][:3, 3]
        if reference is None:
            reference = delta
        travel = delta - reference
        np.testing.assert_allclose(travel, [-position, 0.0, 0.0], atol=1e-9)


def test_mjcf_visual_geoms_still_exist_for_physics_users():
    """Overriding the render path must not remove anything from the MuJoCo model."""
    model, _ = _mc70_model_data()
    visual = int((model.geom_group == 2).sum())
    collision = int((model.geom_group == 3).sum())
    assert (visual, collision) == (56, 220), (visual, collision)
    assert model.njnt == 1 and model.nq == 1


# -- renderer paths --------------------------------------------------------------------
#
# These build a real Genesis scene, so they are the slow ones. They assert the properties
# that only show up once the backend is running: that the override entities exist, that the
# overridden MJCF geometry is genuinely not drawn a second time, that the entities track
# their MuJoCo bodies, and that none of it advances any physics. Both renderers go through
# the same `set_states` path, so they are parametrised rather than duplicated.


def _mc70_sims(renderer):
    import sys

    sys.path.insert(0, "scripts")
    from mc70_genesis_check import MC70ValidationTask

    from simple.engines.genesis import GenesisSimulator
    from simple.engines.mujoco import MujocoSimulator

    task = MC70ValidationTask(width=320, height=180)
    mujoco_sim = MujocoSimulator(task, headless=True)
    mujoco_sim.update_layout()
    mujoco_sim.step(render=False)
    genesis_sim = GenesisSimulator(task, headless=True, renderer=renderer)
    genesis_sim.update_layout()
    genesis_sim.step(mujoco_sim)
    return task, mujoco_sim, genesis_sim


@pytest.mark.parametrize("renderer", ["raster", "nyx"])
def test_renderer_path_renders_overrides_once_and_advances_no_physics(renderer):
    pytest.importorskip("genesis")
    if renderer == "nyx":
        pytest.importorskip("gs_nyx")
        pytest.importorskip("gs_nyx_plugin")

    from simple.engines.genesis import _as_numpy, _pose_to_matrix

    task, mujoco_sim, genesis_sim = _mc70_sims(renderer)
    try:
        # the overrides exist, one per declared body
        assert set(genesis_sim.visual_overrides) == {STATIC_BODY, DOOR_BODY}

        # ... and the geometry they replace is not drawn a second time. The MJCF entity is
        # still there with its links and joints; it just contributes no visual geoms.
        assert len(genesis_sim.articulated.vgeoms) == 0
        assert {link.name for link in genesis_sim.articulated.links} >= {STATIC_BODY, DOOR_BODY}
        assert [joint.name for joint in genesis_sim.articulated.joints] == [DOOR_JOINT]

        # each entity sits at T_world_body @ T_body_visual, at both ends of the joint range
        offsets = {o.body: o for o in task.mc70.visual_overrides}
        for position in (DOOR_RANGE[0], DOOR_RANGE[1]):
            mujoco_sim.mjData.actuator("door_position").ctrl = position
            for _ in range(400):
                mujoco_sim.step(render=False)
            genesis_sim.step(mujoco_sim)
            for body, override in offsets.items():
                offset = np.eye(4)
                offset[:3, :3] = RZ180
                offset[:3, 3] = override.pos
                expected = _body_matrix(mujoco_sim.mjData, body) @ offset
                entity = genesis_sim.visual_overrides[body]
                actual = _pose_to_matrix(_as_numpy(entity.get_pos()), _as_numpy(entity.get_quat()))
                np.testing.assert_allclose(actual, expected, atol=1e-5)

        images = genesis_sim.render()
        assert set(images) == set(task.layout.cameras)
        for image in images.values():
            assert image.shape == (180, 320, 3) and image.dtype == np.uint8

        # nothing in any of that stepped Genesis
        genesis_sim.assert_no_physics_advanced()
        assert genesis_sim.scene.t == 0
    finally:
        genesis_sim.close()
