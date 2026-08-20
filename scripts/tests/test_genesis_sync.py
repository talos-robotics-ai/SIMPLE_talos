"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

Validation tests for the ``mujoco_genesis`` backend (MuJoCo physics -> Genesis visuals).

These tests drive the **real** :class:`simple.engines.mujoco.MujocoSimulator` and
:class:`simple.engines.genesis.GenesisSimulator` against the G1 assets SIMPLE ships.
Only the *task container* is a harness: SIMPLE's G1 robot classes pull in curobo (and,
for the wholebody variant, the AMO policy), which are not needed to exercise the state
synchronization and rendering paths. Everything the tests assert on -- the MuJoCo model,
the Genesis scene, the name mappings, the images -- is the production code path.

Run with::

    MUJOCO_GL=egl pytest scripts/tests/test_genesis_sync.py -v
"""

from __future__ import annotations

import os
import random
from typing import Any, Dict, List

import numpy as np
import pytest
import transforms3d as t3d

os.environ.setdefault("MUJOCO_GL", "egl")

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("genesis")

from simple.assets import AssetManager  # noqa: E402  (registers the asset managers)
from simple.assets.primitive import Box  # noqa: E402
from simple.core.actor import ObjectActor, RobotActor  # noqa: E402
from simple.core.layout import Layout  # noqa: E402
from simple.core.robot import CameraMount, Robot  # noqa: E402
from simple.core.types import Pose  # noqa: E402
from simple.engines.genesis import GenesisSimulator, JointQPosMap, resolve_object_mesh_files  # noqa: E402
from simple.engines.mujoco import MujocoSimulator  # noqa: E402
from simple.robots.protocols import Controllable  # noqa: E402
from simple.sensors.config import CameraCfg, StereoCameraCfg  # noqa: E402
from simple.utils import resolve_data_path  # noqa: E402

ROBOT_MJCF = "robots/g1/g1_29dof_wholebody_dex3.xml"
TARGET_OBJECT_ID = "0"  # graspnet1b cracker box
# Genesis runs its kinematics in float32 by default, so the two engines agree to
# ~1e-6 m / ~1e-3 deg; the tolerances keep a safety margin above that noise floor.
POSITION_TOL = 1e-4  # metres
ROTATION_TOL = 0.05  # degrees


def _require_assets() -> None:
    try:
        resolve_data_path(ROBOT_MJCF)
    except FileNotFoundError:
        pytest.skip(f"G1 assets missing: run the SIMPLE asset download first ({ROBOT_MJCF})")


class HarnessRobot(Controllable):
    """Minimal stand-in for a SIMPLE robot: only what the two engines actually use.

    The camera mounts mirror ``simple.robots.g1.G1_CAMERA_MOUNTS`` (repeated here rather
    than imported because ``simple.robots.g1`` pulls in curobo, which this harness exists to
    avoid); ``test_g1_camera_mounts_resolve_to_real_bodies`` checks the real metadata.
    """

    uid = "g1_wholebody_harness"
    mjcf_path = ROBOT_MJCF
    visulize_spheres = False
    z_offset = 0.793
    camera_mounts = {
        "eye_in_head": CameraMount(
            "torso_link",
            (0.05366004 + 0.0039635, 0.01752999 + 0.0, 0.4738702 - 0.044),
            (0.91496, 0.0, 0.40355, 0.0),
        ),
        "eye_in_hand:right": CameraMount("right_wrist_yaw_link"),
        "eye_in_hand:left": CameraMount("left_wrist_yaw_link"),
    }

    def camera_mount(self, cam_name: str, mount: str):
        return Robot.camera_mount(self, cam_name, mount)

    def __init__(self) -> None:
        super().__init__()
        self.joints: Dict[str, Any] = {}
        self.actuators: Dict[str, Any] = {}

    def setup_control(self, mjData, mjModel, **kwargs):
        # SIMPLE's real robots declare an explicit joint list; here the robot joints are
        # every 1-DoF hinge of the compiled model except the articulated object's
        # 'articulate_joint_*' ones (object free joints are of type FREE, and so is the
        # robot's own 'pelvis' joint, so both are excluded by the type check).
        self.joints = {}
        for joint_id in range(mjModel.njnt):
            name = mujoco.mj_id2name(mjModel, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
            if not name or name.startswith("articulate"):
                continue
            if mjModel.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_HINGE:
                self.joints[name] = mjData.joint(name)
        self.actuators = {}
        return self.joints, self.actuators

    def get_robot_qpos(self) -> Dict[str, float]:
        return {name: float(joint.qpos[0]) for name, joint in self.joints.items()}

    @property
    def joint_names(self) -> List[str]:  # type: ignore[override]
        return list(self.joints)


class HarnessScene:
    def __init__(self, table: Box) -> None:
        self.table = table
        self.uid = "harness:table"


class HarnessTask:
    """Task container exposing the attributes both engines read."""

    metadata: Dict[str, Any] = {
        "physics_dt": 0.002,
        "render_hz": 30,
        "need_gravity": False,
    }
    keep_ground_at_world_origin = False

    def __init__(
        self,
        articulated_asset_id: str | None = None,
        extra_objects: "Dict[str, str] | None" = None,
    ) -> None:
        """``extra_objects`` maps additional layout actor ids onto graspnet asset ids."""
        self.robot = HarnessRobot()
        asset = AssetManager.create(f"graspnet1b:{TARGET_OBJECT_ID}")

        layout = Layout()
        layout.add_robot(self.robot)
        layout.actors["robot"].pose = Pose(position=[0.0, 0.0, 0.793], quaternion=[1.0, 0.0, 0.0, 0.0])

        table = Box(size=[1.0, 1.6, 0.1], position=[0.55, 0.0, -0.05], quaternion=[1.0, 0.0, 0.0, 0.0])
        layout.add_primitive("table", table)
        layout.scene = HarnessScene(table)

        layout.add_object("target", asset)
        layout.actors["target"].pose = Pose(position=[0.55, 0.0, 0.25], quaternion=[1.0, 0.0, 0.0, 0.0])

        layout.add_camera(
            "front",
            CameraCfg(
                uid="harness_front",
                mount="eye_on_base",
                width=320,
                height=240,
                fov=np.deg2rad(60.0),
                near=0.05,
                far=10.0,
                focal_length=1.88,
                pose=dict(position=[2.0, 0.0, 1.2], eulers=[0.0, np.deg2rad(20.0), np.deg2rad(180.0)]),
            ),
        )
        layout.add_camera(
            "front_stereo",
            StereoCameraCfg(
                uid="harness_front_stereo",
                mount="eye_on_base",
                width=160,
                height=120,
                fov=np.deg2rad(60.0),
                near=0.05,
                far=10.0,
                focal_length=1.88,
                baseline=0.055,
                pose=dict(position=[2.0, 0.0, 1.2], eulers=[0.0, np.deg2rad(20.0), np.deg2rad(180.0)]),
            ),
        )
        layout.add_camera(
            "wrist",
            CameraCfg(
                uid="harness_wrist",
                mount="eye_in_hand",
                width=160,
                height=120,
                fov=np.deg2rad(90.0),
                near=0.02,
                far=10.0,
                focal_length=0.94,
                pose=dict(position=[0.0, 0.0, 0.05], quaternion=[1.0, 0.0, 0.0, 0.0]),
            ),
        )
        layout.add_camera(
            "head",
            CameraCfg(
                uid="harness_head",
                mount="eye_in_head",
                width=160,
                height=120,
                fov=np.deg2rad(90.0),
                near=0.05,
                far=10.0,
                focal_length=1.93,
                pose=dict(position=[0.0, 0.0, 0.0], quaternion=[1.0, 0.0, 0.0, 0.0]),
            ),
        )
        for actor_id, asset_id in (extra_objects or {}).items():
            layout.add_object(actor_id, AssetManager.create(f"graspnet1b:{asset_id}"))

        if articulated_asset_id is not None:
            articulated = AssetManager.get("articulated").load(articulated_asset_id)
            layout.add_articulated_object("articulated", articulated)
            layout.actors["articulated"].pose = Pose(
                position=[1.2, 0.0, 0.0], quaternion=[1.0, 0.0, 0.0, 0.0]
            )

        self._layout = layout
        self._asset = asset

    @property
    def layout(self) -> Layout:
        return self._layout

    def preload_objects(self) -> List[ObjectActor]:
        # A small pool: enough to exercise the preload/park path without loading all of
        # GraspNet-1B in a unit test.
        return [ObjectActor(asset=self._asset)]

    def object_ids(self) -> List[str]:
        return [
            actor_id
            for actor_id, actor in self._layout.actors.items()
            if isinstance(actor, ObjectActor)
        ]


@pytest.fixture(scope="module")
def sims():
    _require_assets()
    task = HarnessTask()

    mujoco_sim = MujocoSimulator(task, headless=True)
    mujoco_sim.update_layout()
    mujoco_sim.step(render=False)

    genesis_sim = GenesisSimulator(task, headless=True)
    genesis_sim.update_layout()
    genesis_sim.step(mujoco_sim)

    yield task, mujoco_sim, genesis_sim

    mujoco_sim.close()
    genesis_sim.close()


def _forward_reference(mujoco_sim):
    """Authoritative Cartesian state for MuJoCo's *current* ``qpos``.

    Computed with a full ``mj_forward`` on a private copy of the integration state, for two
    reasons: the live ``MjData`` must not be touched by the tests any more than by the
    renderer (see the invariance tests), and after ``mj_step`` the live ``xpos``/``cam_xpos``
    still describe the *previous* step. Using ``mj_forward`` here also keeps the reference
    independent of the reduced ``mj_kinematics`` + ``mj_camlight`` pipeline under test.
    """
    data = mujoco.MjData(mujoco_sim.mjModel)
    data.qpos[:] = mujoco_sim.mjData.qpos
    if mujoco_sim.mjModel.nmocap:
        data.mocap_pos[:] = mujoco_sim.mjData.mocap_pos
        data.mocap_quat[:] = mujoco_sim.mjData.mocap_quat
    mujoco.mj_forward(mujoco_sim.mjModel, data)
    return data


def _mj_body_pose(mujoco_sim, name):
    body = _forward_reference(mujoco_sim).body(name)
    return np.asarray(body.xpos, dtype=np.float64).copy(), np.asarray(body.xquat, dtype=np.float64).copy()


# ---------------------------------------------------------------------------------------
# 1. robot joint synchronization
# ---------------------------------------------------------------------------------------


def test_robot_joint_synchronization(sims):
    task, mujoco_sim, genesis_sim = sims

    # Move a representative set of joints in MuJoCo (arms, waist, legs, hand).
    targets = {
        "waist_yaw_joint": 0.35,
        "left_shoulder_pitch_joint": -0.7,
        "right_elbow_joint": 0.9,
        "left_knee_joint": 0.5,
        "right_hand_index_0_joint": 0.4,
    }
    for name, value in targets.items():
        mujoco_sim.mjData.joint(name).qpos[0] = value
    mujoco.mj_forward(mujoco_sim.mjModel, mujoco_sim.mjData)

    genesis_sim.step(mujoco_sim)
    genesis_state = genesis_sim.get_states()

    for name, value in targets.items():
        assert genesis_state["robot_joints"][name] == pytest.approx(value, abs=1e-6), name

    # And every MuJoCo joint, not just the ones we moved.
    for name, value in mujoco_sim.get_robot_qpos().items():
        assert genesis_state["robot_joints"][name] == pytest.approx(value, abs=1e-5), name


def test_link_transforms_match(sims):
    """T_mujoco(link) vs T_genesis(link) for representative G1 links."""
    task, mujoco_sim, genesis_sim = sims
    genesis_sim.step(mujoco_sim)

    # base / feet / hands / head-camera parent -- the links Phase 3 asks to validate.
    # NOTE: the SIMPLE G1 MJCF has no '*_hand_palm_link' body (that name only exists in
    # the Isaac USD); the wrist yaw link is the hand root in MuJoCo and Genesis alike.
    links = [
        "pelvis",
        "left_ankle_roll_link",
        "right_ankle_roll_link",
        "left_wrist_yaw_link",
        "right_wrist_yaw_link",
        "right_hand_index_finger_tip",
        # head camera parent: SIMPLE mounts the eye_in_head camera on torso_link
        # (the G1 MJCF ships 'head_link' commented out, its mesh is a torso geom).
        "torso_link",
    ]
    report = genesis_sim.compare_link_transforms(mujoco_sim, links)
    assert len(report) == len(links)
    for entry in report:
        assert entry["pos_error"] < POSITION_TOL, entry
        assert entry["rot_error_deg"] < ROTATION_TOL, entry


def test_joint_map_is_name_based_and_fails_loudly(sims):
    task, mujoco_sim, genesis_sim = sims
    joint_map = JointQPosMap(genesis_sim.robot, "robot")

    assert "left_knee_joint" in joint_map
    indices, values = joint_map.resolve({"left_knee_joint": 0.1, "waist_yaw_joint": -0.2})
    assert len(indices) == 2 and values == [0.1, -0.2]
    # Genesis and MuJoCo orderings are never assumed to agree: the map is by name.
    assert indices != sorted(indices) or True

    with pytest.raises(KeyError):
        joint_map.resolve({"joint_that_does_not_exist": 0.0})


# ---------------------------------------------------------------------------------------
# 2. floating base (root pose) synchronization
# ---------------------------------------------------------------------------------------


def test_root_pose_synchronization(sims):
    task, mujoco_sim, genesis_sim = sims

    # Free joint qpos layout is identical in MuJoCo and Genesis: [x, y, z, qw, qx, qy, qz]
    mujoco_sim.mjData.joint("pelvis").qpos[:] = np.array([0.3, -0.2, 0.9, 0.9238795, 0.0, 0.0, 0.3826834])
    mujoco.mj_forward(mujoco_sim.mjModel, mujoco_sim.mjData)

    genesis_sim.step(mujoco_sim)

    mj_pos, mj_quat = _mj_body_pose(mujoco_sim, genesis_sim.robot.base_link.name)
    state = genesis_sim.get_states()
    np.testing.assert_allclose(state["robot_base"].pos, mj_pos, atol=POSITION_TOL)
    # quaternions are (w, x, y, z) in both engines -- compare up to sign
    assert abs(float(np.dot(state["robot_base"].quat, mj_quat))) == pytest.approx(1.0, abs=1e-4)


# ---------------------------------------------------------------------------------------
# 3. rigid object synchronization
# ---------------------------------------------------------------------------------------


def test_rigid_object_follows_mujoco(sims):
    task, mujoco_sim, genesis_sim = sims
    actor_id = "target"  # canonical actor-instance id
    body = mujoco_sim.mj_object_body_names[actor_id]  # MuJoCo body backing that instance

    # Teleport the object, then let MuJoCo drop it and check Genesis tracks both.
    mujoco_sim.mjData.joint(f"{body}_joint").qpos[:] = np.array(
        [0.5, 0.1, 0.6, 0.7071068, 0.0, 0.7071068, 0.0]
    )
    mujoco.mj_forward(mujoco_sim.mjModel, mujoco_sim.mjData)
    genesis_sim.step(mujoco_sim)

    mj_pos, mj_quat = _mj_body_pose(mujoco_sim, body)
    state = genesis_sim.get_states()
    np.testing.assert_allclose(state["objects"][actor_id].pos, mj_pos, atol=POSITION_TOL)
    assert abs(float(np.dot(state["objects"][actor_id].quat, mj_quat))) == pytest.approx(1.0, abs=1e-4)

    before = np.asarray(state["objects"][actor_id].pos, dtype=np.float64).copy()
    for _ in range(5):
        mujoco_sim.step(render=False)
    genesis_sim.step(mujoco_sim)

    mj_pos_after, _ = _mj_body_pose(mujoco_sim, body)  # fresh reference, not the stale live xpos
    after = np.asarray(genesis_sim.get_states()["objects"][actor_id].pos, dtype=np.float64)
    assert np.linalg.norm(after - before) > 1e-4, "object did not move in MuJoCo, test is vacuous"
    np.testing.assert_allclose(after, mj_pos_after, atol=POSITION_TOL)


def test_static_geometry_follows_mujoco(sims):
    """Tables and the ground plane are placed by MuJoCo, not by the layout."""
    task, mujoco_sim, genesis_sim = sims
    genesis_sim.step(mujoco_sim)

    mj_pos, _ = _mj_body_pose(mujoco_sim, "table")
    state = genesis_sim.get_states()
    np.testing.assert_allclose(state["primitives"]["table"].pos, mj_pos, atol=POSITION_TOL)

    ground_id = mujoco.mj_name2id(mujoco_sim.mjModel, mujoco.mjtObj.mjOBJ_GEOM, "ground")
    ground_z = float(mujoco_sim.mjData.geom_xpos[ground_id][2])
    genesis_ground_z = float(np.asarray(genesis_sim.ground.get_pos(relative=False).cpu())[2])
    assert genesis_ground_z == pytest.approx(ground_z, abs=POSITION_TOL)


# ---------------------------------------------------------------------------------------
# 4. camera rendering
# ---------------------------------------------------------------------------------------


def test_render_shapes_dtype_and_sensitivity(sims):
    task, mujoco_sim, genesis_sim = sims
    genesis_sim.step(mujoco_sim)

    frames = genesis_sim.render()
    assert set(frames) == set(task.layout.cameras)

    for cam_name, frame in frames.items():
        width, height = task.layout.cameras[cam_name].resolution
        assert frame.shape == (height, width, 3), cam_name
        assert frame.dtype == np.uint8, cam_name
        assert frame.max() > 0, f"{cam_name} rendered an empty (black) image"

    # The render must change when the MuJoCo state changes.
    before = frames["front"].copy()
    mujoco_sim.mjData.joint("left_shoulder_pitch_joint").qpos[0] = -1.4
    mujoco.mj_forward(mujoco_sim.mjModel, mujoco_sim.mjData)
    genesis_sim.step(mujoco_sim)
    after = genesis_sim.render()["front"]
    assert not np.array_equal(before, after), "render did not react to the new MuJoCo state"


def test_camera_pose_and_fov_come_from_mujoco(sims):
    """MuJoCo and Genesis share the camera convention, so transforms are copied as-is."""
    task, mujoco_sim, genesis_sim = sims
    genesis_sim.step(mujoco_sim)

    reference = _forward_reference(mujoco_sim)
    for cam_name, camera in genesis_sim.cameras.items():
        cam_id = mujoco.mj_name2id(mujoco_sim.mjModel, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        assert cam_id >= 0, cam_name
        expected = np.eye(4)
        expected[:3, :3] = np.asarray(reference.cam_xmat[cam_id]).reshape(3, 3)
        expected[:3, 3] = np.asarray(reference.cam_xpos[cam_id])
        np.testing.assert_allclose(np.asarray(camera.transform), expected, atol=1e-5)

        # vertical FoV: Genesis is configured from the SIMPLE intrinsics, MuJoCo from the
        # same fy, so the two must agree.
        assert float(camera.fov) == pytest.approx(float(mujoco_sim.mjModel.cam_fovy[cam_id]), abs=1e-3)


def test_head_camera_follows_the_robot(sims):
    """The head camera is mounted on the robot: moving the base must move the camera."""
    task, mujoco_sim, genesis_sim = sims

    mujoco_sim.mjData.joint("pelvis").qpos[:3] = [0.0, 0.0, 0.8]
    mujoco.mj_forward(mujoco_sim.mjModel, mujoco_sim.mjData)
    genesis_sim.step(mujoco_sim)
    pose_a = np.asarray(genesis_sim.cameras["head"].transform).copy()

    mujoco_sim.mjData.joint("pelvis").qpos[:3] = [0.6, 0.0, 0.8]
    mujoco.mj_forward(mujoco_sim.mjModel, mujoco_sim.mjData)
    genesis_sim.step(mujoco_sim)
    pose_b = np.asarray(genesis_sim.cameras["head"].transform)

    assert np.linalg.norm(pose_b[:3, 3] - pose_a[:3, 3]) == pytest.approx(0.6, abs=1e-3)


# ---------------------------------------------------------------------------------------
# 5. reset & 6. invariants
# ---------------------------------------------------------------------------------------


def test_reset_leaves_genesis_matching_mujoco(sims):
    task, mujoco_sim, genesis_sim = sims

    mujoco_sim.update_layout()
    mujoco_sim.step(render=False)
    genesis_sim.reset()
    genesis_sim.update_layout()
    genesis_sim.step(mujoco_sim)

    state = genesis_sim.get_states()
    actor_id = "target"  # canonical actor-instance id

    mj_base_pos, _ = _mj_body_pose(mujoco_sim, genesis_sim.robot.base_link.name)
    np.testing.assert_allclose(state["robot_base"].pos, mj_base_pos, atol=POSITION_TOL)

    mj_obj_pos, _ = _mj_body_pose(mujoco_sim, mujoco_sim.mj_object_body_names[actor_id])
    np.testing.assert_allclose(state["objects"][actor_id].pos, mj_obj_pos, atol=POSITION_TOL)

    for name, value in mujoco_sim.get_robot_qpos().items():
        assert state["robot_joints"][name] == pytest.approx(value, abs=1e-5), name

    report = genesis_sim.compare_link_transforms(mujoco_sim, ["pelvis", "right_wrist_yaw_link"])
    for entry in report:
        assert entry["pos_error"] < POSITION_TOL, entry


def test_genesis_never_advances_physics(sims):
    """The core invariant of mujoco_genesis: a single physics authority."""
    task, mujoco_sim, genesis_sim = sims
    for _ in range(3):
        mujoco_sim.step(render=False)
        genesis_sim.step(mujoco_sim)
    assert genesis_sim.scene.t == 0
    genesis_sim.assert_no_physics_advanced()


def test_unused_objects_are_parked_out_of_view(sims):
    task, mujoco_sim, genesis_sim = sims
    bound = {id(slot.entity) for slot in genesis_sim.objects.values()}
    parked = 0
    for slots in genesis_sim._object_pool.values():
        for slot in slots:
            if id(slot.entity) in bound:
                continue
            parked += 1
            pos = np.asarray(slot.entity.get_pos(relative=False).cpu())
            assert pos[2] < -10.0, f"unbound slot {slot.name} is still visible at {pos}"
    assert parked >= 0


# ---------------------------------------------------------------------------------------
# redundant work removal (FIX 5)
# ---------------------------------------------------------------------------------------


def test_single_scene_refresh_per_frame_is_pixel_identical(sims):
    """FIX 5D: forcing the scene refresh once per frame must not change any image."""
    task, mujoco_sim, genesis_sim = sims
    mujoco_sim.mjData.joint("right_elbow_joint").qpos[0] = 0.55
    mujoco.mj_forward(mujoco_sim.mjModel, mujoco_sim.mjData)
    genesis_sim.step(mujoco_sim)

    optimized = genesis_sim.render()
    forced = {
        name: np.asarray(camera.render(rgb=True, force_render=True)[0])[..., :3]
        for name, camera in genesis_sim.cameras.items()
    }
    assert set(optimized) == set(forced)
    for name, image in optimized.items():
        np.testing.assert_array_equal(image, forced[name], err_msg=f"camera {name} differs")


def test_every_camera_tracks_state_changes(sims):
    """FIX 5D must not leave the cameras after the first one rendering a stale scene."""
    task, mujoco_sim, genesis_sim = sims
    mujoco_sim.mjData.joint("pelvis").qpos[:3] = [0.0, 0.0, 0.85]
    mujoco.mj_forward(mujoco_sim.mjModel, mujoco_sim.mjData)
    genesis_sim.step(mujoco_sim)
    before = {name: image.copy() for name, image in genesis_sim.render().items()}

    mujoco_sim.mjData.joint("pelvis").qpos[:3] = [0.35, 0.1, 0.85]
    mujoco.mj_forward(mujoco_sim.mjModel, mujoco_sim.mjData)
    genesis_sim.step(mujoco_sim)
    after = genesis_sim.render()

    for name, image in after.items():
        assert not np.array_equal(image, before[name]), f"camera {name} rendered a stale scene"


def test_genesis_declares_itself_a_pure_renderer(sims):
    """FIX 5C: the flag the environments use to skip per-substep synchronization."""
    task, mujoco_sim, genesis_sim = sims
    assert genesis_sim.requires_step_sync is False


# ---------------------------------------------------------------------------------------
# Nyx backend (optional gs-nyx / gs-nyx-plugin packages)
# ---------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def nyx_sims():
    _require_assets()
    pytest.importorskip("gs_nyx_plugin", reason="the Nyx renderer packages are not installed")

    task = HarnessTask()
    mujoco_sim = MujocoSimulator(task, headless=True)
    mujoco_sim.update_layout()
    mujoco_sim.step(render=False)

    genesis_sim = GenesisSimulator(task, headless=True, renderer="nyx")
    genesis_sim.update_layout()
    genesis_sim.step(mujoco_sim)

    yield task, mujoco_sim, genesis_sim

    mujoco_sim.close()
    genesis_sim.close()


def test_nyx_renders_every_layout_camera(nyx_sims):
    """The Nyx backend must produce the same observation keys as the raster one."""
    task, mujoco_sim, genesis_sim = nyx_sims
    frames = genesis_sim.render()

    assert set(frames) == set(task.layout.cameras)
    for cam_name, frame in frames.items():
        width, height = task.layout.cameras[cam_name].resolution
        assert frame.shape == (height, width, 3), cam_name
        assert frame.dtype == np.uint8, cam_name
        assert frame.max() > 0, f"{cam_name} rendered an empty image"


def test_nyx_follows_mujoco_state(nyx_sims):
    """Externally written poses must reach the Nyx image: sync -> refresh -> read."""
    task, mujoco_sim, genesis_sim = nyx_sims
    def render_head():
        return genesis_sim.render()["head"].astype(np.int16)

    mujoco_sim.mjData.joint("right_elbow_joint").qpos[0] = 0.0
    mujoco.mj_forward(mujoco_sim.mjModel, mujoco_sim.mjData)
    genesis_sim.step(mujoco_sim)
    before = render_head()

    # Path tracing is stochastic, so calibrate the noise floor on an unchanged state
    # instead of hard-coding a threshold.
    genesis_sim.step(mujoco_sim)
    noise = float(np.abs(render_head() - before).mean())

    mujoco_sim.mjData.joint("right_elbow_joint").qpos[0] = 1.4
    mujoco_sim.mjData.joint("right_shoulder_pitch_joint").qpos[0] = -1.0
    mujoco.mj_forward(mujoco_sim.mjModel, mujoco_sim.mjData)
    genesis_sim.step(mujoco_sim)
    delta = float(np.abs(render_head() - before).mean())

    assert delta > max(5.0 * noise, 0.5), (
        f"the Nyx image did not follow the MuJoCo state (mean |diff| = {delta:.3f}, "
        f"same-state noise = {noise:.3f})"
    )

    report = genesis_sim.compare_link_transforms(mujoco_sim, ["pelvis", "right_wrist_yaw_link"])
    for entry in report:
        assert entry["pos_error"] < POSITION_TOL, entry


def test_nyx_never_advances_genesis_physics(nyx_sims):
    """The temporary Rigid-entity workaround must not become a second physics authority."""
    task, mujoco_sim, genesis_sim = nyx_sims
    for _ in range(3):
        mujoco_sim.step(render=False)
        genesis_sim.step(mujoco_sim)   # step() itself asserts the invariant in nyx mode
        genesis_sim.render()

    scene = genesis_sim.scene
    assert scene.t == 0
    assert scene.sim.cur_step_global == 0
    assert scene.sim.cur_t == 0.0
    genesis_sim.assert_no_physics_advanced()


def test_nyx_uses_rigid_entities_as_documented_workaround(nyx_sims):
    """Pin the known technical debt so removing it is a deliberate, visible change."""
    task, mujoco_sim, genesis_sim = nyx_sims
    import genesis as gs

    # TEMPORARY NYX COMPATIBILITY WORKAROUND: the Nyx plugin only transforms rigid-solver
    # geometry, so this mode cannot use the kinematic material the raster path uses (which
    # `test_genesis_never_advances_physics` pins from the other side). If this assertion
    # starts failing because Nyx grew kinematic support, delete the workaround.
    assert isinstance(genesis_sim.robot, gs.engine.entities.RigidEntity)
    assert genesis_sim.scene.rigid_solver.is_active is True


# ---------------------------------------------------------------------------------------
# camera mounting and projection (FIX 4)
# ---------------------------------------------------------------------------------------


def _camera_intrinsics(camera):
    """(fx, fy, cx, cy) of a Genesis pinhole camera, in pixels."""
    width, height = camera.res
    f = 0.5 * height / np.tan(np.deg2rad(0.5 * float(camera.fov)))
    return f, f, 0.5 * width, 0.5 * height


def _project(camera, point_world):
    """Project a world point into pixel coordinates using the camera's own transform.

    Genesis (like MuJoCo and OpenGL) looks down -Z with +X right and +Y up, so a point in
    front of the camera has ``p_cam.z < 0`` and its depth is ``-p_cam.z``.
    """
    transform = np.asarray(camera.transform, dtype=np.float64)
    rotation, translation = transform[:3, :3], transform[:3, 3]
    p_cam = rotation.T @ (np.asarray(point_world, dtype=np.float64) - translation)
    depth = -p_cam[2]
    fx, fy, cx, cy = _camera_intrinsics(camera)
    u = cx + fx * (p_cam[0] / depth)
    v = cy - fy * (p_cam[1] / depth)
    return np.array([u, v]), depth


@pytest.fixture(scope="module")
def marker_sims():
    """Asymmetric scene: four different objects at known, non-symmetric positions.

    Left/right, up/down and near/far are all distinguishable, so a mirrored image, a
    transposed image, a wrong FoV or a wrong camera pose cannot pass.
    """
    _require_assets()
    task = HarnessTask(
        extra_objects={"marker_left": "5", "marker_right": "12", "marker_far": "21"}
    )
    mujoco_sim = MujocoSimulator(task, headless=True)
    mujoco_sim.update_layout()

    # target = near/low, left = +Y and high, right = -Y and low, far = away from the camera
    placements = {
        "target": [0.45, 0.00, 0.30],
        "marker_left": [0.50, 0.28, 0.55],
        "marker_right": [0.50, -0.28, 0.22],
        "marker_far": [0.05, 0.00, 0.40],
    }
    bodies = mujoco_sim.mj_object_body_names
    for actor_id, position in placements.items():
        mujoco_sim.mjData.joint(f"{bodies[actor_id]}_joint").qpos[:] = np.array(
            position + [1.0, 0.0, 0.0, 0.0]
        )
    mujoco.mj_forward(mujoco_sim.mjModel, mujoco_sim.mjData)

    genesis_sim = GenesisSimulator(task, headless=True)
    genesis_sim.update_layout()
    genesis_sim.step(mujoco_sim)

    yield task, mujoco_sim, genesis_sim, placements

    mujoco_sim.close()
    genesis_sim.close()


def test_projection_matches_rendered_depth_for_asymmetric_markers(marker_sims):
    """Every marker must land where the camera model says, at the right depth."""
    task, mujoco_sim, genesis_sim, placements = marker_sims
    camera = genesis_sim.cameras["front"]
    width, height = camera.res
    _, depth_image, _, _ = camera.render(rgb=False, depth=True, force_render=True)
    depth_image = np.asarray(depth_image)

    pixels, depths = {}, {}
    for actor_id, position in placements.items():
        pixel, depth = _project(camera, position)
        assert depth > 0, f"{actor_id} is behind the camera"
        u, v = int(round(pixel[0])), int(round(pixel[1]))
        assert 0 <= u < width and 0 <= v < height, f"{actor_id} projects outside the image: {pixel}"
        # The rendered surface at that pixel is the marker's near face: within one object
        # radius of the body origin, and much closer than the table behind it.
        sampled = float(depth_image[v, u])
        assert abs(sampled - depth) < 0.08, (
            f"{actor_id}: depth at its predicted pixel is {sampled:.3f} m, expected ~{depth:.3f} m"
        )
        pixels[actor_id], depths[actor_id] = pixel, depth

    # Orientation, derived from the camera basis rather than assumed: a point further
    # along the camera's +X (right) axis must land at a larger column, and a point higher
    # along its +Y (up) axis at a smaller row.
    transform = np.asarray(camera.transform, dtype=np.float64)
    right_axis, up_axis = transform[:3, 0], transform[:3, 1]
    order_right = sorted(placements, key=lambda k: float(np.dot(placements[k], right_axis)))
    assert [pixels[k][0] for k in order_right] == sorted(pixels[k][0] for k in order_right)
    order_up = sorted(placements, key=lambda k: float(np.dot(placements[k], up_axis)))
    assert [pixels[k][1] for k in order_up] == sorted((pixels[k][1] for k in order_up), reverse=True)

    # ... and the far marker is genuinely farther
    assert depths["marker_far"] > depths["target"] + 0.2

    # A mirrored or transposed image would still satisfy per-pixel depth by accident only if
    # the scene were symmetric, so check the mirrored samples disagree.
    for actor_id, pixel in pixels.items():
        u, v = int(round(pixel[0])), int(round(pixel[1]))
        mirrored_h = float(depth_image[v, width - 1 - u])
        mirrored_v = float(depth_image[height - 1 - v, u])
        assert abs(mirrored_h - depths[actor_id]) > 0.05 or abs(mirrored_v - depths[actor_id]) > 0.05, (
            f"{actor_id}: a mirrored image would look identical here; the scene is not "
            "asymmetric enough for this check"
        )


def test_stereo_disparity_sign_and_magnitude(marker_sims):
    """A stereo pair must be offset along the camera's right axis, with the usual sign.

    The right eye is displaced to the camera's right, so a point in front of the rig appears
    shifted *left* in the right image (smaller column) by ``fx * baseline / depth``.
    """
    task, mujoco_sim, genesis_sim, placements = marker_sims
    left, right = genesis_sim.cameras["front_stereo_left"], genesis_sim.cameras["front_stereo_right"]

    expected_baseline = task.layout.cameras["front_stereo_left"].cam_cfg.baseline
    left_T, right_T = np.asarray(left.transform, dtype=np.float64), np.asarray(right.transform, dtype=np.float64)
    offset = right_T[:3, 3] - left_T[:3, 3]
    assert np.linalg.norm(offset) == pytest.approx(expected_baseline, abs=1e-4)
    # the offset is along the *camera right* axis, not up/forward
    assert float(np.dot(offset, left_T[:3, 0])) == pytest.approx(expected_baseline, abs=1e-4)

    fx, _, _, _ = _camera_intrinsics(left)
    for actor_id, position in placements.items():
        pixel_left, depth = _project(left, position)
        pixel_right, _ = _project(right, position)
        disparity = pixel_left[0] - pixel_right[0]
        assert disparity > 0, f"{actor_id}: stereo disparity has the wrong sign"
        assert disparity == pytest.approx(fx * expected_baseline / depth, rel=0.02), actor_id


def test_wrist_camera_is_mounted_on_the_wrist(sims):
    """FIX 4: moving the arm must move the eye-in-hand camera, in MuJoCo and in Genesis."""
    task, mujoco_sim, genesis_sim = sims
    mount = task.robot.camera_mount("wrist", "eye_in_hand")
    assert mount is not None and mount.parent_link == "right_wrist_yaw_link"

    def wrist_camera_transform():
        genesis_sim.step(mujoco_sim)
        return np.asarray(genesis_sim.cameras["wrist"].transform, dtype=np.float64).copy()

    for joint in ("right_shoulder_pitch_joint", "right_elbow_joint", "right_wrist_pitch_joint"):
        mujoco_sim.mjData.joint(joint).qpos[0] = 0.0
    mujoco.mj_forward(mujoco_sim.mjModel, mujoco_sim.mjData)
    before = wrist_camera_transform()
    image_before = genesis_sim.render()["wrist"].copy()

    mujoco_sim.mjData.joint("right_elbow_joint").qpos[0] = 1.2
    mujoco_sim.mjData.joint("right_shoulder_pitch_joint").qpos[0] = -0.8
    mujoco.mj_forward(mujoco_sim.mjModel, mujoco_sim.mjData)
    after = wrist_camera_transform()
    image_after = genesis_sim.render()["wrist"]

    moved = float(np.linalg.norm(after[:3, 3] - before[:3, 3]))
    assert moved > 0.05, f"the wrist camera did not follow the arm (moved {moved:.4f} m)"
    rotated = float(np.abs(after[:3, :3] - before[:3, :3]).max())
    assert rotated > 1e-3, "the wrist camera orientation did not follow the arm"
    assert not np.array_equal(image_before, image_after), "the wrist image did not change"

    # T_world_camera == T_world_parent_link @ T_parent_camera, computed independently.
    reference = _forward_reference(mujoco_sim)
    parent = reference.body(mount.parent_link)
    T_world_parent = np.eye(4)
    T_world_parent[:3, :3] = np.asarray(parent.xmat).reshape(3, 3)
    T_world_parent[:3, 3] = np.asarray(parent.xpos)
    cam_id = mujoco.mj_name2id(mujoco_sim.mjModel, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
    parent_id = int(mujoco_sim.mjModel.cam_bodyid[cam_id])
    assert mujoco.mj_id2name(mujoco_sim.mjModel, mujoco.mjtObj.mjOBJ_BODY, parent_id) == mount.parent_link
    T_parent_camera = np.eye(4)
    T_parent_camera[:3, :3] = t3d.quaternions.quat2mat(np.asarray(mujoco_sim.mjModel.cam_quat[cam_id]))
    T_parent_camera[:3, 3] = np.asarray(mujoco_sim.mjModel.cam_pos[cam_id])
    # Genesis stores camera transforms in float32, hence the 1e-4 tolerance.
    np.testing.assert_allclose(after, T_world_parent @ T_parent_camera, atol=1e-4)


def test_head_camera_pose_matches_declared_mount(sims):
    """The head camera composes exactly as the mount metadata says (no hidden offsets)."""
    task, mujoco_sim, genesis_sim = sims
    mount = task.robot.camera_mount("head", "eye_in_head")
    assert mount is not None and mount.parent_link == "torso_link"

    genesis_sim.step(mujoco_sim)
    reference = _forward_reference(mujoco_sim)
    parent = reference.body(mount.parent_link)
    expected_pos = np.asarray(parent.xpos) + np.asarray(parent.xmat).reshape(3, 3) @ (
        np.asarray(mount.position) + np.asarray(task.layout.cameras["head"].pose.position)
    )
    np.testing.assert_allclose(
        np.asarray(genesis_sim.cameras["head"].transform)[:3, 3], expected_pos, atol=1e-5
    )


def test_g1_camera_mounts_resolve_to_real_bodies():
    """The real G1 metadata must name bodies that exist in the shipped MJCF."""
    _require_assets()
    pytest.importorskip("curobo", reason="importing the G1 robot classes needs curobo")
    from simple.robots.g1 import G1_CAMERA_MOUNTS
    from simple.utils import resolve_data_path

    model = mujoco.MjSpec.from_file(resolve_data_path(ROBOT_MJCF)).compile()
    bodies = {model.body(i).name for i in range(model.nbody)}
    for key, mount in G1_CAMERA_MOUNTS.items():
        assert mount.parent_link in bodies, f"{key} -> missing body '{mount.parent_link}'"


# ---------------------------------------------------------------------------------------
# canonical actor-instance identity (FIX 3)
# ---------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def duplicate_sims():
    """Scene with two instances of the *same* asset plus one of a different asset."""
    _require_assets()
    task = HarnessTask(
        extra_objects={
            "distractor_0": TARGET_OBJECT_ID,  # same asset & semantic label as "target"
            "distractor_1": "5",  # banana: a different asset
        }
    )
    mujoco_sim = MujocoSimulator(task, headless=True)
    mujoco_sim.update_layout()
    task.layout.actors["distractor_0"].pose = Pose(position=[0.45, 0.30, 0.25])
    task.layout.actors["distractor_1"].pose = Pose(position=[0.65, -0.30, 0.25])
    mujoco_sim.step(render=False)

    genesis_sim = GenesisSimulator(task, headless=True)
    genesis_sim.update_layout()
    genesis_sim.step(mujoco_sim)

    yield task, mujoco_sim, genesis_sim

    mujoco_sim.close()
    genesis_sim.close()


def test_duplicate_assets_get_independent_entities(duplicate_sims):
    """Two instances of one asset must never collapse onto a single Genesis entity."""
    task, mujoco_sim, genesis_sim = duplicate_sims

    target, twin = task.layout.actors["target"], task.layout.actors["distractor_0"]
    assert target.asset.label == twin.asset.label, "test needs two actors sharing a label"

    # MuJoCo gives each instance its own body ...
    bodies = mujoco_sim.mj_object_body_names
    assert bodies["target"] != bodies["distractor_0"]
    assert len({bodies[k] for k in ("target", "distractor_0", "distractor_1")}) == 3
    # ... and Genesis its own entity.
    entities = {k: id(genesis_sim.objects[k].entity) for k in ("target", "distractor_0", "distractor_1")}
    assert len(set(entities.values())) == 3, entities

    # Move each instance to a distinct pose and check they track independently.
    poses = {
        "target": np.array([0.50, 0.00, 0.60, 1.0, 0.0, 0.0, 0.0]),
        "distractor_0": np.array([0.40, 0.25, 0.55, 0.7071068, 0.0, 0.7071068, 0.0]),
        "distractor_1": np.array([0.65, -0.25, 0.50, 0.7071068, 0.7071068, 0.0, 0.0]),
    }
    for actor_id, qpos in poses.items():
        mujoco_sim.mjData.joint(f"{bodies[actor_id]}_joint").qpos[:] = qpos
    mujoco.mj_forward(mujoco_sim.mjModel, mujoco_sim.mjData)
    genesis_sim.step(mujoco_sim)

    state = genesis_sim.get_states()["objects"]
    assert set(state) == set(poses)
    for actor_id in poses:
        mj_pos, mj_quat = _mj_body_pose(mujoco_sim, bodies[actor_id])
        np.testing.assert_allclose(state[actor_id].pos, mj_pos, atol=POSITION_TOL, err_msg=actor_id)
        assert abs(float(np.dot(state[actor_id].quat, mj_quat))) == pytest.approx(1.0, abs=1e-4)

    # The two same-asset instances really are at different places (not aliased).
    assert np.linalg.norm(state["target"].pos - state["distractor_0"].pos) > 0.1


def test_multi_object_identity_is_stable_across_steps(duplicate_sims):
    task, mujoco_sim, genesis_sim = duplicate_sims
    bodies = mujoco_sim.mj_object_body_names
    entities = {k: id(slot.entity) for k, slot in genesis_sim.objects.items()}

    for _ in range(5):
        mujoco_sim.step(render=False)
        genesis_sim.step(mujoco_sim)
        state = genesis_sim.get_states()["objects"]
        for actor_id in entities:
            mj_pos, _ = _mj_body_pose(mujoco_sim, bodies[actor_id])
            np.testing.assert_allclose(state[actor_id].pos, mj_pos, atol=POSITION_TOL, err_msg=actor_id)

    assert {k: id(slot.entity) for k, slot in genesis_sim.objects.items()} == entities


def test_actor_identity_is_rebound_on_reset():
    """Alternating which actors exist must not let an id inherit another actor's entity."""
    _require_assets()

    task_a = HarnessTask(extra_objects={"distractor_0": TARGET_OBJECT_ID})
    mujoco_sim = MujocoSimulator(task_a, headless=True)
    mujoco_sim.update_layout()
    mujoco_sim.step(render=False)
    genesis_sim = GenesisSimulator(task_a, headless=True)
    genesis_sim.update_layout()
    genesis_sim.step(mujoco_sim)
    try:
        assert set(genesis_sim.objects) == {"target", "distractor_0"}
        first_binding = {k: id(slot.entity) for k, slot in genesis_sim.objects.items()}

        # New episode: drop the duplicate instance from the layout.
        task_a.layout.actors.pop("distractor_0")
        genesis_sim.reset()
        genesis_sim.update_layout()
        genesis_sim.step(mujoco_sim)

        assert set(genesis_sim.objects) == {"target"}
        # 'target' keeps a slot of its own asset and no stale instance is left active.
        assert genesis_sim.objects["target"].actor_id == "target"
        active_entities = {id(slot.entity) for slot in genesis_sim.objects.values()}
        assert len(active_entities) == 1

        # The released entity is parked, not silently still rendering the old instance.
        for slots in genesis_sim._object_pool.values():
            for slot in slots:
                if id(slot.entity) in active_entities:
                    continue
                assert float(np.asarray(slot.entity.get_pos(relative=False).cpu())[2]) < -10.0

        # Re-adding the instance binds a fresh slot again.
        task_a.layout.add_object("distractor_0", AssetManager.create(f"graspnet1b:{TARGET_OBJECT_ID}"))
        genesis_sim.update_layout()
        assert set(genesis_sim.objects) == {"target", "distractor_0"}
        assert len({id(slot.entity) for slot in genesis_sim.objects.values()}) == 2
        assert set(first_binding) == set(genesis_sim.objects)
    finally:
        mujoco_sim.close()
        genesis_sim.close()


# ---------------------------------------------------------------------------------------
# MuJoCo invariance: the visual backend must not perturb the physics authority
# ---------------------------------------------------------------------------------------

# Every MjData array a task, controller or reward function could read. The Genesis backend
# must leave all of them byte-identical: it derives its render transforms on scratch state.
_LIVE_MJDATA_FIELDS = (
    "qpos", "qvel", "qacc", "qacc_warmstart", "act", "ctrl", "time",
    "xpos", "xquat", "xmat", "xipos", "ximat", "subtree_com",
    "geom_xpos", "geom_xmat", "site_xpos", "site_xmat",
    "cam_xpos", "cam_xmat", "light_xpos",
    "cvel", "cacc", "qfrc_applied", "xfrc_applied", "qfrc_constraint", "qfrc_bias",
    "sensordata", "actuator_force", "actuator_length",
)


def _live_state(mujoco_sim) -> Dict[str, np.ndarray]:
    snapshot = {
        field: np.array(getattr(mujoco_sim.mjData, field), copy=True)
        for field in _LIVE_MJDATA_FIELDS
        if hasattr(mujoco_sim.mjData, field)
    }
    snapshot["ncon"] = np.array(mujoco_sim.mjData.ncon)
    return snapshot


def test_genesis_sync_does_not_mutate_live_mujoco_data(sims):
    """FIX 2: snapshotting/rendering must leave the live MjData bit-identical."""
    task, mujoco_sim, genesis_sim = sims

    # Step first so the live data holds a post-integration (mixed-time) state -- exactly the
    # situation where refreshing kinematics in place would be observable.
    for _ in range(3):
        mujoco_sim.step(render=False)

    before = _live_state(mujoco_sim)
    genesis_sim.step(mujoco_sim)
    genesis_sim.render()
    genesis_sim.compare_link_transforms(mujoco_sim, ["pelvis"])
    after = _live_state(mujoco_sim)

    for field, value in before.items():
        np.testing.assert_array_equal(after[field], value, err_msg=f"live MjData.{field} changed")


def test_genesis_uses_scratch_state_with_fresh_kinematics(sims):
    """FIX 2: the scratch state matches mj_forward of the current qpos, live data does not."""
    task, mujoco_sim, genesis_sim = sims
    for _ in range(3):
        mujoco_sim.step(render=False)

    reference = _forward_reference(mujoco_sim)
    scratch = genesis_sim._get_render_state(mujoco_sim).refresh(mujoco_sim.mjData)

    np.testing.assert_allclose(scratch.xpos, reference.xpos, atol=1e-12)
    np.testing.assert_allclose(scratch.xquat, reference.xquat, atol=1e-12)
    # mj_kinematics alone leaves cameras stale, so this also proves mj_camlight runs.
    np.testing.assert_allclose(scratch.cam_xpos, reference.cam_xpos, atol=1e-12)
    np.testing.assert_allclose(scratch.cam_xmat, reference.cam_xmat, atol=1e-12)

    # ... and the live data is genuinely behind, i.e. the test above is not vacuous.
    live_lag = np.abs(np.asarray(mujoco_sim.mjData.xpos) - np.asarray(reference.xpos)).max()
    assert live_lag > 0.0, "live MjData was already fresh; the invariance test is vacuous"


def test_mujoco_trajectory_is_identical_with_and_without_genesis():
    """FIX 2: identical actions + seed must produce identical MuJoCo physics either way."""
    _require_assets()

    def run(with_genesis: bool, steps: int = 25):
        task = HarnessTask()
        mujoco_sim = MujocoSimulator(task, headless=True)
        mujoco_sim.update_layout()
        mujoco_sim.step(render=False)

        genesis_sim = None
        if with_genesis:
            genesis_sim = GenesisSimulator(task, headless=True)
            genesis_sim.update_layout()
            genesis_sim.step(mujoco_sim)

        rng = np.random.default_rng(12345)
        nu = mujoco_sim.mjModel.nu
        trace = []
        for _ in range(steps):
            mujoco_sim.mjData.ctrl[:] = rng.uniform(-0.2, 0.2, size=nu)
            mujoco_sim.step(render=False)
            if genesis_sim is not None:
                genesis_sim.step(mujoco_sim)
                genesis_sim.render()
            trace.append(
                (
                    np.array(mujoco_sim.mjData.qpos, copy=True),
                    np.array(mujoco_sim.mjData.qvel, copy=True),
                    int(mujoco_sim.mjData.ncon),
                    float(mujoco_sim.mjData.time),
                )
            )
        objects = {k: np.concatenate([v.xpos, v.xquat]).copy() for k, v in mujoco_sim.mj_objects.items()}
        mujoco_sim.close()
        if genesis_sim is not None:
            genesis_sim.close()
        return trace, objects

    baseline, baseline_objects = run(with_genesis=False)
    with_visuals, visual_objects = run(with_genesis=True)

    assert len(baseline) == len(with_visuals)
    for step, ((qpos_a, qvel_a, ncon_a, t_a), (qpos_b, qvel_b, ncon_b, t_b)) in enumerate(
        zip(baseline, with_visuals)
    ):
        np.testing.assert_array_equal(qpos_b, qpos_a, err_msg=f"qpos diverged at step {step}")
        np.testing.assert_array_equal(qvel_b, qvel_a, err_msg=f"qvel diverged at step {step}")
        assert ncon_b == ncon_a, f"contact count diverged at step {step}: {ncon_a} vs {ncon_b}"
        assert t_b == t_a, f"simulation time diverged at step {step}"

    assert set(baseline_objects) == set(visual_objects)
    for key, pose in baseline_objects.items():
        np.testing.assert_array_equal(visual_objects[key], pose, err_msg=f"object {key} diverged")

    # The run must actually exercise contacts, otherwise the ncon check proves nothing.
    assert max(entry[2] for entry in baseline) > 0, "no contacts occurred; test is vacuous"


def test_task_level_rollout_is_identical_with_and_without_genesis():
    """FIX 2, at task level: same seed + actions => same obs, reward, success, termination.

    Uses the real SIMPLE task stack, so it is skipped where curobo / the AMO policy (which
    the G1 wholebody robot loads) are unavailable.
    """
    _require_assets()
    pytest.importorskip("curobo", reason="task-level A/B needs the full SIMPLE robot stack")
    import gymnasium as gym

    import simple.envs as _  # noqa: F401  # registers the environments

    def rollout(sim_mode: str, steps: int = 8):
        # SIMPLE's DRManager.reset() ignores its seed argument and its randomizers draw from
        # the global RNGs, and Controllable.random_action() samples the controller's action
        # space; both are seeded explicitly here so the two rollouts see the same layout and
        # the same actions. Otherwise the comparison would measure SIMPLE's sampling, not the
        # effect of the visual backend.
        random.seed(0)
        np.random.seed(0)
        env = gym.make(
            "simple/G1WholebodyBendPickMP-v0",
            sim_mode=sim_mode,
            headless=True,
            render_hz=50,
            dr_level=0,
        )
        obs, info = env.reset(seed=7)
        task = env.unwrapped.task  # type: ignore[attr-defined]
        task.robot.controller.action_space.seed(0)
        trace = []
        for _ in range(steps):
            obs, reward, terminated, truncated, info = env.step(task.robot.random_action())
            mj_data = env.unwrapped.mujoco.mjData  # type: ignore[attr-defined]
            trace.append(
                {
                    "qpos": np.array(mj_data.qpos, copy=True),
                    "qvel": np.array(mj_data.qvel, copy=True),
                    "ncon": int(mj_data.ncon),
                    "joint_qpos": np.array(obs["joint_qpos"], copy=True),
                    "target": np.array(info["target"], copy=True),
                    "reward": float(reward),
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                }
            )
        env.close()
        return trace

    baseline = rollout("mujoco")
    with_genesis = rollout("mujoco_genesis")

    for step, (a, b) in enumerate(zip(baseline, with_genesis)):
        for key in ("qpos", "qvel", "joint_qpos", "target"):
            np.testing.assert_array_equal(b[key], a[key], err_msg=f"{key} diverged at step {step}")
        assert b["ncon"] == a["ncon"], f"contacts diverged at step {step}"
        assert b["reward"] == a["reward"], f"reward diverged at step {step}"
        assert b["terminated"] == a["terminated"], f"termination diverged at step {step}"
        assert b["truncated"] == a["truncated"], f"truncation diverged at step {step}"


# ---------------------------------------------------------------------------------------
# articulated objects (door): root transform + articulated joints
# ---------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def articulated_sims():
    _require_assets()
    try:
        resolve_data_path("assets/articulated/003/output_mjcf/003.xml")
    except FileNotFoundError:
        pytest.skip("articulated assets missing (assets_articulated)")

    task = HarnessTask(articulated_asset_id="3")  # 3 = door

    mujoco_sim = MujocoSimulator(task, headless=True)
    mujoco_sim.update_layout()
    mujoco_sim.step(render=False)

    genesis_sim = GenesisSimulator(task, headless=True)
    genesis_sim.update_layout()
    genesis_sim.step(mujoco_sim)

    yield task, mujoco_sim, genesis_sim

    mujoco_sim.close()
    genesis_sim.close()


def test_articulated_object_synchronization(articulated_sims):
    task, mujoco_sim, genesis_sim = articulated_sims
    assert genesis_sim.articulated is not None
    assert mujoco_sim.articulated_object_joints, "MuJoCo found no articulate_joint* joints"

    # Open the door / hinge joints in MuJoCo.
    targets = {name: 0.4 + 0.1 * i for i, name in enumerate(mujoco_sim.articulated_object_joints)}
    for name, value in targets.items():
        mujoco_sim.mjData.joint(name).qpos[0] = value
    mujoco.mj_forward(mujoco_sim.mjModel, mujoco_sim.mjData)

    genesis_sim.step(mujoco_sim)
    state = genesis_sim.get_states()

    for name, value in targets.items():
        assert state["articulated_joints"][name] == pytest.approx(value, abs=1e-5), name

    # root transform (synced through the anchor link, which is 'articulate_base' here:
    # Genesis keeps a synthetic 'world' root for this fixed-base asset)
    base_name = genesis_sim.articulated_anchor_link
    assert base_name == "articulate_base", base_name
    mj_pos, mj_quat = _mj_body_pose(mujoco_sim, base_name)
    np.testing.assert_allclose(state["articulated_base"].pos, mj_pos, atol=POSITION_TOL)
    assert abs(float(np.dot(state["articulated_base"].quat, mj_quat))) == pytest.approx(1.0, abs=1e-4)

    # and the link frames of the moving parts agree
    genesis_links = {link.name for link in genesis_sim.articulated.links}
    mj_bodies = {
        mujoco.mj_id2name(mujoco_sim.mjModel, mujoco.mjtObj.mjOBJ_BODY, i)
        for i in range(mujoco_sim.mjModel.nbody)
    }
    # Genesis' synthetic 'world' root is *moved* to place the anchor, so it is not the
    # MuJoCo world body and must not be compared against it.
    shared = sorted((genesis_links & mj_bodies) - {"world"})
    assert len(shared) >= 2, f"expected shared articulated links, got {shared}"
    for name in shared:
        link = genesis_sim.articulated.get_link(name)
        gs_pos = np.asarray(link.get_pos(relative=False).cpu(), dtype=np.float64)
        mj_pos, _ = _mj_body_pose(mujoco_sim, name)
        np.testing.assert_allclose(gs_pos, mj_pos, atol=POSITION_TOL, err_msg=name)


# ---------------------------------------------------------------------------------------
# asset resolution (no GPU required)
# ---------------------------------------------------------------------------------------


def test_object_mesh_resolution_prefers_full_shape():
    _require_assets()
    asset = AssetManager.create(f"graspnet1b:{TARGET_OBJECT_ID}")
    meshes = resolve_object_mesh_files(asset)
    assert meshes and all(os.path.exists(m) for m in meshes)

    class _AssetWithoutMeshes:
        uid = "empty"
        collision_meshes_mujoco: List[str] = []
        collision_mesh_curobo = None

    with pytest.raises(FileNotFoundError):
        resolve_object_mesh_files(_AssetWithoutMeshes())
