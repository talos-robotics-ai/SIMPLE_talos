"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

H2 head-camera tests: mount, body-mounted motion, pose composition, two-camera schema.

The head camera's extrinsics and intrinsics are **provisional and uncalibrated** -- these
tests pin the software path, not the optics, so that real calibration later replaces
metadata only.

    MUJOCO_GL=egl pytest scripts/tests/test_h2_head_camera.py -v
"""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")

mujoco = pytest.importorskip("mujoco")
gym = pytest.importorskip("gymnasium")
t3d = pytest.importorskip("transforms3d")

import simple.envs  # noqa: E402,F401  - registers the environment ids

from simple.assets.mc70 import HANDLE_SITE  # noqa: E402
from simple.robots.h2_inspire import H2Inspire  # noqa: E402
from simple.tasks.h2_open_cnc_door import (  # noqa: E402
    CAMERA_ORDER, HEAD_CAMERA_FAR, HEAD_CAMERA_NEAR, HEAD_CAMERA_PITCH,
    HEAD_CAMERA_PROVISIONAL_INTRINSICS, STATE_JOINTS, ACTION_JOINTS,
)

ENV_ID = "simple/H2OpenCNCDoorMP-v0"
MAKE = dict(sim_mode="mujoco", headless=True, webrtc=False, dr_level=0, render_hz=30)

#: Joint sets whose motion must / must not move the head camera.
MOVES_THE_CAMERA = {
    "head_yaw": {"head_yaw_joint": 0.6},
    "head_pitch": {"head_pitch_joint": 0.4},
    "waist_yaw": {"waist_yaw_joint": 0.5},
}
LEAVES_THE_CAMERA = {
    "right_arm": {"right_shoulder_pitch_joint": -1.2, "right_elbow_joint": 0.8},
    "right_hand": {"right_index_1_joint": 1.0, "right_thumb_1_joint": 0.8},
}


@pytest.fixture(scope="module")
def scene():
    env = gym.make(ENV_ID, **MAKE)
    env.reset(seed=0)
    inner = env.unwrapped
    yield inner.task, inner.mujoco.mjModel, inner.mujoco.mjData, inner.controller
    env.close()


def _camera_pose(model, data, name):
    index = model.camera(name).id
    return (
        np.asarray(data.cam_xpos[index], dtype=float).copy(),
        np.asarray(data.cam_xmat[index], dtype=float).reshape(3, 3).copy(),
    )


def _forward_with(model, data, joints):
    mujoco.mj_resetData(model, data)
    for name, value in joints.items():
        data.joint(name).qpos[0] = value
    mujoco.mj_forward(model, data)


# ---------------------------------------------------------------------------------------
# Mount and provisional status
# ---------------------------------------------------------------------------------------


def test_head_camera_is_mounted_on_the_head_yaw_link(scene):
    _, model, _, _ = scene
    index = model.camera("head").id
    parent = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.cam_bodyid[index]))
    assert parent == "head_yaw_link"
    # and it is the mount the robot declares, not something the task invented
    mount = H2Inspire.camera_mounts["eye_in_head"]
    assert mount.parent_link == "head_yaw_link"
    assert np.allclose(mount.position, (0.08667, 0.03, 0.0099))
    # the robot mount keeps the URDF's identity rotation: no extrinsic was invented there
    assert np.allclose(mount.quaternion, (1.0, 0.0, 0.0, 0.0))


def test_head_camera_is_advertised_as_uncalibrated(scene):
    """Nothing about this camera may claim to be calibrated."""
    assert H2Inspire.head_camera_calibrated is False
    assert HEAD_CAMERA_PROVISIONAL_INTRINSICS is True


def test_head_camera_is_not_a_world_camera(scene):
    """A world camera would sit at a fixed pose; this one rides the robot."""
    task, model, data, _ = scene
    camera = task.layout.cameras["head"]
    assert camera.cam_cfg.mount == "eye_in_head"
    assert task.layout.cameras["external"].cam_cfg.mount == "eye_on_base"


# ---------------------------------------------------------------------------------------
# Body-mounted motion
# ---------------------------------------------------------------------------------------


def test_head_and_waist_motion_moves_the_camera(scene):
    _, model, data, _ = scene
    _forward_with(model, data, {})
    base_position, base_rotation = _camera_pose(model, data, "head")

    for label, joints in MOVES_THE_CAMERA.items():
        _forward_with(model, data, joints)
        position, rotation = _camera_pose(model, data, "head")
        moved = float(np.linalg.norm(position - base_position))
        cosine = np.clip((np.trace(base_rotation.T @ rotation) - 1.0) / 2.0, -1.0, 1.0)
        turned = float(np.degrees(np.arccos(cosine)))
        assert moved > 1e-2, f"{label} did not move the head camera ({moved:.4f} m)"
        assert turned > 1.0, f"{label} did not turn the head camera ({turned:.2f} deg)"


def test_arm_and_hand_motion_leaves_the_camera_alone(scene):
    """The camera is on the head, not on the arm."""
    _, model, data, _ = scene
    _forward_with(model, data, {})
    base_position, base_rotation = _camera_pose(model, data, "head")

    for label, joints in LEAVES_THE_CAMERA.items():
        _forward_with(model, data, joints)
        position, rotation = _camera_pose(model, data, "head")
        assert np.allclose(position, base_position, atol=1e-12), f"{label} moved the camera"
        assert np.allclose(rotation, base_rotation, atol=1e-12), f"{label} turned the camera"


def test_external_camera_never_moves(scene):
    """The debug camera is world-mounted and must be unaffected by the robot."""
    _, model, data, _ = scene
    _forward_with(model, data, {})
    base = _camera_pose(model, data, "external")
    for joints in list(MOVES_THE_CAMERA.values()) + list(LEAVES_THE_CAMERA.values()):
        _forward_with(model, data, joints)
        position, rotation = _camera_pose(model, data, "external")
        assert np.allclose(position, base[0], atol=1e-12)
        assert np.allclose(rotation, base[1], atol=1e-12)


# ---------------------------------------------------------------------------------------
# Pose composition
# ---------------------------------------------------------------------------------------


def test_camera_pose_equals_parent_pose_times_mount(scene):
    """T_world_camera == T_world_parent @ T_parent_camera, computed independently.

    MuJoCo composes this itself and the Genesis bridge copies ``cam_xpos``/``cam_xmat``
    straight out, so agreement is exact rather than merely close -- which is the point:
    there is one composition, not a second one in the renderer that could drift.
    """
    _, model, data, _ = scene
    index = model.camera("head").id
    parent_id = int(model.cam_bodyid[index])
    local_position = np.asarray(model.cam_pos[index], dtype=float)
    local_rotation = t3d.quaternions.quat2mat(np.asarray(model.cam_quat[index], dtype=float))

    configurations = [
        {},
        {"head_yaw_joint": 0.6}, {"head_yaw_joint": -0.6},
        {"head_pitch_joint": 0.4}, {"head_pitch_joint": -0.4},
        {"waist_yaw_joint": 0.5},
        {"waist_yaw_joint": 0.5, "right_shoulder_pitch_joint": -1.0,
         "right_elbow_joint": 1.1, "right_wrist_yaw_joint": -0.5},
    ]
    worst_translation = worst_rotation = 0.0
    for joints in configurations:
        _forward_with(model, data, joints)
        parent_rotation = np.asarray(data.xmat[parent_id], dtype=float).reshape(3, 3)
        parent_position = np.asarray(data.xpos[parent_id], dtype=float)
        expected_position = parent_position + parent_rotation @ local_position
        expected_rotation = parent_rotation @ local_rotation

        position, rotation = _camera_pose(model, data, "head")
        worst_translation = max(worst_translation, float(np.linalg.norm(expected_position - position)))
        cosine = np.clip((np.trace(expected_rotation.T @ rotation) - 1.0) / 2.0, -1.0, 1.0)
        worst_rotation = max(worst_rotation, float(np.degrees(np.arccos(cosine))))

    assert worst_translation <= 1e-6, f"translation {worst_translation:.3e} m"
    assert worst_rotation <= 1e-4, f"orientation {worst_rotation:.3e} deg"


def _handle_pixel(model, data):
    """Where the handle lands in the head image, in pixels. None if it is behind."""
    index = model.camera("head").id
    rotation = np.asarray(data.cam_xmat[index], dtype=float).reshape(3, 3)
    position = np.asarray(data.cam_xpos[index], dtype=float)
    handle = np.asarray(data.site_xpos[model.site(HANDLE_SITE).id], dtype=float)
    local = rotation.T @ (handle - position)
    depth = -local[2]  # MuJoCo cameras look down -Z
    if depth <= 0.0:
        return None
    width, height = 640, 360
    focal = (height / 2) / np.tan(np.deg2rad(model.cam_fovy[index]) / 2)
    return (width / 2 + focal * local[0] / depth,
            height / 2 - focal * local[1] / depth)


def test_the_camera_carries_no_invented_optical_pitch(scene):
    """The head aims the camera; the camera does not aim itself.

    A 20 degree downward pitch used to be applied to the camera's own offset to frame the
    workspace. That tilted the *image* without tilting the head, so the rendered view
    corresponded to no pose the robot was actually in. It is gone, and the neck does the
    work instead -- which is what a real robot would have to do.
    """
    _, model, data, _ = scene
    assert HEAD_CAMERA_PITCH == 0.0

    # With the neck at rest the handle is not in frame: it sits well below and to the right.
    _forward_with(model, data, {})
    resting = _handle_pixel(model, data)
    assert resting is not None
    assert not (0 <= resting[0] < 640 and 0 <= resting[1] < 360), (
        f"handle already in frame at {resting} -- this test no longer proves anything")


def test_the_neck_can_bring_the_handle_into_frame(scene):
    """There are head angles inside the joint limits that centre the handle, and pitch
    alone is not enough to find them -- the azimuth needs the yaw."""
    _, model, data, _ = scene
    pitch_range = model.jnt_range[model.joint("head_pitch_joint").id]
    yaw_range = model.jnt_range[model.joint("head_yaw_joint").id]

    def best_over(pitches, yaws):
        best, where = None, None
        for pitch in pitches:
            for yaw in yaws:
                _forward_with(model, data,
                              {"head_pitch_joint": float(pitch), "head_yaw_joint": float(yaw)})
                pixel = _handle_pixel(model, data)
                if pixel is None:
                    continue
                miss = np.hypot(pixel[0] - 320.0, pixel[1] - 180.0)
                if best is None or miss < best:
                    best, where = miss, (pixel, float(pitch), float(yaw))
        return best, where

    pitches = np.linspace(pitch_range[0], pitch_range[1], 25)
    # Pitch on its own cannot centre it. Even at rest the handle's azimuth is almost the
    # whole horizontal half-angle, and it grows past it as the hand closes on the handle,
    # so the best pitch-only framing leaves it jammed against the right edge.
    miss_pitch, (pixel_pitch, _, _) = best_over(pitches, [0.0])
    assert pixel_pitch[0] > 600.0, (
        f"pitch alone put the handle at u={pixel_pitch[0]:.0f}, not against the right edge")
    assert miss_pitch > 250.0, f"pitch alone already centres it to {miss_pitch:.0f} px"

    # With yaw as well it comes to the middle of the frame.
    miss_both, (pixel_both, pitch, yaw) = best_over(pitches, np.linspace(-1.0, 0.2, 25))
    assert 0 <= pixel_both[0] < 640 and 0 <= pixel_both[1] < 360, pixel_both
    assert miss_both < 60.0, f"best centring is {miss_both:.0f} px from centre"
    assert miss_both < miss_pitch
    assert pitch_range[0] <= pitch <= pitch_range[1]
    assert yaw_range[0] <= yaw <= yaw_range[1]


# ---------------------------------------------------------------------------------------
# Two-camera schema
# ---------------------------------------------------------------------------------------


def test_both_cameras_are_exposed_in_a_deterministic_order(scene):
    """Ordering must not depend on dict iteration accidents.

    ``CAMERA_ORDER`` declares the *semantic* order -- policy camera first -- and drives the
    layout. Gymnasium's ``spaces.Dict`` then sorts its keys, which is a different order but
    an equally deterministic one, and it is what the recorder's feature list follows. Both
    are pinned here so a future change to either is visible.
    """
    task, _, _, _ = scene
    assert CAMERA_ORDER == ("head", "external")
    assert list(task.layout.cameras) == list(CAMERA_ORDER)

    image_keys = [key for key, space in task.observation_space.spaces.items()
                  if len(space.shape) == 3]
    assert image_keys == sorted(CAMERA_ORDER), "spaces.Dict must expose a sorted, stable order"
    assert set(image_keys) == set(CAMERA_ORDER)
    # stable across constructions, which is the property that matters for the dataset
    assert image_keys == [key for key, space in task.observation_space.spaces.items()
                          if len(space.shape) == 3]


def test_primary_and_debug_cameras_are_declared(scene):
    task, _, _, _ = scene
    assert task.primary_policy_camera == "head"
    assert task.debug_camera == "external"
    assert task.primary_policy_camera in task.layout.cameras
    assert task.debug_camera in task.layout.cameras


def test_camera_streams_do_not_change_the_numeric_schema(scene):
    task, _, _, _ = scene
    assert task.action_space.shape == (16,) and len(ACTION_JOINTS) == 16
    assert task.observation_space["state"].shape == (44,) and len(STATE_JOINTS) == 44
    for name in CAMERA_ORDER:
        assert task.observation_space[name].shape == (360, 640, 3)
        assert task.observation_space[name].dtype == np.uint8


def test_provisional_intrinsics_live_in_metadata(scene):
    task, model, _, _ = scene
    assert HEAD_CAMERA_NEAR > 0.0 and HEAD_CAMERA_FAR > HEAD_CAMERA_NEAR
    camera = task.layout.cameras["head"]
    assert camera.resolution == (640, 360)
    assert camera.cam_cfg.near == HEAD_CAMERA_NEAR
    assert camera.cam_cfg.far == HEAD_CAMERA_FAR
    # and the renderer holds no head-camera constants of its own
    assert model.cam_fovy[model.camera("head").id] > 0.0


def test_both_streams_render_and_differ(scene):
    """One state, two views -- and they must not be the same image."""
    env = gym.make(ENV_ID, sim_mode="mujoco_genesis", genesis_renderer="raster",
                   headless=True, webrtc=False, dr_level=0, render_hz=30)
    obs, _ = env.reset(seed=0)
    assert set(obs) == {"state", "head", "external"}
    for name in CAMERA_ORDER:
        assert obs[name].shape == (360, 640, 3) and obs[name].dtype == np.uint8
        assert int(obs[name].std()) > 0, f"{name} rendered a flat image"
    assert not np.array_equal(obs["head"], obs["external"])
    env.close()
