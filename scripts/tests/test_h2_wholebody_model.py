"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

Whole-body H2 structural tests: floating MJCF, checkpoint tables, policy driver.

Everything here pins facts the balance loop depends on — the free joint, the restored
pelvis inertia, the raised ankle torque ranges, the cfgs.pkl joint tables the driver
trusts, the gravity-orientation convention and the snapshot/restore round-trip — so a
regenerated asset or a swapped checkpoint fails here instead of as robot behaviour.
The closed-loop behaviour itself is gated by ``scripts/h2_wholebody_stand_check.py``,
which actually simulates; nothing in this file steps physics for more than a sanity
handful of steps.

    MUJOCO_GL=egl pytest scripts/tests/test_h2_wholebody_model.py -v
"""

from __future__ import annotations

import os
import pickle

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")

mujoco = pytest.importorskip("mujoco")
torch = pytest.importorskip("torch")

from simple.robots.h2_inspire import (  # noqa: E402
    ACTUATED_JOINTS,
    LEG_JOINTS,
    H2Inspire,
)
from simple.robots.h2_inspire_wholebody import (  # noqa: E402
    AMO_ARM_JOINTS,
    FLOATING_BASE_JOINT,
    SPAWN_BASE_HEIGHT,
    H2InspireWholebody,
)
from simple.robots.policy.H2AnyAdapter_Policy import (  # noqa: E402
    H2_SOLE_OFFSET,
    H2AnyAdapter_Policy,
    get_gravity_orientation,
)
from simple.utils import resolve_data_path  # noqa: E402

import simple.robots.policy.H2AnyAdapter_Policy as _driver_module  # noqa: E402

POLICY_DIR = os.path.join(os.path.dirname(_driver_module.__file__), "h2_policy")


@pytest.fixture(scope="module")
def floating_model():
    return mujoco.MjModel.from_xml_path(resolve_data_path(H2InspireWholebody.mjcf_path))


@pytest.fixture(scope="module")
def fixed_model():
    return mujoco.MjModel.from_xml_path(resolve_data_path(H2Inspire.mjcf_path))


@pytest.fixture(scope="module")
def env_cfg():
    with open(os.path.join(POLICY_DIR, "cfgs.pkl"), "rb") as f:
        return pickle.load(f)[0]


@pytest.fixture(scope="module")
def policy():
    return H2AnyAdapter_Policy(device="cpu")


# ---------------------------------------------------------------- the floating MJCF
def test_floating_model_is_the_fixed_model_plus_a_free_joint(floating_model, fixed_model):
    assert floating_model.nq == fixed_model.nq + 7
    assert floating_model.nv == fixed_model.nv + 6
    assert floating_model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert mujoco.mj_id2name(floating_model, mujoco.mjtObj.mjOBJ_JOINT, 0) == FLOATING_BASE_JOINT
    # every fixed-base joint and actuator survives, by name
    for name in ACTUATED_JOINTS:
        assert mujoco.mj_name2id(floating_model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0
        assert mujoco.mj_name2id(
            floating_model, mujoco.mjtObj.mjOBJ_ACTUATOR, H2Inspire.actuator_name(name)
        ) >= 0


def test_pelvis_inertia_was_restored(floating_model):
    """The fixed-base merge dropped the pelvis inertial; the floating body needs it."""
    pelvis = floating_model.body("pelvis")
    assert pelvis.mass[0] == pytest.approx(8.5477, abs=1e-4)
    # total mass ~= the H2's 75.6 kg plus the Inspire hands
    total = float(floating_model.body_subtreemass[pelvis.id])
    assert 74.0 < total < 79.0


def test_ankle_ctrlranges_are_joint_torque_limits(floating_model, fixed_model, env_cfg):
    """The URDF's per-motor values fold the legs; training's joint limits must win."""
    limits = dict(zip(env_cfg["joint_names"], env_cfg["torque_limits"]))
    for side in ("left", "right"):
        for joint, expected in ((f"{side}_ankle_pitch_joint", 120.0),
                                (f"{side}_ankle_roll_joint", 60.0)):
            assert limits[joint] == expected  # the checkpoint's own table
            actuator = floating_model.actuator(f"{joint}_motor")
            assert actuator.ctrlrange[1] == pytest.approx(expected), joint
            # and the fixed-base model still carries the URDF per-motor value,
            # proving the raise was deliberate rather than inherited
            assert fixed_model.actuator(f"{joint}_motor").ctrlrange[1] < expected


# ---------------------------------------------------------------- checkpoint tables
def test_policy_joint_tables_come_from_the_checkpoint(policy, env_cfg):
    assert policy.joint_names == list(env_cfg["joint_names"])
    assert policy.A == 31
    assert policy.dt == pytest.approx(0.02)
    np.testing.assert_allclose(policy.kp, env_cfg["kp"])
    np.testing.assert_allclose(policy.kd, env_cfg["kd"])
    np.testing.assert_allclose(policy.torque_limits, env_cfg["torque_limits"])
    assert policy.single_obs_dim == 187
    latent = (policy.single_obs_dim * 4 + policy.hist_len * policy.hist_feat
              + policy.resid_len * policy.world_dim)
    assert latent == 6465


def test_amo_arm_order_matches_the_checkpoint(policy):
    """AMO_ARM_JOINTS must be exactly policy joints [n_lower, n_lower + n_upper)."""
    lower, upper = policy.n_lower, policy.n_upper
    assert list(AMO_ARM_JOINTS) == policy.joint_names[lower:lower + upper]


def test_stand_mode_is_available_and_spawns_on_the_phi_reference(policy):
    assert policy.stand_enable
    policy.set_velocity_command(0.0, 0.0)
    policy.set_amo_command(arm=np.zeros(policy.n_upper), rpy=[0, 0, 0], height=0.0)
    policy.reset()
    assert policy.stand_mask
    reference = policy.stand_reference()
    knee = policy.joint_names.index("left_knee_joint")
    # the phi residual pulls the knee ~0.34 rad off the default pose; spawning on the
    # default instead is the classic step-input mistake
    assert abs(reference[knee] - policy.default_pos[knee]) > 0.2
    assert SPAWN_BASE_HEIGHT == pytest.approx(1.023)  # cfgs.pkl base_init_pos z
    assert 0.9 < policy.base_height_nominal <= 1.023  # commanded height is the reward target


# ---------------------------------------------------------------- driver conventions
def test_gravity_orientation_equals_rotated_gravity():
    rng = np.random.default_rng(0)
    for _ in range(20):
        quat = rng.normal(size=4)
        quat /= np.linalg.norm(quat)
        w, x, y, z = quat
        rotation = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ])
        expected = rotation.T @ np.array([0.0, 0.0, -1.0])
        np.testing.assert_allclose(get_gravity_orientation(quat), expected, atol=1e-6)


def test_amo_command_clamps_to_the_training_box(policy):
    policy.reset()
    arm = np.zeros(policy.n_upper)
    arm[3] = 1.57  # the MJCF elbow rest pose, outside the 1.0 rad box
    policy.set_amo_command(arm=arm)
    assert float(policy.amo_arm[0, 3]) == pytest.approx(1.0)


def test_snapshot_restore_round_trip(policy):
    """The probe steps the live policy on scratch state; restore must be exact."""
    policy.set_velocity_command(0.0, 0.0)
    policy.set_amo_command(arm=np.zeros(policy.n_upper), rpy=[0, 0, 0], height=0.0)
    policy.reset()
    dof = policy.stand_reference()
    quat, gyro = np.array([1.0, 0, 0, 0]), np.zeros(3)
    for _ in range(3):
        policy.step(dof, np.zeros(31), quat, gyro, 1.023)
    state = policy.snapshot()
    live = policy.step(dof, np.zeros(31), quat, gyro, 1.023)

    # a divergent scratch rollout...
    for _ in range(5):
        policy.step(dof + 0.05, np.ones(31), quat, gyro, 0.9)
    # ...must be fully erased by restore: the next step reproduces the live one
    policy.restore(state)
    replay = policy.step(dof, np.zeros(31), quat, gyro, 1.023)
    np.testing.assert_allclose(replay, live, atol=1e-6)


def test_policy_tick_is_ten_physics_steps():
    """The task's physics_dt must divide the training dt exactly."""
    from simple.tasks.h2_wholebody_open_cnc_door import H2WholebodyOpenCNCDoorTask

    physics_dt = float(H2WholebodyOpenCNCDoorTask.metadata["physics_dt"])
    assert pytest.approx(0.02 / physics_dt) == 10
    assert H2WholebodyOpenCNCDoorTask.metadata["need_gravity"] is True
    # and the fixed-base task keeps its own stepping mode: the metadata is a copy
    from simple.tasks.h2_open_cnc_door import H2OpenCNCDoorTask

    assert H2OpenCNCDoorTask.metadata["need_gravity"] is False


def test_sole_offset_matches_the_robot_spec():
    """0.0543 m from the talos_walk H2 RobotSpec (sole_center z); the world model's
    height channel is biased by exactly this much if it drifts."""
    assert H2_SOLE_OFFSET == pytest.approx(0.0543)


# ---------------------------------------------------------------- one honest step
def test_balanced_model_holds_one_policy_tick(floating_model, policy):
    """Ten physics steps under the real leg PD from the stand reference barely move.

    Not a stability test (the stand-check script owns that); this catches sign errors,
    actuator mis-binding and joint-order slips, which all blow up within ten steps.
    """
    spec = mujoco.MjSpec.from_file(resolve_data_path(H2InspireWholebody.mjcf_path))
    ground = spec.worldbody.add_geom()
    ground.type = mujoco.mjtGeom.mjGEOM_PLANE
    ground.size = [0, 0, 1]
    model = spec.compile()
    model.opt.timestep = 0.002
    data = mujoco.MjData(model)

    policy.set_velocity_command(0.0, 0.0)
    policy.set_amo_command(arm=np.zeros(policy.n_upper), rpy=[0, 0, 0], height=0.0)
    policy.reset()
    reference = policy.stand_reference()
    data.qpos[2] = SPAWN_BASE_HEIGHT
    data.qpos[3] = 1.0
    for name, value in zip(policy.joint_names, reference):
        data.joint(name).qpos[0] = value
    mujoco.mj_forward(model, data)

    free = data.joint(FLOATING_BASE_JOINT)
    leg_idx = [policy.joint_names.index(n) for n in LEG_JOINTS]
    targets = policy.step(
        np.array([data.joint(n).qpos[0] for n in policy.joint_names]),
        np.array([data.joint(n).qvel[0] for n in policy.joint_names]),
        free.qpos[3:7], free.qvel[3:6], float(free.qpos[2]),
    )
    for _ in range(10):
        for i, name in enumerate(LEG_JOINTS):
            joint = data.joint(name)
            tau = (policy.kp[leg_idx[i]] * (targets[leg_idx[i]] - joint.qpos[0])
                   - policy.kd[leg_idx[i]] * joint.qvel[0])
            limit = policy.torque_limits[leg_idx[i]]
            data.actuator(f"{name}_motor").ctrl = float(np.clip(tau, -limit, limit))
        mujoco.mj_step(model, data)

    w, x, y, z = free.qpos[3:7]
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1.0, 1.0)))
    assert tilt < 2.0
    assert abs(float(free.qpos[2]) - SPAWN_BASE_HEIGHT) < 0.05
