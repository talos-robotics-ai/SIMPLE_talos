"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

H2 + Inspire Hands embodiment tests (MuJoCo model, mappings, Genesis twin).

The model is vendored in ``data/robots/h2_inspire``; these tests pin the structural facts
``simple.robots.h2_inspire`` declares, so a change to the asset fails here instead of
silently shifting an action mapping. Nothing outside SIMPLE is read.

    MUJOCO_GL=egl pytest scripts/tests/test_h2_inspire.py -v
"""

from __future__ import annotations

import os
from typing import Dict

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")

mujoco = pytest.importorskip("mujoco")

from simple.robots.h2_inspire import (  # noqa: E402
    ACTUATED_JOINTS, ARMS_DOWN, CLOSED_HAND, H2Inspire, LEFT_ARM_JOINTS, LEFT_HAND_JOINTS,
    LEG_JOINTS, MIMIC_JOINTS, RIGHT_ARM_JOINTS, RIGHT_HAND_JOINTS, UPPER_BODY_JOINTS,
)
from simple.utils import resolve_data_path  # noqa: E402

POSITION_TOL = 1e-5
ROTATION_TOL = 1e-3  # degrees


def _require_assets() -> str:
    """The MJCF is vendored in this repository, so a missing file is a real failure."""
    return resolve_data_path(H2Inspire.mjcf_path)


@pytest.fixture(scope="module")
def model_data():
    path = _require_assets()
    model = mujoco.MjSpec.from_file(path).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def _apply(model, data, targets: Dict[str, float], *, steps: int = 400, gravity: bool = False) -> None:
    """Command position targets and settle the model, exactly as the robot class does.

    Gravity is off by default: H2's shipped position gains (kp 90 down to 4 at the wrist)
    leave a steady-state droop of ~0.2 rad at the shoulder under load, so a mapping test run
    with gravity would measure the gain tuning instead of the mapping. Stability under
    gravity is covered separately by ``test_default_pose_is_stable_under_gravity``.
    """
    saved = np.array(model.opt.gravity, copy=True)
    model.opt.gravity[:] = saved if gravity else 0.0
    try:
        for name, value in targets.items():
            data.actuator(H2Inspire.actuator_name(name)).ctrl = value
        for _ in range(steps):
            mujoco.mj_step(model, data)
    finally:
        model.opt.gravity[:] = saved


# ---------------------------------------------------------------------------------------
# 1-2. model loads, structure is what the robot class declares
# ---------------------------------------------------------------------------------------


def test_model_loads_with_the_declared_structure(model_data):
    model, _ = model_data
    assert (model.nq, model.nv, model.njnt) == (55, 55, 55)
    assert model.nu == 43 == H2Inspire.dof
    assert model.neq == 12  # the Inspire mimic constraints
    # fixed base: every joint is a hinge, there is no free joint
    assert set(model.jnt_type.tolist()) == {int(mujoco.mjtJoint.mjJNT_HINGE)}
    assert H2Inspire.is_fixed_base is True


def test_declared_joint_groups_match_the_model(model_data):
    model, _ = model_data
    names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)}
    assert set(ACTUATED_JOINTS) | set(MIMIC_JOINTS) == names
    assert len(ACTUATED_JOINTS) == 43 and len(MIMIC_JOINTS) == 12
    assert len(UPPER_BODY_JOINTS) == 31 and len(LEG_JOINTS) == 12
    # every actuated joint really has an actuator, under the name the class computes
    for joint in ACTUATED_JOINTS:
        actuator = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, H2Inspire.actuator_name(joint)
        )
        assert actuator >= 0, joint
        assert mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_JOINT, int(model.actuator_trnid[actuator, 0])
        ) == joint


def test_mimic_joints_are_not_actionable(model_data):
    """Constraint-driven finger joints must never become action dimensions."""
    model, _ = model_data
    driven = set()
    for e in range(model.neq):
        if model.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT:
            driven.add(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.eq_obj1id[e])))
    assert driven == set(MIMIC_JOINTS)
    assert not driven & set(ACTUATED_JOINTS)
    assert not driven & set(H2Inspire.controller_cfg.joint_names)
    for joint in MIMIC_JOINTS:
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{joint}_position") < 0


def test_qpos_order_is_not_actuator_order(model_data):
    """Pin the trap: the two orders differ, so mappings must stay name-based."""
    model, _ = model_data
    by_qpos = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        for i in sorted(range(model.njnt), key=lambda j: model.jnt_qposadr[j])
    ]
    by_actuator = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.actuator_trnid[a, 0]))
        for a in range(model.nu)
    ]
    assert by_qpos[: model.nu] != by_actuator
    # and the class's mapping is deterministic across rebuilds
    assert [H2Inspire.actuator_name(j) for j in ACTUATED_JOINTS] == [
        H2Inspire.actuator_name(j) for j in ACTUATED_JOINTS
    ]


# ---------------------------------------------------------------------------------------
# 3-5. default pose, forward dynamics, constraint health
# ---------------------------------------------------------------------------------------


def test_default_standing_pose_is_reached(model_data):
    model, data = model_data
    mujoco.mj_resetData(model, data)
    for name, value in H2Inspire.init_joint_states.items():
        data.joint(name).qpos[0] = value
    mujoco.mj_forward(model, data)
    assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()

    _apply(model, data, {**{j: 0.0 for j in UPPER_BODY_JOINTS}, **ARMS_DOWN})
    assert np.isfinite(data.qpos).all(), "qpos diverged"
    assert np.isfinite(data.qvel).all(), "qvel diverged"
    for name, value in ARMS_DOWN.items():
        assert data.joint(name).qpos[0] == pytest.approx(value, abs=5e-2), name


def test_default_pose_is_stable_under_gravity(model_data):
    """With gravity on the model must stay finite and settle; the droop is measured, not asserted."""
    model, data = model_data
    mujoco.mj_resetData(model, data)
    _apply(model, data, {**{j: 0.0 for j in UPPER_BODY_JOINTS}, **ARMS_DOWN},
           steps=1000, gravity=True)

    assert np.isfinite(data.qpos).all(), "qpos diverged under gravity"
    assert np.isfinite(data.qvel).all(), "qvel diverged under gravity"
    assert np.abs(data.qvel).max() < 1.0, "the model is still moving after 1000 steps"
    if data.nefc:
        assert np.isfinite(data.efc_force[: data.nefc]).all()

    droop = {
        name: abs(data.joint(name).qpos[0] - value)
        for name, value in ARMS_DOWN.items()
    }
    worst = max(droop, key=droop.get)
    # Recorded so a regression in the gains is visible; H2 ships soft position gains and
    # SIMPLE has no gravity-compensation controller for this embodiment yet.
    assert droop[worst] < 0.6, f"unexpectedly large droop at {worst}: {droop[worst]:.3f} rad"


def test_mimic_constraints_hold_after_stepping(model_data):
    """The distal joints must track their masters through the equality constraints."""
    model, data = model_data
    _apply(model, data, {f"right_{k}": v for k, v in CLOSED_HAND.items()})

    # polycoef from the MJCF: thumb_3 = 0.8024 * thumb_2, index_2 = 1.0843 * index_1, ...
    for master, follower, gain in (
        ("right_thumb_2_joint", "right_thumb_3_joint", 0.8024),
        ("right_index_1_joint", "right_index_2_joint", 1.0843),
        ("right_middle_1_joint", "right_middle_2_joint", 1.0843),
    ):
        expected = gain * data.joint(master).qpos[0]
        assert data.joint(follower).qpos[0] == pytest.approx(expected, abs=1e-2), follower
    assert np.abs(data.qacc).max() < 1e6


# ---------------------------------------------------------------------------------------
# 6-11. arms, hands and palm kinematics
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("side,joints", [("right", RIGHT_ARM_JOINTS), ("left", LEFT_ARM_JOINTS)])
def test_arm_reaches_nontrivial_configurations(model_data, side, joints):
    model, data = model_data
    wrist = f"{side}_wrist_yaw_link"

    mujoco.mj_resetData(model, data)
    _apply(model, data, {**{j: 0.0 for j in UPPER_BODY_JOINTS}, **ARMS_DOWN})
    home = np.array(data.body(wrist).xpos, copy=True)

    reach = {
        f"{side}_shoulder_pitch_joint": -1.2,
        f"{side}_elbow_joint": 0.6,
        f"{side}_shoulder_roll_joint": -0.4 if side == "right" else 0.4,
    }
    _apply(model, data, reach)
    moved = np.array(data.body(wrist).xpos, copy=True)

    assert np.isfinite(data.qpos).all()
    assert np.linalg.norm(moved - home) > 0.2, f"{side} wrist barely moved: {moved - home}"
    assert moved[0] > home[0] + 0.1, "shoulder pitch should swing the wrist forward"
    for joint, target in reach.items():
        assert data.joint(joint).qpos[0] == pytest.approx(target, abs=5e-2), joint


@pytest.mark.parametrize("side", ["right", "left"])
def test_individual_inspire_fingers_move_their_own_links(model_data, side):
    """Each actuated Inspire joint drives its own finger, and only its own.

    Asserted at joint level: commanding one master joint must reach its target, carry its
    mimic-driven distal joint with it and visibly move that finger's tip link, while the
    other masters stay at rest. Link displacement alone is not a valid isolation test here
    because a closing thumb can physically push the index finger.
    """
    model, data = model_data
    fingers = {
        "thumb_2_joint": (f"{side}_thumb_3_joint", f"{side}_thumb_3", 0.8024),
        "index_1_joint": (f"{side}_index_2_joint", f"{side}_index_2", 1.0843),
        "middle_1_joint": (f"{side}_middle_2_joint", f"{side}_middle_2", 1.0843),
        "ring_1_joint": (f"{side}_ring_2_joint", f"{side}_ring_2", 1.0843),
        "little_1_joint": (f"{side}_little_2_joint", f"{side}_little_2", 1.0843),
    }
    neutral = {**{j: 0.0 for j in UPPER_BODY_JOINTS}, **ARMS_DOWN}

    for suffix, (mimic, link, gain) in fingers.items():
        mujoco.mj_resetData(model, data)
        _apply(model, data, neutral)
        before = np.array(data.body(link).xpos, copy=True)

        target = CLOSED_HAND[suffix]
        # kp=5 on the Inspire joints: convergence is slow, hence the step count/tolerance.
        _apply(model, data, {f"{side}_{suffix}": target}, steps=2000)

        commanded = data.joint(f"{side}_{suffix}").qpos[0]
        assert commanded == pytest.approx(target, abs=0.1), f"{side} {suffix} did not reach target"
        assert data.joint(mimic).qpos[0] == pytest.approx(gain * commanded, abs=1e-2), mimic
        moved = float(np.linalg.norm(np.array(data.body(link).xpos) - before))
        assert moved > 5e-3, f"{side} {suffix} did not move {link} (moved {moved:.4f} m)"

        # the other masters were not commanded and must stay at rest
        for other in fingers:
            if other == suffix:
                continue
            assert abs(data.joint(f"{side}_{other}").qpos[0]) < 0.2, (
                f"commanding {side} {suffix} disturbed {side} {other}"
            )
        # ... and the opposite hand is untouched
        opposite = "left" if side == "right" else "right"
        for other in fingers:
            assert abs(data.joint(f"{opposite}_{other}").qpos[0]) < 1e-3, (
                f"commanding {side} {suffix} moved the {opposite} hand"
            )


@pytest.mark.parametrize("side", ["right", "left"])
def test_thumb_opposition_joint_moves(model_data, side):
    """thumb_1 (opposition) is usable; it is the joint a pinch grasp needs first."""
    model, data = model_data
    mujoco.mj_resetData(model, data)
    _apply(model, data, {**{j: 0.0 for j in UPPER_BODY_JOINTS}, **ARMS_DOWN})
    before = np.array(data.body(f"{side}_thumb_4").xpos, copy=True)

    _apply(model, data, {f"{side}_thumb_1_joint": CLOSED_HAND["thumb_1_joint"]}, steps=2000)

    assert data.joint(f"{side}_thumb_1_joint").qpos[0] == pytest.approx(
        CLOSED_HAND["thumb_1_joint"], abs=0.1
    )
    assert np.linalg.norm(np.array(data.body(f"{side}_thumb_4").xpos) - before) > 5e-3


def test_mjcf_is_strict_xml():
    """MuJoCo's parser is lenient; Genesis parses the same file with ElementTree.

    A comment containing ``--`` loads fine in MuJoCo and makes Genesis fail at scene build,
    so the strict parse is asserted here rather than discovered by the renderer.
    """
    import xml.etree.ElementTree as ElementTree

    ElementTree.parse(_require_assets())


def _body_pairs_in_contact(model, data):
    """{body_a, body_b} for every active contact, as a set of frozensets."""
    def body_of(geom):
        return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom]))

    return [
        frozenset((body_of(c.geom1), body_of(c.geom2)))
        for c in (data.contact[i] for i in range(data.ncon))
    ]


@pytest.mark.parametrize("side", ["right", "left"])
def test_thumb_flexes_through_its_commanded_range(model_data, side):
    """thumb_2 drives the thumb chain end to end.

    The vendored MJCF excludes the `*_wrist_yaw_link` <-> `*_thumb_2` body pair, whose
    convex hulls overlap because the thumb hub is assembled inside the hand base housing.
    Without that exclusion the contact pinned this joint at zero. See SOURCE.md.
    """
    model, data = model_data
    limit = float(model.jnt_range[data.joint(f"{side}_thumb_2_joint").id][1])
    assert limit == pytest.approx(CLOSED_HAND["thumb_2_joint"], abs=1e-3)

    mujoco.mj_resetData(model, data)
    _apply(model, data, {**{j: 0.0 for j in UPPER_BODY_JOINTS}, **ARMS_DOWN})
    tip_open = np.array(data.body(f"{side}_thumb_4").xpos, copy=True)

    # sweep the full range, not just the endpoint: a mid-range blockage must fail too
    reached = []
    for fraction in (0.25, 0.5, 0.75, 1.0):
        target = fraction * limit
        _apply(model, data, {f"{side}_thumb_2_joint": target}, steps=2000)
        reached.append(float(data.joint(f"{side}_thumb_2_joint").qpos[0]))
        assert reached[-1] == pytest.approx(target, abs=0.1), (
            f"{side} thumb_2 stalled at {reached[-1]:.3f} rad commanding {target:.3f}"
        )

    assert reached == sorted(reached), f"{side} thumb_2 did not flex monotonically: {reached}"
    tip_closed = np.array(data.body(f"{side}_thumb_4").xpos, copy=True)
    assert np.linalg.norm(tip_closed - tip_open) > 1e-2, "the thumb tip barely moved"


@pytest.mark.parametrize("side", ["right", "left"])
def test_wrist_thumb_self_contact_is_gone(model_data, side):
    """The pathological pair produces no contact anywhere in the thumb's range.

    Checked kinematically (mj_forward, no actuation) so the result is a statement about the
    model rather than about how hard the actuator pushed.
    """
    model, data = model_data
    pathological = frozenset((f"{side}_wrist_yaw_link", f"{side}_thumb_2"))
    limit = float(model.jnt_range[data.joint(f"{side}_thumb_2_joint").id][1])

    for fraction in np.linspace(0.0, 1.0, 9):
        mujoco.mj_resetData(model, data)
        angle = fraction * limit
        data.joint(f"{side}_thumb_2_joint").qpos[0] = angle
        data.joint(f"{side}_thumb_3_joint").qpos[0] = 0.8024 * angle
        data.joint(f"{side}_thumb_4_joint").qpos[0] = 0.9487 * 0.8024 * angle
        mujoco.mj_forward(model, data)
        assert pathological not in _body_pairs_in_contact(model, data), (
            f"{side} wrist/thumb contact reappeared at thumb_2={angle:.3f} rad"
        )

    # and the default pose is contact-free overall, which it was not before the fix
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    assert data.ncon == 0, f"unexpected self-contacts at rest: {_body_pairs_in_contact(model, data)}"


def test_hand_contacts_are_not_globally_disabled(model_data):
    """Only the two assembled hub pairs are excluded; real hand contacts still happen."""
    model, data = model_data

    assert model.nexclude == 2, f"expected exactly 2 contact exclusions, found {model.nexclude}"
    # exclude_signature packs the two body ids as (body1 << 16) + body2
    excluded = {
        frozenset((
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(signature) >> 16),
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(signature) & 0xFFFF),
        ))
        for signature in model.exclude_signature
    }
    assert excluded == {
        frozenset(("left_wrist_yaw_link", "left_thumb_2")),
        frozenset(("right_wrist_yaw_link", "right_thumb_2")),
    }, f"unexpected contact exclusions: {excluded}"

    # closing every right finger at once: the thumb must still collide with the fingers
    mujoco.mj_resetData(model, data)
    for suffix, target in CLOSED_HAND.items():
        data.joint(f"right_{suffix}").qpos[0] = target
    for driven, gain, driver in (("thumb_3", 0.8024, "thumb_2"), ("thumb_4", 0.9487, "thumb_3")):
        data.joint(f"right_{driven}_joint").qpos[0] = gain * data.joint(f"right_{driver}_joint").qpos[0]
    for finger in ("index", "middle", "ring", "little"):
        data.joint(f"right_{finger}_2_joint").qpos[0] = (
            1.0843 * data.joint(f"right_{finger}_1_joint").qpos[0]
        )
    mujoco.mj_forward(model, data)

    pairs = _body_pairs_in_contact(model, data)
    assert pairs, "a fully closed hand produced no contacts at all: collisions are disabled"
    thumb_bodies = {"right_thumb_2", "right_thumb_3", "right_thumb_4"}
    assert any(pair & thumb_bodies for pair in pairs), (
        f"the closed thumb touches nothing: {pairs}"
    )


@pytest.mark.parametrize("side", ["right", "left"])
def test_mimic_constraints_still_drive_the_distal_joints(model_data, side):
    """The contact exclusion must not have disturbed the 12 equality constraints."""
    model, data = model_data
    assert model.neq == 12

    mujoco.mj_resetData(model, data)
    _apply(model, data, {**{j: 0.0 for j in UPPER_BODY_JOINTS}, **ARMS_DOWN})
    _apply(model, data, {f"{side}_{suffix}": value for suffix, value in CLOSED_HAND.items()},
           steps=2000)

    thumb_2 = float(data.joint(f"{side}_thumb_2_joint").qpos[0])
    thumb_3 = float(data.joint(f"{side}_thumb_3_joint").qpos[0])
    assert thumb_3 == pytest.approx(0.8024 * thumb_2, abs=1e-2)
    assert float(data.joint(f"{side}_thumb_4_joint").qpos[0]) == pytest.approx(
        0.9487 * thumb_3, abs=1e-2
    )
    for finger in ("index", "middle", "ring", "little"):
        master = float(data.joint(f"{side}_{finger}_1_joint").qpos[0])
        assert float(data.joint(f"{side}_{finger}_2_joint").qpos[0]) == pytest.approx(
            1.0843 * master, abs=1e-2
        ), f"{side} {finger} mimic broke"
        assert master > 0.5, f"{side} {finger} did not close ({master:.3f} rad)"


# ---------------------------------------------------------------------------------------
# cuRobo: the committed configuration validated against the MJCF
# ---------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def curobo_model():
    _require_assets()
    pytest.importorskip("curobo", reason="cuRobo is not installed in this environment")
    from curobo.cuda_robot_model.cuda_robot_model import CudaRobotModel
    from curobo.types.base import TensorDeviceType
    from curobo.types.robot import RobotConfig

    from simple.utils import load_yaml

    raw = load_yaml(resolve_data_path(H2Inspire.robot_cfg))["robot_cfg"]
    config = H2Inspire.curobo_robot_cfg()

    # The committed file is already in SIMPLE's cuRobo schema: the accessor may only make
    # the two asset paths absolute, and must change nothing else.
    for key, value in raw["kinematics"].items():
        if key.startswith("external_"):
            assert os.path.isabs(config["kinematics"][key]), f"{key} was not resolved"
            assert config["kinematics"][key].endswith(value), f"{key} no longer points at {value}"
            continue
        assert config["kinematics"][key] == value, f"cuRobo config key '{key}' was altered"
    assert set(config["kinematics"]) == set(raw["kinematics"]), "keys were added or dropped"

    kin = CudaRobotModel(RobotConfig.from_dict(config, TensorDeviceType()).kinematics)
    return raw, kin, config


def test_curobo_config_matches_the_mujoco_model(curobo_model, model_data):
    """Every joint, lock and frame the cuRobo config names must exist in the MJCF."""
    config, kin, _ = curobo_model
    model, _ = model_data
    kinematics = config["kinematics"]
    mjcf_joints = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)}

    # active joints: waist yaw + the seven right-arm joints, in the config's order
    assert list(kin.joint_names) == [
        "waist_yaw_joint", *RIGHT_ARM_JOINTS
    ], f"unexpected cuRobo active joints: {kin.joint_names}"
    assert set(kin.joint_names) <= mjcf_joints

    # locked joints must all exist, and must not overlap the active set
    locked = set(kinematics["lock_joints"])
    assert locked <= mjcf_joints, f"locked joints missing from the MJCF: {sorted(locked - mjcf_joints)}"
    assert not locked & set(kin.joint_names)
    # Together they must cover every upper-body joint. Note the cuRobo URDF has no mimic
    # joints, so its hands expose all 24 joints as independent -- masters *and* the distal
    # joints the MJCF drives by equality -- and every one of them is locked.
    upper_body_urdf_joints = set(UPPER_BODY_JOINTS) | set(MIMIC_JOINTS)
    assert locked | set(kin.joint_names) == upper_body_urdf_joints, (
        "cuRobo neither locks nor actuates: "
        f"{sorted(upper_body_urdf_joints - locked - set(kin.joint_names))}"
    )
    # the hands are held entirely outside cuRobo, at zero
    assert set(LEFT_HAND_JOINTS) | set(RIGHT_HAND_JOINTS) | set(MIMIC_JOINTS) <= locked
    assert all(kinematics["lock_joints"][j] == 0.0
               for j in set(LEFT_HAND_JOINTS) | set(RIGHT_HAND_JOINTS) | set(MIMIC_JOINTS))

    assert kinematics["base_link"] == H2Inspire.base_link
    assert kinematics["ee_link"] == H2Inspire.curobo_tool_frame
    # the chain must be named explicitly; SIMPLE's cuRobo build does not derive it
    assert kinematics["link_names"] == kinematics["collision_link_names"]

    # collision spheres from h2_spheres.yml are actually loaded
    spheres = kin.kinematics_config.link_spheres
    assert int(kin.kinematics_config.total_spheres) > 100, "collision spheres missing"
    assert bool(spheres[:, 3].max() > 0), "collision spheres have no radius"


def test_curobo_fk_matches_mujoco(curobo_model, model_data):
    """The strongest correspondence check: same q -> same palm pose in both engines."""
    import torch

    config, kin, _ = curobo_model
    model, data = model_data

    q = {
        "waist_yaw_joint": 0.2,
        "right_shoulder_pitch_joint": -0.6,
        "right_shoulder_roll_joint": -0.3,
        "right_shoulder_yaw_joint": 0.15,
        "right_elbow_joint": 1.1,
        "right_wrist_roll_joint": 0.2,
        "right_wrist_pitch_joint": -0.1,
        "right_wrist_yaw_joint": 0.3,
    }
    # MuJoCo: the standalone model is rooted at the pelvis, so world == cuRobo base frame.
    mujoco.mj_resetData(model, data)
    for name, value in {**H2Inspire.init_joint_states, **dict(config["kinematics"]["lock_joints"]), **q}.items():
        data.joint(name).qpos[0] = value
    mujoco.mj_forward(model, data)
    mj_pos = np.array(data.site(H2Inspire.right_palm_site).xpos, copy=True)
    mj_mat = np.array(data.site(H2Inspire.right_palm_site).xmat, copy=True).reshape(3, 3)

    state = kin.get_state(
        torch.tensor([[q[name] for name in kin.joint_names]], dtype=torch.float32, device="cuda")
    )
    cu_pos = state.ee_position.detach().cpu().numpy()[0]
    cu_quat = state.ee_quaternion.detach().cpu().numpy()[0]  # wxyz

    import transforms3d as t3d

    cu_mat = t3d.quaternions.quat2mat(cu_quat)
    position_error = float(np.linalg.norm(cu_pos - mj_pos))
    rotation_error = float(np.degrees(np.arccos(np.clip((np.trace(cu_mat.T @ mj_mat) - 1) / 2, -1, 1))))

    assert position_error < 2e-3, (
        f"cuRobo tool frame disagrees with the MuJoCo palm site by {position_error*1e3:.2f} mm "
        f"(curobo {cu_pos}, mujoco {mj_pos})"
    )
    assert rotation_error < 0.5, f"tool-frame orientation differs by {rotation_error:.3f} deg"


def test_curobo_ik_reaches_a_forward_pose(curobo_model):
    """One reachable right-arm pose, at roughly CNC-handle height in front of the robot."""
    import torch
    from curobo.types.base import TensorDeviceType
    from curobo.types.math import Pose
    from curobo.types.robot import RobotConfig
    from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig

    _, kin, compat_config = curobo_model
    tensor_args = TensorDeviceType()
    ik = IKSolver(
        IKSolverConfig.load_from_robot_config(
            RobotConfig.from_dict(compat_config, tensor_args),
            None,
            rotation_threshold=0.05,
            position_threshold=0.005,
            num_seeds=32,
            self_collision_check=True,
            self_collision_opt=True,
            tensor_args=tensor_args,
            use_cuda_graph=False,
        )
    )
    # In front of the pelvis, palm forward: a plausible pre-grasp for a door handle.
    target = Pose(
        position=tensor_args.to_device([[0.45, -0.15, 0.15]]),
        quaternion=tensor_args.to_device([[0.5, -0.5, -0.5, -0.5]]),
    )
    result = ik.solve_batch(target)
    assert bool(result.success.any()), "cuRobo IK found no solution for the test pose"

    solution = result.solution[result.success][0].detach().cpu().numpy()
    assert solution.shape[-1] == len(kin.joint_names) == 8
    reached = kin.get_state(torch.as_tensor(solution, dtype=torch.float32, device="cuda").view(1, -1))
    error = float(np.linalg.norm(
        reached.ee_position.detach().cpu().numpy()[0] - np.array([0.45, -0.15, 0.15])
    ))
    assert error < 5e-3, f"IK solution lands {error*1e3:.1f} mm from the requested position"


def test_head_camera_mount_points_at_a_real_body(model_data):
    """The mount exists in the model; its calibration is explicitly not claimed."""
    model, _ = model_data
    mount = H2Inspire().camera_mount("head", "eye_in_head")
    assert mount is not None
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, mount.parent_link) >= 0
    # position taken verbatim from the URDF's fixed `camera` joint
    np.testing.assert_allclose(mount.position, (0.08667, 0.03, 0.0099))
    assert H2Inspire.head_camera_calibrated is False, (
        "flip this only once the optical frame and intrinsics are measured"
    )


def test_palm_frames_match_the_declared_offsets(model_data):
    """The MJCF site and the URDF-derived left offset must agree with the wrist links."""
    model, data = model_data
    mujoco.mj_resetData(model, data)
    _apply(model, data, {**{j: 0.0 for j in UPPER_BODY_JOINTS}, **ARMS_DOWN})

    site = data.site(H2Inspire.right_palm_site)
    wrist = data.body(H2Inspire.right_palm_link)
    offset, _ = H2Inspire.palm_offset_in_wrist["right"]
    expected = np.asarray(wrist.xpos) + np.asarray(wrist.xmat).reshape(3, 3) @ np.asarray(offset)
    np.testing.assert_allclose(np.asarray(site.xpos), expected, atol=1e-6)

    # both palms must be distinct, in front of the torso, and mirrored about y
    left_wrist = data.body(H2Inspire.left_palm_link)
    assert np.linalg.norm(np.asarray(wrist.xpos) - np.asarray(left_wrist.xpos)) > 0.2
    assert wrist.xpos[1] < 0.0 < left_wrist.xpos[1]
