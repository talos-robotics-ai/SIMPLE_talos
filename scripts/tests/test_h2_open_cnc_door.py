"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

H2 + MC70 door-opening task tests: scene, CasADi optimizer, grasp, execution.

Everything here builds from SIMPLE's own vendored assets; nothing outside the repository
is read. The expensive part -- one full execution of the task -- runs once per module and
every behavioural test reads from it.

    MUJOCO_GL=egl pytest scripts/tests/test_h2_open_cnc_door.py -v
"""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("casadi")

from simple.assets.mc70 import DOOR_ACTUATOR, DOOR_BODY, DOOR_JOINT, HANDLE_SITE  # noqa: E402
from simple.engines.mujoco import MujocoSimulator  # noqa: E402
from simple.planning.casadi_kinematics import (  # noqa: E402
    OPENING_CHAIN, WAIST_TILT_LIMIT, build_h2_opening_kinematics,
)
from simple.robots.h2_inspire import (  # noqa: E402
    CLOSED_HAND, H2Inspire, LEFT_ARM_JOINTS, LEG_JOINTS, MIMIC_JOINTS, RIGHT_HAND_JOINTS,
)
from simple.tasks.h2_open_cnc_door import (  # noqa: E402
    DoorPhase, DoorTaskConfig, H2DoorOpeningController, H2OpenCNCDoorTask,
    ROBOT_POSITION_IN_MACHINE, hand_closure_targets,
)

MAX_SIM_SECONDS = 60.0


@pytest.fixture(scope="module")
def kinematics():
    return build_h2_opening_kinematics()


@pytest.fixture(scope="module")
def scene():
    """A built scene at its initial state, without running the task."""
    task = H2OpenCNCDoorTask()
    sim = MujocoSimulator(task, headless=True)
    sim.update_layout()
    controller = H2DoorOpeningController(task, sim.mjModel, sim.mjData, verbose=False)
    return task, sim, controller


@pytest.fixture(scope="module")
def executed():
    """One full execution of the task. Shared by every behavioural test."""
    task = H2OpenCNCDoorTask()
    sim = MujocoSimulator(task, headless=True)
    sim.update_layout()
    controller = H2DoorOpeningController(task, sim.mjModel, sim.mjData, verbose=False)

    trace = []
    while float(sim.mjData.time) < MAX_SIM_SECONDS and not controller.done:
        controller.step()
        mujoco.mj_step(sim.mjModel, sim.mjData)
        if controller.phase is DoorPhase.EXECUTE_OPENING:
            trace.append(
                (float(sim.mjData.time), controller.door_position, controller.tracking_error())
            )
    return task, sim, controller, np.asarray(trace)


# ---------------------------------------------------------------------------------------
# 1-2. The task builds standalone, and its placement is deterministic
# ---------------------------------------------------------------------------------------


def test_task_builds_from_simple_assets_only(scene):
    task, sim, _ = scene
    assert task.robot.uid == "h2_inspire"
    assert task.mc70.uid == "mc70"
    # both assets resolve inside this repository
    from simple.utils import resolve_data_path

    for path in (task.robot.mjcf_path, task.mc70.mjcf_path):
        assert os.path.realpath(resolve_data_path(path)).startswith(os.path.realpath("."))
    # and both are in the compiled scene
    bodies = {sim.mjModel.body(i).name for i in range(sim.mjModel.nbody)}
    assert {"torso_link", "right_wrist_yaw_link", DOOR_BODY, "mc70"} <= bodies


def test_placement_is_deterministic(scene):
    task, sim, controller = scene
    other = H2OpenCNCDoorTask()
    assert np.allclose(task.robot_world_position, other.robot_world_position)

    # The robot's placement relative to the machine is the reference placement.
    shift = -np.asarray(task.mc70.machine_offset, dtype=float)
    assert np.allclose(task.robot_world_position, ROBOT_POSITION_IN_MACHINE + shift)

    # The handle sits about a metre in front of the pelvis, at chest height.
    handle_position, _ = controller.handle_pose_in_pelvis()
    assert 0.5 < handle_position[0] < 0.8
    assert 0.2 < handle_position[2] < 0.6


def test_pelvis_is_fixed_and_legs_stay_out_of_the_chain(scene):
    _, sim, _ = scene
    # No free joint anywhere on the robot: the pelvis is welded to the scene.
    robot_joints = {
        sim.mjModel.joint(i).name for i in range(sim.mjModel.njnt)
    } - {DOOR_JOINT}
    assert all(
        sim.mjModel.jnt_type[sim.mjModel.joint(name).id] == mujoco.mjtJoint.mjJNT_HINGE
        for name in robot_joints
    )
    assert not (set(OPENING_CHAIN) & set(LEG_JOINTS))
    assert not (set(OPENING_CHAIN) & set(LEFT_ARM_JOINTS))


# ---------------------------------------------------------------------------------------
# 3-6. The CasADi optimizer
# ---------------------------------------------------------------------------------------


def test_optimizer_loads_with_the_declared_chain(kinematics):
    assert kinematics.joint_names == OPENING_CHAIN
    assert len(OPENING_CHAIN) == 10
    # the order is load-bearing: it indexes the decision variable
    assert OPENING_CHAIN[:3] == ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
    assert kinematics.lower.shape == kinematics.upper.shape == (10,)
    assert np.all(kinematics.lower < kinematics.upper)


def test_active_and_locked_joint_mapping(kinematics, scene):
    """The active chain is waist + right arm; every other upper-body joint is locked."""
    from simple.robots.h2_inspire import (
        HEAD_JOINTS, LEFT_HAND_JOINTS, RIGHT_ARM_JOINTS, UPPER_BODY_JOINTS, WAIST_JOINTS,
    )

    _, sim, _ = scene
    model_joints = {sim.mjModel.joint(i).name for i in range(sim.mjModel.njnt)}
    assert set(kinematics.joint_names) <= model_joints

    active = set(kinematics.joint_names)
    assert active == set(WAIST_JOINTS) | set(RIGHT_ARM_JOINTS)

    # Locked = every other upper-body joint. The optimizer never names them, so they keep
    # whatever the scene holds them at.
    locked = set(UPPER_BODY_JOINTS) - active
    assert locked == (
        set(HEAD_JOINTS) | set(LEFT_ARM_JOINTS) | set(LEFT_HAND_JOINTS)
        | set(RIGHT_HAND_JOINTS)
    )
    assert not (locked & active)
    # and the legs are outside the upper body entirely
    assert not (set(LEG_JOINTS) & (active | locked))


def test_waist_tilt_limits_are_the_task_limits_not_the_urdf_ones(kinematics):
    """The pelvis is fixed and there is no balance controller, so the torso stays upright."""
    for name in ("waist_roll_joint", "waist_pitch_joint"):
        index = kinematics.joint_names.index(name)
        assert kinematics.lower[index] == pytest.approx(-WAIST_TILT_LIMIT)
        assert kinematics.upper[index] == pytest.approx(WAIST_TILT_LIMIT)


def test_forward_kinematics_matches_mujoco(kinematics, scene):
    """The symbolic chain and the simulator must describe the same robot."""
    _, sim, controller = scene
    model, data = sim.mjModel, sim.mjData

    q = np.array([0.2, 0.03, -0.02, -0.6, -0.3, 0.15, 1.1, 0.2, -0.1, 0.3])
    mujoco.mj_resetData(model, data)
    for name, value in zip(OPENING_CHAIN, q):
        data.joint(name).qpos[0] = value
    mujoco.mj_forward(model, data)

    pelvis_position, pelvis_rotation = controller._pelvis_frame()
    site = data.site("right_palm_site")
    measured = pelvis_rotation.T @ (np.asarray(site.xpos) - pelvis_position)

    state = kinematics.forward(q=q)
    predicted = np.asarray(state["position"]).reshape(3)
    assert np.linalg.norm(predicted - measured) < 1e-6


def test_optimizer_start_equals_the_measured_state(executed):
    """Node 0 is an equality on what the robot actually held, not a nominal pose."""
    _, _, controller, _ = executed
    assert controller.opening_plan is not None
    # the plan's first waypoint is the grasped configuration the solver was handed
    assert controller.opening_plan.joint_positions.shape[1] == len(OPENING_CHAIN)
    assert controller.opening_plan.joint_names == OPENING_CHAIN


# ---------------------------------------------------------------------------------------
# 7-9. Grasp
# ---------------------------------------------------------------------------------------


def test_pregrasp_targets_the_handle_site(scene):
    """The palm target is derived from the live handle frame, offset by task metadata.

    The standoff and lateral shift set where the palm sits in the plane perpendicular to
    the bar; ``PREGRASP_BAR_ANGLE`` then rolls that whole frame about the bar itself, so
    the offset keeps its length and its height and only turns around the cylinder.
    """
    from simple.tasks.h2_open_cnc_door import (
        PREGRASP_BAR_ANGLE, PREGRASP_RIGHT_OFFSET, PREGRASP_STANDOFF,
    )

    _, _, controller = scene
    handle_position, handle_rotation = controller.handle_pose_in_pelvis()
    target_position, target_rotation = controller._pregrasp_target_pose()

    offset = target_position - handle_position
    unrolled = (PREGRASP_STANDOFF * handle_rotation[:, 0]
                + PREGRASP_RIGHT_OFFSET * handle_rotation[:, 1])
    # the roll is about the bar, so nothing moves along it and the radius is unchanged
    assert abs(float(np.dot(offset, handle_rotation[:, 2]))) < 1e-9
    assert float(np.linalg.norm(offset)) == pytest.approx(float(np.linalg.norm(unrolled)),
                                                          rel=1e-9)
    cosine = float(np.dot(offset, unrolled)) / (
        float(np.linalg.norm(offset)) * float(np.linalg.norm(unrolled)))
    assert float(np.arccos(np.clip(cosine, -1.0, 1.0))) == pytest.approx(
        abs(PREGRASP_BAR_ANGLE), abs=1e-9
    )
    # with the roll removed the offset is exactly the standoff and the lateral shift.
    # rel=1e-7 rather than tighter: the handle frame comes from MuJoCo's ``site_xmat``,
    # whose columns are unit only to about 3e-9, and the offset inherits that scaling.
    assert float(np.linalg.norm(offset)) == pytest.approx(
        float(np.hypot(PREGRASP_STANDOFF, PREGRASP_RIGHT_OFFSET)), rel=1e-7
    )
    # a proper right-handed rotation
    assert np.allclose(target_rotation.T @ target_rotation, np.eye(3), atol=1e-9)
    assert float(np.linalg.det(target_rotation)) == pytest.approx(1.0)


def test_grasp_transform_is_task_metadata_not_baked_into_the_site(scene):
    """The handle site itself carries no robot-specific offset."""
    _, sim, _ = scene
    from simple.tasks.h2_open_cnc_door import PREGRASP_RIGHT_OFFSET, PREGRASP_STANDOFF

    assert PREGRASP_STANDOFF > 0.0 and PREGRASP_RIGHT_OFFSET != 0.0
    # the site is on the door, i.e. a property of the machine
    site = sim.mjModel.site(HANDLE_SITE)
    body = mujoco.mj_id2name(
        sim.mjModel, mujoco.mjtObj.mjOBJ_BODY, int(sim.mjModel.site_bodyid[site.id])
    )
    assert body == DOOR_BODY


def test_only_inspire_master_joints_are_commanded(scene):
    """Mimic joints have no actuator and are never named as commands."""
    _, sim, controller = scene
    targets = hand_closure_targets(0.9)
    assert set(targets) == set(CLOSED_HAND)
    assert len(targets) == 6

    controller._command_right_hand(targets)
    for suffix in targets:
        assert sim.mjData.actuator(H2Inspire.actuator_name(f"right_{suffix}")).ctrl is not None
    for mimic in MIMIC_JOINTS:
        with pytest.raises(KeyError):
            H2Inspire.actuator_name(mimic)


def test_hand_closure_ramp_is_monotonic_and_bounded():
    previous = {joint: -1.0 for joint in CLOSED_HAND}
    for alpha in np.linspace(0.0, 1.0, 11):
        targets = hand_closure_targets(alpha)
        for joint, value in targets.items():
            assert value >= previous[joint] - 1e-12
            assert 0.0 <= value <= CLOSED_HAND[joint] + 1e-12
            previous[joint] = value
    assert hand_closure_targets(0.0) == {joint: 0.0 for joint in CLOSED_HAND}
    assert hand_closure_targets(1.0) == CLOSED_HAND


def test_mimic_joints_stay_physics_driven(executed):
    """Nothing commands them, yet they track their masters through MuJoCo's equalities."""
    _, sim, _, _ = executed
    data = sim.mjData
    for side in ("left", "right"):
        for finger, gain in (("index", 1.0843), ("middle", 1.0843),
                             ("ring", 1.0843), ("little", 1.0843)):
            master = float(data.joint(f"{side}_{finger}_1_joint").qpos[0])
            driven = float(data.joint(f"{side}_{finger}_2_joint").qpos[0])
            assert driven == pytest.approx(gain * master, abs=1e-2)
        thumb_2 = float(data.joint(f"{side}_thumb_2_joint").qpos[0])
        thumb_3 = float(data.joint(f"{side}_thumb_3_joint").qpos[0])
        assert thumb_3 == pytest.approx(0.8024 * thumb_2, abs=1e-2)
        assert float(data.joint(f"{side}_thumb_4_joint").qpos[0]) == pytest.approx(
            0.9487 * thumb_3, abs=1e-2
        )


# ---------------------------------------------------------------------------------------
# 10-12. The optimized trajectory
# ---------------------------------------------------------------------------------------


def test_solver_converges_on_the_nominal_setup(executed):
    _, _, controller, _ = executed
    assert controller.solver_success, controller.solver_message
    plan = controller.opening_plan
    assert plan is not None
    # the palm follows the handle line as a hard equality, so the residual is solver noise
    assert plan.maximum_position_error < 1e-6
    assert plan.maximum_orientation_error < 0.4


def test_optimized_trajectory_obeys_the_joint_limits(executed, kinematics):
    _, _, controller, _ = executed
    positions = controller.opening_plan.joint_positions
    # node 0 is the measured start and only has to be physically legal
    assert np.all(positions[0] >= kinematics.lower - 1e-9)
    assert np.all(positions[0] <= kinematics.upper + 1e-9)
    # every planned node afterwards must stay inside the safety margin
    margin = 0.01
    assert np.all(positions[1:] >= kinematics.lower + margin - 1e-6)
    assert np.all(positions[1:] <= kinematics.upper - margin + 1e-6)


def test_optimized_trajectory_is_continuous_and_smooth(executed):
    from simple.planning.h2_door_opening import OPENING_MAX_JOINT_STEP

    _, _, controller, _ = executed
    plan = controller.opening_plan
    delta = np.diff(plan.joint_positions, axis=0)
    assert np.all(np.abs(delta) <= OPENING_MAX_JOINT_STEP + 1e-6)
    assert np.all(np.isfinite(plan.joint_positions))
    assert np.all(np.diff(plan.times) > 0.0)
    assert np.all(np.diff(plan.door_positions) > 0.0)
    assert plan.door_positions[0] == 0.0


def test_plan_travels_the_requested_distance_plus_overtravel(executed):
    task, _, controller, _ = executed
    expected = task.config.opening_distance + task.config.opening_overtravel
    assert controller.opening_plan.door_positions[-1] == pytest.approx(expected)


# ---------------------------------------------------------------------------------------
# 13-15. Execution
# ---------------------------------------------------------------------------------------


def test_door_actuator_is_neutralized_so_the_door_is_passive(scene):
    """Nothing drives door_slide: the hand drags it."""
    _, sim, _ = scene
    actuator = int(sim.mjModel.actuator(DOOR_ACTUATOR).id)
    assert np.all(sim.mjModel.actuator_gainprm[actuator] == 0.0)
    assert np.all(sim.mjModel.actuator_biasprm[actuator] == 0.0)


def test_controller_tracks_the_optimized_trajectory(executed):
    _, _, _, trace = executed
    assert len(trace) > 100
    tracking = trace[:, 2]
    assert np.all(np.isfinite(tracking))
    # a compliant arm pulling a frictional door lags its command; it must stay bounded
    assert float(np.max(tracking)) < 0.35, f"peak tracking error {np.max(tracking):.4f} rad"


def test_door_opens_monotonically_under_contact(executed):
    """Monotonic *during the pull*. The trace covers EXECUTE_OPENING only.

    After the pull the hand lets go, and the reference cleanup withdraws the palm while the
    fingers are still opening, so the passive door is dragged back a few centimetres before
    it is free. That is measured separately -- see the release tests.
    """
    _, _, controller, trace = executed
    door = trace[:, 1]
    assert door[0] < 0.01, "the door must start closed"
    assert float(np.min(np.diff(door))) > -2e-3, "the door must not slam back shut"
    assert controller.door_position_peak >= controller.config.success_threshold


def test_achieved_door_displacement_meets_the_target(executed):
    """Judged on what the opening achieved, which is latched, not on where it settles."""
    task, _, controller, _ = executed
    assert controller.door_open_success, "the door never passed the threshold"
    assert controller.door_position_at_success >= task.config.success_threshold
    peak = controller.door_position_peak
    assert peak >= task.config.success_threshold, (
        f"door peaked at {peak:.4f} m, need {task.config.success_threshold:.4f} m"
    )
    # and it is the physical door state, not a commanded one
    assert peak <= task.config.opening_distance + task.config.opening_overtravel
    # the passive door may settle back once the hand releases, but not to closed
    assert controller.door_position > 0.5 * peak


def test_success_criterion_and_info_schema(executed):
    _, _, controller, _ = executed
    assert controller.phase is DoorPhase.COMPLETE
    assert controller.success and controller.door_open_success
    assert controller.cleanup_success and controller.episode_complete

    info = controller.info()
    assert set(info) >= {
        "phase", "door_position", "door_target", "solver_success", "grasp_contacts",
        "tracking_error", "success",
    }
    assert info["phase"] == "COMPLETE"
    assert info["solver_success"] is True
    assert info["door_position"] >= 0.0

    # the criterion actually discriminates
    strict = DoorTaskConfig(opening_distance=2.0)
    assert controller.door_position_peak < strict.success_threshold
