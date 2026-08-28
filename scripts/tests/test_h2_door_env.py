"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

Gym environment and LeRobot recording tests for ``simple/H2OpenCNCDoorMP-v0``.

These exercise the *environment* path -- registration, spaces, seeding, termination and
the physical invariants -- rather than the task internals, which
``test_h2_open_cnc_door.py`` covers. One full episode runs per module and the behavioural
tests read from its trace.

    MUJOCO_GL=egl pytest scripts/tests/test_h2_door_env.py -v
"""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("casadi")
gym = pytest.importorskip("gymnasium")

import simple.envs  # noqa: E402,F401  - registers the environment ids

from simple.assets.mc70 import DOOR_ACTUATOR, DOOR_JOINT  # noqa: E402
from simple.robots.h2_inspire import ACTUATED_JOINTS, MIMIC_JOINTS  # noqa: E402
from simple.tasks.h2_open_cnc_door import (  # noqa: E402
    ACTION_JOINTS, STATE_JOINTS, DoorPhase, H2DoorAgent,
)

ENV_ID = "simple/H2OpenCNCDoorMP-v0"
MAKE_KWARGS = dict(sim_mode="mujoco", headless=True, webrtc=False, dr_level=0, render_hz=30)


def _make(**overrides):
    kwargs = {**MAKE_KWARGS, **overrides}
    return gym.make(ENV_ID, **kwargs)


@pytest.fixture(scope="module")
def episode():
    """One full episode, with a per-step trace of everything the invariants need."""
    env = _make()
    obs, info = env.reset(seed=0)
    inner = env.unwrapped
    agent = H2DoorAgent(inner.task, env=inner)

    model, data = inner.mujoco.mjModel, inner.mujoco.mjData
    door_qpos_adr = int(model.joint(DOOR_JOINT).qposadr[0])
    door_dof_adr = int(model.joint(DOOR_JOINT).dofadr[0])
    door_actuator = int(model.actuator(DOOR_ACTUATOR).id)

    trace = []
    terminated = truncated = False
    while True:
        try:
            action = agent.get_action(obs, info)
        except StopIteration:
            break
        obs, reward, terminated, truncated, info = env.step(action)
        trace.append({
            "phase": info["phase"],
            "door": float(data.qpos[door_qpos_adr]),
            "door_vel": float(data.qvel[door_dof_adr]),
            "door_ctrl": float(data.ctrl[door_actuator]),
            "door_qfrc_applied": float(data.qfrc_applied[door_dof_adr]),
            "contacts": int(info["grasp_contacts"]),
            "action": np.asarray(list(action.parameters["target_qpos"].values()), dtype=float),
            "state": np.asarray(obs["state"], dtype=float),
            "reward": float(reward),
        })
        if terminated or truncated:
            break
    result = {
        "trace": trace, "info": info, "terminated": terminated, "truncated": truncated,
        "obs": obs, "controller": inner.controller, "task": inner.task,
        "door_actuator_gain": model.actuator_gainprm[door_actuator].copy(),
        "door_actuator_bias": model.actuator_biasprm[door_actuator].copy(),
        "steps": len(trace),
    }
    env.close()
    return result


# ---------------------------------------------------------------------------------------
# Registration and spaces
# ---------------------------------------------------------------------------------------


def test_environment_is_registered_and_constructible():
    env = _make()
    assert env.unwrapped.task.uid == "h2_open_cnc_door_mp"
    assert env.unwrapped.task.instruction == "open the door of the CNC machine"
    env.close()


def test_action_space_shape_limits_and_exact_ordering():
    env = _make()
    env.reset(seed=0)  # the MuJoCo model is compiled here, and the bounds are read from it
    space = env.unwrapped.action_space
    assert space.shape == (16,)
    assert len(ACTION_JOINTS) == 16

    # exact ordering: 10 opening-chain joints, then the 6 right Inspire masters
    assert ACTION_JOINTS[:10] == (
        "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
        "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    )
    assert ACTION_JOINTS[10:] == (
        "right_thumb_1_joint", "right_thumb_2_joint", "right_index_1_joint",
        "right_middle_1_joint", "right_ring_1_joint", "right_little_1_joint",
    )

    # nothing excluded may appear
    excluded = set(MIMIC_JOINTS) | {DOOR_JOINT}
    excluded |= {j for j in ACTUATED_JOINTS if j.startswith(("left_", "head_"))}
    excluded |= {j for j in ACTUATED_JOINTS if "hip" in j or "knee" in j or "ankle" in j}
    assert not (set(ACTION_JOINTS) & excluded)

    # bounds come from the model's own control ranges, not from a declaration here
    model = env.unwrapped.mujoco.mjModel
    from simple.robots.h2_inspire import H2Inspire

    for index, name in enumerate(ACTION_JOINTS):
        low, high = model.actuator_ctrlrange[model.actuator(H2Inspire.actuator_name(name)).id]
        assert space.low[index] == pytest.approx(low, abs=1e-5)
        assert space.high[index] == pytest.approx(high, abs=1e-5)
    env.close()


def test_state_space_shape_and_exact_ordering():
    env = _make()
    space = env.unwrapped.observation_space["state"]
    assert space.shape == (44,)
    assert len(STATE_JOINTS) == 44
    assert STATE_JOINTS[:43] == tuple(ACTUATED_JOINTS)
    assert STATE_JOINTS[43] == DOOR_JOINT
    assert not (set(STATE_JOINTS) & set(MIMIC_JOINTS))
    env.close()


def test_recorded_state_omits_the_door_without_changing_live_state():
    env = _make()
    task = env.unwrapped.task
    indices = task.recording_observation_indices["state"]
    assert indices == tuple(range(len(ACTUATED_JOINTS)))
    assert tuple(STATE_JOINTS[index] for index in indices) == tuple(ACTUATED_JOINTS)
    assert DOOR_JOINT not in {STATE_JOINTS[index] for index in indices}
    assert task.observation_space["state"].shape == (44,)
    env.close()


def test_camera_observation_keys_and_shapes():
    """Two streams: the body-mounted head camera and the world-mounted debug view."""
    from simple.tasks.h2_open_cnc_door import CAMERA_ORDER

    env = _make()
    space = env.unwrapped.observation_space
    assert set(space.spaces) == {"state", *CAMERA_ORDER}
    for name in CAMERA_ORDER:
        assert space[name].shape == (360, 640, 3)
        assert space[name].dtype == np.uint8
    obs, _ = env.reset(seed=0)
    assert set(obs) == {"state", *CAMERA_ORDER}
    for name in CAMERA_ORDER:
        assert obs[name].shape == (360, 640, 3)
    assert obs["state"].shape == (44,)
    env.close()


def test_dr_level_zero_holds_no_randomizers():
    env = _make()
    task = env.unwrapped.task
    assert task.dr.level == 0
    assert task.dr.randomizers == {}
    env.close()


def test_phase_audit_marks_pass_failure_and_unreached_phases():
    """Phase diagnostics report transitions without changing controller decisions."""
    env = _make()
    env.reset(seed=0)
    controller = env.unwrapped.controller

    assert controller.phase_audit["INITIALIZE"]["status"] == "RUNNING"
    controller._enter(DoorPhase.APPROACH)
    assert controller.phase_audit["INITIALIZE"]["status"] == "PASS"
    assert controller.phase_audit["APPROACH"]["status"] == "RUNNING"

    controller.failure_reason = "diagnostic test failure"
    controller._enter(DoorPhase.FAILED, detail=controller.failure_reason)
    assert controller.phase_audit["APPROACH"] == {
        "status": "FAIL", "detail": "diagnostic test failure"
    }
    assert controller.phase_audit["GRASP"]["status"] == "NOT RUN"
    env.close()


# ---------------------------------------------------------------------------------------
# Episode behaviour
# ---------------------------------------------------------------------------------------


def test_episode_terminates_after_return_home_with_door_open(episode):
    assert episode["terminated"] is True
    assert episode["truncated"] is False
    assert episode["info"]["phase"] == DoorPhase.COMPLETE.name
    assert episode["info"]["cleanup_success"] is True
    assert episode["info"]["episode_complete"] is True
    assert episode["info"]["door_position"] >= episode["task"].config.success_threshold
    assert episode["info"]["success"] is True
    assert episode["trace"][-1]["reward"] == pytest.approx(1.0)
    # and the reward is zero until the door is actually open
    assert episode["trace"][0]["reward"] == pytest.approx(0.0)


def test_gym_success_ignores_diagnostic_quality(episode):
    """Door travel alone decides success; incomplete diagnostics cannot veto it."""
    task = episode["task"]
    threshold = task.config.success_threshold
    deliberately_bad_diagnostics = {
        "phase": "FAILED",
        "door_position": threshold,
        "door_open_success": False,
        "episode_complete": False,
        "cleanup_success": False,
        "solver_success": False,
        "grasp_contacts": 0,
        "tracking_error": float("inf"),
        "demo": {"valid": False, "reasons": ["diagnostic failure"]},
    }
    assert task.check_success(deliberately_bad_diagnostics)
    assert task.compute_reward(deliberately_bad_diagnostics) == pytest.approx(1.0)

    deliberately_good_diagnostics = {
        **deliberately_bad_diagnostics,
        "phase": "COMPLETE",
        "door_position": np.nextafter(threshold, -np.inf),
        "door_open_success": True,
        "episode_complete": True,
        "cleanup_success": True,
        "solver_success": True,
        "grasp_contacts": 10,
        "tracking_error": 0.0,
        "demo": {"valid": True, "reasons": []},
    }
    assert not task.check_success(deliberately_good_diagnostics)
    assert task.compute_reward(deliberately_good_diagnostics) == pytest.approx(0.0)


def test_door_target_does_not_end_episode_before_cleanup():
    """The physical goal is evaluated by Gym only after the controller reaches COMPLETE."""
    env = _make()
    env.reset(seed=0)
    inner = env.unwrapped
    threshold = inner.task.config.success_threshold

    class IncompleteController:
        done = False
        episode_complete = False

        def substep(self):
            pass

        def state(self):
            return np.zeros(44, dtype=np.float32)

        def info(self):
            return {"door_position": threshold, "phase": "RETURN_HOME"}

    inner.controller = IncompleteController()
    _, reward, terminated, truncated, info = env.step(None)
    assert reward == pytest.approx(0.0)
    assert terminated is False
    assert truncated is False
    assert info["success"] is False

    inner.controller.episode_complete = True
    inner.controller.done = True
    _, reward, terminated, truncated, info = env.step(None)
    assert reward == pytest.approx(1.0)
    assert terminated is True
    assert truncated is False
    assert info["success"] is True
    env.close()


def test_episode_fits_inside_the_step_budget(episode):
    budget = episode["task"].metadata["max_episode_steps"]
    assert episode["steps"] < budget, "a valid nominal episode was cut short"
    assert budget >= 1500, "the task's declared floor must survive a smaller caller default"


def test_recorded_action_and_state_shapes(episode):
    actions = np.stack([entry["action"] for entry in episode["trace"]])
    states = np.stack([entry["state"] for entry in episode["trace"]])
    assert actions.shape == (episode["steps"], 16)
    assert states.shape == (episode["steps"], 44)
    assert np.isfinite(actions).all() and np.isfinite(states).all()


def test_state_last_entry_is_the_door(episode):
    for entry in episode["trace"]:
        assert entry["state"][43] == pytest.approx(entry["door"], abs=1e-5)


def test_info_schema(episode):
    assert set(episode["info"]) >= {
        "phase", "door_position", "door_target", "door_reference", "solver_success",
        "solver_message", "grasp_contacts", "tracking_error", "success", "failure_reason",
    }


# ---------------------------------------------------------------------------------------
# The physical invariants, asserted through the environment
# ---------------------------------------------------------------------------------------


def test_door_actuator_is_neutralized_for_the_whole_episode(episode):
    assert np.all(episode["door_actuator_gain"] == 0.0)
    assert np.all(episode["door_actuator_bias"] == 0.0)


def test_door_control_is_never_commanded(episode):
    assert all(entry["door_ctrl"] == 0.0 for entry in episode["trace"])


def test_no_external_force_is_injected_into_the_door(episode):
    """Gravity compensation touches the arm's DoFs only, never the door's."""
    assert all(entry["door_qfrc_applied"] == 0.0 for entry in episode["trace"])


def test_door_qpos_is_only_pinned_before_the_opening(episode):
    """Held shut through approach and grasp, then never written again."""
    opening = [e for e in episode["trace"] if e["phase"] in ("EXECUTE_OPENING", "HOLD", "SUCCESS")]
    before = [e for e in episode["trace"] if e["phase"] in ("APPROACH", "GRASP", "INITIALIZE")]
    assert before and opening
    # The pin is written before each physics step, so a sample taken after one still shows
    # a single step of integration under the closing hand -- micrometres, and it does not
    # accumulate. What matters is that the door is held, not that it is bit-frozen.
    residual = max(abs(e["door"]) for e in before)
    assert residual < 1e-5, f"the door moved {residual:.3e} m before the opening"
    assert abs(before[-1]["door"] - before[0]["door"]) < 1e-5, "the pin let the door drift"
    # afterwards it is free: it accelerates and decelerates on its own
    speeds = np.asarray([e["door_vel"] for e in opening])
    assert np.any(speeds > 1e-3) and np.any(np.abs(np.diff(speeds)) > 1e-4)


def test_door_motion_is_contact_driven(episode):
    """Every sample where the door moves has the hand on it -- through cleanup too.

    This now spans the release as well, where the withdrawing palm drags the passive door
    back before the fingers clear it. That motion is still contact-driven, which is exactly
    what this asserts; the door is never commanded.
    """
    moving = [e for e in episode["trace"] if abs(e["door_vel"]) > 1e-3]
    assert len(moving) > 100
    assert all(e["contacts"] >= 1 for e in moving), "the door moved with no hand contact"
    # and it really opened, judged on the latched peak rather than where it settled
    controller = episode["controller"]
    assert controller.door_open_success
    assert controller.door_position_peak >= episode["task"].config.success_threshold


def test_mimic_joints_are_absent_from_the_action_but_move_in_the_state(episode):
    controller = episode["controller"]
    assert not (set(ACTION_JOINTS) & set(MIMIC_JOINTS))
    # they are excluded from the recorded state too, but MuJoCo still drives them
    assert not (set(STATE_JOINTS) & set(MIMIC_JOINTS))
    data = controller.data
    thumb_2 = float(data.joint("right_thumb_2_joint").qpos[0])
    assert float(data.joint("right_thumb_3_joint").qpos[0]) == pytest.approx(
        0.8024 * thumb_2, abs=1e-2
    )


# ---------------------------------------------------------------------------------------
# The physical candidate probe
# ---------------------------------------------------------------------------------------


def test_probe_never_touches_the_live_state():
    """The probe is a physical experiment in scratch state, not on the episode."""
    import simple.tasks.h2_open_cnc_door as door

    env = _make(dr_level=1)
    env.reset(seed=5)
    controller = env.unwrapped.controller
    data = controller.data

    before = {
        "qpos": data.qpos.copy(), "qvel": data.qvel.copy(), "ctrl": data.ctrl.copy(),
        "act": data.act.copy(), "qfrc_applied": data.qfrc_applied.copy(),
        "time": float(data.time),
    }
    trajectory, chain, _ = controller.plan_approach()
    controller.probe_candidate(
        chain, horizon=door.PROBE_HORIZON, approach_plan=trajectory
    )

    assert np.array_equal(data.qpos, before["qpos"]), "the probe moved the robot"
    assert np.array_equal(data.qvel, before["qvel"])
    assert np.array_equal(data.ctrl, before["ctrl"]), "the probe left commands behind"
    assert np.array_equal(data.act, before["act"])
    assert np.array_equal(data.qfrc_applied, before["qfrc_applied"])
    assert float(data.time) == before["time"], "the probe advanced the episode clock"
    env.close()


def test_probe_does_not_cheat():
    """No welds, no repositioning, no disabled contacts, no directly-set mimic joints."""
    import simple.tasks.h2_open_cnc_door as door

    env = _make(dr_level=1)
    env.reset(seed=5)
    controller = env.unwrapped.controller
    model = controller.model

    equality_before = model.eq_active0.copy()
    contype = model.geom_contype.copy()
    conaffinity = model.geom_conaffinity.copy()
    gain = model.actuator_gainprm.copy()
    friction = model.geom_friction.copy()
    handle_pos = model.site_pos[controller._handle_site_id].copy()

    trajectory, chain, _ = controller.plan_approach()
    controller.probe_candidate(
        chain, horizon=door.PROBE_HORIZON, approach_plan=trajectory
    )

    # the model the probe shares with the episode is untouched: same constraints, same
    # collision masks, same gains, same friction, same handle
    assert np.array_equal(model.eq_active0, equality_before), "mimic constraints changed"
    assert np.array_equal(model.geom_contype, contype), "contacts were disabled"
    assert np.array_equal(model.geom_conaffinity, conaffinity)
    assert np.array_equal(model.actuator_gainprm, gain), "actuator gains changed"
    assert np.array_equal(model.geom_friction, friction), "friction changed"
    assert np.array_equal(model.site_pos[controller._handle_site_id], handle_pos)
    assert model.neq == 12, "the mimic constraints must still be there"
    env.close()


def test_probe_reports_the_measurements_the_gate_uses():
    import simple.tasks.h2_open_cnc_door as door

    env = _make(dr_level=1)
    env.reset(seed=0)
    controller = env.unwrapped.controller
    trajectory, chain, _ = controller.plan_approach()
    report = controller.probe_candidate(
        chain, horizon=door.PROBE_HORIZON, approach_plan=trajectory
    )
    assert set(report) >= {
        "contacts", "digits", "links", "penetration", "palm", "persistence",
        "digits_persistent", "door_creep", "machine_contact", "finger_speed", "thumb",
        "samples",
    }
    # the door is pinned throughout, so a probe must not move it
    assert abs(report["door_creep"]) <= door.PROBE_MAX_DOOR_CREEP
    viable, reasons = door.probe_viability(report)
    assert isinstance(viable, bool) and isinstance(reasons, list)
    env.close()


def test_motiongen_endpoint_is_screened_and_probed():
    env = _make(dr_level=1)
    env.reset(seed=3)
    controller = env.unwrapped.controller
    controller.solve_pregrasp()
    report = controller.pregrasp_report
    assert report["candidates"] == report["screened"] == report["probed"] == 1
    assert report["viable"] >= 1
    assert report["motion_gen"]["reachability"] == "motion_gen_cartesian_ik"
    assert report["probe_horizon"] > 0.0 and report["probe_seconds"] > 0.0
    env.close()


# ---------------------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------------------


def test_reset_seed_is_reproducible_with_motiongen():
    """The same Cartesian query and fixed MotionGen seed reproduce the endpoint."""
    results = []
    for _ in range(2):
        env = _make()
        env.reset(seed=0)
        controller = env.unwrapped.controller
        controller.substep()  # MotionGen owns Cartesian IK and trajectory optimization
        results.append(controller._approach_goal.copy())
        env.close()
    assert np.abs(results[0] - results[1]).max() < 1e-4


def test_task_geometry_is_exactly_reproducible_from_the_seed():
    """Everything the seed *does* uniquely determine, solver state aside."""
    samples, placements = [], []
    for _ in range(2):
        env = _make(dr_level=1)
        env.reset(seed=5)
        task = env.unwrapped.task
        samples.append(task.dr_sample.to_dict())
        placements.append(np.asarray(task.robot_world_position))
        env.close()
    assert samples[0] == samples[1], "the DR sample must be a pure function of the seed"
    assert np.allclose(placements[0], placements[1])


def test_different_seeds_sample_different_tasks():
    seen = []
    for seed in (0, 1, 2, 3):
        env = _make(dr_level=1)
        env.reset(seed=seed)
        seen.append(env.unwrapped.task.dr_sample.to_dict())
        env.close()
    for key in ("longitudinal", "lateral", "yaw", "grasp_height", "standoff"):
        values = {round(sample[key], 9) for sample in seen}
        assert len(values) == len(seen), f"{key} repeated across seeds: {values}"
    assert {sample["door_frictionloss"] for sample in seen} == {1.0}
    assert {sample["light_randomized"] for sample in seen} == {False}


def test_dr_levels_are_cumulative_and_isolate_physics_from_lighting():
    samples = {}
    layouts = {}
    for level in (0, 1, 2, 3):
        env = _make(dr_level=level)
        env.reset(seed=7)
        task = env.unwrapped.task
        samples[level] = task.dr_sample.to_dict()
        layouts[level] = [
            (light.light_intensity, light.light_direction, light.light_color)
            for light in task.layout.lights
        ]
        env.close()

    geometry = ("longitudinal", "lateral", "yaw", "grasp_height", "standoff")
    assert all(samples[0][name] != samples[1][name] for name in geometry)
    assert all(samples[1][name] == samples[2][name] == samples[3][name] for name in geometry)
    assert samples[0]["door_frictionloss"] == samples[1]["door_frictionloss"] == 1.0
    assert samples[2]["door_frictionloss"] == samples[3]["door_frictionloss"] != 1.0
    assert not samples[2]["light_randomized"] and samples[3]["light_randomized"]
    assert layouts[0] == layouts[1] == layouts[2]
    assert layouts[3] != layouts[2]


def test_level_zero_scene_does_not_vary_with_the_episode_seed():
    """At dr_level 0 there is nothing to randomize, so every seed is the nominal task."""
    poses = []
    for seed in (0, 1, 7):
        env = _make()
        env.reset(seed=seed)
        controller = env.unwrapped.controller
        assert controller.ik_seed == 1531, "level 0 must keep the nominal IK seed"
        poses.append(np.asarray(env.unwrapped.task.robot_world_position))
        env.close()
    assert np.allclose(poses[0], poses[1]) and np.allclose(poses[0], poses[2])
