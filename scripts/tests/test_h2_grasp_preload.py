"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

Grasp mechanics for the H2 + MC70 door task: the axial preload the closure stores against
the pinned door, the gates that reject it, and the opening transient that used to follow.

The defect these pin down: closing the fingers on the handle while the door is held shut
stores force along the door's own sliding axis, and releasing the pin hands all of it to a
free 30 kg leaf. It never shows up as door motion during the grasp -- the pin guarantees
that -- so it has to be measured as a force.

    MUJOCO_GL=egl pytest scripts/tests/test_h2_grasp_preload.py -v
"""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("casadi")

from simple.assets.mc70 import DOOR_BODY, DOOR_JOINT  # noqa: E402
from simple.engines.mujoco import MujocoSimulator  # noqa: E402
from simple.planning.h2_door_opening import GRASP_STRENGTH  # noqa: E402
from simple.tasks import h2_open_cnc_door as door  # noqa: E402
from simple.tasks.h2_open_cnc_door import (  # noqa: E402
    AXIAL_PRELOAD_MARGIN, DEMO_MAX_DOOR_OVERSPEED, DoorPhase, DoorTaskConfig,
    H2DoorOpeningController, H2OpenCNCDoorTask, PROBE_HORIZON, PROBE_MIN_GRIP_MARGIN,
    grasp_cost, probe_viability,
)

MAX_SIM_SECONDS = 70.0

#: What the fingertip grasp this work replaced measured, in newtons on the slide axis.
LEGACY_AXIAL_PRELOAD = 13.35


def _run(task):
    sim = MujocoSimulator(task, headless=True)
    sim.update_layout()
    controller = H2DoorOpeningController(task, sim.mjModel, sim.mjData, verbose=False)
    joint = sim.mjModel.joint(DOOR_JOINT)
    qpos, dof = int(joint.qposadr[0]), int(joint.dofadr[0])
    trace, pre_release = [], None
    while float(sim.mjData.time) < MAX_SIM_SECONDS and not controller.done:
        controller.step()
        if controller.phase is DoorPhase.OPTIMIZE_OPENING and pre_release is None:
            pre_release = {
                "door": float(sim.mjData.qpos[qpos]) - controller._closed_door_position,
                "velocity": float(sim.mjData.qvel[dof]),
                **controller.grasp_wrench(sim.mjData),
            }
        if controller.phase is DoorPhase.EXECUTE_OPENING:
            trace.append((float(sim.mjData.time),
                          float(sim.mjData.qpos[qpos]) - controller._closed_door_position,
                          float(sim.mjData.qvel[dof])))
        mujoco.mj_step(sim.mjModel, sim.mjData)
    return task, sim, controller, np.asarray(trace), pre_release


@pytest.fixture(scope="module")
def executed():
    """One full nominal execution. Shared by every behavioural test here."""
    return _run(H2OpenCNCDoorTask())


@pytest.fixture(scope="module")
def scene():
    task = H2OpenCNCDoorTask()
    sim = MujocoSimulator(task, headless=True)
    sim.update_layout()
    return task, sim, H2DoorOpeningController(task, sim.mjModel, sim.mjData, verbose=False)


# ---------------------------------------------------------------------------------------
# A. The probe measures a force, not just contact counts
# ---------------------------------------------------------------------------------------


def test_probe_measures_the_axial_hand_to_door_force(scene):
    task, sim, controller = scene
    chain = controller.solve_pregrasp()
    report = controller.probe_candidate(chain, horizon=PROBE_HORIZON)

    for key in ("f_axial", "f_normal", "f_tangent", "axial_ratio",
                "distal_contacts", "proximal_contacts", "palm_contacts", "slip"):
        assert key in report, f"probe report is missing {key}"
        assert np.isfinite(report[key])

    # The bound travels with the measurement and is derived, not hard-coded.
    opening_force = controller.expected_opening_force()
    assert opening_force == pytest.approx(
        sim.mjModel.dof_frictionloss[controller._door_dof_address]
        + sim.mjModel.dof_damping[controller._door_dof_address] * 0.03, rel=1e-6)
    assert report["axial_limit"] == pytest.approx(AXIAL_PRELOAD_MARGIN * opening_force)
    assert report["grip_required"] == pytest.approx(PROBE_MIN_GRIP_MARGIN * opening_force)

    # A force is a force: the normal total must agree with summing the contacts by hand.
    total = 0.0
    force = np.zeros(6)
    for index in range(sim.mjData.ncon):
        contact = sim.mjData.contact[index]
        names = [mujoco.mj_id2name(sim.mjModel, mujoco.mjtObj.mjOBJ_BODY,
                                   int(sim.mjModel.geom_bodyid[geom]))
                 for geom in (contact.geom1, contact.geom2)]
        if any(n is None for n in names) or DOOR_BODY not in names:
            continue
        other = names[1] if names[0] == DOOR_BODY else names[0]
        if other.startswith(controller._finger_body_prefixes) or other in controller._palm_bodies:
            mujoco.mj_contactForce(sim.mjModel, sim.mjData, index, force)
            total += abs(float(force[0]))
    assert controller.grasp_wrench(sim.mjData)["f_normal"] == pytest.approx(total, rel=1e-9)


def test_distal_and_proximal_links_come_from_the_kinematic_tree(scene):
    _, _, controller = scene
    # Every Inspire finger leaf, and nothing else, is distal. Derived structurally, so a
    # different hand would classify correctly without touching this code.
    assert controller._distal_bodies == frozenset(
        {"right_thumb_4", "right_index_2", "right_middle_2", "right_ring_2", "right_little_2"})
    assert "right_index_1" in controller._proximal_bodies
    assert not (controller._distal_bodies & controller._proximal_bodies)


# ---------------------------------------------------------------------------------------
# B. The preloaded fingertip grasp is rejected
# ---------------------------------------------------------------------------------------


def test_the_gate_rejects_the_legacy_preloaded_grasp(scene):
    _, _, controller = scene
    limit = AXIAL_PRELOAD_MARGIN * controller.expected_opening_force()
    assert limit < LEGACY_AXIAL_PRELOAD, "the bound must exclude the grasp it was written for"

    base = {"machine_contact": "", "contacts": 9, "digits": ["index", "little", "middle",
                                                             "ring", "thumb"],
            "persistence": 1.0, "penetration": -0.0012, "palm": 0.085, "door_creep": 1e-9,
            "grip_capacity": 500.0, "grip_required": 10.0, "axial_limit": limit}

    viable, reasons = probe_viability({**base, "f_axial": LEGACY_AXIAL_PRELOAD})
    assert not viable
    assert any("axial preload" in reason for reason in reasons)

    # ... and passes the same grasp shape once the preload is gone.
    viable, reasons = probe_viability({**base, "f_axial": 0.33})
    assert viable, reasons


def test_a_hand_barely_touching_the_bar_is_rejected_too(scene):
    """The other side of the axial gate: no grip also means no preload."""
    _, _, controller = scene
    opening_force = controller.expected_opening_force()
    viable, reasons = probe_viability({
        "machine_contact": "", "contacts": 3, "digits": ["index", "middle", "ring"],
        "persistence": 1.0, "penetration": -1e-4, "palm": 0.10, "door_creep": 0.0,
        "f_axial": 0.01, "axial_limit": AXIAL_PRELOAD_MARGIN * opening_force,
        "grip_capacity": 1.0, "grip_required": PROBE_MIN_GRIP_MARGIN * opening_force,
    })
    assert not viable
    assert any("grip capacity" in reason for reason in reasons)


# ---------------------------------------------------------------------------------------
# C-D. The selected grasp is neutral, and stays put when the pin comes off
# ---------------------------------------------------------------------------------------


def test_selected_grasp_has_a_low_axial_preload(executed):
    _, _, controller, _, pre_release = executed
    limit = AXIAL_PRELOAD_MARGIN * controller.expected_opening_force()
    assert abs(pre_release["f_axial"]) < limit
    # An order of magnitude below the grasp this replaced, not merely inside the bound.
    assert abs(pre_release["f_axial"]) < 0.1 * LEGACY_AXIAL_PRELOAD
    assert controller.grasp_quality["accepted"], controller.grasp_quality["reasons"]
    assert abs(controller.grasp_quality["f_axial"]) < limit


def test_grasp_is_stable_when_the_door_is_released(executed):
    """Release the pin with the arm and fingers held exactly where the grasp left them.

    Nothing is zeroed and no force is cancelled: the question is whether the grasp is
    mechanically neutral on its own, so the only change is that the door stops being held.
    """
    task, sim, controller, _, _ = executed
    model = sim.mjModel
    joint = model.joint(DOOR_JOINT)
    qpos, dof = int(joint.qposadr[0]), int(joint.dofadr[0])

    fresh = H2OpenCNCDoorTask()
    other = MujocoSimulator(fresh, headless=True)
    other.update_layout()
    live = H2DoorOpeningController(fresh, other.mjModel, other.mjData, verbose=False)
    while live.phase is not DoorPhase.OPTIMIZE_OPENING:
        live.step()
        mujoco.mj_step(other.mjModel, other.mjData)
        assert float(other.mjData.time) < MAX_SIM_SECONDS

    size = mujoco.mj_stateSize(other.mjModel, mujoco.mjtState.mjSTATE_INTEGRATION)
    state = np.zeros(size)
    mujoco.mj_getState(other.mjModel, other.mjData, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    scratch = mujoco.MjData(other.mjModel)
    mujoco.mj_setState(other.mjModel, scratch, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    scratch.ctrl[:] = other.mjData.ctrl

    closed = live._closed_door_position
    peak_displacement = peak_velocity = 0.0
    for _ in range(int(2.0 / float(other.mjModel.opt.timestep))):
        mujoco.mj_forward(other.mjModel, scratch)
        scratch.qfrc_applied[live._baseline.dof_addresses] = \
            scratch.qfrc_bias[live._baseline.dof_addresses]
        mujoco.mj_step(other.mjModel, scratch)
        peak_displacement = max(peak_displacement,
                                abs(float(scratch.qpos[int(other.mjModel.joint(DOOR_JOINT).qposadr[0])]) - closed))
        peak_velocity = max(peak_velocity,
                            abs(float(scratch.qvel[int(other.mjModel.joint(DOOR_JOINT).dofadr[0])])))
    # The legacy grasp moved the door 131 mm at 0.138 m/s under exactly this test.
    assert peak_displacement < 5e-3, f"door ran {peak_displacement * 1e3:.1f} mm on release"
    assert peak_velocity < 0.01, f"door reached {peak_velocity:.4f} m/s on release"


# ---------------------------------------------------------------------------------------
# E-F. The task still works, and the opening is one continuous motion
# ---------------------------------------------------------------------------------------


def test_nominal_task_still_opens_the_door(executed):
    task, _, controller, _, _ = executed
    assert controller.phase is DoorPhase.COMPLETE, controller.failure_reason
    assert controller.door_open_success
    assert controller.door_position_peak >= task.config.success_threshold
    assert controller.cleanup_success
    assert task.check_success(controller.info())


def test_opening_does_not_overshoot_the_planned_rate(executed):
    task, _, controller, trace, _ = executed
    rate = (task.config.opening_distance + task.config.opening_overtravel) \
        / task.config.opening_duration
    velocity = trace[:, 2]
    assert velocity.max() < DEMO_MAX_DOOR_OVERSPEED * rate, (
        f"peak {velocity.max():.4f} m/s against a {rate:.4f} m/s plan")
    # No lunge, and no recoil behind it: the door never runs ahead of its own reference and
    # never travels backwards while it is being pulled open.
    start = trace[0, 0]
    reference = np.clip((trace[:, 0] - start) * rate, 0.0, None)
    assert (trace[:, 1] - reference).max() < 0.02
    assert velocity.min() > -1e-3, f"door reversed at {velocity.min():.4f} m/s"


def test_door_position_is_monotonic_through_the_pull(executed):
    _, _, _, trace, _ = executed
    assert np.all(np.diff(trace[:, 1]) > -1e-5)


# ---------------------------------------------------------------------------------------
# G. The demonstration gate catches overspeed
# ---------------------------------------------------------------------------------------


def test_demo_validity_flags_an_injected_overspeed(executed):
    _, _, controller, _, _ = executed
    healthy = controller.demo_validity()
    assert healthy["valid"], healthy["reasons"]
    assert healthy["door_overspeed"] < DEMO_MAX_DOOR_OVERSPEED

    original = controller._pull_samples
    try:
        # One sample from the legacy lunge, everything else untouched.
        controller._pull_samples = [dict(sample) for sample in original]
        controller._pull_samples[len(original) // 2]["door_velocity"] = 0.147
        spoiled = controller.demo_validity()
        assert not spoiled["valid"]
        assert any("overspeed" in reason for reason in spoiled["reasons"])
        assert spoiled["door_overspeed"] == pytest.approx(0.147 / 0.03, rel=1e-6)
    finally:
        controller._pull_samples = original
    assert controller.demo_validity()["valid"]


# ---------------------------------------------------------------------------------------
# H. Ranking is mechanical, not a contact count
# ---------------------------------------------------------------------------------------


def test_ranking_prefers_a_neutral_grasp_over_more_fingertips(scene):
    _, _, controller = scene
    opening_force = controller.expected_opening_force()
    base = {"palm": 0.09, "slip": 0.0, "proximal_contacts": 0, "palm_contacts": 0,
            "opposition_deg": 150.0}
    spread = {**base, "digits": ["index", "middle", "ring", "little", "thumb"],
              "contacts": 10, "f_axial": 8.0}
    wrapped = {**base, "digits": ["index", "middle", "thumb"], "contacts": 4, "f_axial": 0.3}
    assert grasp_cost(wrapped, 1.0, opening_force) < grasp_cost(spread, 1.0, opening_force), \
        "five preloaded fingertips must not out-rank three neutral digits"


def test_ranking_rewards_depth_opposition_and_stillness(scene):
    _, _, controller = scene
    force = controller.expected_opening_force()
    base = {"digits": ["index", "middle", "ring"], "contacts": 5, "f_axial": 0.3,
            "palm": 0.09, "slip": 0.0, "proximal_contacts": 0, "palm_contacts": 0,
            "opposition_deg": 150.0}
    assert grasp_cost({**base, "palm": 0.06}, 1.0, force) < grasp_cost(base, 1.0, force)
    assert grasp_cost({**base, "opposition_deg": 178.0}, 1.0, force) < grasp_cost(base, 1.0, force)
    assert grasp_cost({**base, "slip": 0.05}, 1.0, force) > grasp_cost(base, 1.0, force)
    assert grasp_cost({**base, "proximal_contacts": 2}, 1.0, force) < grasp_cost(base, 1.0, force)


def test_level_zero_actually_selects_between_candidates(executed):
    _, _, controller, _, _ = executed
    report = controller.pregrasp_report
    assert report["candidates"] >= 6, "level 0 must offer the probe a real choice"
    assert report["probed"] >= 2
    assert report["viable"] >= 1
    assert "cost" in report and len(report["costs"]) == report["viable"]
    # ``costs`` is rounded for the record; the winner is the cheapest of them.
    assert report["cost"] == pytest.approx(min(report["costs"]), abs=1e-4)


# ---------------------------------------------------------------------------------------
# I. The measurement is deterministic
# ---------------------------------------------------------------------------------------


def test_grasp_geometry_and_forces_are_deterministic(scene):
    _, sim, controller = scene
    first = controller.grasp_wrench(sim.mjData)
    second = controller.grasp_wrench(sim.mjData)
    for key, value in first.items():
        if isinstance(value, float) and np.isfinite(value):
            assert second[key] == pytest.approx(value, abs=1e-12)
    mujoco.mj_forward(sim.mjModel, sim.mjData)
    third = controller.grasp_wrench(sim.mjData)
    for key, value in first.items():
        if isinstance(value, float) and np.isfinite(value):
            assert third[key] == pytest.approx(value, rel=1e-9, abs=1e-9)


def test_pregrasp_pose_is_the_documented_geometry(scene):
    _, _, controller = scene
    position, rotation = controller._pregrasp_target_pose()
    handle_position, handle_rotation = controller.handle_pose_in_pelvis()
    offset = position - handle_position
    # Rolling about the bar keeps the palm at the same distance from it and on the same
    # height: only where it sits around the circumference changes.
    unrolled = door.PREGRASP_STANDOFF * handle_rotation[:, 0] \
        + door.PREGRASP_RIGHT_OFFSET * handle_rotation[:, 1]
    assert np.linalg.norm(offset) == pytest.approx(np.linalg.norm(unrolled), rel=1e-9)
    assert float(np.dot(offset, handle_rotation[:, 2])) == pytest.approx(0.0, abs=1e-12)
    angle = np.arccos(np.clip(np.dot(offset, unrolled)
                              / (np.linalg.norm(offset) * np.linalg.norm(unrolled)), -1, 1))
    assert angle == pytest.approx(abs(door.PREGRASP_BAR_ANGLE), abs=1e-9)
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-9)


def test_grasp_strength_leaves_a_wide_friction_margin(executed):
    _, _, controller, _, pre_release = executed
    from simple.tasks.h2_open_cnc_door import FINGER_FRICTION

    capacity = FINGER_FRICTION * pre_release["f_normal"]
    assert capacity > PROBE_MIN_GRIP_MARGIN * controller.expected_opening_force()
    assert GRASP_STRENGTH < 0.9, "the squeeze that stored the preload must not come back"


def test_grasp_does_not_slip_through_the_pull(executed):
    _, _, controller, _, _ = executed
    metrics = controller.execution_metrics()
    assert metrics["contact_fraction"] == 1.0
    assert metrics["contacts_min"] >= 3
    assert metrics["digits_min"] >= 2


# ---------------------------------------------------------------------------------------
# J-K. Randomization still selects, and rendering still never advances physics
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [1, 4])
def test_level_one_selection_still_functions(seed):
    """A randomized placement must still find a grasp, and it must clear the same bounds."""
    task = H2OpenCNCDoorTask(dr_level=1, seed=seed)
    task.reset(seed=seed)
    sim = MujocoSimulator(task, headless=True)
    sim.update_layout()
    controller = H2DoorOpeningController(task, sim.mjModel, sim.mjData, verbose=False)
    chain = controller.solve_pregrasp()

    assert chain.shape == (10,)
    report = controller.pregrasp_report
    assert report["viable"] >= 1
    probe = report["probe"]
    # The randomized door may be stiffer or slacker; the bound follows it rather than
    # being a fixed newton value, which is the point of expressing it as a multiple.
    assert abs(probe["f_axial"]) <= probe["axial_limit"]
    assert probe["grip_capacity"] >= probe["grip_required"]
    assert probe["axial_limit"] == pytest.approx(
        AXIAL_PRELOAD_MARGIN * controller.expected_opening_force())
    assert task.dr_sample.door_frictionloss != pytest.approx(1.0), "level 1 must randomize"


def test_rendering_never_advances_physics(executed):
    """MuJoCo stays the only physics authority when the visual twin is attached."""
    genesis = pytest.importorskip("genesis")
    from simple.engines.genesis import GenesisSimulator

    task, sim, controller, _, _ = executed
    twin = GenesisSimulator(task, headless=True, renderer="raster")
    twin.update_layout()
    twin.step(sim)
    twin.assert_no_physics_advanced()
    assert twin.scene.t == 0
    assert twin.scene.sim.cur_step_global == 0
    assert twin.scene.sim.cur_t == 0.0
