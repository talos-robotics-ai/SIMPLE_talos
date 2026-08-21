"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

CasADi trajectory optimization for the grasp-constrained MC70 opening.

The problem: the right palm has already closed on the MC70's handle, and the handle is
about to travel along a straight line as the door slides. Find the joint path that keeps
the palm exactly on that line while staying inside the joint limits, keeping the torso
near upright, and not folding the arm into the torso.

Every numerical value in this module is carried over unchanged from the reference
implementation this was ported from; the values were tuned against executed runs on the
plant, not derived, so changing one silently would invalidate that evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np

from simple.planning.casadi_collision import (
    add_self_collision_constraints,
    default_sphere_config_path,
    load_collision_spheres,
)
from simple.planning.casadi_kinematics import OpeningKinematics

#: Right-hand closure the trajectories are collision-checked at, as a fraction of the
#: full Inspire range. One definition on purpose, shared by the planner and the runtime,
#: so a plan is never validated against a hand shape the robot does not adopt.
#:
#: 0.50 rather than a harder squeeze because the load is tiny and the grip is not. The door
#: resists with its frictionloss alone -- measured, the steady pull draws 1.007 N along the
#: slide against a nominal 1.0 N -- while the fingers have a friction coefficient of 3.0, so
#: 0.50 still leaves a tangential capacity of roughly 58 N, about 58x what the pull needs.
#: What the extra squeeze *did* buy was a preload: closing at 0.90 against the pinned door
#: stores 9-13 N on the slide axis, and releasing the pin fires it into a 30 kg leaf. The
#: strength sweep at the chosen grasp pose, measuring the door's spontaneous displacement
#: when the pin is released with the arm and fingers held still:
#:
#:     0.90 -> 81.1 mm      0.70 -> 32.9 mm      0.50 -> 0.02 mm
#:
#: Five digits and 0.001 m/s of slip are retained at 0.50; below it the grasp starts
#: shedding digits (0.35 -> 4, 0.25 -> 2).
GRASP_STRENGTH = 0.50

#: The handle bar is vertical, so the closed fingers can pivot around it like a hinge and
#: rotation about this axis is nearly free for the grasp, while the two perpendicular
#: components pry the grip open. Expressed in the pelvis frame, which is exact as long as
#: the pelvis stays upright -- it is welded upright here, so it does.
HANDLE_BAR_AXIS_PELVIS = np.asarray((0.0, 0.0, 1.0))

#: The skew-symmetric orientation residual vanishes again at 180 degrees, so large tool
#: rotations are excluded with a hard bound rather than a cost.
MAX_TOTAL_TOOL_ROTATION = 1.57

#: In the Inspire palm frame the +Y axis follows the extended fingers, so the retreat that
#: frees the handle travels along the tool frame's -Y column.
RETREAT_TOOL_AXIS_COLUMN = 1

#: The validated opening request. Every accepted reference run used these.
OPENING_DISTANCE = 0.70
#: How much further than the requested travel the palm path is planned for, to absorb the
#: arm's steady-state tracking lag under the door's friction load.
OPENING_OVERTRAVEL = 0.05
OPENING_DURATION = 25.0
OPENING_NODES = 39
OPENING_MAX_JOINT_STEP = 0.12


@dataclass(frozen=True)
class OpeningPlan:
    """A commanded joint trajectory paired with the door travel it should produce.

    ``door_positions`` is what makes this an *opening* plan: the door displacement
    expected at each waypoint. It is a **reference**, not a command -- the door is passive
    and is moved by the grasped hand (see the task's execution notes).
    """

    times: np.ndarray
    joint_names: Tuple[str, ...]
    joint_positions: np.ndarray
    door_positions: np.ndarray
    maximum_position_error: float
    maximum_orientation_error: float

    def interpolate(self, time: float) -> np.ndarray:
        """Joint command at ``time``, linearly between waypoints and clamped at the ends."""
        clamped = float(np.clip(time, self.times[0], self.times[-1]))
        return np.asarray(
            [
                np.interp(clamped, self.times, self.joint_positions[:, column])
                for column in range(self.joint_positions.shape[1])
            ],
            dtype=float,
        )

    def door_reference(self, time: float) -> float:
        """Expected door displacement at ``time``."""
        clamped = float(np.clip(time, self.times[0], self.times[-1]))
        return float(np.interp(clamped, self.times, self.door_positions))

    @property
    def duration(self) -> float:
        return float(self.times[-1])


def _skew_vector(relative):
    """Axis times ``2 sin(angle)`` of a relative rotation, in the base frame."""
    import casadi as ca

    return ca.vertcat(
        relative[2, 1] - relative[1, 2],
        relative[0, 2] - relative[2, 0],
        relative[1, 0] - relative[0, 1],
    )


def _validated_joint_vector(kinematics: OpeningKinematics, values, label: str) -> np.ndarray:
    """Check a per-joint vector and return it aligned with the chain. ``None`` means zeros."""
    if values is None:
        return np.zeros(len(kinematics.joint_names), dtype=float)
    vector = np.asarray(values, dtype=float)
    if vector.shape != (len(kinematics.joint_names),):
        raise ValueError(f"{label} must have one value per chain joint, "
                         f"aligned with {kinematics.joint_names}")
    if not np.all(np.isfinite(vector)) or np.any(vector < 0.0):
        raise ValueError(f"{label} must be finite and non-negative")
    return vector


def _validate_start(kinematics: OpeningKinematics, initial_position: np.ndarray,
                    initial_bound_tolerance=None) -> np.ndarray:
    """Check the start configuration is inside the task joint box, and return it.

    Node 0 is an observed initial condition, not a decision, so it is held to the raw task
    bounds; the safety margin is an interior band the optimizer must plan within from node
    1 onward. Requiring the measurement to already sit inside the margin would reject
    states the robot legitimately holds -- the compliant waist settles a few degrees off
    zero while the arm holds the handle.

    A start outside the raw box is a genuine error: the node-0 equality and the node-0
    bound would contradict and the solver could only report an infeasible problem. Name
    the offending joints instead.
    """
    initial_position = np.asarray(initial_position, dtype=float)
    if initial_position.shape != (len(kinematics.joint_names),):
        raise ValueError("Initial configuration has the wrong shape")

    # ``initial_bound_tolerance`` widens node 0 alone, by the amount the *simulator* can
    # legitimately hold a joint outside its nominal range. MuJoCo's joint limit is a soft
    # constraint with a documented width, so a joint driven into its limit under load
    # settles a little beyond it -- the opening leaves right_wrist_yaw_joint tens of
    # microradians past its bound, a state the robot is physically in. Rejecting that would
    # mean refusing to plan from where the robot actually is. It is never clamped or
    # snapped; zero keeps the strict behaviour.
    tolerance = _validated_joint_vector(kinematics, initial_bound_tolerance,
                                        "initial_bound_tolerance")
    outside = [
        f"{name}: start={value:+.6f} rad, task bounds [{low:+.6f}, {high:+.6f}]"
        + (f" +- {allowed:.1e} measured tolerance" if allowed else "")
        + f" (outside by {max(low - value, value - high):+.6f} rad)"
        for name, value, low, high, allowed in zip(
            kinematics.joint_names, initial_position, kinematics.lower, kinematics.upper,
            tolerance,
        )
        if value < low - allowed or value > high + allowed
    ]
    if outside:
        raise ValueError(
            "Opening start configuration lies outside the robot's task joint bounds, so "
            "the first node cannot satisfy both its start equality and the joint "
            "limits:\n  " + "\n  ".join(outside)
        )
    return initial_position


def _node_bounds(
    kinematics: OpeningKinematics, node_index: int, joint_limit_margin: float,
    handoff_clip: float = 0.0, initial_bound_tolerance=None, handoff_extra_margin=None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Bounds for one node: raw (plus any measured tolerance) at the start, tightened after.

    ``handoff_clip`` moves the *operative* limit inward before the safety margin, so a plan
    whose end state is handed to another planner lands inside that planner's admissible
    range. It is zero for the opening, which is executed rather than handed on.

    ``handoff_extra_margin`` tightens individual joints further, on nodes 1 onward only,
    because the handoff problem is not uniform: the plant does not reach the commanded
    endpoint exactly and only a joint ending near a limit cares. A scalar clip large enough
    to cover one such joint would be paid by every joint, and the +-5 degree waist tilts
    invert their box long before the wrist has what it needs.
    """
    if node_index == 0:
        tolerance = _validated_joint_vector(kinematics, initial_bound_tolerance,
                                            "initial_bound_tolerance")
        return kinematics.lower - tolerance, kinematics.upper + tolerance
    extra = _validated_joint_vector(kinematics, handoff_extra_margin, "handoff_extra_margin")
    lower = kinematics.lower + handoff_clip + joint_limit_margin + extra
    upper = kinematics.upper - handoff_clip - joint_limit_margin - extra
    if np.any(lower > upper):
        inverted = [
            name
            for name, low, high in zip(kinematics.joint_names, lower, upper)
            if low > high
        ]
        raise ValueError(
            f"Joint-limit margin {joint_limit_margin} inverts the box for: {inverted}"
        )
    return lower, upper


def _solve_cartesian_line(
    kinematics: OpeningKinematics,
    initial_position: np.ndarray,
    *,
    axis: np.ndarray,
    travel: np.ndarray,
    max_joint_step: float,
    joint_limit_margin: float,
    waist_yaw_weight: float,
    waist_roll_weight: float,
    waist_pitch_weight: float,
    shoulder_motion_weight: float,
    orientation_weight: float,
    free_axis_weight: float,
    free_axis_pelvis: np.ndarray | None,
    collision_aware: bool,
    self_collision_margin: float,
    sphere_config_path: str | Path | None,
    handoff_clip: float = 0.0,
    initial_bound_tolerance=None,
    handoff_extra_margin=None,
) -> Tuple[np.ndarray, float, float]:
    """Optimize a path whose tool frame slides along ``axis`` by ``travel``.

    The tool *position* follows the handle exactly, as a hard equality at every node
    after the first. The *orientation* implied by ``initial_position`` is kept through
    soft quadratic costs instead, so the optimizer may trade palm rotation against
    unnatural wrist articulation. The rotation component about ``free_axis_pelvis`` -- the
    handle bar, which the closed fingers can pivot around -- is penalized by the smaller
    ``free_axis_weight``, while the two grip-prying components keep ``orientation_weight``.
    """
    import casadi as ca

    initial_fk = kinematics.forward(q=initial_position)
    initial_tool_position = np.asarray(initial_fk["position"]).reshape(3)
    initial_tool_rotation = np.asarray(initial_fk["rotation"])
    reference_rotation = ca.DM(initial_tool_rotation)

    opti = ca.Opti()
    q = opti.variable(len(kinematics.joint_names), len(travel))
    spheres_by_link = (
        load_collision_spheres(sphere_config_path) if collision_aware else None
    )
    opti.subject_to(q[:, 0] == ca.DM(initial_position))

    free_axis_tool: np.ndarray | None = None
    if free_axis_pelvis is not None:
        free_axis_tool = initial_tool_rotation.T @ np.asarray(free_axis_pelvis, dtype=float)
        free_axis_tool = free_axis_tool / np.linalg.norm(free_axis_tool)

    orientation_cost = ca.MX(0.0)
    free_axis_cost = ca.MX(0.0)
    for index, offset in enumerate(travel):
        state = kinematics.forward(q=q[:, index])
        target_position = initial_tool_position + offset * axis
        if index > 0:
            # At index zero the pose is already implied by the full joint-state equality
            # and would overconstrain the problem.
            opti.subject_to(state["position"] == ca.DM(target_position))
            relative = reference_rotation.T @ state["rotation"]
            residual = _skew_vector(relative)
            # trace = 1 + 2 cos(angle); keep the total rotation away from the 180-degree
            # blind spot of the skew residual.
            opti.subject_to(ca.trace(relative) >= 1.0 + 2.0 * np.cos(MAX_TOTAL_TOOL_ROTATION))
            if free_axis_tool is None:
                orientation_cost = orientation_cost + ca.sumsqr(residual)
            else:
                parallel = ca.dot(ca.DM(free_axis_tool), residual)
                orientation_cost = orientation_cost + ca.sumsqr(residual) - parallel**2
                free_axis_cost = free_axis_cost + parallel**2

        lower, upper = _node_bounds(kinematics, index, joint_limit_margin, handoff_clip,
                                    initial_bound_tolerance, handoff_extra_margin)
        opti.subject_to(opti.bounded(ca.DM(lower), q[:, index], ca.DM(upper)))

        if spheres_by_link is not None:
            add_self_collision_constraints(
                opti, q[:, index], kinematics, spheres_by_link, margin=self_collision_margin
            )

    delta = q[:, 1:] - q[:, :-1]
    opti.subject_to(opti.bounded(-max_joint_step, delta, max_joint_step))
    acceleration = delta[:, 1:] - delta[:, :-1]

    waist_yaw_index = kinematics.joint_names.index("waist_yaw_joint")
    waist_roll_index = kinematics.joint_names.index("waist_roll_joint")
    waist_pitch_index = kinematics.joint_names.index("waist_pitch_joint")
    motion_weights = np.ones(len(kinematics.joint_names), dtype=float)
    for joint_name in (
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
    ):
        motion_weights[kinematics.joint_names.index(joint_name)] = shoulder_motion_weight
    weighted_delta = ca.diag(ca.DM(np.sqrt(motion_weights))) @ delta
    weighted_acceleration = ca.diag(ca.DM(np.sqrt(motion_weights))) @ acceleration

    opti.minimize(
        ca.sumsqr(weighted_delta)
        + 0.1 * ca.sumsqr(weighted_acceleration)
        + waist_yaw_weight * ca.sumsqr(q[waist_yaw_index, :])
        + waist_roll_weight * ca.sumsqr(q[waist_roll_index, :])
        + waist_pitch_weight * ca.sumsqr(q[waist_pitch_index, :])
        + orientation_weight * orientation_cost
        + free_axis_weight * free_axis_cost
    )
    opti.set_initial(q, np.tile(initial_position[:, None], (1, len(travel))))
    opti.solver(
        "ipopt",
        {"expand": True, "print_time": False},
        {"max_iter": 1000, "tol": 1e-7, "print_level": 0, "sb": "yes"},
    )
    solution = opti.solve()
    joint_positions = np.asarray(solution.value(q), dtype=float).T

    maximum_position_error = 0.0
    maximum_orientation_error = 0.0
    for joint_position, offset in zip(joint_positions, travel):
        state = kinematics.forward(q=joint_position)
        position = np.asarray(state["position"]).reshape(3)
        rotation = np.asarray(state["rotation"])
        target = initial_tool_position + offset * axis
        maximum_position_error = max(
            maximum_position_error, float(np.linalg.norm(position - target))
        )
        cosine = np.clip((np.trace(initial_tool_rotation.T @ rotation) - 1.0) / 2.0, -1.0, 1.0)
        maximum_orientation_error = max(maximum_orientation_error, float(np.arccos(cosine)))

    return joint_positions, maximum_position_error, maximum_orientation_error


def plan_opening(
    kinematics: OpeningKinematics,
    initial_position: np.ndarray,
    *,
    opening_axis: Sequence[float],
    distance: float = OPENING_DISTANCE,
    duration: float = OPENING_DURATION,
    nodes: int = OPENING_NODES,
    max_joint_step: float = OPENING_MAX_JOINT_STEP,
    joint_limit_margin: float = 0.01,
    waist_yaw_weight: float = 0.1,
    waist_roll_weight: float = 5.0,
    waist_pitch_weight: float = 5.0,
    shoulder_motion_weight: float = 0.25,
    orientation_weight: float = 5.0,
    free_axis_weight: float = 0.1,
    free_axis_pelvis: np.ndarray | None = HANDLE_BAR_AXIS_PELVIS,
    collision_aware: bool = True,
    self_collision_margin: float = 0.04,
    sphere_config_path: str | Path | None = None,
) -> OpeningPlan:
    """Optimize an exact-pose path that follows the sliding handle.

    ``opening_axis`` is the door's travel direction **in the pelvis frame**; read it from
    the live scene rather than assuming a nominal placement.
    """
    if distance <= 0.0 or duration <= 0.0 or max_joint_step <= 0.0:
        raise ValueError("Line distance, duration, and joint step must be positive")
    if joint_limit_margin < 0.0:
        raise ValueError("Joint-limit margin cannot be negative")
    if min(waist_yaw_weight, waist_roll_weight, waist_pitch_weight) < 0.0:
        raise ValueError("Waist posture weights cannot be negative")
    if min(shoulder_motion_weight, orientation_weight, free_axis_weight) < 0.0:
        raise ValueError("Motion, orientation and free-axis weights cannot be negative")
    if self_collision_margin < 0.0:
        raise ValueError("Self-collision margin cannot be negative")
    if nodes < 3:
        raise ValueError("Cartesian-line optimization needs at least three nodes")

    initial_position = _validate_start(kinematics, initial_position)
    axis = np.asarray(opening_axis, dtype=float)
    norm = float(np.linalg.norm(axis))
    if norm == 0.0:
        raise ValueError("Degenerate opening axis")
    axis = axis / norm

    door_positions = np.linspace(0.0, distance, nodes)
    joint_positions, maximum_position_error, maximum_orientation_error = _solve_cartesian_line(
        kinematics,
        initial_position,
        axis=axis,
        travel=door_positions,
        max_joint_step=max_joint_step,
        joint_limit_margin=joint_limit_margin,
        waist_yaw_weight=waist_yaw_weight,
        waist_roll_weight=waist_roll_weight,
        waist_pitch_weight=waist_pitch_weight,
        shoulder_motion_weight=shoulder_motion_weight,
        orientation_weight=orientation_weight,
        free_axis_weight=free_axis_weight,
        free_axis_pelvis=free_axis_pelvis,
        collision_aware=collision_aware,
        self_collision_margin=self_collision_margin,
        sphere_config_path=sphere_config_path or default_sphere_config_path(),
    )
    return OpeningPlan(
        times=np.linspace(0.0, duration, nodes),
        joint_names=kinematics.joint_names,
        joint_positions=joint_positions,
        door_positions=door_positions,
        maximum_position_error=maximum_position_error,
        maximum_orientation_error=maximum_orientation_error,
    )


# ---------------------------------------------------------------------------------------
# Retreat: withdraw the released palm from the handle
# ---------------------------------------------------------------------------------------

#: Straight-line palm withdrawal that frees the released handle. Matches the pregrasp
#: standoff, so the palm retreats to the clearance it approached from.
#: How far the palm withdraws from the handle after the door is open.
#:
#: 0.16 m rather than 0.10: the hand has to end up clear of the bar, and 0.10 no longer does
#: it. Measured, sweeping the distance and asking whether the release ever completes --
#: 0.12, 0.13 and 0.14 all leave four or five fingertips resting on the door and time the
#: release out; 0.16 ends with zero contacts. The fingers reach about 90 mm past the palm,
#: so a withdrawal shorter than that plus the standoff cannot clear them.
RETREAT_DISTANCE = 0.16
RETREAT_DURATION = 2.0
RETREAT_NODES = 9

#: Per-joint interior room the retreat plans with, on top of the handoff clip and the
#: joint-limit margin. A **feed-forward tracking reserve, not a correctness gate**: the
#: commanded endpoint is not the configuration the plant reaches, and the opening leaves
#: ``right_wrist_yaw_joint`` pinned at its physical limit. Only the wrist gets it, because
#: only the wrist ends near a bound; buying the same room with the scalar clip would charge
#: every joint, and the +-5 degree waist tilts invert their box long before that.
RETREAT_HANDOFF_EXTRA_MARGIN: Dict[str, float] = {"right_wrist_yaw_joint": 0.040}

#: Node-0 tolerance, per joint: how far outside its nominal bound MuJoCo's *soft* joint
#: limit can legitimately hold a joint that is being driven into it under load. Measured on
#: the opening handoff, where the door load pushes the wrist tens of microradians past the
#: bound. Applied to the measured start only; every planned node still lands inside the
#: usual margin.
RETREAT_INITIAL_BOUND_TOLERANCE = 1e-3


@dataclass(frozen=True)
class RetreatPlan:
    """Straight-line palm withdrawal that frees the released handle."""

    times: np.ndarray
    joint_names: Tuple[str, ...]
    joint_positions: np.ndarray
    axis: np.ndarray
    travel: np.ndarray
    maximum_position_error: float
    maximum_orientation_error: float

    def interpolate(self, time: float) -> np.ndarray:
        clamped = float(np.clip(time, self.times[0], self.times[-1]))
        return np.asarray(
            [np.interp(clamped, self.times, self.joint_positions[:, column])
             for column in range(self.joint_positions.shape[1])],
            dtype=float,
        )

    @property
    def duration(self) -> float:
        return float(self.times[-1])


def retreat_axis(kinematics: OpeningKinematics, initial_position: np.ndarray) -> np.ndarray:
    """Unit direction that withdraws the palm, in the pelvis frame.

    Taken from the *measured* tool orientation rather than any nominal frame, so it follows
    the wrist wherever the opening actually left it. In the Inspire palm frame the +Y axis
    follows the extended fingers, so backing the palm out travels along the tool frame's
    -Y column -- which is what :data:`RETREAT_TOOL_AXIS_COLUMN` names.
    """
    initial_position = np.asarray(initial_position, dtype=float)
    if initial_position.shape != (len(kinematics.joint_names),):
        raise ValueError("Initial configuration has the wrong shape")
    rotation = np.asarray(kinematics.forward(q=initial_position)["rotation"], dtype=float)
    axis = -rotation[:, RETREAT_TOOL_AXIS_COLUMN]
    norm = float(np.linalg.norm(axis))
    if norm == 0.0:
        raise ValueError("Degenerate tool orientation at the retreat start")
    return axis / norm


def plan_retreat(
    kinematics: OpeningKinematics,
    initial_position: np.ndarray,
    *,
    distance: float = RETREAT_DISTANCE,
    duration: float = RETREAT_DURATION,
    nodes: int = RETREAT_NODES,
    max_joint_step: float = OPENING_MAX_JOINT_STEP,
    joint_limit_margin: float = 0.01,
    handoff_clip: float = 0.0,
    initial_bound_tolerance=None,
    handoff_extra_margin=None,
    waist_yaw_weight: float = 0.1,
    waist_roll_weight: float = 5.0,
    waist_pitch_weight: float = 5.0,
    shoulder_motion_weight: float = 0.25,
    orientation_weight: float = 5.0,
    free_axis_weight: float = 0.1,
    free_axis_pelvis: np.ndarray | None = HANDLE_BAR_AXIS_PELVIS,
    collision_aware: bool = True,
    self_collision_margin: float = 0.04,
    sphere_config_path: str | Path | None = None,
) -> RetreatPlan:
    """Withdraw the released palm straight back from the handle.

    Runs the **same Cartesian-line optimizer the opening uses**, so it inherits node-0
    equality on the measured start, the raw-bound/margin split, the joint-step limit and
    the self-collision constraints. The only difference is where the tool is asked to go:
    away along :func:`retreat_axis` instead of along the door's travel.

    ``initial_position`` is the measured post-release configuration, so nothing here
    assumes the nominal base placement or a closed door -- the geometry follows wherever
    the opening actually ended.
    """
    if distance <= 0.0 or duration <= 0.0:
        raise ValueError("Retreat distance and duration must be positive")
    initial_position = _validate_start(kinematics, initial_position, initial_bound_tolerance)
    axis = retreat_axis(kinematics, initial_position)
    travel = np.linspace(0.0, distance, nodes)
    joint_positions, position_error, orientation_error = _solve_cartesian_line(
        kinematics, initial_position, axis=axis, travel=travel,
        max_joint_step=max_joint_step, joint_limit_margin=joint_limit_margin,
        waist_yaw_weight=waist_yaw_weight, waist_roll_weight=waist_roll_weight,
        waist_pitch_weight=waist_pitch_weight, shoulder_motion_weight=shoulder_motion_weight,
        orientation_weight=orientation_weight, free_axis_weight=free_axis_weight,
        free_axis_pelvis=free_axis_pelvis, collision_aware=collision_aware,
        self_collision_margin=self_collision_margin,
        sphere_config_path=sphere_config_path or default_sphere_config_path(),
        handoff_clip=handoff_clip, initial_bound_tolerance=initial_bound_tolerance,
        handoff_extra_margin=handoff_extra_margin,
    )
    return RetreatPlan(
        times=np.linspace(0.0, duration, nodes),
        joint_names=kinematics.joint_names,
        joint_positions=joint_positions,
        axis=axis, travel=travel,
        maximum_position_error=position_error,
        maximum_orientation_error=orientation_error,
    )
