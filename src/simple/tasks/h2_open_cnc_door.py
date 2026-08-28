"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

H2 opens the MC70 CNC's sliding door.

    H2OpenCNCDoorTask          scene: H2Inspire + MC70Asset, cameras, placement
        -> H2DoorOpeningController   phase machine, control law, grasp
        -> plan_opening              CasADi/IPOPT trajectory optimization
        -> MuJoCo                    the only physics authority

**The door is passive.** The MC70's ``door_position`` actuator is removed when the scene
is built, so nothing commands ``door_slide``: the door moves only because the closed hand
drags it. Until the opening phase begins the door is pinned shut each step, so the arm can
press against it while acquiring the grasp without nudging it open. The optimizer's
``door_positions`` are a *reference* used to check progress, never a command.

The pelvis is welded to the scene, deliberately. There is no balance controller, and the
legs stay outside the action path exactly as ``H2Inspire`` defines them.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from enum import Enum, auto
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from gymnasium import spaces

from simple.assets.asset_manager import AssetManager
from simple.assets.mc70 import (
    DOOR_ACTUATOR, DOOR_BODY, DOOR_JOINT, HANDLE_COLLISION_MESHES, HANDLE_SITE,
    MC70Asset, STATIC_BODY,
)
from simple.core.action import ActionCmd
from simple.core.actor import Light
from simple.core.layout import Layout
from simple.core.task import Task
from simple.core.types import Pose
from simple.dr.manager import DRManager
from simple.planning.casadi_kinematics import OPENING_CHAIN
from simple.planning.h2_door_opening import (
    GRASP_STRENGTH, OPENING_DISTANCE, OPENING_DURATION, OPENING_NODES, OPENING_OVERTRAVEL,
)
from simple.robots.h2_inspire import (
    ACTUATED_JOINTS, CLOSED_HAND, H2Inspire, OPEN_HAND, pbr_visual_overrides,
)
from simple.sensors.config import CameraCfg
from simple.tasks.registry import TaskRegistry

# ---------------------------------------------------------------------------------------
# Scene placement
# ---------------------------------------------------------------------------------------

#: Where the pelvis is welded, in the MC70 asset's own (CAD) coordinates. Roughly one
#: metre in front of the centre of the closed door, facing it.
ROBOT_POSITION_IN_MACHINE = np.asarray((13.95, -26.63, 1.05))
#: Yaw of +90 degrees, which turns the pelvis to face the door.
ROBOT_QUATERNION = (0.70710678, 0.0, 0.0, 0.70710678)

#: Grasp offsets, held here as **task metadata** rather than baked into the handle site.
#: The site is the physical bar; these describe how this robot's palm meets it.
#:
#: ``PREGRASP_STANDOFF`` is how far in front of the handle the palm waits before closing,
#: and ``PREGRASP_RIGHT_OFFSET`` shifts it slightly so the fingers wrap the bar rather
#: than meeting it dead centre.
PREGRASP_STANDOFF = 0.10
PREGRASP_RIGHT_OFFSET = 0.03

#: The final grasp is a separate, contact-forming motion.  The palm does not advance
#: along one of its own axes: after the physical approach has settled, its direction comes
#: from the complete line between its measured position and the live, DR-shifted handle
#: point. Both the frontal and lateral offsets are therefore corrected before contact.
#: The insertion attraction point lies halfway from the physical bar centre toward the
#: door face.  At the widest section the complete protrusion is about 73 mm: roughly 35 mm
#: is the bar itself and 38 mm is empty space between its door-facing surface and the panel.
#: The handle site falls on that surface at this section, hence a 19 mm shift along the
#: site's +X reaches the middle of the free gap.  cuRobo ignores the complete CNC during
#: insertion and MuJoCo contact terminates the physical advance before the palm can reach a
#: command blocked by the handle or panel.
GRASP_PALM_CLEARANCE = 0.0
GRASP_TARGET_TOWARD_DOOR = 0.019
GRASP_INSERTION_WAYPOINTS = 12
GRASP_INSERTION_DURATION = 1.5

#: The insertion IK deliberately ignores the MC70 world because contact with the handle
#: and even incidental hand/door contact are expected in this phase.  Robot self-collision
#: remains active.  MuJoCo is the contact authority and can stop the advance before a
#: commanded waypoint would create excessive load or penetration.
GRASP_IK_SEEDS = 32
GRASP_IK_POSITION_THRESHOLD = 0.003
GRASP_IK_ROTATION_THRESHOLD = 0.03
GRASP_CONTACT_STOP_PENETRATION = 2e-3
#: A first palm-pad/handle touch pauses insertion immediately. It starts closure only
#: after remaining present for this long; a transient touch instead resumes at the slower
#: rate below, avoiding a jump to where the wall clock would otherwise have put the arm.
GRASP_CONTACT_DWELL = 0.075
GRASP_CONTACT_RESUME_RATE = 0.25
#: Thumb closure has two independently timed channels. Thumb-1 uses the full-range
#: adduction recorded by the best visual trial (test06); thumb-2 and its two mimics then
#: curl around the bar. The four fingers retain the task's global grasp strength.
GRASP_THUMB_1_STRENGTH = 1.00
GRASP_THUMB_1_ADDUCTION_END = 0.50
GRASP_THUMB_2_STRENGTH = 0.90
GRASP_THUMB_2_FLEXION_START = 0.25
#: Preserve the acquisition-time axial-force guard and its diagnostics without allowing
#: ordinary finger/handle contact to terminate the contact-seeking insertion.  This does
#: not change the post-closure axial preload quality gate, which retains its physical
#: threshold through ``AXIAL_PRELOAD_MARGIN``.
GRASP_ACQUISITION_AXIAL_FORCE_LIMIT = 1.0e6
#: Let the compliant plant physically reach the last valid IK command before starting the
#: final closure when no persistent palm contact was detected.  The commanded centre may
#: be kinematically unreachable; the deepest valid waypoint is therefore a legitimate
#: contact-seeking endpoint rather than a planning failure.
GRASP_PALM_CONTACT_TIMEOUT = 1.0
#: When the deepest insertion command settles without palm contact, keep advancing the
#: palm by this small Cartesian distance while the fingers close. The target is solved
#: from the measured pose, preserves its orientation, and is stopped by MuJoCo palm
#: contact or the normal penetration guard.
GRASP_CLOSURE_FOLLOWTHROUGH = 0.005

#: Preserve the established diagnostic execution path: failed probe/grasp gates may be
#: recorded while the physical rollout continues.  This flag is deliberately separate
#: from Gym success and is never consulted by :meth:`H2OpenCNCDoorTask.check_success`;
#: only measured door travel can make the task succeed.
CONTINUE_AFTER_DIAGNOSTIC_FAILURE = True

#: Open hand used by the first, collision-aware MotionGen approach.  This is also the
#: fixed hand configuration committed in ``h2_curobo.yml``.
APPROACH_HAND: Dict[str, float] = {
    **OPEN_HAND,
    "thumb_1_joint": 0.3,
}

#: Hook preformation made only after the palm has reached the pregrasp site.  The arm
#: holds the MotionGen endpoint while the four fingers curl one third closed; the final
#: insertion then keeps this shape until palm contact starts the real closure.
PREGRASP_HAND: Dict[str, float] = {
    **APPROACH_HAND,
    "index_1_joint": 0.48,
    "middle_1_joint": 0.48,
    "ring_1_joint": 0.48,
    "little_1_joint": 0.48,
}

#: Let the abducted, otherwise open hand settle before MotionGen planning and execution.
APPROACH_HAND_PREPARE_DURATION = 0.4

#: Rotation of the whole pregrasp frame about the handle bar's own axis, in radians.
#:
#: The bar is a cylinder, so where the hand meets it is a free parameter: rotating the
#: palm around the bar changes which part of the circumference each digit lands on, and
#: therefore how the digits' contact normals project onto the door's slide axis. Squeezing
#: a cylinder produces a large force *around* it and only the residual imbalance acts along
#: the slide; that residual is what this angle tunes.
#:
#: Measured over a physical sweep at fixed radius, closing at full strength (net hand->door
#: force on the slide axis at the settled grasp):
#:
#:     -15 deg -> +21.7 N     0 deg -> +12.5 N     +10 deg -> +9.0 N     +15 deg -> +9.6 N
#:
#: The former +15 degree setting reduced axial preload in the old grasp, but the current
#: hook/contact-seeking pipeline measured only 113 degrees of opposition there. Start the
#: new thumb-alignment sweep from a neutral hand orientation: this rotates the whole hand
#: -15 degrees relative to that failed checkpoint while retaining the same grasp frame.
PREGRASP_BAR_ANGLE = np.deg2rad(0.0)

#: Contact tuning for the passive linear guide and the rubberized fingers.
DOOR_FRICTIONLOSS = 1.0
#: Representative dry rubber-like sliding contact. The former 3.0 behaved more like an
#: adhesive surface and made tangential slip unrealistically difficult.
FINGER_FRICTION = 1.2

#: Actuator stiffness relative to the model's own gains. The complete commanded chain uses
#: 50% of its nominal stiffness throughout approach, grasp, opening and cleanup. This is
#: independent from ``GRASP_STRENGTH``: the fingers still receive their fully closed target.
PREGRASP_STIFFNESS_SCALE = 0.50
GRASP_STIFFNESS_SCALE = 0.50
OPENING_STIFFNESS_SCALE = 0.50


#: Lower bound on the episode budget: the nominal lifecycle including cleanup is ~1200
#: steps at 30 Hz. Immutable, unlike ``metadata``, which SIMPLE's Task base mutates in place.
MIN_EPISODE_STEPS = 2200

#: Cameras in a fixed, recorded order -- policy camera first, debug camera second.
CAMERA_ORDER: Tuple[str, ...] = ("head", "external")

#: Nominal key/fill rig for the cell, declared through the generic :class:`Light`
#: abstraction so that both visual backends read the same description.
#:
#: Directions are world-frame Z-up unit-ish vectors pointing the way the light travels; the
#: Nyx bridge converts them to its own Y-up frame, so the key's ``(-0.6, -0.4, -1.0)`` is
#: what appears as ``[-0.4, -1.0, -0.6]`` in the exported Nyx scene. The values reproduce
#: the previously validated Nyx defaults on purpose: this milestone moves ownership of the
#: lighting from a renderer constant into the layout, it does not art-direct the scene.
#: Intensities are renderer-relative, not photometric.
NOMINAL_LIGHTS: Tuple[Dict[str, Any], ...] = (
    {"uid": "key",  "direction": (-0.6, -0.4, -1.0), "intensity": 3.0},
    {"uid": "fill", "direction": (0.7, 0.5, -0.6),   "intensity": 1.0},
)

#: The joints this task actually commands: the 10-DoF opening chain plus the six Inspire
#: master joints of the right hand. Everything else on the robot is held where the scene
#: initialized it, and the 12 mimic joints are never commanded at all.
#:
#: This is the action vector a recorder would write, in this order.
RIGHT_HAND_ACTION_JOINTS: Tuple[str, ...] = tuple(
    f"right_{suffix}" for suffix in CLOSED_HAND
)
ACTION_JOINTS: Tuple[str, ...] = OPENING_CHAIN + RIGHT_HAND_ACTION_JOINTS

#: The proprioceptive state vector: every actuated joint, then the door.
STATE_JOINTS: Tuple[str, ...] = tuple(ACTUATED_JOINTS) + (DOOR_JOINT,)


#: Level-1 geometry ranges. Every value is a half-width: samples are uniform on
#: ``[-width, +width]`` around the nominal task.
LEVEL1_RANGES: Dict[str, float] = {
    #: Robot placement, in the **nominal pelvis frame**: +X toward the machine, +Y to the
    #: robot's left. Expressed there rather than in world so the numbers mean something
    #: about the task rather than about the MC70's CAD origin.
    "longitudinal": 0.08,
    "lateral": 0.15,
    "yaw": np.deg2rad(15.0),
    #: Where on the handle bar the palm aims, along the site's +Z (the bar axis). The bar
    #: is 0.923 m long, so +-3 cm stays well inside it.
    "grasp_height": 0.04,
    #: How far in front of the handle the palm waits, along the handle's approach axis.
    "standoff": 0.01,
}

#: Level 2 adds door-guide friction without changing the level-1 geometry distribution.
LEVEL2_DOOR_FRICTION_FRACTION = 0.20

#: Level 3 adds renderer-native lighting DR. Intensities are fractions of the nominal
#: key/fill rig; temperature is shared so the two lights remain a coherent illuminant.
LEVEL3_LIGHT_RANGES: Dict[str, Tuple[float, float]] = {
    "key_intensity_scale": (0.70, 1.30),
    "fill_intensity_scale": (0.50, 1.50),
    "color_temperature": (4000.0, 7500.0),
    "direction_yaw": (-np.deg2rad(20.0), np.deg2rad(20.0)),
}


@dataclass(frozen=True)
class DoorTaskDR:
    """One episode's sampled task parameters, in task-relevant frames.

    The nominal instance (every field at its default) *is* dr_level 0, so level 0 and a
    zero sample are the same code path rather than two.
    """

    longitudinal: float = 0.0
    lateral: float = 0.0
    yaw: float = 0.0
    grasp_height: float = 0.0
    standoff: float = PREGRASP_STANDOFF
    door_frictionloss: float = DOOR_FRICTIONLOSS
    light_randomized: bool = False
    key_light_intensity: float = float(NOMINAL_LIGHTS[0]["intensity"])
    fill_light_intensity: float = float(NOMINAL_LIGHTS[1]["intensity"])
    light_color_temperature: float = 6500.0
    light_direction_yaw: float = 0.0

    @classmethod
    def sample(cls, level: int, rng) -> "DoorTaskDR":
        """Draw the cumulative DR levels from ``rng``. Level 0 is fully nominal."""
        if level <= 0:
            return cls()
        span = LEVEL1_RANGES
        values: Dict[str, Any] = dict(
            longitudinal=float(rng.uniform(-span["longitudinal"], span["longitudinal"])),
            lateral=float(rng.uniform(-span["lateral"], span["lateral"])),
            yaw=float(rng.uniform(-span["yaw"], span["yaw"])),
            grasp_height=float(rng.uniform(-span["grasp_height"], span["grasp_height"])),
            standoff=float(PREGRASP_STANDOFF + rng.uniform(-span["standoff"], span["standoff"])),
        )
        if level >= 2:
            values["door_frictionloss"] = float(DOOR_FRICTIONLOSS * (1.0 + rng.uniform(
                -LEVEL2_DOOR_FRICTION_FRACTION, LEVEL2_DOOR_FRICTION_FRACTION
            )))
        if level >= 3:
            light = LEVEL3_LIGHT_RANGES
            values.update(
                light_randomized=True,
                key_light_intensity=float(NOMINAL_LIGHTS[0]["intensity"] * rng.uniform(
                    *light["key_intensity_scale"]
                )),
                fill_light_intensity=float(NOMINAL_LIGHTS[1]["intensity"] * rng.uniform(
                    *light["fill_intensity_scale"]
                )),
                light_color_temperature=float(rng.uniform(*light["color_temperature"])),
                light_direction_yaw=float(rng.uniform(*light["direction_yaw"])),
            )
        return cls(**values)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "longitudinal": self.longitudinal, "lateral": self.lateral, "yaw": self.yaw,
            "grasp_height": self.grasp_height, "standoff": self.standoff,
            "door_frictionloss": self.door_frictionloss,
            "light_randomized": self.light_randomized,
            "key_light_intensity": self.key_light_intensity,
            "fill_light_intensity": self.fill_light_intensity,
            "light_color_temperature": self.light_color_temperature,
            "light_direction_yaw": self.light_direction_yaw,
        }


#: The validated nominal pregrasp, in OPENING_CHAIN order. Candidates are scored partly by
#: how close they stay to it, because it is the posture the whole pipeline was tuned on.
#: This reference was measured at the former +15 degree bar angle. It remains only a soft
#: null-space ranking term while the neutral-angle trial is evaluated; MotionGen's live
#: Cartesian target, not this vector, defines the endpoint.
NOMINAL_PREGRASP = np.array([
    0.195629, 0.0, 0.0, -0.607233, -0.965888, -0.362071, 0.98085, 0.491481, 0.063763, 0.832884,
])

#: Candidate score weights. Simple and explainable on purpose.
SCORE_WEIGHTS = {
    "nominal": 1.0,   # distance from the validated posture
    "start": 0.25,    # sweep length from the initial configuration
    "wrist": 0.5,     # the wrists are the softest joints (kp 4); large angles track badly
    "margin": 4.0,    # joint-limit headroom, as a hinge below the target
}
#: Joint-limit headroom a candidate is expected to keep. Below it the score is penalized.
SCORE_MARGIN_TARGET = 0.15

#: Pregrasp screening thresholds, from measured nominal episodes.
PREGRASP_MAX_POSITION_ERROR = 0.03      # m, palm vs its target after the planned approach
PREGRASP_MAX_ORIENTATION_ERROR = 0.35   # rad
PREGRASP_MAX_PENETRATION = 2e-3         # m, along the whole approach

#: The probe settles the arm at the candidate pose before closing, so the closure starts
#: from the same quasi-static condition the real approach converges to.
PROBE_SETTLE = 0.20
#: Probe sampling stride, in physics steps (25 steps = 50 ms).
PROBE_SAMPLE_STRIDE = 25

#: How long the MotionGen endpoint's physical probe runs.
#:
#: The horizon is the *whole* closure ramp. A shorter one was used when the only questions
#: were contact counts, but the probe now measures the force the closure stores against the
#: pinned door, and a partial squeeze does not have it yet: truncating at 1.0 s leaves the
#: fingers a quarter closed and reports one contact for candidates that end up holding the
#: bar with five digits. Running the full ramp costs about 20 % more probe wall time and
#: makes the force reading the same quantity the grasp gate will later measure for real.
#:
PROBE_HORIZON = 2.0

#: Probe viability thresholds. The contact-shape bounds below were set from 16 matched
#: probe-vs-real measurements on candidates the episode then executed and grasped
#: successfully; each sits just outside that population, so a known-good branch is never
#: rejected while a branch that fails to wrap the bar is. They are necessary and not
#: sufficient -- a hand can satisfy every one of them and still be storing enough force in
#: the pinned door to ruin the opening, which is what the force gates further down catch.
PROBE_MIN_CONTACTS = 3
PROBE_MIN_DIGITS = 3
PROBE_MIN_PALM_CONTACTS = 1
PROBE_MIN_PALM_PERSISTENCE = 0.8
PROBE_MIN_PERSISTENCE = 0.8
PROBE_MAX_PENETRATION = 4e-3
PROBE_MAX_PALM = 0.15
PROBE_MAX_DOOR_CREEP = 3e-3

#: Axial-preload gate, in multiples of the force the door itself resists an opening pull
#: with (:meth:`H2DoorOpeningController.expected_opening_force` -- its frictionloss plus the
#: viscous term at the planned rate, ~1.0 N nominally).
#:
#: While the door is pinned, any net force the hand applies along the slide axis is force
#: the pin is absorbing; releasing the pin hands all of it to a free 30 kg leaf at once. The
#: bound is expressed against the door's own resistance rather than as a fixed newton value
#: so that it follows ``door_frictionloss`` under randomization, and it is set at 2.0 for a
#: physical reason: at the limit the *net* accelerating force on release is one times the
#: door's own resistance, so the preload can never drive the leaf harder than the pull it is
#: replacing. A grasp at the limit contributes about the planned opening speed and no more.
#:
#: For scale: the fingertip grasp this replaced measured 13.35 N against a 2.0 N bound.
AXIAL_PRELOAD_MARGIN = 2.0

#: Grip floor, as the multiple of the expected opening force the grasp's friction cone must
#: be able to transmit. Guards the other side of the axial gate: a hand barely brushing the
#: bar also has no axial preload, and must not out-rank a grasp that is actually holding it.
#: Capacity is ``FINGER_FRICTION * total normal force``.
PROBE_MIN_GRIP_MARGIN = 10.0

#: Candidate quality weights for the *physical* probe, applied to the measured grasp. Unlike
#: the kinematic score these are all mechanical, and the leading term is the one the door
#: cares about. ``palm`` is the palm-to-handle distance in metres, ``engagement`` rewards
#: distinct digits and any load carried by a non-fingertip link, ``opposition`` is the angle
#: between the thumb's and the fingers' mean contact normals.
PROBE_SCORE_WEIGHTS = {
    "axial": 1.0,        # |F_axial| in units of the expected opening force
    "palm": 2.0,         # metres from the palm site to the handle
    "opposition": 0.5,   # 0 at perfect opposition, 1 at none
    "slip": 1.0,         # m/s of tangential slip at the contacts
    "engagement": 0.5,   # 0 with every digit engaged and load off the fingertips
    "kinematic": 0.05,   # the posture score, as a tie-break only
}

#: Physical grasp gate, from measured nominal episodes (nominal: 10 contacts, 4-5 digits).
GRASP_MIN_CONTACTS = 3
GRASP_MIN_DIGITS = 2
GRASP_MIN_PALM_CONTACTS = 1
GRASP_MAX_PENETRATION = 5e-3            # m
#: Palm-site to handle-site distance. The palm origin stays *behind* the bar while the
#: fingers wrap it, so the nominal grasp measures 0.085 m -- this bound catches a hand that
#: never arrived, not one that is holding correctly.
GRASP_MAX_PALM_ERROR = 0.12             # m, palm vs the handle
GRASP_MAX_DOOR_CREEP = 5e-3             # m, the door must still be shut

#: Demonstration acceptance, distinct from task success. Nominal episode measures:
#: peak tracking 0.209 rad, contacts 8-10 throughout, no lost grasp.
#: Door overspeed a demonstration may not exceed, as a multiple of the rate the opening
#: plan actually commands ((distance + overtravel) / duration = 0.030 m/s nominally).
#:
#: The door is passive and dragged, so its speed should be the commanded speed plus contact
#: noise; measured over a clean pull it stays inside 0.028-0.034 m/s, about 1.1x. Two times
#: leaves ordinary chatter alone while catching a transient that is not being commanded at
#: all -- the released-preload lunge this bound was written for reached 0.147 m/s, 4.9x.
DEMO_MAX_DOOR_OVERSPEED = 2.0

DEMO_MAX_TRACKING_ERROR = 0.40          # rad
DEMO_MIN_CONTACT_FRACTION = 0.90        # of the pull samples with the hand on the door
DEMO_MAX_LIMIT_SATURATION = 0.35        # fraction of the pull with a joint on its bound
DEMO_MAX_PENETRATION = 8e-3             # m


def _quaternion_to_matrix(quaternion) -> np.ndarray:
    import mujoco

    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, np.asarray(quaternion, dtype=float))
    return matrix.reshape(3, 3)


def _axis_rotation(axis, angle: float) -> np.ndarray:
    """Rotation matrix of ``angle`` radians about ``axis`` (Rodrigues)."""
    unit = np.asarray(axis, dtype=float)
    unit = unit / np.linalg.norm(unit)
    cross = np.array([[0.0, -unit[2], unit[1]],
                      [unit[2], 0.0, -unit[0]],
                      [-unit[1], unit[0], 0.0]])
    return np.eye(3) + np.sin(angle) * cross + (1.0 - np.cos(angle)) * cross @ cross


def _yaw_quaternion(quaternion, yaw: float):
    """Rotate ``quaternion`` by ``yaw`` about the world Z axis."""
    import mujoco

    delta = np.array([np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)])
    result = np.empty(4)
    mujoco.mju_mulQuat(result, delta, np.asarray(quaternion, dtype=float))
    return result


def probe_viability(report: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Is this candidate's probed grasp viable? Thresholds are set from measurement."""
    reasons = []
    if report.get("grasp_stage") != "close":
        reasons.append(
            "palm acquisition failed: "
            + str(report.get("insertion_stop_reason") or report.get("grasp_stage"))
        )
    if report["machine_contact"]:
        reasons.append(f"machine contact: {report['machine_contact']}")
    if report["contacts"] < PROBE_MIN_CONTACTS:
        reasons.append(f"{report['contacts']} contacts")
    if len(report["digits"]) < PROBE_MIN_DIGITS:
        reasons.append(f"{len(report['digits'])} digits")
    if report["palm_contacts"] < PROBE_MIN_PALM_CONTACTS:
        reasons.append(f"{report['palm_contacts']} palm/handle contacts")
    if report["palm_persistence"] < PROBE_MIN_PALM_PERSISTENCE:
        reasons.append(f"palm-contact persistence {report['palm_persistence']:.2f}")
    if report["persistence"] < PROBE_MIN_PERSISTENCE:
        reasons.append(f"contact persistence {report['persistence']:.2f}")
    if report["penetration"] < -PROBE_MAX_PENETRATION:
        reasons.append(f"penetration {report['penetration'] * 1e3:.1f} mm")
    if report["palm"] > PROBE_MAX_PALM:
        reasons.append(f"palm {report['palm']:.3f} m from the handle")
    if abs(report["door_creep"]) > PROBE_MAX_DOOR_CREEP:
        reasons.append(f"door crept {report['door_creep'] * 1e3:.1f} mm while pinned")
    # The two force gates. ``door_creep`` cannot see either of these: the pin holds the door
    # at its closed position whatever the hand is doing to it, so the creep reads zero by
    # construction and the stored load is invisible until it is released.
    if abs(report["f_axial"]) > report["axial_limit"]:
        reasons.append(
            f"axial preload {report['f_axial']:+.2f} N exceeds {report['axial_limit']:.2f} N"
        )
    if report["grip_capacity"] < report["grip_required"]:
        reasons.append(
            f"grip capacity {report['grip_capacity']:.1f} N below {report['grip_required']:.1f} N"
        )
    return not reasons, reasons


def grasp_cost(report: Dict[str, Any], kinematic_score: float, opening_force: float) -> float:
    """Rank a probed candidate on the mechanics of the grasp it produced. Lower is better.

    Deliberately not a contact count. Counting contacts prefers a hand that has spread five
    fingertips over the bar to one that has three digits wrapped around it, which is the
    wrong way round: what carries the pull is friction under load and opposition, and what
    ruins the demonstration is force stored along the door's own axis.
    """
    digits = len(report["digits"])
    engagement = max(0.0, 1.0 - digits / 5.0)
    if not report.get("proximal_contacts") and not report.get("palm_contacts"):
        # Nothing but fingertips carrying the load: usable, but the weakest arrangement.
        engagement += 0.5
    opposition = report.get("opposition_deg")
    opposition_term = 1.0 if opposition is None or not np.isfinite(opposition) else max(
        0.0, (180.0 - float(opposition)) / 180.0
    )
    terms = {
        "axial": abs(report["f_axial"]) / max(opening_force, 1e-6),
        "palm": float(report["palm"]),
        "opposition": opposition_term,
        "slip": float(report.get("slip", 0.0)),
        "engagement": engagement,
        "kinematic": float(kinematic_score),
    }
    return float(sum(PROBE_SCORE_WEIGHTS[key] * value for key, value in terms.items()))


#: **Provisional head-camera parameters. Nothing here is calibrated.**
#:
#: The vendored H2 URDF places a ``camera`` link on ``head_yaw_link`` and gives its
#: translation, but no optical-frame convention (its rpy is identity) and no intrinsics.
#: ``H2Inspire.camera_mounts["eye_in_head"]`` carries that measured translation with an
#: identity rotation, and measurement confirms the identity is already sensible: the link's
#: axes are exactly the pelvis axes, so SIMPLE's camera convention (+X forward, +Z up)
#: yields a forward-facing camera with no invented rotation.
#:
#: The camera carries **no optical offset of its own**. It used to be given a 20 degree
#: downward pitch to frame the workspace, which was a framing invention sitting where a
#: calibration belongs: it tilted the *image* without tilting the head, so the rendered view
#: no longer corresponded to any pose the robot was in. The head now looks down physically
#: instead -- see :data:`HEAD_GAZE_TARGET` -- and the camera sits straight on its mount.
HEAD_CAMERA_PITCH = 0.0
HEAD_CAMERA_FOV = np.deg2rad(70.0)
HEAD_CAMERA_NEAR = 0.05
HEAD_CAMERA_FAR = 20.0
#: Task-specific rest pose for the physical neck. Positive pitch points this H2 head down.
#: The controller writes it as the reset state, then records it as the return-home target.
INITIAL_HEAD_PITCH = np.deg2rad(10.0)
#: Where the head looks. The handle site is the manipulation region's own landmark, and it
#: travels with the door, so the gaze follows the work rather than a fixed direction.
HEAD_GAZE_TARGET: str = HANDLE_SITE
#: How fast the commanded head pitch may move, rad/s. Slow enough to read as a head turn
#: rather than a snap; fast enough to have converged well before the hand arrives.
HEAD_GAZE_RATE = 1.0
#: Pointing error below which the head stops correcting, in radians (0.5 degrees).
#:
#: Without it the gaze is a proportional loop with no rest state: it keeps making
#: sub-degree corrections forever, and the neck's reaction torques travel through the torso
#: into the waist joints, which are part of the opening chain. That kept the chain above
#: the 0.010 rad/s the return-home settle test waits for, and the episode timed out in
#: RETURN_HOME. Half a degree is far inside the camera's 0.077 deg/px resolution.
#: Whether the neck's yaw is driven as well as its pitch.
#:
#: On by measurement, not by preference. This camera's horizontal half-angle is 35.0 deg
#: (``fov`` is horizontal: ``fx = width / 2 tan(fov/2)``), and the handle sits at an azimuth
#: of -35.1 deg at rest, growing to **-48.4 deg** by the time the hand is on it, because
#: closing on the handle carries the workspace further round to the robot's right. Pitch
#: alone therefore cannot hold the manipulation region in frame at the moment that matters:
#: measured over a pitch-only episode the handle projects to u = 800-836 px in a 640 px
#: image through approach, pregrasp and grasp, and only re-enters the frame once the door
#: has slid left. Yaw costs one more joint on a neck that has +-100 deg of it.
HEAD_GAZE_COMMAND_YAW = True
HEAD_GAZE_DEADBAND = np.deg2rad(0.5)

#: Nothing above came from a calibration procedure. Kept alongside
#: ``H2Inspire.head_camera_calibrated`` so both the mount and the render parameters
#: advertise the same status.
HEAD_CAMERA_PROVISIONAL_INTRINSICS = True


class DoorPhase(Enum):
    """Discrete phases of the door-opening task."""

    INITIALIZE = auto()
    APPROACH = auto()
    GRASP = auto()
    OPTIMIZE_OPENING = auto()
    EXECUTE_OPENING = auto()
    HOLD = auto()
    #: The physical goal is achieved and latched. Everything after this is cleanup.
    DOOR_OPEN_SUCCESS = auto()
    RELEASE = auto()
    RETURN_HOME = auto()
    COMPLETE = auto()
    FAILED = auto()


#: Phases that run after the door is open. The episode is not over at success.
CLEANUP_PHASES = (DoorPhase.RELEASE, DoorPhase.RETURN_HOME)

#: Stable display order for the diagnostic per-episode phase audit. ``FAILED`` is a
#: terminal marker rather than work the controller attempts, so the phase that led to it
#: is marked ``FAIL`` instead. ``COMPLETE`` confirms that the lifecycle reached its end.
PHASE_AUDIT_ORDER: Tuple[DoorPhase, ...] = tuple(
    phase for phase in DoorPhase if phase is not DoorPhase.FAILED
)


@dataclass(frozen=True)
class DoorTaskConfig:
    """Timing, targets and thresholds. Deterministic: nothing here is sampled."""

    approach_duration: float = 3.0
    grasp_delay: float = 0.5
    grasp_duration: float = 2.0
    grasp_insertion_duration: float = GRASP_INSERTION_DURATION
    grasp_palm_clearance: float = GRASP_PALM_CLEARANCE
    grasp_insertion_waypoints: int = GRASP_INSERTION_WAYPOINTS
    #: The optimizer's first node is an equality on the *measured* state, so the grasp has
    #: to be settled before it is read. The torso deflection under the closing fingers
    #: plateaus about 1.5 s after the fingers stop moving; 0.5 s read it mid-transient.
    grasp_hold_duration: float = 1.5
    grasp_strength: float = GRASP_STRENGTH
    minimum_grasp_contacts: int = 2

    opening_distance: float = OPENING_DISTANCE
    #: Compliance overtravel: the palm is planned this much *further* than the door is
    #: asked to travel. The arm tracks the optimized path with a steady-state lag under
    #: the door's friction load, so a palm path that stops exactly at the target leaves
    #: the door short of it. Success is still judged against ``opening_distance``.
    opening_overtravel: float = OPENING_OVERTRAVEL
    opening_duration: float = OPENING_DURATION
    opening_nodes: int = OPENING_NODES
    #: How far short of the requested travel still counts as opening the door. A task
    #: success tolerance, not a planning target: the planner is still asked for the full
    #: distance and the palm still executes the full path.
    opening_tolerance: float = 0.05
    hold_duration: float = 1.0

    #: Cleanup. The arm remains still while the thumb disengages and the fingers reach the
    #: fully open approach shape. After this command ramp, measured hand position (with a
    #: finite timeout), not contact count, decides when return-home may begin.
    release_ramp_duration: float = 1.5
    #: RELEASE remains contact-independent, but a compliant hand needs time to physically
    #: follow its open command. Return-home starts when all six masters are this close to
    #: APPROACH_HAND, or at the timeout below so a blocked finger can never hang cleanup.
    release_hand_position_tolerance: float = 0.12
    release_timeout: float = 3.0
    home_duration: float = 4.0
    #: Duration of the cleanup stiffness interpolation. With a uniform task-wide scale the
    #: endpoints coincide, but the path is retained for future phase-specific tuning.
    home_stiffness_ramp_duration: float = 1.0
    #: Joint speed at or below which the return-home motion counts as settled, in rad/s
    #: over every actuated joint. The return trajectory finishes while the arm is still
    #: moving -- the wrists are the softest joints on the robot (kp 4) and relax with a
    #: time constant of seconds -- so ending the episode when the last waypoint was
    #: *commanded* would record the least representative instant of the whole motion.
    return_settle_velocity: float = 0.010
    return_position_tolerance: float = 0.10
    #: The compliant thumb_2 joint settles about 0.19-0.20 rad short of its zero command
    #: after a full-strength grasp. At that pose the hand is visibly open and clear; 0.22
    #: admits that repeatable residual without weakening the arm/torso return criterion.
    return_hand_position_tolerance: float = 0.22
    return_settle_dwell: float = 0.3
    #: Return-home cannot hang the episode indefinitely.
    home_timeout: float = 15.0

    @property
    def release_duration(self) -> float:
        """How long the hand takes to open again."""
        return self.release_ramp_duration

    @property
    def success_threshold(self) -> float:
        """Door travel at or above which the opening counts as done."""
        return self.opening_distance - self.opening_tolerance


# ---------------------------------------------------------------------------------------
# Task: the scene
# ---------------------------------------------------------------------------------------


class _DoorScene:
    """Scene stub for SIMPLE's MuJoCo builder, which expects a table primitive."""

    def __init__(self) -> None:
        self.uid = "mc70:none"
        from simple.assets.primitive import Box

        # Flush with the ground and behind the robot, so it obstructs nothing.
        self.table = Box(size=[0.6, 0.6, 0.1], position=[0.0, -4.0, -0.05],
                         quaternion=[1.0, 0.0, 0.0, 0.0])


@TaskRegistry.register("h2_open_cnc_door_mp")
class H2OpenCNCDoorTask(Task):
    """H2 + Inspire opens the MC70's sliding door. Fixed pelvis, right arm, right hand.

    Deterministic by construction: the scene is fixed, the DR manager holds no
    randomizers, and every stochastic step downstream (cuRobo's IK seeds, NumPy, torch)
    is driven from the seed passed to :meth:`reset`.
    """

    uid: str = "h2_open_cnc_door_mp"
    label: str = "H2 Open MC70 CNC Door"
    description: str = "The H2 grasps the MC70's door handle and slides the door open."

    metadata: Dict[str, Any] = {
        "physics_dt": 0.002,
        "render_hz": 30,
        "dr_level": 0,
        "version": 1.0,
        # need_gravity selects MuJoCo's stepping strategy, not whether gravity acts:
        # with it off the simulator advances a fixed number of physics steps per render
        # step instead of deferring to a robot controller. Gravity stays on.
        "need_gravity": False,
        "max_episode_steps": MIN_EPISODE_STEPS,
        "success_criteria": 0.5,
    }

    keep_ground_at_world_origin = True

    #: Cameras in their recorded order. ``head`` is the intended policy/dataset view;
    #: ``external`` is a debugging third-person view.
    primary_policy_camera: str = "head"
    debug_camera: str = "external"

    #: Keep the door coordinate in the live Gym observation for task control and
    #: diagnostics, but omit it from LeRobot's recorded state vector. The retained indices
    #: are exactly the 43 actuated robot joints at the front of ``STATE_JOINTS``.
    recording_observation_indices: Dict[str, Tuple[int, ...]] = {
        "state": tuple(range(len(ACTUATED_JOINTS)))
    }

    #: The agent that drives this task. The datagen CLI uses it instead of its default
    #: motion-planner agent because MotionGen is only the approach stage here; physical
    #: grasp selection and the constrained door-opening controller remain task-specific.
    agent_cls: str = "simple.tasks.h2_open_cnc_door:H2DoorAgent"

    #: Render the robot from ``data/robots/h2_inspire/visual_pbr`` rather than from the
    #: MJCF's own visual geoms. Physics is identical either way -- the overrides carry no
    #: collision, no joints and no mass -- so this is purely an A/B switch for the visuals.
    pbr_robot_visuals: bool = True

    robot_cfg: Dict[str, Any] = dict(uid="h2_inspire")
    sensor_cfgs: Dict[str, Any] = {}
    dr_cfgs: Dict[str, Any] = {}

    def __init__(
        self,
        width: int = 640,
        height: int = 360,
        config: DoorTaskConfig | None = None,
        *,
        dr: DRManager | None = None,
        split: str | None = None,
        render_hz: int | None = None,
        dr_level: int | None = None,
        physics_dt: float | None = None,
        max_episode_steps: int | None = None,
        seed: int | None = None,
        physical_probe: bool = True,
        enable_debug_camera: bool = False,
        **kwargs: Any,  # scene_uid / target_object and friends: this task ignores them
    ) -> None:
        # Level 0 with no randomizers: a nominal scene and no variation, with the hooks in
        # place for a future H2 manipulation DR (base pose, handle friction, lighting).
        super().__init__(dr=dr if dr is not None else DRManager(dr_level or 0),
                         split=split, render_hz=render_hz, dr_level=dr_level,
                         physics_dt=physics_dt)
        # The nominal lifecycle is fixed by physics (~40 s at 30 Hz with the cleanup, so
        # ~1200 steps), and a generic caller default -- the datagen CLI's is 1000 -- does
        # not know that. The declared value is a floor: a caller may lengthen an episode,
        # but not cut a valid nominal one short.
        #
        # The floor is a module constant, not ``type(self).metadata[...]``: ``Task.__init__``
        # updates ``self.metadata``, which *is* the class dict, so reading the floor back
        # from it returns whatever the last caller wrote rather than what this task declares.
        if max_episode_steps is not None:
            self.metadata["max_episode_steps"] = max(int(max_episode_steps), MIN_EPISODE_STEPS)
        self.seed = seed
        self.physical_probe = bool(physical_probe)
        self.enable_debug_camera = bool(enable_debug_camera)
        self.dr_sample = DoorTaskDR()
        #: Filled by the controller as the episode ends; recorded in ``state_dict``.
        self.last_quality: Dict[str, Any] = {}
        self.config = config or DoorTaskConfig()
        self._width, self._height = width, height
        self._build_layout()

    def _make_robot(self) -> H2Inspire:
        """Robot for this task. The whole-body variant overrides this with the
        floating-base embodiment (and caches it: its constructor loads a checkpoint)."""
        return H2Inspire()

    def _robot_visual_overrides(self) -> Tuple[Any, ...]:
        """PBR render replacements for the robot actor.

        The fixed-base model merges the pelvis into ``world``, so its GLB must be
        anchored at the *placement*; the floating-base variant overrides this because
        there the pelvis is a real body for the visual to ride.
        """
        return pbr_visual_overrides(
            base_pose=(self.robot_world_position, self.robot_world_quaternion)
        )

    def _build_layout(self) -> None:
        """Build the fixed scene. Called once per episode; nothing here is sampled."""
        width, height = self._width, self._height
        self.robot = self._make_robot()
        self.mc70: MC70Asset = AssetManager.create("mc70:mc70")

        layout = Layout()
        layout.add_robot(self.robot)
        layout.add_articulated_object("articulated", self.mc70)

        # The MC70 meshes keep the source CAD coordinate system, so the machine stands
        # ~29 m from the asset origin. Placing the actor at the negated offset lands its
        # footprint centre on the world origin, and the robot placement is carried into
        # world coordinates through the same shift so their relative pose is preserved.
        self._machine_shift = -np.asarray(self.mc70.machine_offset, dtype=float)
        layout.actors["articulated"].pose = Pose(
            position=self._machine_shift.tolist(), quaternion=[1.0, 0.0, 0.0, 0.0]
        )
        # Placement variation is expressed in the *nominal pelvis frame* -- +X toward the
        # machine, +Y to the robot's left -- and rotated into world here, so the sampled
        # numbers describe the task rather than the MC70's CAD axes.
        nominal_rotation = _quaternion_to_matrix(ROBOT_QUATERNION)
        offset = nominal_rotation @ np.array(
            [self.dr_sample.longitudinal, self.dr_sample.lateral, 0.0]
        )
        self.robot_world_position = ROBOT_POSITION_IN_MACHINE + self._machine_shift + offset
        self.robot_world_quaternion = _yaw_quaternion(ROBOT_QUATERNION, self.dr_sample.yaw)
        layout.actors["robot"].pose = Pose(
            position=self.robot_world_position.tolist(),
            quaternion=list(self.robot_world_quaternion),
        )
        # Render the robot from the Blender-authored PBR GLBs instead of its MJCF geoms.
        # Declared on the *actor* rather than on the robot because one of the 56 visuals --
        # the pelvis -- has no MuJoCo body to ride: attaching a fixed-base robot merges its
        # root into `world`, so that visual is anchored to the placement, which only the
        # thing doing the placing knows. Physics is untouched either way; this decides only
        # what is drawn.
        if self.pbr_robot_visuals:
            layout.actors["robot"].visual_overrides = self._robot_visual_overrides()

        scene = _DoorScene()
        layout.add_primitive("table", scene.table)
        layout.scene = scene

        # Lighting is part of the scene description, not of the renderer: raster and Nyx
        # therefore consume the same seeded level-3 realization. A common yaw preserves
        # the relationship between the key and fill while changing where illumination
        # arrives from.
        light_yaw = self.dr_sample.light_direction_yaw
        cosine, sine = np.cos(light_yaw), np.sin(light_yaw)
        yaw_rotation = np.asarray(((cosine, -sine, 0.0),
                                   (sine, cosine, 0.0),
                                   (0.0, 0.0, 1.0)))
        intensities = (
            self.dr_sample.key_light_intensity,
            self.dr_sample.fill_light_intensity,
        )
        for spec, intensity in zip(NOMINAL_LIGHTS, intensities):
            light = Light(uid=spec["uid"], type="directional")
            direction = yaw_rotation @ np.asarray(spec["direction"], dtype=float)
            light.light_direction = tuple(float(v) for v in direction)
            light.light_intensity = float(intensity)
            if self.dr_sample.light_randomized:
                light.light_color = None
                light.light_color_temperature = self.dr_sample.light_color_temperature
            else:
                # Preserve the validated nominal render exactly at levels 0-2.
                light.light_color = (1.0, 1.0, 1.0)
            layout.add_light(light)

        # Cameras are added in a fixed order so the recorder's feature list -- and every
        # dataset built from it -- does not depend on dict iteration accidents.
        #
        # head: body-mounted on the H2, the intended policy/dataset view. Its extrinsics
        # and intrinsics are PROVISIONAL; see HEAD_CAMERA_* below.
        layout.add_camera(
            "head",
            CameraCfg(
                uid="h2_head", mount="eye_in_head", width=width, height=height,
                fov=HEAD_CAMERA_FOV, near=HEAD_CAMERA_NEAR, far=HEAD_CAMERA_FAR,
                focal_length=1.88,
                pose=dict(position=[0.0, 0.0, 0.0],
                          eulers=[0.0, HEAD_CAMERA_PITCH, 0.0]),
            ),
        )
        if self.enable_debug_camera:
            # external: world-mounted three-quarter view of the door. Debugging only.
            layout.add_camera(
                "external",
                CameraCfg(
                    uid="mc70_external", mount="eye_on_base", width=width, height=height,
                    fov=np.deg2rad(55.0), near=0.1, far=40.0, focal_length=1.88,
                    pose=dict(position=[3.2, -4.0, 2.2],
                              eulers=[0.0, np.deg2rad(13.0), np.deg2rad(133.0)]),
                ),
            )
        self._layout = layout

    @property
    def layout(self) -> Layout:
        return self._layout

    @property
    def instruction(self) -> str:
        return "open the door of the CNC machine"

    def preload_objects(self) -> List[Any]:
        return []

    # -- Gym contract -------------------------------------------------------------------

    @property
    def action_space(self) -> spaces.Space:
        """Box(16,), bounded by the model's own control ranges for those joints.

        The order is :data:`ACTION_JOINTS`: the 10-DoF opening chain, then the six right
        Inspire masters. Legs, the left arm, the head, the 12 mimic joints and the door
        are all excluded -- the door is environment state, never a policy output.
        """
        low, high = self.action_limits()
        return spaces.Box(low=low, high=high, dtype=np.float32)

    @classmethod
    def action_limits(cls) -> Tuple[np.ndarray, np.ndarray]:
        """Per-joint control range, read from the MJCF rather than declared here."""
        import mujoco

        from simple.utils import resolve_data_path

        model = mujoco.MjModel.from_xml_path(resolve_data_path(H2Inspire.mjcf_path))
        bounds = np.asarray(
            [model.actuator_ctrlrange[model.actuator(H2Inspire.actuator_name(name)).id]
             for name in ACTION_JOINTS],
            dtype=np.float32,
        )
        return bounds[:, 0].copy(), bounds[:, 1].copy()

    @property
    def observation_space(self) -> spaces.Space:
        """``state`` plus the policy camera and, when requested, the debug camera."""
        image = spaces.Box(low=0, high=255, shape=(self._height, self._width, 3),
                           dtype=np.uint8)
        # Insertion order is the recorded order: state, then cameras in CAMERA_ORDER.
        spec = {"state": spaces.Box(low=-np.inf, high=np.inf, shape=(len(STATE_JOINTS),),
                                    dtype=np.float32)}
        camera_order = CAMERA_ORDER if self.enable_debug_camera else (self.primary_policy_camera,)
        for name in camera_order:
            spec[name] = image
        return spaces.Dict(spec)

    def reset(self, seed: int | None = None, options: Dict[str, Any] | None = None) -> None:
        """Rebuild the fixed scene and fix every downstream random source.

        Task.reset's randomizer pipeline is deliberately not used: this task has no
        randomizers, and running it would replace the layout with a tabletop scene.
        """
        if seed is not None:
            self.seed = int(seed)
        self.seed_everything(self.seed)
        # One generator per episode, so every sampled quantity is a function of the seed
        # alone and independent of how much other code drew from the global RNG.
        self.rng = np.random.default_rng(self.seed if self.seed is not None else 0)
        self.last_quality.clear()
        self.dr_sample = DoorTaskDR.sample(self.dr.level, self.rng)
        self._build_layout()

    def seed_everything(self, seed: int | None) -> None:
        """Drive every stochastic source in the episode from one seed.

        cuRobo's IK draws random seeds internally, which is the only source that changed
        the result between runs; it is seeded explicitly in
        :meth:`H2DoorOpeningController.solve_pregrasp`. NumPy, Python and torch are pinned
        here so anything else added later inherits the same determinism.
        """
        if seed is None:
            return
        import random

        random.seed(seed)
        np.random.seed(seed % (2**32))
        try:
            import torch

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except ImportError:
            pass

    def make_controller(self, model, data, *, verbose: bool = False):
        """The task's own control law, which the environment drives per physics step."""
        return H2DoorOpeningController(self, model, data, verbose=verbose, seed=self.seed)

    def check_success(self, info: Dict[str, Any] | None = None, **kwargs) -> bool:
        """Whether the physical door reached the required opening position.

        Probe, grasp, solver, contact, tracking, cleanup and demonstration-quality metrics
        remain available as diagnostics, but none participates in Gym task success.
        """
        info = info or {}
        return float(info.get("door_position", -np.inf)) >= self.config.success_threshold

    def compute_reward(self, info: Dict[str, Any] | None = None, **kwargs) -> float:
        """1.0 once the door reaches the required opening position, otherwise 0.0."""
        return 1.0 if self.check_success(info) else 0.0

    def state_dict(self) -> Dict[str, Any]:
        """Everything needed to reproduce this episode."""
        return {
            "uid": self.uid,
            "seed": self.seed,
            "dr_level": self.dr.level,
            "robot_position": np.asarray(self.robot_world_position).tolist(),
            "robot_quaternion": list(self.robot_world_quaternion),
            "dr_sample": self.dr_sample.to_dict(),
            # Quality metrics travel with the episode so a campaign can be audited from the
            # dataset alone rather than from the log that produced it.
            # A *reference*, not a copy: SIMPLE's recorder captures state_dict() at reset
            # and writes it when the episode is saved, so the controller filling this dict
            # in place during the episode is what gets the episode's own metrics recorded
            # rather than the previous one's.
            "quality": self.last_quality,
            "machine_shift": self._machine_shift.tolist(),
            "config": {
                "opening_distance": self.config.opening_distance,
                "opening_overtravel": self.config.opening_overtravel,
                "opening_duration": self.config.opening_duration,
                "opening_nodes": self.config.opening_nodes,
                "success_threshold": self.config.success_threshold,
                "grasp_strength": self.config.grasp_strength,
                "grasp_thumb_1_strength": GRASP_THUMB_1_STRENGTH,
                "grasp_thumb_2_strength": GRASP_THUMB_2_STRENGTH,
                "grasp_insertion_duration": self.config.grasp_insertion_duration,
                "grasp_palm_clearance": self.config.grasp_palm_clearance,
                "grasp_insertion_waypoints": self.config.grasp_insertion_waypoints,
                "grasp_closure_followthrough": GRASP_CLOSURE_FOLLOWTHROUGH,
                "release_duration": self.config.release_duration,
                "release_hand_position_tolerance": (
                    self.config.release_hand_position_tolerance
                ),
                "release_timeout": self.config.release_timeout,
                "home_stiffness_ramp_duration": self.config.home_stiffness_ramp_duration,
                "home_duration": self.config.home_duration,
                "return_position_tolerance": self.config.return_position_tolerance,
                "return_hand_position_tolerance": (
                    self.config.return_hand_position_tolerance
                ),
                "return_settle_velocity": self.config.return_settle_velocity,
                "initial_head_pitch": INITIAL_HEAD_PITCH,
                "physical_probe": self.physical_probe,
                "debug_camera": self.enable_debug_camera,
            },
        }


# ---------------------------------------------------------------------------------------
# Controller: the phase machine and the control law
# ---------------------------------------------------------------------------------------


@dataclass
class _Baseline:
    """The compliant actuators' gains as the model was built.

    Every phase scale is applied to *these*, captured once before anything touches them.
    Scaling already-scaled values would make each phase depend on the order of the
    transitions before it, and returning to an earlier scale would not return to its gains.
    """

    joint_names: Tuple[str, ...]
    actuator_ids: np.ndarray
    dof_addresses: np.ndarray
    gain: np.ndarray
    bias_position: np.ndarray
    bias_velocity: np.ndarray


def hand_closure_targets(alpha: float) -> Dict[str, float]:
    """Interpolate the pregrasp hand toward its force-limited closed command."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return {
        joint: PREGRASP_HAND[joint] * (1.0 - alpha) + target * alpha
        for joint, target in CLOSED_HAND.items()
    }


def grasp_hand_targets(closure_fraction: float, grasp_strength: float) -> Dict[str, float]:
    """Task grasp with early thumb adduction followed by distal thumb flexion."""
    closure_fraction = float(np.clip(closure_fraction, 0.0, 1.0))
    grasp_strength = float(np.clip(grasp_strength, 0.0, 1.0))
    targets: Dict[str, float] = {}
    for joint, closed in CLOSED_HAND.items():
        if joint == "thumb_1_joint":
            phase = np.clip(
                closure_fraction / GRASP_THUMB_1_ADDUCTION_END, 0.0, 1.0
            )
            alpha = float(phase) * GRASP_THUMB_1_STRENGTH
        elif joint == "thumb_2_joint":
            phase = np.clip(
                (closure_fraction - GRASP_THUMB_2_FLEXION_START)
                / (1.0 - GRASP_THUMB_2_FLEXION_START),
                0.0,
                1.0,
            )
            alpha = float(phase) * GRASP_THUMB_2_STRENGTH
        else:
            alpha = closure_fraction * grasp_strength
        targets[joint] = PREGRASP_HAND[joint] * (1.0 - alpha) + closed * alpha
    return targets


def pregrasp_hand_targets(alpha: float) -> Dict[str, float]:
    """Interpolate the open approach hand into the hook at the pregrasp site."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return {
        joint: APPROACH_HAND[joint] * (1.0 - alpha) + target * alpha
        for joint, target in PREGRASP_HAND.items()
    }


def release_hand_targets(progress: float, grasp_strength: float) -> Dict[str, float]:
    """Disengage the thumb first, then fully straighten the four fingers.

    Reversing :func:`grasp_hand_targets` only returns to ``PREGRASP_HAND`` and therefore
    leaves the four fingers at the 0.48-rad hook. Release instead has its own path whose
    endpoint is the genuinely open ``APPROACH_HAND`` configuration.
    """
    progress = float(np.clip(progress, 0.0, 1.0))
    closed = grasp_hand_targets(1.0, grasp_strength)
    targets: Dict[str, float] = {}
    for joint, start in closed.items():
        if joint.startswith("thumb_"):
            alpha = float(np.clip(progress / 0.40, 0.0, 1.0))
        else:
            alpha = float(np.clip((progress - 0.20) / 0.80, 0.0, 1.0))
        targets[joint] = start * (1.0 - alpha) + APPROACH_HAND[joint] * alpha
    return targets


#: cuRobo's random-restart seed, kept fixed so planning is reproducible.
NOMINAL_IK_SEED = 1531

#: Process-wide cuRobo MotionGen instance. As in SIMPLE's G1 planner, the expensive CUDA
#: planning stack is built once and its collision world is updated for each episode.
_MOTION_GEN = None

#: Separate empty-world IK stack for the short contact-forming insertion.  Sharing the
#: approach MotionGen solver here would keep the door panel as an obstacle and forbid the
#: very contact this phase is meant to establish.
_GRASP_IK_SOLVER = None

#: The MC70 collision geometry does not change between episodes. It is consolidated into
#: one static-machine mesh and one door mesh so cuRobo needs two cache slots rather than
#: one slot for every convex piece in the MJCF.
_MC70_COLLISION_GEOMETRY = None

#: Match the G1 datagen planner: a dense 10 ms interpolated trajectory, 12 trajectory-
#: optimization seeds and up to 100 attempts (with cuRobo's graph fallback).
MOTION_GEN_INTERPOLATION_DT = 0.01
MOTION_GEN_TRAJOPT_SEEDS = 12
MOTION_GEN_MAX_ATTEMPTS = 100


class H2DoorOpeningController:
    """Runs the task against a live MuJoCo model: phases, commands, success.

    MuJoCo is stepped by the caller; this only writes actuator targets and the applied
    bias force, and reads state back. It never advances physics itself, and it never
    writes ``door_slide`` only for the two explicit mechanical stops represented by the
    task: pinned shut before opening and latched at the achieved open endpoint for cleanup.
    """

    def __init__(self, task: H2OpenCNCDoorTask, model, data, *, verbose: bool = True,
                 seed: int | None = None) -> None:
        import mujoco

        self.task, self.model, self.data = task, model, data
        self.seed = seed
        self.dr = task.dr_sample
        self.metrics: Dict[str, Any] = {}
        self._pull_samples: List[Dict[str, float]] = []
        self.grasp_quality: Dict[str, Any] = {}
        #: Latched: once the door passes the threshold it stays passed, even if the
        #: passive door settles slightly after the hand lets go.
        self.door_open_success = False
        self.door_position_at_success = 0.0
        #: Furthest the door ever reached. The peak is what the opening achieved; the final
        #: value is where the door was held after the in-place release.
        self.door_position_peak = 0.0
        self.door_position_after_release = 0.0
        self._release_chain_start: np.ndarray | None = None
        self._release_chain: np.ndarray | None = None
        self.home_target: np.ndarray | None = None
        self.home_started_time: float | None = None
        self.home_failure = ""
        self.cleanup_success = False
        self._release_started_time: float | None = None
        self._settled_since: float | None = None
        self._cleanup_contacts: List[str] = []
        self._cleanup_tracking: List[float] = []
        self.pregrasp_report: Dict[str, Any] = {}
        # MotionGen's seed is constant at every DR level. Episode variation should come
        # from the sampled task geometry, not from unrelated planning randomness.
        self.ik_seed = NOMINAL_IK_SEED
        self.config = task.config
        self.verbose = verbose

        self.phase = DoorPhase.INITIALIZE
        self.phase_started = 0.0
        self.phase_audit: Dict[str, Dict[str, str]] = {
            phase.name: {"status": "NOT RUN", "detail": ""}
            for phase in PHASE_AUDIT_ORDER
        }
        self.phase_audit[DoorPhase.INITIALIZE.name]["status"] = "RUNNING"
        self.opening_plan = None
        self.solver_success = False
        self.solver_message = ""
        self.failure_reason = ""

        # Start from the task's real neck rest pose, rather than rendering one frame at
        # zero and then slewing down. This value is captured below in ``_initial_head`` and
        # is therefore also the exact target used by RETURN_HOME.
        head_pitch_joint = model.joint("head_pitch_joint")
        head_pitch = float(np.clip(
            INITIAL_HEAD_PITCH,
            model.jnt_range[head_pitch_joint.id, 0],
            model.jnt_range[head_pitch_joint.id, 1],
        ))
        data.qpos[head_pitch_joint.qposadr[0]] = head_pitch
        data.qvel[head_pitch_joint.dofadr[0]] = 0.0
        data.actuator(H2Inspire.actuator_name("head_pitch_joint")).ctrl = head_pitch
        mujoco.mj_forward(model, data)

        self._door_qpos_address = int(model.joint(DOOR_JOINT).qposadr[0])
        self._door_dof_address = int(model.joint(DOOR_JOINT).dofadr[0])
        self._handle_site_id = int(model.site(HANDLE_SITE).id)
        handle_mesh_names = set(HANDLE_COLLISION_MESHES)
        self._handle_geom_ids = frozenset(
            geom_id for geom_id in range(model.ngeom)
            if int(model.geom_dataid[geom_id]) >= 0
            and mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_MESH, int(model.geom_dataid[geom_id])
            ) in handle_mesh_names
        )
        if not self._handle_geom_ids:
            raise RuntimeError("MC70 handle collision geometry is missing from the MuJoCo model")
        self._palm_geom_ids = frozenset(
            geom_id for geom_id in range(model.ngeom)
            if int(model.geom_dataid[geom_id]) >= 0
            and mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_MESH, int(model.geom_dataid[geom_id])
            ) == "right_palm_force_sensor"
        )
        if not self._palm_geom_ids:
            raise RuntimeError("Inspire palm collision geometry is missing from the MuJoCo model")
        self._gaze_site_id = int(model.site(HEAD_GAZE_TARGET).id)
        mount = H2Inspire.camera_mounts["eye_in_head"]
        self._head_camera_body_id = int(model.body(mount.parent_link).id)
        self._head_camera_offset = np.asarray(mount.position, dtype=float)
        self._head_pitch_joint_id = int(model.joint("head_pitch_joint").id)
        self._head_pitch_command = float(data.qpos[model.joint("head_pitch_joint").qposadr[0]])
        self._head_yaw_joint_id = int(model.joint("head_yaw_joint").id)
        self._head_yaw_command = float(data.qpos[model.joint("head_yaw_joint").qposadr[0]])
        self._initial_head = np.asarray(
            [self._head_pitch_command, self._head_yaw_command], dtype=float
        )
        self._cleanup_head_hold = self._initial_head.copy()
        self._home_head_start = self._initial_head.copy()
        self._initial_right_hand = {
            suffix: float(data.joint(f"right_{suffix}").qpos[0])
            for suffix in OPEN_HAND
        }
        self._home_hand_start = dict(self._initial_right_hand)
        self._initial_actuated = {
            name: float(data.joint(name).qpos[0]) for name in ACTUATED_JOINTS
        }
        #: Joints the return-home settle gate judges: everything this control law
        #: commands. The whole-body controller narrows it to the position-actuated
        #: upper body — its balancing legs sway forever by design and are never
        #: "returned home".
        self._settle_joints: Tuple[str, ...] = ACTUATED_JOINTS
        self._head_gaze: Dict[str, float] = {}
        self._door_joint_id = int(model.joint(DOOR_JOINT).id)
        self._door_body_id = int(model.body(DOOR_BODY).id)
        self._closed_door_position = float(data.qpos[self._door_qpos_address])
        self._door_open_limit = (
            float(model.jnt_range[self._door_joint_id, 1]) - self._closed_door_position
        )
        if self.config.opening_distance > self._door_open_limit + 1e-9:
            raise ValueError(
                f"opening target {self.config.opening_distance:.3f} m exceeds the MC70 "
                f"joint limit {self._door_open_limit:.3f} m"
            )
        self._door_latched_position: float | None = None
        self._opening_started = False
        self._opening_started_time: float | None = None

        # Right-hand finger bodies, for classifying the grasp contacts.
        self._finger_body_prefixes = tuple(
            f"right_{finger}_" for finger in ("thumb", "index", "middle", "ring", "little")
        )
        self._palm_bodies = {"right_wrist_yaw_link"}
        # Fingertip vs the rest of the finger, taken from the kinematic tree rather than
        # from link names: a finger body nothing is parented to is a distal link. Which
        # links a grasp loads is the difference between hooking a bar with the fingertips
        # and wrapping it, and the tree knows that for any hand.
        parents = {int(model.body_parentid[index]) for index in range(model.nbody)}
        finger_bodies = {
            index: name
            for index in range(model.nbody)
            if (name := mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, index)) is not None
            and name.startswith(self._finger_body_prefixes)
        }
        self._distal_bodies = frozenset(
            name for index, name in finger_bodies.items() if index not in parents
        )
        self._proximal_bodies = frozenset(
            name for index, name in finger_bodies.items() if index in parents
        )

        pose = task.layout.actors["robot"].pose
        self._pelvis_position = np.asarray(pose.position, dtype=float)
        self._pelvis_rotation = np.empty(9)
        mujoco.mju_quat2Mat(self._pelvis_rotation, np.asarray(pose.quaternion, dtype=float))
        self._pelvis_rotation = self._pelvis_rotation.reshape(3, 3)

        self._baseline = self._capture_baseline()
        self._apply_stiffness(PREGRASP_STIFFNESS_SCALE)
        self._configure_contacts()

        # Node 0 of the approach: the pose the scene was initialized to.
        self._approach_start = self._read_chain()
        self._scratch = None
        self._probe_data = None
        from simple.planning.casadi_kinematics import build_h2_opening_kinematics

        chain_limits = build_h2_opening_kinematics()
        self._chain_limits = (chain_limits.lower.copy(), chain_limits.upper.copy())
        self._approach_goal: np.ndarray | None = None
        self._approach_plan: np.ndarray | None = None
        self._grasp_plan: np.ndarray | None = None
        self._grasp_control: Dict[str, Any] | None = None
        self._mujoco = mujoco

    # -- setup -------------------------------------------------------------------------

    def _capture_baseline(self) -> _Baseline:
        actuator_ids, dof_addresses = [], []
        for joint_name in ACTION_JOINTS:
            actuator_ids.append(int(self.model.actuator(H2Inspire.actuator_name(joint_name)).id))
            dof_addresses.append(int(self.model.joint(joint_name).dofadr[0]))
        actuator_ids = np.asarray(actuator_ids, dtype=int)
        return _Baseline(
            joint_names=ACTION_JOINTS,
            actuator_ids=actuator_ids,
            dof_addresses=np.asarray(dof_addresses, dtype=int),
            gain=self.model.actuator_gainprm[actuator_ids, 0].copy(),
            bias_position=self.model.actuator_biasprm[actuator_ids, 1].copy(),
            bias_velocity=self.model.actuator_biasprm[actuator_ids, 2].copy(),
        )

    def _apply_stiffness(self, scale: float, joint_names: Tuple[str, ...] | None = None) -> None:
        """Set the compliant gains to ``scale`` times the baseline.

        Absolute, not incremental. Damping follows the square root of the stiffness so the
        actuators stay critically damped, which is what ``dampratio="1"`` gave them.
        """
        if scale <= 0.0:
            raise ValueError("Stiffness scale must be positive")
        damping_scale = float(np.sqrt(scale))
        for joint_name in joint_names or self._baseline.joint_names:
            index = self._baseline.joint_names.index(joint_name)
            actuator = int(self._baseline.actuator_ids[index])
            self.model.actuator_gainprm[actuator, 0] = self._baseline.gain[index] * scale
            self.model.actuator_biasprm[actuator, 1] = self._baseline.bias_position[index] * scale
            self.model.actuator_biasprm[actuator, 2] = (
                self._baseline.bias_velocity[index] * damping_scale
            )

    def _configure_contacts(self) -> None:
        """Make the door passive, then set up its guide and the finger contacts.

        The MC70 ships a position actuator on ``door_slide`` so the asset is usable on its
        own. This task must not have one: with it, ``ctrl = 0`` and kp 500 would hold the
        door shut against the hand and the "opening" would be a fight between two
        actuators rather than a grasp dragging a passive door. Zeroing its gain and bias
        makes it produce no force at all, which is what a door with no motor does.
        """
        import mujoco

        door_actuator = int(self.model.actuator(DOOR_ACTUATOR).id)
        self.model.actuator_gainprm[door_actuator, :] = 0.0
        self.model.actuator_biasprm[door_actuator, :] = 0.0
        self.data.ctrl[door_actuator] = 0.0

        self.model.dof_frictionloss[self._door_dof_address] = self.dr.door_frictionloss
        for geom_id in range(self.model.ngeom):
            body = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[geom_id])
            )
            if body is not None and body.startswith(self._finger_body_prefixes):
                self.model.geom_friction[geom_id, 0] = FINGER_FRICTION

    # -- reads -------------------------------------------------------------------------

    def _read_chain(self) -> np.ndarray:
        return np.asarray(
            [float(self.data.joint(name).qpos[0]) for name in OPENING_CHAIN], dtype=float
        )

    @staticmethod
    def _read_chain_from(data) -> np.ndarray:
        """Read the opening chain from either the live or the probe ``MjData``."""
        return np.asarray([float(data.joint(name).qpos[0]) for name in OPENING_CHAIN], dtype=float)

    @property
    def door_position(self) -> float:
        """Door travel from closed, metres."""
        return float(self.data.qpos[self._door_qpos_address]) - self._closed_door_position

    def _pelvis_frame(self) -> Tuple[np.ndarray, np.ndarray]:
        """The pelvis frame in world coordinates.

        The H2 MJCF merges ``pelvis`` into its world body, so there is no MuJoCo body to
        read it from -- but that is also why it can be taken from the layout: the base is
        welded to the frame SIMPLE attached the robot at and cannot move. Everything the
        planner produces is expressed in this frame, so it is resolved once here rather
        than assumed at each use site.
        """
        return self._pelvis_position, self._pelvis_rotation

    def handle_pose_in_pelvis(self) -> Tuple[np.ndarray, np.ndarray]:
        """The live handle frame expressed in the pelvis frame."""
        pelvis_position, pelvis_rotation = self._pelvis_frame()
        position = np.asarray(self.data.site_xpos[self._handle_site_id], dtype=float)
        rotation = np.asarray(self.data.site_xmat[self._handle_site_id], dtype=float).reshape(3, 3)
        return (
            pelvis_rotation.T @ (position - pelvis_position),
            pelvis_rotation.T @ rotation,
        )

    def door_opening_axis_in_pelvis(self) -> np.ndarray:
        """Unit door-opening direction in the pelvis frame.

        MuJoCo stores ``jnt_axis`` in the frame of the joint's own body and the MC70 door
        body is rotated, so the stored ``[1, 0, 0]`` is not the world direction;
        ``data.xaxis`` is the same axis already resolved to world. Positive ``door_slide``
        travel moves the door along ``+xaxis``, so this keeps the sign of a positive
        opening. A direction, so only the rotation applies.
        """
        joint_id = int(self.model.joint(DOOR_JOINT).id)
        _, pelvis_rotation = self._pelvis_frame()
        axis = pelvis_rotation.T @ np.asarray(self.data.xaxis[joint_id], dtype=float)
        norm = float(np.linalg.norm(axis))
        if norm == 0.0:
            raise ValueError(f"Degenerate {DOOR_JOINT} axis in the scene")
        return axis / norm

    def grasp_contact_count(self) -> int:
        """Right-hand contacts with the handle, not arbitrary points on the door."""
        return int(self._contact_detail(self.data)["contacts"])

    def hand_contact_detail(self) -> Dict[str, Any]:
        """Which right-hand links touch the handle, plus all hand/door penetration."""
        detail = self._contact_detail(self.data)
        return {
            "contacts": detail["contacts"],
            "palm_contacts": detail["palm_contacts"],
            "links": detail["links"],
            "digits": sorted(detail["digits"]),
            "penetration": detail["penetration"],
            "door_contacts": detail["door_contacts"],
        }

    def expected_opening_force(self) -> float:
        """Force the door resists an opening pull with, in newtons.

        Its own dry friction plus the viscous term at the rate the plan commands. Every
        statement about how hard the hand may push on the door is written against this, so
        the bounds follow ``door_frictionloss`` under randomization instead of being fixed.
        """
        dof = self._door_dof_address
        rate = (
            self.config.opening_distance + self.config.opening_overtravel
        ) / self.config.opening_duration
        return float(
            self.model.dof_frictionloss[dof] + self.model.dof_damping[dof] * rate
        )

    def grasp_wrench(self, data) -> Dict[str, Any]:
        """Net hand-to-handle contact wrench, and how the hand is carrying it.

        Forces come from ``mj_contactForce``, so these are the impulses the solver actually
        applied rather than a proxy for them. ``f_axial`` is the component along the door's
        own sliding DoF: the part of a grip that can move the door. Works on any ``MjData``,
        live or scratch.
        """
        import mujoco

        axis = np.asarray(data.xaxis[self._door_joint_id], dtype=float)
        wrench = np.zeros(3)
        force = np.zeros(6)
        normal = tangent = slip = 0.0
        distal = proximal = palm = 0
        thumb_normals: List[np.ndarray] = []
        finger_normals: List[np.ndarray] = []
        for index in range(data.ncon):
            contact = data.contact[index]
            names = [
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY,
                                  int(self.model.geom_bodyid[geom]))
                for geom in (contact.geom1, contact.geom2)
            ]
            if any(name is None for name in names) or DOOR_BODY not in names:
                continue
            door_is_first = names[0] == DOOR_BODY
            door_geom = contact.geom1 if door_is_first else contact.geom2
            if int(door_geom) not in self._handle_geom_ids:
                continue
            robot_geom = contact.geom2 if door_is_first else contact.geom1
            other = names[1] if door_is_first else names[0]
            is_finger = other.startswith(self._finger_body_prefixes)
            is_palm = int(robot_geom) in self._palm_geom_ids
            if not (is_finger or is_palm):
                continue
            mujoco.mj_contactForce(self.model, data, index, force)
            frame = np.asarray(contact.frame, dtype=float).reshape(3, 3)
            world = frame.T @ force[:3]
            if door_is_first:
                world = -world
            wrench += world
            normal += abs(float(force[0]))
            tangent += float(np.linalg.norm(force[1:3]))
            if other in self._distal_bodies:
                distal += 1
            elif other in self._proximal_bodies:
                proximal += 1
            elif is_palm:
                palm += 1
            direction = -frame[0] if door_is_first else frame[0]
            if other.startswith("right_thumb"):
                thumb_normals.append(direction)
            elif other.startswith(self._finger_body_prefixes):
                finger_normals.append(direction)
            slip = max(slip, self._contact_slip(data, other, contact))
        opposition = float("nan")
        if thumb_normals and finger_normals:
            thumb = np.mean(thumb_normals, axis=0)
            fingers = np.mean(finger_normals, axis=0)
            if np.linalg.norm(thumb) > 1e-9 and np.linalg.norm(fingers) > 1e-9:
                cosine = float(np.dot(thumb / np.linalg.norm(thumb),
                                      fingers / np.linalg.norm(fingers)))
                opposition = float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
        return {
            "f_axial": float(np.dot(wrench, axis)),
            "f_normal": normal,
            "f_tangent": tangent,
            "axial_ratio": abs(float(np.dot(wrench, axis))) / normal if normal > 1e-9 else 0.0,
            "distal_contacts": distal,
            "proximal_contacts": proximal,
            "palm_contacts": palm,
            "opposition_deg": opposition,
            "slip": slip,
        }

    def _contact_slip(self, data, body: str, contact) -> float:
        """Tangential speed of ``body`` relative to the door at a contact, in m/s."""
        import mujoco

        velocity = np.zeros(6)
        door = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY,
                                 int(self.model.body(body).id), velocity, 0)
        mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY,
                                 self._door_body_id, door, 0)
        relative = velocity[3:] - door[3:]
        normal = np.asarray(contact.frame, dtype=float).reshape(3, 3)[0]
        return float(np.linalg.norm(relative - float(np.dot(relative, normal)) * normal))

    def palm_handle_error(self) -> float:
        """Distance from the palm site to the handle site, metres."""
        palm = np.asarray(self.data.site("right_palm_site").xpos, dtype=float)
        handle = np.asarray(self.data.site_xpos[self._handle_site_id], dtype=float)
        return float(np.linalg.norm(palm - handle))

    def measure_grasp(self) -> Dict[str, Any]:
        """Structured grasp quality, evaluated once the closure has settled.

        A raw contact count is not enough: the same number can come from a fingertip
        brushing the panel or from four digits wrapped around the bar. The gate looks at
        which links touch, how many distinct digits, how deep, where the palm ended up,
        whether the torso is inside the planner's limits, and whether the door is still
        shut -- the last one because the optimizer's node 0 is the measured state.
        """
        detail = self.hand_contact_detail()
        wrench = self.grasp_wrench(self.data)
        opening_force = self.expected_opening_force()
        axial_limit = AXIAL_PRELOAD_MARGIN * opening_force
        chain = self._read_chain()
        lower, upper = self._chain_limits
        waist = {name: float(chain[OPENING_CHAIN.index(name)])
                 for name in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")}
        speed = float(np.max(np.abs([self.data.joint(n).qvel[0] for n in OPENING_CHAIN])))

        reasons = []
        if detail["contacts"] < GRASP_MIN_CONTACTS:
            reasons.append(f"only {detail['contacts']} hand/handle contacts")
        if len(detail["digits"]) < GRASP_MIN_DIGITS:
            reasons.append(f"only {len(detail['digits'])} digits in contact")
        if detail["palm_contacts"] < GRASP_MIN_PALM_CONTACTS:
            reasons.append("no palm/handle contact")
        if detail["penetration"] < -GRASP_MAX_PENETRATION:
            reasons.append(f"penetration {detail['penetration'] * 1e3:.1f} mm")
        palm_error = self.palm_handle_error()
        if palm_error > GRASP_MAX_PALM_ERROR:
            reasons.append(f"palm {palm_error:.3f} m from the handle")
        outside = [name for name, value in zip(OPENING_CHAIN, chain)
                   if value < lower[OPENING_CHAIN.index(name)]
                   or value > upper[OPENING_CHAIN.index(name)]]
        if outside:
            reasons.append(f"joints outside the planner limits: {outside}")
        if abs(self.door_position) > GRASP_MAX_DOOR_CREEP:
            reasons.append(f"door already moved {self.door_position:.4f} m")
        # The door is still pinned here, so its position says nothing about how hard the
        # hand is pushing it. This is the check that does.
        if abs(wrench["f_axial"]) > axial_limit:
            reasons.append(
                f"axial preload {wrench['f_axial']:+.2f} N exceeds {axial_limit:.2f} N"
            )

        return {
            "accepted": not reasons, "reasons": reasons, **detail, **wrench,
            "palm_handle_error": palm_error, "waist": waist,
            "settled_speed": speed, "door_position": self.door_position,
            "axial_limit": axial_limit, "opening_force": opening_force,
            "chain": [float(v) for v in chain],
        }

    # -- commands ----------------------------------------------------------------------

    def head_gaze_report(self) -> Dict[str, float]:
        """Where the head camera is pointing and where the target actually is.

        Angles are in the camera's own frame (SIMPLE convention: +X forward, +Y left,
        +Z up), so ``elevation`` and ``azimuth`` are the residual pointing errors: zero
        means the target is dead centre.
        """
        target = np.asarray(self.data.site_xpos[self._gaze_site_id], dtype=float)
        rotation = np.asarray(self.data.xmat[self._head_camera_body_id],
                              dtype=float).reshape(3, 3)
        camera = (np.asarray(self.data.xpos[self._head_camera_body_id], dtype=float)
                  + rotation @ self._head_camera_offset)
        local = rotation.T @ (target - camera)
        return {
            "elevation": float(np.arctan2(local[2], float(np.hypot(local[0], local[1])))),
            "azimuth": float(np.arctan2(local[1], local[0])),
            "distance": float(np.linalg.norm(local)),
            "pitch_command": self._head_pitch_command,
            "pitch_actual": float(
                self.data.qpos[self.model.jnt_qposadr[self._head_pitch_joint_id]]
            ),
            "yaw_command": self._head_yaw_command,
            "yaw_actual": float(
                self.data.qpos[self.model.jnt_qposadr[self._head_yaw_joint_id]]
            ),
        }

    def _command_head(self) -> None:
        """Aim the head at the gaze target by moving the neck, not the image.

        Closed loop on the camera's own pointing error rather than a precomputed angle:
        the target rides on the door and the door moves, so the head keeps following it
        through the opening. Pitch is rate-limited so the motion is a head turn rather
        than a step, and clipped to the joint's own range.
        """
        report = self.head_gaze_report()
        self._head_gaze = report
        # +pitch pitches the head down, so a target below the optical axis (a negative
        # elevation) needs more of it.
        # Corrections are referred to the joint's *measured* angle, not to the last command.
        # Referring them to the command turns the loop into an integrator in front of a
        # lagging joint, which does not settle: the command winds past the joint, the joint
        # overshoots, and the pair limit-cycles at a few tenths of a rad/s indefinitely.
        # Measured that way the head never came to rest and its reaction torques held the
        # waist above the return-home settle threshold, timing the episode out.
        limit = HEAD_GAZE_RATE * float(self.model.opt.timestep)
        if abs(report["elevation"]) > HEAD_GAZE_DEADBAND:
            lower, upper = self.model.jnt_range[self._head_pitch_joint_id]
            desired = float(np.clip(report["pitch_actual"] - report["elevation"],
                                    float(lower), float(upper)))
            self._head_pitch_command += float(
                np.clip(desired - self._head_pitch_command, -limit, limit)
            )
        self.data.actuator(H2Inspire.actuator_name("head_pitch_joint")).ctrl = \
            self._head_pitch_command
        # Yaw, the same way: a target to the robot's right is a negative azimuth in the
        # camera frame and needs a negative yaw to bring it back to centre.
        yaw = 0.0
        if HEAD_GAZE_COMMAND_YAW:
            if abs(report["azimuth"]) > HEAD_GAZE_DEADBAND:
                lower, upper = self.model.jnt_range[self._head_yaw_joint_id]
                wanted = float(np.clip(report["yaw_actual"] + report["azimuth"],
                                       float(lower), float(upper)))
                self._head_yaw_command += float(
                    np.clip(wanted - self._head_yaw_command, -limit, limit)
                )
            yaw = self._head_yaw_command
        self.data.actuator(H2Inspire.actuator_name("head_yaw_joint")).ctrl = yaw

    def _command_head_pose(self, pose: np.ndarray) -> None:
        """Command an explicit neck pose during cleanup, without gaze feedback."""
        self._head_pitch_command = float(pose[0])
        self._head_yaw_command = float(pose[1])
        self.data.actuator(H2Inspire.actuator_name("head_pitch_joint")).ctrl = \
            self._head_pitch_command
        self.data.actuator(H2Inspire.actuator_name("head_yaw_joint")).ctrl = \
            self._head_yaw_command

    def _command_chain(self, positions: np.ndarray) -> None:
        for name, value in zip(OPENING_CHAIN, positions):
            self.data.actuator(H2Inspire.actuator_name(name)).ctrl = float(value)

    def _command_right_hand(self, targets: Dict[str, float]) -> None:
        """Only the six master joints are ever commanded; the mimics are MuJoCo's."""
        for suffix, value in targets.items():
            self.data.actuator(H2Inspire.actuator_name(f"right_{suffix}")).ctrl = float(value)

    def _grasp_ik_solver(self):
        """Return the self-collision-aware, empty-world IK used only for insertion."""
        global _GRASP_IK_SOLVER

        import copy

        from curobo.types.base import TensorDeviceType
        from curobo.types.robot import RobotConfig
        from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig

        if _GRASP_IK_SOLVER is None:
            tensor_args = TensorDeviceType()
            grasp_config = copy.deepcopy(H2Inspire.curobo_robot_cfg())
            locked = grasp_config["kinematics"]["lock_joints"]
            # MotionGen uses the open hand committed in the YAML.  Insertion is a
            # separate cuRobo stack because by then MuJoCo has formed PREGRASP_HAND.
            # The distal joints reproduce the Inspire equality-constraint ratio.
            for digit in ("index", "middle", "ring", "little"):
                master = float(PREGRASP_HAND[f"{digit}_1_joint"])
                locked[f"right_{digit}_1_joint"] = master
                locked[f"right_{digit}_2_joint"] = 1.0843 * master
            robot_config = RobotConfig.from_dict(grasp_config, tensor_args)
            _GRASP_IK_SOLVER = IKSolver(IKSolverConfig.load_from_robot_config(
                robot_config,
                world_model=None,
                tensor_args=tensor_args,
                num_seeds=GRASP_IK_SEEDS,
                position_threshold=GRASP_IK_POSITION_THRESHOLD,
                rotation_threshold=GRASP_IK_ROTATION_THRESHOLD,
                self_collision_check=True,
                self_collision_opt=True,
                regularization=True,
                seed=NOMINAL_IK_SEED,
                use_cuda_graph=False,
            ))
        return _GRASP_IK_SOLVER

    def _plan_grasp_insertion(self, data) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Solve a straight Cartesian palm insertion from the measured physical state.

        The direction is fixed once, at the beginning of grasp acquisition, from the
        measured palm position directly to the live selected point halfway between the
        handle centre and the door. Orientation is the orientation actually reached after
        MotionGen.
        Consecutive IK problems are warm-started from the preceding solution, producing a
        joint path along that Cartesian line with the complete CNC absent from the cuRobo
        world. The target is intentionally inside the bar: if a deeper waypoint has no IK,
        the last valid waypoint is retained and MuJoCo contact terminates its execution.
        """
        import mujoco
        import torch
        from curobo.types.base import TensorDeviceType
        from curobo.types.math import Pose as CuroboPose

        pelvis_position, pelvis_rotation = self._pelvis_frame()
        palm_site = data.site("right_palm_site")
        palm_position = pelvis_rotation.T @ (
            np.asarray(palm_site.xpos, dtype=float) - pelvis_position
        )
        palm_rotation = pelvis_rotation.T @ np.asarray(
            palm_site.xmat, dtype=float
        ).reshape(3, 3)

        handle_world = np.asarray(data.site_xpos[self._handle_site_id], dtype=float)
        handle_rotation_world = np.asarray(
            data.site_xmat[self._handle_site_id], dtype=float
        ).reshape(3, 3)
        handle_position = pelvis_rotation.T @ (handle_world - pelvis_position)
        handle_rotation = pelvis_rotation.T @ handle_rotation_world
        selected_handle_position = handle_position + self.dr.grasp_height * handle_rotation[:, 2]
        grasp_target_position = (
            selected_handle_position
            + GRASP_TARGET_TOWARD_DOOR * handle_rotation[:, 0]
        )

        displacement = grasp_target_position - palm_position
        distance = float(np.linalg.norm(displacement))
        if distance <= 1e-9:
            raise RuntimeError("cannot define grasp insertion direction: palm is at grasp target")

        # Correct both the frontal and lateral pregrasp offsets. The door is pinned during
        # acquisition, so this is a contact-forming motion rather than part of the passive
        # opening trajectory. MuJoCo, not a geometric clearance, decides where it stops.
        direction = displacement / distance
        travel = max(0.0, distance - self.config.grasp_palm_clearance)

        start_chain = self._read_chain_from(data)
        if travel <= 1e-9:
            return start_chain[None, :], {
                "points": 1,
                "start_distance": distance,
                "target": "handle_door_midpoint",
                "target_toward_door": GRASP_TARGET_TOWARD_DOOR,
                "travel": 0.0,
                "clearance": self.config.grasp_palm_clearance,
                "direction": direction.tolist(),
                "world_collision": False,
                "cnc_collision_excluded": True,
                "self_collision": True,
            }

        solver = self._grasp_ik_solver()
        joint_names = list(solver.joint_names)
        chain_index = {name: index for index, name in enumerate(OPENING_CHAIN)}
        missing = [name for name in joint_names if name not in chain_index]
        if missing:
            raise RuntimeError(f"grasp IK returned joints outside the H2 opening chain: {missing}")

        quaternion = np.empty(4, dtype=float)
        mujoco.mju_mat2Quat(quaternion, palm_rotation.reshape(-1))
        tensor_args = TensorDeviceType()
        current = np.asarray(
            [start_chain[chain_index[name]] for name in joint_names], dtype=np.float32
        )
        trajectory = [start_chain.copy()]

        torch.manual_seed(self.ik_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.ik_seed)
        waypoint_count = max(1, int(self.config.grasp_insertion_waypoints))
        failed_waypoint: int | None = None
        for waypoint_index, fraction in enumerate(
            np.linspace(0.0, 1.0, waypoint_count + 1)[1:], start=1
        ):
            position = palm_position + float(fraction) * travel * direction
            goal = CuroboPose(
                position=torch.tensor(
                    [position.tolist()], device=tensor_args.device, dtype=torch.float32
                ),
                quaternion=torch.tensor(
                    [quaternion.tolist()], device=tensor_args.device, dtype=torch.float32
                ),
            )
            current_tensor = torch.tensor(
                current, device=tensor_args.device, dtype=torch.float32
            )
            result = solver.solve_single(
                goal,
                retract_config=current_tensor.unsqueeze(0),
                seed_config=current_tensor.view(1, 1, -1),
                return_seeds=4,
                num_seeds=GRASP_IK_SEEDS,
            )
            success = result.success[0].detach().cpu().numpy().astype(bool)
            if not bool(np.any(success)):
                # The requested endpoint lies inside the bar and need not itself be
                # reachable. Preserve the deepest continuous prefix: physics will stop it
                # on contact and closure can finish from the measured pose.
                failed_waypoint = waypoint_index
                break
            solutions = result.solution[0].detach().cpu().numpy()[success]
            current = solutions[int(np.argmin(np.linalg.norm(solutions - current, axis=1)))]
            full_chain = trajectory[-1].copy()
            for joint_index, name in enumerate(joint_names):
                full_chain[chain_index[name]] = float(current[joint_index])
            trajectory.append(full_chain)

        solved_waypoints = len(trajectory) - 1
        if solved_waypoints == 0:
            raise RuntimeError(
                "cuRobo found no IK for the first grasp insertion waypoint toward "
                "the handle-door midpoint"
            )
        solved_fraction = solved_waypoints / waypoint_count
        endpoint_distance = max(0.0, distance - solved_fraction * travel)
        return np.asarray(trajectory), {
            "points": len(trajectory),
            "start_distance": distance,
            "target": "handle_door_midpoint",
            "target_toward_door": GRASP_TARGET_TOWARD_DOOR,
            "travel": travel,
            "clearance": self.config.grasp_palm_clearance,
            "solved_waypoints": solved_waypoints,
            "requested_waypoints": waypoint_count,
            "failed_waypoint": failed_waypoint,
            "solved_fraction": solved_fraction,
            "planned_endpoint_distance": endpoint_distance,
            "direction": direction.tolist(),
            "world_collision": False,
            "cnc_collision_excluded": True,
            "self_collision": True,
        }

    def _plan_grasp_followthrough(self, data) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Solve one 5 mm palm target from the measured insertion endpoint.

        This is deliberately a separate IK target rather than an extrapolation in joint
        space. It keeps the palm orientation reached by the approach and points directly
        from the live palm site to the height-randomized handle-door midpoint. As for
        insertion, the CNC is absent from the cuRobo world while robot self-collision
        remains active; MuJoCo contacts decide how much of the command can physically be
        executed.
        """
        import mujoco
        import torch
        from curobo.types.base import TensorDeviceType
        from curobo.types.math import Pose as CuroboPose

        pelvis_position, pelvis_rotation = self._pelvis_frame()
        palm_site = data.site("right_palm_site")
        palm_position = pelvis_rotation.T @ (
            np.asarray(palm_site.xpos, dtype=float) - pelvis_position
        )
        palm_rotation = pelvis_rotation.T @ np.asarray(
            palm_site.xmat, dtype=float
        ).reshape(3, 3)

        handle_world = np.asarray(data.site_xpos[self._handle_site_id], dtype=float)
        handle_rotation_world = np.asarray(
            data.site_xmat[self._handle_site_id], dtype=float
        ).reshape(3, 3)
        handle_position = pelvis_rotation.T @ (handle_world - pelvis_position)
        handle_rotation = pelvis_rotation.T @ handle_rotation_world
        selected_handle_position = handle_position + self.dr.grasp_height * handle_rotation[:, 2]
        grasp_target_position = (
            selected_handle_position
            + GRASP_TARGET_TOWARD_DOOR * handle_rotation[:, 0]
        )

        displacement = grasp_target_position - palm_position
        distance = float(np.linalg.norm(displacement))
        if distance <= 1e-9:
            raise RuntimeError("cannot define grasp follow-through: palm is at grasp target")
        direction = displacement / distance
        travel = min(GRASP_CLOSURE_FOLLOWTHROUGH, distance)
        target_position = palm_position + travel * direction

        solver = self._grasp_ik_solver()
        joint_names = list(solver.joint_names)
        chain_index = {name: index for index, name in enumerate(OPENING_CHAIN)}
        missing = [name for name in joint_names if name not in chain_index]
        if missing:
            raise RuntimeError(
                f"grasp follow-through IK returned joints outside the H2 opening chain: {missing}"
            )

        start_chain = self._read_chain_from(data)
        current = np.asarray(
            [start_chain[chain_index[name]] for name in joint_names], dtype=np.float32
        )
        quaternion = np.empty(4, dtype=float)
        mujoco.mju_mat2Quat(quaternion, palm_rotation.reshape(-1))
        tensor_args = TensorDeviceType()
        goal = CuroboPose(
            position=torch.tensor(
                [target_position.tolist()], device=tensor_args.device, dtype=torch.float32
            ),
            quaternion=torch.tensor(
                [quaternion.tolist()], device=tensor_args.device, dtype=torch.float32
            ),
        )
        current_tensor = torch.tensor(current, device=tensor_args.device, dtype=torch.float32)
        torch.manual_seed(self.ik_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.ik_seed)
        result = solver.solve_single(
            goal,
            retract_config=current_tensor.unsqueeze(0),
            seed_config=current_tensor.view(1, 1, -1),
            return_seeds=4,
            num_seeds=GRASP_IK_SEEDS,
        )
        success = result.success[0].detach().cpu().numpy().astype(bool)
        if not bool(np.any(success)):
            raise RuntimeError(
                f"cuRobo found no IK for the {travel * 1e3:.1f} mm grasp follow-through"
            )
        solutions = result.solution[0].detach().cpu().numpy()[success]
        solution = solutions[int(np.argmin(np.linalg.norm(solutions - current, axis=1)))]
        target_chain = start_chain.copy()
        for joint_index, name in enumerate(joint_names):
            target_chain[chain_index[name]] = float(solution[joint_index])

        return target_chain, {
            "requested_travel": GRASP_CLOSURE_FOLLOWTHROUGH,
            "planned_travel": travel,
            "start_distance": distance,
            "target": "handle_door_midpoint",
            "target_toward_door": GRASP_TARGET_TOWARD_DOOR,
            "direction": direction.tolist(),
            "orientation_fixed": True,
            "world_collision": False,
            "cnc_collision_excluded": True,
            "self_collision": True,
            "active": True,
            "stop_reason": "",
        }

    @staticmethod
    def _new_grasp_control() -> Dict[str, Any]:
        """Mutable state for palm acquisition followed by finger closure."""
        return {
            "stage": "seek_palm",
            "progress": 0.0,
            "last_elapsed": 0.0,
            "palm_contact_since": None,
            "endpoint_since": None,
            "had_palm_contact": False,
            "closure_started": None,
            "hold_chain": None,
            "followthrough_chain": None,
            "followthrough_active": False,
            "followthrough_report": {},
            "failed": False,
            "stop_reason": "",
        }

    def _abort_or_force_grasp_closure(
        self, control: Dict[str, Any], data, elapsed: float, reason: str
    ) -> str:
        """Apply a real acquisition failure or the temporary visual-debug fallback."""
        control["hold_chain"] = self._read_chain_from(data)
        control["followthrough_chain"] = control["hold_chain"].copy()
        control["followthrough_active"] = False
        if CONTINUE_AFTER_DIAGNOSTIC_FAILURE:
            control["stage"] = "close"
            control["closure_started"] = float(elapsed)
            control["failed"] = False
            control["stop_reason"] = "debug bypass: " + reason
        else:
            control["stage"] = "failed"
            control["failed"] = True
            control["stop_reason"] = reason
        return str(control["stop_reason"])

    def _grasp_phase_targets(
        self,
        plan: np.ndarray,
        elapsed: float,
        data,
        control: Dict[str, Any],
    ) -> Tuple[np.ndarray, Dict[str, float], str]:
        """Seek stable palm contact with the hook hand, then close the fingers."""
        elapsed = max(0.0, float(elapsed))
        dt = max(0.0, elapsed - float(control["last_elapsed"]))
        control["last_elapsed"] = elapsed
        detail = self._contact_detail(data)
        event = ""

        if control["stage"] == "seek_palm":
            # Safety applies during free insertion. Finger contacts are deliberately not a
            # terminal condition: they hold the hook and the goal is the dedicated palm pad.
            if detail["penetration"] < -GRASP_CONTACT_STOP_PENETRATION:
                event = self._abort_or_force_grasp_closure(
                    control,
                    data,
                    elapsed,
                    f"penetration {detail['penetration'] * 1e3:.1f} mm before palm contact",
                )
            elif detail["contacts"]:
                axial_limit = GRASP_ACQUISITION_AXIAL_FORCE_LIMIT
                axial_force = abs(float(self.grasp_wrench(data)["f_axial"]))
                if axial_force > axial_limit:
                    event = self._abort_or_force_grasp_closure(
                        control,
                        data,
                        elapsed,
                        f"axial force {axial_force:.2f} N before stable palm contact",
                    )

            if control["stage"] == "seek_palm" and detail["palm_contacts"]:
                # Freeze insertion on the first *palm-mesh* contact. The fingers remain in
                # PREGRASP_HAND until the contact survives the dwell.
                if control["palm_contact_since"] is None:
                    control["palm_contact_since"] = elapsed
                    control["endpoint_since"] = None
                    control["had_palm_contact"] = True
                    event = "palm/handle touch pause"
                elif elapsed - float(control["palm_contact_since"]) >= GRASP_CONTACT_DWELL:
                    control["stage"] = "close"
                    control["closure_started"] = elapsed
                    # Hold what physics actually reached, not the possibly penetrating IK
                    # command that produced contact.
                    control["hold_chain"] = self._read_chain_from(data)
                    control["followthrough_chain"] = control["hold_chain"].copy()
                    control["followthrough_active"] = False
                    control["followthrough_report"] = {
                        "active": False,
                        "stop_reason": "skipped: palm contact already persistent",
                    }
                    control["stop_reason"] = (
                        f"persistent palm/handle contact for {GRASP_CONTACT_DWELL:.3f} s"
                    )
                    event = control["stop_reason"]
            elif control["stage"] == "seek_palm":
                if control["palm_contact_since"] is not None:
                    event = (
                        "transient palm contact lost; resuming at "
                        f"{GRASP_CONTACT_RESUME_RATE:.2f} rate"
                    )
                control["palm_contact_since"] = None
                rate = GRASP_CONTACT_RESUME_RATE if control["had_palm_contact"] else 1.0
                control["progress"] = min(
                    1.0,
                    float(control["progress"])
                    + rate * dt / self.config.grasp_insertion_duration,
                )
                if control["progress"] >= 1.0:
                    if control["endpoint_since"] is None:
                        control["endpoint_since"] = elapsed
                        event = "insertion endpoint commanded; waiting for palm contact"
                    elif elapsed - float(control["endpoint_since"]) >= GRASP_PALM_CONTACT_TIMEOUT:
                        # The centre attraction point can lie beyond cuRobo's reachable
                        # set, and the palm site's origin cannot physically enter the bar.
                        # Once the deepest valid command has settled, finish the enveloping
                        # closure from the pose MuJoCo actually reached.
                        control["stage"] = "close"
                        control["closure_started"] = elapsed
                        control["hold_chain"] = self._read_chain_from(data)
                        control["failed"] = False
                        try:
                            followthrough, report = self._plan_grasp_followthrough(data)
                            control["followthrough_chain"] = followthrough
                            control["followthrough_active"] = True
                            control["followthrough_report"] = report
                            control["stop_reason"] = (
                                "deepest reachable insertion endpoint settled; closing "
                                f"with {GRASP_CLOSURE_FOLLOWTHROUGH * 1e3:.1f} mm follow-through"
                            )
                        except RuntimeError as error:
                            # This refinement must not discard an otherwise usable grasp.
                            # Close exactly as before and retain the reason in diagnostics.
                            control["followthrough_chain"] = control["hold_chain"].copy()
                            control["followthrough_active"] = False
                            control["followthrough_report"] = {
                                "active": False,
                                "stop_reason": f"IK unavailable: {error}",
                            }
                            control["stop_reason"] = (
                                "deepest reachable insertion endpoint settled; "
                                "follow-through unavailable, closing in place"
                            )
                        event = str(control["stop_reason"])

        if control["stage"] == "close":
            assert control["closure_started"] is not None
            closure_fraction = float(np.clip(
                (elapsed - float(control["closure_started"])) / self.config.grasp_duration,
                0.0,
                1.0,
            ))
            if control["followthrough_active"]:
                if detail["palm_contacts"]:
                    measured = self._read_chain_from(data)
                    control["hold_chain"] = measured
                    control["followthrough_chain"] = measured.copy()
                    control["followthrough_active"] = False
                    control["followthrough_report"].update({
                        "active": False,
                        "executed_fraction": closure_fraction,
                        "stop_reason": "palm/handle contact",
                    })
                    event = "grasp follow-through stopped on palm/handle contact"
                elif detail["penetration"] < -GRASP_CONTACT_STOP_PENETRATION:
                    measured = self._read_chain_from(data)
                    control["hold_chain"] = measured
                    control["followthrough_chain"] = measured.copy()
                    control["followthrough_active"] = False
                    control["followthrough_report"].update({
                        "active": False,
                        "executed_fraction": closure_fraction,
                        "stop_reason": f"penetration {detail['penetration'] * 1e3:.1f} mm",
                    })
                    event = "grasp follow-through stopped on penetration limit"
            start = np.asarray(control["hold_chain"], dtype=float)
            target = control["followthrough_chain"]
            if control["followthrough_active"] and target is not None:
                chain = (1.0 - closure_fraction) * start + closure_fraction * np.asarray(
                    target, dtype=float
                )
            else:
                chain = start
            hand = grasp_hand_targets(closure_fraction, self.config.grasp_strength)
        elif control["stage"] == "failed":
            chain = np.asarray(control["hold_chain"], dtype=float)
            hand = PREGRASP_HAND
        else:
            chain = self._trajectory_sample(plan, float(control["progress"]))
            hand = PREGRASP_HAND

        return chain, hand, event

    def _pregrasp_target_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        """A horizontal right-hand palm pose in front of the handle, in the pelvis frame.

        SIMPLE's ``door_handle_site`` has +X out of the door's operating face (toward the
        robot), +Y opposite the opening travel, and +Z along the bar. In the Inspire palm
        frame +Y follows the extended fingers and the fingers curl toward +Z, so the target
        points the fingers at the machine, the palm to the robot's left, and the palm's +X
        axis up along the bar.
        """
        handle_position, handle_rotation = self.handle_pose_in_pelvis()
        toward_robot = handle_rotation[:, 0]
        robot_left = -handle_rotation[:, 1]
        vertical = handle_rotation[:, 2]

        palm_y = -toward_robot / np.linalg.norm(toward_robot)
        palm_x = vertical - palm_y * float(np.dot(vertical, palm_y))
        palm_x /= np.linalg.norm(palm_x)
        palm_z = np.cross(palm_x, palm_y)
        palm_z /= np.linalg.norm(palm_z)
        rotation = np.column_stack((palm_x, palm_y, palm_z))

        offset = self.dr.standoff * toward_robot - PREGRASP_RIGHT_OFFSET * robot_left
        # Roll the hand around the bar. Position and orientation turn together, so the palm
        # keeps facing the handle and only the contact geometry on the cylinder changes.
        about_bar = _axis_rotation(vertical, PREGRASP_BAR_ANGLE)
        position = (
            handle_position
            + about_bar @ offset
            # Grasp height rides the bar's own axis, so it stays on the handle whatever the
            # base placement is.
            + self.dr.grasp_height * vertical
        )
        return position, about_bar @ rotation

    @staticmethod
    def _load_mc70_collision_geometry() -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Load and consolidate the MC70's convex collision pieces by moving body.

        The source OBJ vertices are expressed in the corresponding MJCF body frame. The
        body's live pose is supplied separately when the cuRobo world is built, so the
        same cached vertices work for every randomized robot placement and door position.
        The handle pieces are deliberately omitted: touching the handle is the terminal
        condition of the approach, not an obstacle violation. MuJoCo remains responsible
        for validating that allowed contact and for rejecting contact with the door panel.
        """
        global _MC70_COLLISION_GEOMETRY
        if _MC70_COLLISION_GEOMETRY is not None:
            return _MC70_COLLISION_GEOMETRY

        import trimesh
        from simple.utils import resolve_data_path

        root = Path(resolve_data_path("assets/mc70"))
        handle_names = set(HANDLE_COLLISION_MESHES)
        groups = {
            STATIC_BODY: sorted((root / "mc70_static").glob("mc70_static_collision_*.obj")),
            DOOR_BODY: [
                path for path in sorted(
                    (root / "mc70_door").glob("mc70_door_collision_*.obj")
                )
                if path.stem not in handle_names
            ],
        }
        geometry: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for body, paths in groups.items():
            if not paths:
                raise RuntimeError(f"no MC70 collision meshes found for {body}")
            pieces = [trimesh.load_mesh(path, process=False) for path in paths]
            combined = trimesh.util.concatenate(pieces)
            geometry[body] = (
                np.asarray(combined.vertices, dtype=np.float32),
                np.asarray(combined.faces, dtype=np.int32),
            )
        _MC70_COLLISION_GEOMETRY = geometry
        return geometry

    def _body_pose_in_pelvis(self, body_name: str) -> List[float]:
        """Return a live MuJoCo body pose in cuRobo's pelvis frame, as ``xyz+wxyz``."""
        world_position = np.asarray(self.data.body(body_name).xpos, dtype=float)
        world_rotation = np.asarray(self.data.body(body_name).xmat, dtype=float).reshape(3, 3)
        pelvis_position, pelvis_rotation = self._pelvis_frame()
        position = pelvis_rotation.T @ (world_position - pelvis_position)
        rotation = pelvis_rotation.T @ world_rotation
        quaternion = np.empty(4, dtype=float)
        self._mujoco.mju_mat2Quat(quaternion, rotation.reshape(-1))
        return np.concatenate((position, quaternion)).tolist()

    def _motion_gen_world(self):
        """Build the current two-body MC70 collision world for cuRobo MotionGen."""
        from curobo.geom.types import Mesh, WorldConfig

        geometry = self._load_mc70_collision_geometry()
        meshes = []
        for body_name in (STATIC_BODY, DOOR_BODY):
            vertices, faces = geometry[body_name]
            meshes.append(Mesh(
                name=f"h2_door_{body_name}",
                pose=self._body_pose_in_pelvis(body_name),
                vertices=vertices,
                faces=faces,
            ))
        return WorldConfig(mesh=meshes)

    def _motion_gen(self):
        """Return the G1-style cuRobo MotionGen stack with the live MC70 world loaded."""
        global _MOTION_GEN

        import torch
        from curobo.geom.types import WorldConfig
        from curobo.types.base import TensorDeviceType
        from curobo.types.robot import RobotConfig
        from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig

        if _MOTION_GEN is None:
            tensor_args = TensorDeviceType()
            robot_config = RobotConfig.from_dict(H2Inspire.curobo_robot_cfg(), tensor_args)
            _MOTION_GEN = MotionGen(MotionGenConfig.load_from_robot_config(
                robot_config,
                world_model=WorldConfig(),
                tensor_args=tensor_args,
                num_trajopt_seeds=MOTION_GEN_TRAJOPT_SEEDS,
                interpolation_dt=MOTION_GEN_INTERPOLATION_DT,
                interpolation_steps=1000,
                collision_cache={"obb": 1, "mesh": 2},
                collision_activation_distance=torch.tensor(
                    [0.01], device=tensor_args.device, dtype=torch.float32
                ),
                cspace_threshold=0.005,
                ik_opt_iters=200,
                grad_trajopt_iters=200,
                self_collision_check=True,
                self_collision_opt=True,
                use_cuda_graph=False,
            ))
        _MOTION_GEN.update_world(self._motion_gen_world())
        return _MOTION_GEN

    def plan_approach(self) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """Plan to the Cartesian pregrasp with the same MotionGen flow used by G1.

        Reachability is not solved in a separate IK stage. MotionGen receives the current
        joint state and the palm pose, runs its own collision-aware IK, then optimizes the
        complete approach trajectory. The endpoint branch is therefore the branch that the
        motion planner actually found reachable from the current state.
        """
        import mujoco
        import torch
        from curobo.types.base import TensorDeviceType
        from curobo.types.math import Pose as CuroboPose
        from curobo.types.state import JointState
        from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig

        motion_gen = self._motion_gen()
        joint_names = list(motion_gen.joint_names)
        chain_index = {name: index for index, name in enumerate(OPENING_CHAIN)}
        missing = [name for name in joint_names if name not in chain_index]
        if missing:
            raise RuntimeError(f"MotionGen returned joints outside the H2 opening chain: {missing}")

        start_chain = self._approach_start
        start = np.asarray([start_chain[chain_index[name]] for name in joint_names], dtype=np.float32)
        tensor_args = TensorDeviceType()
        start_state = JointState.from_position(
            tensor_args.to_device(torch.from_numpy(start).unsqueeze(0)), joint_names=joint_names
        )

        goal_position, goal_rotation = self._pregrasp_target_pose()
        goal_quaternion = np.empty(4, dtype=float)
        mujoco.mju_mat2Quat(goal_quaternion, goal_rotation.reshape(-1))
        goal_pose = CuroboPose(
            position=torch.tensor(
                [goal_position.tolist()], device=tensor_args.device, dtype=torch.float32
            ),
            quaternion=torch.tensor(
                [goal_quaternion.tolist()], device=tensor_args.device, dtype=torch.float32
            ),
        )

        torch.manual_seed(self.ik_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.ik_seed)
        result = motion_gen.plan_single(
            start_state,
            goal_pose,
            plan_config=MotionGenPlanConfig(
                enable_finetune_trajopt=True,
                num_trajopt_seeds=MOTION_GEN_TRAJOPT_SEEDS,
                max_attempts=MOTION_GEN_MAX_ATTEMPTS,
            ),
        )
        if not bool(result.success.item()):
            raise RuntimeError(f"cuRobo MotionGen found no approach trajectory ({result.status})")

        last_value = result.path_buffer_last_tstep[0]
        last_step = int(last_value.item() if hasattr(last_value, "item") else last_value)
        optimized = result.interpolated_plan.trim_trajectory(0, last_step).position
        positions = optimized.detach().cpu().numpy()
        if positions.ndim == 3:
            positions = positions[0]

        trajectory = np.repeat(start_chain[None, :], positions.shape[0], axis=0)
        for column, name in enumerate(result.interpolated_plan.joint_names):
            trajectory[:, chain_index[name]] = positions[:, column]
        chain = trajectory[-1].copy()

        report = {
            "points": int(trajectory.shape[0]),
            "solve_time": float(result.solve_time),
            "status": str(result.status),
            "world_meshes": 2,
            "handle_collision_excluded": list(HANDLE_COLLISION_MESHES),
            "reachability": "motion_gen_cartesian_ik",
        }
        return trajectory, chain, report

    @staticmethod
    def _trajectory_sample(trajectory: np.ndarray, fraction: float) -> np.ndarray:
        """Linearly sample an already dense MotionGen trajectory by normalized time."""
        if len(trajectory) == 1:
            return trajectory[0]
        coordinate = float(np.clip(fraction, 0.0, 1.0)) * (len(trajectory) - 1)
        lower = int(np.floor(coordinate))
        upper = min(lower + 1, len(trajectory) - 1)
        alpha = coordinate - lower
        return (1.0 - alpha) * trajectory[lower] + alpha * trajectory[upper]

    def _is_expected_approach_contact(self, bodies) -> bool:
        """Is this contact the hand arriving at the handle rather than a collision?

        The approach ends with the hook-preformed hand around the bar, so right-hand links touching
        the *door* are the point of the motion -- this is a kinematic sweep, so they
        interpenetrate where physics would push instead. Anything touching the machine
        body, and any non-hand link touching the door, is a real collision.
        """
        if any(name is None for name in bodies):
            return False
        if STATIC_BODY in bodies:
            return False
        if DOOR_BODY not in bodies:
            return False
        other = bodies[1] if bodies[0] == DOOR_BODY else bodies[0]
        return other.startswith(self._finger_body_prefixes) or other in self._palm_bodies

    def _score_candidate(self, chain: np.ndarray) -> Tuple[float, Dict[str, float]]:
        """Rank one IK branch. Lower is better; every term is task-motivated.

        A small Cartesian residual is necessary but says nothing about *which* null-space
        branch was found, and some branches put the hand at the right point with the arm
        folded so the fingers cannot wrap the bar. These four terms are what separate them.
        """
        wrist_index = [OPENING_CHAIN.index(name) for name in
                       ("right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint")]
        lower, upper = self._chain_limits
        margin = float(np.min(np.minimum(chain - lower, upper - chain)))
        terms = {
            "nominal": float(np.linalg.norm(chain - NOMINAL_PREGRASP)),
            "start": float(np.linalg.norm(chain - self._approach_start)),
            "wrist": float(np.linalg.norm(chain[wrist_index])),
            "margin": float(max(0.0, SCORE_MARGIN_TARGET - margin)),
            "limit_margin": margin,
        }
        score = sum(SCORE_WEIGHTS[key] * terms[key] for key in SCORE_WEIGHTS)
        return score, terms

    def _screen_candidate(self, chain: np.ndarray,
                          trajectory: np.ndarray | None = None
                          ) -> Tuple[bool, str, Dict[str, float]]:
        """Fly the planned approach kinematically and verify it in MuJoCo geometry.

        Pure kinematics on a scratch ``MjData``: no physics, no effect on the live state,
        and cheap enough to run after MotionGen before committing a physical probe. A
        caller that supplies no plan gets the old 21-sample joint blend; this keeps the
        standalone candidate diagnostics useful, while episode execution always supplies
        the actual collision-aware trajectory.
        """
        import mujoco

        if self._scratch is None:
            self._scratch = mujoco.MjData(self.model)
        scratch = self._scratch
        mujoco.mj_resetData(self.model, scratch)
        # Hook for the floating-base variant: the palm target below is expressed in the
        # LIVE pelvis frame, so the scratch robot's base must sit where the live one
        # does. A welded pelvis is already there; a free joint must be copied across.
        self._screen_seed_base(scratch)

        target_position, target_rotation = self._pregrasp_target_pose()
        worst_penetration = 0.0
        machine_hit = ""
        samples = trajectory if trajectory is not None else np.asarray([
            (1.0 - fraction) * self._approach_start + fraction * chain
            for fraction in np.linspace(0.0, 1.0, 21)
        ])
        for sample_index, sample in enumerate(samples):
            fraction = sample_index / max(len(samples) - 1, 1)
            for name, value in zip(OPENING_CHAIN, sample):
                scratch.joint(name).qpos[0] = float(value)
            mujoco.mj_forward(self.model, scratch)
            for index in range(scratch.ncon):
                contact = scratch.contact[index]
                if contact.dist >= -PREGRASP_MAX_PENETRATION:
                    continue
                bodies = [
                    mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY,
                                      int(self.model.geom_bodyid[geom]))
                    for geom in (contact.geom1, contact.geom2)
                ]
                if self._is_expected_approach_contact(bodies):
                    continue
                worst_penetration = min(worst_penetration, float(contact.dist))
                machine_hit = f"{bodies[0]} <-> {bodies[1]} at {fraction:.2f}"

        pelvis_position, pelvis_rotation = self._pelvis_frame()
        site = scratch.site("right_palm_site")
        palm = pelvis_rotation.T @ (np.asarray(site.xpos) - pelvis_position)
        palm_rotation = pelvis_rotation.T @ np.asarray(site.xmat).reshape(3, 3)
        position_error = float(np.linalg.norm(palm - target_position))
        cosine = np.clip((np.trace(target_rotation.T @ palm_rotation) - 1.0) / 2.0, -1.0, 1.0)
        orientation_error = float(np.arccos(cosine))

        metrics = {
            "position_error": position_error,
            "orientation_error": orientation_error,
            "penetration": worst_penetration,
        }
        if machine_hit:
            return False, f"approach collision: {machine_hit} ({worst_penetration*1e3:.1f} mm)", metrics
        if position_error > PREGRASP_MAX_POSITION_ERROR:
            return False, f"palm position error {position_error:.4f} m", metrics
        if orientation_error > PREGRASP_MAX_ORIENTATION_ERROR:
            return False, f"palm orientation error {orientation_error:.4f} rad", metrics

        # A kinematic prediction of the closure was tried here and removed: closing the
        # fingers in one mj_forward at the commanded targets reaches *no* door geom even
        # from the validated nominal pose, because the physical grasp forms over two
        # seconds of compliant, force-limited contact rather than in a snapshot. It
        # rejected known-good candidates, so the grasp is measured instead -- and the
        # measurement costs 5.5 s of simulation against 33 s for a full episode.
        return True, "", metrics

    def _screen_seed_base(self, scratch) -> None:
        """Hook: put the scratch robot's base where the live one is.

        No-op on the fixed base — ``mj_resetData`` already leaves the welded pelvis at
        its placement, which is what ``_pelvis_frame`` reports. The floating-base
        controller copies the live free joint across instead.
        """

    def _probe_begin(self, scratch) -> None:
        """Hook: a physical-probe rollout is starting on ``scratch``.

        No-op on the fixed base. The whole-body controller uses these three hooks to run
        its leg-balance loop inside the probe as well — a floating-base robot left
        unbalanced for a probe's ~15 s of scratch physics falls over, and a probe of a
        fallen robot measures nothing.
        """

    def _probe_substep(self, scratch) -> None:
        """Hook: called once per probe physics step, just before ``mj_step``."""

    def _probe_end(self) -> None:
        """Hook: the probe rollout finished; restore any live-loop state."""

    def _scratch_from_live(self):
        """A scratch ``MjData`` holding a copy of the live state.

        Everything the probe needs comes across: the MC70 pose and door state, the whole
        robot configuration, the actuator commands and the clock. The model -- and with it
        the DR-sampled friction, the actuator gains, the mimic constraints and the
        neutralized door actuator -- is shared, so probe physics cannot drift from task
        physics. **The live ``MjData`` is never written to.**
        """
        import mujoco

        if self._probe_data is None:
            self._probe_data = mujoco.MjData(self.model)
        scratch = self._probe_data
        scratch.qpos[:] = self.data.qpos
        scratch.qvel[:] = self.data.qvel
        scratch.act[:] = self.data.act
        scratch.ctrl[:] = self.data.ctrl
        scratch.qfrc_applied[:] = 0.0
        scratch.time = float(self.data.time)
        mujoco.mj_forward(self.model, scratch)
        return scratch

    def probe_candidate(self, chain: np.ndarray, *, horizon: float,
                        settle: float = PROBE_SETTLE,
                        include_approach: bool = True,
                        approach_plan: np.ndarray | None = None) -> Dict[str, Any]:
        """Short physical rollout of one candidate's grasp, in scratch state.

        Real dynamics, real contacts, real compliant closure -- the same control law the
        episode uses, on the same model, with the door pinned exactly as the grasp phase
        pins it. When supplied, ``approach_plan`` is the exact MotionGen trajectory that
        the live episode will execute. Standalone probe callers may omit it and retain the
        former straight joint blend for diagnostics.

        Nothing is welded, repositioned, disabled or force-set: the hand is commanded and
        the contacts are whatever MuJoCo produces.
        """
        import mujoco

        scratch = self._scratch_from_live()
        self._probe_begin(scratch)
        for suffix, value in APPROACH_HAND.items():
            scratch.actuator(H2Inspire.actuator_name(f"right_{suffix}")).ctrl = float(value)
        mujoco.mj_forward(self.model, scratch)

        timestep = float(self.model.opt.timestep)
        closed_door = self._closed_door_position
        start_time = float(scratch.time)
        samples: List[Dict[str, float]] = []
        machine_contact = ""
        grasp_plan: np.ndarray | None = None
        grasp_plan_report: Dict[str, Any] = {}
        grasp_control = self._new_grasp_control()

        # The approach is *flown*, not skipped. Measured: the compliant arm is still
        # converging when the fingers start to close -- one sample arrives 204 mm from its
        # target and still grasps -- so a probe that starts settled at the candidate pose
        # tests a state the robot is never actually in when the closure begins.
        approach = self.config.approach_duration + self.config.grasp_delay if include_approach else 0.0
        # ``horizon`` is the closure ramp. Palm acquisition precedes it and has its own
        # budget in both probe and live execution.
        total = (
            approach + settle + self.config.grasp_insertion_duration
            + GRASP_PALM_CONTACT_TIMEOUT + horizon
        )
        steps = max(1, int(round(total / timestep)))
        for step in range(steps):
            elapsed = step * timestep
            if elapsed < self.config.approach_duration:
                blend = min(elapsed / self.config.approach_duration, 1.0)
                target = (
                    self._trajectory_sample(approach_plan, blend)
                    if approach_plan is not None
                    else (1.0 - blend) * self._approach_start + blend * chain
                )
                hand_target = APPROACH_HAND
            elif elapsed < approach:
                # MotionGen has reached the pregrasp site. Hold its arm endpoint while
                # forming the hook over the existing grasp-delay interval.
                target = chain
                hand_target = pregrasp_hand_targets(
                    (elapsed - self.config.approach_duration) / self.config.grasp_delay
                )
            elif elapsed < approach + settle:
                target = chain
                hand_target = PREGRASP_HAND
            else:
                if grasp_plan is None:
                    # Plan from the state the compliant probe actually reached, not from
                    # the kinematic endpoint returned by MotionGen.
                    grasp_plan, grasp_plan_report = self._plan_grasp_insertion(scratch)
                target, hand_target, _ = self._grasp_phase_targets(
                    grasp_plan, elapsed - approach - settle, scratch, grasp_control
                )
            for name, value in zip(OPENING_CHAIN, target):
                scratch.actuator(H2Inspire.actuator_name(name)).ctrl = float(value)

            # This target comes from the same insertion/closure policy used live.
            for suffix, value in hand_target.items():
                scratch.actuator(H2Inspire.actuator_name(f"right_{suffix}")).ctrl = float(value)

            # The door stays pinned exactly as it is during the real grasp phase, so the
            # probe measures grasp formation and not accidental door motion.
            scratch.qpos[self._door_qpos_address] = closed_door
            scratch.qvel[self._door_dof_address] = 0.0

            mujoco.mj_forward(self.model, scratch)
            scratch.qfrc_applied[self._baseline.dof_addresses] = scratch.qfrc_bias[
                self._baseline.dof_addresses
            ]
            self._probe_substep(scratch)
            mujoco.mj_step(self.model, scratch)

            if elapsed >= approach + settle and step % PROBE_SAMPLE_STRIDE == 0:
                detail = self._contact_detail(scratch)
                if detail["machine"]:
                    machine_contact = detail["machine"]
                samples.append({
                    "t": elapsed - approach - settle,
                    "contacts": detail["contacts"],
                    "palm_contacts": detail["palm_contacts"],
                    "door_contacts": detail["door_contacts"],
                    "digits": len(detail["digits"]),
                    "penetration": detail["penetration"],
                    "palm": self._palm_handle_distance(scratch),
                    "thumb": float(scratch.joint("right_thumb_2_joint").qpos[0]),
                    "finger_speed": float(np.max(np.abs([
                        scratch.joint(f"right_{f}_1_joint").qvel[0]
                        for f in ("thumb", "index", "middle", "ring", "little")
                    ]))),
                })

        self._probe_end()
        mujoco.mj_forward(self.model, scratch)
        final = self._contact_detail(scratch)
        wrench = self.grasp_wrench(scratch)
        opening_force = self.expected_opening_force()
        tail = samples[max(0, len(samples) - max(1, len(samples) // 3)):]
        return {
            "horizon": horizon,
            "contacts": final["contacts"],
            "palm_contacts": final["palm_contacts"],
            "door_contacts": final["door_contacts"],
            "digits": sorted(final["digits"]),
            "links": final["links"],
            "penetration": final["penetration"],
            "palm": self._palm_handle_distance(scratch),
            "door_creep": float(scratch.qpos[self._door_qpos_address]) - closed_door,
            **wrench,
            # The two force bounds, carried with the measurement so the viability check and
            # the ranking read the same numbers the probe saw.
            "axial_limit": AXIAL_PRELOAD_MARGIN * opening_force,
            "grip_capacity": FINGER_FRICTION * wrench["f_normal"],
            "grip_required": PROBE_MIN_GRIP_MARGIN * opening_force,
            "opening_force": opening_force,
            "machine_contact": machine_contact,
            "insertion": grasp_plan_report,
            "followthrough": dict(grasp_control["followthrough_report"]),
            "insertion_stop_fraction": (
                float(grasp_control["progress"])
                if grasp_control["stage"] == "close" else None
            ),
            "insertion_stop_reason": str(grasp_control["stop_reason"]),
            "grasp_stage": str(grasp_control["stage"]),
            "finger_speed": samples[-1]["finger_speed"] if samples else 0.0,
            "thumb": samples[-1]["thumb"] if samples else 0.0,
            # Persistence over the last third of the rollout: a grasp that forms and then
            # slips off looks the same as a good one if only the final instant is read.
            "persistence": float(np.mean([s["contacts"] >= 1 for s in tail])) if tail else 0.0,
            "palm_persistence": float(
                np.mean([s["palm_contacts"] >= 1 for s in tail])
            ) if tail else 0.0,
            "digits_persistent": float(np.min([s["digits"] for s in tail])) if tail else 0.0,
            "samples": samples,
            "elapsed_sim": float(scratch.time) - start_time,
        }

    def _contact_detail(self, data) -> Dict[str, Any]:
        """Handle grasp contacts and allowed incidental hand/door contacts.

        Only the two handle meshes contribute links, digits and grasp-contact count.
        Penetration spans every hand/door contact, so touching the panel is permitted but
        cannot silently drive the hand through it.  Non-hand robot/door contact and any
        robot/static-machine penetration remain failures.
        """
        import mujoco

        links, penetration, count, palm_contacts, door_contacts, machine = (
            set(), 0.0, 0, 0, 0, ""
        )
        for index in range(data.ncon):
            contact = data.contact[index]
            names = [
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY,
                                  int(self.model.geom_bodyid[geom]))
                for geom in (contact.geom1, contact.geom2)
            ]
            if any(name is None for name in names):
                continue
            if STATIC_BODY in names and contact.dist < -1e-3:
                other = names[1] if names[0] == STATIC_BODY else names[0]
                machine = f"{other} <-> {STATIC_BODY}"
                continue
            if DOOR_BODY not in names:
                continue
            door_is_first = names[0] == DOOR_BODY
            other = names[1] if door_is_first else names[0]
            door_geom = contact.geom1 if door_is_first else contact.geom2
            robot_geom = contact.geom2 if door_is_first else contact.geom1
            if other.startswith(self._finger_body_prefixes) or other in self._palm_bodies:
                door_contacts += 1
                penetration = min(penetration, float(contact.dist))
                if int(door_geom) in self._handle_geom_ids:
                    if other.startswith(self._finger_body_prefixes):
                        links.add(other)
                        count += 1
                    elif int(robot_geom) in self._palm_geom_ids:
                        # Fixed links are merged into right_wrist_yaw_link by MuJoCo;
                        # preserve the actual contacting mesh in the semantic report.
                        links.add("right_palm_force_sensor")
                        palm_contacts += 1
                        count += 1
            elif contact.dist < -1e-3:
                machine = f"{other} <-> {DOOR_BODY}"
        digits = {
            finger for finger in ("thumb", "index", "middle", "ring", "little")
            if any(link.startswith(f"right_{finger}_") for link in links)
        }
        return {"contacts": count, "palm_contacts": palm_contacts,
                "door_contacts": door_contacts,
                "links": sorted(links), "digits": digits,
                "penetration": penetration, "machine": machine}

    def _palm_handle_distance(self, data) -> float:
        palm = np.asarray(data.site("right_palm_site").xpos, dtype=float)
        handle = np.asarray(data.site_xpos[self._handle_site_id], dtype=float)
        return float(np.linalg.norm(palm - handle))

    def solve_pregrasp(self) -> np.ndarray:
        """Plan and validate one G1-style collision-aware Cartesian approach.

        MotionGen owns both reachability and trajectory generation. Its returned endpoint
        is verified along the complete trajectory in MuJoCo. When enabled, the same
        trajectory is then exercised by the scratch-simulation physical grasp probe; the
        live episode always uses it.

        Returns the endpoint chosen by MotionGen. Planning and geometry failures always
        reject the episode; a physical-grasp probe failure does so only when that optional
        validation is enabled.
        """
        rejections: List[Dict[str, Any]] = []
        started = time.perf_counter()
        try:
            trajectory, chain, motion_report = self.plan_approach()
        except (RuntimeError, ValueError) as exc:
            planning_seconds = time.perf_counter() - started
            rejections.append({"stage": "motion_gen", "reason": str(exc)})
            self.pregrasp_report = {
                "candidates": 1, "screened": 0, "probed": 0, "viable": 0,
                "planning_seconds": planning_seconds, "probe_seconds": 0.0,
                "rejections": rejections,
            }
            raise
        planning_seconds = time.perf_counter() - started

        ok, reason, screen = self._screen_candidate(chain, trajectory)
        if not ok:
            rejections.append({"stage": "trajectory_screen", "reason": reason})
            self.pregrasp_report = {
                "candidates": 1, "screened": 0, "probed": 0, "viable": 0,
                "planning_seconds": planning_seconds, "probe_seconds": 0.0,
                "motion_gen": motion_report, "rejections": rejections,
            }
            raise RuntimeError(f"MotionGen approach failed MuJoCo validation: {reason}")

        score, terms = self._score_candidate(chain)
        self._approach_plan = trajectory
        self.metrics["motion_gen"] = motion_report
        if not self.task.physical_probe:
            self.pregrasp_report = {
                "candidates": 1, "screened": 1, "probed": 0, "viable": 1,
                "probe_enabled": False, "probe_skipped": True,
                "planning_seconds": planning_seconds, "probe_seconds": 0.0,
                "validation_bypassed": False, "rejections": rejections,
                "score": score, "terms": terms, "screen": screen,
                "motion_gen": motion_report,
                "probe": {
                    "enabled": False,
                    "skipped": True,
                    "reason": "disabled_by_configuration",
                },
            }
            return chain

        started = time.perf_counter()
        probe = self.probe_candidate(
            chain, horizon=PROBE_HORIZON, approach_plan=trajectory
        )
        probe_seconds = time.perf_counter() - started
        viable, reasons = probe_viability(probe)
        if not viable:
            rejections.append({"stage": "probe", "reason": "; ".join(reasons)})

        opening_force = self.expected_opening_force()
        cost = grasp_cost(probe, score, opening_force)
        self.pregrasp_report = {
            "candidates": 1, "screened": 1, "probed": 1,
            "viable": int(viable), "planning_seconds": planning_seconds,
            "probe_enabled": True, "probe_skipped": False,
            "validation_bypassed": bool(CONTINUE_AFTER_DIAGNOSTIC_FAILURE and not viable),
            "probe_seconds": probe_seconds, "probe_horizon": PROBE_HORIZON,
            "rejections": rejections,
            "score": score, "terms": terms, "screen": screen,
            "motion_gen": motion_report, "cost": cost, "costs": [round(float(cost), 4)],
            "probe": {key: probe[key] for key in
                      ("contacts", "door_contacts", "digits", "persistence",
                       "palm_persistence", "digits_persistent",
                       "penetration", "palm", "door_creep", "machine_contact",
                       "insertion", "insertion_stop_fraction", "insertion_stop_reason",
                       "grasp_stage",
                       "finger_speed", "thumb", "f_axial", "f_normal", "f_tangent",
                       "axial_ratio", "axial_limit", "grip_capacity", "grip_required",
                       "distal_contacts", "proximal_contacts", "palm_contacts",
                       "opposition_deg", "slip")},
        }
        if not viable and not CONTINUE_AFTER_DIAGNOSTIC_FAILURE:
            raise RuntimeError("MotionGen pregrasp failed the physical probe: " + "; ".join(reasons))
        return chain

    # -- the phase machine -------------------------------------------------------------

    def _enter(
        self,
        phase: DoorPhase,
        *,
        previous_status: str | None = None,
        detail: str = "",
    ) -> None:
        """Enter ``phase`` and update the diagnostic phase audit.

        The audit is reporting only: it never selects a transition or changes control.
        Entering ``FAILED`` marks the phase that failed; ordinary transitions mark the
        completed phase as passed unless its diagnostic status was already failed.
        """
        if self.verbose and phase is not self.phase:
            print(f"[h2-door] {self.phase.name} -> {phase.name} "
                  f"at t={float(self.data.time):.2f}s door={self.door_position:.4f} m")
        previous = self.phase
        if previous in PHASE_AUDIT_ORDER:
            status = previous_status or ("FAIL" if phase is DoorPhase.FAILED else "PASS")
            record = self.phase_audit[previous.name]
            # A diagnostic failure remains visible even if execution intentionally
            # continues into later phases.
            if record["status"] != "FAIL" or status == "FAIL":
                record["status"] = status
                if detail:
                    record["detail"] = detail
        self.phase = phase
        self.phase_started = float(self.data.time)
        if phase is DoorPhase.COMPLETE:
            self.phase_audit[phase.name] = {"status": "PASS", "detail": ""}
        elif phase in PHASE_AUDIT_ORDER:
            self.phase_audit[phase.name]["status"] = "RUNNING"
        if phase in (DoorPhase.COMPLETE, DoorPhase.FAILED):
            self.task.last_quality.clear()
            self.task.last_quality.update({
                "demo": self.demo_validity(),
                "grasp": self.grasp_quality,
                "casadi": self.metrics.get("casadi", {}),
                "pregrasp": {k: v for k, v in self.pregrasp_report.items() if k != "rejections"},
            })
        if phase is DoorPhase.GRASP:
            # Compliance is for contact: softening earlier only lets the pose the approach
            # reached slacken before the fingers arrive.
            self._apply_stiffness(GRASP_STIFFNESS_SCALE)
        elif phase is DoorPhase.EXECUTE_OPENING:
            self._apply_stiffness(OPENING_STIFFNESS_SCALE)
            self._opening_started = True
            self._opening_started_time = float(self.data.time)
        elif phase is DoorPhase.RELEASE:
            # Release is performed in place. Retreat receives its own clock only after the
            # fingers are fully straight, so the former hook cannot tow the door back.
            # Keep the complete grasp chain compliant while contact can still transmit a
            # kick to the door. The open targets straighten the fingers, while their 50%
            # gains let them yield instead of hooking or dragging the handle/panel.
            self._apply_stiffness(OPENING_STIFFNESS_SCALE, OPENING_CHAIN)
            self._apply_stiffness(OPENING_STIFFNESS_SCALE, RIGHT_HAND_ACTION_JOINTS)
            self._release_started_time = float(self.data.time)
            self._release_chain_start = np.asarray([
                float(self.data.actuator(H2Inspire.actuator_name(name)).ctrl[0])
                for name in OPENING_CHAIN
            ])
            self._release_chain = self._read_chain()
            self._cleanup_head_hold = np.asarray([
                float(self.data.joint("head_pitch_joint").qpos[0]),
                float(self.data.joint("head_yaw_joint").qpos[0]),
            ])
        elif phase is DoorPhase.RETURN_HOME:
            # Retreat has cleared the machine; _cleanup_substep retains the generic smooth
            # stiffness transition (currently constant at the task-wide 50% scale).
            self.home_started_time = float(self.data.time)
            self._home_head_start = np.asarray([
                float(self.data.joint("head_pitch_joint").qpos[0]),
                float(self.data.joint("head_yaw_joint").qpos[0]),
            ])
            self._home_hand_start = {
                suffix: float(self.data.joint(f"right_{suffix}").qpos[0])
                for suffix in OPEN_HAND
            }
            self._settled_since = None

    def _elapsed(self) -> float:
        return float(self.data.time) - self.phase_started

    def optimize_opening(self) -> None:
        """Plan the opening with CasADi from the measured grasped state.

        Both the start configuration and the door's travel direction come from the live
        scene, so a displaced base or a settled grasp stays consistent.
        """
        from simple.planning.casadi_kinematics import build_h2_opening_kinematics
        from simple.planning.h2_door_opening import plan_opening

        self.kinematics = build_h2_opening_kinematics()
        started = time.perf_counter()
        try:
            self.opening_plan = plan_opening(
                self.kinematics,
                self._read_chain(),
                opening_axis=self.door_opening_axis_in_pelvis(),
                distance=self.config.opening_distance + self.config.opening_overtravel,
                duration=self.config.opening_duration,
                nodes=self.config.opening_nodes,
            )
            solve_time = time.perf_counter() - started
            self.solver_success = True
            plan = self.opening_plan
            steps = np.abs(np.diff(plan.joint_positions, axis=0))
            lower, upper = self._chain_limits
            self.metrics["casadi"] = {
                "solve_time": solve_time,
                "nodes": int(plan.joint_positions.shape[0]),
                "position_error": plan.maximum_position_error,
                "orientation_error": plan.maximum_orientation_error,
                "max_joint_step": float(steps.max()),
                "min_limit_margin": float(np.min(np.minimum(
                    plan.joint_positions - lower, upper - plan.joint_positions))),
                "self_collision_margin": 0.04,
                "start": [float(v) for v in plan.joint_positions[0]],
                "target_travel": float(plan.door_positions[-1]),
            }
            self.solver_message = (
                f"palm position error {self.opening_plan.maximum_position_error * 1e3:.4f} mm, "
                f"orientation error {self.opening_plan.maximum_orientation_error:.6f} rad"
            )
        except (RuntimeError, ValueError) as exc:
            self.solver_success = False
            self.solver_message = str(exc).splitlines()[0]
            self.metrics["casadi"] = {"solve_time": time.perf_counter() - started,
                                      "failed": self.solver_message}
            self.failure_reason = f"opening optimization failed: {self.solver_message}"

    def step(self) -> None:
        """Alias for :meth:`substep`, kept for the standalone checker script."""
        self.substep()

    def substep(self) -> None:
        """Write this step's commands. Call once per physics step, before ``mj_step``.

        Evaluated at the physics rate rather than the environment rate on purpose: the
        commands are a function of simulation time, so holding one across a batch of steps
        would make the trajectory the robot actually receives depend on the batch size.
        """
        import mujoco

        now = float(self.data.time)
        # Track the work until cleanup. RELEASE holds the last measured neck pose;
        # RETURN_HOME explicitly interpolates it back to the episode's initial pose.
        if self.phase not in CLEANUP_PHASES and not self.done:
            self._command_head()

        if self.phase is DoorPhase.INITIALIZE:
            # Settle the open collision geometry MotionGen plans with while the arm is
            # still safely at its initial pose.
            self._command_chain(self._approach_start)
            self._command_right_hand(APPROACH_HAND)
            if self._elapsed() >= APPROACH_HAND_PREPARE_DURATION:
                self._approach_goal = self.solve_pregrasp()
                pregrasp_failed = bool(
                    self.pregrasp_report.get("probe_enabled")
                    and not self.pregrasp_report.get("viable", 0)
                )
                rejections = self.pregrasp_report.get("rejections") or []
                pregrasp_detail = "; ".join(
                    str(item.get("reason", "")) for item in rejections if item.get("reason")
                )
                self._enter(
                    DoorPhase.APPROACH,
                    previous_status="FAIL" if pregrasp_failed else "PASS",
                    detail=pregrasp_detail,
                )

        elif self.phase is DoorPhase.APPROACH:
            # Execute the dense collision-aware trajectory produced by cuRobo MotionGen.
            # It is normalized to the task's established approach duration so the physical
            # probe and the live compliant controller receive identical timing.
            assert self._approach_plan is not None
            alpha = min(self._elapsed() / self.config.approach_duration, 1.0)
            self._command_chain(self._trajectory_sample(self._approach_plan, alpha))
            hook_alpha = np.clip(
                (self._elapsed() - self.config.approach_duration)
                / max(self.config.grasp_delay, 1e-9),
                0.0,
                1.0,
            )
            self._command_right_hand(pregrasp_hand_targets(float(hook_alpha)))
            if alpha >= 1.0 and self._elapsed() >= (
                self.config.approach_duration + self.config.grasp_delay
            ):
                # Build the contact motion only now: its start and direction come from
                # where the physical palm actually arrived and from the live handle pose.
                self._grasp_plan, insertion_report = self._plan_grasp_insertion(self.data)
                self.metrics["grasp_insertion"] = insertion_report
                self._grasp_control = self._new_grasp_control()
                self._enter(DoorPhase.GRASP)

        elif self.phase is DoorPhase.GRASP:
            assert self._grasp_plan is not None and self._grasp_control is not None
            chain, hand, event = self._grasp_phase_targets(
                self._grasp_plan, self._elapsed(), self.data, self._grasp_control
            )
            self._command_chain(chain)
            self._command_right_hand(hand)
            if event:
                self.metrics["grasp_insertion"].update({
                    "progress": float(self._grasp_control["progress"]),
                    "event": event,
                    "stage": str(self._grasp_control["stage"]),
                    "stop_reason": str(self._grasp_control["stop_reason"]),
                    "followthrough": dict(
                        self._grasp_control["followthrough_report"]
                    ),
                })
            if self._grasp_control["failed"]:
                self.failure_reason = "grasp acquisition failed: " + str(
                    self._grasp_control["stop_reason"]
                )
                self._enter(DoorPhase.FAILED)
            elif (
                self._grasp_control["stage"] == "close"
                and self._grasp_control["closure_started"] is not None
                and self._elapsed() - float(self._grasp_control["closure_started"])
                >= self.config.grasp_duration + self.config.grasp_hold_duration
            ):
                self.grasp_quality = self.measure_grasp()
                if not self.grasp_quality["accepted"] and not CONTINUE_AFTER_DIAGNOSTIC_FAILURE:
                    self.failure_reason = "grasp rejected: " + "; ".join(
                        self.grasp_quality["reasons"]
                    )
                    self._enter(DoorPhase.FAILED)
                else:
                    if not self.grasp_quality["accepted"]:
                        self.grasp_quality["validation_bypassed"] = True
                    acquisition_bypassed = str(
                        self._grasp_control.get("stop_reason", "")
                    ).startswith("debug bypass:")
                    grasp_passed = self.grasp_quality["accepted"] and not acquisition_bypassed
                    grasp_detail = "; ".join(self.grasp_quality.get("reasons") or [])
                    if acquisition_bypassed:
                        grasp_detail = str(self._grasp_control.get("stop_reason", ""))
                    self._enter(
                        DoorPhase.OPTIMIZE_OPENING,
                        previous_status="PASS" if grasp_passed else "FAIL",
                        detail=grasp_detail,
                    )

        elif self.phase is DoorPhase.OPTIMIZE_OPENING:
            self._command_chain(self._read_chain())
            self.optimize_opening()
            if self.solver_success:
                self._enter(DoorPhase.EXECUTE_OPENING)
            elif CONTINUE_AFTER_DIAGNOSTIC_FAILURE:
                self.metrics["debug_bypass"] = "opening solver failed; ending recorded rollout"
                self._enter(
                    DoorPhase.COMPLETE,
                    previous_status="FAIL",
                    detail=self.failure_reason or self.solver_message,
                )
            else:
                self._enter(DoorPhase.FAILED)

        elif self.phase is DoorPhase.EXECUTE_OPENING:
            assert self.opening_plan is not None and self._opening_started_time is not None
            command_time = min(now - self._opening_started_time, self.opening_plan.duration)
            self._command_chain(self.opening_plan.interpolate(command_time))
            self._command_right_hand(grasp_hand_targets(1.0, self.config.grasp_strength))
            self._sample_pull()
            if command_time >= self.opening_plan.duration:
                self._enter(DoorPhase.HOLD)

        elif self.phase is DoorPhase.HOLD:
            assert self.opening_plan is not None
            self._command_chain(self.opening_plan.interpolate(self.opening_plan.duration))
            self._command_right_hand(grasp_hand_targets(1.0, self.config.grasp_strength))
            if self._elapsed() >= self.config.hold_duration:
                if self.door_open_success:
                    self._enter(DoorPhase.DOOR_OPEN_SUCCESS)
                elif CONTINUE_AFTER_DIAGNOSTIC_FAILURE:
                    self.metrics["debug_bypass"] = (
                        f"door reached only {self.door_position:.4f} m; forcing cleanup"
                    )
                    self._enter(DoorPhase.DOOR_OPEN_SUCCESS)
                else:
                    self.failure_reason = (
                        f"door reached {self.door_position:.4f} m, "
                        f"need {self.config.success_threshold:.4f} m"
                    )
                    self._enter(DoorPhase.FAILED)

        elif self.phase is DoorPhase.DOOR_OPEN_SUCCESS:
            # A latching point, not a resting one: hold the opening command for one step,
            # then open the hand in place before returning home.
            assert self.opening_plan is not None
            self._command_chain(self.opening_plan.interpolate(self.opening_plan.duration))
            self._command_right_hand(grasp_hand_targets(1.0, self.config.grasp_strength))
            door_phase_passed = self.door_open_success
            door_detail = ""
            if not self.door_open_success:
                door_detail = (
                    f"peak door {self.door_position_peak:.4f} m below "
                    f"{self.config.success_threshold:.4f} m"
                )
            self._enter(
                DoorPhase.RELEASE,
                previous_status="PASS" if door_phase_passed else "FAIL",
                detail=door_detail,
            )

        elif self.phase in CLEANUP_PHASES:
            self._cleanup_substep(now)

        # The physical goal latches the first time it is reached and is never revoked: the
        # passive door may settle a little once the hand lets go, and that must not undo a
        # door the robot demonstrably opened.
        self.door_position_peak = max(self.door_position_peak, self.door_position)
        if not self.door_open_success and self.door_position >= self.config.success_threshold:
            self.door_open_success = True
            self.door_position_at_success = self.door_position

        # Engage the open latch after the complete opening trajectory and hold, including
        # visual-debug rollouts that reached cleanup without passing the task threshold.
        # It captures the position physically achieved (bounded by the joint range) rather
        # than teleporting a short door to the nominal goal. Release contacts can therefore
        # no longer drive the passive leaf backwards.
        if (
            self.phase is DoorPhase.DOOR_OPEN_SUCCESS
            and self._door_latched_position is None
        ):
            upper = self._closed_door_position + self._door_open_limit
            self._door_latched_position = float(np.clip(
                self.data.qpos[self._door_qpos_address],
                self._closed_door_position,
                upper,
            ))

        # Before opening the door is pinned shut. After a successful full trajectory it is
        # held by the open latch during release and cleanup. Between those events it is
        # passive and moves only because the grasp drags it.
        if not self._opening_started:
            self.data.qpos[self._door_qpos_address] = self._closed_door_position
            self.data.qvel[self._door_dof_address] = 0.0
        elif self._door_latched_position is not None:
            self.data.qpos[self._door_qpos_address] = self._door_latched_position
            self.data.qvel[self._door_dof_address] = 0.0

        # The position actuators provide compliant impedance around the commanded pose.
        # Bias-force compensation cancels gravity sag on the chain without kinematically
        # fixing qpos; the model's shipped wrist gains (kp 4) cannot hold the arm alone.
        mujoco.mj_forward(self.model, self.data)
        self.data.qfrc_applied[self._baseline.dof_addresses] = self.data.qfrc_bias[
            self._baseline.dof_addresses
        ]

    #: How often the pull is sampled, in physics steps. 25 steps is 50 ms, which resolves
    #: the door's motion without storing a sample per step.
    PULL_SAMPLE_STRIDE = 25

    def _sample_pull(self) -> None:
        """Record execution quality during the pull. Diagnostics only; never observation."""
        self._pull_step = getattr(self, "_pull_step", 0) + 1
        if self._pull_step % self.PULL_SAMPLE_STRIDE:
            return
        lower, upper = self._chain_limits
        chain = self._read_chain()
        detail = self.hand_contact_detail()
        self._pull_samples.append({
            "time": float(self.data.time),
            "door": self.door_position,
            "door_velocity": float(self.data.qvel[self._door_dof_address]),
            "contacts": detail["contacts"],
            "digits": len(detail["digits"]),
            "penetration": detail["penetration"],
            "palm_handle_error": self.palm_handle_error(),
            "tracking_error": self.tracking_error(),
            "limit_margin": float(np.min(np.minimum(chain - lower, upper - chain))),
        })

    def execution_metrics(self) -> Dict[str, Any]:
        """Aggregate of the pull samples: what the demonstration actually looked like."""
        if not self._pull_samples:
            return {}
        get = lambda key: np.asarray([s[key] for s in self._pull_samples], dtype=float)
        contacts, tracking, margin = get("contacts"), get("tracking_error"), get("limit_margin")
        planned_rate = (
            self.config.opening_distance + self.config.opening_overtravel
        ) / self.config.opening_duration
        return {
            "samples": len(self._pull_samples),
            "door_final": float(get("door")[-1]),
            "door_velocity_max": float(np.abs(get("door_velocity")).max()),
            "planned_door_rate": float(planned_rate),
            "door_overspeed": float(np.abs(get("door_velocity")).max() / planned_rate),
            "contacts_min": int(contacts.min()), "contacts_mean": float(contacts.mean()),
            "digits_min": int(get("digits").min()), "digits_mean": float(get("digits").mean()),
            "contact_fraction": float((contacts >= 1).mean()),
            "tracking_error_max": float(tracking.max()),
            "tracking_error_mean": float(tracking.mean()),
            "palm_drift_max": float(get("palm_handle_error").max()),
            "penetration_worst": float(get("penetration").min()),
            "limit_saturation": float((margin < 1e-3).mean()),
        }

    def demo_validity(self) -> Dict[str, Any]:
        """Is this a *good demonstration*, not merely a task success?

        Task success is one scalar -- the door passed a threshold. A demonstration can
        clear it while being useless to train on: the grasp slipped for half the pull, the
        arm lagged its command badly, or a joint sat pinned on its bound. These checks are
        deliberately few and interpretable, with thresholds taken from measured nominal
        episodes rather than invented.
        """
        metrics = self.execution_metrics()
        reasons = []
        if not self.door_open_success:
            reasons.append(f"door never opened ({self.phase.name})")
        if not self.cleanup_success:
            reasons.append(f"cleanup did not complete ({self.phase.name})")
        if self._cleanup_contacts:
            reasons.append(f"{len(self._cleanup_contacts)} unexpected cleanup contacts")
        if not self.solver_success:
            reasons.append("solver failed")
        if not metrics:
            reasons.append("no pull recorded")
        else:
            if metrics["contact_fraction"] < DEMO_MIN_CONTACT_FRACTION:
                reasons.append(
                    f"grasp lost for {(1 - metrics['contact_fraction']) * 100:.0f}% of the pull"
                )
            if metrics["tracking_error_max"] > DEMO_MAX_TRACKING_ERROR:
                reasons.append(f"tracking error {metrics['tracking_error_max']:.3f} rad")
            if metrics["limit_saturation"] > DEMO_MAX_LIMIT_SATURATION:
                reasons.append(
                    f"joint on its bound for {metrics['limit_saturation'] * 100:.0f}% of the pull"
                )
            if metrics["penetration_worst"] < -DEMO_MAX_PENETRATION:
                reasons.append(f"penetration {metrics['penetration_worst'] * 1e3:.1f} mm")
            # The door is dragged, never driven, so it should move at the rate the plan
            # commands. Going faster than that means something the demonstration does not
            # record put energy into it -- exactly the case this bound exists to catch.
            if metrics["door_overspeed"] > DEMO_MAX_DOOR_OVERSPEED:
                reasons.append(
                    f"door overspeed {metrics['door_overspeed']:.1f}x planned "
                    f"({metrics['door_velocity_max']:.3f} m/s vs "
                    f"{metrics['planned_door_rate']:.3f} m/s)"
                )
        cleanup = {
            "release": self.metrics.get("release", {}),
            "home": self.metrics.get("home", {}),
            "max_cleanup_tracking_error": (
                float(np.max(self._cleanup_tracking)) if self._cleanup_tracking else 0.0
            ),
            "unexpected_cleanup_contacts": sorted(set(self._cleanup_contacts)),
            "door_position_at_success": self.door_position_at_success,
            "door_position_peak": self.door_position_peak,
            "door_latched_open": self._door_latched_position is not None,
            "door_latched_position": (
                None
                if self._door_latched_position is None
                else self._door_latched_position - self._closed_door_position
            ),
            "door_position_after_release": self.door_position_after_release,
            "final_door_position": self.door_position,
            "cleanup_success": self.cleanup_success,
            "episode_complete": self.episode_complete,
        }
        return {"valid": not reasons, "reasons": reasons, **metrics, "cleanup": cleanup}

    # -- cleanup: release, return home -------------------------------------------------

    def _release_progress(self, now: float) -> float:
        if self._release_started_time is None:
            return 0.0
        return min((now - self._release_started_time) / self.config.release_duration, 1.0)

    def _release_hand_position_error(self) -> float:
        """Largest master-joint distance from the fully released approach hand."""
        return max(
            abs(
                float(self.data.joint(f"right_{suffix}").qpos[0])
                - APPROACH_HAND[suffix]
            )
            for suffix in APPROACH_HAND
        )

    def _cleanup_substep(self, now: float) -> None:
        """One physics step of RELEASE / RETURN_HOME."""

        if self.phase is DoorPhase.RELEASE:
            assert self._release_chain_start is not None and self._release_chain is not None
            progress = self._release_progress(now)
            self._command_chain(
                (1.0 - progress) * self._release_chain_start
                + progress * self._release_chain
            )
            self._command_right_hand(
                release_hand_targets(progress, self.config.grasp_strength)
            )
            self._command_head_pose(self._cleanup_head_hold)
        else:
            assert self.home_started_time is not None and self.home_target is not None
            stiffness_blend = min(
                (now - self.home_started_time)
                / max(self.config.home_stiffness_ramp_duration, 1e-9),
                1.0,
            )
            stiffness_scale = (
                (1.0 - stiffness_blend) * OPENING_STIFFNESS_SCALE
                + stiffness_blend * PREGRASP_STIFFNESS_SCALE
            )
            self._apply_stiffness(stiffness_scale)
            blend = min((now - self.home_started_time) / self.config.home_duration, 1.0)
            self._command_chain((1.0 - blend) * self._home_start + blend * self.home_target)
            self._command_right_hand({
                suffix: (1.0 - blend) * self._home_hand_start[suffix]
                + blend * self._initial_right_hand[suffix]
                for suffix in OPEN_HAND
            })
            self._command_head_pose(
                (1.0 - blend) * self._home_head_start + blend * self._initial_head
            )

        self._sample_cleanup()
        self._advance_cleanup(now)

    def _advance_cleanup(self, now: float) -> None:
        detail = self.hand_contact_detail()
        elapsed = self._elapsed()

        if self.phase is DoorPhase.RELEASE:
            # Contact count is diagnostic only. A compliant hand is instead gated on its
            # measured master-joint positions, with a finite timeout so physical blocking
            # can never hang cleanup indefinitely.
            hand_error = self._release_hand_position_error()
            command_complete = self._release_progress(now) >= 1.0
            timed_out = elapsed >= self.config.release_timeout
            if command_complete and (
                hand_error <= self.config.release_hand_position_tolerance or timed_out
            ):
                self.door_position_after_release = self.door_position
                self.metrics["release"] = {
                    "duration": elapsed,
                    "hand_position_error": hand_error,
                    "hand_position_tolerance": self.config.release_hand_position_tolerance,
                    "timed_out": timed_out,
                    "contacts_at_end": detail["contacts"],
                    "digits_at_end": len(detail["digits"]),
                    "door_after_release": self.door_position_after_release,
                    "transition": (
                        "timeout_contacts_are_diagnostic_only"
                        if timed_out
                        else "measured_hand_open_contacts_are_diagnostic_only"
                    ),
                }
                # Start the home blend from where the compliant robot actually is after
                # opening its hand; there is intentionally no intermediate withdrawal.
                self._home_start = self._read_chain()
                self.home_target = self._approach_start.copy()
                self.metrics["home"] = {
                    "planner": "validated_joint_blend_with_head_and_hand",
                    "duration": self.config.home_duration,
                }
                self._enter(
                    DoorPhase.RETURN_HOME,
                    previous_status="FAIL" if timed_out else "PASS",
                    detail=(
                        f"release timed out with hand error {hand_error:.4f} rad"
                        if timed_out else ""
                    ),
                )

        elif self.phase is DoorPhase.RETURN_HOME:
            assert self.home_started_time is not None
            commanded = (now - self.home_started_time) >= self.config.home_duration
            errors = {
                name: abs(float(self.data.joint(name).qpos[0]) - self._initial_actuated[name])
                for name in self._settle_joints
            }
            right_hand_names = {f"right_{suffix}" for suffix in OPEN_HAND}
            hand_position_error = max(
                (error for name, error in errors.items() if name in right_hand_names),
                default=0.0,
            )
            position_error = max(
                (error for name, error in errors.items() if name not in right_hand_names),
                default=0.0,
            )
            speed = float(np.max(np.abs(
                [self.data.joint(name).qvel[0] for name in self._settle_joints]
            )))
            if not commanded:
                self._settled_since = None
            elif (speed <= self.config.return_settle_velocity
                  and position_error <= self.config.return_position_tolerance
                  and hand_position_error <= self.config.return_hand_position_tolerance):
                if self._settled_since is None:
                    self._settled_since = now
            else:
                self._settled_since = None

            if (self._settled_since is not None
                    and now - self._settled_since >= self.config.return_settle_dwell):
                self.metrics["home"].update({
                    "tracking_error": float(np.max(np.abs(self.home_target - self._read_chain()))),
                    "non_hand_position_error": position_error,
                    "hand_position_error": hand_position_error,
                    "head_position_error": float(np.max(np.abs(
                        self._initial_head - np.asarray([
                            float(self.data.joint("head_pitch_joint").qpos[0]),
                            float(self.data.joint("head_yaw_joint").qpos[0]),
                        ])
                    ))),
                    "settle_velocity": speed, "success": True,
                })
                self.cleanup_success = True
                self._enter(DoorPhase.COMPLETE)
            elif elapsed >= self.config.home_timeout:
                self.metrics.setdefault("home", {}).update({
                    "success": False,
                    "non_hand_position_error": position_error,
                    "hand_position_error": hand_position_error,
                    "settle_velocity": speed,
                    "worst_joint": max(errors, key=errors.get) if errors else "",
                })
                self.failure_reason = (
                    "return home timed out"
                    if commanded else "return-home trajectory never finished"
                )
                self._enter(DoorPhase.FAILED)

    def _sample_cleanup(self) -> None:
        """Track tracking error and any contact the cleanup should not be making."""
        import mujoco

        self._cleanup_tracking.append(self._cleanup_tracking_error())
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            if contact.dist >= -1e-3:
                continue
            names = [
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY,
                                  int(self.model.geom_bodyid[geom]))
                for geom in (contact.geom1, contact.geom2)
            ]
            if any(name is None for name in names):
                continue
            # Fingers grazing the door during release are expected; anything touching the
            # machine body, and any non-hand link on the door, is not.
            if STATIC_BODY in names:
                self._cleanup_contacts.append(f"{names[0]} <-> {names[1]}")
            elif DOOR_BODY in names:
                other = names[1] if names[0] == DOOR_BODY else names[0]
                if not (other.startswith(self._finger_body_prefixes)
                        or other in self._palm_bodies):
                    self._cleanup_contacts.append(f"{other} <-> {DOOR_BODY}")

    def _cleanup_tracking_error(self) -> float:
        if (self.phase is DoorPhase.RELEASE
                and self._release_chain_start is not None
                and self._release_chain is not None):
            progress = self._release_progress(float(self.data.time))
            commanded = (
                (1.0 - progress) * self._release_chain_start
                + progress * self._release_chain
            )
        elif self.phase is DoorPhase.RETURN_HOME and self.home_target is not None:
            blend = min((float(self.data.time) - (self.home_started_time or 0.0))
                        / self.config.home_duration, 1.0)
            commanded = (1.0 - blend) * self._home_start + blend * self.home_target
        else:
            return 0.0
        return float(np.max(np.abs(commanded - self._read_chain())))

    # -- reporting ---------------------------------------------------------------------

    @property
    def done(self) -> bool:
        return self.phase in (DoorPhase.COMPLETE, DoorPhase.FAILED)

    @property
    def success(self) -> bool:
        """The physical goal, latched. Independent of whether the cleanup then worked."""
        return self.door_open_success

    @property
    def episode_complete(self) -> bool:
        return self.phase is DoorPhase.COMPLETE

    def tracking_error(self) -> float:
        """Worst joint error between the commanded chain and the measured one, radians."""
        if self.opening_plan is None or self._opening_started_time is None:
            return 0.0
        command_time = min(
            float(self.data.time) - self._opening_started_time, self.opening_plan.duration
        )
        commanded = self.opening_plan.interpolate(command_time)
        return float(np.max(np.abs(commanded - self._read_chain())))

    def action(self) -> np.ndarray:
        """The commanded action: position targets for :data:`ACTION_JOINTS`, in order."""
        return np.asarray(
            [float(self.data.actuator(H2Inspire.actuator_name(name)).ctrl[0])
             for name in ACTION_JOINTS],
            dtype=np.float32,
        )

    def state(self) -> np.ndarray:
        """Proprioception: every actuated joint, then the door position."""
        return np.asarray(
            [float(self.data.joint(name).qpos[0]) for name in STATE_JOINTS], dtype=np.float32
        )

    def info(self) -> Dict[str, Any]:
        return {
            "phase": self.phase.name,
            "door_position": self.door_position,
            "door_target": self.config.opening_distance,
            "door_success_threshold": self.config.success_threshold,
            "door_reference": (
                self.opening_plan.door_reference(
                    float(self.data.time) - (self._opening_started_time or 0.0)
                )
                if self.opening_plan is not None and self._opening_started_time is not None
                else 0.0
            ),
            "solver_success": self.solver_success,
            "solver_message": self.solver_message,
            "grasp_contacts": self.grasp_contact_count(),
            "tracking_error": self.tracking_error(),
            "success": self.success,
            "door_open_success": self.door_open_success,
            "door_position_at_success": self.door_position_at_success,
            "door_position_peak": self.door_position_peak,
            "door_position_after_release": self.door_position_after_release,
            "final_door_position": self.door_position,
            "cleanup_success": self.cleanup_success,
            "episode_complete": self.episode_complete,
            "failure_reason": self.failure_reason,
            "phase_audit": {
                name: dict(result) for name, result in self.phase_audit.items()
            },
            "dr": self.dr.to_dict(),
            "pregrasp": self.pregrasp_report,
            "grasp_quality": self.grasp_quality,
            "casadi": self.metrics.get("casadi", {}),
            "execution": self.execution_metrics() if self.done else {},
            "demo": self.demo_validity() if self.done else {},
        }


# ---------------------------------------------------------------------------------------
# Agent: the task's controller, behind SIMPLE's agent interface
# ---------------------------------------------------------------------------------------


class H2DoorAgent:
    """Drives the door task through SIMPLE's normal datagen loop.

    The approach now uses the same cuRobo MotionGen architecture as G1, but candidate
    probing, intentional handle contact and the grasp-constrained CasADi opening still
    belong to this task's phase controller. This adapter exposes that controller through
    the ordinary ``simple.cli.datagen`` path.

    The action it reports is the joint target the controller has commanded, sampled at the
    environment rate. The controller keeps re-evaluating the same trajectory at the physics
    rate underneath, which is why the recorded action is a faithful 30 Hz view of the
    motion rather than a coarser one driving it.
    """

    def __init__(self, task: H2OpenCNCDoorTask, env=None, **kwargs: Any) -> None:
        self.task = task
        self.env = env
        self.debug = bool(kwargs.get("debug", False))
        self._exhausted = False

    @property
    def _controller(self) -> "H2DoorOpeningController | None":
        return getattr(self.env, "controller", None) if self.env is not None else None

    def synthesize(self, *args: Any, **kwargs: Any):
        """Planning is performed by the controller against the episode's live scene."""
        return True

    def get_action(self, observation=None, info=None, **kwargs: Any) -> ActionCmd:
        controller = self._controller
        if controller is None:
            raise RuntimeError("[h2-door] the agent needs the environment's controller")
        if self._exhausted or controller.done:
            raise StopIteration
        targets = {name: float(value) for name, value in zip(ACTION_JOINTS, controller.action())}
        return ActionCmd("joint_position", target_qpos=targets)

    def reset(self, **kwargs: Any) -> None:
        self._exhausted = False
