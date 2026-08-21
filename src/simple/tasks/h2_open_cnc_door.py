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
from typing import Any, Dict, List, Tuple

import numpy as np
from gymnasium import spaces

from simple.assets.asset_manager import AssetManager
from simple.assets.mc70 import (
    DOOR_ACTUATOR, DOOR_BODY, DOOR_JOINT, HANDLE_SITE, MC70Asset, STATIC_BODY,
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
    RETREAT_DISTANCE, RETREAT_DURATION, RETREAT_HANDOFF_EXTRA_MARGIN,
    RETREAT_INITIAL_BOUND_TOLERANCE,
)
from simple.robots.h2_inspire import ACTUATED_JOINTS, CLOSED_HAND, H2Inspire, OPEN_HAND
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

#: Task-specific open-hand preformation used while approaching the handle. The generic
#: ``OPEN_HAND`` extends the thumb but leaves it relatively close to the fingers; this
#: small thumb-1 angle abducts it before the hand reaches the bar.
PREGRASP_HAND: Dict[str, float] = {
    **OPEN_HAND,
    "thumb_1_joint": 0.3,
}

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
#: Past +15 the grip itself collapses (194 N -> 65 N, opposition 172 deg -> 119 deg) because
#: the fingers stop wrapping the bar, so +15 is the end of the usable range rather than a
#: minimum of the force. It reduces the axial fraction of the grip from 7.8 % to 4.9 %; the
#: rest of the reduction comes from not squeezing 190 N to move a 1 N load (GRASP_STRENGTH).
PREGRASP_BAR_ANGLE = np.deg2rad(15.0)

#: Contact tuning for the passive linear guide and the rubberized fingers.
DOOR_FRICTIONLOSS = 1.0
FINGER_FRICTION = 3.0

#: Actuator stiffness relative to the model's own gains, per phase.
#:
#: The reference implementation softened the grasp to 0.25 so the arm complies with the
#: handle instead of fighting it as the fingers close, and reported the resulting waist
#: tilt settling "a few degrees off zero", inside the +-5 degree task limit. Measured here
#: it does not: the closing fingers load the pinned door and the torso settles at
#:
#:     scale 0.25 -> waist pitch 0.132 rad (7.6 deg)   outside the limit
#:     scale 0.50 -> 0.091 rad (5.2 deg)               outside the limit
#:     scale 1.00 -> 0.064 rad (3.7 deg)               inside, 7 grasp contacts
#:
#: The optimizer binds node 0 to the measured state, so a torso outside the task limit
#: makes the opening unplannable -- and relaxing the limit instead would let it plan from
#: an attitude the task declares illegal. Full gain is used, which is the same value the
#: reference already uses for the opening phase itself.
PREGRASP_STIFFNESS_SCALE = 1.00
GRASP_STIFFNESS_SCALE = 1.00
OPENING_STIFFNESS_SCALE = 1.00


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
ACTION_JOINTS: Tuple[str, ...] = OPENING_CHAIN + tuple(f"right_{s}" for s in CLOSED_HAND)

#: The proprioceptive state vector: every actuated joint, then the door.
STATE_JOINTS: Tuple[str, ...] = tuple(ACTUATED_JOINTS) + (DOOR_JOINT,)


#: Level-1 randomization ranges. Deliberately small: the objective is to prove the expert
#: stack can synthesize *different* successful demonstrations, not to maximize variation.
#: Every value is a half-width -- the sample is uniform on [-w, +w] around the nominal.
LEVEL1_RANGES: Dict[str, float] = {
    #: Robot placement, in the **nominal pelvis frame**: +X toward the machine, +Y to the
    #: robot's left. Expressed there rather than in world so the numbers mean something
    #: about the task rather than about the MC70's CAD origin.
    "longitudinal": 0.02,
    "lateral": 0.02,
    "yaw": np.deg2rad(2.0),
    #: Where on the handle bar the palm aims, along the site's +Z (the bar axis). The bar
    #: is 0.923 m long, so +-3 cm stays well inside it.
    "grasp_height": 0.03,
    #: How far in front of the handle the palm waits, along the handle's approach axis.
    "standoff": 0.01,
    #: Door load, as a fraction of the nominal frictionloss.
    "door_friction": 0.20,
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

    @classmethod
    def sample(cls, level: int, rng) -> "DoorTaskDR":
        """Draw a sample for ``level`` from ``rng``. Level 0 is the nominal task."""
        if level <= 0:
            return cls()
        span = LEVEL1_RANGES
        return cls(
            longitudinal=float(rng.uniform(-span["longitudinal"], span["longitudinal"])),
            lateral=float(rng.uniform(-span["lateral"], span["lateral"])),
            yaw=float(rng.uniform(-span["yaw"], span["yaw"])),
            grasp_height=float(rng.uniform(-span["grasp_height"], span["grasp_height"])),
            standoff=float(PREGRASP_STANDOFF + rng.uniform(-span["standoff"], span["standoff"])),
            door_frictionloss=float(
                DOOR_FRICTIONLOSS * (1.0 + rng.uniform(-span["door_friction"], span["door_friction"]))
            ),
        )

    def to_dict(self) -> Dict[str, float]:
        return {
            "longitudinal": self.longitudinal, "lateral": self.lateral, "yaw": self.yaw,
            "grasp_height": self.grasp_height, "standoff": self.standoff,
            "door_frictionloss": self.door_frictionloss,
        }


#: How many cuRobo IK branches to rank.
#:
#: Level 0 used to take a single unranked branch, which meant the physical probe could only
#: accept it or abort the episode -- there was nothing to select between, and a poor grasp
#: had no competition. Six gives the probe a real choice at the nominal task while staying
#: cheap: the probe already stops after ``PROBE_TOP_K`` viable candidates, so the extra cost
#: is the kinematic screen (microseconds) for the branches that are never probed.
IK_CANDIDATES_BY_LEVEL = {0: 6}
IK_CANDIDATES_DEFAULT = 12

#: The validated nominal pregrasp, in OPENING_CHAIN order. Candidates are scored partly by
#: how close they stay to it, because it is the posture the whole pipeline was tuned on.
#: Re-measured when the hand was rolled about the bar (:data:`PREGRASP_BAR_ANGLE`); the
#: previous value described the fingertip pose and would have pulled the ranking back
#: towards it.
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
PREGRASP_MAX_POSITION_ERROR = 0.03      # m, palm vs its target after the blend
PREGRASP_MAX_ORIENTATION_ERROR = 0.35   # rad
PREGRASP_MAX_PENETRATION = 2e-3         # m, along the whole approach

#: The probe settles the arm at the candidate pose before closing, so the closure starts
#: from the same quasi-static condition the real approach converges to.
PROBE_SETTLE = 0.20
#: Probe sampling stride, in physics steps (25 steps = 50 ms).
PROBE_SAMPLE_STRIDE = 25

#: How many kinematically-screened branches get a physical probe, and for how long.
#:
#: The horizon is the *whole* closure ramp. A shorter one was used when the only questions
#: were contact counts, but the probe now measures the force the closure stores against the
#: pinned door, and a partial squeeze does not have it yet: truncating at 1.0 s leaves the
#: fingers a quarter closed and reports one contact for candidates that end up holding the
#: bar with five digits. Running the full ramp costs about 20 % more probe wall time and
#: makes the force reading the same quantity the grasp gate will later measure for real.
#:
#: Top-3 because the probe reorders rather than filters: all branches share the same tool
#: pose (they differ only in the arm's null space), so probing three is enough to find one
#: whose fingers actually wrap the bar. 16/16 calibration seeds found a viable branch
#: inside the first three.
PROBE_TOP_K = 3
#: If none of the top-K is viable the search extends this deep before giving up. Measured
#: need: for one calibration sample the top-ranked branch fails the probe *and* the real
#: grasp, while ranks 8 and 11 both work -- viable branches can sit well down the
#: kinematic ranking, and a probe costs 0.93 s against 33 s for a wasted episode.
PROBE_MAX_PROBES = 8
PROBE_HORIZON = 2.0

#: Probe viability thresholds. The contact-shape bounds below were set from 16 matched
#: probe-vs-real measurements on candidates the episode then executed and grasped
#: successfully; each sits just outside that population, so a known-good branch is never
#: rejected while a branch that fails to wrap the bar is. They are necessary and not
#: sufficient -- a hand can satisfy every one of them and still be storing enough force in
#: the pinned door to ruin the opening, which is what the force gates further down catch.
PROBE_MIN_CONTACTS = 3
PROBE_MIN_DIGITS = 3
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
#: Capacity is ``FINGER_FRICTION * total normal force``; at 10x the pull's demand, the
#: nominal grasp clears it with a further 5x margin.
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
    if report["machine_contact"]:
        reasons.append(f"machine contact: {report['machine_contact']}")
    if report["contacts"] < PROBE_MIN_CONTACTS:
        reasons.append(f"{report['contacts']} contacts")
    if len(report["digits"]) < PROBE_MIN_DIGITS:
        reasons.append(f"{len(report['digits'])} digits")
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
    RETREAT = auto()
    RETURN_HOME = auto()
    COMPLETE = auto()
    FAILED = auto()


#: Phases that run after the door is open. The episode is not over at success.
CLEANUP_PHASES = (DoorPhase.RELEASE, DoorPhase.RETREAT, DoorPhase.RETURN_HOME)


@dataclass(frozen=True)
class DoorTaskConfig:
    """Timing, targets and thresholds. Deterministic: nothing here is sampled."""

    approach_duration: float = 3.0
    grasp_delay: float = 0.5
    grasp_duration: float = 2.0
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
    opening_tolerance: float = 0.015
    hold_duration: float = 1.0

    #: Cleanup. Releasing is *not* grasp acquisition read backwards, though it reuses the
    #: contact threshold. The hand opens in 0.8 s while the palm takes 2.0 s to withdraw, so
    #: the fingers are clear of the bar before the arm has travelled far. Matching the two
    #: durations means the hand is still holding on for the whole withdrawal and tows the
    #: door back with it: measured over the same episode, an 0.8 s opening drags the door
    #: 57 mm, a 1.2 s opening 163 mm and a 2.0 s opening 181 mm.
    release_ramp_duration: float = 0.8
    contact_loss_timeout: float = 0.3
    retreat_distance: float = RETREAT_DISTANCE
    retreat_duration: float = RETREAT_DURATION
    home_duration: float = 4.0
    #: Joint speed at or below which the return-home motion counts as settled, in rad/s
    #: over the chain. The return trajectory finishes while the arm is still moving -- the
    #: wrists are the softest joints on the robot (kp 4) and relax with a time constant of
    #: seconds -- so ending the episode when the last waypoint was *commanded* would record
    #: the least representative instant of the whole motion.
    return_settle_velocity: float = 0.010
    #: Per-phase deadlines, so no cleanup phase can hang the episode.
    release_timeout: float = 8.0
    retreat_timeout: float = 8.0
    home_timeout: float = 15.0

    @property
    def release_duration(self) -> float:
        """How long the hand takes to open again."""
        return self.release_ramp_duration

    @property
    def return_settle_dwell(self) -> float:
        """How long the return must stay slow to count as settled: the contact dwell."""
        return self.contact_loss_timeout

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

    #: The agent that drives this task. The datagen CLI uses it instead of its default
    #: motion-planner agent, which plans free-space grasps and has nothing to do here.
    agent_cls: str = "simple.tasks.h2_open_cnc_door:H2DoorAgent"

    #: Reuse one cuRobo IK solver for the whole process (~20 s an episode saved). ``None``
    #: means *auto*: off at dr_level 0 and on above it. Level 0 is the reproducible nominal
    #: path and takes a single unranked IK branch, so it must not inherit solver state from
    #: whatever ran before it; a level-1 campaign ranks and gates a pool of branches, which
    #: is exactly what makes the reuse safe there. See ``_ik_solver`` for the measurements.
    persistent_ik_solver: bool | None = None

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
        self.dr_sample = DoorTaskDR()
        #: Filled by the controller as the episode ends; recorded in ``state_dict``.
        self.last_quality: Dict[str, Any] = {}
        self.config = config or DoorTaskConfig()
        self._width, self._height = width, height
        self._build_layout()

    def _build_layout(self) -> None:
        """Build the fixed scene. Called once per episode; nothing here is sampled."""
        width, height = self._width, self._height
        self.robot = H2Inspire()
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

        scene = _DoorScene()
        layout.add_primitive("table", scene.table)
        layout.scene = scene

        # Lighting is part of the scene description, not of the renderer: one key and one
        # weaker fill, declared once and consumed by both the rasterizer and Nyx.
        for spec in NOMINAL_LIGHTS:
            light = Light(uid=spec["uid"], type="directional")
            light.light_direction = spec["direction"]
            light.light_intensity = spec["intensity"]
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
        """``state`` (44,) plus the external RGB camera."""
        image = spaces.Box(low=0, high=255, shape=(self._height, self._width, 3),
                           dtype=np.uint8)
        # Insertion order is the recorded order: state, then cameras in CAMERA_ORDER.
        spec = {"state": spaces.Box(low=-np.inf, high=np.inf, shape=(len(STATE_JOINTS),),
                                    dtype=np.float32)}
        for name in CAMERA_ORDER:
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
        """A *recordable* episode: the door opened **and** the demonstration is usable.

        Task success alone is one scalar -- see ``H2DoorOpeningController.demo_validity``.
        Gating termination on both is what keeps a poor demonstration out of the dataset,
        because the recorder keeps an episode only when its final reward is high.
        """
        info = info or {}
        if not (info.get("door_open_success") and info.get("episode_complete")):
            return False
        demo = info.get("demo") or {}
        return bool(demo.get("valid", False)) if demo else False

    def compute_reward(self, info: Dict[str, Any] | None = None, **kwargs) -> float:
        """1.0 on a physically opened door, 0.0 otherwise.

        The LeRobot recorder keeps an episode when the final reward is above 0.9, so this
        is what makes a successful episode land in the dataset.
        """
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


#: cuRobo's random-restart seed. Constant so the candidate pool is reproducible and
#: independent of which episode happened to build the solver.
NOMINAL_IK_SEED = 1531

#: Process-wide cuRobo IK solver. Immutable configuration, ~20 s to build.
_IK_SOLVER = None


class H2DoorOpeningController:
    """Runs the task against a live MuJoCo model: phases, commands, success.

    MuJoCo is stepped by the caller; this only writes actuator targets and the applied
    bias force, and reads state back. It never advances physics itself, and it never
    writes ``door_slide`` except to hold it shut before the opening starts.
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
        #: Furthest the door ever reached. The hand withdraws while the fingers are still
        #: opening, so the door is dragged back a little before it is free; the peak is
        #: what the opening achieved, the final value is where the passive door settled.
        self.door_position_peak = 0.0
        self.door_position_after_release = 0.0
        self.retreat_plan = None
        self.retreat_started_time: float | None = None
        self.retreat_failure = ""
        self.home_target: np.ndarray | None = None
        self.home_started_time: float | None = None
        self.home_failure = ""
        self.cleanup_success = False
        self._release_started_time: float | None = None
        self._contact_lost_since: float | None = None
        self._settled_since: float | None = None
        self._cleanup_contacts: List[str] = []
        self._cleanup_tracking: List[float] = []
        self.pregrasp_report: Dict[str, Any] = {}
        # cuRobo's own seed is a *constant* at every DR level, not the episode seed. Two
        # reasons: the solver is built once per process, so an episode-dependent seed would
        # make every later episode inherit whichever one happened to build it; and the
        # candidate pool is already deterministic given the goal, so episode variation
        # should come from the sampled task geometry rather than from the solver's random
        # restarts. The pool is ranked (see solve_pregrasp), so this is not the level-0
        # "trust one branch" behaviour -- it is a fixed, reproducible set to choose from.
        self.ik_seed = NOMINAL_IK_SEED
        self.config = task.config
        self.verbose = verbose

        self.phase = DoorPhase.INITIALIZE
        self.phase_started = 0.0
        self.opening_plan = None
        self.solver_success = False
        self.solver_message = ""
        self.failure_reason = ""

        self._door_qpos_address = int(model.joint(DOOR_JOINT).qposadr[0])
        self._door_dof_address = int(model.joint(DOOR_JOINT).dofadr[0])
        self._handle_site_id = int(model.site(HANDLE_SITE).id)
        self._gaze_site_id = int(model.site(HEAD_GAZE_TARGET).id)
        mount = H2Inspire.camera_mounts["eye_in_head"]
        self._head_camera_body_id = int(model.body(mount.parent_link).id)
        self._head_camera_offset = np.asarray(mount.position, dtype=float)
        self._head_pitch_joint_id = int(model.joint("head_pitch_joint").id)
        self._head_pitch_command = float(data.qpos[model.joint("head_pitch_joint").qposadr[0]])
        self._head_yaw_joint_id = int(model.joint("head_yaw_joint").id)
        self._head_yaw_command = float(data.qpos[model.joint("head_yaw_joint").qposadr[0]])
        self._head_gaze: Dict[str, float] = {}
        self._door_joint_id = int(model.joint(DOOR_JOINT).id)
        self._door_body_id = int(model.body(DOOR_BODY).id)
        self._closed_door_position = float(data.qpos[self._door_qpos_address])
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
        self._mujoco = mujoco

    # -- setup -------------------------------------------------------------------------

    def _capture_baseline(self) -> _Baseline:
        actuator_ids, dof_addresses = [], []
        for joint_name in OPENING_CHAIN:
            actuator_ids.append(int(self.model.actuator(H2Inspire.actuator_name(joint_name)).id))
            dof_addresses.append(int(self.model.joint(joint_name).dofadr[0]))
        actuator_ids = np.asarray(actuator_ids, dtype=int)
        return _Baseline(
            joint_names=OPENING_CHAIN,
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
        """Right-hand contacts against the door. The grasp is physical, not scripted."""
        import mujoco

        count = 0
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            names = [
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY,
                                  int(self.model.geom_bodyid[geom]))
                for geom in (contact.geom1, contact.geom2)
            ]
            if DOOR_BODY not in names:
                continue
            other = names[1] if names[0] == DOOR_BODY else names[0]
            if other is None:
                continue
            if other.startswith(self._finger_body_prefixes) or other in self._palm_bodies:
                count += 1
        return count

    def hand_contact_detail(self) -> Dict[str, Any]:
        """Which right-hand links touch the door, and how deep."""
        import mujoco

        links, penetration, count = set(), 0.0, 0
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            names = [
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY,
                                  int(self.model.geom_bodyid[geom]))
                for geom in (contact.geom1, contact.geom2)
            ]
            if DOOR_BODY not in names:
                continue
            other = names[1] if names[0] == DOOR_BODY else names[0]
            if other is None:
                continue
            if other.startswith(self._finger_body_prefixes) or other in self._palm_bodies:
                links.add(other)
                penetration = min(penetration, float(contact.dist))
                count += 1
        digits = {
            finger for finger in ("thumb", "index", "middle", "ring", "little")
            if any(link.startswith(f"right_{finger}_") for link in links)
        }
        return {"contacts": count, "links": sorted(links), "digits": sorted(digits),
                "penetration": penetration}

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
        """Net hand-to-door contact wrench, and how the hand is carrying it.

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
            other = names[1] if names[0] == DOOR_BODY else names[0]
            if not (other.startswith(self._finger_body_prefixes) or other in self._palm_bodies):
                continue
            mujoco.mj_contactForce(self.model, data, index, force)
            frame = np.asarray(contact.frame, dtype=float).reshape(3, 3)
            world = frame.T @ force[:3]
            if names[0] == DOOR_BODY:
                world = -world
            wrench += world
            normal += abs(float(force[0]))
            tangent += float(np.linalg.norm(force[1:3]))
            if other in self._distal_bodies:
                distal += 1
            elif other in self._proximal_bodies:
                proximal += 1
            elif other in self._palm_bodies:
                palm += 1
            direction = -frame[0] if names[0] == DOOR_BODY else frame[0]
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
            reasons.append(f"only {detail['contacts']} hand/door contacts")
        if len(detail["digits"]) < GRASP_MIN_DIGITS:
            reasons.append(f"only {len(detail['digits'])} digits in contact")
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

    def _command_chain(self, positions: np.ndarray) -> None:
        for name, value in zip(OPENING_CHAIN, positions):
            self.data.actuator(H2Inspire.actuator_name(name)).ctrl = float(value)

    def _command_right_hand(self, targets: Dict[str, float]) -> None:
        """Only the six master joints are ever commanded; the mimics are MuJoCo's."""
        for suffix, value in targets.items():
            self.data.actuator(H2Inspire.actuator_name(f"right_{suffix}")).ctrl = float(value)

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

    def _ik_solver(self):
        """The cuRobo IK solver.

        Its configuration is immutable -- same robot, same thresholds, same fixed seed --
        so it is built once per process and reused, which is worth ~20 s an episode.

        **The reuse costs per-seed reproducibility.** cuRobo's IK carries internal state
        across calls, so the candidate pool an episode sees depends on how many solves ran
        before it; re-seeding torch does not reset it (measured: two identical resets still
        differ by 0.32 rad in the returned branch). A *campaign* is still reproducible --
        same seeds in the same order in one process give the same episodes -- but replaying
        one seed on its own may pick a different branch. That is why the pool is ranked and
        gated rather than trusted. Set ``H2OpenCNCDoorTask.persistent_ik_solver = False``
        to trade the 20 s back for per-seed reproducibility.
        """
        global _IK_SOLVER
        persistent = getattr(self.task, "persistent_ik_solver", None)
        if persistent is None:
            persistent = self.task.dr.level > 0
        if not persistent:
            _IK_SOLVER = None
        if _IK_SOLVER is None:
            from curobo.types.base import TensorDeviceType
            from curobo.types.robot import RobotConfig
            from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig

            tensor_args = TensorDeviceType()
            config = RobotConfig.from_dict(H2Inspire.curobo_robot_cfg(), tensor_args)
            _IK_SOLVER = IKSolver(
                IKSolverConfig.load_from_robot_config(
                    config, None, rotation_threshold=0.05, position_threshold=0.005,
                    num_seeds=50, self_collision_check=True, self_collision_opt=True,
                    tensor_args=tensor_args, use_cuda_graph=False,
                    seed=self.ik_seed, use_fixed_samples=True,
                )
            )
        return _IK_SOLVER

    def _is_expected_approach_contact(self, bodies) -> bool:
        """Is this contact the hand arriving at the handle rather than a collision?

        The approach ends with the open hand around the bar, so right-hand links touching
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

    def _screen_candidate(self, chain: np.ndarray) -> Tuple[bool, str, Dict[str, float]]:
        """Fly the approach kinematically and check it is safe and lands on the handle.

        Pure kinematics on a scratch ``MjData``: no physics, no effect on the live state,
        and cheap enough to run for every ranked candidate before committing 33 s of
        simulation to one.
        """
        import mujoco

        if self._scratch is None:
            self._scratch = mujoco.MjData(self.model)
        scratch = self._scratch
        mujoco.mj_resetData(self.model, scratch)

        target_position, target_rotation = self._pregrasp_target_pose()
        worst_penetration = 0.0
        machine_hit = ""
        for fraction in np.linspace(0.0, 1.0, 21):
            blended = (1.0 - fraction) * self._approach_start + fraction * chain
            for name, value in zip(OPENING_CHAIN, blended):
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
                        include_approach: bool = True) -> Dict[str, Any]:
        """Short physical rollout of one candidate's grasp, in scratch state.

        Real dynamics, real contacts, real compliant closure -- the same control law the
        episode uses, on the same model, with the door pinned exactly as the grasp phase
        pins it. The only thing simplified is the *approach*: the arm starts at the
        candidate configuration and settles there under its own gains rather than flying
        the 3 s blend, because the blend converges to that pose anyway and the probe is
        about what happens once the fingers close.

        Nothing is welded, repositioned, disabled or force-set: the hand is commanded and
        the contacts are whatever MuJoCo produces.
        """
        import mujoco

        scratch = self._scratch_from_live()
        for suffix, value in PREGRASP_HAND.items():
            scratch.actuator(H2Inspire.actuator_name(f"right_{suffix}")).ctrl = float(value)
        mujoco.mj_forward(self.model, scratch)

        timestep = float(self.model.opt.timestep)
        closed_door = self._closed_door_position
        start_time = float(scratch.time)
        samples: List[Dict[str, float]] = []
        machine_contact = ""

        # The approach is *flown*, not skipped. Measured: the compliant arm is still
        # converging when the fingers start to close -- one sample arrives 204 mm from its
        # target and still grasps -- so a probe that starts settled at the candidate pose
        # tests a state the robot is never actually in when the closure begins.
        approach = self.config.approach_duration + self.config.grasp_delay if include_approach else 0.0
        total = approach + settle + horizon
        steps = max(1, int(round(total / timestep)))
        for step in range(steps):
            elapsed = step * timestep
            if elapsed < approach:
                blend = min(elapsed / self.config.approach_duration, 1.0)
                target = (1.0 - blend) * self._approach_start + blend * chain
            else:
                target = chain
            for name, value in zip(OPENING_CHAIN, target):
                scratch.actuator(H2Inspire.actuator_name(name)).ctrl = float(value)

            # Same closure ramp and strength as the episode, so a truncated probe is a
            # faithful prefix of the real motion rather than a different one.
            alpha = max(0.0, (elapsed - approach - settle)) / self.config.grasp_duration
            for suffix, value in hand_closure_targets(
                min(alpha, 1.0) * self.config.grasp_strength
            ).items():
                scratch.actuator(H2Inspire.actuator_name(f"right_{suffix}")).ctrl = float(value)

            # The door stays pinned exactly as it is during the real grasp phase, so the
            # probe measures grasp formation and not accidental door motion.
            scratch.qpos[self._door_qpos_address] = closed_door
            scratch.qvel[self._door_dof_address] = 0.0

            mujoco.mj_forward(self.model, scratch)
            scratch.qfrc_applied[self._baseline.dof_addresses] = scratch.qfrc_bias[
                self._baseline.dof_addresses
            ]
            mujoco.mj_step(self.model, scratch)

            if elapsed >= approach + settle and step % PROBE_SAMPLE_STRIDE == 0:
                detail = self._contact_detail(scratch)
                if detail["machine"]:
                    machine_contact = detail["machine"]
                samples.append({
                    "t": elapsed - approach - settle,
                    "contacts": detail["contacts"],
                    "digits": len(detail["digits"]),
                    "penetration": detail["penetration"],
                    "palm": self._palm_handle_distance(scratch),
                    "thumb": float(scratch.joint("right_thumb_2_joint").qpos[0]),
                    "finger_speed": float(np.max(np.abs([
                        scratch.joint(f"right_{f}_1_joint").qvel[0]
                        for f in ("thumb", "index", "middle", "ring", "little")
                    ]))),
                })

        mujoco.mj_forward(self.model, scratch)
        final = self._contact_detail(scratch)
        wrench = self.grasp_wrench(scratch)
        opening_force = self.expected_opening_force()
        tail = samples[max(0, len(samples) - max(1, len(samples) // 3)):]
        return {
            "horizon": horizon,
            "contacts": final["contacts"],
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
            "finger_speed": samples[-1]["finger_speed"] if samples else 0.0,
            "thumb": samples[-1]["thumb"] if samples else 0.0,
            # Persistence over the last third of the rollout: a grasp that forms and then
            # slips off looks the same as a good one if only the final instant is read.
            "persistence": float(np.mean([s["contacts"] >= 1 for s in tail])) if tail else 0.0,
            "digits_persistent": float(np.min([s["digits"] for s in tail])) if tail else 0.0,
            "samples": samples,
            "elapsed_sim": float(scratch.time) - start_time,
        }

    def _contact_detail(self, data) -> Dict[str, Any]:
        """Hand/door contact detail for an arbitrary ``MjData`` (live or scratch)."""
        import mujoco

        links, penetration, count, machine = set(), 0.0, 0, ""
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
            other = names[1] if names[0] == DOOR_BODY else names[0]
            if other.startswith(self._finger_body_prefixes) or other in self._palm_bodies:
                links.add(other)
                penetration = min(penetration, float(contact.dist))
                count += 1
            elif contact.dist < -1e-3:
                machine = f"{other} <-> {DOOR_BODY}"
        digits = {
            finger for finger in ("thumb", "index", "middle", "ring", "little")
            if any(link.startswith(f"right_{finger}_") for link in links)
        }
        return {"contacts": count, "links": sorted(links), "digits": digits,
                "penetration": penetration, "machine": machine}

    def _palm_handle_distance(self, data) -> float:
        palm = np.asarray(data.site("right_palm_site").xpos, dtype=float)
        handle = np.asarray(data.site_xpos[self._handle_site_id], dtype=float)
        return float(np.linalg.norm(palm - handle))

    def ranked_candidates(self) -> List[Dict[str, Any]]:
        """Every IK branch cuRobo returned, scored, ranked and kinematically screened."""
        import mujoco
        import torch
        from curobo.types.base import TensorDeviceType
        from curobo.types.math import Pose as CuroboPose

        position, rotation = self._pregrasp_target_pose()
        quaternion = np.empty(4)
        mujoco.mju_mat2Quat(quaternion, rotation.reshape(-1))

        solver = self._ik_solver()
        tensor_args = TensorDeviceType()
        goal = CuroboPose(
            torch.tensor([position.tolist()], device=tensor_args.device, dtype=torch.float32),
            torch.tensor([quaternion.tolist()], device=tensor_args.device, dtype=torch.float32),
        )
        torch.manual_seed(self.ik_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.ik_seed)
        wanted = IK_CANDIDATES_BY_LEVEL.get(self.task.dr.level, IK_CANDIDATES_DEFAULT)
        result = solver.solve_single(goal, return_seeds=wanted)
        success = result.success[0].detach().cpu().numpy().astype(bool)
        solutions = result.solution[0].detach().cpu().numpy()
        if not success.any():
            raise RuntimeError(
                f"cuRobo found no pregrasp IK solution for the handle "
                f"(best position error {float(result.position_error.min()):.4f} m)"
            )

        ranked = []
        for index in np.flatnonzero(success):
            by_name = dict(zip(solver.kinematics.joint_names, solutions[index]))
            chain = self._approach_start.copy()
            for slot, name in enumerate(OPENING_CHAIN):
                if name in by_name:
                    chain[slot] = float(by_name[name])
            score, terms = self._score_candidate(chain)
            ranked.append({"score": score, "seed_index": int(index), "chain": chain,
                           "terms": terms})
        ranked.sort(key=lambda entry: entry["score"])
        for rank, entry in enumerate(ranked):
            ok, reason, metrics = self._screen_candidate(entry["chain"])
            entry.update(rank=rank, screen_ok=ok, screen_reason=reason, screen=metrics)
        return ranked

    def solve_pregrasp(self) -> np.ndarray:
        """Choose a pregrasp: rank the IK branches, screen them, then physically probe.

        Two stages. **A** is the cheap kinematic ranking and screen. **B** is a short
        MuJoCo rollout of the top candidates in scratch state, which is what actually
        decides -- a branch can be kinematically perfect and still fail to close around
        the bar, and only physics knows which.

        Returns the best viable candidate. If none is viable the attempt is rejected here,
        before the real closure, before CasADi and before the 25 s pull.
        """
        ranked = self.ranked_candidates()
        screened = [entry for entry in ranked if entry["screen_ok"]]
        rejections = [
            {"rank": entry["rank"], "stage": "kinematic", "score": entry["score"],
             "reason": entry["screen_reason"]}
            for entry in ranked if not entry["screen_ok"]
        ]

        probed: List[Dict[str, Any]] = []
        probe_started = time.perf_counter()
        for entry in screened[:PROBE_MAX_PROBES]:
            report = self.probe_candidate(entry["chain"], horizon=PROBE_HORIZON)
            viable, reasons = probe_viability(report)
            probed.append({**entry, "probe": report, "probe_viable": viable,
                           "probe_reasons": reasons})
            if not viable:
                rejections.append({"rank": entry["rank"], "stage": "probe",
                                   "score": entry["score"], "reason": "; ".join(reasons)})
            # Normally stop after the top-K, which is enough to choose a good branch on
            # quality. Keep going only when nothing viable has turned up yet.
            if len(probed) >= PROBE_TOP_K and any(e["probe_viable"] for e in probed):
                break
        probe_seconds = time.perf_counter() - probe_started

        viable = [entry for entry in probed if entry["probe_viable"]]
        self.pregrasp_report = {
            "candidates": len(ranked), "screened": len(screened), "probed": len(probed),
            "viable": len(viable), "probe_seconds": probe_seconds,
            "probe_horizon": PROBE_HORIZON, "rejections": rejections,
        }
        if not viable:
            raise RuntimeError(
                f"no pregrasp candidate passed the physical probe "
                f"({len(ranked)} ranked, {len(screened)} screened, {len(probed)} probed); "
                f"reasons: {[r['reason'] for r in rejections[-3:]]}"
            )

        # Ranked on the mechanics of the probed grasp, not on how many contacts it made.
        # The previous key was (-digits, -persistence, -contacts, score), which preferred a
        # hand with five fingertips spread over the bar to one with fewer digits properly
        # wrapped -- and was blind to the axial preload that decides what the door does when
        # the pin comes off.
        opening_force = self.expected_opening_force()
        for entry in viable:
            entry["cost"] = grasp_cost(entry["probe"], entry["score"], opening_force)
        best = min(viable, key=lambda entry: entry["cost"])
        self.pregrasp_report.update({
            "selected_rank": best["rank"], "selected_seed_index": best["seed_index"],
            "score": best["score"], "terms": best["terms"], "screen": best["screen"],
            "cost": best["cost"],
            "costs": sorted(round(float(entry["cost"]), 4) for entry in viable),
            "probe": {key: best["probe"][key] for key in
                      ("contacts", "digits", "persistence", "digits_persistent",
                       "penetration", "palm", "door_creep", "machine_contact",
                       "finger_speed", "thumb", "f_axial", "f_normal", "f_tangent",
                       "axial_ratio", "axial_limit", "grip_capacity", "grip_required",
                       "distal_contacts", "proximal_contacts", "palm_contacts",
                       "opposition_deg", "slip")},
        })
        return best["chain"]

    # -- the phase machine -------------------------------------------------------------

    def _enter(self, phase: DoorPhase) -> None:
        if self.verbose and phase is not self.phase:
            print(f"[h2-door] {self.phase.name} -> {phase.name} "
                  f"at t={float(self.data.time):.2f}s door={self.door_position:.4f} m")
        self.phase = phase
        self.phase_started = float(self.data.time)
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
            # One clock for the retreat, started here and never restarted, so the plan does
            # not jump back to its first waypoint at the RELEASE -> RETREAT boundary.
            self._release_started_time = float(self.data.time)
            self.retreat_started_time = float(self.data.time)
            self._contact_lost_since = None
        elif phase is DoorPhase.RETURN_HOME:
            self.home_started_time = float(self.data.time)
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
        # The head tracks the work for the whole episode, in every phase.
        self._command_head()

        if self.phase is DoorPhase.INITIALIZE:
            # A caller may pre-select the candidate (calibration harnesses do this so the
            # probed branch and the executed branch are provably the same one).
            forced = getattr(self, "_forced_chain", None)
            self._approach_goal = self.solve_pregrasp() if forced is None else forced
            self._command_right_hand(PREGRASP_HAND)
            self._enter(DoorPhase.APPROACH)

        elif self.phase is DoorPhase.APPROACH:
            # A timed blend from the initial configuration to the IK solution. The palm
            # travels through free space in front of the robot; every sample is checked
            # against real contacts by the task's dense validation test.
            alpha = min(self._elapsed() / self.config.approach_duration, 1.0)
            self._command_chain(
                (1.0 - alpha) * self._approach_start + alpha * self._approach_goal
            )
            self._command_right_hand(PREGRASP_HAND)
            if alpha >= 1.0 and self._elapsed() >= (
                self.config.approach_duration + self.config.grasp_delay
            ):
                self._enter(DoorPhase.GRASP)

        elif self.phase is DoorPhase.GRASP:
            self._command_chain(self._approach_goal)
            alpha = min(self._elapsed() / self.config.grasp_duration, 1.0)
            self._command_right_hand(hand_closure_targets(alpha * self.config.grasp_strength))
            if self._elapsed() >= self.config.grasp_duration + self.config.grasp_hold_duration:
                self.grasp_quality = self.measure_grasp()
                if not self.grasp_quality["accepted"]:
                    self.failure_reason = "grasp rejected: " + "; ".join(
                        self.grasp_quality["reasons"]
                    )
                    self._enter(DoorPhase.FAILED)
                else:
                    self._enter(DoorPhase.OPTIMIZE_OPENING)

        elif self.phase is DoorPhase.OPTIMIZE_OPENING:
            self._command_chain(self._read_chain())
            self.optimize_opening()
            self._enter(DoorPhase.EXECUTE_OPENING if self.solver_success else DoorPhase.FAILED)

        elif self.phase is DoorPhase.EXECUTE_OPENING:
            assert self.opening_plan is not None and self._opening_started_time is not None
            command_time = min(now - self._opening_started_time, self.opening_plan.duration)
            self._command_chain(self.opening_plan.interpolate(command_time))
            self._command_right_hand(hand_closure_targets(self.config.grasp_strength))
            self._sample_pull()
            if command_time >= self.opening_plan.duration:
                self._enter(DoorPhase.HOLD)

        elif self.phase is DoorPhase.HOLD:
            assert self.opening_plan is not None
            self._command_chain(self.opening_plan.interpolate(self.opening_plan.duration))
            self._command_right_hand(hand_closure_targets(self.config.grasp_strength))
            if self._elapsed() >= self.config.hold_duration:
                if self.door_open_success:
                    self._enter(DoorPhase.DOOR_OPEN_SUCCESS)
                else:
                    self.failure_reason = (
                        f"door reached {self.door_position:.4f} m, "
                        f"need {self.config.success_threshold:.4f} m"
                    )
                    self._enter(DoorPhase.FAILED)

        elif self.phase is DoorPhase.DOOR_OPEN_SUCCESS:
            # A latching point, not a resting one: hold the opening command for one step
            # while the retreat is planned, then start letting go.
            assert self.opening_plan is not None
            self._command_chain(self.opening_plan.interpolate(self.opening_plan.duration))
            self._command_right_hand(hand_closure_targets(self.config.grasp_strength))
            self.plan_retreat()
            self._enter(DoorPhase.RELEASE if self.retreat_plan is not None else DoorPhase.FAILED)

        elif self.phase in CLEANUP_PHASES:
            self._cleanup_substep(now)

        # The physical goal latches the first time it is reached and is never revoked: the
        # passive door may settle a little once the hand lets go, and that must not undo a
        # door the robot demonstrably opened.
        self.door_position_peak = max(self.door_position_peak, self.door_position)
        if not self.door_open_success and self.door_position >= self.config.success_threshold:
            self.door_open_success = True
            self.door_position_at_success = self.door_position

        # The door is passive. Before the opening it is pinned shut so the approaching and
        # closing hand cannot nudge it; afterwards nothing writes it and it moves only
        # because the grasp drags it.
        if not self._opening_started:
            self.data.qpos[self._door_qpos_address] = self._closed_door_position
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
            "retreat": self.metrics.get("retreat", {}),
            "home": self.metrics.get("home", {}),
            "max_cleanup_tracking_error": (
                float(np.max(self._cleanup_tracking)) if self._cleanup_tracking else 0.0
            ),
            "unexpected_cleanup_contacts": sorted(set(self._cleanup_contacts)),
            "door_position_at_success": self.door_position_at_success,
            "door_position_peak": self.door_position_peak,
            "door_position_after_release": self.door_position_after_release,
            "final_door_position": self.door_position,
            "cleanup_success": self.cleanup_success,
            "episode_complete": self.episode_complete,
        }
        return {"valid": not reasons, "reasons": reasons, **metrics, "cleanup": cleanup}

    # -- cleanup: release, retreat, return home ---------------------------------------

    def plan_retreat(self) -> None:
        """Plan the palm withdrawal, on entry to the cleanup.

        Planned here rather than at RETREAT because the body withdraws *during* the
        release: the two phases advance one plan on one clock, so the fingers open while
        the palm is already backing off the bar. Without it the fingers would open against
        a bar the palm never leaves, which is the failure the phase exists to avoid.
        """
        from simple.planning.h2_door_opening import plan_retreat

        chain = self._read_chain()
        clip = self._homing_limit_clip()
        extra = np.asarray(
            [RETREAT_HANDOFF_EXTRA_MARGIN.get(name, 0.0) for name in OPENING_CHAIN], dtype=float
        )
        tolerance = np.full(len(OPENING_CHAIN), RETREAT_INITIAL_BOUND_TOLERANCE)
        started = time.perf_counter()
        try:
            self.retreat_plan = plan_retreat(
                self.kinematics, chain,
                distance=self.config.retreat_distance,
                duration=self.config.retreat_duration,
                handoff_clip=clip,
                initial_bound_tolerance=tolerance,
                handoff_extra_margin=extra,
            )
            self.metrics["retreat"] = {
                "planner": "casadi_cartesian_line",
                "solve_time": time.perf_counter() - started,
                "distance": self.config.retreat_distance,
                "axis": [float(v) for v in self.retreat_plan.axis],
                "position_error": self.retreat_plan.maximum_position_error,
                "orientation_error": self.retreat_plan.maximum_orientation_error,
                "handoff_clip": clip,
                "success": True,
            }
        except (RuntimeError, ValueError) as exc:
            self.retreat_plan = None
            self.retreat_failure = str(exc).splitlines()[0]
            self.metrics["retreat"] = {"solve_time": time.perf_counter() - started,
                                       "success": False, "failure": self.retreat_failure}
            self.failure_reason = f"retreat planning failed: {self.retreat_failure}"

    def _homing_limit_clip(self) -> float:
        """cuRobo's ``position_limit_clip``, read from the robot's own committed config.

        The retreat's end state is the *start* the next planner is handed, and a start
        within this distance of a joint limit is refused before planning begins -- a state
        can be physically legal, pass dense validation, and still be rejected. Planning the
        retreat inside the clip is what makes the handoff work.
        """
        try:
            kinematics = H2Inspire.curobo_robot_cfg()["kinematics"]
            return float(kinematics["cspace"]["position_limit_clip"])
        except (KeyError, TypeError, OSError):
            return 0.05

    def _release_progress(self, now: float) -> float:
        if self._release_started_time is None:
            return 0.0
        return min((now - self._release_started_time) / self.config.release_duration, 1.0)

    def _cleanup_substep(self, now: float) -> None:
        """One physics step of RELEASE / RETREAT / RETURN_HOME.

        The retreat plan is advanced on a single clock across RELEASE and RETREAT, so the
        withdrawal does not restart at the phase boundary.
        """
        assert self.retreat_plan is not None or self.phase is DoorPhase.RETURN_HOME

        if self.phase in (DoorPhase.RELEASE, DoorPhase.RETREAT):
            assert self.retreat_started_time is not None
            command_time = min(now - self.retreat_started_time, self.retreat_plan.duration)
            self._command_chain(self.retreat_plan.interpolate(command_time))
            # Release is a factor on the closure the grasp holds, not a decrease of it: at
            # progress 1.0 this is exactly the open hand.
            progress = self._release_progress(now)
            self._command_right_hand(
                hand_closure_targets(self.config.grasp_strength * (1.0 - progress))
            )
        else:
            assert self.home_started_time is not None and self.home_target is not None
            blend = min((now - self.home_started_time) / self.config.home_duration, 1.0)
            self._command_chain((1.0 - blend) * self._home_start + blend * self.home_target)
            self._command_right_hand(OPEN_HAND)

        self._sample_cleanup()
        self._advance_cleanup(now)

    def _advance_cleanup(self, now: float) -> None:
        detail = self.hand_contact_detail()
        elapsed = self._elapsed()

        if self.phase is DoorPhase.RELEASE:
            # The dwell may not start before the hand has finished opening: contacts clear
            # transiently part way through the ramp and come back, and crediting that would
            # let the retreat begin from a hand that is still closing.
            if self._release_progress(now) < 1.0:
                self._contact_lost_since = None
            elif detail["contacts"] < self.config.minimum_grasp_contacts:
                if self._contact_lost_since is None:
                    self._contact_lost_since = now
            else:
                self._contact_lost_since = None

            if (self._contact_lost_since is not None
                    and now - self._contact_lost_since >= self.config.contact_loss_timeout):
                self.door_position_after_release = self.door_position
                self.metrics["release"] = {
                    "duration": elapsed,
                    "contacts_at_end": detail["contacts"],
                    "digits_at_end": len(detail["digits"]),
                    "door_after_release": self.door_position_after_release,
                }
                self._enter(DoorPhase.RETREAT)
            elif elapsed >= self.config.release_timeout:
                self.failure_reason = (
                    f"hand failed to release the handle "
                    f"({detail['contacts']} contacts still on the door)"
                )
                self._enter(DoorPhase.FAILED)

        elif self.phase is DoorPhase.RETREAT:
            assert self.retreat_started_time is not None
            complete = (now - self.retreat_started_time) >= self.retreat_plan.duration
            if complete:
                self.metrics["retreat"]["tracking_error"] = self._retreat_tracking_error()
                self.metrics["retreat"]["palm_handle_distance"] = self.palm_handle_error()
                self._home_start = self._read_chain()
                self.home_target = self._approach_start.copy()
                self.metrics["home"] = {"planner": "validated_joint_blend",
                                        "duration": self.config.home_duration}
                self._enter(DoorPhase.RETURN_HOME)
            elif elapsed >= self.config.retreat_timeout:
                self.failure_reason = "retreat timed out"
                self._enter(DoorPhase.FAILED)

        elif self.phase is DoorPhase.RETURN_HOME:
            assert self.home_started_time is not None
            commanded = (now - self.home_started_time) >= self.config.home_duration
            speed = float(np.max(np.abs(
                [self.data.joint(name).qvel[0] for name in OPENING_CHAIN]
            )))
            if not commanded:
                self._settled_since = None
            elif speed <= self.config.return_settle_velocity:
                if self._settled_since is None:
                    self._settled_since = now
            else:
                self._settled_since = None

            if (self._settled_since is not None
                    and now - self._settled_since >= self.config.return_settle_dwell):
                self.metrics["home"].update({
                    "tracking_error": float(np.max(np.abs(self.home_target - self._read_chain()))),
                    "settle_velocity": speed, "success": True,
                })
                self.cleanup_success = True
                self._enter(DoorPhase.COMPLETE)
            elif elapsed >= self.config.home_timeout:
                self.metrics.setdefault("home", {})["success"] = False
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
        if self.phase in (DoorPhase.RELEASE, DoorPhase.RETREAT) and self.retreat_plan is not None:
            command_time = min(float(self.data.time) - (self.retreat_started_time or 0.0),
                               self.retreat_plan.duration)
            commanded = self.retreat_plan.interpolate(command_time)
        elif self.phase is DoorPhase.RETURN_HOME and self.home_target is not None:
            blend = min((float(self.data.time) - (self.home_started_time or 0.0))
                        / self.config.home_duration, 1.0)
            commanded = (1.0 - blend) * self._home_start + blend * self.home_target
        else:
            return 0.0
        return float(np.max(np.abs(commanded - self._read_chain())))

    def _retreat_tracking_error(self) -> float:
        assert self.retreat_plan is not None
        return float(np.max(np.abs(
            self.retreat_plan.joint_positions[-1] - self._read_chain()
        )))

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

    SIMPLE's default datagen agent plans free-space grasps with cuRobo, which is not what
    this task does: its policy is the phase machine plus the CasADi trajectory, and it
    lives on the environment's controller. This adapter exposes that as an agent so the
    ordinary ``simple.cli.datagen`` path can record it.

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
        """No planning phase: the trajectory is optimized inside the episode."""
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
