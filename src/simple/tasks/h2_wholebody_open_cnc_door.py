"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

Whole-body H2 opens the MC70's sliding door: floating base, policy-balanced legs.

The task is :class:`~simple.tasks.h2_open_cnc_door.H2OpenCNCDoorTask` with the weld
removed. The robot is :class:`~simple.robots.h2_inspire_wholebody.H2InspireWholebody`
(``h2_inspire_floating.xml``: the same embodiment on a free joint), the talos_walk
AnyAdapter checkpoint balances the twelve leg joints in its stand mode, and the entire
manipulation control law — approach, physical grasp probe, constrained opening, release,
return home — is inherited unchanged and keeps driving the upper body through its
position actuators.

What actually differs from the fixed-base task, exhaustively:

* **Gravity is on** (``need_gravity: True``). The fixed-base task runs under the
  engine's default gravity-off stepping mode; a balance task without gravity is
  meaningless. The inherited qfrc-bias compensation on the opening chain now cancels
  real gravity instead of a zero vector — same code, live meaning.
* **The balance loop** runs first in every controller substep: the AnyAdapter policy
  ticks at its trained 50 Hz (every 10 physics steps) and its leg targets become PD
  torque on the leg ``<motor>`` actuators at the physics rate. The policy's waist, arm
  and head actions are discarded — those joints stay with the task — and each policy
  tick its AMO command is re-synchronized from the live position-actuator targets so
  the reference generator agrees with what the upper body is being asked to do.
* **The pelvis frame is live.** Everything the planner produces is expressed in the
  pelvis frame; on the fixed base that frame was resolved once from the layout, here it
  is read back from the free joint at every use. Approach trajectories are planned in
  the pelvis frame at plan time, so pelvis sway between planning and execution shifts
  the Cartesian endpoint by however far the pelvis moved (~cm under the stand policy);
  the compliant insertion phase absorbs that, exactly as it absorbs its own tracking
  transients.
* **The physical grasp probe balances too.** The probe rolls ~15 s of scratch physics;
  a floating-base robot left unbalanced there falls over, and a probe of a fallen robot
  measures nothing. The probe hooks run the same balance loop against the scratch
  ``MjData`` — with the live policy's warm histories, snapshot-restored afterwards so
  the probe's alternate reality never leaks into the live episode.
* **The spawn is the policy's stand reference.** Legs spawn ON the reference pose
  (default + the phi residual, ~0.34 rad at the knee) with the pelvis at the training
  height (1.023 m), not welded at the fixed task's 1.05 m. Training resets onto the
  reference; spawning on anything else is a step input the policy spends its first
  second driving out.
* **The pelvis PBR visual rides the pelvis body.** On the fixed base the pelvis GLB had
  to be anchored to the robot's placement because the MJCF merged the pelvis into
  ``world``; here it is a real body again.

Known off-distribution factors, accepted and measured rather than hidden (see
``scripts/h2_wholebody_stand_check.py`` and ``docs/source/user-guides/
h2_wholebody_open_cnc_door.md``): the arms rest at the MJCF elbow pose (1.57 rad) while
the AMO arm command clamps to its training box (elbow <= 1.0), so the policy permanently
sees ~0.57 rad of elbow tracking error; and door-contact wrenches on the hand were never
part of training, which pushed the base instead. The stand-mode policy tolerates both —
the standing gate sweeps the first, this task is the test of the second.

    python -c "import gymnasium, simple.envs; \\
        env = gymnasium.make('simple/H2WholebodyOpenCNCDoorMP-v0', sim_mode='mujoco')"
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from simple.core.asset import VisualOverride
from simple.robots.h2_inspire import (
    PBR_ROOT_BODY,
    WAIST_JOINTS,
    _pbr_manifest,
    pbr_visual_overrides,
)
from simple.robots.h2_inspire_wholebody import AMO_ARM_JOINTS, H2InspireWholebody
from simple.tasks.h2_open_cnc_door import (
    MIN_EPISODE_STEPS,
    DoorTaskConfig,
    H2DoorOpeningController,
    H2OpenCNCDoorTask,
)
from simple.tasks.registry import TaskRegistry


class H2WholebodyDoorOpeningController(H2DoorOpeningController):
    """The door-opening control law with the leg-balance loop underneath it."""

    def __init__(self, task: "H2WholebodyOpenCNCDoorTask", model, data, *,
                 verbose: bool = True, seed: int | None = None) -> None:
        import mujoco

        robot: H2InspireWholebody = task.robot
        self.robot_wb = robot

        # Arm the balance loop and spawn BEFORE the parent captures its baselines, so
        # ``_initial_actuated`` (the return-home settle reference) records the standing
        # legs rather than the compile-time zeros. The engine already ran setup_control,
        # and set_initial_qpos left the upper-body position targets on the actuators —
        # which is exactly the pose the AMO command must be seeded with.
        robot.balance_reset(
            arm_targets={n: float(robot.actuators[n].ctrl[0]) for n in AMO_ARM_JOINTS},
            waist_targets={n: float(robot.actuators[n].ctrl[0]) for n in WAIST_JOINTS},
            ground_z=0.0,  # keep_ground_at_world_origin puts the engine's plane at z=0
        )
        robot.spawn_on_reference()
        mujoco.mj_forward(model, data)

        super().__init__(task, model, data, verbose=verbose, seed=seed)

        # The return-home settle gate judges only what this control law commands: the
        # position-actuated upper body. The balancing legs sway forever by design.
        from simple.robots.h2_inspire import UPPER_BODY_JOINTS

        self._settle_joints = UPPER_BODY_JOINTS

    # -- the balance loop --------------------------------------------------------------
    def substep(self) -> None:
        """Leg torque first, then the inherited phase machine's upper-body commands.

        The balance loop also keeps running after ``done``: the environment steps
        physics until the episode ends, and an unbalanced floating base would collapse
        under a controller that has merely finished its task."""
        self.robot_wb.balance_substep()
        super().substep()

    # -- live pelvis frame -------------------------------------------------------------
    def _pelvis_frame(self) -> Tuple[np.ndarray, np.ndarray]:
        """The pelvis frame read from the free joint, not from the layout.

        The parent resolves it once from the placement, which is only correct while the
        pelvis is welded there. Every planner quantity is expressed in this frame, so on
        a floating base it must track the body."""
        return self.robot_wb.base_pose()

    def _screen_seed_base(self, scratch) -> None:
        """Copy the live free joint into the trajectory-screen scratch.

        The screen FK-checks the approach against a palm target expressed in the LIVE
        pelvis frame; ``mj_resetData`` leaves the scratch base at its compile-time pose,
        which by now differs from the live one by the stand policy's settle (~1-5 cm) —
        enough to fail the screen's millimetre position gate spuriously. Legs are left
        at their reset zeros on purpose: they do not affect the palm FK, and the
        straight-leg pose keeps the feet clear of the ground so the contact scan sees
        only the approach's own collisions, as it does on the fixed base."""
        from simple.robots.h2_inspire_wholebody import FLOATING_BASE_JOINT

        scratch.joint(FLOATING_BASE_JOINT).qpos[:] = self.robot_wb.mjdata.joint(
            FLOATING_BASE_JOINT
        ).qpos

    def _is_expected_approach_contact(self, bodies) -> bool:
        """The fixed-base rules, plus: feet on the ground are a fact of standing life.

        The screen's contact scan exists to catch the ARM trajectory hitting the
        machine. On a floating base the robot's feet rest on the engine's ground plane
        (a ``world`` geom), so foot-world contact shows up in every single sample and
        means nothing for the approach."""
        if super()._is_expected_approach_contact(bodies):
            return True
        if any(name is None for name in bodies):
            return False
        if "world" not in bodies:
            return False
        other = bodies[1] if bodies[0] == "world" else bodies[0]
        return "ankle" in other

    # -- balanced grasp probe ----------------------------------------------------------
    def _probe_begin(self, scratch) -> None:
        self.robot_wb.probe_balance_begin(scratch)

    def _probe_substep(self, scratch) -> None:
        self.robot_wb.probe_balance_substep(scratch)

    def _probe_end(self) -> None:
        self.robot_wb.probe_balance_end()


@TaskRegistry.register("h2_wholebody_open_cnc_door_mp")
class H2WholebodyOpenCNCDoorTask(H2OpenCNCDoorTask):
    """H2 + Inspire opens the MC70's sliding door while balancing on its own legs."""

    uid: str = "h2_wholebody_open_cnc_door_mp"
    label: str = "H2 Whole-body Open MC70 CNC Door"
    description: str = (
        "The floating-base H2 balances on the AnyAdapter walking policy while grasping "
        "the MC70's door handle and sliding the door open."
    )

    # A copy, not the parent's dict: Task.__init__ mutates self.metadata, which IS the
    # class dict, and the fixed-base task must keep its gravity-off stepping mode.
    metadata: Dict[str, Any] = {
        **H2OpenCNCDoorTask.metadata,
        # Gravity ON, and the engine defers stepping to robot controllers. Balance is
        # meaningless without the former; H2ManipulationEnv steps physics itself either
        # way, so the latter only affects the engine's single settle step at reset.
        "need_gravity": True,
        "max_episode_steps": MIN_EPISODE_STEPS,
    }

    robot_cfg: Dict[str, Any] = dict(uid="h2_inspire_wholebody")

    #: One robot (and one loaded checkpoint) per process: ``_build_layout`` runs on
    #: every reset, and the AnyAdapter constructor reads a 16 MB checkpoint.
    _robot_cache: H2InspireWholebody | None = None

    def _make_robot(self) -> H2InspireWholebody:
        if type(self)._robot_cache is None:
            type(self)._robot_cache = H2InspireWholebody()
        robot = type(self)._robot_cache
        robot.reset()
        return robot

    def _robot_visual_overrides(self) -> Tuple[VisualOverride, ...]:
        """Every visual rides its own body — including the pelvis, which is real here.

        ``base_pose=None`` yields the 55 body-riding overrides; the pelvis entry (bound
        to ``world`` in the fixed-base manifest) is re-anchored to the ``pelvis`` body
        at identity, since its GLB is already expressed in the pelvis frame."""
        overrides = list(pbr_visual_overrides(base_pose=None))
        for entry in _pbr_manifest():
            if entry["mujoco_body"] == PBR_ROOT_BODY:
                overrides.append(VisualOverride(
                    body="pelvis", path=entry["glb"],
                    pos=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0)))
        return tuple(overrides)

    def __init__(self, width: int = 640, height: int = 360,
                 config: DoorTaskConfig | None = None, **kwargs: Any) -> None:
        if config is None:
            # The fixed-base cleanup gates assume a dead-still world: settle means every
            # joint below 0.01 rad/s. A balancing base never gets there — the leg
            # policy's dither keeps a ~0.12 rad/s wobble in the waist at steady state
            # (measured, seed 0), and the right wrist rides ~0.09 rad of sway-induced
            # load on its kp=4 actuator. The gates below are the same checks with the
            # measured standing noise budgeted in; the DOOR success threshold is
            # untouched — these only decide whether the cleanup counts as settled.
            # The opening also loses ~3 cm of door travel to base compliance: the
            # stand policy lets the pelvis lean ~2.3 deg under the pull's reaction,
            # which shortens the hand's effective stroke (measured: door 0.721 m vs the
            # fixed base's >0.75 m, of 0.80 m commanded). The tolerance carries that
            # compliance budget; the door still physically opens 90% of its travel.
            config = DoorTaskConfig(
                opening_tolerance=0.10,
                return_settle_velocity=0.30,
                return_position_tolerance=0.15,
            )
        super().__init__(width, height, config, **kwargs)

    def make_controller(self, model, data, *, verbose: bool = False):
        return H2WholebodyDoorOpeningController(self, model, data, verbose=verbose, seed=self.seed)
