"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

Unitree H2 + Inspire Hands on a floating base, balanced by the AnyAdapter policy.

Same embodiment as :class:`~simple.robots.h2_inspire.H2Inspire` — same joints, same
actuators, same cuRobo model — but the MJCF is ``h2_inspire_floating.xml``: the pelvis
is a real body on a free joint instead of being merged into the world (see
``scripts/build_h2_inspire_floating_mjcf.py`` for exactly what differs and why).

The division of authority, mirroring ``g1_wholebody`` + ``AMO_Policy``:

* **Legs (12)** are driven by the talos_walk AnyAdapter checkpoint through PD *torque*
  on the ``<motor>`` actuators: the policy emits 31 position targets at 50 Hz, this
  class turns the twelve leg entries into torque at the physics rate and discards the
  rest. With a zero velocity command the checkpoint's stand mode pins the reference and
  freezes the gait clock — it is a standing balance controller.
* **Waist, head, arms, hands (31)** keep their ``<position>`` actuators and stay with
  the manipulation task, exactly as on the fixed-base robot. The policy still *observes*
  all 31 of its joints, so each policy tick the AMO command is re-synchronized from the
  live position-actuator targets (:meth:`sync_amo_from_ctrl`): the reference generator
  then agrees with what the upper body is actually being asked to do, which is what
  keeps the observation in-distribution.

The balance loop itself is exposed as two calls so a task controller can own the
cadence (`H2ManipulationEnv` evaluates controllers once per physics step):

    robot.balance_reset(...)        once per episode, before the first physics step
    robot.balance_substep()         once per physics step, before mj_step

Everything the checkpoint determines (leg gains, torque limits, joint order, spawn
reference) comes from the policy object, which reads it from ``cfgs.pkl`` — no table
here can silently drift from the training run.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from simple.robots.h2_inspire import (
    LEFT_ARM_JOINTS,
    LEG_JOINTS,
    RIGHT_ARM_JOINTS,
    WAIST_JOINTS,
    H2Inspire,
)
from simple.robots.registry import RobotRegistry

#: Name of the pelvis free joint in ``h2_inspire_floating.xml``.
FLOATING_BASE_JOINT = "floating_base"

#: Spawn height of the pelvis above the ground plane: the training run's
#: ``base_init_pos`` z (cfgs.pkl). The commanded standing height is slightly lower
#: (``base_height_target`` = 1.018); the policy settles the difference.
SPAWN_BASE_HEIGHT = 1.023

#: The AMO arm command's joint order: policy joints [n_lower, n_lower + n_upper), i.e.
#: left arm then right arm, shoulder->wrist. Pinned against cfgs.pkl by
#: ``scripts/tests/test_h2_wholebody_model.py``.
AMO_ARM_JOINTS = LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS


@RobotRegistry.register("h2_inspire_wholebody")
class H2InspireWholebody(H2Inspire):
    """Unitree H2 + Inspire Hands, floating base, AnyAdapter-balanced legs."""

    uid: str = "h2_inspire_wholebody"
    label: str = "Unitree H2 + Inspire Hands (whole body)"

    mjcf_path: str = "robots/h2_inspire/h2_inspire_floating.xml"
    is_fixed_base: bool = False

    def __init__(self, policy_device: str = "cpu") -> None:
        super().__init__()
        # CPU on purpose: batch-size-1 inference is ~3 ms with one torch thread, and it
        # never contends with cuRobo's GPU planning. The constructor pins torch to one
        # thread (measured: 24 threads is ~40 ms a tick, 1 thread ~3 ms).
        from simple.robots.policy.H2AnyAdapter_Policy import H2AnyAdapter_Policy

        self.walk_policy = H2AnyAdapter_Policy(device=policy_device)
        self._leg_idx = [self.walk_policy.joint_names.index(n) for n in LEG_JOINTS]
        self._leg_kp = self.walk_policy.kp[self._leg_idx]
        self._leg_kd = self.walk_policy.kd[self._leg_idx]
        self._leg_tau_lim = self.walk_policy.torque_limits[self._leg_idx]
        self._balance_armed = False
        self._phys_step = 0
        self._steps_per_tick = 0
        self._ground_z = 0.0
        self._leg_targets: np.ndarray | None = None

    # ------------------------------------------------------------- command mapping
    @classmethod
    def amo_arm_from_targets(cls, targets: Mapping[str, float]) -> np.ndarray:
        """A joint-name -> angle mapping as the 14-entry AMO arm command (missing
        joints command zero, the AMO neutral). Clamping to the training box happens
        inside the policy's ``set_amo_command``."""
        return np.array([float(targets.get(name, 0.0)) for name in AMO_ARM_JOINTS])

    @staticmethod
    def amo_rpy_from_waist(targets: Mapping[str, float]) -> list[float]:
        """Waist joint targets as the AMO torso-attitude command.

        The AMO command is torso (roll, pitch, yaw); the waist chain is yaw->roll->pitch
        nested on a pelvis the stand policy holds level, so the torso attitude relative
        to gravity is, to first order, the waist joint angles themselves. Exact only for
        small tilts — which is the regime the door task's ±5 deg waist-tilt limit keeps
        it in anyway."""
        return [
            float(targets.get("waist_roll_joint", 0.0)),
            float(targets.get("waist_pitch_joint", 0.0)),
            float(targets.get("waist_yaw_joint", 0.0)),
        ]

    # ------------------------------------------------------------- balance loop
    def balance_reset(
        self,
        arm_targets: Mapping[str, float] | None = None,
        waist_targets: Mapping[str, float] | None = None,
        ground_z: float = 0.0,
    ) -> None:
        """Arm the balance loop for a fresh episode. Call after ``setup_control``.

        ``arm_targets`` / ``waist_targets`` seed the AMO command with the upper-body
        pose the task is about to hold; ``sync_amo_from_ctrl`` keeps it current after
        that. ``ground_z`` is where the ground plane sits (the engine puts it at 0 when
        ``keep_ground_at_world_origin`` is set)."""
        policy = self.walk_policy
        policy.set_velocity_command(0.0, 0.0)  # permanent stand: the balance regime
        policy.set_amo_command(
            arm=self.amo_arm_from_targets(arm_targets or {}),
            rpy=self.amo_rpy_from_waist(waist_targets or {}),
            height=0.0,
        )
        policy.reset()

        timestep = float(self.mjmodel.opt.timestep)
        self._steps_per_tick = int(round(policy.dt / timestep))
        if not np.isclose(self._steps_per_tick * timestep, policy.dt):
            raise ValueError(
                f"physics dt {timestep} does not divide the policy dt {policy.dt}; "
                "the gait clock and world model both assume the training rate"
            )
        self._ground_z = float(ground_z)
        self._phys_step = 0
        self._leg_targets = policy.stand_reference()
        self._free_joint = self.mjdata.joint(FLOATING_BASE_JOINT)
        self._policy_joints = [self.mjdata.joint(n) for n in policy.joint_names]
        self._balance_armed = True

    def spawn_on_reference(self, base_xy_yaw: tuple[float, float, float] | None = None) -> None:
        """Put the free joint at standing height and the legs ON the stand reference.

        Training resets onto the reference (default pose + the phi residual, ~0.34 rad
        at the knee); spawning on the default pose instead is a step input the policy
        spends its first second driving out. Upper-body joints are left where the task
        put them. Call between ``balance_reset`` and the first physics step; the caller
        runs ``mj_forward`` via its own settle step."""
        assert self._balance_armed, "balance_reset first"
        reference = self.walk_policy.stand_reference()
        free = self._free_joint
        if base_xy_yaw is not None:
            x, y, yaw = base_xy_yaw
            free.qpos[0], free.qpos[1] = x, y
            free.qpos[3:7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
        free.qpos[2] = self._ground_z + SPAWN_BASE_HEIGHT
        free.qvel[:] = 0.0
        for name in LEG_JOINTS:
            joint = self.mjdata.joint(name)
            joint.qpos[0] = reference[self.walk_policy.joint_names.index(name)]
            joint.qvel[0] = 0.0

    def sync_amo_from_ctrl(self) -> None:
        """Re-read the live upper-body position targets into the AMO command.

        The task moves the arms and waist through their position actuators; the policy
        must *reference* the same motion or its tracking-error channels drift from
        reality. Reading ``ctrl`` (the commanded target) rather than ``qpos`` keeps the
        command smooth even mid-transient."""
        arm = {n: float(self.actuators[n].ctrl[0]) for n in AMO_ARM_JOINTS}
        waist = {n: float(self.actuators[n].ctrl[0]) for n in WAIST_JOINTS}
        self.walk_policy.set_amo_command(
            arm=self.amo_arm_from_targets(arm), rpy=self.amo_rpy_from_waist(waist)
        )

    def balance_substep(self) -> None:
        """One physics step of leg control. Call once per step, before ``mj_step``.

        Every ``steps_per_tick``-th call runs the 50 Hz policy; every call turns the
        held targets into PD torque on the leg motors, clipped to the training torque
        limits (the ankle joint limits, not the URDF's per-motor values)."""
        assert self._balance_armed, "balance_reset first"
        policy = self.walk_policy
        if self._phys_step % self._steps_per_tick == 0:
            self.sync_amo_from_ctrl()
            free = self._free_joint
            dof_pos = np.array([j.qpos[0] for j in self._policy_joints])
            dof_vel = np.array([j.qvel[0] for j in self._policy_joints])
            self._leg_targets = policy.step(
                dof_pos,
                dof_vel,
                base_quat_wxyz=free.qpos[3:7],
                # MuJoCo stores the free joint's angular rate in the BODY frame already;
                # rotating it by the base quaternion is a double transform that is
                # invisible at identity yaw and wrong at every other heading.
                base_ang_vel=free.qvel[3:6],
                base_height=float(free.qpos[2]) - self._ground_z,
            )
        for i, name in enumerate(LEG_JOINTS):
            joint = self.joints[name]
            tau = (
                self._leg_kp[i] * (self._leg_targets[self._leg_idx[i]] - joint.qpos[0])
                - self._leg_kd[i] * joint.qvel[0]
            )
            self.actuators[name].ctrl = float(np.clip(tau, -self._leg_tau_lim[i], self._leg_tau_lim[i]))
        self._phys_step += 1

    # ------------------------------------------------------------- probe balance
    def probe_balance_begin(self, scratch) -> None:
        """Start balancing a scratch rollout (the task's physical grasp probe).

        The live policy object is reused against the scratch ``MjData`` — same weights,
        same warm histories, so the probe robot balances exactly like the live one — and
        its full loop state is snapshotted here and restored in
        :meth:`probe_balance_end`, so the probe's alternate reality never leaks into the
        live episode."""
        assert self._balance_armed, "balance_reset first"
        self._probe_snapshot = self.walk_policy.snapshot()
        self._probe_phys_step = 0
        self._probe_targets = self._leg_targets.copy()
        self._probe_free = scratch.joint(FLOATING_BASE_JOINT)
        self._probe_joints = [scratch.joint(n) for n in self.walk_policy.joint_names]
        self._probe_actuators = {
            n: scratch.actuator(f"{n}_motor") for n in LEG_JOINTS
        }
        self._probe_arm_ctrl = {
            n: scratch.actuator(f"{n}_position") for n in AMO_ARM_JOINTS
        }
        self._probe_waist_ctrl = {
            n: scratch.actuator(f"{n}_position") for n in WAIST_JOINTS
        }

    def probe_balance_substep(self, scratch) -> None:
        """One physics step of leg control on the scratch state. Mirrors
        :meth:`balance_substep`, reading and writing only ``scratch``."""
        policy = self.walk_policy
        if self._probe_phys_step % self._steps_per_tick == 0:
            policy.set_amo_command(
                arm=self.amo_arm_from_targets(
                    {n: float(a.ctrl[0]) for n, a in self._probe_arm_ctrl.items()}
                ),
                rpy=self.amo_rpy_from_waist(
                    {n: float(a.ctrl[0]) for n, a in self._probe_waist_ctrl.items()}
                ),
            )
            free = self._probe_free
            dof_pos = np.array([j.qpos[0] for j in self._probe_joints])
            dof_vel = np.array([j.qvel[0] for j in self._probe_joints])
            self._probe_targets = policy.step(
                dof_pos,
                dof_vel,
                base_quat_wxyz=free.qpos[3:7],
                base_ang_vel=free.qvel[3:6],
                base_height=float(free.qpos[2]) - self._ground_z,
            )
        for i, name in enumerate(LEG_JOINTS):
            joint = self._probe_joints[self._leg_idx[i]]
            tau = (
                self._leg_kp[i] * (self._probe_targets[self._leg_idx[i]] - joint.qpos[0])
                - self._leg_kd[i] * joint.qvel[0]
            )
            self._probe_actuators[name].ctrl = float(
                np.clip(tau, -self._leg_tau_lim[i], self._leg_tau_lim[i])
            )
        self._probe_phys_step += 1

    def probe_balance_end(self) -> None:
        """Probe finished: restore the live loop state captured at probe begin."""
        self.walk_policy.restore(self._probe_snapshot)
        self._probe_snapshot = None
        self._probe_free = None
        self._probe_joints = None
        self._probe_actuators = None

    # ------------------------------------------------------------- pose access
    def base_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Live pelvis (position, rotation matrix) in world coordinates.

        The fixed-base robot resolved this from the layout once (the pelvis was welded);
        on a floating base it must be read back from the free joint every time."""
        import transforms3d as t3d

        free = self.mjdata.joint(FLOATING_BASE_JOINT)
        position = np.asarray(free.qpos[:3], dtype=float).copy()
        rotation = t3d.quaternions.quat2mat(np.asarray(free.qpos[3:7], dtype=float))
        return position, rotation

    def reset(self, **kwargs) -> None:
        super().reset(**kwargs)
        self._balance_armed = False
        self._phys_step = 0
        self.walk_policy.reset()
