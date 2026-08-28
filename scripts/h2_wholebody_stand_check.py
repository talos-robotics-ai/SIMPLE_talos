#!/usr/bin/env python3
"""Standing-balance gate for the floating-base H2 + AnyAdapter policy.

Closes the loop the whole-body door task relies on, with none of the task around it:
``h2_inspire_floating.xml`` on a ground plane, gravity on, the AnyAdapter policy driving
the twelve leg motors through PD torque at 50 Hz, and the upper body held by its
position actuators exactly the way the manipulation task holds it. Headless, exit code 0
only if the robot is still upright at the end.

This is the check to run after touching the policy driver, the floating MJCF or the
balance-loop cadence — before ever running the full door task. Sweep the regimes:

    python scripts/h2_wholebody_stand_check.py                          # nominal
    python scripts/h2_wholebody_stand_check.py --yaw 90                 # gyro-frame trap
    python scripts/h2_wholebody_stand_check.py --arm-pose arms_down     # door-task arms
    python scripts/h2_wholebody_stand_check.py --spawn default          # robustness

``--yaw 90`` exists because the classic porting mistake — rotating the free joint's
body-frame gyro by the base quaternion — is invisible at identity yaw and only falls
over once the robot faces sideways. A standing test that passes at 0 deg and drifts at
90 deg has exactly that bug.

``--arm-pose arms_down`` is the door task's regime: the arms rest at the MJCF elbow pose
(1.57 rad) while the policy's AMO arm command clamps to its training box (elbow <= 1.0),
so the policy permanently sees ~0.57 rad of elbow tracking error. Off-distribution but
bounded; this gate is where that tolerance is measured rather than assumed.
"""

from __future__ import annotations

import argparse
import os
import sys

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from simple.robots.policy.H2AnyAdapter_Policy import H2AnyAdapter_Policy  # noqa: E402
from simple.robots.h2_inspire import ARMS_DOWN, LEG_JOINTS, UPPER_BODY_JOINTS  # noqa: E402
from simple.robots.h2_inspire_wholebody import (  # noqa: E402
    FLOATING_BASE_JOINT,
    SPAWN_BASE_HEIGHT,
    H2InspireWholebody,
)

XML = os.path.join(ROOT, "data/robots/h2_inspire/h2_inspire_floating.xml")
PHYSICS_DT = 0.002
FALL_TILT_RAD = 1.0  # ~57 deg; same threshold the robojudo sim2sim gate uses


def build_scene() -> tuple[mujoco.MjModel, mujoco.MjData]:
    """The floating robot plus the one thing its MJCF does not ship: a ground plane."""
    spec = mujoco.MjSpec.from_file(XML)
    ground = spec.worldbody.add_geom()
    ground.type = mujoco.mjtGeom.mjGEOM_PLANE
    ground.name = "ground"
    ground.size = [0, 0, 1]
    ground.friction = [1.0, 0.005, 0.0001]  # the engine's own ground friction
    model = spec.compile()
    model.opt.timestep = PHYSICS_DT
    return model, mujoco.MjData(model)


def tilt_rad(quat_wxyz: np.ndarray) -> float:
    """Angle between the pelvis +z and world +z."""
    w, x, y, z = quat_wxyz
    cos_tilt = 1.0 - 2.0 * (x * x + y * y)
    return float(np.arccos(np.clip(cos_tilt, -1.0, 1.0)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--yaw", type=float, default=0.0, help="spawn yaw, degrees")
    ap.add_argument("--arm-pose", choices=("neutral", "arms_down"), default="neutral",
                    help="neutral: AMO zero pose (in-distribution); arms_down: the "
                    "door task's MJCF rest pose (elbow outside the AMO box)")
    ap.add_argument("--spawn", choices=("reference", "default"), default="reference")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    model, data = build_scene()
    policy = H2AnyAdapter_Policy(device=args.device)
    steps_per_tick = int(round(policy.dt / PHYSICS_DT))
    assert steps_per_tick == 10, steps_per_tick

    # -- commands: permanent stand, upper body at the chosen pose --------------------
    if args.arm_pose == "neutral":
        arm_targets = {n: 0.0 for n in ARMS_DOWN}
    else:
        arm_targets = dict(ARMS_DOWN)
    upper_targets = {n: 0.0 for n in UPPER_BODY_JOINTS}
    upper_targets.update(arm_targets)

    policy.set_velocity_command(0.0, 0.0)
    policy.set_amo_command(
        arm=H2InspireWholebody.amo_arm_from_targets(arm_targets), rpy=[0.0, 0.0, 0.0], height=0.0
    )
    policy.reset()

    # -- spawn -----------------------------------------------------------------------
    spawn_qpos = policy.stand_reference() if args.spawn == "reference" else policy.default_pos
    yaw = np.deg2rad(args.yaw)
    data.qpos[:] = 0.0
    data.qpos[2] = SPAWN_BASE_HEIGHT
    data.qpos[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    for name, value in zip(policy.joint_names, spawn_qpos):
        data.joint(name).qpos[0] = value
    for name, value in upper_targets.items():
        data.joint(name).qpos[0] = value
        data.actuator(f"{name}_position").ctrl[0] = value
    for name in LEG_JOINTS:  # legs on the reference, even under --arm-pose overrides
        data.joint(name).qpos[0] = spawn_qpos[policy.joint_names.index(name)]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    # -- the balance loop, exactly as the whole-body task runs it --------------------
    leg_idx = [policy.joint_names.index(n) for n in LEG_JOINTS]
    leg_joints = [data.joint(n) for n in policy.joint_names]
    leg_actuators = [data.actuator(f"{n}_motor") for n in LEG_JOINTS]
    kp, kd = policy.kp[leg_idx], policy.kd[leg_idx]
    tau_lim = policy.torque_limits[leg_idx]
    free = data.joint(FLOATING_BASE_JOINT)

    n_steps = int(round(args.seconds / PHYSICS_DT))
    targets = spawn_qpos.copy()
    max_tilt = 0.0
    heights, tau_frac = [], []
    for step in range(n_steps):
        if step % steps_per_tick == 0:
            dof_pos = np.array([j.qpos[0] for j in leg_joints])
            dof_vel = np.array([j.qvel[0] for j in leg_joints])
            targets = policy.step(
                dof_pos, dof_vel,
                base_quat_wxyz=free.qpos[3:7],
                base_ang_vel=free.qvel[3:6],   # body-frame as MuJoCo stores it: do NOT rotate
                base_height=float(free.qpos[2]),
            )
        for i, (pol_i, act) in enumerate(zip(leg_idx, leg_actuators)):
            joint = leg_joints[pol_i]
            tau = kp[i] * (targets[pol_i] - joint.qpos[0]) - kd[i] * joint.qvel[0]
            act.ctrl[0] = np.clip(tau, -tau_lim[i], tau_lim[i])
            tau_frac.append(abs(tau) / tau_lim[i])
        mujoco.mj_step(model, data)

        t = tilt_rad(free.qpos[3:7])
        max_tilt = max(max_tilt, t)
        heights.append(float(free.qpos[2]))
        if t > FALL_TILT_RAD:
            print(f"FELL at t={step * PHYSICS_DT:.2f}s (tilt {np.degrees(t):.0f} deg)")
            return 1

    drift = float(np.linalg.norm(free.qpos[:2]))
    print(
        f"upright after {args.seconds:.0f}s | max tilt {np.degrees(max_tilt):.2f} deg | "
        f"xy drift {drift:.3f} m | height {np.mean(heights[-500:]):.3f} m | "
        f"peak leg torque {max(tau_frac):.2f} of limit"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
