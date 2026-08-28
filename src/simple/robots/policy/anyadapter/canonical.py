"""Canonicalized tracking errors — the Any2Track "canonicalization", in batched torch.

Ported from OpenTrack's ``track_mj/utils/math.py`` (JAX). The idea: never compare world-frame
quantities. Instead express the current bodies in the *current* root frame, the reference
bodies in the *reference* root frame, and difference those. The error is then invariant to
where the robot is and which way it faces — so a policy trained on one heading/position
generalises to all of them, and the reward can't be gamed by drifting the base.

    dif = R_ref_root⁻¹·(p_ref − p_ref_root)  −  R_cur_root⁻¹·(p_cur − p_cur_root)

Two frame conventions (OpenTrack's ``obs_frame``):
  * ``local``      — each side uses its own root  (default; fully pose-invariant)
  * ``actor_root`` — the reference is expressed in the *current actor's* root frame, so the
                     error also carries the root-pose discrepancy itself (used by their
                     DAgger/adapter path).

All functions take/return [B,...] tensors; quaternions are (w,x,y,z).
"""

from __future__ import annotations

import torch

from .kinematics import quat_conj, quat_mul, quat_rotate, quat_rotate_inverse


# --------------------------------------------------------------------- rigid-body deltas
def dif_body_pos(cur_pos, cur_root_pos, cur_root_quat,
                 ref_pos, ref_root_pos, ref_root_quat, frame="local"):
    """[B,L,3] positional error, canonicalized."""
    cur_l = quat_rotate_inverse(cur_root_quat.unsqueeze(1), cur_pos - cur_root_pos.unsqueeze(1))
    root_q = cur_root_quat if frame == "actor_root" else ref_root_quat
    ref_l = quat_rotate_inverse(root_q.unsqueeze(1), ref_pos - ref_root_pos.unsqueeze(1))
    return ref_l - cur_l


def dif_body_rot(cur_quat, cur_root_quat, ref_quat, ref_root_quat, frame="local"):
    """[B,L,4] rotational error as a quaternion, canonicalized."""
    cur_l = quat_mul(quat_conj(cur_root_quat).unsqueeze(1), cur_quat)
    root_q = cur_root_quat if frame == "actor_root" else ref_root_quat
    ref_l = quat_mul(quat_conj(root_q).unsqueeze(1), ref_quat)
    return quat_mul(quat_conj(cur_l), ref_l)


def dif_body_vel(cur_vel, cur_root_quat, ref_vel, ref_root_quat, frame="local"):
    """[B,L,3] linear- or angular-velocity error, canonicalized (rotation only)."""
    cur_l = quat_rotate_inverse(cur_root_quat.unsqueeze(1), cur_vel)
    root_q = cur_root_quat if frame == "actor_root" else ref_root_quat
    ref_l = quat_rotate_inverse(root_q.unsqueeze(1), ref_vel)
    return ref_l - cur_l


# --------------------------------------------------------------------- scalar/aux deltas
def quat_angle(q: torch.Tensor) -> torch.Tensor:
    """Rotation magnitude (rad) of quaternion(s) [...,4] -> [...]."""
    w = q[..., 0].abs().clamp(max=1.0)
    return 2.0 * torch.acos(w)


def projected_gravity(q: torch.Tensor) -> torch.Tensor:
    """Gravity direction in the body frame of quaternion q [B,4] -> [B,3]."""
    g = torch.zeros_like(q[..., :3]); g[..., 2] = -1.0
    return quat_rotate_inverse(q, g)


def heading_quat(q: torch.Tensor) -> torch.Tensor:
    """Yaw-only quaternion of q (heading), [B,4] -> [B,4]."""
    w, z = q[..., 0], q[..., 3]
    n = torch.sqrt(w * w + z * z).clamp(min=1e-8)
    out = torch.zeros_like(q)
    out[..., 0], out[..., 3] = w / n, z / n
    return out


# --------------------------------------------------------------------- finite differences
def fd_linvel(pos_now, pos_prev, dt):
    return (pos_now - pos_prev) / dt


def fd_angvel(quat_now, quat_prev, dt):
    """Angular velocity in the *world* frame from consecutive quaternions."""
    dq = quat_mul(quat_now, quat_conj(quat_prev))
    dq = torch.where(dq[..., :1] < 0, -dq, dq)          # shortest arc (double cover)
    return 2.0 * dq[..., 1:] / dt
