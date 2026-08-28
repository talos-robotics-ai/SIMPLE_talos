"""Assemble g_t — the dense full-body kinematic target. This is "the glue".

g_t is the single object every downstream consumer reads:

    joint slice     q_des[29], qd_des[29]            -> CLF (unchanged) + joint tracking
    rigid bodies    link pos/quat/linvel/angvel      -> Any2Track rigid-body tracking rewards
    root targets    height, attitude (proj. gravity) -> root/torso reward terms

Where it comes from: the HZD gait library gives the nominal joint trajectory, phi_walk adds
the AMO residual, the arms are held at the commanded pose — that is the joint slice. The
rigid-body slice is then **forward kinematics of that joint slice** (talos/rl/kinematics.py),
which is why we needed an FK that agrees with the simulator.

Frame convention: the reference FK is evaluated at the *identity root*. That is not a
shortcut — canonicalized errors subtract each side's own root, so the reference root pose
cancels exactly (see talos/rl/canonical.py). The reference link poses are therefore already
expressed in the reference-root frame, which is what the tracking terms consume.

Velocities are finite-differenced at the control rate, matching OpenTrack, which recomputes
reference velocities the same way rather than trusting stored ones.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .canonical import fd_angvel, fd_linvel


@dataclass
class DenseTarget:
    """The dense full-body kinematic target for one control step."""
    joint_pos: torch.Tensor       # [B,A]
    joint_vel: torch.Tensor       # [B,A]
    link_pos: torch.Tensor        # [B,L,3]  in reference-root frame
    link_quat: torch.Tensor       # [B,L,4]
    link_linvel: torch.Tensor     # [B,L,3]
    link_angvel: torch.Tensor     # [B,L,3]
    root_height: torch.Tensor     # [B]      commanded pelvis height
    root_pg: torch.Tensor         # [B,3]    commanded attitude as projected gravity

    def flat_links(self):
        """[B, L*13] flattened rigid-body target (pos, quat, linvel, angvel)."""
        B = self.link_pos.shape[0]
        return torch.cat([self.link_pos.reshape(B, -1), self.link_quat.reshape(B, -1),
                          self.link_linvel.reshape(B, -1), self.link_angvel.reshape(B, -1)], dim=-1)


class GtAssembler:
    """Builds DenseTarget each step and finite-differences the reference link velocities."""

    def __init__(self, kin, num_envs, dt, device, dtype=torch.float32):
        self.kin = kin
        self.dt = dt
        self.device = device
        B, L = num_envs, kin.n_links
        z = lambda *s: torch.zeros((B, *s), device=device, dtype=dtype)
        self._prev_pos = z(L, 3)
        self._prev_quat = z(L, 4); self._prev_quat[..., 0] = 1.0
        self._have_prev = torch.zeros((B,), device=device, dtype=torch.bool)
        # identity root: reference FK frame (cancels under canonicalization)
        self._root_pos = z(3)
        self._root_quat = z(4); self._root_quat[:, 0] = 1.0

    def reset(self, envs_idx):
        """Drop the finite-difference history for these envs (their next velocity is 0)."""
        if envs_idx.numel():
            self._have_prev[envs_idx] = False

    def assemble(self, q_des, qd_des, root_height, root_pg) -> DenseTarget:
        link_pos, link_quat = self.kin.forward(self._root_pos, self._root_quat, q_des)

        fresh = ~self._have_prev
        linvel = fd_linvel(link_pos, self._prev_pos, self.dt)
        angvel = fd_angvel(link_quat, self._prev_quat, self.dt)
        if fresh.any():                      # no history yet -> report zero, not a huge spike
            linvel[fresh] = 0.0
            angvel[fresh] = 0.0
        self._prev_pos = link_pos.detach().clone()
        self._prev_quat = link_quat.detach().clone()
        self._have_prev[:] = True

        return DenseTarget(joint_pos=q_des, joint_vel=qd_des,
                           link_pos=link_pos, link_quat=link_quat,
                           link_linvel=linvel, link_angvel=angvel,
                           root_height=root_height, root_pg=root_pg)


def current_body_state(robot, link_idx, base_quat):
    """The robot's *actual* rigid-body state, for the other side of the tracking error.

    Returns world-frame link pos/quat/linvel/angvel; the canonicalization in
    talos/rl/canonical.py rotates them into the current root frame.
    """
    pos = robot.get_links_pos()[:, link_idx]
    quat = robot.get_links_quat()[:, link_idx]
    linvel = robot.get_links_vel()[:, link_idx]
    angvel = robot.get_links_ang()[:, link_idx]
    return pos, quat, linvel, angvel
