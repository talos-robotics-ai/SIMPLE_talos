"""Self-supervised world model — how AnyAdapter's history latent actually learns.

Why this exists: the adapter's job is to react to dynamics it was never told about (soft
ground, a payload, a shove, changed friction). Training its history encoder through PPO
only gives it a weak, heavily-discounted signal. Instead the encoder is trained to produce
a latent that lets a **world model predict the next proprioceptive state** — a dense
per-step supervised signal that forces the latent to capture the current dynamics.

world_state layout ((7 + 2A)-d for A joints), shared with the history frame (which is the
first 6 + 2A dims):
    [0:3]        gyro   (scaled by ``vel_scale``)
    [3:6]        gravity direction in body frame (unit)
    [6:6+A]      joint_pos (relative to default pose)
    [6+A:6+2A]   joint_vel (scaled by ``vel_scale``)
    [6+2A:7+2A]  root height

The prediction head is **physically structured**, not a free regression:
  * the net predicts only 3 + A + 1 numbers: d(gyro), d(joint_vel), d(root_height)
  * joint position is *integrated* from the predicted joint velocity, not predicted
  * gravity is *propagated* by rotating it with the predicted gyro (cross product), then
    renormalised
So the model cannot produce a kinematically inconsistent state, and the only free
variables are the ones dynamics actually determines.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .nets_util import resolve_nn_activation


def world_dims(n_joints: int):
    """(hist_feat, world_dim, delta_dim) for an ``n_joints``-DOF robot."""
    return 6 + 2 * n_joints, 7 + 2 * n_joints, 4 + n_joints


class WorldModel(nn.Module):
    """Predicts the next world_state from (world_state, history embedding, action)."""

    def __init__(self, action_dim: int, embed_dim: int = 128,
                 hidden=(512, 512, 256, 256, 256, 128), activation="elu",
                 vel_scale: float = 0.05, dt: float = 0.02):
        super().__init__()
        A = action_dim
        self.A = A
        self.hist_feat, self.world_dim, self.delta_dim = world_dims(A)
        act = resolve_nn_activation(activation)
        dims = [self.world_dim + embed_dim + action_dim] + list(hidden)
        layers = []
        for i in range(len(dims) - 1):
            layers += [nn.Linear(dims[i], dims[i + 1]), act]
        layers.append(nn.Linear(dims[-1], self.delta_dim))
        self.net = nn.Sequential(*layers)
        self.vel_scale, self.dt = vel_scale, dt

    def forward(self, world, embedding, action):
        """world[B,W], embedding[B,E], action[B,A] -> predicted next world_state [B,W]."""
        A = self.A
        delta = self.net(torch.cat([world, embedding, action], dim=-1))

        new_joint_vel = world[..., 6 + A:6 + 2 * A] + delta[..., 3:3 + A]
        # integrate position from the predicted velocity (un-scale -> rad/s -> * dt)
        new_joint_pos = world[..., 6:6 + A] + new_joint_vel / self.vel_scale * self.dt
        new_root_h = world[..., 6 + 2 * A:] + delta[..., 3 + A:]
        new_gyro = world[..., :3] + delta[..., :3]

        # propagate gravity by rotating it with the predicted body rate, then renormalise
        old_g = world[..., 3:6]
        new_g = old_g - torch.cross(new_gyro / self.vel_scale, old_g, dim=-1) * self.dt
        new_g = new_g / (new_g + 1e-4).norm(dim=-1, keepdim=True)

        return torch.cat([new_gyro, new_g, new_joint_pos, new_joint_vel, new_root_h], dim=-1)


def world_model_loss(pred, target, alive, n_joints, w_gyro=500.0, w_gvec=500.0,
                     w_joint_pos=1.0, w_joint_vel=0.5, w_root_height=500.0):
    """Per-channel L1, except gravity which uses a cosine (direction) loss.

    ``alive`` is (1 - done): transitions that cross an episode boundary carry no valid
    next state and are masked out. Gyro/gravity/height are weighted ~500x because they are
    small-magnitude but dynamically informative, while the joint channels would otherwise
    dominate the sum purely by count.
    """
    A = n_joints
    m = alive.unsqueeze(-1) if alive.dim() == pred.dim() - 1 else alive
    l1 = lambda a, b: ((a - b).abs().sum(-1) * m.squeeze(-1)).mean()
    loss_gyro = w_gyro * l1(pred[..., :3], target[..., :3])
    loss_gvec = w_gvec * (1.0 - ((pred[..., 3:6] * target[..., 3:6]).sum(-1) * m.squeeze(-1)).mean())
    loss_jpos = w_joint_pos * l1(pred[..., 6:6 + A], target[..., 6:6 + A])
    loss_jvel = w_joint_vel * l1(pred[..., 6 + A:6 + 2 * A], target[..., 6 + A:6 + 2 * A])
    loss_h = w_root_height * l1(pred[..., 6 + 2 * A:], target[..., 6 + 2 * A:])
    total = loss_gyro + loss_gvec + loss_jpos + loss_jvel + loss_h
    return total, {
        "world_model/loss": total.item(),
        "world_model/gyro": loss_gyro.item(),
        "world_model/gvec": loss_gvec.item(),
        "world_model/joint_pos": loss_jpos.item(),
        "world_model/joint_vel": loss_jvel.item(),
        "world_model/root_height": loss_h.item(),
    }


def rollout_predictions(world_model, hist_encoder, world_obs, hist_obs, actions, alive,
                        next_world_obs, next_hist_obs, autoregressive=True, resid=None):
    """Predict the next world_state for every step of a rollout.

    Shapes are [T, B, ...]. With ``autoregressive`` the model is rolled open-loop: its own
    prediction becomes the next input and is appended to a sliding history window, so errors
    compound and the latent must stay informative over a horizon rather than one step. On an
    episode boundary the carry is reset to the true observation.
    """
    T = actions.shape[0]
    hist_feat = world_model.hist_feat
    preds = []
    # Residuals are teacher-forced from the stored rollout rather than recomputed: inside an
    # open-loop rollout there is no "actual" to subtract from, so an innovation is undefined.
    _r = lambda t: (resid[t] if resid is not None else None)
    if not autoregressive:
        for t in range(T):
            emb = hist_encoder(hist_obs[t], _r(t))
            preds.append(world_model(world_obs[t], emb, actions[t]))
        return torch.stack(preds)

    w, h = world_obs[0], hist_obs[0]
    for t in range(T):
        emb = hist_encoder(h, _r(t))
        p = world_model(w, emb, actions[t])
        preds.append(p)
        done = (alive[t] < 0.5).unsqueeze(-1)
        # slide the history window: drop the oldest frame, append the predicted one
        h_next = torch.cat([h[..., hist_feat:], p[..., :hist_feat]], dim=-1)
        h = torch.where(done, next_hist_obs[t], h_next)
        w = torch.where(done, next_world_obs[t], p)
    return torch.stack(preds)
