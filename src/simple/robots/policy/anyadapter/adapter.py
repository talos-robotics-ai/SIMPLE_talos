"""AnyAdapter — frozen base tracker + zero-init adapter for online robustness.

Port of OpenTrack's ``MLPWithAdapter`` / history encoder (flax -> torch, JAX -> rsl-rl).

The idea: a converged tracker already knows *what* motion to produce. Robustness to
terrain, pushes, payload and friction is a different problem — one that needs evidence
about the current dynamics, which is only observable in the recent proprioceptive history.
So instead of retraining the tracker (and risking its gait), we freeze it and add a
parallel pathway:

    base_hidden    = base[0](obs)
    adapter_hidden = adapter[0](history_embedding)
    for i in 1..n:
        out            = act(base_hidden + adapter_hidden)
        base_hidden    = base[i](out)
        adapter_hidden = adapter[i](out)
    return base_hidden + adapter_hidden

Every adapter layer is **zero-initialised**, so at step 0 the network is numerically
identical to the frozen base — training starts from the converged policy, not from noise,
and can only add corrections. The base weights get no gradient.

The history embedding comes from a 1-D conv encoder over the last ``hist_len`` frames of
[gyro(3), gravity(3), joint_pos(A), joint_vel(A)] = (6 + 2A) features/frame. That is the
channel through which the policy infers "the ground is softer / I am carrying something /
I was just pushed" without ever being told the physical parameters.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .nets_util import resolve_nn_activation


class ConvHistoryEncoder(nn.Module):
    """1-D conv over proprioceptive history -> latent. Shapes follow OpenTrack."""

    def __init__(self, hist_len: int, n_feat: int, embed_dim: int = 128,
                 filters=(64, 64), kernels=(9, 6), strides=(5, 3),
                 hidden=(256, 256), activation="elu",
                 resid_len: int = 0, resid_feat: int = 0):
        super().__init__()
        self.hist_len, self.n_feat = hist_len, n_feat
        self.resid_len, self.resid_feat = resid_len, resid_feat
        act = resolve_nn_activation(activation)
        layers, c, L = [], n_feat, hist_len
        for f, k, s in zip(filters, kernels, strides):
            layers += [nn.Conv1d(c, f, kernel_size=k, stride=s), act]
            c, L = f, (L - k) // s + 1
        if L < 1:
            raise ValueError(f"history too short ({hist_len}) for the conv stack")
        self.conv = nn.Sequential(*layers)
        # Innovation branch: the recent (actual - predicted) world-state residuals. The
        # strided conv above is a low-pass filter over ~1.6 s -- good for slow system-ID
        # (mass, friction), but it smears out transients. Residuals arrive on a short,
        # un-strided path so an impulse stays sharp.
        self.resid_mlp = None
        extra = 0
        if resid_len > 0:
            rin = resid_len * resid_feat
            self.resid_mlp = nn.Sequential(nn.Linear(rin, 128), act, nn.Linear(128, 64), act)
            extra = 64
        dims = [c * L + extra] + list(hidden)
        head = []
        for i in range(len(dims) - 1):
            head += [nn.Linear(dims[i], dims[i + 1]), act]
        head.append(nn.Linear(dims[-1], embed_dim))
        self.out = nn.Sequential(*head)
        self.embed_dim = embed_dim

    def forward(self, hist_flat: torch.Tensor, resid_flat: torch.Tensor | None = None):
        """hist_flat [B, hist_len*n_feat] (oldest..newest) -> [B, embed_dim]."""
        B = hist_flat.shape[0]
        x = hist_flat.view(B, self.hist_len, self.n_feat).transpose(1, 2)   # [B,C,L]
        h = self.conv(x).reshape(B, -1)
        if self.resid_mlp is not None:
            if resid_flat is None:
                raise ValueError("encoder built with a residual branch but got no residuals")
            h = torch.cat([h, self.resid_mlp(resid_flat)], dim=-1)
        return self.out(h)


class AdapterNet(nn.Module):
    """Base MLP + parallel zero-init adapter driven by the history embedding."""

    def __init__(self, obs_dim: int, hist_len: int, hist_feat: int, hidden_dims, out_dim: int,
                 embed_dim: int = 128, activation: str = "elu",
                 detach_embedding: bool = True,
                 resid_len: int = 0, resid_feat: int = 0, world_model_cfg: dict | None = None):
        super().__init__()
        self.obs_dim, self.hist_dim = obs_dim, hist_len * hist_feat
        self.resid_len, self.resid_feat = resid_len, resid_feat
        self.resid_dim = resid_len * resid_feat
        self.act = resolve_nn_activation(activation)
        sizes = list(hidden_dims) + [out_dim]

        self.base = nn.ModuleList()
        self.adapter = nn.ModuleList()
        self.base.append(nn.Linear(obs_dim, sizes[0]))
        self.adapter.append(nn.Linear(embed_dim, sizes[0]))
        for i in range(1, len(sizes)):
            self.base.append(nn.Linear(sizes[i - 1], sizes[i]))
            self.adapter.append(nn.Linear(sizes[i - 1], sizes[i]))

        for lin in self.adapter:                      # zero-init => identical to the base at t=0
            nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)

        self.hist_enc = ConvHistoryEncoder(hist_len, hist_feat, embed_dim, activation=activation,
                                           resid_len=resid_len, resid_feat=resid_feat)
        # The world model lives INSIDE the actor when residuals are used. It has to: the
        # encoder now consumes (actual - predicted), so the predictor must ship with the
        # policy or the checkpoint is unusable at deploy. As a submodule it lands in
        # actor_state_dict automatically. PPO never touches it (the env runs it under
        # no_grad), so it receives no policy gradient.
        self.world_model = None
        if world_model_cfg:
            from .world_model import WorldModel
            self.world_model = WorldModel(**world_model_cfg)
        # When the world model owns the encoder, the policy must not backprop into it: the
        # latent is shaped only by next-state prediction, never by the policy objective.
        self.detach_embedding = detach_embedding
        # eval-only ablation hook: None | "zeroed" | "shuffled" | "no_adapter".
        self.ablate = None

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        o, h = self.obs_dim, self.hist_dim
        obs, hist = latent[:, :o], latent[:, o:o + h]
        resid = latent[:, o + h:o + h + self.resid_dim] if self.resid_dim else None
        emb = self.hist_enc(hist, resid)
        if self.detach_embedding:
            emb = emb.detach()
        if self.ablate == "zeroed":
            emb = torch.zeros_like(emb)
        elif self.ablate == "shuffled":
            emb = emb[torch.randperm(emb.shape[0], device=emb.device)]
        if self.ablate == "no_adapter":
            b = self.base[0](obs)
            for i in range(1, len(self.base)):
                b = self.base[i](self.act(b))
            return b
        b = self.base[0](obs)
        a = self.adapter[0](emb)
        for i in range(1, len(self.base)):
            out = self.act(b + a)
            b = self.base[i](out)
            a = self.adapter[i](out)
        return b + a

    # ---------------------------------------------------------------- base weights
    def load_base_from_mlp(self, mlp: nn.Module):
        """Copy weights from a trained rsl_rl MLP (Sequential of Linear/activation)."""
        lins = [m for m in mlp.modules() if isinstance(m, nn.Linear)]
        if len(lins) != len(self.base):
            raise ValueError(f"base has {len(self.base)} layers, checkpoint MLP has {len(lins)}")
        for dst, src in zip(self.base, lins):
            if dst.weight.shape != src.weight.shape:
                raise ValueError(f"shape mismatch {tuple(dst.weight.shape)} vs {tuple(src.weight.shape)}")
            dst.weight.data.copy_(src.weight.data)
            dst.bias.data.copy_(src.bias.data)

    def freeze_base(self):
        for lin in self.base:
            for p in lin.parameters():
                p.requires_grad_(False)
