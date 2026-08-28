"""H2 AnyAdapter standing/walking policy — talos_walk checkpoint, MuJoCo deploy.

Drives the ``h2_policy`` checkpoint (``cfgs.pkl`` + ``model_7600.pt``): an AnyAdapter
actor (frozen HZD/AMO tracker + adapter + world model) trained in Genesis at 50 Hz.
In SIMPLE it is used as a *standing balance* controller for the legs of the floating-base
H2 while a manipulation task drives the upper body — see
``simple/tasks/h2_wholebody_open_cnc_door.py``.

The checkpoint is not a feed-forward MLP; three properties drive the whole class:

**The action is a residual on a live reference.** Training's ``_action_to_target`` is
``q_des + action * action_scale``, where ``q_des`` comes from the HZD gait library plus
the phi_walk AMO residual plus the commanded arm pose. The reference generator therefore
runs every policy tick here too, rebuilt from the vendored talos_walk building blocks in
:mod:`simple.robots.policy.anyadapter` (torch-only; no Genesis at inference).

**The network has three inputs**: a 4x187 observation stack (newest frame first), a 79x68
proprioceptive history (oldest first), and a 5x69 *innovation* channel — the difference
between what the shipped world model predicted and what actually happened. The world
model lives inside ``actor_state_dict`` precisely because it is needed at deploy.

**Prediction happens before physics.** The world model predicts from
``(state_t, latent_t, action_t)``, so the prediction is formed as the LAST thing
:meth:`step` does, once the action is known. Getting this ordering wrong silently
compares against a prediction made with the wrong action, and nothing crashes.

Everything the checkpoint determines — joint order, default pose, PD gains, torque
limits, action/observation scales, AMO command boxes — is read from ``cfgs.pkl`` at load
time rather than duplicated here. ``cfgs.pkl`` records absolute paths from the training
machine; the gait library, phi checkpoint and kintree are resolved against the local
``h2_policy`` directory instead.

Conventions (chosen to match MuJoCo, unlike the robojudo reference implementation):

* quaternions are **(w, x, y, z)** — pass ``qpos[3:7]`` of the free joint directly;
* the gyro is the **body-frame** angular rate — pass ``qvel[3:6]`` of the free joint
  directly. MuJoCo already stores the free joint's rotational velocity in the body
  frame; rotating it by the base quaternion would be a double transform, invisible at
  identity yaw and wrong everywhere else.

Stand mode: the training run has ``amo.stand.enable``, so at a zero velocity command the
reference pins to the default pose (plus the AMO residual) and the gait clock freezes —
the checkpoint is a standing balance controller without further ceremony. This is the
regime the whole-body door task runs it in.
"""

from __future__ import annotations

import math
import os
import pickle

import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

#: |z| from the foot link origin down to the sole plane. From the talos_walk H2
#: RobotSpec (``sole_center=(0.04, 0.0376, -0.0543)``); the foot LINK origin is not the
#: sole, and omitting the offset biases every height the world model sees by ~54 mm.
H2_SOLE_OFFSET = 0.0543


def get_gravity_orientation(quat_wxyz: np.ndarray) -> np.ndarray:
    """Gravity direction in the body frame of a (w, x, y, z) quaternion.

    Equals ``R(q)^T @ (0, 0, -1)``; pinned against the rotation-matrix form by
    ``scripts/tests/test_h2_anyadapter_policy.py``.
    """
    qw, qx, qy, qz = (float(v) for v in quat_wxyz)
    return np.array(
        [
            2.0 * (qw * qy - qx * qz),
            -2.0 * (qz * qy + qw * qx),
            1.0 - 2.0 * (qw * qw + qz * qz),
        ],
        dtype=np.float32,
    )


class H2AnyAdapter_Policy:
    """AnyAdapter (frozen tracker + adapter + world model) H2 locomotion policy."""

    def __init__(
        self,
        policy_dir: str | None = None,
        device: str = "cpu",
        ckpt: int = 7600,
        pin_torch_threads: bool = True,
    ) -> None:
        # Every tensor in this control loop is batch-size 1, so per-kernel thread-launch
        # overhead dwarfs the arithmetic: measured on this policy, 24 threads is ~40 ms a
        # tick and 1 thread is ~3 ms. cuRobo's CUDA planning is unaffected.
        if pin_torch_threads and torch.get_num_threads() > 1:
            torch.set_num_threads(1)

        self.device = torch.device(device)
        self.policy_dir = policy_dir or os.path.join(BASE_DIR, "h2_policy")

        cfgs_path = os.path.join(self.policy_dir, "cfgs.pkl")
        if not os.path.exists(cfgs_path):
            raise FileNotFoundError(
                f"{cfgs_path} not found. A trained run is cfgs.pkl + model_<iter>.pt."
            )
        with open(cfgs_path, "rb") as f:
            cfgs = pickle.load(f)
        self.env_cfg, self.obs_cfg, self.reward_cfg, self.command_cfg = cfgs[0], cfgs[1], cfgs[2], cfgs[3]
        self.train_cfg = cfgs[5]

        # -- tables the checkpoint determines (policy joint order: legs, waist, arms, head)
        self.joint_names: list[str] = list(self.env_cfg["joint_names"])
        self.num_actions = self.A = int(self.env_cfg["num_actions"])
        assert len(self.joint_names) == self.A
        self.default_pos = np.array(
            [self.env_cfg["default_joint_angles"][n] for n in self.joint_names], dtype=np.float64
        )
        self.kp = np.asarray(self.env_cfg["kp"], dtype=np.float64)
        self.kd = np.asarray(self.env_cfg["kd"], dtype=np.float64)
        self.torque_limits = np.asarray(self.env_cfg["torque_limits"], dtype=np.float64)

        self.dt = float(self.env_cfg["dt"])  # 0.02 s: the policy tick the caller must honour
        self.action_scale = float(
            self.env_cfg.get("anytrack", {}).get("action_scale", self.env_cfg["action_scale"])
        )
        self.action_clip = float(self.env_cfg["clip_actions"])

        self._build_reference()
        self._build_nets(ckpt)
        self.reset()

    # ------------------------------------------------------------------ setup
    def _local(self, *relative: str) -> str:
        """Resolve a run asset against the local checkout. ``cfgs.pkl`` records absolute
        paths from the training machine; trusting the pickle would only ever work there."""
        path = os.path.join(self.policy_dir, *relative)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} missing — the h2_policy directory must carry the gait library, "
                f"phi_walk.pt and kintree.npz next to the checkpoint"
            )
        return path

    def _build_reference(self) -> None:
        """Gait library + phi_walk + reference FK — everything that produces q_des."""
        from simple.robots.policy.anyadapter import GtAssembler, PhiWalk, RobotKinematics, TorchGaitLibrary

        dev = self.device
        self.default_q = torch.tensor(self.default_pos, device=dev, dtype=torch.float32)

        self.gait = TorchGaitLibrary(
            self._local("gait_library"), self.joint_names, self.default_q.tolist(), dev
        )
        self.period = self.gait.period

        amo = self.env_cfg["amo"]
        self.n_lower, self.n_upper = int(amo["n_lower"]), int(amo["n_upper"])
        self.phi = PhiWalk.load(
            self._local("phi_walk.pt"),
            input_dim=self.n_upper + 7,
            output_dim=self.n_lower,
            device=dev,
        )
        self.lower_idx = torch.arange(self.n_lower, device=dev)
        self.upper_idx = torch.arange(self.n_lower, self.n_lower + self.n_upper, device=dev)
        self.amo_cmd_scale = torch.tensor(amo["cmd_scale"], device=dev, dtype=torch.float32)
        self.arm_amp = np.asarray(amo["arm_amp"], dtype=np.float32)
        # This deployment stands permanently, so the wider stand-mode command box is the
        # honest clamp envelope (walking's pitch box, e.g., is [-0.3, 0.45] vs stand's
        # [-0.4, 0.7]).
        stand = amo.get("stand", {})
        self.rpy_ranges = tuple(
            tuple(stand.get(k, amo[k])) for k in ("roll_range", "pitch_range", "yaw_range")
        )
        self.height_range = tuple(stand.get("height_range", amo["height_range"]))

        # analytic step-turn layer (mirrors HzdEnv._turn_layer)
        self.turn_ref_enable = bool(self.env_cfg.get("turn_reference", False))
        self.hy_left = self.joint_names.index("left_hip_yaw_joint")
        self.hy_right = self.joint_names.index("right_hip_yaw_joint")

        self.stand_enable = bool(stand.get("enable", False))
        self.stand_thr_vx = float(self.command_cfg.get("stand_thresh_vx", -1.0))
        self.stand_thr_wz = float(self.command_cfg.get("stand_thresh_wz", -1.0))

        self.base_height_nominal = float(self.reward_cfg["base_height_target"])

        self.kin = RobotKinematics(self._local("kintree.npz"), device=dev, dtype=torch.float32)
        self.gt = GtAssembler(self.kin, 1, self.dt, dev, dtype=torch.float32)
        at = self.env_cfg["anytrack"]
        self.li_feet = torch.tensor(at["link_feet"], dtype=torch.long, device=dev)
        self.foot_link_idx = [self.kin.link_names.index(n) for n in self.env_cfg["foot_link_names"]]

    def _build_nets(self, ckpt: int) -> None:
        """AdapterNet + WorldModel, loaded from the checkpoint's ``actor_state_dict``.

        Built directly rather than through rsl-rl's AdapterActor: that wants the training
        runner's obs-group contract, while deploy only needs the deterministic trunk. The
        distribution's ``std_param`` is for sampling and is deliberately not loaded.
        """
        from simple.robots.policy.anyadapter import AdapterNet, world_dims

        acfg = self.env_cfg.get("adapter", {})
        self.hist_len = int(acfg.get("hist_len", 79))
        self.resid_len = int(acfg.get("resid_len", 0))
        self.resid_clip = float(acfg.get("resid_clip", 5.0))
        embed_dim = int(acfg.get("embed_dim", 128))
        self.wm_vel_scale = float(acfg.get("vel_scale", self.obs_cfg["dof_vel_scale"]))

        self.hist_feat, self.world_dim, _ = world_dims(self.A)
        self.single_obs_dim = self._obs_dim()

        # The checkpoint's world model was built by the actor from the ACTOR block;
        # vel_scale and dt are not constructor-shape parameters, so a divergence would
        # silently corrupt every prediction with no error anywhere.
        actor_block = self.train_cfg.get("actor", {})
        wm_cfg = dict(actor_block.get("world_model_cfg") or self.train_cfg["algorithm"].get("world_model_cfg", {}))
        allowed = {"action_dim", "embed_dim", "hidden", "activation", "vel_scale", "dt"}
        wm_cfg = {k: v for k, v in wm_cfg.items() if k in allowed}

        hidden_dims = tuple(actor_block.get("hidden_dims", (512, 256, 128)))
        activation = actor_block.get("activation", "elu")

        self.net = AdapterNet(
            obs_dim=self.single_obs_dim * int(self.obs_cfg["history_len"]),
            hist_len=self.hist_len,
            hist_feat=self.hist_feat,
            hidden_dims=hidden_dims,
            out_dim=self.A,
            embed_dim=embed_dim,
            activation=activation,
            resid_len=self.resid_len,
            resid_feat=self.world_dim,
            world_model_cfg=wm_cfg or None,
        ).to(self.device)

        ckpt_path = os.path.join(self.policy_dir, f"model_{ckpt}.pt")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"{ckpt_path} not found")
        sd = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        mlp_sd = {k[len("mlp."):]: v for k, v in sd["actor_state_dict"].items() if k.startswith("mlp.")}
        missing, unexpected = self.net.load_state_dict(mlp_sd, strict=False)
        if missing:
            raise ValueError(f"checkpoint is missing weights for: {sorted(missing)[:8]}")
        if unexpected:
            raise ValueError(f"checkpoint has unexpected weights: {sorted(unexpected)[:8]}")
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

        self.world_model = self.net.world_model
        self.hist_encoder = self.net.hist_enc
        if self.resid_len > 0 and self.world_model is None:
            raise ValueError(
                "resid_len > 0 but the checkpoint carries no world model; the innovation "
                "channel would be fed zeros, which is badly out of distribution"
            )

    def _obs_dim(self) -> int:
        """Per-frame observation width, mirroring HzdEnv/AnyTrackEnv._obs_dim:
        base 11 + 3A, + AMO (4 + n_upper), + tracking (2A + 1 + n_feet)."""
        base = 11 + 3 * self.A
        amo = 4 + self.n_upper if self.env_cfg.get("amo", {}).get("enable", False) else 0
        at = 2 * self.A + 1 + len(self.env_cfg["anytrack"]["link_feet"])
        return base + amo + at

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        """Episode boundary: zero every history and command buffer, as training's
        ``_reset_idx`` does. Deliberately NOT under inference_mode — buffers created
        there become inference tensors, which the command setters could not mutate."""
        dev, A = self.device, self.A
        z = lambda *s: torch.zeros(s, device=dev, dtype=torch.float32)  # noqa: E731

        self.timestep = 0
        self._actions = z(1, A)
        self.last_action = np.zeros(A)

        self.commands = z(1, 3)

        # AMO command: torso attitude/height and arm pose. Held, not resampled — at
        # deploy these are the caller's. Zero arms is the centre of the training
        # distribution (arms straight down), NOT default_joint_angles.
        self.amo_rpy = z(1, 3)
        self.amo_h = z(1)
        self.amo_arm = z(1, self.n_upper)
        self.base_height_cmd = torch.full((1,), self.base_height_nominal, device=dev)
        self.torso_pg_cmd = z(1, 3)
        self.torso_pg_cmd[:, 2] = -1.0

        self.q_des = self.default_q.unsqueeze(0).clone()
        self.qd_des = z(1, A)
        self.sin_phase = z(1)
        self.cos_phase = torch.ones(1, device=dev)
        self.ref_feet_h = z(len(self.li_feet))

        self.obs_history = z(int(self.obs_cfg["history_len"]), self.single_obs_dim)
        self.proprio_hist = z(self.hist_len, self.hist_feat)
        self.residual_hist = z(max(self.resid_len, 1), self.world_dim)
        self._prev_world = z(1, self.world_dim)
        self._prev_latent = z(1, self.hist_encoder.embed_dim)
        self._pred_world = z(1, self.world_dim)
        self._pred_valid = False
        self._fill_history = True

        # Populate q_des now, so spawn poses can be read before the first step.
        self._update_reference()
        self.gt.reset(torch.zeros(1, dtype=torch.long, device=dev))

    # --------------------------------------------------------------- commands
    def set_velocity_command(self, vx: float, wz: float = 0.0) -> None:
        """Held until changed. (0, 0) engages the stand override: the reference pins to
        the default pose and the gait clock freezes."""
        self.commands[0, 0] = float(vx)
        self.commands[0, 1] = 0.0
        self.commands[0, 2] = float(wz)

    def set_amo_command(self, arm=None, rpy=None, height: float | None = None) -> None:
        """Set the torso attitude/height and arm pose the policy's reference tracks.

        The arm vector is ``n_upper`` joint angles, left arm first, applied ABSOLUTELY —
        all-zeros means arms straight down (the training neutral). Everything is clamped
        to the training command box: outside it the policy has never seen the command.
        NOTE the elbow's zero is already a 90° L-bend and its box caps at 1.0 rad, so the
        straightest in-distribution elbow command is 1.0, not the MJCF's 1.57 rest pose.
        """
        if arm is not None:
            arm = np.asarray(arm, dtype=np.float32)
            if arm.shape != (self.n_upper,):
                raise ValueError(f"amo_arm must have {self.n_upper} entries, got {arm.shape}")
            arm = np.clip(arm, -self.arm_amp, self.arm_amp)
            self.amo_arm[0] = torch.tensor(arm, device=self.device)

        if rpy is not None:
            rpy = np.asarray(rpy, dtype=np.float32)
            for i, bounds in enumerate(self.rpy_ranges):
                rpy[i] = float(np.clip(rpy[i], *bounds))
            self.amo_rpy[0] = torch.tensor(rpy, device=self.device)

        if height is not None:
            self.amo_h[0] = float(np.clip(height, *self.height_range))

        # cached reward targets in training; here they feed the observation and the
        # reference FK, so they must be recomputed with the command
        roll, pitch = float(self.amo_rpy[0, 0]), float(self.amo_rpy[0, 1])
        cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
        self.torso_pg_cmd[0] = torch.tensor([sp, -sr * cp, -cr * cp], device=self.device, dtype=torch.float32)
        self.base_height_cmd[0] = self.base_height_nominal + float(self.amo_h[0])

    @property
    def stand_mask(self) -> bool:
        if not self.stand_enable:
            return False
        return (
            abs(float(self.commands[0, 0])) < self.stand_thr_vx
            and abs(float(self.commands[0, 2])) < self.stand_thr_wz
        )

    # -------------------------------------------------------------- reference
    def _update_reference(self) -> None:
        """q_des / qd_des / phase, mirroring HzdEnv._update_reference."""
        t = torch.tensor([self.timestep * self.dt], device=self.device)
        q_des, qd_des, phase, domain = self.gait.reference(self.commands[:, 0], t)

        if self.turn_ref_enable:
            q_des, qd_des = self._turn_layer(q_des, qd_des, phase, domain)

        if self.stand_mask:
            q_des = self.default_q.unsqueeze(0).clone()
            qd_des = torch.zeros_like(qd_des)
            phase = torch.zeros_like(phase)

        # AMO: phi_walk residual on the lower body + the commanded arm pose
        delta = self.phi.residual(self.amo_arm, self.amo_rpy, self.amo_h, phase, self.commands[:, 0])
        q_des[:, self.lower_idx] = q_des[:, self.lower_idx] + delta
        q_des[:, self.upper_idx] = self.amo_arm
        qd_des[:, self.upper_idx] = 0.0

        arg = 2.0 * math.pi * phase
        self.sin_phase, self.cos_phase = torch.sin(arg), torch.cos(arg)
        self.q_des, self.qd_des = q_des, qd_des

        # reference foot heights come from FK on the reference pose
        g = self.gt.assemble(self.q_des, self.qd_des, self.base_height_cmd, self.torso_pg_cmd)
        self.ref_feet_h = g.link_pos[:, self.li_feet, 2]

    def _turn_layer(self, q_ref, qd_ref, phase, domain):
        """Analytic step-turn, mirroring HzdEnv._turn_layer: the stance leg's hip yaw
        sweeps so the planted foot stays put and the pelvis rotates."""
        wz = self.commands[:, 2]
        tau = torch.where(domain == 1, (phase - 0.5) / 0.5, phase / 0.5)
        T_half = 0.5 * self.period
        psi = wz * T_half
        a, b = 0.25, 0.85
        u = ((tau - a) / (b - a)).clamp(0.0, 1.0)
        s = u * u * (3.0 - 2.0 * u)
        ds_dt = 6.0 * u * (1.0 - u) / ((b - a) * T_half)
        off_stance, off_swing = -psi * s, -psi * (1.0 - s)
        d_stance, d_swing = -psi * ds_dt, psi * ds_dt
        right_st = domain == 0
        q_ref[:, self.hy_right] += torch.where(right_st, off_stance, off_swing)
        q_ref[:, self.hy_left] += torch.where(right_st, off_swing, off_stance)
        if qd_ref is not None:
            qd_ref[:, self.hy_right] += torch.where(right_st, d_stance, d_swing)
            qd_ref[:, self.hy_left] += torch.where(right_st, d_swing, d_stance)
        return q_ref, qd_ref

    # ------------------------------------------------------------ observation
    def kinematic_base_height(self, dof_pos: np.ndarray, base_quat_wxyz: np.ndarray) -> float:
        """Pelvis height above the lowest sole, from FK at the measured orientation.

        For plants with no trustworthy odometry. FK runs with the pelvis at the origin
        and the MEASURED base orientation, so link z is already gravity-aligned and the
        lowest sole is the ground. Valid while at least one foot is down on flat ground.
        """
        q = torch.tensor(np.asarray(dof_pos, dtype=np.float32), device=self.device).unsqueeze(0)
        root_quat = torch.tensor(
            np.asarray(base_quat_wxyz, dtype=np.float32), device=self.device
        ).unsqueeze(0)
        root_pos = torch.zeros(1, 3, device=self.device, dtype=torch.float32)
        with torch.no_grad():
            link_pos, _ = self.kin.forward(root_pos, root_quat, q)
        feet_z = link_pos[0, self.foot_link_idx, 2]
        return float(-feet_z.min().item() + H2_SOLE_OFFSET)

    def _obs_frame(self, dof_pos, dof_vel, gravity, ang_vel) -> torch.Tensor:
        """One 187-D frame: base + AMO command + tracking error."""
        o = self.obs_cfg
        command_scale = torch.tensor(o["command_scale"], device=self.device)
        base = torch.cat(
            [
                ang_vel * o["ang_vel_scale"],
                gravity,
                self.commands * command_scale,
                (dof_pos - self.default_q.unsqueeze(0)) * o["dof_pos_scale"],
                dof_vel * o["dof_vel_scale"],
                self._actions,
                self.sin_phase.unsqueeze(-1),
                self.cos_phase.unsqueeze(-1),
            ],
            dim=-1,
        )
        amo = torch.cat(
            [
                self.amo_rpy * self.amo_cmd_scale[:3],
                (self.amo_h * self.amo_cmd_scale[3]).unsqueeze(-1),
                self.amo_arm,
            ],
            dim=-1,
        )
        track = torch.cat(
            [
                (self.q_des - dof_pos) * o["dof_pos_scale"],
                (self.qd_des - dof_vel) * o["dof_vel_scale"],
                self.base_height_cmd.unsqueeze(-1),
                self.ref_feet_h,
            ],
            dim=-1,
        )
        return torch.cat([base, amo, track], dim=-1)

    def _world_frame(self, dof_pos, dof_vel, gravity, ang_vel, base_height) -> torch.Tensor:
        return torch.cat(
            [
                ang_vel * self.wm_vel_scale,
                gravity,
                (dof_pos - self.default_q.unsqueeze(0)) * self.obs_cfg["dof_pos_scale"],
                dof_vel * self.wm_vel_scale,
                torch.tensor([[base_height]], device=self.device, dtype=torch.float32),
            ],
            dim=-1,
        )

    # ------------------------------------------------------------------ step
    @torch.inference_mode()
    def step(
        self,
        dof_pos: np.ndarray,
        dof_vel: np.ndarray,
        base_quat_wxyz: np.ndarray,
        base_ang_vel: np.ndarray,
        base_height: float,
    ) -> np.ndarray:
        """One 50 Hz policy tick. Returns the 31 PD position targets, policy joint order.

        Args:
            dof_pos / dof_vel: the 31 policy joints, in ``self.joint_names`` order.
            base_quat_wxyz: pelvis orientation, MuJoCo layout (``qpos[3:7]``).
            base_ang_vel: pelvis angular rate in the BODY frame (``qvel[3:6]`` as-is).
            base_height: pelvis height above the ground plane.

        The caller owns the cadence: call this every ``self.dt`` seconds of simulation
        (10 physics steps at 0.002 s) and hold the returned targets in between.
        """
        self._update_reference()

        dof_pos = torch.tensor(np.asarray(dof_pos, dtype=np.float32), device=self.device).unsqueeze(0)
        dof_vel = torch.tensor(np.asarray(dof_vel, dtype=np.float32), device=self.device).unsqueeze(0)
        gravity = torch.tensor(get_gravity_orientation(base_quat_wxyz), device=self.device).unsqueeze(0)
        ang_vel = torch.tensor(np.asarray(base_ang_vel, dtype=np.float32), device=self.device).unsqueeze(0)

        # -- policy observation stack (index 0 = newest) --
        frame = self._obs_frame(dof_pos, dof_vel, gravity, ang_vel)
        self.obs_history = torch.roll(self.obs_history, 1, dims=0)
        self.obs_history[0] = frame[0]
        if self._fill_history:
            self.obs_history[:] = frame[0]

        # -- proprioceptive history (oldest first) + innovation --
        w = self._world_frame(dof_pos, dof_vel, gravity, ang_vel, float(base_height))
        f = w[:, : self.hist_feat]
        self.proprio_hist = torch.roll(self.proprio_hist, -1, dims=0)
        self.proprio_hist[-1] = f[0]
        if self._fill_history:
            self.proprio_hist[:] = f[0]
            self._fill_history = False

        if self.resid_len > 0:
            if self._pred_valid:
                r = (w - self._pred_world).clamp(-self.resid_clip, self.resid_clip)
            else:
                # no prior prediction exists yet; a zero innovation is the only honest
                # value — (w - 0) would feed the encoder raw state
                r = torch.zeros_like(w)
            self.residual_hist = torch.roll(self.residual_hist, -1, dims=0)
            self.residual_hist[-1] = r[0]

        self._prev_world = w
        self._prev_latent = self.hist_encoder(
            self.proprio_hist.reshape(1, -1), self.residual_hist.reshape(1, -1)
        )

        latent = torch.cat(
            [
                self.obs_history.reshape(1, -1),
                self.proprio_hist.reshape(1, -1),
                self.residual_hist.reshape(1, -1),
            ],
            dim=-1,
        )

        # -- action --
        raw = self.net(latent)
        clipped = torch.clip(raw, -self.action_clip, self.action_clip)
        self._actions = clipped  # what the next observation frame reports
        self.last_action = clipped[0].cpu().numpy().copy()

        # Predict the next world state BEFORE the action is applied, from
        # (state_t, latent_t, action_t). This ordering is the correctness argument for
        # the whole innovation channel — see the module docstring.
        if self.resid_len > 0 and self.world_model is not None:
            self._pred_world = self.world_model(self._prev_world, self._prev_latent, clipped)
            self._pred_valid = True

        self.timestep += 1

        # PD target = q_des + action*action_scale: a residual on the LIVE reference,
        # not on the default pose.
        return (self.q_des[0] + clipped[0] * self.action_scale).cpu().numpy()

    # ------------------------------------------------------------- state capture
    #: Everything :meth:`step` reads or writes between ticks. ``gt`` carries the
    #: finite-difference history of the reference FK, so it is part of the loop state.
    _STATE_TENSORS = (
        "_actions", "commands", "amo_rpy", "amo_h", "amo_arm", "base_height_cmd",
        "torso_pg_cmd", "q_des", "qd_des", "sin_phase", "cos_phase", "ref_feet_h",
        "obs_history", "proprio_hist", "residual_hist", "_prev_world", "_prev_latent",
        "_pred_world",
    )
    _STATE_SCALARS = ("timestep", "_pred_valid", "_fill_history")

    def snapshot(self) -> dict:
        """Copy of the full control-loop state, for scratch rollouts.

        The grasp probe steps the SAME policy object against a scratch ``MjData``; a
        snapshot taken before and restored after keeps the probe from contaminating the
        live episode's histories (79 proprio frames and the world-model innovation chain
        would otherwise carry the probe's alternate reality back into the real loop).
        """
        state = {name: getattr(self, name).clone() for name in self._STATE_TENSORS}
        state.update({name: getattr(self, name) for name in self._STATE_SCALARS})
        state["last_action"] = self.last_action.copy()
        state["gt"] = (
            self.gt._prev_pos.clone(), self.gt._prev_quat.clone(), self.gt._have_prev.clone()
        )
        return state

    def restore(self, state: dict) -> None:
        """Restore a :meth:`snapshot`. Assignment, not in-place copy: step() runs under
        ``inference_mode`` and replaces these tensors wholesale anyway."""
        for name in self._STATE_TENSORS:
            setattr(self, name, state[name].clone())
        for name in self._STATE_SCALARS:
            setattr(self, name, state[name])
        self.last_action = state["last_action"].copy()
        prev_pos, prev_quat, have_prev = state["gt"]
        self.gt._prev_pos = prev_pos.clone()
        self.gt._prev_quat = prev_quat.clone()
        self.gt._have_prev = have_prev.clone()

    # ------------------------------------------------------------------ misc
    def stand_reference(self) -> np.ndarray:
        """The reference pose at the current command (phase 0 after reset), policy joint
        order. Spawn/ramp the robot ONTO this, not onto ``default_pos``: training resets
        onto the reference, which sits ~0.34 rad from the default at the knee (the phi
        residual), and spawning on the default is a step input the policy spends its
        first second driving out."""
        return self.q_des[0].cpu().numpy().copy()

    def phase(self) -> float:
        return float(torch.atan2(self.sin_phase, self.cos_phase).item() / (2 * math.pi)) % 1.0
