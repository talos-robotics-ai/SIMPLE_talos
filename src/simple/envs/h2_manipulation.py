"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

Fixed-base H2 manipulation environment.

Deliberately generic: it knows about a fixed-base robot, a task that may carry its own
per-physics-step control law, cameras, and Gymnasium's reset/step contract. It knows
nothing about any particular task -- the MC70 door, its grasp, its optimizer and its
success rule all live in the task.

The one thing this environment adds over :class:`LocoManipulationEnv` is the **substep
loop**: one environment step is a batch of physics steps, and a task's control law is
re-evaluated for every one of them. Commands that are a function of simulation time would
otherwise depend on how many physics steps the batch happened to contain.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from simple.core.task import Task
from simple.envs.base_dual_env import BaseDualSim


class H2ManipulationEnv(BaseDualSim):
    """MuJoCo physics, an optional visual backend, and a task-owned control law."""

    def __init__(
        self,
        task: str | Task,
        sim_mode: str = "mujoco_genesis",
        headless: bool = True,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(task, sim_mode, headless, *args, **kwargs)
        # TaskRegistry caches one instance per uid, so a second environment in the same
        # process gets the first one's constructor arguments. The DR level is the one that
        # must follow this environment rather than whoever built the task first.
        dr_level = kwargs.get("dr_level")
        if dr_level is not None and hasattr(self.task, "dr"):
            self.task.dr.level = int(dr_level)
        #: The task's per-physics-step control law for the current episode, if it has one.
        self.controller: Any = None
        self.step_count = 0
        self._success = False

    # -- timing ------------------------------------------------------------------------

    @property
    def substeps(self) -> int:
        """Physics steps per environment step, from the task's own rates."""
        timestep = float(self.mujoco.mjModel.opt.timestep)
        return max(1, int(round(1.0 / (self.task.metadata["render_hz"] * timestep))))

    @property
    def max_episode_steps(self) -> int:
        return int(self.task.metadata.get("max_episode_steps", 1000))

    # -- lifecycle ---------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Dict[str, Any] | None = None,
    ) -> tuple[Dict[str, Any], Dict[str, Any]]:
        super().reset(seed=seed, options=options)

        self.task.reset(seed, options)
        self.mujoco.update_layout()
        self.mujoco.step(render=False)

        # The task's control law is bound to the freshly compiled model, so it captures
        # the actuator baseline before anything has scaled it.
        self.controller = (
            self.task.make_controller(self.mujoco.mjModel, self.mujoco.mjData)
            if hasattr(self.task, "make_controller")
            else None
        )

        visual_sim = self.visual_sim
        if visual_sim is not None:
            # Rebuilt for the new layout, then overwritten from the MuJoCo state. It never
            # simulates on its own.
            visual_sim.reset()
            visual_sim.update_layout()
            visual_sim.step(self.mujoco)

        self.step_count = 0
        self._success = False
        return self._get_obs(), self._get_info()

    def step(self, action):
        # The action is the environment-rate view of the command. A task with its own
        # control law refines it at the physics rate inside the substep loop below.
        if action is not None:
            self.mujoco.apply_action(action)

        import mujoco

        for _ in range(self.substeps):
            if self.controller is not None:
                self.controller.substep()
            mujoco.mj_step(self.mujoco.mjModel, self.mujoco.mjData)
            if self.controller is not None and self.controller.done:
                break
        self.mujoco.render_step += 1

        if self.visual_sim is not None:
            self.visual_sim.step(self.mujoco)
            # The visual backend is synchronized from MuJoCo, never simulated. Genesis can
            # prove that; asserting it here means every recorded episode carries the check
            # rather than only the diagnostic scripts.
            if hasattr(self.visual_sim, "assert_no_physics_advanced"):
                self.visual_sim.assert_no_physics_advanced()

        self.step_count += 1
        obs = self._get_obs()
        info = self._get_info()
        # Reaching the door target latches the physical goal inside the controller, but the
        # rollout continues through release, retreat and return-home.  Evaluate that goal
        # only after cleanup reaches COMPLETE; an earlier controller failure is a
        # truncation, even if the door happened to cross the threshold first.
        episode_complete = bool(
            self.controller is None
            or getattr(self.controller, "episode_complete", False)
        )
        goal_reached = bool(self.task.check_success(info, mujoco_env=self.mujoco))
        terminated = episode_complete and goal_reached
        reward = (
            float(self.task.compute_reward(info, mujoco_env=self.mujoco))
            if episode_complete
            else 0.0
        )
        # Gymnasium semantics: an unrecoverable task failure ends the episode too, but as a
        # truncation -- the complete task lifecycle was not achieved.
        failed = bool(self.controller is not None and self.controller.done and not terminated)
        truncated = failed or self.step_count >= self.max_episode_steps
        # ``door_open_success`` remains the diagnostic physical-goal latch. ``success`` is
        # the externally visible Gym outcome and therefore becomes true only at COMPLETE.
        info["success"] = bool(terminated)
        self._success = terminated
        return obs, reward, terminated, truncated, info

    # -- observations ------------------------------------------------------------------

    def _get_obs(self) -> Dict[str, Any]:
        state = (
            self.controller.state()
            if self.controller is not None and hasattr(self.controller, "state")
            else np.asarray(list(self.mujoco.get_robot_qpos().values()), dtype=np.float32)
        )
        return {"state": state, **self._render_frame()}

    def _get_info(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {"step": self.step_count}
        if self.controller is not None and hasattr(self.controller, "info"):
            info.update(self.controller.info())
        return info

    def render(self):
        return self._render_frame()

    def _render_frame(self) -> Dict[str, np.ndarray]:
        visual_sim = self.visual_sim
        return self.mujoco.render() if visual_sim is None else visual_sim.render()

    def close(self):
        if self.controller is not None and hasattr(self.controller, "close"):
            self.controller.close()
        self.controller = None
        super().close()
