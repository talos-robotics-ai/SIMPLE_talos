"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.
"""

from __future__ import annotations

import gymnasium as gym
from gymnasium import spaces
from typing import Any, Dict, Optional
import numpy as np

from simple.core.task import Task
from simple.envs.base_dual_env import BaseDualSim
from simple.robots.protocols import Humanoid

# import transforms3d as t3d

from simple.envs.base_dual_env import BaseDualSim
# from simple.constants import GripperAction
# from simple.robots.protocols import Graspable

class LocoManipulationEnv(BaseDualSim):

    _success: bool 
    
    def __init__(
        self, 
        task : str | Task, #
        sim_mode="mujoco_isaac",  # =SIM_MODE.MUJOCO_ISAAC
        headless=True, 
        *args, 
        **kwargs
    ) -> None:
        super().__init__(task, sim_mode, headless, *args, **kwargs)
    
    def _get_obs(self):
        qpos = np.asarray(list(self.mujoco.get_robot_qpos().values()), dtype=np.float32)
        if self.isaac:
            isaacsim_joint_indices = []
            for jname, _ in self.mujoco.get_robot_qpos().items():
                isaac_jname = self.task.robot.jname_mujoco_to_isaac(jname)
                isaacsim_joint_indices.append(self.isaac.robot.get_dof_index(isaac_jname))
            qpos = self.isaac.robot.get_joint_positions(joint_indices=isaacsim_joint_indices)
        else:
            ...

        return {
            "joint_qpos": qpos,
            ** self._render_frame()
        }
    
    def _get_info(self):
        info = {}
        for k, v in self.mujoco.mj_objects.items():
            info[str(k)] = np.concatenate([v.xpos, v.xquat])
        return info

    def reset(
        self, 
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:  # type: ignore
        super().reset(seed=seed, options=options)

        self.task.reset(seed, options)
        self.mujoco.update_layout()
        self.mujoco.step(render=False)
        visual_sim = self.visual_sim
        if visual_sim is not None:
            # The visual backend (Isaac Sim or Genesis) is rebuilt for the new layout and
            # then overwritten with the MuJoCo state -- it never simulates on its own.
            visual_sim.reset()
            visual_sim.update_layout()
            visual_sim.step(self.mujoco)

        self.step_count = 0
        self.close_cmd_received = False
        obs = self._get_obs()
        info = self._get_info()
        self._success = False
        return obs, info
    
    def step(self, action):
        self.mujoco.apply_action(action)

        # render=False: the frames MuJoCo would produce here are never consumed -- the
        # observation images come from _render_frame() below (or from the visual backend).
        self.mujoco.step(render=False)
        if self.visual_sim is not None:
            self.visual_sim.step(self.mujoco)
        
        self.step_count += 1
        obs = self._get_obs()
        info = self._get_info()

        reward = self.task.compute_reward(info , mujoco_env=self.mujoco)
        terminated = self.task.check_success(info, mujoco_env=self.mujoco)
        
        truncated = False
        self._success = terminated
        return obs, reward, terminated, truncated, info
    
    def render(self):
        return self._render_frame()


    def _render_frame(self):
        visual_sim = self.visual_sim
        if visual_sim is None:
            return self.mujoco.render()

        # Isaac Sim / Genesis render the observations; MuJoCo stays the physics source and
        # is only rendered as well when the debug tiling actually consumes its frame.
        frame_visual = visual_sim.render()
        if not self.task.metadata.get("debug", False):
            return frame_visual

        frame_mujoco = self.mujoco.render()
        frame_tiled = {}
        for key, visual_img in frame_visual.items():
            mujoco_img = frame_mujoco[key]
            width = mujoco_img.shape[1]
            frame_tiled[key] = np.concatenate([
                visual_img[:,:width//2,:],mujoco_img[:,width//2:,:] 
            ], axis=1)
        return frame_tiled

    def close(self):
        super().close()