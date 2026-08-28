"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.
"""

from __future__ import annotations
from typing import TYPE_CHECKING
import os
import time

if TYPE_CHECKING:
    from simple.engines.isaacsim import IsaacSimSimulator
    from simple.engines.genesis import GenesisSimulator
    from simple.engines.mujoco import MujocoSimulator
    from simple.core.simulator import Simulator
    from simple.core.task import Task

import gymnasium as gym
from simple.tasks.registry import TaskRegistry

_ISAAC_LOADED = False
_SIMULATION_APP = None


def _preload_native_runtime() -> None:
    # Import torch/curobo before SimulationApp startup to avoid late native loads
    # that can trip glibc TLS assertions during SIMPLE eval.
    import torch  # noqa: F401
    from curobo.types.state import JointState  # noqa: F401

class BaseDualSim(gym.Env):
    """
    Base class for environments that pair MuJoCo physics with a visual backend.

    Supported ``sim_mode`` values:

    ``mujoco``
        MuJoCo only: physics and rendering.
    ``mujoco_isaac``
        MuJoCo physics, Isaac Sim rendering (state-synchronized every step).
    ``mujoco_genesis``
        MuJoCo physics, Genesis rendering (state-synchronized every step).
        Genesis never advances its own dynamics -- see
        :class:`simple.engines.genesis.GenesisSimulator`.

    In every mode MuJoCo remains the single physics authority; the visual backend
    (:attr:`visual_sim`) is overwritten from the MuJoCo state before rendering.
    """

    task: Task
    sim_mode: str
    
    mujoco: MujocoSimulator
    isaac: IsaacSimSimulator | None
    genesis: GenesisSimulator | None
    

    def __init__(
        self, 
        task: str | Task, 
        sim_mode="mujoco_isaac",  # =SIM_MODE.MUJOCO_ISAAC
        headless=True, 
        webrtc=False,
        *args, 
        **kwargs
    ) -> None:
        self.headless = headless
        self.webrtc = webrtc
        # Genesis-only knob; popped so it is never forwarded to the task constructor.
        genesis_renderer = kwargs.pop(
            "genesis_renderer", os.environ.get("SIMPLE_GENESIS_RENDERER", "raster")
        )
        genesis_logging_level = kwargs.pop(
            "genesis_logging_level", os.environ.get("SIMPLE_GENESIS_LOGGING_LEVEL", "warning")
        )
        if "isaac" in sim_mode:
            if not _ISAAC_LOADED:
                self._init_isaac(headless, webrtc)

        if isinstance(task, str):
            # FIXME dynamic import task
            self.task = TaskRegistry.make(task, *args, **kwargs)
        else:
            self.task = task

        self.sim_mode = sim_mode

        if "isaac" in self.sim_mode:
            from simple.engines.isaacsim import IsaacSimSimulator
            self.isaac = IsaacSimSimulator(self.task, headless=headless)
        else:
            self.isaac = None

        if "genesis" in self.sim_mode:
            assert self.isaac is None, (
                f"sim_mode '{self.sim_mode}' would run two rendering backends at once; "
                "use either mujoco_isaac or mujoco_genesis"
            )
            # Imported lazily: genesis is an optional dependency.
            from simple.engines.genesis import GenesisSimulator
            self.genesis = GenesisSimulator(
                self.task,
                headless=headless,
                renderer=genesis_renderer,
                logging_level=genesis_logging_level,
            )
        else:
            self.genesis = None
        
        from simple.engines import MujocoSimulator
        # The MuJoCo viewer is only useful when MuJoCo also owns the visuals.
        self.mujoco = MujocoSimulator(self.task, headless=self.visual_sim is not None or headless)
        self.task = TaskRegistry.make(task, *args, **kwargs) if isinstance(task, str) else task
        
        self.action_space = self.task.action_space
        self.observation_space = self.task.observation_space

    def _init_isaac(self, headless:bool, webrtc:bool = False):
        global _ISAAC_LOADED, _SIMULATION_APP
        assert not _ISAAC_LOADED, "Isaac already loaded"
        _preload_native_runtime()
        import isaacsim
        from omni.isaac.kit import SimulationApp # type: ignore
        from simple.engines.isaac_app import create_simulation_app

        # Step 1: Create SimulationApp
        _SIMULATION_APP = create_simulation_app(
            SimulationApp,
            headless=headless,
            anti_aliasing=0,
            hide_ui=False,
        )
        
        # Step 2: Enable WebRTC streaming if requested
        if webrtc:
            from omni.isaac.core.utils.extensions import enable_extension
            
            # Determine Isaac Sim version and setup accordingly
            try:
                from isaacsim import util  # This exists in Isaac Sim 4.5.0+
                # Isaac Sim 4.5.0+ behavior
                _SIMULATION_APP.set_setting('/app/window/drawMouse', True)
                enable_extension('omni.kit.livestream.webrtc')
            except ImportError:
                # Isaac Sim 4.2.0 behavior
                _SIMULATION_APP.set_setting('/app/window/drawMouse', True)
                _SIMULATION_APP.set_setting('/app/livestream/proto', 'ws')
                _SIMULATION_APP.set_setting('/app/livestream/websocket/framerate_limit', 60)
                _SIMULATION_APP.set_setting('/ngx/enabled', False)
                enable_extension('omni.services.streamclient.webrtc')
        _ISAAC_LOADED = True

    @property
    def simulation_app(self):
        return _SIMULATION_APP

    @property
    def visual_sim(self) -> "Simulator | None":
        """The rendering backend, if any (Isaac Sim or Genesis).

        Both expose the same ``update_layout() / step(mujoco_sim) / render()`` surface,
        so environments can drive either one without branching on ``sim_mode``.
        ``None`` means MuJoCo renders the observations itself.
        """
        return self.isaac if self.isaac is not None else self.genesis
    
    def spin(self, timeout=100): # spin isaac for a while, easy for debugging
        start = time.monotonic()
        while (
            "isaac" in self.sim_mode and
            not self.headless and 
            self.simulation_app.is_running() # type: ignore
        ):
            self.simulation_app.update() # type: ignore
            end = time.monotonic()
            if end - start > timeout:
                print(f"Spin timeout after {timeout} seconds.")
                break
    
    def close(self):
        # MuJoCo owns its own GL contexts; close it before tearing down the visual
        # backend so the two renderers do not free each other's EGL context.
        self.mujoco.close()
        if self.genesis is not None:
            self.genesis.close()
        if _ISAAC_LOADED:
            assert self.isaac is not None
            while (
                "isaac" in self.sim_mode and
                not self.headless and 
                self.simulation_app.is_running() # type: ignore
            ):
                self.isaac.update_visuals()
                self.simulation_app.update() # type: ignore
            print("Closing IsaacSim simulator...")
            _SIMULATION_APP.close()
        super().close()
