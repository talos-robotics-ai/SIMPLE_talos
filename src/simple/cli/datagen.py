import typer
from typing_extensions import Annotated
import gymnasium as gym
from tqdm import tqdm
import simple.envs as _# import all envs
from simple.mp.curobo import CuRoboPlanner
from simple.agents.mp import MotionPlannerAgent
from simple.envs.lerobot import LerobotRecorder
import traceback
import sys
import os
os.environ["_TYPER_STANDARD_TRACEBACK"]="1"
import json
import shutil
from pathlib import Path
PRERESET_TASK_STATE = "" #"examples/demo_task_state_dict.json" # 

def main(
    env_id: Annotated[str, typer.Argument()] = "simple/FrankaTabletopGrasp-v0",
    scene_uid: Annotated[str, typer.Option()] = "hssd:scene1",
    target_object: str | None = None,
    sim_mode: Annotated[str, typer.Option()] = "mujoco_isaac",
    genesis_renderer: Annotated[str, typer.Option(help="Genesis renderer for --sim-mode=mujoco_genesis: 'raster' or 'nyx'")] = "raster",
    headless: Annotated[bool, typer.Option()] = False,
    webrtc: Annotated[bool, typer.Option()] = True,  # Enable WebRTC streaming
    max_episode_steps: Annotated[int, typer.Option(
        help="0 (default) lets each task's own episode budget apply; a positive value "
             "wraps the env in a Gymnasium TimeLimit of that many steps")] = 0,
    render_hz: Annotated[int, typer.Option()] = 30, # FIXME
    data_format: Annotated[str, typer.Option()] = "lerobot",
    save_dir: Annotated[str, typer.Option()] = "data/datagen",
    num_episodes: Annotated[int, typer.Option()] = 100,
    shard_size: Annotated[int, typer.Option()] = 100,
    dr_level: Annotated[int, typer.Option()] = 0,
    plan_batch_size: Annotated[int, typer.Option()] = 1,
    ignore_target_collision: Annotated[bool, typer.Option()] = False,
    debug: Annotated[bool, typer.Option()] = False,
    easy_motion_gen: Annotated[bool, typer.Option()] = False,
    physical_probe: Annotated[bool, typer.Option(
        help="Run the task's scratch-simulation physical grasp probe before the live "
             "episode. Use --no-physical-probe to skip it."
    )] = True,
    debug_camera: Annotated[bool, typer.Option(
        help="Enable the task's additional external debug camera. Disabled by default."
    )] = False,
    seed: Annotated[int, typer.Option(help="Base episode seed; attempt k uses seed + k")] = 0,
    max_attempts: Annotated[int, typer.Option(help="Finite retry budget; 0 means 5x num_episodes")] = 0,
):
    # create environment
    make_kwargs = dict(
        scene_uid=scene_uid,
        target_object=target_object,
        sim_mode=sim_mode,
        genesis_renderer=genesis_renderer,
        headless=headless,
        webrtc=webrtc,
        render_hz=render_hz,
        dr_level=dr_level,
        physical_probe=physical_probe,
        enable_debug_camera=debug_camera,
    )
    # gym.make intercepts `max_episode_steps` itself and wraps the env in a TimeLimit, so
    # passing a generic default here silently truncates any task whose nominal episode is
    # longer than it. Only forward it when the caller actually asked for one.
    if max_episode_steps > 0:
        make_kwargs["max_episode_steps"] = max_episode_steps
    if "Sonic" in env_id or "Teleop" in env_id:
        from gear_sonic.utils.mujoco_sim.configs import SimLoopConfig
        sonic_config = SimLoopConfig().load_wbc_yaml()
        sonic_config["ENV_NAME"] = "simple"
        make_kwargs["sonic_config"] = sonic_config
    env = gym.make(env_id, **make_kwargs)
    task = env.unwrapped.task  # type: ignore

    # create the data generation agent. A task may name its own agent -- some tasks are
    # driven by their own controller rather than by free-space motion planning -- and only
    # the default path needs a cuRobo planner built for it.
    render_hz = task.metadata["render_hz"]
    agent_cls = getattr(task, "agent_cls", None)
    if agent_cls is not None:
        module_name, _, class_name = str(agent_cls).partition(":")
        from importlib import import_module

        mp_agent = getattr(import_module(module_name), class_name)(
            task, env=env.unwrapped, debug=debug
        )
    else:
        planner = CuRoboPlanner(
            robot=task.robot,
            plan_dt=0.01,
            plan_batch_size = 1,
            easy_motion_gen = easy_motion_gen,
            ignore_target_collisions = ignore_target_collision,
        )
        mp_agent = MotionPlannerAgent(task, planner, debug=debug, plan_batch_size=plan_batch_size)

    # create data recorder wrapper, depending on data format
    # in this example we only support lerobot format
    if data_format == "lerobot":
        env = LerobotRecorder(env=env, agent=mp_agent, shard_size=shard_size, root_dir=save_dir, debug=debug) # +"."+env.unwrapped.task.uid
    else:
        raise NotImplementedError
    
    if os.path.exists(PRERESET_TASK_STATE):
        # load task state dict if exists
        state_dict = json.load(open(PRERESET_TASK_STATE, "r"))
    else:
        # randomly reset the episode
        state_dict = None
    
    observation = None
    info = None
    success_count = 0

    def execute_action_sequence(stage: str):
        nonlocal observation, info, success_count
        while True:
            try:
                action = mp_agent.get_action(observation, info)
                observation, reward, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    if terminated:
                        success_count += 1
                    return "episode_end"
            except StopIteration:
                if stage == "phase":
                    return "phase_done"
                print("Motion plan exhausted before episode end.")
                if isinstance(env, LerobotRecorder):
                    env.clear_episode_buffer()
                return "episode_end"
            except Exception as e:
                print(f"Error during action execution: {e}", file=sys.stderr)
                if isinstance(env, LerobotRecorder):
                    env.clear_episode_buffer()
                traceback.print_exc()
                if sys.gettrace() is not None:
                    raise
                return "episode_end"
    
    attempt = 0
    attempt_budget = max_attempts if max_attempts > 0 else 5 * num_episodes
    rejections: dict[str, int] = {}

    def record_rejection(info_dict) -> None:
        """Aggregate why an attempt was not accepted, so a low yield is visible."""
        reasons = []
        if isinstance(info_dict, dict):
            demo = info_dict.get("demo") or {}
            grasp = info_dict.get("grasp_quality") or {}
            reasons = list(demo.get("reasons") or []) or list(grasp.get("reasons") or [])
            if not reasons and info_dict.get("failure_reason"):
                reasons = [str(info_dict["failure_reason"])]
        for reason in reasons or ["unknown"]:
            # Collapse the numeric detail so the histogram stays readable.
            key = reason.split(":")[0].split("(")[0].strip()
            rejections[key] = rejections.get(key, 0) + 1

    while success_count < num_episodes and attempt < attempt_budget:
        state_dict = None
        episode_seed = seed + attempt
        attempt += 1
        print(f"[Datagen] attempt {attempt}/{attempt_budget} (seed {episode_seed}), "
              f"accepted {success_count}/{num_episodes}")
        observation, info = env.reset(seed=episode_seed, options={"state_dict": state_dict})
        
        phase = 1
        while True:
            try:
                state = mp_agent.synthesize()
                if state is False:
                    # env.env_cfgs.pop()
                    break
                if state == "phase_break":
                    print(f"[Datagen] Executing phase {phase} before continuing...")
                    result = execute_action_sequence("phase")
                    if result == "phase_done":
                        print(f"[Datagen] Phase {phase} completed, continuing to phase {phase + 1}...")
                        phase += 1
                        continue
                    else:
                        break
                else:
                    execute_action_sequence("final")
                    break
            except Exception as e:
                print(f"Error during episode execution: {e}", file=sys.stderr)
                traceback.print_exc()
                print("Motion planning failed during synthesis.")
                # raise e
                env.close()
                exit(1)

        mp_agent.reset()
        if not (isinstance(info, dict) and info.get("success") and (info.get("demo") or {}).get("valid")):
            record_rejection(info)
        """ # write the dict into a pickle file
        import pickle
        with open(f"control_{success_count}_debug_ctrl_err.pkl", "wb") as f:
            pickle.dump(task.robot._debug_ctrl_err, f) # type: ignore
            print("write out control error dict")
        break """


    accepted, rejected = success_count, attempt - success_count
    rate = (accepted / attempt) if attempt else 0.0
    print("\n[Datagen] ==== campaign summary ====")
    print(f"[Datagen] attempts        : {attempt}")
    print(f"[Datagen] accepted        : {accepted}")
    print(f"[Datagen] rejected        : {rejected}")
    print(f"[Datagen] acceptance rate : {rate * 100:.1f}%")
    if rejections:
        print("[Datagen] rejection reasons:")
        for reason, count in sorted(rejections.items(), key=lambda kv: -kv[1]):
            print(f"[Datagen]   {count:3d}x  {reason}")
    if accepted < num_episodes:
        print(f"[Datagen] WARNING: retry budget exhausted with {accepted}/{num_episodes} accepted")

    # close the environment and finalize data saving
    env.close()


def typer_main():
    typer.run(main)


if __name__ == "__main__":
    typer.run(main)
