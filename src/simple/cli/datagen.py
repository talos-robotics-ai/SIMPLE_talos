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
    genesis_logging_level: Annotated[str, typer.Option(
        help="Genesis terminal logging level. Datagen defaults to 'error' to suppress "
             "repeated render-mesh warnings; use 'warning' when diagnosing asset import."
    )] = "error",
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
        genesis_logging_level=genesis_logging_level,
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
    attempt_error = ""

    def concise_exception(exc: Exception) -> str:
        """Keep campaign failures useful without dumping multi-line solver output."""
        detail = " ".join(str(exc).split())
        message = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
        return message[:500] + ("..." if len(message) > 500 else "")

    def refresh_task_info() -> None:
        """Recover the controller's latest phase audit after an interrupted step."""
        nonlocal info
        controller = getattr(env.unwrapped, "controller", None)
        if controller is None or not hasattr(controller, "info"):
            return
        try:
            latest = controller.info()
        except Exception:
            return
        if isinstance(latest, dict):
            previous = info if isinstance(info, dict) else {}
            info = {**previous, **latest}

    def execute_action_sequence(stage: str):
        nonlocal observation, info, success_count, attempt_error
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
                attempt_error = f"planning/execution failed: {concise_exception(e)}"
                print(f"[Datagen] {attempt_error}", file=sys.stderr)
                if isinstance(env, LerobotRecorder):
                    env.clear_episode_buffer()
                refresh_task_info()
                if debug:
                    traceback.print_exc()
                if sys.gettrace() is not None:
                    raise
                return "episode_end"
    
    attempt = 0
    attempt_budget = max_attempts if max_attempts > 0 else 5 * num_episodes
    rejections: dict[str, int] = {}
    attempt_reports: list[dict] = []

    def record_rejection(info_dict) -> None:
        """Aggregate why an attempt was not accepted, so a low yield is visible."""
        reasons = []
        if isinstance(info_dict, dict):
            if info_dict.get("failure_reason"):
                reasons = [str(info_dict["failure_reason"])]
            else:
                demo = info_dict.get("demo") or {}
                grasp = info_dict.get("grasp_quality") or {}
                reasons = list(demo.get("reasons") or []) or list(
                    grasp.get("reasons") or []
                )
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
        attempt_error = ""
        observation, info = env.reset(seed=episode_seed, options={"state_dict": state_dict})

        # Snapshot DR immediately after reset. Failed attempts are deliberately not saved by
        # the recorder, so reading this later from episodes.jsonl would lose precisely the
        # realizations that are most useful when diagnosing poor campaign yield.
        attempt_task_state = task.state_dict()
        attempt_dr_level = (
            attempt_task_state.get("dr_level", dr_level)
            if isinstance(attempt_task_state, dict)
            else dr_level
        )
        attempt_dr_sample = (
            dict(attempt_task_state.get("dr_sample") or {})
            if isinstance(attempt_task_state, dict)
            else {}
        )
        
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
                attempt_error = f"planning failed: {concise_exception(e)}"
                print(f"[Datagen] {attempt_error}", file=sys.stderr)
                if isinstance(env, LerobotRecorder):
                    env.clear_episode_buffer()
                refresh_task_info()
                if debug:
                    traceback.print_exc()
                if sys.gettrace() is not None:
                    raise
                break

        mp_agent.reset()
        final_info = dict(info) if isinstance(info, dict) else {}
        if attempt_error:
            # An exception is an attempt failure even if the last completed simulator step
            # still carried stale success information from an earlier controller state.
            final_info["success"] = False
            final_info["failure_reason"] = attempt_error
            info = final_info
        # Gym task success is authoritative. Optional demonstration-quality diagnostics
        # must not reclassify a physically successful episode as a task failure.
        if not final_info.get("success"):
            record_rejection(final_info)
        peak = float(final_info.get("door_position_peak", 0.0))
        threshold = float(final_info.get("door_success_threshold", 0.0))
        succeeded = bool(final_info.get("success", False))
        phase_audit = {
            str(name): dict(result)
            for name, result in (final_info.get("phase_audit") or {}).items()
        }
        failure_detail = str(final_info.get("failure_reason") or "")
        # An exception or time limit can end the attempt without giving the controller a
        # chance to transition to FAILED. Convert its last RUNNING phase into the audit's
        # failure point for reporting only.
        if not succeeded:
            for phase_name, phase_result in phase_audit.items():
                if phase_result.get("status") == "RUNNING":
                    phase_result["status"] = "FAIL"
                    phase_result["detail"] = (
                        failure_detail or f"episode ended during {phase_name}"
                    )
                    if not failure_detail:
                        failure_detail = str(phase_result["detail"])
                    break
        if not failure_detail and threshold > 0.0 and peak < threshold:
            failure_detail = f"peak door {peak:.4f} m below {threshold:.4f} m"
        attempt_reports.append({
            "attempt": attempt,
            "seed": episode_seed,
            "success": succeeded,
            "terminal_phase": str(final_info.get("phase", "unknown")),
            "phase_audit": phase_audit,
            "failure_detail": failure_detail,
            "door_peak": peak,
            "door_threshold": threshold,
            "dr_level": attempt_dr_level,
            "dr_sample": attempt_dr_sample,
        })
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
    if attempt_reports:
        print("[Datagen] per-attempt phase audit:")
        for report_index, report in enumerate(attempt_reports):
            if report_index:
                print("-----------------------------------------------------------------------------------------------------------------------")
            outcome = "PASS" if report["success"] else "FAIL"
            print(
                f"[Datagen] attempt {report['attempt']} seed {report['seed']}: {outcome} "
                f"(terminal phase: {report['terminal_phase']})"
            )
            dr_sample = report.get("dr_sample") or {}
            if dr_sample:
                values = ", ".join(
                    f"{name}={float(value):.6f}"
                    if isinstance(value, (int, float)) and not isinstance(value, bool)
                    else f"{name}={value}"
                    for name, value in dr_sample.items()
                )
                print(
                    f"[Datagen]   {'DR REALIZATION':22s} "
                    f"level={report['dr_level']}, {values}"
                )
            else:
                print(
                    f"[Datagen]   {'DR REALIZATION':22s} "
                    f"level={report['dr_level']}, not reported by task"
                )
            for phase_name, phase_result in report["phase_audit"].items():
                status = str(phase_result.get("status", "NOT RUN"))
                detail = str(phase_result.get("detail") or "")
                suffix = f" -- {detail}" if detail else ""
                print(f"[Datagen]   {phase_name:22s} {status}{suffix}")
            result_detail = ""
            if report["success"]:
                result_detail = (
                    f"peak door {report['door_peak']:.4f} m >= "
                    f"{report['door_threshold']:.4f} m"
                )
            else:
                result_detail = report["failure_detail"] or "task did not succeed"
            print(f"[Datagen]   {'TASK RESULT':22s} {outcome} -- {result_detail}")
    if accepted < num_episodes:
        print(f"[Datagen] WARNING: retry budget exhausted with {accepted}/{num_episodes} accepted")

    # close the environment and finalize data saving
    env.close()


def typer_main():
    typer.run(main)


if __name__ == "__main__":
    typer.run(main)
