"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

MuJoCo <-> Genesis synchronization check for ``--sim-mode=mujoco_genesis``.

Runs one episode of a SIMPLE task and, on every step, compares the MuJoCo state
(the physics authority) with the Genesis scene state (the rendering authority):

* robot link transforms  ``T_mujoco(link)`` vs ``T_genesis(link)``
* object poses
* articulated joint positions (when the task has an articulated object)

It also dumps side-by-side ``MuJoCo | Genesis`` frames so the two renders can be
compared visually, and exits non-zero when any error exceeds the tolerances.

Examples
--------
    MUJOCO_GL=egl python scripts/genesis_sync_check.py simple/G1WholebodyBendPickMP-v0 \
        --sim-mode=mujoco_genesis --steps=20 --save-dir=data/output/genesis_sync

    # the same episode rendered by Isaac Sim (no geometric diagnostics, frames only)
    python scripts/genesis_sync_check.py simple/G1WholebodyBendPickMP-v0 \
        --sim-mode=mujoco_isaac --steps=20 --save-dir=data/output/genesis_sync
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from typing import List

import gymnasium as gym
import numpy as np
import typer
from typing_extensions import Annotated

import simple.envs as _  # noqa: F401  # registers the environments

# Base / feet / hands / camera-parent links of the G1 (Phase 3 validation set).
DEFAULT_LINKS = [
    "pelvis",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
    "torso_link",
]


def _forward_reference(mujoco_sim):
    """MuJoCo's Cartesian state for the *current* qpos, on a private copy of the state.

    `mj_step` leaves the live `xpos`/`cam_xpos` describing the previous step, and the live
    data must not be mutated (that is exactly what the Genesis backend avoids), so the
    reference for these diagnostics is a full `mj_forward` on a copy.
    """
    import mujoco

    data = mujoco.MjData(mujoco_sim.mjModel)
    data.qpos[:] = mujoco_sim.mjData.qpos
    if mujoco_sim.mjModel.nmocap:
        data.mocap_pos[:] = mujoco_sim.mjData.mocap_pos
        data.mocap_quat[:] = mujoco_sim.mjData.mocap_quat
    mujoco.mj_forward(mujoco_sim.mjModel, data)
    return data


def _cuda_sync() -> None:
    """Make GPU work observable to the wall clock before stopping a timer."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:  # pragma: no cover - torch is a genesis dependency
        pass


def _profile(env, steps: int) -> None:
    """Time one representative step, split by stage.

    Genesis' rasterizer reads pixels back through OpenGL (which synchronizes on read), and
    the state writes go through CUDA kernels, so a CUDA sync is inserted before stopping the
    timers that bracket GPU work -- otherwise the state-application cost would silently
    migrate into the render timing.
    """
    import time

    unwrapped = env.unwrapped
    task, mujoco_sim, genesis = unwrapped.task, unwrapped.mujoco, unwrapped.genesis
    stages = {
        k: []
        for k in (
            "mujoco_step", "scratch_refresh", "snapshot", "apply_state",
            "render_first_camera", "render_other_cameras", "image_convert", "total",
        )
    }

    for _ in range(steps):
        action = task.robot.random_action()
        t_total = time.perf_counter()

        t = time.perf_counter()
        mujoco_sim.apply_action(action)
        mujoco_sim.step(render=False)
        stages["mujoco_step"].append(time.perf_counter() - t)

        render_state = genesis._get_render_state(mujoco_sim)
        t = time.perf_counter()
        render_state.refresh(mujoco_sim.mjData)
        stages["scratch_refresh"].append(time.perf_counter() - t)

        t = time.perf_counter()
        snapshot = genesis.snapshot(mujoco_sim)
        stages["snapshot"].append(time.perf_counter() - t)

        t = time.perf_counter()
        genesis.set_states(snapshot)
        _cuda_sync()
        stages["apply_state"].append(time.perf_counter() - t)

        frames = {}
        for index, (cam_name, camera) in enumerate(genesis.cameras.items()):
            t = time.perf_counter()
            rgb, _, _, _ = camera.render(rgb=True, force_render=(index == 0))
            _cuda_sync()
            elapsed = time.perf_counter() - t
            stages["render_first_camera" if index == 0 else "render_other_cameras"].append(elapsed)
            frames[cam_name] = rgb

        t = time.perf_counter()
        for cam_name, rgb in frames.items():
            frame = np.asarray(rgb)
            np.ascontiguousarray(frame[..., :3] if frame.shape[-1] != 3 else frame)
        stages["image_convert"].append(time.perf_counter() - t)

        stages["total"].append(time.perf_counter() - t_total)

    resolutions = sorted({tuple(camera.res) for camera in genesis.cameras.values()})
    print(f"[profile] {steps} steps, {len(genesis.cameras)} cameras, resolutions {resolutions}")
    print(f"[profile] {'stage':34s} {'mean':>8s} {'median':>8s} {'min':>8s}   (ms per step)")
    for name, samples in stages.items():
        if not samples:
            continue
        per_call = len(samples) // steps
        # Sum the calls belonging to one step, then summarize across steps: a median/min over
        # steps is far more informative than a mean on a machine sharing its GPU.
        per_step = np.array(samples, dtype=np.float64).reshape(steps, per_call).sum(axis=1) * 1e3
        label = f"{name} (x{per_call})" if per_call > 1 else name
        print(
            f"[profile] {label:34s} {per_step.mean():8.2f} {np.median(per_step):8.2f} "
            f"{per_step.min():8.2f}"
        )


def _save_frames(save_dir: str, step: int, mujoco_frames, genesis_frames) -> None:
    """Write ``MuJoCo | Genesis`` tiles (or MuJoCo only when there is no visual backend)."""
    from PIL import Image

    os.makedirs(save_dir, exist_ok=True)
    for cam_name, mujoco_img in mujoco_frames.items():
        tile = mujoco_img
        if genesis_frames is not None:
            genesis_img = genesis_frames.get(cam_name)
            if genesis_img is not None and genesis_img.shape == mujoco_img.shape:
                tile = np.concatenate([mujoco_img, genesis_img], axis=1)
        Image.fromarray(tile).save(os.path.join(save_dir, f"{cam_name}_{step:04d}.png"))


def _depth_report(mujoco_sim, genesis, cam_name: str) -> str:
    """Camera validation: compare the MuJoCo and Genesis depth buffers of one camera.

    A mismatched camera convention (flipped image, wrong FoV, wrong principal point)
    shows up here as a row/column shift or a large depth error, which the state-level
    diagnostics above cannot see.
    """
    # Render MuJoCo from the same instant Genesis was synced to (the live MjData still
    # holds the previous step's Cartesian state), so the comparison isolates the camera
    # model rather than a one-step lag.
    reference = _forward_reference(mujoco_sim)
    renderer = mujoco_sim.renderers[cam_name]
    renderer.enable_depth_rendering()
    try:
        renderer.update_scene(reference, scene_option=mujoco_sim.render_option, camera=cam_name)
        mj_depth = np.asarray(renderer.render(), dtype=np.float64)
    finally:
        renderer.disable_depth_rendering()

    _, gs_depth, _, _ = genesis.cameras[cam_name].render(rgb=False, depth=True, force_render=True)
    gs_depth = np.asarray(gs_depth, dtype=np.float64)

    far = float(genesis.cameras[cam_name].far)
    valid = np.isfinite(mj_depth) & np.isfinite(gs_depth)
    valid &= (mj_depth > 0.1) & (mj_depth < 0.9 * far) & (gs_depth > 0.1) & (gs_depth < 0.9 * far)
    diff = np.abs(mj_depth - gs_depth)[valid]

    def _best_shift(profile_a, profile_b, span: int = 8):
        # A flat profile (e.g. every pixel inside the far plane) carries no alignment
        # information: report it instead of returning an arbitrary tie-break.
        if profile_a.std() < 1e-9 or profile_b.std() < 1e-9:
            return "n/a"
        errors = [(float(np.abs(profile_a - np.roll(profile_b, s)).sum()), s) for s in range(-span, span + 1)]
        return min(errors)[1]

    near_mj, near_gs = mj_depth < 0.9 * far, gs_depth < 0.9 * far
    row_shift = _best_shift(near_mj.sum(axis=1).astype(float), near_gs.sum(axis=1).astype(float))
    col_shift = _best_shift(near_mj.sum(axis=0).astype(float), near_gs.sum(axis=0).astype(float))
    return (
        f"[sync-check] depth '{cam_name}': valid={int(valid.sum())}/{mj_depth.size} "
        f"median={np.median(diff):.5f} m p95={np.percentile(diff, 95):.5f} m "
        f"row_shift={row_shift} col_shift={col_shift}"
    )


def main(
    env_id: Annotated[str, typer.Argument()] = "simple/G1WholebodyBendPickMP-v0",
    sim_mode: Annotated[str, typer.Option()] = "mujoco_genesis",
    steps: Annotated[int, typer.Option()] = 10,
    seed: Annotated[int, typer.Option()] = 0,
    render_hz: Annotated[int, typer.Option()] = 50,
    dr_level: Annotated[int, typer.Option()] = 0,
    save_dir: Annotated[str, typer.Option()] = "data/output/genesis_sync",
    save_every: Annotated[int, typer.Option()] = 5,
    position_tol: Annotated[float, typer.Option()] = 1e-4,
    rotation_tol_deg: Annotated[float, typer.Option()] = 0.05,
    genesis_renderer: Annotated[str, typer.Option()] = "raster",
    check_depth: Annotated[bool, typer.Option()] = True,
    profile_steps: Annotated[int, typer.Option()] = 0,
) -> None:
    env = gym.make(
        env_id,
        sim_mode=sim_mode,
        headless=True,
        render_hz=render_hz,
        dr_level=dr_level,
        genesis_renderer=genesis_renderer,
    )
    unwrapped = env.unwrapped
    task = unwrapped.task  # type: ignore[attr-defined]

    print(f"[sync-check] env={env_id} sim_mode={sim_mode} robot={task.robot.uid}")
    obs, info = env.reset(seed=seed)

    genesis = getattr(unwrapped, "genesis", None)
    mujoco_sim = unwrapped.mujoco  # type: ignore[attr-defined]

    link_names: List[str] = []
    if genesis is not None:
        genesis_links = [link.name for link in genesis.robot.links]
        # The default set is the G1 validation set; fall back to every link the two
        # engines share so the check is meaningful for any robot.
        link_names = [name for name in DEFAULT_LINKS if name in genesis_links] or genesis_links
        print(f"[sync-check] comparing {len(link_names)} robot link transform(s)")

    for cam_name, frame in obs.items():
        if isinstance(frame, np.ndarray) and frame.ndim == 3:
            print(f"[sync-check] observation '{cam_name}': shape={frame.shape} dtype={frame.dtype}")

    if genesis is None:
        print(
            f"[sync-check] sim_mode='{sim_mode}' has no Genesis backend: "
            "rendering the episode without geometric diagnostics."
        )

    worst_pos, worst_rot, worst_obj = 0.0, 0.0, 0.0
    failures: List[str] = []

    for step in range(steps):
        action = task.robot.random_action()
        obs, reward, terminated, truncated, info = env.step(action)

        if genesis is not None:
            genesis.assert_no_physics_advanced()

            for entry in genesis.compare_link_transforms(mujoco_sim, link_names):
                worst_pos = max(worst_pos, entry["pos_error"])
                worst_rot = max(worst_rot, entry["rot_error_deg"])
                if entry["pos_error"] > position_tol or entry["rot_error_deg"] > rotation_tol_deg:
                    failures.append(
                        f"step {step} link {entry['link']}: "
                        f"dp={entry['pos_error']:.6f} m dR={entry['rot_error_deg']:.4f} deg"
                    )

            genesis_state = genesis.get_states()
            reference = _forward_reference(mujoco_sim)
            object_bodies = genesis.object_body_names(mujoco_sim)
            for actor_id, body in genesis_state["objects"].items():
                mj_body = reference.body(object_bodies[actor_id])
                err = float(np.linalg.norm(np.asarray(mj_body.xpos) - np.asarray(body.pos)))
                worst_obj = max(worst_obj, err)
                if err > position_tol:
                    failures.append(f"step {step} object {actor_id}: dp={err:.6f} m")

            for joint, value in genesis_state.get("articulated_joints", {}).items():
                mj_value = float(reference.joint(joint).qpos[0])
                wrapped = (mj_value + np.pi) % (2 * np.pi) - np.pi
                if abs(wrapped - value) > 1e-3:
                    failures.append(
                        f"step {step} articulated joint {joint}: mujoco={wrapped:.6f} genesis={value:.6f}"
                    )

        if save_every and step % save_every == 0:
            _save_frames(save_dir, step, mujoco_sim.render(), None if genesis is None else genesis.render())

        if terminated or truncated:
            print(f"[sync-check] episode ended at step {step} (terminated={terminated})")
            break

    if genesis is not None and profile_steps:
        _profile(env, profile_steps)

    if genesis is not None and check_depth:
        for cam_name in genesis.cameras:
            print(_depth_report(mujoco_sim, genesis, cam_name))

    if genesis is not None:
        print(
            f"[sync-check] worst link position error : {worst_pos:.6e} m (tol {position_tol})\n"
            f"[sync-check] worst link rotation error : {worst_rot:.6e} deg (tol {rotation_tol_deg})\n"
            f"[sync-check] worst object position err : {worst_obj:.6e} m (tol {position_tol})"
        )

    env.close()

    if failures:
        print(f"[sync-check] FAILED with {len(failures)} violation(s):")
        for line in failures[:20]:
            print("   ", line)
        raise typer.Exit(code=1)

    print(f"[sync-check] OK -- frames written to {save_dir}")


if __name__ == "__main__":
    typer.run(main)
