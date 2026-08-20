"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

Structural check of a generated LeRobot dataset.

Verifies that a datagen run produced a usable dataset rather than an empty or frozen one:
metadata and parquet data are present and consistent, every expected RGB stream has a
video, the videos decode at the expected resolution and frame count, and the frames
actually change over the episode (a renderer that stopped updating would otherwise pass
every other check).

    python scripts/check_lerobot_dataset.py data/datagen_nyx/<task-uid>
"""

from __future__ import annotations

import glob
import json
import os
from typing import Dict, List

import numpy as np
import typer
from typing_extensions import Annotated

# A stream is considered frozen when its first and last frames are essentially identical.
# Consecutive-frame motion is reported too but is a poor criterion on its own: a static
# wide-angle camera watching a slow motion legitimately changes very little per frame.
FROZEN_SPAN_THRESHOLD = 0.5


def _find_dataset_root(path: str) -> str:
    if os.path.exists(os.path.join(path, "meta", "info.json")):
        return path
    candidates = sorted(glob.glob(os.path.join(path, "**", "meta", "info.json"), recursive=True))
    if not candidates:
        raise typer.BadParameter(f"no LeRobot dataset (meta/info.json) found under {path}")
    return os.path.dirname(os.path.dirname(candidates[0]))


def _decode(video_path: str, max_frames: int) -> tuple[List[np.ndarray], int, tuple[int, int]]:
    """Decode a video with PyAV.

    LeRobot encodes AV1 by default, which the OpenCV wheels do not decode; PyAV (a LeRobot
    dependency) handles it via libdav1d.
    """
    import av

    frames: List[np.ndarray] = []
    total = 0
    resolution = (0, 0)
    with av.open(video_path) as container:
        stream = container.streams.video[0]
        resolution = (stream.codec_context.width, stream.codec_context.height)
        for frame in container.decode(video=0):
            total += 1
            if len(frames) < max_frames:
                frames.append(frame.to_ndarray(format="rgb24").astype(np.int16))
    return frames, total, resolution


def main(
    dataset_dir: Annotated[str, typer.Argument()],
    sample_frames: Annotated[int, typer.Option(help="frames decoded per stream for the motion check")] = 60,
) -> None:
    root = _find_dataset_root(dataset_dir)
    print(f"[check] dataset root: {root}")

    with open(os.path.join(root, "meta", "info.json")) as handle:
        info = json.load(handle)
    print(f"[check] episodes={info.get('total_episodes')} frames={info.get('total_frames')} "
          f"fps={info.get('fps')} robot_type={info.get('robot_type')}")

    features = info.get("features", {})
    video_keys = sorted(k for k, v in features.items() if v.get("dtype") == "video")
    state_keys = sorted(k for k, v in features.items() if v.get("dtype") not in ("video", "image"))
    print(f"[check] video features ({len(video_keys)}): {video_keys}")
    print(f"[check] state/action features ({len(state_keys)}): {state_keys}")

    failures: List[str] = []
    if not video_keys:
        failures.append("dataset declares no video streams")

    # --- parquet / state+action data ---
    parquets = sorted(glob.glob(os.path.join(root, "data", "**", "*.parquet"), recursive=True))
    print(f"[check] parquet files: {len(parquets)}")
    if not parquets:
        failures.append("no parquet data files")
    else:
        import pandas as pd

        table = pd.concat([pd.read_parquet(p) for p in parquets], ignore_index=True)
        print(f"[check] parquet rows={len(table)} columns={len(table.columns)}")
        for key in ("action", "observation.joint_qpos", "timestamp", "frame_index", "episode_index"):
            if key not in table.columns:
                failures.append(f"parquet is missing column '{key}'")
        if "action" in table.columns and len(table):
            actions = np.stack(table["action"].to_numpy())
            print(f"[check] action shape={actions.shape} "
                  f"finite={np.isfinite(actions).all()} varies={float(actions.std()):.4f}")
            if not np.isfinite(actions).all():
                failures.append("action column contains non-finite values")
        n_rows = len(table)

    # --- videos ---
    print(f"[check] {'stream':44s} {'frames':>7s} {'res':>11s} {'mean|Δframe|':>13s} {'|first-last|':>11s}")
    frame_counts: Dict[str, int] = {}
    for key in video_keys:
        # LeRobot lays videos out as videos/<chunk>/<feature key>/episode_XXXXXX.mp4
        matches = sorted(glob.glob(os.path.join(root, "videos", "**", key, "*.mp4"), recursive=True))
        if not matches:
            matches = sorted(glob.glob(os.path.join(root, "videos", "**", f"{key}*.mp4"), recursive=True))
        if not matches:
            failures.append(f"{key}: no video file")
            continue
        video_path = matches[0]
        if os.path.getsize(video_path) == 0:
            failures.append(f"{key}: empty video file")
            continue

        frames, total, resolution = _decode(video_path, sample_frames)
        frame_counts[key] = total
        expected = tuple(features[key]["shape"][:2][::-1])  # (w, h) from (h, w, c)
        if resolution != expected:
            failures.append(f"{key}: resolution {resolution} != expected {expected}")
        if total == 0:
            failures.append(f"{key}: video decodes to 0 frames")
            continue

        diffs = [float(np.abs(frames[i] - frames[i - 1]).mean()) for i in range(1, len(frames))]
        consecutive = float(np.mean(diffs)) if diffs else 0.0
        span = float(np.abs(frames[-1] - frames[0]).mean()) if len(frames) > 1 else 0.0
        print(f"[check] {key:44s} {total:7d} {str(resolution):>11s} {consecutive:13.3f} {span:11.3f}")
        if span < FROZEN_SPAN_THRESHOLD:
            failures.append(f"{key}: frames look frozen (|first - last| = {span:.3f})")

    if len(set(frame_counts.values())) > 1:
        failures.append(f"inconsistent frame counts across streams: {frame_counts}")
    if parquets and frame_counts and n_rows not in set(frame_counts.values()):
        failures.append(f"parquet rows ({n_rows}) do not match video frame count {set(frame_counts.values())}")

    if failures:
        print(f"[check] FAILED ({len(failures)}):")
        for line in failures:
            print("   -", line)
        raise typer.Exit(code=1)
    print("[check] OK - all streams present, correctly sized, consistent and moving")


if __name__ == "__main__":
    typer.run(main)
