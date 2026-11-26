"""Tiny Zarr v3 teleop episodes in the upstream recording schema, for tests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import zarr


def write_episode(root: Path, name: str, task: str, frames: int = 4, telemetry: int = 10,
                  size: tuple[int, int] = (8, 8), seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    path = Path(root) / name
    g = zarr.open_group(str(path), mode="w")
    g.attrs["task_name"] = task.replace(" ", "_")
    g.attrs["camera_hz"] = 5
    obs = g.create_group("observations")
    t = np.linspace(0.0, (frames - 1) / 5, telemetry)
    obs.create_array("timestamps", data=t)
    obs.create_array("joints", data=rng.normal(size=(telemetry, 6)))
    obs.create_array("gripper_position", data=rng.integers(0, 255, size=telemetry).astype("float64"))
    images = g.create_group("images")
    images.create_array("wrist", data=rng.integers(0, 255, size=(frames, *size, 3), dtype="uint8"))
    images.create_array("wrist_timestamps", data=np.linspace(0.0, (frames - 1) / 5, frames))
    (path / "commands.json").write_text(json.dumps([
        {"t": 0.0, "prog": "speedl([0.01, 0, 0, 0, 0, 0], 0.5, 0.2)"},
        {"t": 0.3, "prog": 'socket_set_var("POS", 200)'},
    ]))
    return path


def write_raw(root: Path, episodes: int = 2) -> Path:
    tasks = ["pick up the red block", "place the block on the target"]
    for i in range(episodes):
        write_episode(root / "episodes", f"episode_{i + 1:03d}_demo", tasks[i % len(tasks)], seed=i)
    return root
