"""Ingest raw teleoperation recordings into a LeRobot v2 dataset. Real, CPU only.

Input  channel "raw": Zarr v3 episode directories (episode_*), anywhere under the channel,
       or zip archives of them (e.g. ur3_episodes_001_027.zip from the upstream sample).
Output SM_MODEL_DIR: the LeRobot v2 dataset (meta/, data/, videos/) plus metrics.json.

The conversion itself is the upstream converter, unmodified (tasks/vendor/).
Hyperparameters: max_episodes (default all), camera (default wrist).
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from pai_k8s import lerobot
from pai_k8s.tasks import env_dir, fail, hp


def _extract(zip_path: Path, dest: Path, limit: int | None) -> None:
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        episodes = sorted({n.split("/")[i] for n in names for i, part in enumerate(n.split("/")[:-1])
                           if part.startswith("episode_")})
        keep = set(episodes[:limit] if limit else episodes)
        members = [n for n in names if any(f"/{e}/" in f"/{n}" for e in keep)]
        print(f"extracting {len(keep)} of {len(episodes)} episodes from {zip_path.name}", file=sys.stderr, flush=True)
        z.extractall(dest, members)


def _episode_dirs(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("episode_*") if p.is_dir() and (p / "zarr.json").exists())


def main() -> None:
    raw = env_dir("SM_CHANNEL_RAW", "/opt/ml/input/data/raw")
    out = env_dir("SM_MODEL_DIR", "/opt/ml/model")
    limit = int(hp("max_episodes", "0")) or None
    camera = hp("camera", "wrist")
    if not raw.exists():
        fail(f"no raw channel at {raw}")

    with tempfile.TemporaryDirectory() as tmp:
        for z in sorted(raw.rglob("*.zip")):
            _extract(z, Path(tmp), limit)
        found = _episode_dirs(raw) + _episode_dirs(Path(tmp))
        if not found:
            fail(f"no Zarr episodes (episode_*/zarr.json) under {raw}")
        found = found[:limit] if limit else found
        parents = {p.parent for p in found}
        if len(parents) != 1:
            fail(f"episodes must share one parent directory, found {sorted(map(str, parents))}")
        episodes_dir = parents.pop()
        cmd = [sys.executable, "-m", "pai_k8s.tasks.vendor.convert_zarr_to_lerobot",
               "--episodes-dir", str(episodes_dir), "--output-dir", str(out), "--camera", camera,
               "-e", *[p.name for p in found]]
        print("running upstream converter on", len(found), "episodes", flush=True)
        rc = subprocess.call(cmd)
        if rc != 0:
            fail(f"converter exited with {rc}", rc)

    ds = lerobot.load(out)
    # The upstream converter always writes total_tasks=1; correct it from tasks.jsonl.
    ds.info["total_tasks"] = len(ds.tasks)
    (out / "meta" / "info.json").write_text(json.dumps(ds.info, indent=2))
    metrics = {"episodes": len(ds.episodes), "frames": ds.info.get("total_frames"), "tasks": len(ds.tasks),
               "robot_type": ds.info.get("robot_type"), "source_episodes": [p.name for p in found]}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"dataset: {metrics['episodes']} episodes, {metrics['frames']} frames, {metrics['tasks']} task(s)")


if __name__ == "__main__":
    main()
