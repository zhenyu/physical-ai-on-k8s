"""LeRobot v2 dataset helpers: read a dataset, append episodes with renumbering, write meta.

Layout (as written by the upstream Zarr converter and read by GR00T):
    meta/info.json  meta/episodes.jsonl  meta/tasks.jsonl  meta/modality.json  meta/stats.json
    data/chunk-XXX/episode_NNNNNN.parquet
    videos/chunk-XXX/<video_key>/episode_NNNNNN.mp4
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Dataset:
    root: Path
    info: dict[str, Any]
    episodes: list[dict[str, Any]]
    tasks: dict[int, str]
    modality: dict[str, Any] | None

    @property
    def video_keys(self) -> list[str]:
        return [k for k, f in self.info.get("features", {}).items() if f.get("dtype") == "video"]

    def _chunk(self, episode_index: int) -> int:
        return episode_index // int(self.info.get("chunks_size", 1000))

    def parquet(self, episode_index: int) -> Path:
        rel = self.info["data_path"].format(episode_chunk=self._chunk(episode_index), episode_index=episode_index)
        return self.root / rel

    def video(self, episode_index: int, key: str) -> Path:
        rel = self.info["video_path"].format(episode_chunk=self._chunk(episode_index), video_key=key,
                                             episode_index=episode_index)
        return self.root / rel


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def is_dataset(root: Path) -> bool:
    return (Path(root) / "meta" / "info.json").exists()


def load(root: Path) -> Dataset:
    root = Path(root)
    meta = root / "meta"
    if not (meta / "info.json").exists():
        raise FileNotFoundError(f"not a LeRobot v2 dataset (no meta/info.json): {root}")
    modality = json.loads((meta / "modality.json").read_text()) if (meta / "modality.json").exists() else None
    return Dataset(
        root=root,
        info=json.loads((meta / "info.json").read_text()),
        episodes=_jsonl(meta / "episodes.jsonl"),
        tasks={t["task_index"]: t["task"] for t in _jsonl(meta / "tasks.jsonl")},
        modality=modality,
    )


@dataclass
class Writer:
    """Builds one dataset from episodes of others, renumbering episodes, frames and tasks."""

    root: Path
    info: dict[str, Any] | None = None
    modality: dict[str, Any] | None = None
    episodes: list[dict[str, Any]] = field(default_factory=list)
    task_index: dict[str, int] = field(default_factory=dict)
    frames: int = 0

    def _target(self) -> Dataset:
        return Dataset(self.root, self.info or {}, [], {}, None)

    def add(self, source: Dataset, episode: dict[str, Any], extra: dict[str, Any] | None = None) -> int:
        import pandas as pd

        if self.info is None:
            self.info = json.loads(json.dumps(source.info))
            self.modality = source.modality
        elif set(source.video_keys) != set(self._target().video_keys):
            raise ValueError(f"camera keys differ: {source.video_keys} vs {self._target().video_keys}")
        old = int(episode["episode_index"])
        new = len(self.episodes)
        remap = {}
        for idx, text in source.tasks.items():
            remap[idx] = self.task_index.setdefault(text, len(self.task_index))

        df = pd.read_parquet(source.parquet(old))
        df["episode_index"] = new
        df["index"] = range(self.frames, self.frames + len(df))
        if "task_index" in df.columns:
            df["task_index"] = df["task_index"].map(lambda t: remap.get(int(t), int(t)))
        dest = self._target().parquet(new)
        dest.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(dest, index=False)
        for key in source.video_keys:
            src = source.video(old, key)
            if src.exists():
                dst = self._target().video(new, key)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)

        self.frames += len(df)
        self.episodes.append({**{k: v for k, v in episode.items() if k != "episode_index"},
                              "episode_index": new, "length": len(df), **(extra or {})})
        return new

    def close(self) -> dict[str, Any]:
        if self.info is None:
            raise ValueError("no episodes added")
        meta = self.root / "meta"
        meta.mkdir(parents=True, exist_ok=True)
        n = len(self.episodes)
        chunks = (n - 1) // int(self.info.get("chunks_size", 1000)) + 1
        self.info.update({
            "total_episodes": n,
            "total_frames": self.frames,
            "total_tasks": len(self.task_index),
            "total_videos": n * len(self._target().video_keys),
            "total_chunks": chunks,
            "splits": {"train": f"0:{n}"},
        })
        (meta / "info.json").write_text(json.dumps(self.info, indent=2))
        (meta / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in self.episodes))
        (meta / "tasks.jsonl").write_text("".join(
            json.dumps({"task_index": i, "task": t}) + "\n"
            for t, i in sorted(self.task_index.items(), key=lambda kv: kv[1])))
        if self.modality is not None:
            (meta / "modality.json").write_text(json.dumps(self.modality, indent=2))
        from pai_k8s.tasks.vendor.convert_zarr_to_lerobot import write_stats

        write_stats(self.root)
        return {"episodes": n, "frames": self.frames, "tasks": len(self.task_index)}
