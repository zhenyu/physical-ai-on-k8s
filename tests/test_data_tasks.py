"""Ingest (real converter), synthetic generation and merge on tiny Zarr episodes."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd

from pai_k8s import lerobot
from zarr_fixture import write_raw


def _run(module: str, env: dict[str, str]) -> None:
    subprocess.run([sys.executable, "-m", module], env={**os.environ, **env}, check=True,
                   capture_output=True, text=True)


def _ingest(tmp_path: Path, raw: Path, **hps) -> Path:
    out = tmp_path / "ingested"
    _run("pai_k8s.tasks.ingest_zarr", {"SM_CHANNEL_RAW": str(raw), "SM_MODEL_DIR": str(out),
                                       **{f"SM_HP_{k.upper()}": str(v) for k, v in hps.items()}})
    return out


def test_ingest_converts_zarr_episodes_to_lerobot(tmp_path):
    out = _ingest(tmp_path, write_raw(tmp_path / "raw", episodes=2))
    ds = lerobot.load(out)
    assert len(ds.episodes) == 2 and ds.info["total_tasks"] == 2 == len(ds.tasks)
    assert ds.info["total_frames"] == sum(e["length"] for e in ds.episodes) == 8
    assert ds.video(0, ds.video_keys[0]).exists() and (out / "meta" / "stats.json").exists()
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["episodes"] == 2 and metrics["robot_type"] == "ur3"


def test_ingest_reads_zips_and_honours_max_episodes(tmp_path):
    src = write_raw(tmp_path / "src", episodes=3)
    raw = tmp_path / "raw"
    raw.mkdir()
    with zipfile.ZipFile(raw / "episodes.zip", "w") as z:
        for f in (src / "episodes").rglob("*"):
            z.write(f, Path("episodes") / f.relative_to(src / "episodes"))
    ds = lerobot.load(_ingest(tmp_path, raw, max_episodes=2))
    assert len(ds.episodes) == 2


def test_generate_then_merge_renumbers_consistently(tmp_path):
    real = _ingest(tmp_path, write_raw(tmp_path / "raw", episodes=2))
    syn = tmp_path / "syn"
    _run("pai_k8s.tasks.mock_generate", {"SM_CHANNEL_SEED": str(real), "SM_MODEL_DIR": str(syn),
                                         "SM_HP_VARIANTS_PER_EPISODE": "2"})
    merged = tmp_path / "merged"
    _run("pai_k8s.tasks.merge_datasets", {"SM_CHANNELS": json.dumps(["real", "synthetic"]),
                                          "SM_CHANNEL_REAL": str(real), "SM_CHANNEL_SYNTHETIC": str(syn),
                                          "SM_MODEL_DIR": str(merged)})
    ds = lerobot.load(merged)
    assert [bool(e.get("synthetic")) for e in ds.episodes] == [False, False, True, True, True, True]
    assert ds.info["total_episodes"] == 6 and ds.info["total_tasks"] == 2
    frames = []
    for e in ds.episodes:
        df = pd.read_parquet(ds.parquet(e["episode_index"]))
        assert (df["episode_index"] == e["episode_index"]).all() and len(df) == e["length"]
        assert set(df["task_index"]) <= set(ds.tasks)
        assert ds.video(e["episode_index"], ds.video_keys[0]).exists()
        frames += list(df["index"])
    assert frames == list(range(len(frames)))  # global frame index stays contiguous
    m = json.loads((merged / "metrics.json").read_text())
    assert (m["real_episodes"], m["synthetic_episodes"]) == (2, 4)


def test_merge_caps_the_synthetic_ratio(tmp_path):
    real = _ingest(tmp_path, write_raw(tmp_path / "raw", episodes=2))
    syn = tmp_path / "syn"
    _run("pai_k8s.tasks.mock_generate", {"SM_CHANNEL_SEED": str(real), "SM_MODEL_DIR": str(syn),
                                         "SM_HP_VARIANTS_PER_EPISODE": "3"})
    merged = tmp_path / "merged"
    _run("pai_k8s.tasks.merge_datasets", {"SM_CHANNELS": json.dumps(["real", "synthetic"]),
                                          "SM_CHANNEL_REAL": str(real), "SM_CHANNEL_SYNTHETIC": str(syn),
                                          "SM_MODEL_DIR": str(merged), "SM_HP_MAX_SYNTHETIC_RATIO": "1"})
    m = json.loads((merged / "metrics.json").read_text())
    assert (m["real_episodes"], m["synthetic_episodes"]) == (2, 2)
