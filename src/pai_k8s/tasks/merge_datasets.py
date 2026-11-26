"""Merge LeRobot v2 datasets into one training dataset. Real, CPU only.

Inputs  every channel is a LeRobot v2 dataset (e.g. "real" and "synthetic"); channels are
        merged in name order. Episodes, frame indices and task indices are renumbered,
        videos copied, meta/stats.json recomputed.
Output  SM_MODEL_DIR: the merged dataset + metrics.json (episode counts by origin).
Hyperparameters: max_synthetic_ratio (optional cap, synthetic / real episodes).
"""
from __future__ import annotations

import json
import os

from pai_k8s import lerobot
from pai_k8s.tasks import env_dir, fail, hp


def main() -> None:
    out = env_dir("SM_MODEL_DIR", "/opt/ml/model")
    channels = json.loads(os.environ.get("SM_CHANNELS", "[]"))
    if not channels:
        fail("no input channels to merge")
    sources = [(c, lerobot.load(env_dir(f"SM_CHANNEL_{c.upper()}", f"/opt/ml/input/data/{c}"))) for c in channels]
    real = sum(1 for _, ds in sources for e in ds.episodes if not e.get("synthetic"))
    cap = hp("max_synthetic_ratio")
    max_synthetic = int(float(cap) * real) if cap else None

    writer = lerobot.Writer(out)
    counts = {"real": 0, "synthetic": 0}
    for channel, ds in sources:
        for episode in ds.episodes:
            kind = "synthetic" if episode.get("synthetic") else "real"
            if kind == "synthetic" and max_synthetic is not None and counts["synthetic"] >= max_synthetic:
                continue
            writer.add(ds, episode, extra={"source_channel": channel})
            counts[kind] += 1
    summary = writer.close()
    metrics = {**summary, "real_episodes": counts["real"], "synthetic_episodes": counts["synthetic"],
               "channels": channels}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"merged {summary['episodes']} episodes ({counts['real']} real, {counts['synthetic']} synthetic), "
          f"{summary['frames']} frames, {summary['tasks']} task(s)")


if __name__ == "__main__":
    main()
