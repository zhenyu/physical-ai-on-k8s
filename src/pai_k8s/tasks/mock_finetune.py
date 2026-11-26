"""CPU stand-in for GR00T fine-tuning.

Reads a LeRobot v2 dataset from channel "training" (meta/info.json, and either
meta/episodes.jsonl + parquet episodes as written by ingest/merge, or the small
JSON-episode demo dataset),
"trains" for max_steps, and writes a checkpoint plus metrics to SM_MODEL_DIR, like the
real train_entrypoint.py does. Policy quality grows with steps and episodes so the
evaluation and the gate downstream have something real to decide on.
"""
from __future__ import annotations

import json
import math
import random
import time

from pai_k8s.tasks import env_dir, fail, hp


def main() -> None:
    data = env_dir("SM_CHANNEL_TRAINING", "/opt/ml/input/data/training")
    model_dir = env_dir("SM_MODEL_DIR", "/opt/ml/model")
    info_path = data / "meta" / "info.json"
    if not info_path.exists():
        fail(f"not a LeRobot v2 dataset: {info_path} missing")
    info = json.loads(info_path.read_text())
    episodes_meta = data / "meta" / "episodes.jsonl"
    if episodes_meta.exists():
        rows = [json.loads(x) for x in episodes_meta.read_text().splitlines() if x.strip()]
        real = sum(1 for r in rows if not r.get("synthetic"))
        synthetic = len(rows) - real
        if not list((data / "data").rglob("episode_*.parquet")):
            fail(f"no parquet episodes under {data / 'data'}")
    else:
        real, synthetic = len(list((data / "data").rglob("episode_*.json"))), 0
    if real + synthetic == 0:
        fail(f"no episodes under {data / 'data'}")
    # Synthetic demonstrations help, but less than real ones.
    effective = real + 0.5 * synthetic

    max_steps = int(hp("max_steps", "200"))
    lr = float(hp("learning_rate", "1e-4"))
    seed = int(hp("seed", "0"))
    step_sleep = float(hp("step_sleep_seconds", "0.01"))
    base_model = hp("base_model", "nvidia/GR00T-N1.6-3B")
    print(f"mock fine-tune: base={base_model} episodes={real} real + {synthetic} synthetic "
          f"steps={max_steps} lr={lr}", flush=True)

    rng = random.Random(seed)
    losses = []
    for step in range(1, max_steps + 1):
        loss = 1.4 * math.exp(-step / 150) + 0.2 + rng.uniform(-0.02, 0.02)
        losses.append(round(loss, 5))
        if step % max(1, max_steps // 10) == 0:
            print(f"step {step}/{max_steps} loss={loss:.4f}", flush=True)
        time.sleep(step_sleep)

    # More steps and more demonstrations -> a better policy, saturating.
    quality = 0.95 * (1 - math.exp(-max_steps / 300)) * (effective / (effective + 4))
    ckpt = model_dir / "checkpoint"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "config.json").write_text(json.dumps(
        {"base_model": base_model, "robot_type": info.get("robot_type", "unknown"),
         "embodiment_tag": hp("embodiment_tag", "new_embodiment")}, indent=2))
    (ckpt / "weights.json").write_text(json.dumps(
        {"policy_quality": round(quality, 6), "params": [round(rng.gauss(0, 1), 6) for _ in range(64)]}))
    (model_dir / "training_metadata.json").write_text(json.dumps(
        {"dataset_episodes": real + synthetic, "real_episodes": real, "synthetic_episodes": synthetic,
         "dataset_info": info, "max_steps": max_steps,
         "learning_rate": lr, "seed": seed}, indent=2))
    (model_dir / "metrics.json").write_text(json.dumps(
        {"final_loss": losses[-1], "steps": max_steps, "loss_curve": losses[:: max(1, max_steps // 50)]}))
    print(f"done: final_loss={losses[-1]} checkpoint={ckpt}", flush=True)


if __name__ == "__main__":
    main()
