"""CPU stand-in for Cosmos world-model data generation (Cosmos Transfer: video-to-video).

Real Cosmos Transfer restyles each episode's camera video (lighting, materials, scene)
and keeps the robot trajectory. This stand-in does the dataset bookkeeping exactly as the
real step must (new episodes, synthetic provenance, a valid LeRobot v2 dataset) but copies
the videos unchanged instead of generating new ones.

Input  channel "seed": a LeRobot v2 dataset (the real demonstrations).
Output SM_MODEL_DIR: a LeRobot v2 dataset of synthetic episodes + metrics.json.
Hyperparameters: variants_per_episode (default 2), prompts (";"-separated scene prompts).
"""
from __future__ import annotations

import json

from pai_k8s import lerobot
from pai_k8s.tasks import env_dir, fail, hp

DEFAULT_PROMPTS = ("photorealistic warehouse, fluorescent lighting, scratched metal table;"
                   "outdoor loading dock, overcast daylight, wet concrete")


def main() -> None:
    seed_dir = env_dir("SM_CHANNEL_SEED", "/opt/ml/input/data/seed")
    out = env_dir("SM_MODEL_DIR", "/opt/ml/model")
    variants = int(hp("variants_per_episode", "2"))
    prompts = [p.strip() for p in hp("prompts", DEFAULT_PROMPTS).split(";") if p.strip()]
    if variants < 1:
        fail("variants_per_episode must be >= 1")
    seed = lerobot.load(seed_dir)
    writer = lerobot.Writer(out)
    for episode in seed.episodes:
        for v in range(variants):
            prompt = prompts[v % len(prompts)]
            writer.add(seed, episode, extra={
                "synthetic": True, "generator": "mock-cosmos-transfer",
                "source_episode": int(episode["episode_index"]), "prompt": prompt})
    summary = writer.close()
    metrics = {**summary, "synthetic_episodes": summary["episodes"], "seed_episodes": len(seed.episodes),
               "variants_per_episode": variants}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"generated {summary['episodes']} synthetic episodes from {len(seed.episodes)} seed episodes")


if __name__ == "__main__":
    main()
