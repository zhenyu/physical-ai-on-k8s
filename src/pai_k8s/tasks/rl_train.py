"""CPU stand-in for Isaac Lab RL training: random-search policy optimisation on cart-pole.

It actually learns (reward rises from ~10-50 to 500 within a few dozen iterations), using
the same hyperparameter names as the Isaac Lab entrypoint so the GPU profile is a drop-in:
  task, num_envs (episodes per candidate evaluation), max_iterations, seed.
Output SM_MODEL_DIR: checkpoint/policy.json, training_metadata.json, metrics.json.
"""
from __future__ import annotations

import json
import random

from pai_k8s.tasks import cartpole, env_dir, fail, hp


def _score(weights: list[float], num_envs: int, seed: int) -> float:
    return sum(cartpole.episode(weights, seed + i) for i in range(num_envs)) / num_envs


def main() -> None:
    out = env_dir("SM_MODEL_DIR", "/opt/ml/model")
    task = hp("task", "CartPole-Balance-v0")
    num_envs = int(hp("num_envs", "16"))
    iterations = int(hp("max_iterations", "40"))
    seed = int(hp("seed", "0"))
    if num_envs < 1 or iterations < 1:
        fail("num_envs and max_iterations must be >= 1")
    print(f"cart-pole RL stand-in for task={task}: num_envs={num_envs} iterations={iterations}", flush=True)

    rng = random.Random(seed)
    best = [rng.uniform(-1, 1) for _ in range(4)]
    best_score = _score(best, num_envs, seed)
    curve = []
    for it in range(1, iterations + 1):
        # A few perturbations of the incumbent plus one fresh random policy, so the search
        # can leave the flat region where every nearby policy drops the pole at once.
        noise = 1.0 * (1 - it / (iterations + 1)) + 0.05
        candidates = [[w + rng.gauss(0, noise) for w in best] for _ in range(4)]
        candidates.append([rng.uniform(-1, 1) for _ in range(4)])
        for candidate in candidates:
            score = _score(candidate, num_envs, seed + 1000 * it)
            if score > best_score:
                best, best_score = candidate, score
        curve.append(round(best_score, 2))
        if it % max(1, iterations // 10) == 0:
            print(f"iter {it}/{iterations} mean_reward={best_score:.1f}", flush=True)

    ckpt = out / "checkpoint"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "policy.json").write_text(json.dumps({"type": "linear", "weights": best}))
    (out / "training_metadata.json").write_text(json.dumps(
        {"task": task, "num_envs": num_envs, "max_iterations": iterations, "seed": seed,
         "framework": "random-search (CPU stand-in for rsl_rl)"}, indent=2))
    (out / "metrics.json").write_text(json.dumps(
        {"mean_reward": best_score, "max_reward": cartpole.MAX_STEPS, "reward_curve": curve}))
    print(f"done: mean_reward={best_score:.1f}", flush=True)


if __name__ == "__main__":
    main()
