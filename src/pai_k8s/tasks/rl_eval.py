"""CPU stand-in for Isaac Lab policy evaluation (play): roll out the trained cart-pole policy.

An episode succeeds when the pole stays up for the full episode. Metrics use the same
schema as the Arena evaluator (success_rate, num_episodes, per_task, checkpoint_digest),
so the generic validate step checks RL evidence exactly like VLA evidence.
Input channel "model": the rl-train output.
"""
from __future__ import annotations

import json

from pai_k8s.digest import tree_digest
from pai_k8s.tasks import cartpole, env_dir, fail, hp


def main() -> None:
    model = env_dir("SM_CHANNEL_MODEL", "/opt/ml/input/data/model")
    out = env_dir("SM_MODEL_DIR", "/opt/ml/model")
    policy = model / "checkpoint" / "policy.json"
    if not policy.exists():
        fail(f"no policy at {policy}")
    weights = json.loads(policy.read_text())["weights"]
    task = hp("task_name") or hp("task", "CartPole-Balance-v0")
    n = int(hp("num_episodes", "20"))
    seed = int(hp("eval_seed", "100000"))

    results = []
    for i in range(n):
        reward = cartpole.episode(weights, seed + i)
        results.append({"index": i, "seed": seed + i, "reward": reward, "success": reward >= cartpole.MAX_STEPS})
    rate = sum(r["success"] for r in results) / n
    mean_reward = sum(r["reward"] for r in results) / n
    out.mkdir(parents=True, exist_ok=True)
    (out / "episodes.json").write_text(json.dumps(results, indent=2))
    (out / "metrics.json").write_text(json.dumps({
        "success_rate": rate, "num_episodes": n, "task": task, "mean_reward": mean_reward,
        "per_task": [{"task_id": 0, "task": task, "episodes": n, "success_rate": rate}],
        "checkpoint_digest": tree_digest(model), "eval_seed": seed}, indent=2))
    print(f"success_rate={rate:.2f} mean_reward={mean_reward:.1f} over {n} episodes", flush=True)


if __name__ == "__main__":
    main()
