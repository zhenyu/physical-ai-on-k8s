"""CPU stand-in for closed-loop simulation evaluation (Isaac Lab Arena).

Reads the checkpoint from channel "model", rolls out num_episodes deterministic
"episodes" and writes metrics.json in the schema the Arena evaluator emits:
success_rate, num_episodes, per_task[{task_id, task, episodes, success_rate}], plus the
digest of the checkpoint it actually evaluated.

Hyperparameter report_success_rate overrides the reported rate without changing the
episodes, to exercise the validator's sabotage check (like upstream plumb_eval_sabotage).
"""
from __future__ import annotations

import json
import random

from pai_k8s.digest import tree_digest
from pai_k8s.tasks import env_dir, fail, hp


def main() -> None:
    model = env_dir("SM_CHANNEL_MODEL", "/opt/ml/input/data/model")
    out = env_dir("SM_MODEL_DIR", "/opt/ml/model")
    weights = model / "checkpoint" / "weights.json"
    if not weights.exists():
        fail(f"no checkpoint at {weights}")
    task = hp("task_name")
    if not task:
        fail("task_name hyperparameter is required (the evaluated task must be explicit)")
    episodes = int(hp("num_episodes", "10"))
    if episodes < 1:
        fail("num_episodes must be >= 1")
    seed = int(hp("eval_seed", "100"))

    quality = json.loads(weights.read_text())["policy_quality"]
    results = []
    for i in range(episodes):
        success = random.Random(seed * 100_003 + i).random() < quality
        results.append({"index": i, "seed": seed + i, "success": success})
        print(f"episode {i}: {'success' if success else 'failure'}", flush=True)
    rate = sum(r["success"] for r in results) / episodes
    reported = float(hp("report_success_rate", str(rate)))

    out.mkdir(parents=True, exist_ok=True)
    (out / "episodes.json").write_text(json.dumps(results, indent=2))
    (out / "metrics.json").write_text(json.dumps({
        "success_rate": reported,
        "num_episodes": episodes,
        "task": task,
        "per_task": [{"task_id": 0, "task": task, "episodes": episodes, "success_rate": rate}],
        "checkpoint_digest": tree_digest(model),
        "eval_seed": seed,
    }, indent=2))
    print(f"success_rate={reported} over {episodes} episodes on {task}", flush=True)


if __name__ == "__main__":
    main()
