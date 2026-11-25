"""Validate evaluation evidence before anything is gated or registered. CPU only.

Inputs:  channel "checkpoint" (the fine-tune output), channel "eval" (the evaluation output)
Output:  SM_MODEL_DIR/metrics.json (validated metrics) and receipt.json (every check)

Checks (a port of the essential ones in the upstream validate_entry.py):
  - metrics.json exists with success_rate in [0, 1] and an integer num_episodes >= min_episodes
  - the episode-weighted mean of per_task rates equals the reported success_rate
  - per-episode records, when present, agree with num_episodes and the rate
  - the evaluated checkpoint digest equals the digest of the checkpoint being validated
Any failed check exits non-zero; nothing downstream sees unvalidated numbers.
"""
from __future__ import annotations

import json
from pathlib import Path

from pai_k8s.digest import tree_digest
from pai_k8s.tasks import env_dir, hp

TOLERANCE = 1e-6


def check(evidence: Path, checkpoint: Path, min_episodes: int) -> tuple[list[dict], dict]:
    checks: list[dict] = []

    def record(name: str, ok: bool, detail: str = "") -> bool:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        return ok

    metrics_path = evidence / "metrics.json"
    if not record("metrics_present", metrics_path.exists(), str(metrics_path)):
        return checks, {}
    m = json.loads(metrics_path.read_text())
    rate, n = m.get("success_rate"), m.get("num_episodes")
    record("success_rate_range", isinstance(rate, (int, float)) and 0.0 <= rate <= 1.0, repr(rate))
    record("episode_count", type(n) is int and n >= min_episodes, f"num_episodes={n!r} min={min_episodes}")

    per_task = m.get("per_task") or []
    if record("per_task_present", bool(per_task), f"{len(per_task)} task(s)"):
        total = sum(t.get("episodes", 0) for t in per_task)
        weighted = sum(t.get("success_rate", 0.0) * t.get("episodes", 0) for t in per_task) / total if total else -1
        record("reported_equals_per_task", isinstance(rate, (int, float)) and abs(weighted - rate) <= TOLERANCE,
               f"per_task weighted={weighted:.6f} reported={rate}")
        record("per_task_episodes_sum", total == n, f"sum={total} num_episodes={n}")

    episodes_path = evidence / "episodes.json"
    if episodes_path.exists():
        eps = json.loads(episodes_path.read_text())
        observed = sum(bool(e.get("success")) for e in eps) / len(eps) if eps else -1
        record("episodes_match_count", len(eps) == n, f"records={len(eps)} num_episodes={n}")
        record("episodes_match_rate", isinstance(rate, (int, float)) and abs(observed - rate) <= TOLERANCE,
               f"observed={observed:.6f} reported={rate}")

    digest = tree_digest(checkpoint)
    record("evaluated_checkpoint_is_this_checkpoint", m.get("checkpoint_digest") == digest,
           f"evaluated={m.get('checkpoint_digest')} checkpoint={digest}")
    validated = {"success_rate": rate, "num_episodes": n, "task": m.get("task"), "checkpoint_digest": digest}
    return checks, validated


def main() -> None:
    evidence = env_dir("SM_CHANNEL_EVAL", "/opt/ml/input/data/eval")
    checkpoint = env_dir("SM_CHANNEL_CHECKPOINT", "/opt/ml/input/data/checkpoint")
    out = env_dir("SM_MODEL_DIR", "/opt/ml/model")
    min_episodes = int(hp("min_episodes", "1"))

    checks, validated = check(evidence, checkpoint, min_episodes)
    failed = [c for c in checks if not c["ok"]]
    out.mkdir(parents=True, exist_ok=True)
    (out / "receipt.json").write_text(json.dumps({"checks": checks, "passed": not failed}, indent=2))
    for c in checks:
        print(f"[{'PASS' if c['ok'] else 'FAIL'}] {c['check']}: {c['detail']}", flush=True)
    if failed:
        raise SystemExit(f"validation failed: {', '.join(c['check'] for c in failed)}")
    (out / "metrics.json").write_text(json.dumps({**validated, "validated": True}, indent=2))


if __name__ == "__main__":
    main()
