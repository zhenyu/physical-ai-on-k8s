"""Task programs that run inside task containers, reading the contract in pai_k8s.contract.

mock_finetune / mock_simeval are CPU stand-ins for GR00T fine-tuning and Isaac Lab Arena
evaluation: same inputs, outputs and metrics schema, no GPU. validate is the real check.
"""
import json
import os
from pathlib import Path


def env_dir(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default))


def hp(name: str, default: str | None = None) -> str | None:
    """Hyperparameter lookup: SM_HP_<NAME> env first, then hyperparameters.json."""
    value = os.environ.get(f"SM_HP_{name.upper()}")
    if value is not None:
        return value
    config = env_dir("SM_INPUT_CONFIG_DIR", "/opt/ml/input/config") / "hyperparameters.json"
    if config.exists():
        data = json.loads(config.read_text())
        if name in data:
            return str(data[name])
    return default


def fail(message: str, code: int = 2) -> None:
    print(f"ERROR: {message}", flush=True)
    raise SystemExit(code)
