"""The task contract: how any workload container gets its inputs and hands back outputs.

The layout deliberately matches the SageMaker-style conventions that the upstream
NVIDIA / AWS sample containers already read (SM_MODEL_DIR, SM_CHANNEL_<NAME>,
SM_HP_<NAME>, /opt/ml/...). Those images therefore run unchanged; only the thing
that fills /opt/ml/input and drains /opt/ml/model changes (the stage-in / stage-out
containers here instead of SageMaker or AWS Batch).

Layout inside a task container:

    /opt/ml/input/data/<channel>/            one directory per input channel
    /opt/ml/input/config/hyperparameters.json
    /opt/ml/model/                           primary output, uploaded to <output_uri>/model/
    /opt/ml/output/data/                     secondary output, uploaded to <output_uri>/output/

A workload that produces metrics writes them to <model dir>/metrics.json.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping

ML_ROOT = "/opt/ml"
STATUS_DIR = "/pai/status"
EXIT_CODE_FILE = "exit-code"
HYPERPARAMETERS_FILE = "hyperparameters.json"
METRICS_FILE = "metrics.json"

# Prefixes under a task's output_uri.
MODEL_PREFIX = "model"
OUTPUT_PREFIX = "output"


def layout(ml_root: str = ML_ROOT) -> dict[str, str]:
    """Directory layout rooted at ml_root (container default, or a local work dir)."""
    root = ml_root.rstrip("/\\")
    return {
        "input_data": f"{root}/input/data",
        "input_config": f"{root}/input/config",
        "model": f"{root}/model",
        "output_data": f"{root}/output/data",
    }


def channel_env(channel: str) -> str:
    return f"SM_CHANNEL_{channel.upper()}"


def task_env(
    channels: Iterable[str],
    hyperparameters: Mapping[str, str],
    ml_root: str = ML_ROOT,
) -> dict[str, str]:
    """Environment variables a task container receives."""
    paths = layout(ml_root)
    channels = sorted(channels)
    env = {
        "SM_MODEL_DIR": paths["model"],
        "SM_OUTPUT_DATA_DIR": paths["output_data"],
        "SM_INPUT_CONFIG_DIR": paths["input_config"],
        "SM_CHANNELS": json.dumps(channels),
        "SM_HPS": json.dumps(dict(hyperparameters), sort_keys=True),
    }
    for channel in channels:
        env[channel_env(channel)] = f"{paths['input_data']}/{channel}"
    for key, value in hyperparameters.items():
        env[f"SM_HP_{key.upper()}"] = str(value)
    return env
