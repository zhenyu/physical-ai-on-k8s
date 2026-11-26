"""Plain data passed between the workflow, activities and executors.

Kept free of heavy imports: the Temporal workflow sandbox imports this module.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TaskSpec:
    """One unit of compute: a workload run with inputs, hyperparameters and an output location."""

    run_id: str
    step: str
    workload: str
    output_uri: str
    inputs: dict[str, str] = field(default_factory=dict)
    hyperparameters: dict[str, str] = field(default_factory=dict)
    profile: str = "cpu-mock"
    timeout_seconds: int = 3600


@dataclass
class TaskResult:
    run_id: str
    step: str
    backend: str
    handle: str
    exit_code: int
    output_uri: str
    model_uri: str
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class ServiceEndpoint:
    """A running service workload (e.g. a policy server) and where to reach it."""

    run_id: str
    step: str
    workload: str
    backend: str
    handle: str
    url: str
