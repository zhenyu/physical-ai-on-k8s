"""Executor interface: run one TaskSpec to completion somewhere and report the result."""
from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from pai_k8s import contract, storage
from pai_k8s.models import ServiceEndpoint, TaskResult, TaskSpec

Heartbeat = Callable[[str], None]


class TaskFailed(Exception):
    """The workload ran and failed (non-zero exit, timeout, unschedulable...). Not an infra glitch."""

    def __init__(self, message: str, exit_code: int | None = None, log_tail: str = ""):
        super().__init__(message)
        self.exit_code = exit_code
        self.log_tail = log_tail

    def __str__(self) -> str:
        text = super().__str__()
        if self.log_tail:
            text += "\n--- last log lines ---\n" + self.log_tail
        return text


class Executor(Protocol):
    name: str

    def run(self, spec: TaskSpec, heartbeat: Heartbeat) -> TaskResult:
        """Run to completion. Exceptions raised by heartbeat propagate (after local cleanup)."""
        ...

    def abort(self, spec: TaskSpec) -> None:
        """Release whatever the task holds (delete the Job). Idempotent."""
        ...

    def start_service(self, spec: TaskSpec, heartbeat: Heartbeat) -> ServiceEndpoint:
        """Start a `kind: service` workload with spec's inputs; return once it is healthy.
        Must adopt an already running service for the same (run, step)."""
        ...

    def stop_service(self, spec: TaskSpec) -> None:
        """Stop the service started for (run, step). Idempotent."""
        ...


class ServicesUnsupported(Exception):
    """The executor cannot run long-running services."""


def model_uri(spec: TaskSpec) -> str:
    return storage.join(spec.output_uri, contract.MODEL_PREFIX)


def collect_result(spec: TaskSpec, *, backend: str, handle: str, exit_code: int) -> TaskResult:
    """Build the result, reading <model>/metrics.json if the workload wrote one."""
    uri = model_uri(spec)
    metrics_uri = storage.join(uri, contract.METRICS_FILE)
    metrics = storage.read_json(metrics_uri) if storage.store_for(metrics_uri).exists(metrics_uri) else {}
    return TaskResult(
        run_id=spec.run_id,
        step=spec.step,
        backend=backend,
        handle=handle,
        exit_code=exit_code,
        output_uri=spec.output_uri,
        model_uri=uri,
        metrics=metrics,
    )
