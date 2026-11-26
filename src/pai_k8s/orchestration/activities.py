"""Temporal activities. Synchronous: they run on the worker's thread pool.

Interruption policy for run_task (matters for multi-hour GPU jobs):
  - worker shutting down (redeploy, node drain): leave the Kubernetes Job running and fail
    this attempt as retryable; the next attempt, on another worker, adopts the same Job
    (job names are deterministic per run and step).
  - workflow cancelled: delete the Job so the GPUs are released.
"""
from __future__ import annotations

from temporalio import activity
from temporalio.exceptions import ApplicationError, CancelledError

from pai_k8s.executors.base import Executor, ServicesUnsupported, TaskFailed
from pai_k8s.models import ServiceEndpoint, TaskResult, TaskSpec
from pai_k8s.registry.base import ModelCandidate, ModelRegistry, RegisteredModel


class _WorkerShutdown(Exception):
    pass


class _Cancelled(Exception):
    pass


class PipelineActivities:
    def __init__(self, executor: Executor, registry: ModelRegistry):
        self.executor = executor
        self.registry = registry

    @activity.defn(name="run_task")
    def run_task(self, spec: TaskSpec) -> TaskResult:
        def heartbeat(message: str) -> None:
            activity.heartbeat(message)
            if activity.is_worker_shutdown():
                raise _WorkerShutdown()
            if activity.is_cancelled():
                raise _Cancelled()

        activity.logger.info("running %s (%s/%s) on %s", spec.step, spec.workload, spec.profile, self.executor.name)
        try:
            return self.executor.run(spec, heartbeat)
        except TaskFailed as e:
            raise ApplicationError(str(e), {"step": spec.step, "exit_code": e.exit_code},
                                   type="TaskFailed") from e
        except _WorkerShutdown:
            raise ApplicationError(f"{spec.step}: worker shutting down; the task keeps running and the "
                                   "next attempt adopts it", type="WorkerShutdown") from None
        except _Cancelled:
            self.executor.abort(spec)
            raise CancelledError(f"{spec.step}: cancelled; task resources released") from None
        except BaseException:
            # Thread-raised cancellation or an unexpected error: release resources unless the
            # worker is just going away.
            if not activity.is_worker_shutdown():
                self.executor.abort(spec)
            raise

    @activity.defn(name="start_service")
    def start_service(self, spec: TaskSpec) -> ServiceEndpoint:
        activity.logger.info("starting service %s (%s/%s) on %s", spec.step, spec.workload, spec.profile,
                             self.executor.name)
        try:
            return self.executor.start_service(spec, activity.heartbeat)
        except TaskFailed as e:
            raise ApplicationError(str(e), {"step": spec.step}, type="TaskFailed") from e
        except ServicesUnsupported as e:
            raise ApplicationError(str(e), type="Unsupported", non_retryable=True) from e
        except BaseException:
            if not activity.is_worker_shutdown():
                self.executor.stop_service(spec)
            raise

    @activity.defn(name="stop_service")
    def stop_service(self, spec: TaskSpec) -> None:
        self.executor.stop_service(spec)

    @activity.defn(name="register_model")
    def register_model(self, candidate: ModelCandidate) -> RegisteredModel:
        activity.logger.info("registering %s (%s) with %s", candidate.name, candidate.checkpoint_digest[:12],
                             self.registry.backend)
        return self.registry.register(candidate)
