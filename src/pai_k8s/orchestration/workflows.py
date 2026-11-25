"""Temporal workflow: FineTune -> SimEval -> Validate -> SuccessGate -> Register.

The same graph as the upstream SageMaker pipeline, with Temporal providing durability,
retries, timeouts and visibility instead. Workflow code is deterministic: all I/O happens
in activities (pai_k8s.orchestration.activities).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

from temporalio import workflow
from temporalio.workflow import ActivityCancellationType
from temporalio.common import RetryPolicy

with workflow.unsafe.imports_passed_through():
    from pai_k8s.models import TaskResult, TaskSpec
    from pai_k8s.registry.base import ModelCandidate, RegisteredModel

TASK_QUEUE = "pai-pipeline"


@dataclass
class TrainEvalRequest:
    model_name: str
    dataset_uri: str
    artifact_root: str
    profile: str = "cpu-mock"
    finetune_workload: str = "finetune"
    finetune_hyperparameters: dict[str, str] = field(default_factory=dict)
    eval_hyperparameters: dict[str, str] = field(default_factory=dict)
    validate_hyperparameters: dict[str, str] = field(default_factory=dict)
    success_threshold: float = 0.5
    # Skip FineTune and evaluate this checkpoint (a .../model URI) instead.
    existing_checkpoint_uri: str | None = None
    step_timeout_seconds: int = 4 * 3600
    register: bool = True


@dataclass
class TrainEvalResult:
    run_id: str
    checkpoint_uri: str
    eval_uri: str
    validation_uri: str
    success_rate: float
    threshold: float
    gate_passed: bool
    registered: RegisteredModel | None = None
    steps: list[TaskResult] = field(default_factory=list)


@workflow.defn
class TrainEvalWorkflow:
    def __init__(self) -> None:
        self._progress: dict[str, str] = {}

    @workflow.query
    def progress(self) -> dict[str, str]:
        return dict(self._progress)

    async def _task(self, req: TrainEvalRequest, step: str, workload: str,
                    inputs: dict[str, str], hps: dict[str, str]) -> TaskResult:
        run_id = workflow.info().workflow_id
        spec = TaskSpec(
            run_id=run_id,
            step=step,
            workload=workload,
            output_uri=f"{req.artifact_root.rstrip('/')}/runs/{run_id}/{step}",
            inputs=inputs,
            hyperparameters=hps,
            profile=req.profile,
            timeout_seconds=req.step_timeout_seconds,
        )
        self._progress[step] = "running"
        try:
            result = await workflow.execute_activity(
                "run_task",
                spec,
                result_type=TaskResult,
                # Pending time (image pull, scheduling) plus the task's own deadline.
                start_to_close_timeout=timedelta(seconds=req.step_timeout_seconds + 1800),
                heartbeat_timeout=timedelta(minutes=2),
                # On cancel, the run only ends once the task's resources are released.
                cancellation_type=ActivityCancellationType.WAIT_CANCELLATION_COMPLETED,
                retry_policy=RetryPolicy(
                    maximum_attempts=3,
                    initial_interval=timedelta(seconds=10),
                    # A workload that ran and failed is not retried blindly.
                    non_retryable_error_types=["TaskFailed"],
                ),
            )
        except Exception:
            self._progress[step] = "failed"
            raise
        self._progress[step] = "succeeded"
        return result

    @workflow.run
    async def run(self, req: TrainEvalRequest) -> TrainEvalResult:
        steps: list[TaskResult] = []
        if req.existing_checkpoint_uri:
            checkpoint_uri = req.existing_checkpoint_uri
            self._progress["finetune"] = "skipped"
        else:
            ft = await self._task(req, "finetune", req.finetune_workload,
                                  {"training": req.dataset_uri}, req.finetune_hyperparameters)
            steps.append(ft)
            checkpoint_uri = ft.model_uri

        ev = await self._task(req, "simeval", "simeval", {"model": checkpoint_uri}, req.eval_hyperparameters)
        steps.append(ev)
        va = await self._task(req, "validate", "validate",
                              {"checkpoint": checkpoint_uri, "eval": ev.model_uri}, req.validate_hyperparameters)
        steps.append(va)

        rate = float(va.metrics["success_rate"])
        passed = rate >= req.success_threshold
        self._progress["gate"] = "passed" if passed else "rejected"
        result = TrainEvalResult(
            run_id=workflow.info().workflow_id,
            checkpoint_uri=checkpoint_uri,
            eval_uri=ev.model_uri,
            validation_uri=va.model_uri,
            success_rate=rate,
            threshold=req.success_threshold,
            gate_passed=passed,
            steps=steps,
        )
        if passed and req.register:
            self._progress["register"] = "running"
            candidate = ModelCandidate(
                name=req.model_name,
                checkpoint_uri=checkpoint_uri,
                checkpoint_digest=va.metrics["checkpoint_digest"],
                metrics={"success_rate": rate, "num_episodes": va.metrics.get("num_episodes")},
                evidence={"eval": ev.model_uri, "validation": va.model_uri},
                metadata={"run_id": result.run_id, "profile": req.profile, "dataset": req.dataset_uri,
                          "task": str(va.metrics.get("task"))},
            )
            result.registered = await workflow.execute_activity(
                "register_model",
                candidate,
                result_type=RegisteredModel,
                start_to_close_timeout=timedelta(minutes=10),
                retry_policy=RetryPolicy(maximum_attempts=5),
            )
            self._progress["register"] = "succeeded"
        return result
