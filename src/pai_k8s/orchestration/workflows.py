"""Temporal workflows.

TrainEvalWorkflow   FineTune -> [PolicyServer] -> SimEval -> Validate -> SuccessGate -> Register
                    The upstream SageMaker pipeline. The same graph trains RL policies
                    (finetune_workload=rl-train, eval_workload=rl-eval, no dataset).
FlywheelWorkflow    Ingest -> Generate -> Merge -> TrainEvalWorkflow (child)
                    Real demonstrations in, synthetic data added, model trained and gated.

Workflow code is deterministic: all I/O happens in activities (orchestration.activities).
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.workflow import ActivityCancellationType

with workflow.unsafe.imports_passed_through():
    from pai_k8s.models import ServiceEndpoint, TaskResult, TaskSpec
    from pai_k8s.registry.base import ModelCandidate, RegisteredModel

TASK_QUEUE = "pai-pipeline"
TASK_RETRY = RetryPolicy(maximum_attempts=3, initial_interval=timedelta(seconds=10),
                         # A workload that ran and failed is not retried blindly.
                         non_retryable_error_types=["TaskFailed", "Unsupported"])


@dataclass
class TrainEvalRequest:
    model_name: str
    dataset_uri: str  # "" when training needs no dataset (RL in simulation)
    artifact_root: str
    profile: str = "cpu-mock"
    finetune_workload: str = "finetune"
    eval_workload: str = "simeval"
    finetune_hyperparameters: dict[str, str] = field(default_factory=dict)
    eval_hyperparameters: dict[str, str] = field(default_factory=dict)
    validate_hyperparameters: dict[str, str] = field(default_factory=dict)
    success_threshold: float = 0.5
    # Skip FineTune and evaluate this checkpoint (a .../model URI) instead.
    existing_checkpoint_uri: str | None = None
    # Serve the checkpoint with a policy server during evaluation; the evaluator gets
    # its URL as hyperparameter policy_server_url.
    serve_policy: bool = False
    policy_server_workload: str = "policy-server"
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
    policy_server: ServiceEndpoint | None = None
    steps: list[TaskResult] = field(default_factory=list)


@dataclass
class FlywheelRequest:
    raw_uri: str  # raw teleop recordings (Zarr episode dirs or zips)
    train: TrainEvalRequest  # dataset_uri is filled in with the merged dataset
    ingest_hyperparameters: dict[str, str] = field(default_factory=dict)
    # Synthetic variants per real episode; 0 skips generation.
    synthetic_variants: int = 2
    generate_hyperparameters: dict[str, str] = field(default_factory=dict)
    merge_hyperparameters: dict[str, str] = field(default_factory=dict)


@dataclass
class FlywheelResult:
    run_id: str
    dataset_uri: str
    dataset: dict
    data_steps: list[TaskResult]
    train_eval: TrainEvalResult


class _Steps:
    """Shared step helpers: run a task, start/stop a service, report progress."""

    def __init__(self) -> None:
        self._progress: dict[str, str] = {}

    @workflow.query
    def progress(self) -> dict[str, str]:
        return dict(self._progress)

    @staticmethod
    def _spec(root: str, step: str, workload: str, profile: str, inputs: dict[str, str],
              hps: dict[str, str], timeout: int) -> TaskSpec:
        run_id = workflow.info().workflow_id
        return TaskSpec(run_id=run_id, step=step, workload=workload,
                        output_uri=f"{root.rstrip('/')}/runs/{run_id}/{step}", inputs=inputs,
                        hyperparameters=hps, profile=profile, timeout_seconds=timeout)

    async def _task(self, spec: TaskSpec) -> TaskResult:
        self._progress[spec.step] = "running"
        try:
            result = await workflow.execute_activity(
                "run_task", spec, result_type=TaskResult,
                # Pending time (image pull, scheduling) plus the task's own deadline.
                start_to_close_timeout=timedelta(seconds=spec.timeout_seconds + 1800),
                heartbeat_timeout=timedelta(minutes=2),
                # On cancel, the run only ends once the task's resources are released.
                cancellation_type=ActivityCancellationType.WAIT_CANCELLATION_COMPLETED,
                retry_policy=TASK_RETRY,
            )
        except Exception:
            self._progress[spec.step] = "failed"
            raise
        self._progress[spec.step] = "succeeded"
        return result

    async def _start_service(self, spec: TaskSpec) -> ServiceEndpoint:
        self._progress[spec.step] = "starting"
        endpoint = await workflow.execute_activity(
            "start_service", spec, result_type=ServiceEndpoint,
            start_to_close_timeout=timedelta(seconds=spec.timeout_seconds + 1800),
            heartbeat_timeout=timedelta(minutes=2), retry_policy=TASK_RETRY,
            cancellation_type=ActivityCancellationType.WAIT_CANCELLATION_COMPLETED,
        )
        self._progress[spec.step] = "serving"
        return endpoint

    async def _stop_service(self, spec: TaskSpec) -> None:
        # Shielded: runs even when the workflow is being cancelled, so nothing keeps a GPU.
        await asyncio.shield(asyncio.ensure_future(workflow.execute_activity(
            "stop_service", spec, start_to_close_timeout=timedelta(minutes=10),
            retry_policy=RetryPolicy(maximum_attempts=10))))
        self._progress[spec.step] = "stopped"


@workflow.defn
class TrainEvalWorkflow(_Steps):
    @workflow.run
    async def run(self, req: TrainEvalRequest) -> TrainEvalResult:
        t = req.step_timeout_seconds

        def spec(step, workload, inputs, hps, profile=req.profile):
            return self._spec(req.artifact_root, step, workload, profile, inputs, hps, t)

        steps: list[TaskResult] = []
        if req.existing_checkpoint_uri:
            checkpoint_uri = req.existing_checkpoint_uri
            self._progress["finetune"] = "skipped"
        else:
            inputs = {"training": req.dataset_uri} if req.dataset_uri else {}
            ft = await self._task(spec("finetune", req.finetune_workload, inputs, req.finetune_hyperparameters))
            steps.append(ft)
            checkpoint_uri = ft.model_uri

        eval_hps = dict(req.eval_hyperparameters)
        endpoint = None
        server = spec("policy-server", req.policy_server_workload, {"model": checkpoint_uri}, {})
        if req.serve_policy:
            endpoint = await self._start_service(server)
            eval_hps["policy_server_url"] = endpoint.url
        try:
            ev = await self._task(spec("simeval", req.eval_workload, {"model": checkpoint_uri}, eval_hps))
        finally:
            if endpoint is not None:
                await self._stop_service(server)
        steps.append(ev)
        va = await self._task(spec("validate", "validate", {"checkpoint": checkpoint_uri, "eval": ev.model_uri},
                                   req.validate_hyperparameters))
        steps.append(va)

        rate = float(va.metrics["success_rate"])
        passed = rate >= req.success_threshold
        self._progress["gate"] = "passed" if passed else "rejected"
        result = TrainEvalResult(
            run_id=workflow.info().workflow_id, checkpoint_uri=checkpoint_uri, eval_uri=ev.model_uri,
            validation_uri=va.model_uri, success_rate=rate, threshold=req.success_threshold,
            gate_passed=passed, policy_server=endpoint, steps=steps)
        if passed and req.register:
            self._progress["register"] = "running"
            candidate = ModelCandidate(
                name=req.model_name,
                checkpoint_uri=checkpoint_uri,
                checkpoint_digest=va.metrics["checkpoint_digest"],
                metrics={"success_rate": rate, "num_episodes": va.metrics.get("num_episodes")},
                evidence={"eval": ev.model_uri, "validation": va.model_uri},
                metadata={"run_id": result.run_id, "profile": req.profile, "dataset": req.dataset_uri,
                          "task": str(va.metrics.get("task")), "trainer": req.finetune_workload},
            )
            result.registered = await workflow.execute_activity(
                "register_model", candidate, result_type=RegisteredModel,
                start_to_close_timeout=timedelta(minutes=10), retry_policy=RetryPolicy(maximum_attempts=5))
            self._progress["register"] = "succeeded"
        return result


@workflow.defn
class FlywheelWorkflow(_Steps):
    @workflow.run
    async def run(self, req: FlywheelRequest) -> FlywheelResult:
        train = req.train
        t = train.step_timeout_seconds

        def spec(step, workload, inputs, hps):
            return self._spec(train.artifact_root, step, workload, train.profile, inputs, hps, t)

        data_steps = []
        ingest = await self._task(spec("ingest", "ingest", {"raw": req.raw_uri}, req.ingest_hyperparameters))
        data_steps.append(ingest)
        dataset_uri = ingest.model_uri
        if req.synthetic_variants > 0:
            gen_hps = {"variants_per_episode": str(req.synthetic_variants), **req.generate_hyperparameters}
            gen = await self._task(spec("generate", "generate", {"seed": ingest.model_uri}, gen_hps))
            data_steps.append(gen)
            merged = await self._task(spec("merge", "merge", {"real": ingest.model_uri,
                                                              "synthetic": gen.model_uri},
                                           req.merge_hyperparameters))
            data_steps.append(merged)
            dataset_uri = merged.model_uri
        dataset = dict(data_steps[-1].metrics)

        child = TrainEvalRequest(**{**train.__dict__, "dataset_uri": dataset_uri})
        self._progress["train-eval"] = "running"
        result = await workflow.execute_child_workflow(
            TrainEvalWorkflow.run, child, id=f"{workflow.info().workflow_id}-train-eval",
            result_type=TrainEvalResult)
        self._progress["train-eval"] = "passed" if result.gate_passed else "rejected"
        return FlywheelResult(run_id=workflow.info().workflow_id, dataset_uri=dataset_uri, dataset=dataset,
                              data_steps=data_steps, train_eval=result)
