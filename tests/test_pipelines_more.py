"""Flywheel and RL pipelines, and policy-server services, end to end on the local executor."""
from __future__ import annotations

import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from temporalio.client import WorkflowFailureError

from pai_k8s.catalog import load_catalog
from pai_k8s.cli import write_demo_dataset
from pai_k8s.config import Settings
from pai_k8s.executors.local import LocalProcessExecutor
from pai_k8s.models import TaskSpec
from pai_k8s.orchestration.worker import build_worker
from pai_k8s.orchestration.workflows import (FlywheelRequest, FlywheelResult, FlywheelWorkflow,
                                             TrainEvalRequest, TrainEvalResult, TrainEvalWorkflow)
from pai_k8s.registry.store import ObjectStoreRegistry
from zarr_fixture import write_raw


@pytest.fixture
def run_workflow(temporal_env, tmp_path):
    artifacts = (tmp_path / "artifacts").as_uri()
    executor = LocalProcessExecutor(load_catalog(), tmp_path / "work", poll_seconds=0.1)

    async def run(workflow, request, result_type):
        settings = Settings(task_queue=f"test-{uuid.uuid4().hex[:6]}", max_concurrent_tasks=4)
        with ThreadPoolExecutor(max_workers=4) as pool:
            async with build_worker(temporal_env.client, settings, executor,
                                    ObjectStoreRegistry(artifacts + "/registry"), pool):
                return await temporal_env.client.execute_workflow(
                    workflow, request, id=f"wf-{uuid.uuid4().hex[:8]}", task_queue=settings.task_queue,
                    result_type=result_type)

    run.artifacts = artifacts
    run.executor = executor
    return run


def _train(artifacts: str, **kw) -> TrainEvalRequest:
    base = dict(model_name="m", dataset_uri="", artifact_root=artifacts,
                finetune_hyperparameters={"max_steps": "300", "step_sleep_seconds": "0"},
                eval_hyperparameters={"task_name": "pick", "num_episodes": "10"}, step_timeout_seconds=120)
    return TrainEvalRequest(**{**base, **kw})


async def test_flywheel_ingests_generates_merges_and_trains(run_workflow, tmp_path):
    raw = write_raw(tmp_path / "raw", episodes=2)
    req = FlywheelRequest(raw_uri=raw.as_uri(), train=_train(run_workflow.artifacts, serve_policy=True),
                          synthetic_variants=2)
    result = await run_workflow(FlywheelWorkflow.run, req, FlywheelResult)
    assert [s.step for s in result.data_steps] == ["ingest", "generate", "merge"]
    assert (result.dataset["real_episodes"], result.dataset["synthetic_episodes"]) == (2, 4)
    te = result.train_eval
    assert te.run_id == f"{result.run_id}-train-eval"
    assert te.policy_server is not None and te.policy_server.url.startswith("http://127.0.0.1:")
    assert te.steps[1].metrics["policy_server"] == te.policy_server.url
    assert te.steps[2].metrics["validated"]  # served checkpoint == registered checkpoint
    assert te.gate_passed and te.registered is not None


async def test_flywheel_without_generation_trains_on_real_data(run_workflow, tmp_path):
    req = FlywheelRequest(raw_uri=write_raw(tmp_path / "raw").as_uri(), train=_train(run_workflow.artifacts),
                          synthetic_variants=0)
    result = await run_workflow(FlywheelWorkflow.run, req, FlywheelResult)
    assert [s.step for s in result.data_steps] == ["ingest"]
    assert result.dataset_uri == result.data_steps[0].model_uri


async def test_rl_pipeline_trains_evaluates_validates_and_registers(run_workflow):
    req = _train(run_workflow.artifacts, model_name="cartpole", finetune_workload="rl-train",
                 eval_workload="rl-eval", finetune_hyperparameters={"max_iterations": "40"},
                 eval_hyperparameters={"task_name": "CartPole-Balance-v0", "num_episodes": "10"},
                 success_threshold=0.9)
    result = await run_workflow(TrainEvalWorkflow.run, req, TrainEvalResult)
    assert result.steps[0].metrics["mean_reward"] == 500
    assert result.success_rate == 1.0 and result.gate_passed and result.registered.name == "cartpole"


async def test_undertrained_rl_policy_is_gated_out(run_workflow):
    req = _train(run_workflow.artifacts, finetune_workload="rl-train", eval_workload="rl-eval",
                 finetune_hyperparameters={"max_iterations": "1"},
                 eval_hyperparameters={"task_name": "CartPole-Balance-v0", "num_episodes": "10"},
                 success_threshold=0.9)
    result = await run_workflow(TrainEvalWorkflow.run, req, TrainEvalResult)
    assert not result.gate_passed and result.registered is None


async def test_failed_evaluation_still_stops_the_policy_server(run_workflow, tmp_path):
    ds = tmp_path / "ds"
    write_demo_dataset(ds, 8)
    req = _train(run_workflow.artifacts, dataset_uri=ds.as_uri(), serve_policy=True,
                 eval_hyperparameters={"num_episodes": "10"})  # no task_name: simeval fails
    with pytest.raises(WorkflowFailureError):
        await run_workflow(TrainEvalWorkflow.run, req, TrainEvalResult)
    assert run_workflow.executor._services == {}


def test_local_service_starts_serves_and_stops(tmp_path):
    ds = tmp_path / "ds"
    write_demo_dataset(ds, 8)
    ex = LocalProcessExecutor(load_catalog(), tmp_path / "work", poll_seconds=0.1)
    ft = ex.run(TaskSpec(run_id="r", step="finetune", workload="finetune", output_uri=(tmp_path / "ft").as_uri(),
                         inputs={"training": ds.as_uri()}, hyperparameters={"step_sleep_seconds": "0"}),
                lambda m: None)
    spec = TaskSpec(run_id="r", step="policy-server", workload="policy-server",
                    output_uri=(tmp_path / "svc").as_uri(), inputs={"model": ft.model_uri}, timeout_seconds=60)
    ep = ex.start_service(spec, lambda m: None)
    assert ex.start_service(spec, lambda m: None).url == ep.url  # adopts the running one
    with urllib.request.urlopen(ep.url + "/ping", timeout=5) as r:
        assert r.status == 200
    ex.stop_service(spec)
    ex.stop_service(spec)  # idempotent
    with pytest.raises(OSError):
        urllib.request.urlopen(ep.url + "/ping", timeout=2)
