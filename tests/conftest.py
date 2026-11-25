from __future__ import annotations

import uuid
from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from temporalio.testing import WorkflowEnvironment

from pai_k8s.catalog import load_catalog
from pai_k8s.cli import write_demo_dataset
from pai_k8s.config import Settings
from pai_k8s.executors.local import LocalProcessExecutor
from pai_k8s.orchestration.worker import build_worker
from pai_k8s.orchestration.workflows import TrainEvalRequest, TrainEvalResult, TrainEvalWorkflow
from pai_k8s.registry.store import ObjectStoreRegistry


@pytest.fixture(scope="session")
async def temporal_env():
    async with await WorkflowEnvironment.start_local(dev_server_startup_timeout=timedelta(seconds=60)) as env:
        yield env


@pytest.fixture
def dataset_uri(tmp_path: Path) -> str:
    root = tmp_path / "dataset"
    write_demo_dataset(root, episodes=8)
    return root.as_uri()


@pytest.fixture
def run_pipeline(temporal_env, tmp_path: Path, dataset_uri: str):
    artifacts = (tmp_path / "artifacts").as_uri()
    registry = ObjectStoreRegistry(artifacts + "/registry")

    async def run(**overrides) -> TrainEvalResult:
        settings = Settings(task_queue=f"test-{uuid.uuid4().hex[:6]}", max_concurrent_tasks=4)
        executor = LocalProcessExecutor(load_catalog(), tmp_path / "work", poll_seconds=0.1)
        req = TrainEvalRequest(
            model_name="gr00t-test",
            dataset_uri=dataset_uri,
            artifact_root=artifacts,
            finetune_hyperparameters={"max_steps": "300", "step_sleep_seconds": "0"},
            eval_hyperparameters={"task_name": "pick_and_place_ur3", "num_episodes": "20"},
            step_timeout_seconds=120,
        )
        for k, v in overrides.items():
            setattr(req, k, v)
        with ThreadPoolExecutor(max_workers=4) as pool:
            async with build_worker(temporal_env.client, settings, executor, registry, pool):
                return await temporal_env.client.execute_workflow(
                    TrainEvalWorkflow.run, req, id=f"wf-{uuid.uuid4().hex[:8]}",
                    task_queue=settings.task_queue, result_type=TrainEvalResult)

    return run
