"""End-to-end pipeline on the local executor with a real Temporal dev server."""
from __future__ import annotations

import json

import pytest
from temporalio.client import WorkflowFailureError

from pai_k8s import storage


async def test_passing_run_is_validated_and_registered(run_pipeline):
    result = await run_pipeline(success_threshold=0.5)
    assert [s.step for s in result.steps] == ["finetune", "simeval", "validate"]
    assert result.gate_passed and result.success_rate >= 0.5
    reg = result.registered
    assert reg is not None and reg.backend == "store"
    record = storage.read_json(reg.reference)
    assert record["candidate"]["checkpoint_uri"] == result.checkpoint_uri
    assert record["candidate"]["checkpoint_digest"].startswith(reg.version)
    receipt = storage.read_json(storage.join(result.validation_uri, "receipt.json"))
    assert receipt["passed"] and all(c["ok"] for c in receipt["checks"])


async def test_gate_rejects_below_threshold_and_does_not_register(run_pipeline):
    result = await run_pipeline(success_threshold=0.99)
    assert not result.gate_passed
    assert result.registered is None


async def test_existing_checkpoint_skips_finetune(run_pipeline):
    first = await run_pipeline()
    second = await run_pipeline(existing_checkpoint_uri=first.checkpoint_uri)
    assert [s.step for s in second.steps] == ["simeval", "validate"]
    assert second.success_rate == first.success_rate
    # Same checkpoint content -> the registry returns the same version (idempotent).
    assert second.registered.version == first.registered.version


async def test_sabotaged_report_fails_validation(run_pipeline):
    with pytest.raises(WorkflowFailureError) as err:
        await run_pipeline(eval_hyperparameters={"task_name": "pick_and_place_ur3", "num_episodes": "20",
                                                 "report_success_rate": "1.0"})
    text = json.dumps(str(err.value.cause.cause))
    assert "validation failed" in text and "reported_equals_per_task" in text


async def test_bad_dataset_fails_finetune_without_retry(run_pipeline, tmp_path):
    empty = tmp_path / "not-a-dataset"
    empty.mkdir()
    (empty / "README").write_text("nothing here")
    with pytest.raises(WorkflowFailureError) as err:
        await run_pipeline(dataset_uri=empty.as_uri())
    activity_error = err.value.cause
    assert activity_error.retry_state is not None  # failed as non-retryable TaskFailed
    assert "not a LeRobot v2 dataset" in str(activity_error.cause)
