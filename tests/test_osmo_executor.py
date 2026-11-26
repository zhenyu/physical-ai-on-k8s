"""OsmoExecutor against a fake OSMO API: submission, adoption, failure, cancellation."""
from __future__ import annotations

import pytest

from pai_k8s.catalog import load_catalog
from pai_k8s.executors.base import TaskFailed
from pai_k8s.executors.osmo import OsmoExecutor, OsmoSettings, build_workflow, workflow_name
from pai_k8s.models import TaskSpec


def _spec(tmp_path, step="simeval", workload="simeval"):
    return TaskSpec(run_id="run-1", step=step, workload=workload,
                    output_uri=(tmp_path / "out").as_uri(),
                    inputs={"model": "s3://b/ckpt", "eval": "s3://b/eval"},
                    hyperparameters={"task_name": "pick it", "num_episodes": "5"}, timeout_seconds=600)


class FakeOsmo:
    def __init__(self, statuses=("PENDING", "RUNNING", "COMPLETED"), existing=None):
        self.statuses = list(statuses)
        self.existing = existing or []
        self.submitted: list[dict] = []
        self.cancelled: list[str] = []

    def submit(self, workflow):
        self.submitted.append(workflow)
        return workflow["workflow"]["name"] + "-1"

    def find(self, prefix):
        return [w for w in self.existing if w["name"].startswith(prefix)]

    def get(self, name):
        return {"name": name, "status": self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]}

    def cancel(self, name):
        self.cancelled.append(name)

    def logs(self, name, tail=40):
        return "boom"


def _executor(fake):
    return OsmoExecutor(load_catalog(), OsmoSettings(url="http://osmo", poll_seconds=0), client=fake)


def test_workflow_maps_channels_and_outputs(tmp_path):
    spec = _spec(tmp_path)
    wf = build_workflow(spec, load_catalog().profile("simeval", "cpu-mock"), OsmoSettings(url="x"))["workflow"]
    task = wf["tasks"][0]
    assert wf["name"] == workflow_name(spec)
    # Channels sorted: eval -> {{input:0}}, model -> {{input:1}}.
    assert [i["url"] for i in task["inputs"]] == ["s3://b/eval/", "s3://b/ckpt/"]
    script = task["files"][0]["contents"]
    assert 'ln -sfn "{{input:0}}" "$PAI_ML/input/data/eval"' in script
    assert 'ln -sfn "{{input:1}}" "$PAI_ML/input/data/model"' in script
    assert "export SM_HP_TASK_NAME='pick it'" in script  # shell-quoted
    assert 'cp -a "$PAI_ML/model/." "{{output}}/model/"' in script
    assert task["outputs"] == [{"url": spec.output_uri + "/"}]
    assert "gpu" not in wf["resources"]["default"] and "platform" not in wf["resources"]["default"]


def test_gpu_profile_targets_gpu_platform(tmp_path):
    spec = _spec(tmp_path, step="finetune", workload="finetune-n17")
    res = build_workflow(spec, load_catalog().profile("finetune-n17", "gpu-4x"), OsmoSettings(url="x"))
    default = res["workflow"]["resources"]["default"]
    assert default["gpu"] == 4 and default["platform"] == "gpu" and default["cpu"] == 44


def test_submits_then_completes(tmp_path):
    fake = FakeOsmo()
    result = _executor(fake).run(_spec(tmp_path), heartbeat=lambda m: None)
    assert len(fake.submitted) == 1 and result.backend == "osmo"
    assert result.handle == workflow_name(_spec(tmp_path)) + "-1"


def test_retry_adopts_the_existing_workflow(tmp_path):
    name = workflow_name(_spec(tmp_path)) + "-1"
    fake = FakeOsmo(existing=[{"name": name, "status": "RUNNING"}])
    result = _executor(fake).run(_spec(tmp_path), heartbeat=lambda m: None)
    assert fake.submitted == [] and result.handle == name


def test_failed_workflow_raises_task_failed(tmp_path):
    fake = FakeOsmo(statuses=("RUNNING", "FAILED_PREEMPTED"))
    with pytest.raises(TaskFailed, match="FAILED_PREEMPTED"):
        _executor(fake).run(_spec(tmp_path), heartbeat=lambda m: None)


def test_abort_cancels_only_a_live_workflow(tmp_path):
    name = workflow_name(_spec(tmp_path)) + "-1"
    live = FakeOsmo(existing=[{"name": name, "status": "RUNNING"}])
    _executor(live).abort(_spec(tmp_path))
    assert live.cancelled == [name]
    done = FakeOsmo(existing=[{"name": name, "status": "COMPLETED"}])
    _executor(done).abort(_spec(tmp_path))
    assert done.cancelled == []


def test_memory_is_raised_to_the_osmo_ctrl_floor(tmp_path):
    wf = build_workflow(_spec(tmp_path), load_catalog().profile("simeval", "cpu-mock"), OsmoSettings(url="x"))
    assert wf["workflow"]["resources"]["default"]["memory"] == "1Gi"  # profile asks 256Mi
    gpu = build_workflow(_spec(tmp_path, "finetune", "finetune"), load_catalog().profile("finetune", "gpu"),
                         OsmoSettings(url="x"))
    assert gpu["workflow"]["resources"]["default"]["memory"] == "100Gi"  # above the floor: unchanged


def test_transient_poll_errors_are_tolerated(tmp_path):
    fake = FakeOsmo()
    real_get, calls = fake.get, {"n": 0}

    def flaky(name):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise RuntimeError("OSMO GET: HTTP 503")
        return real_get(name)

    fake.get = flaky
    result = _executor(fake).run(_spec(tmp_path), heartbeat=lambda m: None)
    assert result.backend == "osmo" and calls["n"] > 2
