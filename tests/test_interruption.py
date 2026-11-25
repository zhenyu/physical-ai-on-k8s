"""What run_task does to a running task when interrupted.

Worker shutdown must leave the Job running (a redeploy must not kill a multi-hour GPU run);
workflow cancellation must delete it (release the GPUs).
"""
from __future__ import annotations

import threading
import time

from temporalio.exceptions import ApplicationError, CancelledError
from temporalio.testing import ActivityEnvironment

from pai_k8s.models import TaskSpec
from pai_k8s.orchestration.activities import PipelineActivities
from pai_k8s.registry.store import NoopRegistry

SPEC = TaskSpec(run_id="r1", step="finetune", workload="finetune", output_uri="file:///tmp/x")


class BlockingExecutor:
    name = "fake"

    def __init__(self):
        self.started = threading.Event()
        self.aborted: list[str] = []

    def run(self, spec, heartbeat):
        self.started.set()
        while True:
            heartbeat("running")
            time.sleep(0.01)

    def abort(self, spec):
        self.aborted.append(spec.step)


def _interrupt(trigger):
    env = ActivityEnvironment()
    executor = BlockingExecutor()
    acts = PipelineActivities(executor, NoopRegistry())
    out: dict = {}

    def target():
        try:
            env.run(acts.run_task, SPEC)
        except BaseException as e:  # noqa: BLE001
            out["error"] = e

    thread = threading.Thread(target=target)
    thread.start()
    assert executor.started.wait(5)
    trigger(env)
    thread.join(5)
    assert not thread.is_alive()
    return executor, out["error"]


def test_worker_shutdown_keeps_the_job_for_the_next_attempt():
    executor, error = _interrupt(lambda env: env.worker_shutdown())
    assert executor.aborted == []
    assert isinstance(error, ApplicationError) and error.type == "WorkerShutdown"
    assert not error.non_retryable


def test_cancellation_releases_the_job():
    executor, error = _interrupt(lambda env: env.cancel())
    assert executor.aborted == ["finetune"]
    assert isinstance(error, CancelledError)
