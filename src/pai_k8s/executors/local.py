"""Run a task as a local subprocess with the same /opt/ml layout, rooted in a work directory.

For development and CI without a cluster. Behaves like the Kubernetes executor:
stage inputs in, run the command, upload outputs, read metrics.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from pai_k8s import contract, storage
from pai_k8s.catalog import Catalog
from pai_k8s.executors.base import Heartbeat, TaskFailed, collect_result
from pai_k8s.models import TaskResult, TaskSpec


def _tail(path: Path, lines: int = 30) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
    except FileNotFoundError:
        return ""


class LocalProcessExecutor:
    name = "local"

    def __init__(self, catalog: Catalog, work_root: Path, poll_seconds: float = 0.5):
        self.catalog = catalog
        self.work_root = Path(work_root)
        self.poll_seconds = poll_seconds

    def run(self, spec: TaskSpec, heartbeat: Heartbeat) -> TaskResult:
        profile = self.catalog.profile(spec.workload, spec.profile)
        workdir = self.work_root / spec.run_id / spec.step
        shutil.rmtree(workdir, ignore_errors=True)
        paths = {k: Path(v) for k, v in contract.layout(str(workdir)).items()}
        for p in paths.values():
            p.mkdir(parents=True, exist_ok=True)

        for channel, uri in spec.inputs.items():
            heartbeat(f"stage-in {channel}")
            storage.store_for(uri).download_prefix(uri, paths["input_data"] / channel)
        (paths["input_config"] / contract.HYPERPARAMETERS_FILE).write_text(json.dumps(spec.hyperparameters))

        env = {**os.environ, **profile.env,
               **contract.task_env(spec.inputs, spec.hyperparameters, ml_root=str(workdir))}
        command = list(profile.command)
        if command and command[0] in ("python", "python3"):
            command[0] = sys.executable

        log_path = workdir / "task.log"
        heartbeat("running")
        with open(log_path, "wb") as log:
            proc = subprocess.Popen(command, env=env, cwd=workdir, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + spec.timeout_seconds
            try:
                while proc.poll() is None:
                    if time.monotonic() > deadline:
                        proc.kill()
                        proc.wait()
                        raise TaskFailed(f"{spec.step}: timed out after {spec.timeout_seconds}s",
                                         log_tail=_tail(log_path))
                    heartbeat("running")
                    time.sleep(self.poll_seconds)
            except BaseException:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                raise

        # Upload whatever was produced, also on failure: it is the debugging evidence.
        storage.store_for(spec.output_uri).upload_dir(paths["model"], storage.join(spec.output_uri, contract.MODEL_PREFIX))
        storage.store_for(spec.output_uri).upload_dir(paths["output_data"], storage.join(spec.output_uri, contract.OUTPUT_PREFIX))

        if proc.returncode != 0:
            raise TaskFailed(f"{spec.step}: {spec.workload} exited with {proc.returncode}",
                             exit_code=proc.returncode, log_tail=_tail(log_path))
        return collect_result(spec, backend=self.name, handle=str(workdir), exit_code=0)

    def abort(self, spec: TaskSpec) -> None:
        # The subprocess is already killed when run() is interrupted; nothing outlives it.
        pass
