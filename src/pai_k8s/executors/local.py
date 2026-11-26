"""Run a task as a local subprocess with the same /opt/ml layout, rooted in a work directory.

For development and CI without a cluster. Behaves like the Kubernetes executor:
stage inputs in, run the command, upload outputs, read metrics. Service workloads run as
background processes on a free local port.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from pai_k8s import contract, storage
from pai_k8s.catalog import Catalog
from pai_k8s.executors.base import Heartbeat, TaskFailed, collect_result
from pai_k8s.models import ServiceEndpoint, TaskResult, TaskSpec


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
        self._services: dict[tuple[str, str], tuple[subprocess.Popen, ServiceEndpoint]] = {}

    def _prepare(self, spec: TaskSpec, heartbeat: Heartbeat, extra_env: dict[str, str] | None = None):
        """Work dir with the /opt/ml layout, inputs staged in; returns (profile, workdir, paths, env, cmd)."""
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
               **contract.task_env(spec.inputs, spec.hyperparameters, ml_root=str(workdir)), **(extra_env or {})}
        command = list(profile.command)
        if command and command[0] in ("python", "python3"):
            command[0] = sys.executable
        return profile, workdir, paths, env, command

    def run(self, spec: TaskSpec, heartbeat: Heartbeat) -> TaskResult:
        profile, workdir, paths, env, command = self._prepare(spec, heartbeat)
        if profile.kind != "job":
            raise TaskFailed(f"{spec.workload} is a {profile.kind}, not a job: use start_service")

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

    def start_service(self, spec: TaskSpec, heartbeat: Heartbeat) -> ServiceEndpoint:
        key = (spec.run_id, spec.step)
        if key in self._services and self._services[key][0].poll() is None:
            return self._services[key][1]
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        profile, workdir, _, env, command = self._prepare(spec, heartbeat, {"PAI_SERVICE_PORT": str(port)})
        if profile.kind != "service":
            raise TaskFailed(f"{spec.workload} is a {profile.kind}, not a service")
        log_path = workdir / "service.log"
        proc = subprocess.Popen(command, env=env, cwd=workdir, stdout=open(log_path, "wb"),
                                stderr=subprocess.STDOUT)
        url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + spec.timeout_seconds
        try:
            while True:
                if proc.poll() is not None:
                    raise TaskFailed(f"{spec.step}: service exited with {proc.returncode} before ready",
                                     exit_code=proc.returncode, log_tail=_tail(log_path))
                try:
                    with urllib.request.urlopen(url + profile.health_path, timeout=2) as r:
                        if r.status == 200:
                            break
                except OSError:
                    pass
                if time.monotonic() > deadline:
                    raise TaskFailed(f"{spec.step}: service not ready after {spec.timeout_seconds}s",
                                     log_tail=_tail(log_path))
                heartbeat("waiting for service")
                time.sleep(self.poll_seconds)
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        endpoint = ServiceEndpoint(run_id=spec.run_id, step=spec.step, workload=spec.workload,
                                   backend=self.name, handle=f"pid {proc.pid}", url=url)
        self._services[key] = (proc, endpoint)
        return endpoint

    def stop_service(self, spec: TaskSpec) -> None:
        entry = self._services.pop((spec.run_id, spec.step), None)
        if entry and entry[0].poll() is None:
            entry[0].terminate()
            try:
                entry[0].wait(timeout=10)
            except subprocess.TimeoutExpired:
                entry[0].kill()
                entry[0].wait()
