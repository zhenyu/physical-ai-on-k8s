"""Run a task as a Kubernetes Job.

Pod layout (the same pattern Argo Workflows uses):

  initContainer  stage-in   runtime image: download inputs into /opt/ml/input, write hyperparameters
  container      main       the workload image, command wrapped to record its exit code
  container      stage-out  runtime image: wait for main's exit code, upload /opt/ml/model and
                            /opt/ml/output/data, exit with main's code

/opt/ml/input, /opt/ml/model and /opt/ml/output are separate emptyDirs (world-writable, so
images running as any user can use them) mounted individually, so images that keep code in
/opt/ml/code still see it.

Service workloads (`kind: service`, e.g. a policy server) become a Deployment + ClusterIP
Service with the same stage-in init container, no stage-out, and a readiness probe on the
workload's health path; they are reachable at http://<name>.<namespace>.svc:<port>.

Plain Jobs and the default scheduler are enough for single-node work. Multi-node
training would add gang scheduling (Kueue/Volcano) and a JobSet/PyTorchJob instead.
"""
from __future__ import annotations

import hashlib
import json
import re
import shlex
import time
from dataclasses import dataclass, field
from typing import Any

from pai_k8s import contract
from pai_k8s.catalog import Catalog, WorkloadProfile
from pai_k8s.executors.base import Heartbeat, TaskFailed, collect_result
from pai_k8s.models import ServiceEndpoint, TaskResult, TaskSpec

MAIN = "main"
STAGE_IN = "stage-in"
STAGE_OUT = "stage-out"
LABEL_RUN = "pai.dev/run-id"
LABEL_STEP = "pai.dev/step"
LABEL_WORKLOAD = "pai.dev/workload"
LABEL_SERVICE = "pai.dev/service"
# Waiting reasons that will not fix themselves.
FATAL_WAITING = {"ErrImagePull", "ImagePullBackOff", "InvalidImageName", "CreateContainerConfigError",
                 "CreateContainerError"}


@dataclass
class KubernetesSettings:
    namespace: str = "pai"
    # Plain env for the stage-in/out containers and the worker, e.g. S3_ENDPOINT_URL.
    storage_env: dict[str, str] = field(default_factory=dict)
    # Secret with AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY (or any S3-compatible keys).
    storage_secret: str | None = None
    service_account: str | None = None
    image_pull_policy: str = "IfNotPresent"
    ttl_seconds_after_finished: int = 24 * 3600
    # Fail a task whose pod cannot be scheduled for this long (e.g. no GPU node).
    unschedulable_timeout_seconds: int = 600
    poll_seconds: float = 3.0
    extra_labels: dict[str, str] = field(default_factory=dict)


def _label_value(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]", "-", value)[:63].strip("-._")
    return value or "x"


def job_name(spec: TaskSpec) -> str:
    """Deterministic per (run, step), so a retried activity adopts the existing Job."""
    digest = hashlib.sha256(f"{spec.run_id}/{spec.step}".encode()).hexdigest()[:10]
    step = re.sub(r"[^a-z0-9-]", "-", spec.step.lower()).strip("-")[:40]
    return f"pai-{step}-{digest}"


def service_name(spec: TaskSpec) -> str:
    digest = hashlib.sha256(f"{spec.run_id}/{spec.step}".encode()).hexdigest()[:10]
    step = re.sub(r"[^a-z0-9-]", "-", spec.step.lower()).strip("-")[:30]
    return f"pai-svc-{step}-{digest}"


def _wrapped(command: list[str]) -> list[str]:
    exit_file = f"{contract.STATUS_DIR}/{contract.EXIT_CODE_FILE}"
    script = f'{shlex.join(command)}\nrc=$?\necho "$rc" > {exit_file}\nexit "$rc"\n'
    return ["/bin/sh", "-c", script]


def _env(values: dict[str, str]) -> list[dict[str, str]]:
    return [{"name": k, "value": v} for k, v in sorted(values.items())]


def build_job(spec: TaskSpec, profile: WorkloadProfile, runtime_image: str,
              settings: KubernetesSettings) -> dict[str, Any]:
    labels = {
        **settings.extra_labels,
        "app.kubernetes.io/managed-by": "pai",
        LABEL_RUN: _label_value(spec.run_id),
        LABEL_STEP: _label_value(spec.step),
        LABEL_WORKLOAD: _label_value(spec.workload),
    }
    ml_mounts = [
        {"name": "ml-input", "mountPath": f"{contract.ML_ROOT}/input"},
        {"name": "ml-model", "mountPath": f"{contract.ML_ROOT}/model"},
        {"name": "ml-output", "mountPath": f"{contract.ML_ROOT}/output"},
        {"name": "status", "mountPath": contract.STATUS_DIR},
    ]
    env_from = [{"secretRef": {"name": settings.storage_secret}}] if settings.storage_secret else []
    small = {"requests": {"cpu": "100m", "memory": "128Mi"}, "limits": {"memory": "512Mi"}}

    stage_in = {
        "name": STAGE_IN,
        "image": runtime_image,
        "imagePullPolicy": settings.image_pull_policy,
        "command": ["pai-task", "stage-in"],
        "env": _env({**settings.storage_env,
                     "PAI_INPUTS": json.dumps(spec.inputs, sort_keys=True),
                     "PAI_HYPERPARAMETERS": json.dumps(spec.hyperparameters, sort_keys=True)}),
        "envFrom": env_from,
        "resources": small,
        "volumeMounts": ml_mounts,
    }
    main_mounts = list(ml_mounts)
    volumes: list[dict[str, Any]] = [{"name": n, "emptyDir": {}} for n in ("ml-input", "ml-model", "ml-output", "status")]
    if profile.shm_size:
        volumes.append({"name": "dshm", "emptyDir": {"medium": "Memory", "sizeLimit": profile.shm_size}})
        main_mounts.append({"name": "dshm", "mountPath": "/dev/shm"})
    main = {
        "name": MAIN,
        "image": profile.image,
        "imagePullPolicy": settings.image_pull_policy,
        "command": _wrapped(profile.command),
        "env": _env({**profile.env, **contract.task_env(spec.inputs, spec.hyperparameters)}),
        "resources": profile.resources,
        "volumeMounts": main_mounts,
    }
    stage_out = {
        "name": STAGE_OUT,
        "image": runtime_image,
        "imagePullPolicy": settings.image_pull_policy,
        "command": ["pai-task", "stage-out"],
        "env": _env({**settings.storage_env,
                     "PAI_OUTPUT_URI": spec.output_uri,
                     "PAI_WAIT_TIMEOUT_SECONDS": str(spec.timeout_seconds)}),
        "envFrom": env_from,
        "resources": small,
        "volumeMounts": ml_mounts,
    }
    pod_spec: dict[str, Any] = {
        "restartPolicy": "Never",
        "initContainers": [stage_in],
        "containers": [main, stage_out],
        "volumes": volumes,
    }
    if profile.node_selector:
        pod_spec["nodeSelector"] = profile.node_selector
    if profile.tolerations:
        pod_spec["tolerations"] = profile.tolerations
    if settings.service_account:
        pod_spec["serviceAccountName"] = settings.service_account

    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": job_name(spec),
            "namespace": settings.namespace,
            "labels": labels,
            "annotations": {"pai.dev/run-id": spec.run_id, "pai.dev/profile": profile.profile},
        },
        "spec": {
            # Retries belong to the orchestrator, not the Job controller.
            "backoffLimit": 0,
            "activeDeadlineSeconds": spec.timeout_seconds,
            "ttlSecondsAfterFinished": settings.ttl_seconds_after_finished,
            "template": {"metadata": {"labels": labels}, "spec": pod_spec},
        },
    }


def build_service(spec: TaskSpec, profile: WorkloadProfile, runtime_image: str,
                  settings: KubernetesSettings) -> list[dict[str, Any]]:
    """Deployment + Service for a `kind: service` workload (reuses the Job's pod pieces)."""
    if profile.kind != "service" or not profile.port:
        raise ValueError(f"{profile.workload} is not a service workload")
    name = service_name(spec)
    job = build_job(spec, profile, runtime_image, settings)
    template = job["spec"]["template"]
    pod = template["spec"]
    main = next(c for c in pod["containers"] if c["name"] == MAIN)
    main["command"] = list(profile.command)
    main["env"] = _env({**profile.env, **contract.task_env(spec.inputs, spec.hyperparameters),
                        "PAI_SERVICE_PORT": str(profile.port)})
    main["ports"] = [{"name": "http", "containerPort": profile.port}]
    main["readinessProbe"] = {"httpGet": {"path": profile.health_path, "port": profile.port},
                              "periodSeconds": 5, "failureThreshold": 3}
    # No stage-out, so no exit-code status volume, in any container.
    for container in [main, *pod["initContainers"]]:
        container["volumeMounts"] = [m for m in container["volumeMounts"] if m["name"] != "status"]
    pod["containers"] = [main]
    pod["volumes"] = [v for v in pod["volumes"] if v["name"] != "status"]
    pod["restartPolicy"] = "Always"
    labels = {**job["metadata"]["labels"], LABEL_SERVICE: name}
    template["metadata"]["labels"] = labels
    meta = {"name": name, "namespace": settings.namespace, "labels": labels,
            "annotations": job["metadata"]["annotations"]}
    deployment = {
        "apiVersion": "apps/v1", "kind": "Deployment", "metadata": meta,
        "spec": {"replicas": 1, "selector": {"matchLabels": {LABEL_SERVICE: name}}, "template": template},
    }
    service = {
        "apiVersion": "v1", "kind": "Service", "metadata": dict(meta),
        "spec": {"selector": {LABEL_SERVICE: name},
                 "ports": [{"name": "http", "port": profile.port, "targetPort": profile.port}]},
    }
    return [deployment, service]


# API answers that mean the object itself is wrong: retrying cannot help.
_INVALID = {400, 403, 422}


def _rejected(what: str, e) -> TaskFailed:
    return TaskFailed(f"{what} rejected by the API server (HTTP {e.status}): {e.body or e.reason}")


class KubernetesExecutor:
    name = "kubernetes"

    def __init__(self, catalog: Catalog, settings: KubernetesSettings, api_client: Any = None):
        from kubernetes import client, config

        if api_client is None:
            try:
                config.load_incluster_config()
            except config.ConfigException:
                config.load_kube_config()
            api_client = client.ApiClient()
        self.catalog = catalog
        self.settings = settings
        self.batch = client.BatchV1Api(api_client)
        self.core = client.CoreV1Api(api_client)
        self.apps = client.AppsV1Api(api_client)

    def manifest(self, spec: TaskSpec) -> dict[str, Any]:
        profile = self.catalog.profile(spec.workload, spec.profile)
        if profile.kind != "job":
            raise TaskFailed(f"{spec.workload} is a {profile.kind}, not a job: use start_service")
        return build_job(spec, profile, self.catalog.runtime_image, self.settings)

    def run(self, spec: TaskSpec, heartbeat: Heartbeat) -> TaskResult:
        from kubernetes.client.exceptions import ApiException

        body = self.manifest(spec)
        name, ns = body["metadata"]["name"], self.settings.namespace
        try:
            self.batch.create_namespaced_job(ns, body)
            heartbeat(f"created job {name}")
        except ApiException as e:
            if e.status in _INVALID:
                raise _rejected(f"job {name}", e) from e
            if e.status != 409:
                raise
            heartbeat(f"adopted existing job {name}")
        # No cleanup on interruption here: a worker going away must leave the Job running for
        # the next attempt to adopt. The caller decides when to abort() (see activities).
        return self._wait(spec, name, heartbeat)

    def abort(self, spec: TaskSpec) -> None:
        self._delete(job_name(spec))

    def _delete(self, name: str) -> None:
        from kubernetes.client.exceptions import ApiException

        try:
            self.batch.delete_namespaced_job(name, self.settings.namespace, propagation_policy="Background")
        except ApiException as e:
            if e.status != 404:
                raise

    def _pod(self, name: str, selector: str | None = None):
        pods = self.core.list_namespaced_pod(self.settings.namespace,
                                             label_selector=selector or f"job-name={name}").items
        return pods[0] if pods else None

    def start_service(self, spec: TaskSpec, heartbeat: Heartbeat) -> ServiceEndpoint:
        from kubernetes.client.exceptions import ApiException

        profile = self.catalog.profile(spec.workload, spec.profile)
        deployment, service = build_service(spec, profile, self.catalog.runtime_image, self.settings)
        name, ns = deployment["metadata"]["name"], self.settings.namespace
        for create, body in ((self.apps.create_namespaced_deployment, deployment),
                             (self.core.create_namespaced_service, service)):
            try:
                create(ns, body)
            except ApiException as e:
                if e.status in _INVALID:
                    self.stop_service(spec)
                    raise _rejected(f"{body['kind']} {name}", e) from e
                if e.status != 409:  # 409: adopt the one a previous attempt created
                    raise
        heartbeat(f"service {name} created")
        url = f"http://{name}.{ns}.svc:{profile.port}"
        started = time.monotonic()
        while True:
            dep = self.apps.read_namespaced_deployment_status(name, ns)
            if (dep.status.available_replicas or 0) >= 1:
                return ServiceEndpoint(run_id=spec.run_id, step=spec.step, workload=spec.workload,
                                       backend=self.name, handle=f"{ns}/{name}", url=url)
            pod = self._pod(name, selector=f"{LABEL_SERVICE}={name}")
            stuck = self._check_stuck(pod, started)
            if stuck is None and time.monotonic() - started > spec.timeout_seconds:
                stuck = f"not ready after {spec.timeout_seconds}s"
            if stuck:
                tail = self._log_tail(pod.metadata.name) if pod else ""
                self.stop_service(spec)
                raise TaskFailed(f"{spec.step}: service {name} cannot start: {stuck}", log_tail=tail)
            heartbeat(f"service {name}: waiting for ready")
            time.sleep(self.settings.poll_seconds)

    def stop_service(self, spec: TaskSpec) -> None:
        from kubernetes.client.exceptions import ApiException

        name, ns = service_name(spec), self.settings.namespace
        for delete in (self.apps.delete_namespaced_deployment, self.core.delete_namespaced_service):
            try:
                delete(name, ns)
            except ApiException as e:
                if e.status != 404:
                    raise

    @staticmethod
    def _failed_container(pod) -> str:
        """The container whose failure ended the pod: a failed init container, else main."""
        status = pod.status if pod else None
        for cs in (status.init_container_statuses or []) + (status.container_statuses or []) if status else []:
            term = cs.state.terminated if cs.state else None
            if term and term.exit_code != 0:
                return cs.name
        return MAIN

    def _log_tail(self, pod_name: str, container: str = MAIN, lines: int = 40) -> str:
        try:
            return self.core.read_namespaced_pod_log(pod_name, self.settings.namespace,
                                                     container=container, tail_lines=lines)
        except Exception as e:  # noqa: BLE001 - logs are best effort
            return f"<logs unavailable: {e}>"

    @staticmethod
    def _main_exit(pod) -> int | None:
        for cs in (pod.status.container_statuses or []) if pod and pod.status else []:
            if cs.name == MAIN and cs.state and cs.state.terminated:
                return cs.state.terminated.exit_code
        return None

    def _check_stuck(self, pod, pending_since: float) -> str | None:
        """Reason the pod will never run, if any."""
        if pod is None or pod.status is None:
            return None
        for cond in pod.status.conditions or []:
            if (cond.type == "PodScheduled" and cond.status == "False" and cond.reason == "Unschedulable"
                    and time.monotonic() - pending_since > self.settings.unschedulable_timeout_seconds):
                return f"unschedulable for {self.settings.unschedulable_timeout_seconds}s: {cond.message}"
        statuses = (pod.status.init_container_statuses or []) + (pod.status.container_statuses or [])
        for cs in statuses:
            waiting = cs.state.waiting if cs.state else None
            if waiting and waiting.reason in FATAL_WAITING:
                return f"container {cs.name}: {waiting.reason}: {waiting.message}"
        return None

    def _wait(self, spec: TaskSpec, name: str, heartbeat: Heartbeat) -> TaskResult:
        started = time.monotonic()
        while True:
            job = self.batch.read_namespaced_job_status(name, self.settings.namespace)
            pod = self._pod(name)
            st = job.status
            if st.succeeded:
                return collect_result(spec, backend=self.name, handle=f"{self.settings.namespace}/{name}",
                                      exit_code=self._main_exit(pod) or 0)
            if st.failed:
                reason = next((c.message or c.reason for c in st.conditions or [] if c.type == "Failed"), "failed")
                code = self._main_exit(pod)
                failed = self._failed_container(pod)
                tail = self._log_tail(pod.metadata.name, failed) if pod else ""
                raise TaskFailed(f"{spec.step}: job {name} failed in container {failed} "
                                 f"(main exit {code}): {reason}",
                                 exit_code=code, log_tail=tail)
            stuck = self._check_stuck(pod, started)
            if stuck:
                self._delete(name)
                raise TaskFailed(f"{spec.step}: job {name} cannot run: {stuck}")
            phase = pod.status.phase if pod and pod.status else "Pending"
            heartbeat(f"job {name}: pod {phase}")
            time.sleep(self.settings.poll_seconds)
