"""The Job manifest a task becomes. No cluster needed."""
from __future__ import annotations

from pai_k8s.catalog import load_catalog
from pai_k8s.executors.kubernetes import KubernetesSettings, build_job, job_name
from pai_k8s.models import TaskSpec


def _job(workload: str, profile: str):
    catalog = load_catalog()
    spec = TaskSpec(run_id="run-1", step=workload, workload=workload, output_uri="s3://b/runs/run-1/x",
                    inputs={"training": "s3://b/datasets/demo"}, hyperparameters={"max_steps": "10"},
                    profile=profile, timeout_seconds=600)
    settings = KubernetesSettings(namespace="pai", storage_secret="pai-storage",
                                  storage_env={"S3_ENDPOINT_URL": "http://minio:9000"})
    return spec, build_job(spec, catalog.profile(workload, profile), catalog.runtime_image, settings)


def _containers(job):
    pod = job["spec"]["template"]["spec"]
    return {c["name"]: c for c in pod["initContainers"] + pod["containers"]}, pod


def test_cpu_job_shape():
    spec, job = _job("finetune", "cpu-mock")
    containers, pod = _containers(job)
    assert set(containers) == {"stage-in", "main", "stage-out"}
    assert job["metadata"]["name"] == job_name(spec)
    assert job["spec"]["backoffLimit"] == 0 and job["spec"]["activeDeadlineSeconds"] == 600
    assert pod["restartPolicy"] == "Never"
    main = containers["main"]
    env = {e["name"]: e["value"] for e in main["env"]}
    assert env["SM_CHANNEL_TRAINING"] == "/opt/ml/input/data/training"
    assert env["SM_MODEL_DIR"] == "/opt/ml/model" and env["SM_HP_MAX_STEPS"] == "10"
    assert main["command"][:2] == ["/bin/sh", "-c"] and "/pai/status/exit-code" in main["command"][2]
    assert "nvidia.com/gpu" not in main["resources"].get("limits", {})
    # Storage credentials only go to the staging containers, never to the workload.
    assert containers["stage-in"]["envFrom"] == [{"secretRef": {"name": "pai-storage"}}]
    assert "envFrom" not in main


def test_mounts_do_not_hide_image_code_dir():
    _, job = _job("finetune", "gpu")
    containers, _ = _containers(job)
    paths = {m["mountPath"] for m in containers["main"]["volumeMounts"]}
    assert "/opt/ml" not in paths  # /opt/ml/code from the image must stay visible
    assert {"/opt/ml/input", "/opt/ml/model", "/opt/ml/output", "/dev/shm"} <= paths


def test_gpu_profile_requests_gpus_and_targets_gpu_nodes():
    _, job = _job("finetune-n17", "gpu-4x")
    containers, pod = _containers(job)
    assert containers["main"]["resources"]["limits"]["nvidia.com/gpu"] == "4"
    assert pod["nodeSelector"]["nvidia.com/gpu.product"] == "NVIDIA-L40S"
    assert any(t["key"] == "nvidia.com/gpu" for t in pod["tolerations"])


def test_cpu_only_workload_falls_back_to_default_profile():
    _, job = _job("validate", "gpu")
    containers, _ = _containers(job)
    assert "nvidia.com/gpu" not in containers["main"]["resources"].get("limits", {})


def test_job_name_is_stable_and_dns_safe():
    a = TaskSpec(run_id="Run_1", step="SimEval", workload="simeval", output_uri="s3://b/x")
    assert job_name(a) == job_name(a)
    assert job_name(a).startswith("pai-simeval-") and len(job_name(a)) <= 63
    assert job_name(a) != job_name(TaskSpec(run_id="Run_2", step="SimEval", workload="simeval", output_uri="s3://b/x"))


def test_rendered_yaml_quotes_yaml11_booleans():
    """kubectl parses YAML 1.1: an unquoted `Y` env value would become a boolean."""
    import yaml

    from pai_k8s.cli import dump_k8s_yaml

    _, job = _job("simeval", "gpu")
    text = dump_k8s_yaml(job)
    assert "value: Y\n" not in text and 'value: "Y"' in text
    assert yaml.safe_load(text) == job


def test_service_workload_becomes_deployment_and_service():
    from pai_k8s.executors.kubernetes import build_service, service_name

    catalog = load_catalog()
    spec = TaskSpec(run_id="run-1", step="policy-server", workload="policy-server", output_uri="s3://b/x",
                    inputs={"model": "s3://b/ckpt"})
    deployment, service = build_service(spec, catalog.profile("policy-server", "cpu-mock"),
                                        catalog.runtime_image, KubernetesSettings(namespace="pai"))
    name = service_name(spec)
    assert deployment["kind"] == "Deployment" and service["kind"] == "Service"
    assert deployment["metadata"]["name"] == service["metadata"]["name"] == name and len(name) <= 63
    pod = deployment["spec"]["template"]["spec"]
    assert pod["restartPolicy"] == "Always"
    assert [c["name"] for c in pod["initContainers"]] == ["stage-in"]
    assert [c["name"] for c in pod["containers"]] == ["main"]  # no stage-out for services
    main = pod["containers"][0]
    assert main["command"] == ["python", "-m", "pai_k8s.tasks.mock_policy_server"]  # not exit-code wrapped
    assert main["readinessProbe"]["httpGet"] == {"path": "/ping", "port": 8080}
    env = {e["name"]: e["value"] for e in main["env"]}
    assert env["PAI_SERVICE_PORT"] == "8080" and env["SM_CHANNEL_MODEL"] == "/opt/ml/input/data/model"
    selector = deployment["spec"]["selector"]["matchLabels"]
    assert service["spec"]["selector"] == selector
    assert selector.items() <= deployment["spec"]["template"]["metadata"]["labels"].items()


def test_job_builder_refuses_services():
    import pytest

    from pai_k8s.executors.base import TaskFailed
    from pai_k8s.executors.kubernetes import KubernetesExecutor

    ex = KubernetesExecutor.__new__(KubernetesExecutor)
    ex.catalog, ex.settings = load_catalog(), KubernetesSettings()
    with pytest.raises(TaskFailed, match="not a job"):
        ex.manifest(TaskSpec(run_id="r", step="s", workload="policy-server", output_uri="s3://b/x"))


def test_every_volume_mount_references_a_volume():
    """The API server rejects pods that mount undeclared volumes (found the hard way)."""
    from pai_k8s.executors.kubernetes import build_service

    catalog = load_catalog()
    for workload in catalog.workloads():
        for profile_name in catalog.profiles(workload):
            profile = catalog.profile(workload, profile_name)
            spec = TaskSpec(run_id="r", step=workload, workload=workload, output_uri="s3://b/x",
                            inputs={"model": "s3://b/m"})
            if profile.kind == "service":
                pod = build_service(spec, profile, catalog.runtime_image, KubernetesSettings())[0]["spec"]["template"]["spec"]
            else:
                pod = build_job(spec, profile, catalog.runtime_image, KubernetesSettings())["spec"]["template"]["spec"]
            volumes = {v["name"] for v in pod["volumes"]}
            for c in pod.get("initContainers", []) + pod["containers"]:
                missing = {m["name"] for m in c.get("volumeMounts", [])} - volumes
                assert not missing, f"{workload}/{profile_name} container {c['name']} mounts {missing}"


def test_model_registry_env_does_not_leak_into_image_registry(monkeypatch):
    """PAI_REGISTRY selects the model registry; GPU image prefixes come from PAI_IMAGE_REGISTRY."""
    monkeypatch.setenv("PAI_REGISTRY", "store")
    monkeypatch.setenv("PAI_IMAGE_REGISTRY", "harbor.local/pai")
    image = load_catalog().profile("finetune", "gpu").image
    assert image == "harbor.local/pai/gr00t-training:n16"
